"""Unified startup switch for SM90 persistent TMA-ring NVFP4 MoE (decode, verify & chunked prefill)."""

from __future__ import annotations

import logging
import types
from typing import TYPE_CHECKING, Optional

import torch

if TYPE_CHECKING:
    from torch.distributed import ProcessGroup
    from sglang.srt.layers.muse_spark.muse_spark_fp4_moe import MuseSpark1xFp4Experts

logger = logging.getLogger(__name__)

_MAX_RELATIVE_ERROR = 1.0e-2
_decided_unified_sm90: Optional[bool] = None


def _world_cpu_group() -> Optional[ProcessGroup]:
    from sglang.srt.runtime_context import get_parallel

    if not torch.distributed.is_initialized() or get_parallel() is None:
        return None
    return get_parallel().world_group.cpu_group


def compare(
    *, stock: torch.Tensor, ours: torch.Tensor, local: torch.Tensor
) -> tuple[Optional[str], str]:
    s = stock[local]
    o = ours[local]
    identical = (o == s).float().mean().item()
    rel = ((o.float() - s.float()).norm() / s.float().norm().clamp_min(1e-30)).item()
    detail = f"self-test: {identical:.2%} identical, relative error {rel:.1e}"
    if not (rel <= _MAX_RELATIVE_ERROR and torch.isfinite(o).all()):
        return f"self-test mismatch, {detail}", ""
    return None, detail


def try_prepare_unified_sm90_moe(layer: MuseSpark1xFp4Experts) -> bool:
    """Validate unified SM90 TMA-ring MoE once on raw HF NVFP4 weights; if accepted
    across all ranks, repack ``layer`` in place (+0 B VRAM) and skip Marlin's repack."""
    global _decided_unified_sm90
    from sglang.kernels.ops.moe.muse_moe_w4a16_sm90 import repack_nvfp4_layer_in_place

    if _decided_unified_sm90 is None:
        reason, detail = _self_test_unified_on_raw_layer(layer)
        group = _world_cpu_group()
        ok = torch.tensor([1 if reason is None else 0], dtype=torch.int32)
        if group is not None:
            torch.distributed.all_reduce(
                ok, op=torch.distributed.ReduceOp.MIN, group=group
            )
        _decided_unified_sm90 = bool(ok.item() == 1)
        rank = torch.distributed.get_rank(group) if group is not None else 0
        if rank == 0:
            if _decided_unified_sm90:
                logger.info("Unified SM90 TMA-ring NVFP4 MoE: ON (%s)", detail)
            else:
                logger.warning(
                    "Unified SM90 NVFP4 MoE: OFF (%s); falling back to Marlin",
                    reason or "peer rank failed self-test",
                )

    if not _decided_unified_sm90:
        return False

    repack_nvfp4_layer_in_place(layer)
    layer._sm90_prefill_experts_min_tokens = float("inf")
    return True


def enable_sm90_prefill_experts(layer: MuseSpark1xFp4Experts) -> None:
    """No-op fallback hook when stock Marlin repack path ran."""
    layer._sm90_prefill_experts_min_tokens = float("inf")


def _self_test_unified_on_raw_layer(
    layer: MuseSpark1xFp4Experts,
) -> tuple[Optional[str], str]:
    from sglang.kernels.ops.moe.muse_moe_w4a16_sm90 import (
        get_tma_moe_workspace,
        muse_moe_w4a16_available,
        muse_moe_w4a16_forward,
        repack_nvfp4_layer_in_place,
    )
    from sglang.kernels.ops.moe.muse_spark_post_expert_finalize_triton import (
        fused_post_expert_norm_weighted_sum,
    )
    from sglang.srt.environ import envs
    from sglang.srt.layers.quantization.marlin_utils_fp4 import (
        prepare_moe_nvfp4_layer_for_marlin,
    )

    if not envs.SGLANG_OPT_MUSE_SPARK_SM90_PREFILL_EXPERTS.get():
        return "disabled via env", ""
    dev = layer.w13_weight.device
    if dev.type != "cuda" or torch.cuda.get_device_capability(dev) != (9, 0):
        return "not SM90", ""
    if (
        layer.num_local_experts != 32
        or layer.hidden_size != 4096
        or layer.intermediate_size_per_partition != 4096
        or layer.top_k != 8
    ):
        return "shape != (E=32, H=4096, I=4096, topk=8)", ""
    if not muse_moe_w4a16_available():
        return "JIT build failed", ""

    try:
        mar_gs13 = (
            layer.w13_weight_scale_2[:, 0].contiguous()
            if layer.w13_weight_scale_2.ndim == 2
            else layer.w13_weight_scale_2.clone()
        )
        mar_layer = types.SimpleNamespace(
            w13_weight=layer.w13_weight.clone(),
            w13_weight_scale=layer.w13_weight_scale.clone(),
            w13_weight_scale_2=mar_gs13,
            w2_weight=layer.w2_weight.clone(),
            w2_weight_scale=layer.w2_weight_scale.clone(),
            w2_weight_scale_2=layer.w2_weight_scale_2.clone(),
            moe_runner_config=layer.moe_runner_config,
            intermediate_size_per_partition=layer.intermediate_size_per_partition,
            params_dtype=layer.params_dtype,
            use_marlin=True,
            num_experts=layer.num_experts,
            global_num_experts=layer.global_num_experts,
            num_local_experts=layer.num_local_experts,
            local_expert_offset=layer.local_expert_offset,
            hidden_size=layer.hidden_size,
            top_k=layer.top_k,
            _expert_map=layer._expert_map,
            _sm90_prefill_experts_min_tokens=float("inf"),
            _sm90_repacked=False,
        )
        from sglang.srt.layers.muse_spark.muse_spark_fp4_moe import (
            MuseSpark1xFp4Experts,
        )

        prepare_moe_nvfp4_layer_for_marlin(mar_layer, group_size=16)

        uni_layer = types.SimpleNamespace(
            w13_weight=layer.w13_weight.clone(),
            w13_weight_scale=layer.w13_weight_scale.clone(),
            w13_weight_scale_2=mar_gs13.clone(),
            w2_weight=layer.w2_weight.clone(),
            w2_weight_scale=layer.w2_weight_scale.clone(),
            w2_weight_scale_2=layer.w2_weight_scale_2.clone(),
        )
        repack_nvfp4_layer_in_place(uni_layer)
        get_tma_moe_workspace(dev)

        gen = torch.Generator().manual_seed(20261114)
        norm_w = torch.ones(4096, dtype=torch.bfloat16, device=dev) * 1.03
        nw1_f32 = norm_w.float().contiguous()
        eps = 1e-8

        detail = ""
        for m_test in (8, 48, 256, 2048):
            h = torch.randn(m_test, 4096, generator=gen).to(dev, torch.bfloat16)
            logits = torch.randn(m_test, layer.global_num_experts, generator=gen)
            sc_cpu, ids_cpu = torch.topk(logits.sigmoid(), 8, dim=-1)
            sc = (sc_cpu / sc_cpu.sum(dim=-1, keepdim=True)).to(dev, torch.float32)
            ids = ids_cpu.to(dev, torch.int32)
            if m_test == 48:
                ids[:40, 0] = layer.local_expert_offset
            eo_m, lids = MuseSpark1xFp4Experts._marlin_expert_outputs(
                mar_layer, h, sc, ids
            )
            ref = fused_post_expert_norm_weighted_sum(
                eo_m,
                sc,
                norm_weight=norm_w,
                eps=eps,
                weight_first=True,
                slot_expert_ids=lids,
            )
            got = muse_moe_w4a16_forward(
                hidden_states=h,
                local_topk_ids=lids,
                topk_scores=sc,
                w13_weight=uni_layer.w13_weight,
                w13_weight_scale=uni_layer.w13_weight_scale,
                gs13_gate=uni_layer._sm90_gs13_gate,
                gs13_up=uni_layer._sm90_gs13_up,
                w2_weight=uni_layer.w2_weight,
                w2_weight_scale=uni_layer.w2_weight_scale,
                gs2=uni_layer._sm90_gs2,
                nw1_fp32=nw1_f32,
                eps=eps,
            )
            err, detail = compare(
                stock=ref, ours=got, local=torch.ones_like(ref, dtype=torch.bool)
            )
            if err is not None:
                return f"TMA M={m_test}: {err}", ""
            if m_test == 8:
                cg = torch.cuda.CUDAGraph()
                with torch.cuda.graph(cg):
                    cg_out = muse_moe_w4a16_forward(
                        hidden_states=h,
                        local_topk_ids=lids,
                        topk_scores=sc,
                        w13_weight=uni_layer.w13_weight,
                        w13_weight_scale=uni_layer.w13_weight_scale,
                        gs13_gate=uni_layer._sm90_gs13_gate,
                        gs13_up=uni_layer._sm90_gs13_up,
                        w2_weight=uni_layer.w2_weight,
                        w2_weight_scale=uni_layer.w2_weight_scale,
                        gs2=uni_layer._sm90_gs2,
                        nw1_fp32=nw1_f32,
                        eps=eps,
                    )
                for _ in range(3):
                    cg.replay()
                torch.cuda.synchronize(dev)
                if not torch.equal(cg_out, got):
                    return "TMA CUDA graph replay mismatch", ""

        del mar_layer, uni_layer
        return None, detail
    except Exception as exc:
        return f"{type(exc).__name__}: {exc}", ""
