"""Fallback-guarded SM90 `humming` W4A16 NVFP4 MoE for Muse Spark."""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

logger = logging.getLogger(__name__)

# SM90 H200 tuned 4-bucket WGMMA schedule: (max_m, bm, w13_spec, w2_spec).
# spec = (bn, bk, wn, wk, stages, ctas, stream_k); all non-WS, FP32-accum.
_SCHEDULE = (
    (32, 8, (256, 128, 32, 64, 4, 2, True), (128, 128, 32, 64, 4, 2, False)),
    (256, 24, (256, 64, 32, 64, 4, 2, False), (256, 64, 32, 64, 4, 2, False)),
    (1536, 64, (256, 64, 32, 64, 4, 2, True), (256, 64, 32, 64, 4, 2, True)),
    (1 << 30, 128, (256, 64, 32, 64, 3, 1, True), (256, 64, 32, 64, 3, 1, True)),
)
_NATIVE_PARAMS = (
    "gate_up_proj", "down_proj", "gate_up_proj_weight_scale",
    "down_proj_weight_scale", "gate_up_proj_weight_scale_2", "down_proj_weight_scale_2",
)
_FP4_LUT_VALS = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)


@dataclass(frozen=True)
class _Entry:
    max_m: int
    bm: int
    k13: torch.Tensor
    k2: torch.Tensor


@dataclass(frozen=True)
class _Plan:
    entries: tuple[_Entry, ...]
    locks: torch.Tensor
    cfg_w13: Any
    cfg_w2: Any


_VERIFIED: dict[tuple[int, int, int, int], bool] = {}
_PLANS: dict[tuple[int, int, int, int], _Plan] = {}
_LOCKS: dict[int, torch.Tensor] = {}


def humming_moe_enabled() -> bool:
    if os.environ.get("SGLANG_MUSE_SM90_HUMMING", "1").strip().lower() in ("0", "false", "no", "off"):
        return False
    if torch.version.cuda is None or not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9:
        return False
    try:
        import humming  # noqa: F401
        from humming.kernel.humming import HummingKernel  # noqa: F401
        from humming.ops.utils import init_humming_launcher
        from humming.transform import transform_humming_tensors  # noqa: F401

        init_humming_launcher()
    except Exception as exc:
        logger.warning("[MuseHumming] humming init failed (%s: %s); fallback to Marlin.", type(exc).__name__, exc)
        return False
    ok = hasattr(torch.ops, "humming") and hasattr(torch.ops.humming, "launch_kernel")
    if not ok:
        logger.warning("[MuseHumming] launch_kernel op missing; fallback to Marlin.")
    return ok


def _clamp(dim: int, pref: int, lo: int) -> int:
    while pref > lo and (dim < pref or dim % pref != 0):
        pref //= 2
    return pref


def _tuning_dict(bm: int, spec: tuple, sn: int, sk: int, sms: int) -> dict[str, Any]:
    from humming.config import TuningConfig

    bn0, bk0, wn0, wk0, stages, ctas, stream_k = spec
    bn, bk = _clamp(sn, bn0, 64), _clamp(sk, bk0, 64)
    wn = max(16, (min(wn0, bn // 4) // 16) * 16)
    tc = TuningConfig(
        block_shape=(bm, bn, bk), warp_shape=(bm, wn, min(wk0, bk)),
        use_stream_k=stream_k, num_stages=max(3, stages), num_ctas_per_sm=ctas,
        use_warp_spec=False, use_tma=False, use_mbarrier=False,
    )
    d = json.loads(tc.to_str())
    d["num_sms"] = sms
    return d


def _layer_cfg(sn: int, sk: int, num_exp: int) -> Any:
    from humming import dtypes as hd
    from humming.config import LayerConfig, MmaType, WeightScale2Type, WeightScaleType

    return LayerConfig(
        shape_n=sn, shape_k=sk, num_experts=num_exp, b_dtype=hd.float4e2m1,
        a_dtype=hd.bfloat16, c_dtype=hd.bfloat16, bs_dtype=hd.float8e4m3,
        weight_scale_group_size=16, weight_scale_type=WeightScaleType.GROUP,
        weight_scale_2_type=WeightScale2Type.TENSOR, mma_type=MmaType.WGMMA,
    )


def _get_plan(dev: torch.device, num_local: int, sn: int, sk: int) -> _Plan:
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    key = (dev_idx, num_local, sn, sk)
    if key in _PLANS:
        return _PLANS[key]
    from humming.config import ComputeConfig, GemmType
    from humming.kernel.humming import HummingKernel

    sms = int(torch.cuda.get_device_properties(dev).multi_processor_count)
    cfg13, cfg2 = _layer_cfg(2 * sn, sk, num_local), _layer_cfg(sk, sn, num_local)
    comp_json = ComputeConfig(gemm_type=GemmType.INDEXED, use_f16_accum=False).to_str()
    j13, j2 = cfg13.to_str(), cfg2.to_str()

    # Main-thread batched prepare_kernels (race-free) with rank-parity stagger so
    # even ranks compile w13 while odd ranks compile w2 in parallel across the node.
    t13 = [[i, i + 1, _tuning_dict(bm, s13, 2 * sn, sk, sms)] for i, (_mm, bm, s13, _s2) in enumerate(_SCHEDULE)]
    t2 = [[i, i + 1, _tuning_dict(bm, s2, sk, sn, sms)] for i, (_mm, bm, _s13, s2) in enumerate(_SCHEDULE)]
    if (dev_idx & 1) == 0:
        r13 = HummingKernel.prepare_kernels(j13, comp_json, t13)
        r2 = HummingKernel.prepare_kernels(j2, comp_json, t2)
    else:
        r2 = HummingKernel.prepare_kernels(j2, comp_json, t2)
        r13 = HummingKernel.prepare_kernels(j13, comp_json, t13)

    entries = tuple(
        _Entry(
            mm,
            bm,
            torch.tensor([0, 1 << 30, int(r13[4 * i + 2]), int(r13[4 * i + 3])], dtype=torch.int64, device="cpu"),
            torch.tensor([0, 1 << 30, int(r2[4 * i + 2]), int(r2[4 * i + 3])], dtype=torch.int64, device="cpu"),
        )
        for i, (mm, bm, _, _) in enumerate(_SCHEDULE)
    )
    locks = _LOCKS.get(dev_idx)
    if locks is None:
        locks = torch.zeros((max(16384, sms * 16),), dtype=torch.int32, device=dev)
        _LOCKS[dev_idx] = locks
    plan = _Plan(entries, locks, cfg13, cfg2)
    _PLANS[key] = plan
    return plan


def _repack(layer: nn.Module, plan: _Plan):
    from humming.transform import transform_humming_tensors

    s2_13 = layer.gate_up_proj_weight_scale_2
    s2_13 = s2_13[:, 0] if s2_13.dim() == 2 else s2_13
    w13 = transform_humming_tensors(plan.cfg_w13, {
        "weight": layer.gate_up_proj.data.view(torch.int32).contiguous(),
        "weight_scale": layer.gate_up_proj_weight_scale.data.contiguous(),
        "weight_scale_2": s2_13.data.to(torch.float32).contiguous(),
    })
    w2 = transform_humming_tensors(plan.cfg_w2, {
        "weight": layer.down_proj.data.view(torch.int32).contiguous(),
        "weight_scale": layer.down_proj_weight_scale.data.contiguous(),
        "weight_scale_2": layer.down_proj_weight_scale_2.data.to(torch.float32).contiguous(),
    })
    return w13, w2


def _exec_gemms(
    x: torch.Tensor, local_ids: torch.Tensor, entry: _Entry, locks: torch.Tensor,
    w13: tuple[torch.Tensor, ...], w2: tuple[torch.Tensor, ...],
    num_local: int, sn: int, sk: int, scratch: Any = None, check: bool = False,
    prealigned: Any = None,
) -> torch.Tensor:
    from sgl_kernel import moe_align_block_size as sgl_align
    from sglang.kernels.ops.activation.activation import silu_and_mul

    m, topk = x.shape[0], local_ids.shape[1]
    g1n, bm, nb, numel = 2 * sn, entry.bm, num_local + 1, m * topk
    if prealigned is not None and prealigned[0] == bm:
        s_ids, e_ids, n_post, cumsum = prealigned[1], prealigned[2], prealigned[3], prealigned[4]
    else:
        mp = numel * bm if numel < nb else numel + nb * (bm - 1)
        mp = ((mp + bm - 1) // bm) * bm
        mb = mp // bm + 4
        if (
            scratch is not None and m <= scratch.align_max_m
            and mp <= scratch.sorted_ids.numel() and mb <= scratch.expert_ids.numel()
            and nb + 1 <= scratch.cumsum.numel()
        ):
            s_ids, e_ids = scratch.sorted_ids[:mp], scratch.expert_ids[:mb]
            n_post, cumsum = scratch.num_post[:1], scratch.cumsum[: nb + 1]
        else:
            dev = x.device
            s_ids = torch.empty((mp,), dtype=torch.int32, device=dev)
            e_ids = torch.empty((mb,), dtype=torch.int32, device=dev)
            n_post = torch.empty((1,), dtype=torch.int32, device=dev)
            cumsum = torch.empty((nb + 1,), dtype=torch.int32, device=dev)

        # CRITICAL EP8 FIX: ignore_invalid_expert=True skips -1 remote experts.
        sgl_align(local_ids, nb, bm, s_ids, e_ids, n_post, cumsum, True, True)
    if scratch is not None and m <= scratch.cache_max_m:
        c2, c13 = scratch.cache2[:numel], scratch.cache13
    else:
        c2 = torch.empty((numel, sn), device=x.device, dtype=x.dtype)
        c13 = torch.empty((numel * max(g1n, sk),), device=x.device, dtype=x.dtype)
    c1, c3 = c13[: numel * g1n].view(numel, g1n), c13[: numel * sk].view(numel, sk)

    torch.ops.humming.launch_kernel(
        entry.k13, x, w13[0], w13[1], w13[2], None, None, None, c1,
        s_ids, e_ids, n_post, None, locks, topk, 0, check,
    )
    silu_and_mul(c1, c2, expert_ids=local_ids.view(-1), expert_step=1)
    torch.ops.humming.launch_kernel(
        entry.k2, c2, w2[0], w2[1], w2[2], None, None, None, c3,
        s_ids, e_ids, n_post, None, locks, 1, 0, check,
    )
    return c3.view(m, topk, sk)


def _dequant_nvfp4_expert(
    w_u8: torch.Tensor, scale: torch.Tensor, scale2: torch.Tensor, lut: torch.Tensor
) -> torch.Tensor:
    b = w_u8.view(torch.uint8)
    lo = lut[(b & 0x0F).to(torch.int64)]
    hi = lut[(b >> 4).to(torch.int64)]
    vals = torch.stack((lo, hi), dim=-1).reshape(b.shape[0], b.shape[1] * 2)
    s1 = scale.to(torch.float32).repeat_interleave(16, dim=-1)[:, : vals.shape[1]]
    return vals * s1 * float(scale2.reshape(-1)[0].item())


def _verify_layer1(layer: nn.Module, plan: _Plan, hw13: dict, hw2: dict) -> tuple[bool, str]:
    """Pure-PyTorch FP4 reference check (0 Marlin JIT, ~25 MiB temp VRAM)."""
    dev = layer.gate_up_proj.device
    nl, sn, sk, topk = (
        int(layer.num_local_experts), int(layer.intermediate_size_per_partition),
        int(layer.hidden_size), int(layer.top_k),
    )
    m = 8
    gen = torch.Generator(device=dev).manual_seed(20261119)
    x = torch.randn((m, sk), generator=gen, device=dev, dtype=torch.bfloat16)
    ids = torch.full((m, topk), -1, device=dev, dtype=torch.int32)
    test_experts = [0] if nl == 1 else [0, nl - 1]
    for r in range(m):
        ids[r, 0] = test_experts[r % len(test_experts)]

    lut = torch.tensor(_FP4_LUT_VALS, device=dev, dtype=torch.float32)
    s2_13 = layer.gate_up_proj_weight_scale_2
    s2_13 = s2_13[:, 0] if s2_13.dim() == 2 else s2_13
    ref_rows = torch.empty((m, sk), device=dev, dtype=torch.float32)
    for e_idx in test_experts:
        rows = [r for r in range(m) if int(ids[r, 0].item()) == e_idx]
        w13_f = _dequant_nvfp4_expert(
            layer.gate_up_proj.data[e_idx],
            layer.gate_up_proj_weight_scale.data[e_idx],
            s2_13.data[e_idx],
            lut,
        )
        w2_f = _dequant_nvfp4_expert(
            layer.down_proj.data[e_idx],
            layer.down_proj_weight_scale.data[e_idx],
            layer.down_proj_weight_scale_2.data[e_idx],
            lut,
        )
        g1 = x[rows].float() @ w13_f.t()
        act = (torch.nn.functional.silu(g1[:, :sn]) * g1[:, sn:]).to(torch.bfloat16).float()
        ref_rows[rows] = act @ w2_f.t()
    if not torch.isfinite(ref_rows).all():
        return False, "fp4 ref non-finite"

    w13t = (hw13["weight"], hw13["weight_scale"], hw13["weight_scale_2"])
    w2t = (hw2["weight"], hw2["weight_scale"], hw2["weight_scale_2"])
    min_cos, max_rel, bms = 1.0, 0.0, []
    bn = float(ref_rows.norm().item())
    for e in plan.entries:
        hc3 = _exec_gemms(x, ids, e, plan.locks, w13t, w2t, nl, sn, sk, check=True)
        hv = hc3[:, 0, :].float()
        if not torch.isfinite(hv).all():
            return False, f"bm={e.bm} non-finite"
        if bn < 1e-6:
            if float((hv - ref_rows).abs().max().item()) > 1e-3:
                return False, f"bm={e.bm} non-zero vs zero ref"
        else:
            cos = float(torch.nn.functional.cosine_similarity(hv.reshape(1, -1), ref_rows.reshape(1, -1)).item())
            rel = float((hv - ref_rows).norm().item() / bn)
            min_cos, max_rel = min(min_cos, cos), max(max_rel, rel)
            if cos < 0.999 or rel > 0.05:
                return False, f"bm={e.bm} cos={cos:.6f} rel={rel:.4f}"
        bms.append(e.bm)

    # Verify all-(-1) zero-local-expert EP8 safety (num_post == 0).
    _exec_gemms(
        x[:4].contiguous(), torch.full((4, topk), -1, device=dev, dtype=torch.int32),
        plan.entries[0], plan.locks, w13t, w2t, nl, sn, sk, check=True,
    )
    torch.cuda.synchronize(dev)
    return True, f"bms={bms} min_cos={min_cos:.6f} max_rel={max_rel:.5f} all_neg1=ok"


def try_process_weights_for_humming(quant_method: Any, layer: nn.Module) -> bool:
    if not humming_moe_enabled():
        return False
    if (
        getattr(layer, "params_dtype", None) != torch.bfloat16
        or not getattr(layer.moe_runner_config, "is_gated", False)
        or getattr(layer, "inference_moe_w13_interleaved", False)
        or getattr(quant_method.quant_config, "group_size", 0) != 16
        or not layer.gate_up_proj.is_cuda
    ):
        return False
    dev = layer.gate_up_proj.device
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    nl, sn, sk = int(layer.num_local_experts), int(layer.intermediate_size_per_partition), int(layer.hidden_size)
    if sn % 128 != 0 or sk % 128 != 0 or nl <= 0:
        return False
    key = (dev_idx, nl, sn, sk)
    if _VERIFIED.get(key) is False:
        return False
    try:
        plan = _get_plan(dev, nl, sn, sk)
        hw13, hw2 = _repack(layer, plan)
        if key not in _VERIFIED:
            ok, msg = _verify_layer1(layer, plan, hw13, hw2)
            _VERIFIED[key] = ok
            if not ok:
                logger.warning("[MuseHumming] Layer-1 parity FAILED (%s); fallback to Marlin.", msg)
                return False
            logger.info("[MuseHumming] Layer-1 parity PASS (E=%d I=%d H=%d %s); SM90 Humming active.", nl, sn, sk, msg)
        for a, t in (
            ("w13_weight", hw13["weight"]), ("w13_weight_scale", hw13["weight_scale"]),
            ("w13_weight_scale_2", hw13["weight_scale_2"]), ("w2_weight", hw2["weight"]),
            ("w2_weight_scale", hw2["weight_scale"]), ("w2_weight_scale_2", hw2["weight_scale_2"]),
        ):
            setattr(layer, a, nn.Parameter(t.contiguous(), requires_grad=False))
        for native in _NATIVE_PARAMS:
            if native in layer._parameters:
                del layer._parameters[native]
            elif hasattr(layer, native):
                delattr(layer, native)
        layer._use_humming, layer._humming_plan = True, plan
        return True
    except Exception as exc:
        _VERIFIED[key] = False
        logger.warning("[MuseHumming] Fallback to Marlin (%s: %s)", type(exc).__name__, exc)
        return False


def prealign_humming_tokens(
    layer: nn.Module, local_topk_ids: torch.Tensor
) -> tuple[int, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, bool] | None:
    """Run sgl_kernel.moe_align_block_size on side_stream using the main static scratch slot."""
    plan: _Plan | None = getattr(layer, "_humming_plan", None)
    if plan is None or not local_topk_ids.is_cuda or local_topk_ids.shape[0] == 0:
        return None
    from sgl_kernel import moe_align_block_size as sgl_align
    from sglang.kernels.ops.moe.muse_spark_moe_finalize_sm90 import get_marlin_scratch

    local_ids = (
        local_topk_ids
        if local_topk_ids.dtype == torch.int32 and local_topk_ids.is_contiguous()
        else local_topk_ids.to(torch.int32).contiguous()
    )
    m, topk = local_ids.shape
    sn, sk, nl = layer.intermediate_size_per_partition, layer.hidden_size, layer.num_local_experts
    entry = plan.entries[-1]
    for c in plan.entries:
        if m <= c.max_m:
            entry = c
            break
    bm, nb, numel = entry.bm, nl + 1, m * topk
    mp = numel * bm if numel < nb else numel + nb * (bm - 1)
    mp = ((mp + bm - 1) // bm) * bm
    mb = mp // bm + 4
    scratch = get_marlin_scratch(
        local_ids.device, num_tokens=m, top_k=topk, size_n=sn, size_k=sk,
        num_local_experts=nl, dtype=torch.bfloat16, use_main_slot=True,
    )
    used_scratch = (
        scratch is not None and m <= scratch.align_max_m
        and mp <= scratch.sorted_ids.numel() and mb <= scratch.expert_ids.numel()
        and nb + 1 <= scratch.cumsum.numel()
    )
    if used_scratch:
        s_ids, e_ids = scratch.sorted_ids[:mp], scratch.expert_ids[:mb]
        n_post, cumsum = scratch.num_post[:1], scratch.cumsum[: nb + 1]
    else:
        dev = local_ids.device
        s_ids = torch.empty((mp,), dtype=torch.int32, device=dev)
        e_ids = torch.empty((mb,), dtype=torch.int32, device=dev)
        n_post = torch.empty((1,), dtype=torch.int32, device=dev)
        cumsum = torch.empty((nb + 1,), dtype=torch.int32, device=dev)
    sgl_align(local_ids, nb, bm, s_ids, e_ids, n_post, cumsum, True, True)
    return (bm, s_ids, e_ids, n_post, cumsum, used_scratch)


def run_humming_expert_outputs(
    layer: nn.Module,
    hidden_states: torch.Tensor,
    local_topk_ids: torch.Tensor,
    *,
    prealigned: Any = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    from sglang.kernels.ops.moe.muse_spark_moe_finalize_sm90 import get_marlin_scratch

    plan: _Plan = layer._humming_plan
    m, sk = hidden_states.shape
    topk, sn, nl = local_topk_ids.shape[1], layer.intermediate_size_per_partition, layer.num_local_experts
    entry = plan.entries[-1]
    for c in plan.entries:
        if m <= c.max_m:
            entry = c
            break
    scratch = (
        get_marlin_scratch(
            hidden_states.device, num_tokens=m, top_k=topk, size_n=sn, size_k=sk,
            num_local_experts=nl, dtype=hidden_states.dtype,
        ) if hidden_states.is_cuda else None
    )
    out = _exec_gemms(
        hidden_states, local_topk_ids, entry, plan.locks,
        (layer.w13_weight, layer.w13_weight_scale, layer.w13_weight_scale_2),
        (layer.w2_weight, layer.w2_weight_scale, layer.w2_weight_scale_2),
        nl, sn, sk, scratch=scratch, check=False, prealigned=prealigned,
    )
    return out, local_topk_ids
