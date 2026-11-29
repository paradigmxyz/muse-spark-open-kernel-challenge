"""Startup fallbacks and multi-rank self-tests for Muse Spark custom paths."""

from __future__ import annotations

import gc
import logging
from typing import Any, Callable, List, Optional

import torch

from sglang.kernels.ops.communication import muse_spark_all_gather as large_projection
from sglang.srt.layers import layernorm_sp
from sglang.srt.layers.communication.muse_spark_gemm_ag import (
    gemm_ag,
    reserve_projection_workspace,
)
from sglang.srt.runtime_context import get_parallel

logger = logging.getLogger(__name__)

_MIN_IDENTICAL_SHARE = 0.95
_MAX_RELATIVE_DIFFERENCE = 1.0 / 16
_large_projection_checked = False
_decode_checks_done = False


def _describe(error: BaseException) -> str:
    logger.warning("Startup fallback after %s", type(error).__name__, exc_info=error)
    return f"{type(error).__name__}: {error}"[:300]


def _first_failure(report: Optional[str]) -> Optional[str]:
    tp_group = get_parallel().tp_group
    if tp_group.world_size == 1:
        return report
    for rank, failure in enumerate(tp_group.all_gather_object(report)):
        if failure is not None:
            return f"rank {rank}: {failure}"
    return None


def _rel_l2(got: torch.Tensor, want: torch.Tensor) -> float:
    return (
        (got.float() - want.float()).norm() / want.float().norm().clamp_min(1e-30)
    ).item()


def _stream_us(fn: Callable[[], Any], device: torch.device, iters: int = 30) -> float:
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    for _ in range(4):
        fn()
    torch.cuda.synchronize(device)
    ev0.record()
    for _ in range(iters):
        fn()
    ev1.record()
    torch.cuda.synchronize(device)
    return ev0.elapsed_time(ev1) * (1000.0 / iters)


def _finalize_token_cap(
    *,
    name: str,
    failure: Optional[str],
    local_cap: int,
    disable_fn: Callable[[str], None],
    set_cap_fn: Callable[[int], None],
) -> None:
    import torch.distributed as dist

    tp_group = get_parallel().tp_group
    rank = tp_group.rank_in_group
    failure = _first_failure(failure)
    if failure is not None:
        disable_fn(f"startup check failed, {failure}")
        if rank == 0:
            logger.warning("%s: OFF (%s)", name, failure)
        return
    cap_t = torch.tensor([int(local_cap)], dtype=torch.int32)
    dist.all_reduce(cap_t, op=dist.ReduceOp.MIN, group=tp_group.cpu_group)
    agreed = int(cap_t.item())
    if agreed <= 0:
        disable_fn("separate path faster")
        if rank == 0:
            logger.info("%s: OFF (separate path faster)", name)
    else:
        set_cap_fn(agreed)
        if rank == 0:
            logger.info("%s: ON up to %d tokens", name, agreed)


def _log_row_split() -> None:
    if get_parallel().tp_rank != 0:
        return
    if layernorm_sp.layernorm_sp_enabled():
        logger.info("Row split prefill: ON")
    elif not get_parallel().enable_layernorm_sp:
        logger.info("Row split prefill: OFF (not requested)")
    else:
        logger.warning(
            "Row split prefill: OFF (%s)",
            layernorm_sp.sp_disabled_reason() or "not supported",
        )


def _switch_prefill_paths_off(*, model: torch.nn.Module, reason: str) -> List[str]:
    from sglang.kernels.ops.communication.muse_spark_all_reduce_norm_residual import (
        ar_norm_off_reason,
        disable_ar_norm_fusion,
    )
    from sglang.kernels.ops.communication.muse_spark_marlin_finalize_ar import (
        disable_marlin_finalize_ar,
        marlin_finalize_ar_off_reason,
    )
    from sglang.srt.layers.muse_spark.muse_spark_fp4_moe import MuseSpark1xFp4Experts

    switched = []
    if marlin_finalize_ar_off_reason() is None:
        disable_marlin_finalize_ar(reason)
        switched.append("SM90 MoE finalize+AR fusion")
    if ar_norm_off_reason() is None:
        disable_ar_norm_fusion(reason)
        switched.append("SM90 AR+Norm fusion")
    if layernorm_sp.layernorm_sp_enabled():
        layernorm_sp.disable_layernorm_sp(reason)
        switched.append("the row split")
    if large_projection.large_projection_off_reason() is None:
        large_projection.disable_large_projection(reason)
        switched.append("the split projections")
    sm90_layers = [
        m
        for m in model.modules()
        if isinstance(m, MuseSpark1xFp4Experts)
        and not getattr(m, "_sm90_repacked", False)
        and m._sm90_prefill_experts_min_tokens != float("inf")
    ]
    for experts in sm90_layers:
        experts._sm90_prefill_experts_min_tokens = float("inf")
    if sm90_layers:
        switched.append("the SM90 expert kernel")
    return switched


def _release_prefill_graphs(backend: Any) -> None:
    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
        CustomAllReduceV2,
    )
    from sglang.srt.model_executor.runner_utils.pool import (
        set_global_graph_memory_pool,
    )
    from sglang.srt.platforms import current_platform

    current_platform.synchronize()
    if backend is not None:
        backend.cleanup()
        current_platform.synchronize()
    del backend
    comm = get_parallel().tp_group.ca_comm
    if isinstance(comm, CustomAllReduceV2):
        comm._graph_inputs.clear()
    set_global_graph_memory_pool(None)
    gc.collect()
    current_platform.empty_cache()


def build_prefill_runner(
    build: Callable[[], Any], *, is_draft_worker: bool, model: torch.nn.Module
) -> Any:
    if is_draft_worker:
        return build()
    runner = failure = None
    try:
        runner = build()
    except Exception as error:
        failure = _describe(error)
    failure = _first_failure(failure)
    if failure is not None:
        import sys
        scg = sys.modules.get("sglang.kernels.ops.communication.sp_collective_gemm")
        local_has_wg = bool(
            scg is not None
            and (getattr(scg, "_wg_ok", False) is not False or getattr(scg, "_wg_rep", None))
        )
        if any(get_parallel().tp_group.all_gather_object(local_has_wg)):
            if get_parallel().tp_rank == 0:
                logger.warning("Prefill capture failed on %s; retrying with SP reduce-scatter CE fallback", failure)
            if scg is None:
                from sglang.kernels.ops.communication import sp_collective_gemm as scg
            scg._wg_ok = False
            scg._wg_rep.clear()
            backend = runner.backend if runner is not None else None
            runner = None
            _release_prefill_graphs(backend)
            failure = None
            try:
                runner = build()
            except Exception as error:
                failure = _describe(error)
            failure = _first_failure(failure)
    if failure is not None:
        reason = f"prefill graph capture failed on {failure}"
        switched = _switch_prefill_paths_off(model=model, reason=reason)
        if not switched:
            raise RuntimeError(reason)
        if get_parallel().tp_rank == 0:
            logger.warning(
                "Prefill graph capture failed on %s; capturing again without %s",
                failure,
                ", ".join(switched),
            )
        _log_large_projection()
        backend = runner.backend if runner is not None else None
        runner = None
        _release_prefill_graphs(backend)
        runner = build()
    _log_row_split()
    return runner


def _log_large_projection() -> None:
    if get_parallel().tp_rank != 0:
        return
    reason = large_projection.large_projection_off_reason()
    if reason is None:
        logger.info("Split projections to %d rows: ON", large_projection.MAX_TOKENS)
    else:
        logger.warning(
            "Split projections to %d rows: OFF (%s)",
            large_projection.MAX_TOKENS,
            reason,
        )


def reserve_large_projection_workspace(comm: Any, n: int) -> None:
    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
        CustomAllReduceV2,
    )

    if (
        not isinstance(comm, CustomAllReduceV2)
        or large_projection.large_projection_off_reason() is not None
    ):
        return
    size_before = comm.max_push_size
    had_multicast = comm.has_multicast
    failure = None
    try:
        reserve_projection_workspace(comm, n)
    except Exception as error:
        failure = _describe(error)
    if failure is None and comm.max_push_size == size_before:
        return
    if failure is None and had_multicast and not comm.has_multicast:
        failure = "the larger push plane has no multicast mapping"
    failure = _first_failure(failure)
    if failure is None:
        return
    large_projection.disable_large_projection(f"push workspace, {failure}")
    comm.max_push_size = size_before
    comm.max_size = max(comm.max_pull_size, size_before)
    comm._init_workspace()
    _log_large_projection()


def _compare_large_projection(*, comm: Any, moe: Any) -> Optional[str]:
    from sglang.srt.layers.quantization.unquant import bf16_gemm_dispatch

    generator = torch.Generator().manual_seed(1234)
    full = large_projection.MAX_TOKENS
    small = large_projection.SMALL_PROJECTION_MAX_TOKENS + 1
    mismatch = None
    compared = 0
    for weight in (moe.pre_expert_proj.weight, moe.post_expert_proj.weight):
        for rows in (full, full, small):
            x = torch.randn(rows, weight.shape[1], generator=generator).to(weight)
            if not large_projection.gemm_ag_supported(comm, x, weight):
                continue
            got = gemm_ag(comm, x, weight).float()
            want = bf16_gemm_dispatch(x, weight, None).float()
            diff = (got - want).abs()
            identical = (diff == 0).float().mean().item()
            relative = (diff.max() / want.abs().max()).item()
            compared += 1
            if mismatch is None and not (
                identical >= _MIN_IDENTICAL_SHARE
                and relative <= _MAX_RELATIVE_DIFFERENCE
            ):
                mismatch = (
                    f"{rows}x{weight.shape[0]}: {identical:.4f} identical, "
                    f"max rel diff {relative:.4f}"
                )
    return mismatch if compared else "the communicator does not take these projections"


def _check_large_projection(model: torch.nn.Module) -> None:
    global _large_projection_checked
    if _large_projection_checked:
        return
    _large_projection_checked = True
    tp_group = get_parallel().tp_group
    if (
        not torch.cuda.is_available()
        or torch.cuda.get_device_capability() != (9, 0)
        or tp_group.world_size == 1
        or large_projection.large_projection_off_reason() is not None
    ):
        return
    from sglang.srt.models.muse_spark import MuseSpark1xMoE

    moe = next(
        (
            m
            for m in model.modules()
            if isinstance(m, MuseSpark1xMoE) and m.pre_expert_proj is not None
        ),
        None,
    )
    if moe is None:
        return
    try:
        with torch.no_grad():
            failure = _compare_large_projection(comm=tp_group.ca_comm, moe=moe)
    except Exception as error:
        failure = _describe(error)
    failure = _first_failure(failure)
    if failure is not None:
        large_projection.disable_large_projection(f"startup comparison, {failure}")
    _log_large_projection()


def _check_ag_norm_fusion(model: torch.nn.Module) -> None:
    from sglang.kernels.ops.communication.muse_spark_all_gather_norm_residual import (
        all_gather_norm_residual,
        all_gather_norm_residual_supported,
        disable_ag_norm_fusion,
    )
    from sglang.srt.layers.communication.muse_spark_gemm_ag import gemm_local
    from sglang.srt.models.muse_spark import MuseSpark1xMoE

    tp_group = get_parallel().tp_group
    if (
        not torch.cuda.is_available()
        or torch.cuda.get_device_capability() != (9, 0)
        or tp_group.world_size == 1
    ):
        return
    comm = tp_group.ca_comm
    moe = next(
        (
            m
            for m in model.modules()
            if isinstance(m, MuseSpark1xMoE)
            and m.post_expert_proj is not None
            and m.unpool_gather_boundary is not None
        ),
        None,
    )
    if moe is None or not moe.unpool_gather_boundary.jit_selected():
        return
    failure = None
    try:
        with torch.no_grad():
            for rows in (8, 32):
                if not all_gather_norm_residual_supported(
                    comm=comm, num_tokens=rows, hidden_size=moe.hidden_size
                ):
                    continue
                g = torch.Generator().manual_seed(4321 + rows)
                dev = moe.post_expert_proj.weight.device
                x = torch.randn(rows, moe.expert_hidden_size, generator=g).to(
                    dev, torch.bfloat16
                )
                stream = torch.randn(rows, moe.hidden_size, generator=g).to(
                    dev, torch.float32
                )
                got_a, got_s = all_gather_norm_residual(
                    comm,
                    gemm_local(comm, x, moe.post_expert_proj.weight),
                    stream,
                    **moe.unpool_gather_boundary.jit_kernel_kwargs(),
                )
                want_a, want_s, _ = moe.unpool_gather_boundary(
                    stream,
                    gemm_ag(comm, x, moe.post_expert_proj.weight),
                    branch_dtype=torch.bfloat16,
                )
                if not (_rel_l2(got_a, want_a) < 1e-3 and _rel_l2(got_s, want_s) < 1e-4):
                    failure = f"rows={rows} mismatch"
                    break
    except Exception as error:
        failure = _describe(error)
    failure = _first_failure(failure)
    if failure is not None:
        disable_ag_norm_fusion(f"startup check failed, {failure}")
        if tp_group.rank_in_group == 0:
            logger.warning("SM90 AG+Norm fusion: OFF (%s)", failure)
    elif tp_group.rank_in_group == 0:
        logger.info("SM90 AG+Norm fusion: ON")


def _check_ar_norm_fusion(model: torch.nn.Module) -> None:
    from sglang.kernels.ops.communication.muse_spark_all_reduce_norm_residual import (
        all_reduce_norm_residual,
        all_reduce_norm_residual_supported,
        disable_ar_norm_fusion,
        set_ar_norm_max_tokens,
    )
    from sglang.srt.distributed.communication_op import (
        tensor_model_parallel_all_reduce,
    )
    from sglang.srt.environ import envs
    from sglang.srt.models.muse_spark import MuseSpark1xDecoderLayer

    tp_group = get_parallel().tp_group
    dec_layer = next(
        (
            m
            for m in model.modules()
            if isinstance(m, MuseSpark1xDecoderLayer)
            and m._fused_attn_boundary.jit_selected()
        ),
        None,
    )
    if (
        not envs.SGLANG_OPT_MUSE_SPARK_SM90_AR_NORM_FUSION.get()
        or not torch.cuda.is_available()
        or torch.cuda.get_device_capability()[0] < 9
        or tp_group.world_size not in (4, 8)
        or dec_layer is None
    ):
        disable_ar_norm_fusion("disabled or unsupported")
        return
    comm = tp_group.ca_comm
    max_cfg = int(envs.SGLANG_MUSE_SPARK_SM90_AR_NORM_MAX_TOKENS.get())
    set_ar_norm_max_tokens(max_cfg)
    h_dim = dec_layer.self_attn.o_proj.output_size
    if not all_reduce_norm_residual_supported(comm=comm, num_tokens=8, hidden_size=h_dim):
        disable_ar_norm_fusion("push multicast workspace unavailable")
        return

    device = torch.device("cuda", torch.cuda.current_device())
    rank = tp_group.rank_in_group
    local_cap, failure = 0, None
    try:
        with torch.no_grad():
            kw = dec_layer._fused_attn_boundary.jit_kernel_kwargs()
            for rows in (8, 32, 128):
                if not all_reduce_norm_residual_supported(
                    comm=comm, num_tokens=rows, hidden_size=h_dim
                ):
                    continue
                gp = torch.Generator().manual_seed(8100 + rank * 41 + rows)
                gs = torch.Generator().manual_seed(8200 + rows)
                part = torch.randn(rows, h_dim, generator=gp).to(device, torch.bfloat16)
                s_in = torch.randn(rows, h_dim, generator=gs).to(device, torch.float32)
                got_o, got_s = all_reduce_norm_residual(comm, part, s_in, **kw)
                full_b = tensor_model_parallel_all_reduce(part.clone())
                want_o, want_s, _ = dec_layer._fused_attn_boundary(
                    s_in, full_b, branch_dtype=torch.bfloat16, router_dtype=None
                )
                if not (
                    _rel_l2(got_o, want_o) < 1e-3
                    and _rel_l2(got_s, want_s) < 1e-4
                    and torch.isfinite(got_o).all()
                ):
                    failure = f"rows={rows} accuracy mismatch"
                    break
                if rows == 8:
                    cg = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(cg):
                        cg_o, cg_s = all_reduce_norm_residual(comm, part, s_in, **kw)
                    cg.replay()
                    torch.cuda.synchronize(device)
                    eg_o, eg_s = all_reduce_norm_residual(comm, part, s_in, **kw)
                    if not (torch.equal(cg_o, eg_o) and torch.equal(cg_s, eg_s)):
                        failure = "CUDA graph replay mismatch"
                        break
            if failure is None:
                for t_b in (8, 32, 64, 128, 256):
                    if t_b > max_cfg or not all_reduce_norm_residual_supported(
                        comm=comm, num_tokens=t_b, hidden_size=h_dim
                    ):
                        break
                    gp = torch.Generator().manual_seed(8600 + rank * 23 + t_b)
                    gs = torch.Generator().manual_seed(8700 + t_b)
                    part = torch.randn(t_b, h_dim, generator=gp).to(
                        device, torch.bfloat16
                    )
                    s_in = torch.randn(t_b, h_dim, generator=gs).to(
                        device, torch.float32
                    )
                    f_us = _stream_us(
                        lambda: all_reduce_norm_residual(comm, part, s_in, **kw), device
                    )
                    s_us = _stream_us(
                        lambda: dec_layer._fused_attn_boundary(
                            s_in,
                            tensor_model_parallel_all_reduce(part.clone()),
                            branch_dtype=torch.bfloat16,
                            router_dtype=None,
                        ),
                        device,
                    )
                    if f_us < s_us * 1.03:
                        local_cap = t_b
                    else:
                        break
    except Exception as error:
        failure, local_cap = _describe(error), 0

    _finalize_token_cap(
        name="SM90 AR+Norm fusion",
        failure=failure,
        local_cap=local_cap,
        disable_fn=disable_ar_norm_fusion,
        set_cap_fn=set_ar_norm_max_tokens,
    )


def _check_marlin_finalize_ar(model: torch.nn.Module) -> None:
    """Validate SM90 fused MoE finalize + CustomAllReduceV2 push AR (both TMA-MoE & Marlin/BF16)."""
    from sglang.kernels.ops.communication.muse_spark_marlin_finalize_ar import (
        disable_marlin_finalize_ar,
        marlin_finalize_ar_supported,
        marlin_finalize_push_ar,
        set_marlin_finalize_ar_max_tokens,
    )
    from sglang.kernels.ops.moe.muse_moe_w4a16_sm90 import muse_moe_w4a16_forward
    from sglang.kernels.ops.moe.muse_spark_post_expert_finalize_triton import (
        fused_post_expert_norm_weighted_sum,
    )
    from sglang.srt.distributed.communication_op import (
        tensor_model_parallel_all_reduce,
    )
    from sglang.srt.environ import envs
    from sglang.srt.layers.muse_spark.muse_spark_fp4_moe import MuseSpark1xFp4Experts

    tp_group = get_parallel().tp_group
    if not envs.SGLANG_OPT_MUSE_SPARK_SM90_FINALIZE_AR.get():
        disable_marlin_finalize_ar("disabled via env")
        return
    if (
        not torch.cuda.is_available()
        or torch.cuda.get_device_capability()[0] < 9
        or tp_group.world_size not in (4, 8)
    ):
        disable_marlin_finalize_ar("unsupported topology")
        return

    comm = tp_group.ca_comm
    max_cfg = min(int(envs.SGLANG_MUSE_SPARK_SM90_FINALIZE_AR_MAX_TOKENS.get()), 256)
    set_marlin_finalize_ar_max_tokens(max_cfg)
    if not marlin_finalize_ar_supported(comm, 8, 4096):
        disable_marlin_finalize_ar("push multicast workspace unavailable")
        return

    device = torch.device("cuda", torch.cuda.current_device())
    rank = tp_group.rank_in_group
    local_cap, failure = 0, None
    tma_layer = next(
        (
            m
            for m in model.modules()
            if isinstance(m, MuseSpark1xFp4Experts) and getattr(m, "_sm90_repacked", False)
        ),
        None,
    )
    try:
        with torch.no_grad():
            norm_w = torch.ones(4096, dtype=torch.bfloat16, device=device) * 1.03
            nw_f32 = norm_w.float().contiguous()
            for rows in (8, 32, 128, 256):
                if rows > max_cfg or not marlin_finalize_ar_supported(comm, rows, 4096):
                    continue
                g = torch.Generator().manual_seed(9100 + rank * 37 + rows)
                eo = torch.randn(rows, 8, 4096, generator=g).to(device, torch.bfloat16)
                sc = torch.full((rows, 8), 0.125, dtype=torch.float32, device=device)
                lids = torch.randint(-4, 32, (rows, 8), generator=g).to(device, torch.int32)
                got = marlin_finalize_push_ar(comm, eo, sc, lids, norm_w, 1e-8, True)
                part = fused_post_expert_norm_weighted_sum(
                    eo, sc, norm_weight=norm_w, eps=1e-8, weight_first=True, slot_expert_ids=lids
                )
                want = tensor_model_parallel_all_reduce(part.clone())
                if not (_rel_l2(got, want) < 2e-3 and torch.isfinite(got).all()):
                    failure = f"marlin_push_ar rows={rows} accuracy mismatch"
                    break

                if tma_layer is not None:
                    gs = torch.Generator().manual_seed(9400 + rows)
                    x_sh = torch.randn(rows, 4096, generator=gs).to(device, torch.bfloat16)
                    tma_loc = muse_moe_w4a16_forward(
                        hidden_states=x_sh,
                        local_topk_ids=lids,
                        topk_scores=sc,
                        w13_weight=tma_layer.w13_weight,
                        w13_weight_scale=tma_layer.w13_weight_scale,
                        gs13_gate=tma_layer._sm90_gs13_gate,
                        gs13_up=tma_layer._sm90_gs13_up,
                        w2_weight=tma_layer.w2_weight,
                        w2_weight_scale=tma_layer.w2_weight_scale,
                        gs2=tma_layer._sm90_gs2,
                        nw1_fp32=nw_f32,
                        eps=1e-8,
                    )
                    tma_want = tensor_model_parallel_all_reduce(tma_loc.clone())
                    tma_got = muse_moe_w4a16_forward(
                        hidden_states=x_sh,
                        local_topk_ids=lids,
                        topk_scores=sc,
                        w13_weight=tma_layer.w13_weight,
                        w13_weight_scale=tma_layer.w13_weight_scale,
                        gs13_gate=tma_layer._sm90_gs13_gate,
                        gs13_up=tma_layer._sm90_gs13_up,
                        w2_weight=tma_layer.w2_weight,
                        w2_weight_scale=tma_layer.w2_weight_scale,
                        gs2=tma_layer._sm90_gs2,
                        nw1_fp32=nw_f32,
                        eps=1e-8,
                        push_ar_comm=comm,
                    )
                    if not (
                        (tma_want.float().norm().item() == 0.0 and tma_got.float().norm().item() == 0.0)
                        or (_rel_l2(tma_got, tma_want) < 2e-3 and torch.isfinite(tma_got).all())
                    ):
                        failure = f"tma_push_ar rows={rows} accuracy mismatch"
                        break
                    if rows == 8:
                        cg = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(cg):
                            cg_tma = muse_moe_w4a16_forward(
                                hidden_states=x_sh,
                                local_topk_ids=lids,
                                topk_scores=sc,
                                w13_weight=tma_layer.w13_weight,
                                w13_weight_scale=tma_layer.w13_weight_scale,
                                gs13_gate=tma_layer._sm90_gs13_gate,
                                gs13_up=tma_layer._sm90_gs13_up,
                                w2_weight=tma_layer.w2_weight,
                                w2_weight_scale=tma_layer.w2_weight_scale,
                                gs2=tma_layer._sm90_gs2,
                                nw1_fp32=nw_f32,
                                eps=1e-8,
                                push_ar_comm=comm,
                            )
                        cg.replay()
                        torch.cuda.synchronize(device)
                        if not torch.equal(cg_tma, tma_got):
                            failure = "tma_push_ar CUDA graph replay mismatch"
                            break
                local_cap = rows
    except Exception as error:
        failure, local_cap = _describe(error), 0

    _finalize_token_cap(
        name="SM90 MoE finalize+AR fusion",
        failure=failure,
        local_cap=local_cap,
        disable_fn=disable_marlin_finalize_ar,
        set_cap_fn=set_marlin_finalize_ar_max_tokens,
    )


def ensure_decode_startup_checks(model_runner: Any) -> None:
    global _decode_checks_done
    if _decode_checks_done or model_runner.is_draft_worker:
        return
    architectures = model_runner.model_config.hf_config.architectures
    if architectures and layernorm_sp.is_muse_spark_architecture(architectures[0]):
        _decode_checks_done = True
        _check_large_projection(model_runner.model)
        _check_ag_norm_fusion(model_runner.model)
        _check_ar_norm_fusion(model_runner.model)
        _check_marlin_finalize_ar(model_runner.model)


def before_prefill_capture(runner: Any) -> None:
    model_runner = runner.model_runner
    if model_runner.is_draft_worker:
        return
    ensure_decode_startup_checks(model_runner)
    layernorm_sp.startup_self_test(runner)
