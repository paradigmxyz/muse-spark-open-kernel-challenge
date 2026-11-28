from __future__ import annotations

import os
from typing import TYPE_CHECKING, Callable, Optional, Sequence

import torch

from sglang.kernels.jit.utils import cache_once, is_arch_support_pdl, load_jit
from sglang.srt.utils import is_cuda

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_MAX_ROUTES_PER_JOB = 32
_ACT_STAGE_K, _ACT_ROW_ELEMS = 256, 264
WGMMA_JOB_ROUTES = 128
_MAX_LOCAL_EXPERTS = 1024
_ROUTE_ONE_CTA_MAX_SLOTS = 4096
_ROUTE_MAX_CTAS = 128


@cache_once
def _jit_module(kernel: str, use_pdl: bool) -> Module:
    pdl = "true" if use_pdl else "false"
    swapab = kernel == "swapab"
    return load_jit(
        f"moe_wna16_marlin_{kernel}", pdl, cuda_files=[f"gemm/marlin_moe/moe_wna16_marlin_{kernel}.cuh"],
        cuda_wrappers=[
            ("route", f"host::marlin_routed::route<{_MAX_ROUTES_PER_JOB if swapab else WGMMA_JOB_ROUTES}>"),
            *([("moe", f"host::marlin_swapab::moe<{pdl}>")] if swapab else [
                ("gemm1", f"host::marlin_wgmma::gemm<true, {pdl}>"), ("gemm2", f"host::marlin_wgmma::gemm<false, {pdl}>")
            ])])


@cache_once
def _whole_gpu() -> bool:
    from sglang.srt.runtime_context import get_context, get_disagg

    if get_context().is_config_namespace_published("disagg") and (get_disagg().enable_pdmux):
        return False
    mps_percentage = os.getenv("CUDA_MPS_ACTIVE_THREAD_PERCENTAGE")
    return mps_percentage is None or float(mps_percentage) >= 100


@cache_once
def moe_wna16_marlin_routed_supported(
    device_index: int, hidden_size: int, intermediate_size: int, num_local_experts: int) -> bool:
    return (
        is_cuda() and torch.cuda.get_device_capability(device_index)[0] == 9 and _whole_gpu()
        and (hidden_size | intermediate_size) % 256 == 0 and 0 < num_local_experts <= _MAX_LOCAL_EXPERTS)


def _route(
    module: Module, max_routes_per_job: int, topk_ids: torch.Tensor, num_local_experts: int, *,
    expert_map: Optional[torch.Tensor] = None, local_ids_out: Optional[torch.Tensor] = None,
    num_owned: Optional[int] = None, replicas: Optional[torch.Tensor] = None, rank: int = 0,
    adapt: Optional[torch.Tensor] = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    num_slots = topk_ids.numel()
    device = topk_ids.device
    cta_counts = None
    if num_slots > _ROUTE_ONE_CTA_MAX_SLOTS and replicas is None:
        grid = min(_ROUTE_MAX_CTAS, -(-num_slots // 1024))
        cta_counts = torch.empty(grid * num_local_experts, dtype=torch.int32, device=device)
    route_slots = torch.empty(num_slots, dtype=torch.int32, device=device)
    jobs = torch.empty((num_local_experts + num_slots // max_routes_per_job + 1, 4), dtype=torch.int32, device=device)
    num_jobs = torch.empty(1, dtype=torch.int32, device=device)
    ready = torch.empty(jobs.shape[0] + 2, dtype=torch.int32, device=device)
    module.route(
        topk_ids.reshape(-1), route_slots, jobs, num_jobs, num_local_experts, expert_map,
        local_ids_out.reshape(-1) if local_ids_out is not None else None, ready, cta_counts,
        num_owned or num_local_experts, replicas, rank, adapt)
    return route_slots, jobs, num_jobs, ready


def moe_wna16_marlin_swapab_route(
    local_topk_ids: torch.Tensor, num_local_experts: int, expert_map: Optional[torch.Tensor] = None,
    local_ids_out: Optional[torch.Tensor] = None, replicas: Optional[torch.Tensor] = None, rank: int = 0,
    adapt: Optional[torch.Tensor] = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _route(
        _jit_module("swapab", is_arch_support_pdl()), _MAX_ROUTES_PER_JOB, local_topk_ids, num_local_experts,
        expert_map=expert_map, local_ids_out=local_ids_out, replicas=replicas, rank=rank, adapt=adapt)


def moe_wna16_marlin_swapab(
    hidden_states: torch.Tensor, local_topk_ids: torch.Tensor, w13: torch.Tensor, w13_scale: torch.Tensor,
    w13_global_scale: torch.Tensor, w2: torch.Tensor, w2_scale: torch.Tensor, w2_global_scale: torch.Tensor,
    num_local_experts: int, expert_map: Optional[torch.Tensor] = None, local_ids_out: Optional[torch.Tensor] = None,
    replicas: Optional[torch.Tensor] = None, rank: int = 0,
    adapt: Optional[torch.Tensor] = None, route_plan: Optional[tuple[torch.Tensor, ...]] = None) -> torch.Tensor:
    module = _jit_module("swapab", is_arch_support_pdl())
    num_tokens, hidden_size = hidden_states.shape
    top_k = local_topk_ids.shape[1]
    num_slots = num_tokens * top_k
    route_slots, jobs, num_jobs, ready = route_plan or moe_wna16_marlin_swapab_route(
        local_topk_ids, num_local_experts, expert_map, local_ids_out, replicas, rank, adapt)
    staged = hidden_states.new_empty((num_slots, hidden_size // _ACT_STAGE_K * _ACT_ROW_ELEMS))
    act = hidden_states.new_empty((num_slots, w2.shape[1] * 16 // _ACT_STAGE_K * _ACT_ROW_ELEMS))
    out = hidden_states.new_empty((num_slots, hidden_size))
    module.moe(
        hidden_states, staged, act, out, w13, w13_scale, w13_global_scale, w2, w2_scale, w2_global_scale,
        route_slots, jobs, num_jobs, ready, top_k)
    return out.view(num_tokens, top_k, hidden_size)


def moe_wna16_marlin_wgmma(
    hidden_states: torch.Tensor, local_topk_ids: torch.Tensor, w13: torch.Tensor, w13_scale: torch.Tensor,
    w13_global_scale: torch.Tensor, w2: torch.Tensor, w2_scale: torch.Tensor, w2_global_scale: torch.Tensor,
    num_local_experts: int, stages: Optional[Sequence[torch.Tensor]] = None, expert_map: Optional[torch.Tensor] = None,
    local_ids_out: Optional[torch.Tensor] = None, input_ready: Optional[torch.cuda.Event] = None,
    scatter: Optional[tuple[torch.Tensor, int]] = None, stage_copy: Optional[Callable[[], None]] = None,
) -> Optional[torch.Tensor]:
    module = _jit_module("wgmma", is_arch_support_pdl())
    num_tokens, hidden_size = hidden_states.shape
    top_k = local_topk_ids.shape[1]
    intermediate_size = w2.shape[1] * 16
    num_slots = num_tokens * top_k
    device = hidden_states.device

    route_slots, jobs, num_jobs, ready = _route(
        module, WGMMA_JOB_ROUTES, local_topk_ids, num_local_experts, expert_map=expert_map,
        local_ids_out=local_ids_out, num_owned=stage_copy and w13.shape[0])
    if input_ready is not None:
        torch.cuda.current_stream().wait_event(input_ready)
    act = torch.empty((num_slots, intermediate_size), dtype=hidden_states.dtype, device=device)
    if stage_copy:
        stage_copy()
    module.gemm1(
        hidden_states, act, w13, w13_scale, w13_global_scale, route_slots, jobs, num_jobs, ready[0:1], top_k,
        hidden_size, 2 * intermediate_size, *(stages[:3] if stages is not None else (None, None, None)), None, 0,
        stage_copy is not None)
    gemm2_args = (
        w2, w2_scale, w2_global_scale, route_slots, jobs, num_jobs, ready[1:2], top_k, intermediate_size, hidden_size,
        *(stages[3:] if stages is not None else (None, None, None)))
    if scatter is not None:
        module.gemm2(act, None, *gemm2_args, *scatter, False)
        return None
    out = torch.empty((num_slots, hidden_size), dtype=hidden_states.dtype, device=device)
    module.gemm2(act, out, *gemm2_args, None, 0, False)
    return out.view(num_tokens, top_k, hidden_size)
