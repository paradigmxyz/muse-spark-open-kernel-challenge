"""``expert_map[topk_ids]`` and ``moe_align_block_size`` in one launch.

Under expert parallelism Marlin's MoE path maps the router's global expert ids to local
ones and aligns them: several launches before GEMM1. This single-CTA kernel does
both. Its buckets hold their routes in route order, so the layout is the same on every
call; the CUDA align, from 65 routes, orders them by atomics.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Tuple

import torch
import triton

from sglang.kernels.jit.utils import (
    cache_once,
    is_hip_runtime,
    is_musa_runtime,
    load_jit,
    make_cpp_args,
)
from sglang.kernels.ops.moe.moe_align import align_padded_capacity

if TYPE_CHECKING:
    from tvm_ffi.module import Module

# The kernel's limits: one CTA of 1,024 threads over up to four chunks of routes, 64
# buckets of shared counts. route_align.cuh checks the same numbers.
MAX_ROUTES = 4096
MAX_BUCKETS = 64
MAX_BLOCK_SIZE = 64
MAX_GLOBAL_EXPERTS = 256
_CHUNK_ROUTES = 1024

Routing = Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]


@cache_once
def _jit_module(chunks: int) -> Module:
    args = make_cpp_args(chunks)
    return load_jit(
        "moe_route_align",
        *args,
        cuda_files=["moe/route_align.cuh"],
        cuda_wrappers=[("route_align", f"MoeRouteAlign<{args}>::run")],
    )


def can_route_align(
    topk_ids: torch.Tensor,
    expert_map: Optional[torch.Tensor],
    *,
    num_local_experts: int,
    block_size: int,
) -> bool:
    """Whether the kernel covers this call: an expert map, within its limits, on CUDA."""
    return (
        expert_map is not None
        and 1 <= topk_ids.numel() <= MAX_ROUTES
        and expert_map.numel() <= MAX_GLOBAL_EXPERTS
        and num_local_experts + 1 <= MAX_BUCKETS
        and block_size <= MAX_BLOCK_SIZE
        and not is_hip_runtime()
        and not is_musa_runtime()
    )


def build_route_align_kernels() -> None:
    """Build the kernel's instantiations for 1, 2 and 4 chunks, in that order."""
    for chunks in (1, 2, 4):
        _jit_module(chunks)


def route_chunks(numel: int) -> int:
    """Which of the kernel's instantiations a call runs: chunks of 1,024 routes."""
    if numel <= _CHUNK_ROUTES:
        return 1
    return 2 if numel <= 2 * _CHUNK_ROUTES else 4


def route_align(
    topk_ids: torch.Tensor,
    expert_map: torch.Tensor,
    *,
    num_global_experts: int,
    num_local_experts: int,
    block_size: int,
) -> Routing:
    """(local_ids, sorted_token_ids, expert_ids, num_tokens_post_padded) as
    ``expert_map[topk_ids]`` and ``moe_align_block_size(local_ids, block_size,
    num_global_experts)`` give them, below num_tokens_post_padded."""
    topk_ids = topk_ids.to(torch.int32).contiguous()
    device = topk_ids.device
    capacity = align_padded_capacity(topk_ids.numel(), num_global_experts, block_size)
    sorted_ids = torch.empty((capacity,), dtype=torch.int32, device=device)
    expert_ids = torch.empty(
        (triton.cdiv(capacity, block_size),), dtype=torch.int32, device=device
    )
    num_tokens_post_pad = torch.empty((1,), dtype=torch.int32, device=device)
    local_ids = torch.empty_like(topk_ids)
    _jit_module(route_chunks(topk_ids.numel())).route_align(
        topk_ids,
        expert_map,
        local_ids,
        sorted_ids,
        expert_ids,
        num_tokens_post_pad,
        block_size,
        num_local_experts + 1,
    )
    return local_ids, sorted_ids, expert_ids, num_tokens_post_pad


def _routes_equal(ours: Routing, ref: Routing, block_size: int) -> bool:
    """Whether two routings agree on every field SiLU, the norm and Marlin read."""
    n = int(ours[3][0])
    if not torch.equal(ours[0], ref[0]) or n != int(ref[3][0]):
        return False
    blocks = n // block_size
    if not torch.equal(ours[2][:blocks], ref[2][:blocks]):
        return False
    bucket = (ours[2][:blocks].long() + 1).repeat_interleave(block_size) << 32
    return torch.equal(
        bucket + ours[1][:n].long(),
        torch.sort(bucket + ref[1][:n].long()).values,
    )
