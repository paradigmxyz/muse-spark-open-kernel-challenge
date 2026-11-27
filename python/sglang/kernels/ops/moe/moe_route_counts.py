"""Per-expert route histogram of one MoE layer, accumulated across forward passes."""

from typing import Optional

import torch
import triton
import triton.language as tl

_BLOCK = 4096


@triton.jit
def _accumulate_route_counts_kernel(
    ids_ptr,
    counts_ptr,
    bound_ptr,
    num_routes,
    num_experts,
    TOP_K: tl.constexpr,
    HAS_BOUND: tl.constexpr,
    BLOCK: tl.constexpr,
    NUM_BINS: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = offs < num_routes
    if HAS_BOUND:
        live = live & (offs < tl.load(bound_ptr) * TOP_K)
    ids = tl.load(ids_ptr + offs, mask=live, other=-1)
    live = live & (ids >= 0) & (ids < num_experts)
    # Block-local histogram first: one global atomic per touched expert, not per route.
    hist = tl.histogram(tl.where(live, ids, 0), NUM_BINS, mask=live)
    bins = tl.arange(0, NUM_BINS)
    tl.atomic_add(counts_ptr + bins, hist, mask=hist > 0, sem="relaxed")


def accumulate_route_counts(
    topk_ids: torch.Tensor,
    counts: torch.Tensor,
    num_valid_tokens: Optional[torch.Tensor] = None,
) -> None:
    """``counts[e] += #routes to e`` (int32; ids outside [0, E) skipped) over the first
    ``num_valid_tokens`` rows (int32 device scalar; None: all). Integer atomics: deterministic."""
    assert topk_ids.dtype == torch.int32 and topk_ids.is_contiguous()
    assert counts.dtype == torch.int32 and counts.is_contiguous()
    num_routes = topk_ids.numel()
    if num_routes == 0:
        return
    _accumulate_route_counts_kernel[(triton.cdiv(num_routes, _BLOCK),)](
        topk_ids,
        counts,
        num_valid_tokens if num_valid_tokens is not None else counts,
        num_routes,
        counts.numel(),
        TOP_K=topk_ids.shape[-1],
        HAS_BOUND=num_valid_tokens is not None,
        BLOCK=_BLOCK,
        NUM_BINS=triton.next_power_of_2(counts.numel()),
    )
