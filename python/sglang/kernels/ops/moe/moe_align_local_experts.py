"""Triton moe_align_block_size over this rank's experts only.

Under expert parallelism most of a token's top-k routes land on other ranks.
``moe_align_block_size`` still sorts every route over the global expert count
and pads the remote ones into blocks the MoE GEMM then skips. This aligner
takes global ``topk_ids``, keeps only routes into the local expert range and
pads each local expert's routes to its own block size, so the GEMM schedule
holds no remote work. One program per local expert; every program recounts
the (small) route list, so no global atomics or second pass.

Output layout matches ``moe_align_block_size``: ``sorted_token_ids`` holds
flat route indices padded with ``num_routes``, ``expert_ids`` holds one local
expert id per block, and ``num_tokens_post_padded`` is int32 ``[padded]``.
Two tile groups are optional: experts with at most ``split_threshold`` routes
go to the first block size, the busier ones to the second. The groups are
disjoint, so the GEMM runs once per group into the same output rows.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import torch
import triton
import triton.language as tl

# Each program holds the whole route list in registers; prefill chunks exceed this.
MAX_ROUTES = 8192
MAX_LOCAL_EXPERTS = 64


@triton.jit
def _write_segment(
    own,
    sorted_ptr,
    experts_ptr,
    base,
    count,
    expert,
    N,
    BM: tl.constexpr,
    NP: tl.constexpr,
    NQ: tl.constexpr,
    NB: tl.constexpr,
):
    p = tl.arange(0, NP)
    q = tl.arange(0, NQ)
    n_pad = tl.cdiv(count, BM) * BM
    # The padding fill and the scatter below touch the same rows; the barrier
    # keeps a lagging warp's fill from overwriting a scattered route.
    tl.store(sorted_ptr + base + q, N, mask=q < n_pad)
    tl.debug_barrier()
    rank = tl.cumsum(own.to(tl.int32), axis=0) - 1
    tl.store(sorted_ptr + base + rank, p, mask=own)
    b = tl.arange(0, NB)
    tl.store(experts_ptr + base // BM + b, expert, mask=b < n_pad // BM)


@triton.jit
def _align_local_experts_kernel(
    ids_ptr,
    local_ids_ptr,
    sorted_a_ptr,
    experts_a_ptr,
    count_a_ptr,
    sorted_b_ptr,
    experts_b_ptr,
    count_b_ptr,
    N,
    OFFSET: tl.constexpr,
    E: tl.constexpr,
    BM_A: tl.constexpr,
    BM_B: tl.constexpr,
    CUT: tl.constexpr,
    TWO_TILES: tl.constexpr,
    NP: tl.constexpr,
    NQ: tl.constexpr,
    NB_A: tl.constexpr,
    NB_B: tl.constexpr,
):
    expert = tl.program_id(0)
    p = tl.arange(0, NP)
    in_range = p < N
    ids = tl.load(ids_ptr + p, mask=in_range, other=-1) - OFFSET
    valid = in_range & (ids >= 0) & (ids < E)
    if expert == 0:
        tl.store(local_ids_ptr + p, tl.where(valid, ids, -1), mask=in_range)
    own = valid & (ids == expert)
    count = tl.sum(own.to(tl.int32), axis=0)

    # Every program derives the same segment bases from the same counts.
    base_a = count * 0
    base_b = count * 0
    total_a = count * 0
    total_b = count * 0
    for e in tl.static_range(E):
        c = tl.sum((valid & (ids == e)).to(tl.int32), axis=0)
        if TWO_TILES:
            pad_a = tl.where(c <= CUT, tl.cdiv(c, BM_A) * BM_A, 0)
            pad_b = tl.where(c > CUT, tl.cdiv(c, BM_B) * BM_B, 0)
        else:
            pad_a = tl.cdiv(c, BM_A) * BM_A
            pad_b = c * 0
        base_a += tl.where(expert > e, pad_a, 0)
        base_b += tl.where(expert > e, pad_b, 0)
        total_a += pad_a
        total_b += pad_b
    if expert == 0:
        tl.store(count_a_ptr, total_a)
        if TWO_TILES:
            tl.store(count_b_ptr, total_b)

    if count > 0:
        if TWO_TILES:
            if count > CUT:
                _write_segment(
                    own, sorted_b_ptr, experts_b_ptr, base_b, count, expert,
                    N, BM_B, NP, NQ, NB_B,
                )
            else:
                _write_segment(
                    own, sorted_a_ptr, experts_a_ptr, base_a, count, expert,
                    N, BM_A, NP, NQ, NB_A,
                )
        else:
            _write_segment(
                own, sorted_a_ptr, experts_a_ptr, base_a, count, expert,
                N, BM_A, NP, NQ, NB_A,
            )


def moe_align_local_experts_supported(
    *, num_routes: int, num_local_experts: int
) -> bool:
    return (
        0 < num_routes <= MAX_ROUTES and 0 < num_local_experts <= MAX_LOCAL_EXPERTS
    )


def _group_buffers(
    num_routes: int, num_local_experts: int, block_size: int, device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # Every expert pads to at most block_size - 1 extra rows.
    capacity = min(
        num_routes * block_size, num_routes + num_local_experts * (block_size - 1)
    )
    sorted_ids = torch.empty((capacity,), dtype=torch.int32, device=device)
    expert_ids = torch.empty(
        (triton.cdiv(capacity, block_size),), dtype=torch.int32, device=device
    )
    num_post = torch.empty((1,), dtype=torch.int32, device=device)
    return sorted_ids, expert_ids, num_post


def moe_align_local_experts(
    topk_ids: torch.Tensor,
    *,
    local_expert_offset: int,
    num_local_experts: int,
    block_sizes: Tuple[int, ...],
    split_threshold: Optional[int] = None,
) -> Tuple[
    torch.Tensor, List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]]
]:
    """Align routes into local experts [offset, offset + num_local_experts).

    Returns ``(local_topk_ids, groups)``: ``local_topk_ids`` is ``topk_ids``
    shifted to local ids with -1 for remote routes, and each group is
    ``(sorted_token_ids, expert_ids, num_tokens_post_padded, block_size)``.
    ``block_sizes`` is one block size, or two with ``split_threshold``: experts
    with more routes than the threshold take the second size.
    """
    if len(block_sizes) not in (1, 2) or (len(block_sizes) == 2) != (
        split_threshold is not None
    ):
        raise ValueError("pass one block size, or two with split_threshold")
    ids = topk_ids.to(torch.int32).contiguous().view(-1)
    num_routes = ids.numel()
    if not moe_align_local_experts_supported(
        num_routes=num_routes, num_local_experts=num_local_experts
    ):
        raise ValueError(
            f"{num_routes} routes over {num_local_experts} local experts exceeds "
            f"the aligner's limits ({MAX_ROUTES}, {MAX_LOCAL_EXPERTS})"
        )
    device = ids.device
    local_ids = torch.empty_like(ids)
    groups = [
        _group_buffers(num_routes, num_local_experts, bm, device) for bm in block_sizes
    ]
    two_tiles = len(block_sizes) == 2
    bm_a = block_sizes[0]
    bm_b = block_sizes[1] if two_tiles else block_sizes[0]
    sorted_a, experts_a, count_a = groups[0]
    sorted_b, experts_b, count_b = groups[1] if two_tiles else groups[0]
    np_ = triton.next_power_of_2(num_routes)
    max_bm = max(block_sizes)
    _align_local_experts_kernel[(num_local_experts,)](
        ids,
        local_ids,
        sorted_a,
        experts_a,
        count_a,
        sorted_b,
        experts_b,
        count_b,
        N=num_routes,
        OFFSET=local_expert_offset,
        E=num_local_experts,
        BM_A=bm_a,
        BM_B=bm_b,
        CUT=split_threshold if two_tiles else 0,
        TWO_TILES=two_tiles,
        NP=np_,
        NQ=triton.next_power_of_2(num_routes + max_bm - 1),
        NB_A=triton.next_power_of_2(triton.cdiv(num_routes, bm_a)),
        NB_B=triton.next_power_of_2(triton.cdiv(num_routes, bm_b)),
        num_warps=4 if np_ <= 1024 else 8,
    )
    local_topk_ids = local_ids.view(topk_ids.shape)
    return local_topk_ids, [
        (sorted_ids, expert_ids, num_post, bm)
        for (sorted_ids, expert_ids, num_post), bm in zip(groups, block_sizes)
    ]


__all__ = [
    "MAX_LOCAL_EXPERTS",
    "MAX_ROUTES",
    "moe_align_local_experts",
    "moe_align_local_experts_supported",
]
