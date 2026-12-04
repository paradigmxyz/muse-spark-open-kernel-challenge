"""One-launch tiny expert-parallel route preparation for native Muse Marlin.

The pair-axis alignment adapts current stock moe_align_small_numel; it preserves
physical expert ordering and omits nonlocal routes before any score access.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _localize_routes_kernel(
    ids_ptr, scores_ptr, local_ids_ptr, weights_ptr,
    N: tl.constexpr, OFFSET: tl.constexpr, LOCAL_EXPERTS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    slot = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    ids = tl.load(ids_ptr + slot, slot < N, other=-1).to(tl.int32)
    local = ids - OFFSET
    live = (local >= 0) & (local < LOCAL_EXPERTS)
    scores = tl.load(scores_ptr + slot, slot < N, other=0).to(tl.float32)
    tl.store(local_ids_ptr + slot, tl.where(live, local, -1), slot < N)
    tl.store(weights_ptr + slot, scores, slot < N)


def localize_marlin_routes(topk_ids, topk_scores, local_offset, local_experts):
    """Fuse dtype conversion and contiguous-shard mapping before native align.

    Preserve every score, including inactive entries, and leave the native
    alignment kernel's ordering and padded blocks unchanged.
    """
    assert topk_ids.shape == topk_scores.shape
    assert topk_ids.is_contiguous() and topk_scores.is_contiguous()
    local = torch.empty_like(topk_ids, dtype=torch.int32)
    scores = torch.empty_like(topk_scores, dtype=torch.float32)
    n = topk_ids.numel()
    if n:
        _localize_routes_kernel[(triton.cdiv(n, 256),)](
            topk_ids, topk_scores, local, scores,
            N=n, OFFSET=local_offset, LOCAL_EXPERTS=local_experts, BLOCK=256,
        )
    return local, scores


@triton.jit
def _fused_localize_align_kernel(
    ids_ptr, scores_ptr, local_ptr, weights_ptr, sorted_ptr, experts_ptr, count_ptr,
    N: tl.constexpr, OFFSET: tl.constexpr, LOCAL_EXPERTS: tl.constexpr,
    BLOCK_M: tl.constexpr, NP: tl.constexpr,
):
    """One CTA handles localization plus stable padded alignment for <=64 slots."""
    slot = tl.arange(0, NP)
    ids = tl.load(ids_ptr + slot, slot < N, other=-1)
    local = ids - OFFSET
    live = (slot < N) & (local >= 0) & (local < LOCAL_EXPERTS)
    scores = tl.load(scores_ptr + slot, live, other=0).to(tl.float32)
    tl.store(local_ptr + slot, tl.where(live, local, -1).to(tl.int32), slot < N)
    tl.store(weights_ptr + slot, scores, slot < N)

    # Adapted from stock moe_align_small_numel's pair-axis formulation, with
    # localization folded in and inactive routes omitted before the histogram.
    same = (local[:, None] == local[None, :]) & live[:, None] & live[None, :]
    rank = tl.sum((same & (slot[None, :] < slot[:, None])).to(tl.int32), 1)
    population = tl.sum(same.to(tl.int32), 1)
    padded = tl.cdiv(population, BLOCK_M) * BLOCK_M
    representative = live & (rank == 0)
    smaller = (local[None, :] < local[:, None]) & representative[None, :]
    start = tl.sum(smaller.to(tl.int32) * padded[None, :], 1)
    total = tl.sum(tl.where(representative, padded, 0), 0)
    tl.store(count_ptr, total.to(tl.int32))
    tl.store(count_ptr + 1, 0)  # no inactive blocks remain

    block_start = slot * BLOCK_M
    owns_block = ((block_start[:, None] >= start[None, :])
                  & (block_start[:, None] < (start + padded)[None, :])
                  & representative[None, :])
    expert = tl.sum(owns_block.to(tl.int32) * local[None, :].to(tl.int32), 1)
    tl.store(experts_ptr + slot, expert, block_start < total)
    for chunk in range(tl.cdiv(total, NP)):
        index = chunk * NP + slot
        tl.store(sorted_ptr + index, N, index < total)
    # Fill and scatter may be assigned to different warps of this CTA.
    tl.debug_barrier()
    tl.store(sorted_ptr + start + rank, slot, live)


def localize_and_align_marlin_routes(topk_ids, topk_scores, local_offset,
                                     local_experts, block_size):
    """Bounded one-launch EP metadata preparation, with no host data inspection.

    Returns local IDs, FP32 scores, and native Marlin alignment tables. Every
    used expert block is active and physically sorted; count[1] is zero. Larger
    batches must use the native alignment fallback, avoiding quadratic spills.
    """
    assert topk_ids.shape == topk_scores.shape
    assert topk_ids.is_contiguous() and topk_scores.is_contiguous()
    n = topk_ids.numel()
    assert 0 < n <= 64
    assert block_size in (8, 16, 32, 48, 64)
    local = torch.empty_like(topk_ids, dtype=torch.int32)
    scores = torch.empty_like(topk_scores, dtype=torch.float32)
    sorted_ids = torch.empty(n * block_size, device=topk_ids.device, dtype=torch.int32)
    experts = torch.empty(n, device=topk_ids.device, dtype=torch.int32)
    count = torch.empty(2, device=topk_ids.device, dtype=torch.int32)
    _fused_localize_align_kernel[(1,)](
        topk_ids, topk_scores, local, scores, sorted_ids, experts, count,
        N=n, OFFSET=local_offset, LOCAL_EXPERTS=local_experts,
        BLOCK_M=block_size, NP=triton.next_power_of_2(max(n, 2)), num_warps=4,
    )
    return local, scores, (sorted_ids, experts, count)
