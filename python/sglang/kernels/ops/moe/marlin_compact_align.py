"""Map global routes and align local pairs for Muse's Marlin expert path.

Remote pairs retain -1 in the activation/finalisation mask, but do not occupy
Marlin blocks. All buffers are derived afresh from the current routing tensor.
"""

import torch
import triton
import triton.language as tl


def marlin_map_align_supported(topk_ids, expert_map, num_local_experts):
    return (
        expert_map is not None
        and topk_ids.is_cuda
        and expert_map.device == topk_ids.device
        and topk_ids.ndim == 2
        and topk_ids.dtype in (torch.int32, torch.int64)
        and expert_map.ndim == 1
        and expert_map.dtype == torch.int32
        and 0 < num_local_experts <= 64
        and 0 < topk_ids.shape[1] <= 32
        and topk_ids.numel() <= 4096
    )


@triton.jit
def _map_tiny(IDS, MAP, LOCAL, SORTED, EXPERTS, TOTAL,
              PAIRS: tl.constexpr, TOPK: tl.constexpr, E: tl.constexpr,
              MAP_SIZE: tl.constexpr, MAP_STRIDE: tl.constexpr,
              ROW_STRIDE: tl.constexpr, COL_STRIDE: tl.constexpr,
              BM: tl.constexpr, NP: tl.constexpr, NB: tl.constexpr):
    p = tl.arange(0, NP)
    ids = tl.load(IDS + (p // TOPK) * ROW_STRIDE + (p % TOPK) * COL_STRIDE,
                  p < PAIRS, other=-1).to(tl.int32)
    mapped = tl.load(MAP + ids * MAP_STRIDE,
                     (p < PAIRS) & (ids >= 0) & (ids < MAP_SIZE), other=-1)
    live = (p < PAIRS) & (mapped >= 0) & (mapped < E)
    local = tl.where(live, mapped, -1).to(tl.int32)
    tl.store(LOCAL + p, local, p < PAIRS)

    same = (local[:, None] == local[None, :]) & live[:, None] & live[None, :]
    rank = tl.sum((same & (p[None, :] < p[:, None])).to(tl.int32), axis=1)
    count = tl.sum(same.to(tl.int32), axis=1)
    padded = tl.cdiv(count, BM) * BM
    representative = live & (rank == 0)
    smaller = (local[None, :] < local[:, None]) & representative[None, :]
    start = tl.sum(tl.where(smaller, padded[None, :], 0), axis=1)
    total = tl.sum(tl.where(representative, padded, 0), axis=0)
    tl.store(TOTAL, total)

    b = tl.arange(0, NB)
    block_start = b * BM
    owner = ((block_start[:, None] >= start[None, :]) &
             (block_start[:, None] < (start + padded)[None, :]) &
             representative[None, :])
    expert = tl.sum(tl.where(owner, local[None, :], 0), axis=1)
    tl.store(EXPERTS + b, expert, block_start < total)
    # Fill and scatter share a CTA; a later-warp padding store must not
    # overwrite an earlier-warp real pair store.
    for step in range(tl.cdiv(total, NP)):
        offset = step * NP + p
        tl.store(SORTED + offset, PAIRS, offset < total)
    tl.debug_barrier()
    tl.store(SORTED + start + rank, p, live)


@triton.jit
def _map_group(IDS, MAP, LOCAL, ORDER, COUNTS,
               PAIRS: tl.constexpr, TOPK: tl.constexpr, E: tl.constexpr,
               MAP_SIZE: tl.constexpr, MAP_STRIDE: tl.constexpr,
               ROW_STRIDE: tl.constexpr, COL_STRIDE: tl.constexpr,
               BLOCK: tl.constexpr):
    e = tl.program_id(0)
    p = tl.arange(0, BLOCK)
    ids = tl.load(IDS + (p // TOPK) * ROW_STRIDE + (p % TOPK) * COL_STRIDE,
                  p < PAIRS, other=-1).to(tl.int32)
    mapped = tl.load(MAP + ids * MAP_STRIDE,
                     (p < PAIRS) & (ids >= 0) & (ids < MAP_SIZE), other=-1)
    live = (p < PAIRS) & (mapped >= 0) & (mapped < E)
    if e == 0:
        tl.store(LOCAL + p, tl.where(live, mapped, -1), p < PAIRS)
    match = live & (mapped == e)
    rank = tl.cumsum(match.to(tl.int32), axis=0) - 1
    tl.store(ORDER + e * PAIRS + rank, p, match)
    tl.store(COUNTS + e, tl.sum(match.to(tl.int32), axis=0))


@triton.jit
def _align_groups(ORDER, COUNTS, SORTED, EXPERTS, TOTAL,
                  PAIRS: tl.constexpr, E: tl.constexpr, EP: tl.constexpr,
                  BM: tl.constexpr, ROW_BLOCK: tl.constexpr, EXPERT_BLOCK: tl.constexpr):
    e = tl.program_id(0)
    experts = tl.arange(0, EP)
    counts = tl.load(COUNTS + experts, experts < E, other=0)
    padded_counts = tl.cdiv(counts, BM) * BM
    start = tl.sum(tl.where(experts < e, padded_counts, 0), axis=0)
    if e == 0:
        tl.store(TOTAL, tl.sum(padded_counts, axis=0))
    count = tl.load(COUNTS + e)
    padded = tl.cdiv(count, BM) * BM
    row = tl.arange(0, ROW_BLOCK)
    pair = tl.load(ORDER + e * PAIRS + row, row < count, other=PAIRS)
    tl.store(SORTED + start + row, pair, row < padded)
    block = tl.arange(0, EXPERT_BLOCK)
    tl.store(EXPERTS + start // BM + block, e, block < tl.cdiv(count, BM))


def marlin_map_and_align(topk_ids, expert_map, block_size, num_local_experts):
    """Return (local_ids, sorted_pairs, block_experts, padded_pair_count).

    Supports strided int32/int64 IDs and injective or repeated map entries.
    The caller uses a small local bank and at most 4096 routed pairs; larger
    prefill shapes retain the generic aligner to bound per-CTA scan work.
    """
    m, topk = topk_ids.shape
    pairs = m * topk
    local = torch.empty((m, topk), dtype=torch.int32, device=topk_ids.device)
    max_blocks = min(pairs, triton.cdiv(pairs, block_size) + num_local_experts)
    sorted_pairs = torch.empty(max_blocks * block_size, dtype=torch.int32, device=topk_ids.device)
    block_experts = torch.empty(max_blocks, dtype=torch.int32, device=topk_ids.device)
    total = torch.empty(1, dtype=torch.int32, device=topk_ids.device)
    if pairs == 0:
        total.zero_()
        return local, sorted_pairs, block_experts, total
    common = dict(PAIRS=pairs, TOPK=topk, E=num_local_experts,
                  MAP_SIZE=expert_map.numel(), MAP_STRIDE=expert_map.stride(0),
                  ROW_STRIDE=topk_ids.stride(0), COL_STRIDE=topk_ids.stride(1))
    if pairs <= 64:
        _map_tiny[(1,)](
            topk_ids, expert_map, local, sorted_pairs, block_experts, total,
            **common, BM=block_size, NP=triton.next_power_of_2(max(pairs, 2)),
            NB=triton.next_power_of_2(max(max_blocks, 2)), num_warps=4,
        )
    else:
        order = torch.empty((num_local_experts, pairs), dtype=torch.int32, device=topk_ids.device)
        counts = torch.empty(num_local_experts, dtype=torch.int32, device=topk_ids.device)
        _map_group[(num_local_experts,)](
            topk_ids, expert_map, local, order, counts, **common,
            BLOCK=triton.next_power_of_2(pairs), num_warps=4,
        )
        _align_groups[(num_local_experts,)](
            order, counts, sorted_pairs, block_experts, total, pairs, num_local_experts,
            triton.next_power_of_2(num_local_experts), block_size,
            ROW_BLOCK=triton.next_power_of_2(triton.cdiv(pairs, block_size) * block_size),
            EXPERT_BLOCK=triton.next_power_of_2(triton.cdiv(pairs, block_size)), num_warps=4,
        )
    return local, sorted_pairs, block_experts, total
