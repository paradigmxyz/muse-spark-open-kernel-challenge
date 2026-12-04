"""Build Marlin block tables directly for a contiguous shard of experts."""

import torch
import triton
import triton.language as tl


@triton.jit
def _align_local_routes(
    ids, local_ids, slots, experts, padded_count, shard_start,
    N: tl.constexpr, E: tl.constexpr, M: tl.constexpr,
    ROUTES: tl.constexpr, BINS: tl.constexpr, BLOCK_LANES: tl.constexpr,
):
    expert = tl.program_id(0)
    lane = tl.arange(0, ROUTES)
    local = tl.load(ids + lane, lane < N, other=-1).to(tl.int32) - shard_start
    valid = (lane < N) & (local >= 0) & (local < E)
    # Reserve an in-range bucket so a padded or remote lane cannot count
    # toward a local expert when the histogram is lowered on small tiles.
    count = tl.histogram(tl.where(valid, local, E), BINS)
    bins = tl.arange(0, BINS)
    blocks = tl.where(bins < E, tl.cdiv(count, M), 0)
    first_block = tl.sum(tl.where(bins < expert, blocks, 0), 0)
    if expert == 0:
        tl.store(local_ids + lane, tl.where(valid, local, -1), lane < N)
        tl.store(padded_count, tl.sum(blocks, 0) * M)

    belongs = valid & (local == expert)
    rows = tl.sum(belongs.to(tl.int32), 0)
    if rows > 0:
        row = tl.cumsum(belongs.to(tl.int32), 0) - 1
        tl.store(slots + first_block * M + row, lane, belongs)
        used_blocks = tl.cdiv(rows, M)
        tl.store(experts + first_block + lane, expert, lane < used_blocks)
        tail = tl.arange(0, BLOCK_LANES)
        tl.store(slots + first_block * M + rows + tail, N, tail < used_blocks * M - rows)


def align_local_routes(ids, shard_start, local_experts, block_size):
    """Return a local ID for each route and padded blocks for owned routes only."""
    ids = ids.contiguous()
    n = ids.numel()
    # Each occupied expert adds at most M-1 padding slots. Even if every
    # route belongs to this rank, the two bounds below cover the table.
    capacity = min(n * block_size, n + local_experts * (block_size - 1))
    device = ids.device
    local_ids = torch.empty_like(ids, dtype=torch.int32)
    slots = torch.empty((capacity,), device=device, dtype=torch.int32)
    experts = torch.empty((triton.cdiv(capacity, block_size),), device=device, dtype=torch.int32)
    padded_count = torch.empty((1,), device=device, dtype=torch.int32)
    _align_local_routes[(local_experts,)](
        ids, local_ids, slots, experts, padded_count, shard_start, n, local_experts, block_size,
        triton.next_power_of_2(n), triton.next_power_of_2(local_experts + 1),
        triton.next_power_of_2(block_size),
    )
    return local_ids, slots, experts, padded_count
