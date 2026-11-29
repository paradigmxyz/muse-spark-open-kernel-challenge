"""Stable local expert positions without sorting route slots."""

import torch
import triton
import triton.language as tl


@triton.jit
def _chunk_positions(
    ids, positions, chunks, mapped_ids, id_map,
    N: tl.constexpr, CHUNKS: tl.constexpr, B: tl.constexpr, MAP: tl.constexpr,
):
    expert = tl.program_id(0)
    chunk = tl.program_id(1)
    slot = chunk * B + tl.arange(0, B)
    route = tl.load(ids + slot, slot < N, other=-1)
    if MAP:
        # The map's entry zero represents the global -1 dropped-route sentinel.
        route = tl.load(id_map + route + 1, slot < N, other=-1)
        if expert == 0:
            tl.store(mapped_ids + slot, route, slot < N)
    match = (slot < N) & (route == expert)
    prefix = tl.cumsum(match.to(tl.int32))
    tl.store(positions + slot, prefix - 1, match)
    # Inactive routes retain the original wrapper's zero position.
    if expert == 0:
        tl.store(positions + slot, 0, (slot < N) & (route < 0))
    tl.store(chunks + expert * CHUNKS + chunk, tl.sum(match.to(tl.int32)))


@triton.jit
def _finish_positions(
    ids, positions, chunks, counts,
    N: tl.constexpr, CHUNKS: tl.constexpr, B: tl.constexpr, C: tl.constexpr,
):
    expert = tl.program_id(0)
    chunk = tl.program_id(1)
    c = tl.arange(0, C)
    sizes = tl.load(chunks + expert * CHUNKS + c, c < CHUNKS, other=0)
    before = tl.sum(tl.where(c < chunk, sizes, 0))
    if chunk == 0:
        tl.store(counts + expert, tl.sum(sizes))
    slot = chunk * B + tl.arange(0, B)
    route = tl.load(ids + slot, slot < N, other=-1)
    match = (slot < N) & (route == expert)
    position = tl.load(positions + slot, match, other=0)
    tl.store(positions + slot, position + before, match)


def _prepare(ids: torch.Tensor, experts: int, id_map=None):
    slots = ids.numel()
    positions = torch.empty(ids.shape, dtype=torch.int32, device=ids.device)
    mapped = torch.empty_like(positions) if id_map is not None else ids
    counts = torch.empty(experts, dtype=torch.int32, device=ids.device)
    if slots == 0:
        counts.zero_()
        return mapped, counts, positions
    block = 2048
    chunks = triton.cdiv(slots, block)
    sizes = torch.empty((experts, chunks), dtype=torch.int32, device=ids.device)
    grid = (experts, chunks)
    _chunk_positions[grid](
        ids, positions, sizes, mapped, id_map if id_map is not None else ids,
        slots, chunks, block, id_map is not None, num_warps=8,
    )
    _finish_positions[grid](
        mapped, positions, sizes, counts, slots, chunks, block,
        triton.next_power_of_2(chunks), num_warps=8,
    )
    return mapped, counts, positions


def local_expert_positions(local_ids: torch.Tensor, experts: int):
    """Return int32 expert counts and stable positions for contiguous local IDs.

    A route's position is the number of preceding slots with its expert ID.
    Each expert owns its writes, so the two passes need no atomic operations.
    Negative IDs receive zero positions and contribute to no expert count.
    """
    _, counts, positions = _prepare(local_ids, experts)
    return counts, positions


def mapped_local_expert_positions(topk_ids: torch.Tensor, id_map: torch.Tensor, experts: int):
    """Map global expert IDs and prepare stable positions in the same two passes."""
    return _prepare(topk_ids.contiguous(), experts, id_map)
