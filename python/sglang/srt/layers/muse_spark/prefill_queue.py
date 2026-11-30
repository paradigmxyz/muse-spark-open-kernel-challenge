"""Device-only compaction of local top-k slots. Every route keeps its slot identity."""

import torch
import triton
import triton.language as tl


@triton.jit
def _histogram(Ids, Hist, SIZE: tl.constexpr, B: tl.constexpr):
    block, expert = tl.program_id(0), tl.program_id(1)
    slot = block * B + tl.arange(0, B)
    ids = tl.load(Ids + slot, slot < SIZE, -1)
    tl.store(
        Hist + expert * tl.num_programs(0) + block,
        tl.sum((ids == expert).to(tl.int32), 0),
    )


@triton.jit
def _describe(
    Ends, Bases, Queue, BLOCKS: tl.constexpr, E: tl.constexpr, P: tl.constexpr
):
    expert = tl.program_id(0)
    ids = tl.arange(0, P)
    widths = tl.load(Ends + ids * BLOCKS + BLOCKS - 1, ids < E, 0)
    own = tl.load(Ends + expert * BLOCKS + BLOCKS - 1)
    before = (ids < E) & ((widths > own) | ((widths == own) & (ids < expert)))
    rank = tl.sum(before.to(tl.int32), 0)
    offset = tl.sum(tl.where(ids < expert, widths, 0), 0)
    tile_end = tl.sum(tl.where(before, (widths + 63) // 64, 0), 0) + (own + 63) // 64
    tl.store(Bases + expert, offset)
    tl.store(Queue + rank * 4, expert)
    tl.store(Queue + rank * 4 + 1, offset)
    tl.store(Queue + rank * 4 + 2, own)
    tl.store(Queue + rank * 4 + 3, tile_end)


@triton.jit
def _pack(Ids, Ends, Bases, Pairs, SIZE: tl.constexpr, B: tl.constexpr):
    block, expert = tl.program_id(0), tl.program_id(1)
    slot = block * B + tl.arange(0, B)
    active = tl.load(Ids + slot, slot < SIZE, -1) == expert
    start = tl.load(Bases + expert) + tl.load(
        Ends + expert * tl.num_programs(0) + block - 1, block > 0, 0
    )
    index = start + tl.cumsum(active.to(tl.int32), 0) - 1
    tl.store(Pairs + index, slot, active)


def route(ids, experts):
    size = ids.numel()
    blocks = triton.cdiv(size, 256)
    hist = ids.new_empty((experts, blocks), dtype=torch.int32)
    bases = hist.new_empty((experts,))
    queue = hist.new_empty((experts, 4))
    pairs = hist.new_empty((size,))
    grid = (blocks, experts)
    _histogram[grid](ids, hist, size, 256)
    ends = torch.cumsum(hist, dim=1, dtype=torch.int32)
    _describe[(experts,)](
        ends, bases, queue, blocks, experts, triton.next_power_of_2(experts)
    )
    _pack[grid](ids, ends, bases, pairs, size, 256)
    return pairs, queue


@triton.jit
def _tiles(Queue, Tiles, E: tl.constexpr, P: tl.constexpr):
    tile = tl.program_id(0)
    ids = tl.arange(0, P)
    ends = tl.load(Queue + ids * 4 + 3, ids < E, 2147483647)
    rank = tl.sum((ends <= tile).to(tl.int32), 0)
    valid = rank < E
    prev = tl.load(Queue + rank * 4 - 1, (rank > 0) & valid, 0)
    first = (tile - prev) * 64
    expert = tl.load(Queue + rank * 4, valid, 0)
    offset = tl.load(Queue + rank * 4 + 1, valid, 0)
    count = tl.load(Queue + rank * 4 + 2, valid, 0)
    tl.store(Tiles + tile * 3, expert)
    tl.store(Tiles + tile * 3 + 1, offset + first)
    tl.store(Tiles + tile * 3 + 2, tl.where(valid, tl.minimum(64, count - first), 0))


def portable_tiles(queue, capacity):
    experts = queue.shape[0]
    tiles = queue.new_empty((triton.cdiv(capacity, 64) + experts, 3))
    _tiles[(tiles.shape[0],)](queue, tiles, experts, triton.next_power_of_2(experts))
    return tiles
