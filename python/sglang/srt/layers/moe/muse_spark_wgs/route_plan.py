"""Stable counting sort for the local routes of a regrouped MoE pass."""

import torch
import triton
import triton.language as tl


@triton.jit
def _count_tiles(ids, hist, lo, n, E: tl.constexpr, TILE: tl.constexpr):
    block = tl.program_id(0)
    i = block * TILE + tl.arange(0, TILE)
    expert = tl.load(ids + i, i < n, other=-1).to(tl.int32) - lo
    # The sentinel is outside the histogram. Nonlocal routes do not contend
    # for one shared bin, even when the entire tile belongs to other ranks.
    local = tl.where((expert >= 0) & (expert < E), expert, E)
    counts = tl.histogram(local, E)
    tl.store(hist + block * E + tl.arange(0, E), counts)


@triton.jit
def _init_rows(
    tokens,
    ids,
    weights,
    totals,
    rows,
    lo,
    E: tl.constexpr,
    K: tl.constexpr,
    JOB: tl.constexpr,
    B: tl.constexpr,
):
    r = tl.program_id(0) * B + tl.arange(0, B)
    counts = tl.load(totals + tl.arange(0, E))
    end = tl.cumsum(tl.cdiv(counts, JOB) * JOB)
    expert = tl.sum((r[:, None] >= end[None, :]).to(tl.int32), 1)
    slot = tl.arange(0, K)
    off = r[:, None] * K + slot[None, :]
    tl.store(tokens + r, 0, r < rows)
    tl.store(
        ids + off,
        tl.where(slot[None, :] == 0, expert[:, None] + lo, -1),
        r[:, None] < rows,
    )
    tl.store(weights + off, 0.0, r[:, None] < rows)


@triton.jit
def _scatter_tile(
    ids,
    prefix,
    totals,
    row_token,
    pos,
    lo,
    n,
    E: tl.constexpr,
    K: tl.constexpr,
    JOB: tl.constexpr,
    TILE: tl.constexpr,
):
    block = tl.program_id(0)
    lane = tl.arange(0, TILE)
    i = block * TILE + lane
    expert = tl.load(ids + i, i < n, other=-1).to(tl.int32) - lo
    local = tl.where((expert >= 0) & (expert < E), expert, E)
    # Sorting a tile of unique (expert, lane) keys preserves token/slot order.
    key = tl.sort(local * TILE + lane, descending=False)
    e = key // TILE
    entry = block * TILE + key % TILE
    bins = tl.arange(0, E)
    last = tl.load(prefix + block * E + bins)
    prior = tl.load(prefix + (block - 1) * E + bins, block > 0, other=0)
    counts = last - prior
    within_tile = tl.cumsum(counts) - counts
    padded = tl.cdiv(tl.load(totals + bins), JOB) * JOB
    start = tl.cumsum(padded) - padded
    base = tl.gather(start + prior - within_tile, tl.minimum(e, E - 1), 0)
    row = base + lane
    tl.store(pos + entry, tl.where(e < E, row, -1), entry < n)
    tl.store(row_token + row, entry // K, e < E)


@triton.jit
def _prefix_tiles(hist, tiles, E: tl.constexpr, BLOCK: tl.constexpr):
    # One program owns an expert column. Scan it in parallel, in place.
    tile = tl.arange(0, BLOCK)
    ptr = hist + tile * E + tl.program_id(0)
    value = tl.load(ptr, tile < tiles, other=0)
    tl.store(ptr, tl.cumsum(value), tile < tiles)


_TILE = 256


def count_tiles(ids, lo, experts):
    tiles = triton.cdiv(ids.numel(), _TILE)
    hist = torch.empty((tiles, experts), dtype=torch.int32, device=ids.device)
    _count_tiles[(tiles,)](ids, hist, lo, ids.numel(), experts, _TILE)
    # Bound the work of a single program. Larger inputs use a multi-block scan.
    if tiles > 2048:
        return torch.cumsum(hist, dim=0, dtype=torch.int32)
    _prefix_tiles[(experts,)](hist, tiles, experts, triton.next_power_of_2(tiles))
    return hist


def make_rows(ids, prefix, lo, rows, job):
    tiles, experts = prefix.shape
    k = ids.shape[1]
    counts = prefix[-1]
    row_token = torch.empty(rows, dtype=torch.int64, device=ids.device)
    row_ids = torch.empty((rows, k), dtype=torch.int32, device=ids.device)
    row_tw = torch.empty_like(row_ids, dtype=torch.float32)
    pos = torch.empty_like(ids, dtype=torch.int32)
    _init_rows[(triton.cdiv(rows, 64),)](
        row_token, row_ids, row_tw, counts, rows, lo, experts, k, job, 64
    )
    _scatter_tile[(tiles,)](
        ids, prefix, counts, row_token, pos, lo, ids.numel(), experts, k, job, _TILE
    )
    return row_token, row_ids, row_tw, pos


@triton.jit
def _leaf_bounds(m, leaf, DEPTH: tl.constexpr):
    # A recursively bisects at start + length // 2. Equally spaced floor
    # boundaries do not reproduce those midpoints for every odd length.
    left = tl.full((), 0, tl.int32)
    right = m
    for level in tl.static_range(DEPTH):
        mid = left + (right - left) // 2
        take_right = (leaf >> (DEPTH - level - 1)) & 1
        left = tl.where(take_right != 0, mid, left)
        right = tl.where(take_right != 0, right, mid)
    return left, right


@triton.jit
def _count_leaf_tiles(
    ids,
    hist,
    m,
    lo,
    tiles,
    K: tl.constexpr,
    E: tl.constexpr,
    DEPTH: tl.constexpr,
    TILE: tl.constexpr,
):
    tile = tl.program_id(0)
    leaf = tl.program_id(1)
    left, right = _leaf_bounds(m, leaf, DEPTH)
    entry = left * K + tile * TILE + tl.arange(0, TILE)
    expert = tl.load(ids + entry, entry < right * K, other=-1).to(tl.int32) - lo
    counts = tl.histogram(tl.where((expert >= 0) & (expert < E), expert, E), E)
    tl.store(hist + (leaf * tiles + tile) * E + tl.arange(0, E), counts)


@triton.jit
def _choose_pass(
    prefix,
    layout,
    bounds,
    m,
    tiles,
    E: tl.constexpr,
    JOB: tl.constexpr,
    LIMIT: tl.constexpr,
    DEPTH: tl.constexpr,
):
    leaf = tl.program_id(0)
    bins = tl.arange(0, E)
    # Counts of an ancestor are the difference between the global inclusive
    # histogram prefixes at its two ends. The largest fitting ancestor of a
    # leaf is its pass in the original top-down recursive split.
    head = leaf
    width = tl.full((), 1, tl.int32)
    best_prior = tl.full((E,), 0, tl.int32)
    best_counts = tl.full((E,), 0, tl.int32)
    for level in tl.static_range(DEPTH + 1):
        span = 1 << level
        first = (leaf >> level) << level
        first_tile = first * tiles
        prior = tl.load(prefix + (first_tile - 1) * E + bins, first > 0, other=0)
        last_tile = (first + span) * tiles - 1
        counts = tl.load(prefix + last_tile * E + bins) - prior
        fits = tl.sum(tl.cdiv(counts, JOB), 0) <= LIMIT
        head = tl.where(fits, first, head)
        width = tl.where(fits, span, width)
        best_counts = tl.where(fits, counts, best_counts)
        best_prior = tl.where(fits, prior, best_prior)

    starts = tl.cdiv(best_counts, JOB)
    ends = tl.cumsum(starts)
    record = layout + leaf * (2 * E + 1)
    tl.store(record + bins, (ends - starts) * JOB - best_prior)
    tl.store(record + E + bins, tl.where(leaf == head, ends, 0))
    tl.store(record + 2 * E, head)
    left, _ = _leaf_bounds(m, head, DEPTH)
    _, right = _leaf_bounds(m, head + width - 1, DEPTH)
    tl.store(bounds + 2 * leaf, tl.where(leaf == head, left, 0))
    tl.store(bounds + 2 * leaf + 1, tl.where(leaf == head, right, 0))


@triton.jit
def _init_pass_rows(
    layout,
    bounds,
    owners,
    tokens,
    capacity,
    E: tl.constexpr,
    JOB: tl.constexpr,
    B: tl.constexpr,
):
    leaf = tl.program_id(1)
    block = tl.program_id(0)
    record = layout + leaf * (2 * E + 1)
    ends = tl.load(record + E + tl.arange(0, E))
    live_tiles = tl.max(ends, 0)
    slot = block * B + tl.arange(0, B)
    expert = tl.sum((slot[:, None] >= ends[None, :]).to(tl.int32), 1)
    tl.store(owners + leaf * (capacity + 1) + slot, expert, slot < capacity)
    if block == 0:
        tl.store(owners + leaf * (capacity + 1) + capacity, live_tiles)
    # The original pass gathers its first token for every padding row.
    row = block * (B * JOB) + tl.arange(0, B * JOB)
    dummy = tl.load(bounds + 2 * leaf)
    tl.store(
        tokens + leaf * capacity * JOB + row,
        tl.where(row < live_tiles * JOB, dummy, 0),
        row < capacity * JOB,
    )


@triton.jit
def _scatter_leaf_tile(
    ids,
    prefix,
    layout,
    tokens,
    pos,
    m,
    lo,
    tiles,
    capacity,
    E: tl.constexpr,
    K: tl.constexpr,
    JOB: tl.constexpr,
    DEPTH: tl.constexpr,
    TILE: tl.constexpr,
):
    leaf = tl.program_id(1)
    tile = tl.program_id(0)
    left, right = _leaf_bounds(m, leaf, DEPTH)
    lane = tl.arange(0, TILE)
    first = left * K + tile * TILE
    expert = tl.load(ids + first + lane, first + lane < right * K, other=-1) - lo
    local = tl.where((expert >= 0) & (expert < E), expert, E)
    key = tl.sort(local * TILE + lane, descending=False)
    e = key // TILE
    entry = first + key % TILE
    bins = tl.arange(0, E)
    block = leaf * tiles + tile
    last = tl.load(prefix + block * E + bins)
    prior = tl.load(prefix + (block - 1) * E + bins, block > 0, other=0)
    counts = last - prior
    within_tile = tl.cumsum(counts) - counts
    record = layout + leaf * (2 * E + 1)
    offsets = tl.load(record + bins) + prior - within_tile
    row = tl.gather(offsets, tl.minimum(e, E - 1), 0) + lane
    head = tl.load(record + 2 * E)
    tl.store(pos + entry, tl.where(e < E, row, -1), entry < right * K)
    tl.store(tokens + head * capacity * JOB + row, entry // K, e < E)


def compatible_leaves(m, experts, top_k, job, max_rows):
    """Shape-only upper bound on the number of leaves needed by a recursive split."""
    leaf_tokens = (max_rows - experts * (job - 1)) // top_k
    if leaf_tokens < 1:
        raise ValueError("pass limit must hold a token and the per-expert padding")
    return triton.next_power_of_2(max(1, triton.cdiv(m, leaf_tokens)))


def compatible_rows(ids, lo, experts, job, max_rows):
    """Build the recursive regroup plan without reading a device value on the host.

    A pass occupies its leftmost leaf. Its bounds are global token offsets; an
    inactive leaf has bounds (0, 0). The last owners column holds the number
    of live expert tiles. Unused tiles have owner 'experts'. Token indices are
    global, while pos indexes the padded route buffer of its enclosing pass.
    """
    m, k = ids.shape
    leaves = compatible_leaves(m, experts, k, job, max_rows)
    depth = leaves.bit_length() - 1
    capacity = min(max_rows // job, triton.cdiv(ids.numel() + experts * (job - 1), job))
    kwargs = {"device": ids.device, "dtype": torch.int32}
    owners = torch.empty((leaves, capacity + 1), **kwargs)
    tokens = torch.empty((leaves, capacity * job), **kwargs)
    pos = torch.empty_like(ids, dtype=torch.int32)
    bounds = torch.empty((leaves, 2), **kwargs)
    tiles = max(1, triton.cdiv(triton.cdiv(m, leaves) * k, _TILE))
    records = tiles * leaves
    hist = torch.empty((records, experts), **kwargs)
    grid = (tiles, leaves)
    _count_leaf_tiles[grid](ids, hist, m, lo, tiles, k, experts, depth, _TILE)
    if records > 2048:
        prefix = torch.cumsum(hist, dim=0, dtype=torch.int32)
    else:
        _prefix_tiles[(experts,)](
            hist, records, experts, triton.next_power_of_2(records)
        )
        prefix = hist
    layout = torch.empty((leaves, 2 * experts + 1), **kwargs)
    _choose_pass[(leaves,)](
        prefix, layout, bounds, m, tiles, experts, job, max_rows // job, depth
    )
    _init_pass_rows[(triton.cdiv(capacity, 16), leaves)](
        layout, bounds, owners, tokens, capacity, experts, job, 16
    )
    _scatter_leaf_tile[grid](
        ids,
        prefix,
        layout,
        tokens,
        pos,
        m,
        lo,
        tiles,
        capacity,
        experts,
        k,
        job,
        depth,
        _TILE,
    )
    return owners, tokens, pos, bounds
