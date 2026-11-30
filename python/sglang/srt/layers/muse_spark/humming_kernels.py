"""Fixed-grid Hopper/Ada route compaction and Marlin-to-Humming repacking."""

import torch
import triton
import triton.language as tl


@triton.jit
def _count(ptr):
    tl.atomic_add(ptr, 1)


def count_call(counter):
    _count[(1,)](counter)


@triton.jit
def _routes(
    Ids,
    Counts,
    Ends,
    Tokens,
    Masks,
    T: tl.constexpr,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
    WRITE: tl.constexpr,
):
    b, e = tl.program_id(0), tl.program_id(1)
    t = b * BLOCK + tl.arange(0, BLOCK)
    k = tl.arange(0, K)
    ids = tl.load(Ids + t[:, None] * K + k[None, :], t[:, None] < T, -1)
    bits = tl.sum(tl.where(ids == e, 1 << k[None, :], 0), axis=1)
    use = (bits != 0).to(tl.int32)
    addr = e * tl.num_programs(0) + b
    if WRITE:
        start = tl.load(Ends + addr - 1, b > 0, 0)
        row = start + tl.cumsum(use, axis=0) - 1
        tl.store(Tokens + e * T + row, t, use != 0)
        tl.store(Masks + e * T + row, bits, use != 0)
    else:
        tl.store(Counts + addr, tl.sum(use, axis=0))


def route(ids, experts):
    """A repeated expert is computed once per token and written to every matching slot."""
    t, k = ids.shape
    if not ids.is_contiguous() or k not in (1, 2, 4, 8, 16):
        raise ValueError("unsupported route layout")
    grid = (triton.cdiv(t, 128), experts)
    counts = ids.new_empty((experts, grid[0]), dtype=torch.int32)
    tokens = ids.new_empty((experts, t), dtype=torch.int32)
    masks = torch.empty_like(tokens)
    _routes[grid](ids, counts, counts, tokens, masks, t, k, 128, False)
    ends = torch.cumsum(counts, 1, dtype=torch.int32)
    _routes[grid](ids, counts, ends, tokens, masks, t, k, 128, True)
    return tokens, masks, ends[:, -1].contiguous()


@triton.jit
def _repack(
    W, Map, Lut, Out, SIZE: tl.constexpr, WEIGHT: tl.constexpr, BLOCK: tl.constexpr
):
    ix = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    e = tl.program_id(1)
    if WEIGHT:
        a = tl.load(Map + ix * 2, ix < SIZE, 0)
        b = tl.load(Map + ix * 2 + 1, ix < SIZE, 0)
        wa = tl.load(W + e * (SIZE // 4) + a // 8, ix < SIZE, 0).to(tl.uint32)
        wb = tl.load(W + e * (SIZE // 4) + b // 8, ix < SIZE, 0).to(tl.uint32)
        lo = tl.load(Lut + ((wa >> (4 * (a % 8))) & 15))
        hi = tl.load(Lut + ((wb >> (4 * (b % 8))) & 15))
        value = lo | (hi << 4)
    else:
        src = tl.load(Map + ix, ix < SIZE, 0)
        raw = tl.load(W + e * SIZE + src, ix < SIZE, 0).to(tl.int32)
        value = tl.load(Lut + raw)
    tl.store(Out + e * SIZE + ix, value, ix < SIZE)


def repack(w, s, projection, holder):
    for src, mapping, lut, dst, is_weight in (
        (
            w,
            projection.weights,
            projection.weight_lut,
            getattr(holder, projection.weight_name).reshape(-1).view(torch.uint8),
            True,
        ),
        (
            s.view(torch.uint8),
            projection.scales,
            projection.scale_lut,
            getattr(holder, projection.scale_name).reshape(-1).view(projection.lane_dtype),
            False,
        ),
    ):
        size = mapping.numel() // (2 if is_weight else 1)
        _repack[(triton.cdiv(size, 512), w.shape[0])](
            src, mapping, lut, dst, size, is_weight, 512
        )


@triton.jit
def _move(
    X,
    Rows,
    Bits,
    Counts,
    GS,
    Y,
    START,
    BASE,
    T: tl.constexpr,
    R: tl.constexpr,
    H: tl.constexpr,
    K: tl.constexpr,
    MODE: tl.constexpr,
    B: tl.constexpr,
):
    e = tl.program_id(1)
    tiles = tl.cdiv(H, B)
    for block in range(
        tl.program_id(0), tl.load(Counts + e) * tiles, tl.num_programs(0)
    ):
        r = block // tiles
        j = (block % tiles) * B + tl.arange(0, B)
        packed = (e * R + r) * H + j
        if MODE == 1:
            x = tl.load(X + packed, j < H, 0)
            tl.store(Y + packed, x.to(tl.float32) * tl.load(GS + e), j < H)
        else:
            pos = (BASE + e) * T + START + r
            token = tl.load(Rows + pos)
            if MODE == 0:
                x = tl.load(X + token * H + j, j < H, 0)
                tl.store(Y + packed, x, j < H)
            else:
                bits = tl.load(Bits + pos)
                y = tl.load(X + packed, j < H, 0).to(tl.float32) * tl.load(GS + e)
                for slot in tl.static_range(K):
                    if (bits >> slot) & 1:
                        tl.store(Y + (token * K + slot) * H + j, y, j < H)


def move(x, rows, masks, counts, gs, y, start, base, capacity, width, topk, mode):
    _move[(128, counts.numel())](
        x,
        rows,
        masks,
        counts,
        gs,
        y,
        start,
        base,
        rows.shape[1],
        capacity,
        width,
        topk,
        mode,
        512,
    )
