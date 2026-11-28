import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=range(4, 15), do_not_specialize_on_alignment=range(4))
def _plan(
    meta, out, seqlens, cu_q, b, w, top, cap, m, n, fixed, qk, hk, sms, rounds,
    TOP: tl.constexpr, W: tl.constexpr,
):  # fmt: skip
    lens = tl.arange(0, TOP) + 1
    items = tl.zeros([TOP], dtype=tl.int32)
    longest = tl.zeros([TOP], dtype=tl.int32)
    for i in range(b):
        o = tl.load(meta + 2 * w + i)
        keys = tl.maximum((tl.load(seqlens + o) + n - 1) // n, 1)
        rows = ((tl.load(cu_q + o + 1) - tl.load(cu_q + o)) * qk + m - 1) // m
        # never under the count FA3's own scheduler gave the request
        own = tl.load(meta + i)
        pieces = tl.maximum(tl.minimum((keys + lens - 1) // lens, cap), own)
        items += rows * pieces
        longest = tl.maximum(longest, (keys + pieces - 1) // pieces)
    items = items * hk
    r = (items + sms - 1) // sms
    cost = r * (longest + fixed) + tl.where(r > rounds, 1 << 20, 0)
    key = cost.to(tl.int64) * (1 << 20) + items
    best = (
        tl.argmin(tl.where(lens <= top, key, tl.full([TOP], 1 << 62, tl.int64)), 0) + 1
    )
    # each request's count, and the tensor's sections longest piece first: FA3 hands
    # items out in the tensor's order
    at = tl.arange(0, W)
    live = at < b
    o = tl.load(meta + 2 * w + at, mask=live, other=0)
    keys = tl.maximum((tl.load(seqlens + o, mask=live, other=0) + n - 1) // n, 1)
    own = tl.load(meta + at, mask=live, other=1)
    count = tl.maximum(tl.minimum((keys + best - 1) // best, cap), own)
    piece = (keys + count - 1) // count * w - at
    rank = tl.zeros([W], dtype=tl.int32)
    for j in range(b):
        kj = tl.maximum((tl.load(seqlens + tl.load(meta + 2 * w + j)) + n - 1) // n, 1)
        cj = tl.maximum(tl.minimum((kj + best - 1) // best, cap), tl.load(meta + j))
        rank += ((kj + cj - 1) // cj * w - j > piece).to(tl.int32)
    blocks = tl.load(meta + w + at, mask=live, other=0)
    l2 = tl.load(meta + 3 * w + at, mask=live, other=0)
    # written to a second tensor: no load here can follow a store to its slot
    tl.store(out + rank, count, mask=live)
    tl.store(out + w + rank, blocks, mask=live)
    tl.store(out + 2 * w + rank, o, mask=live)
    tl.store(out + 3 * w + rank, l2, mask=live)
    tl.store(out + 4 * w, tl.load(meta + 4 * w))


def whole_rounds(meta, seqlens, cu_q, top, cap, m, n, fixed, qk, hk, sms, rounds):
    """A causal call's scheduler tensor with its split counts rewritten."""
    b = seqlens.shape[0]
    w = -(-b // 4) * 4
    out = torch.empty_like(meta)
    _plan[(1,)](
        meta, out, seqlens, cu_q, b, w, top, cap, m, n, fixed, qk, hk, sms, rounds,
        TOP=max(1024, triton.next_power_of_2(top)), W=triton.next_power_of_2(w),
    )  # fmt: skip
    return out
