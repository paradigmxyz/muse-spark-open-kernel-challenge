"""Fuse BF16 query conversion with FP8 key/value cache writes.

Caller supplies physical per-layer KV locations at the existing write boundary;
the attention backend retains its later HiCache read waits.
Sources are unchanged normalized/rotated Q,K and raw V, with no cache scales.
Only slot zero may repeat; live locations must be unique. Invalid locations
fail a device assertion; always mask invalid writes as well.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _cast_store(Q, K, V, OUT, KC, VC, LOC, T, CAPACITY,
                QS: tl.constexpr, KS: tl.constexpr, VS: tl.constexpr,
                QW: tl.constexpr, KW: tl.constexpr, CS: tl.constexpr,
                BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    qi = i
    ki = i - T * QW
    vi = ki - T * KW
    mq = i < T * QW
    mk = (ki >= 0) & (ki < T * KW)
    mv = (vi >= 0) & (vi < T * KW)
    # Match CUDA's __internal_bf16raw_to_float: widen without FP arithmetic.
    qb = tl.load(Q + (qi // QW) * QS + qi % QW, mask=mq, other=0)
    kb = tl.load(K + (ki // KW) * KS + ki % KW, mask=mk, other=0)
    vb = tl.load(V + (vi // KW) * VS + vi % KW, mask=mv, other=0)
    bits = tl.where(mq, qb, tl.where(mk, kb, vb)).to(tl.uint32) << 16
    val = bits.to(tl.float32, bitcast=True).to(tl.float8e4nv)
    tl.store(OUT + qi, val, mask=mq)
    row = tl.where(mk, ki // KW, vi // KW)
    col = tl.where(mk, ki % KW, vi % KW)
    loc = tl.load(LOC + row, mask=mk | mv, other=0).to(tl.int64)
    valid = (loc >= 0) & (loc < CAPACITY)
    tl.device_assert(~(mk | mv) | valid, "KV cache index out of bounds")
    tl.store(KC + loc * CS + col, val, mask=mk & valid & (loc != 0))
    tl.store(VC + loc * CS + col, val, mask=mv & valid & (loc != 0))


def cast_store(q, k, v, key_cache, value_cache, locations, *, capacity=None):
    """Pre-certified primitive; scale/translation/HiCache policy stays with caller."""
    assert q.dtype == k.dtype == v.dtype == torch.bfloat16
    assert key_cache.dtype == value_cache.dtype == torch.float8_e4m3fn
    assert q.ndim == k.ndim == v.ndim == 2
    assert q.shape[0] == k.shape[0] == v.shape[0] == locations.numel()
    assert k.shape == v.shape and key_cache.shape == value_cache.shape
    assert key_cache.ndim == 2 and key_cache.shape[1] == k.shape[1]
    assert locations.ndim == 1 and locations.is_contiguous()
    assert locations.dtype in (torch.int32, torch.int64)
    assert all(x.stride(-1) == 1 for x in (q, k, v, key_cache, value_cache))
    assert key_cache.stride(0) == value_cache.stride(0)
    assert all(x.device == q.device for x in (k, v, key_cache, value_cache, locations))
    capacity = key_cache.shape[0] if capacity is None else capacity
    assert 0 <= capacity <= key_cache.shape[0]
    out = torch.empty(q.shape, dtype=key_cache.dtype, device=q.device)
    if q.shape[0]:
        _cast_store[(triton.cdiv(q.numel() + k.numel() + v.numel(), 256),)](
            q.view(torch.uint16), k.view(torch.uint16), v.view(torch.uint16),
            out, key_cache, value_cache, locations, q.shape[0], capacity,
            q.stride(0), k.stride(0), v.stride(0), q.shape[1], k.shape[1],
            key_cache.stride(0), 256, num_warps=4, debug=True)
    return out
