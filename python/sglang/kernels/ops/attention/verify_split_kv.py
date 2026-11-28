"""Target-verify attention on a paged E4M3 cache, split over keys, for SM 9.0."""

import functools

import torch
import triton
import triton.language as tl

_NO_WINDOW = 1 << 30
_LOG2E = 1.4426950408889634
# (key tile, warps, pipeline stages, programs an SM over the split grid)
_WIDE_TILE = (128, 4, 3, 3)
_NARROW_TILE = (64, 4, 4, 3)
# window layers at more entries than this read faster on FA3
WINDOW_MAX_ENTRIES = 28


@functools.cache
def _sm90_sms(device: int) -> int:
    if torch.cuda.get_device_capability(device) != (9, 0):
        return 0
    return torch.cuda.get_device_properties(device).multi_processor_count


@triton.jit(do_not_specialize=["nsplit", "left"])
def _split(
    Q,
    K,
    V,
    PT,
    LENS,
    CUQ,
    OA,
    OML,
    sq_t,
    sq_h,
    sk_p,
    sk_t,
    sk_h,
    sv_p,
    sv_t,
    sv_h,
    s_pt,
    nsplit,
    scale,
    left,
    P: tl.constexpr,
    KVH: tl.constexpr,
    G: tl.constexpr,
    R: tl.constexpr,
    D: tl.constexpr,
    BN: tl.constexpr,
):
    b = tl.program_id(0)
    h = tl.program_id(1)
    s = tl.program_id(2)
    L = tl.load(LENS + b)
    q0 = tl.load(CUQ + b)
    cnt = tl.load(CUQ + b + 1) - q0
    r = tl.arange(0, R)
    t = r // G
    d = tl.arange(0, D)
    q = tl.load(
        Q + (q0 + t)[:, None] * sq_t + (h * G + r % G)[:, None] * sq_h + d[None, :],
        mask=(t < cnt)[:, None],
        other=0.0,
    )
    last = L - cnt + t
    k0 = tl.maximum(L - cnt - left, 0)
    span = tl.cdiv(tl.cdiv(L - k0, nsplit), BN) * BN
    lo = k0 + s * span
    hi = tl.minimum(lo + span, L)
    m = tl.full([R], float("-inf"), tl.float32)
    l = tl.zeros([R], dtype=tl.float32)
    acc = tl.zeros([R, D], dtype=tl.float32)
    for start in range(lo, hi, BN):
        n = start + tl.arange(0, BN)
        inb = n < hi
        pg = tl.load(PT + b * s_pt + n // P, mask=inb, other=0).to(tl.int64)
        k = tl.load(
            K + (pg * sk_p + (n % P) * sk_t + h * sk_h)[:, None] + d[None, :],
            mask=inb[:, None],
            other=0.0,
        )
        x = tl.dot(q, tl.trans(k)) * scale
        seen = (n[None, :] <= last[:, None]) & (n[None, :] >= (last - left)[:, None])
        x = tl.where(seen, x, float("-inf"))
        mn = tl.maximum(m, tl.max(x, 1))
        base = tl.where(mn == float("-inf"), 0.0, mn)
        p = tl.math.exp2(x - base[:, None])
        a = tl.math.exp2(m - base)
        l = l * a + tl.sum(p, 1)
        v = tl.load(
            V + (pg * sv_p + (n % P) * sv_t + h * sv_h)[:, None] + d[None, :],
            mask=inb[:, None],
            other=0.0,
        )
        acc = acc * a[:, None] + tl.dot(p.to(tl.float16), v.to(tl.float16))
        m = mn
    o = ((b * KVH + h) * nsplit + s) * R + r
    tl.store(OA + o[:, None] * D + d[None, :], acc)
    tl.store(OML + o * 2, m)
    tl.store(OML + o * 2 + 1, l)


@triton.jit
def _merge(
    OA,
    OML,
    CUQ,
    O,
    so_t,
    so_h,
    nsplit,
    KVH: tl.constexpr,
    G: tl.constexpr,
    R: tl.constexpr,
    D: tl.constexpr,
    SB: tl.constexpr,
):
    b = tl.program_id(0)
    j = tl.program_id(1)
    h = j // R
    r = j % R
    t = r // G
    q0 = tl.load(CUQ + b)
    cnt = tl.load(CUQ + b + 1) - q0
    if t < cnt:
        s = tl.arange(0, SB)
        sm = s < nsplit
        o = ((b * KVH + h) * nsplit + s) * R + r
        m = tl.load(OML + o * 2, mask=sm, other=float("-inf"))
        l = tl.load(OML + o * 2 + 1, mask=sm, other=0.0)
        top = tl.max(m, 0)
        top = tl.where(top == float("-inf"), 0.0, top)
        w = tl.math.exp2(m - top)
        den = tl.sum(w * l, 0)
        d = tl.arange(0, D)
        acc = tl.load(OA + o[:, None] * D + d[None, :], mask=sm[:, None], other=0.0)
        out = tl.sum(acc * w[:, None], 0) / tl.where(den > 0, den, 1.0)
        tl.store(O + (q0 + t) * so_t + (h * G + r % G) * so_h + d, out.to(tl.bfloat16))


def verify_split_tile(
    q,
    k_cache,
    v_cache,
    page_table,
    cache_seqlens,
    cu_seqlens_q,
    layer,
    max_q,
    window_size,
):
    """The tile to serve a verify call with, or None to leave it to FA3."""
    g = layer.tp_q_head_num // layer.tp_k_head_num
    entries = cache_seqlens.shape[0]
    if not (
        q.is_cuda
        and _sm90_sms(q.device.index) > 0
        and q.dtype == k_cache.dtype == v_cache.dtype == torch.float8_e4m3fn
        and layer.head_dim == layer.v_head_dim == 64
        and isinstance(max_q, int)
        and max_q * g in (16, 32, 64)
        and window_size[1] in (-1, 0)
        and k_cache.dim() == v_cache.dim() == 4
        and k_cache.stride(-1) == v_cache.stride(-1) == 1
        and page_table.stride(-1)
        == cache_seqlens.stride(0)
        == cu_seqlens_q.stride(0)
        == 1
    ):
        return None
    if window_size[0] < 0:
        return _WIDE_TILE if entries == 1 else None
    if entries <= 4:
        return _WIDE_TILE
    return _NARROW_TILE if entries <= WINDOW_MAX_ENTRIES else None


def verify_split_attention(
    q,
    k_cache,
    v_cache,
    page_table,
    cache_seqlens,
    cu_seqlens_q,
    max_q,
    softmax_scale,
    window_left,
    out,
    tile,
):
    """FA3's paged causal call on E4M3 ``q`` of head 64, returning BF16."""
    bn, warps, stages, wave = tile
    entries = cache_seqlens.shape[0]
    heads, dim = q.shape[1], q.shape[2]
    kvh = k_cache.shape[2]
    g = heads // kvh
    rows = max_q * g
    left = _NO_WINDOW if window_left < 0 else window_left
    # the split count depends on the entry count only, so a captured graph holds it
    nsplit = -(-wave * _sm90_sms(q.device.index) // (entries * kvh))
    nsplit = max(1, min(128, nsplit, -(-min(left + max_q, 1 << 20) // bn)))
    if out is None:
        out = q.new_empty(q.shape, dtype=torch.bfloat16)
    acc = torch.empty(
        (entries * kvh * nsplit * rows, dim), dtype=torch.float32, device=q.device
    )
    ml = torch.empty(
        (entries * kvh * nsplit * rows, 2), dtype=torch.float32, device=q.device
    )
    _split[(entries, kvh, nsplit)](
        q,
        k_cache,
        v_cache,
        page_table,
        cache_seqlens,
        cu_seqlens_q,
        acc,
        ml,
        q.stride(0),
        q.stride(1),
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(2),
        v_cache.stride(0),
        v_cache.stride(1),
        v_cache.stride(2),
        page_table.stride(0),
        nsplit,
        softmax_scale * _LOG2E,
        left,
        P=k_cache.shape[1],
        KVH=kvh,
        G=g,
        R=rows,
        D=dim,
        BN=bn,
        num_warps=warps,
        num_stages=stages,
    )
    sb = max(2, triton.next_power_of_2(nsplit))
    _merge[(entries, kvh * rows)](
        acc,
        ml,
        cu_seqlens_q,
        out,
        out.stride(0),
        out.stride(1),
        nsplit,
        KVH=kvh,
        G=g,
        R=rows,
        D=dim,
        SB=sb,
        num_warps=4 if sb >= 64 else 1,
    )
    return out
