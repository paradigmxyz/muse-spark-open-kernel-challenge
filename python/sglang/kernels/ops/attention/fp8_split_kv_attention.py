"""Split-KV attention for short query blocks over page-size-1 FP8 e4m3 KV.

FP8 QK, FP32 softmax/accumulation and log-sum-exp merge; BF16 P and exactly widened V
meet or exceed FA3 FP8 precision. Causal/window semantics match FA3 at cache scales 1;
cache_seqlens includes the query block's own tokens."""

from __future__ import annotations

import functools
from typing import Optional

import torch
import triton
import triton.language as tl

_CTAS_PER_SM = 8


@functools.cache
def _num_sms(device: torch.device) -> int:
    return torch.cuda.get_device_properties(device).multi_processor_count


@triton.jit
def _split_chunk(
    kv_len,
    Q_LEN: tl.constexpr,
    WINDOW: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    if WINDOW >= 0:
        lo = tl.maximum(kv_len - Q_LEN - WINDOW, 0)
    else:
        lo = kv_len * 0
    span = tl.maximum(kv_len - lo, 0)
    chunk = tl.maximum(tl.cdiv(tl.cdiv(span, NUM_SPLITS), BLOCK_N) * BLOCK_N, BLOCK_N)
    return lo, span, chunk


# e4m3 x4 -> bf16, bit-identical to ``x.to(tl.bfloat16)``, whose per-element F2F shares the MUFU
# pipe with the softmax exps on SM90. Sign to bit 15 and exponent / mantissa to bits 4-10 give
# value * 2^-120 (subnormals too); mul.rn.bf16x2 rescales exactly. 0x7F (NaN) is patched first.
_E4M3X4_TO_BF16X4_ASM: tl.constexpr = tl.constexpr("""
{
.reg .b32 t, m, n, s, c;
mov.b32 c, 0x7B807B80;
and.b32 n, $2, 0x7F7F7F7F;
add.u32 n, n, 0x01010101;
prmt.b32 t, $2, 0, 0x1404;
and.b32 m, t, 0x7F007F00;
shr.u32 m, m, 4;
and.b32 t, t, 0x80008000;
or.b32 t, t, m;
prmt.b32 s, n, 0, 0x9988;
and.b32 s, s, 0x7F807F80;
or.b32 t, t, s;
mul.rn.bf16x2 $0, t, c;
prmt.b32 t, $2, 0, 0x3424;
and.b32 m, t, 0x7F007F00;
shr.u32 m, m, 4;
and.b32 t, t, 0x80008000;
or.b32 t, t, m;
prmt.b32 s, n, 0, 0xBBAA;
and.b32 s, s, 0x7F807F80;
or.b32 t, t, s;
mul.rn.bf16x2 $1, t, c;
}
""")


@triton.jit
def _e4m3_to_bf16(x):
    return tl.inline_asm_elementwise(
        _E4M3X4_TO_BF16X4_ASM,
        "=r,=r,r",
        [x.to(tl.uint8, bitcast=True)],
        dtype=tl.bfloat16,
        is_pure=True,
        pack=4,
    )


@triton.jit
def _attend_tile(
    acc,
    m_i,
    l_i,
    tile_args,
    n0,
    end,
    WINDOW: tl.constexpr,
    BLOCK_N: tl.constexpr,
    MASKED: tl.constexpr,
    tree=None,
    first_pos=0,
):
    """One online-softmax tile; MASKED tiles may cross ``end`` or a row's causal / window
    bound. Keys from ``first_pos`` on are visible iff set in the row's ``tree`` (ancestor) bits."""
    q, q_pos, pt_row, k_ptrs, v_ptrs, stride_k, stride_v, qk_scale_log2 = tile_args
    n = n0 + tl.arange(0, BLOCK_N)
    if MASKED:
        n_ok = n < end
        slot = tl.load(pt_row + n, mask=n_ok, other=0).to(tl.int64)
        k = tl.load(k_ptrs + slot[:, None] * stride_k, mask=n_ok[:, None], other=0.0)
    else:
        slot = tl.load(pt_row + n).to(tl.int64)
        k = tl.load(k_ptrs + slot[:, None] * stride_k)
    s = tl.dot(q, tl.trans(k)) * qk_scale_log2
    if MASKED:
        if tree is None:
            visible = n_ok[None, :] & (n[None, :] <= q_pos[:, None])
        else:
            off = n[None, :] - first_pos
            seen = (tree[:, None] >> tl.maximum(off, 0)) & 1
            visible = n_ok[None, :] & ((off < 0) | (seen != 0))
        if WINDOW >= 0:
            visible = visible & (n[None, :] >= q_pos[:, None] - WINDOW)
        s = tl.where(visible, s, float("-inf"))
    m_new = tl.maximum(m_i, tl.max(s, 1))
    m_ref = tl.where(m_new == float("-inf"), 0.0, m_new)
    alpha = tl.exp2(m_i - m_ref)
    p = tl.exp2(s - m_ref[:, None])
    l_i = l_i * alpha + tl.sum(p, 1)
    if MASKED:
        v = tl.load(v_ptrs + slot[:, None] * stride_v, mask=n_ok[:, None], other=0.0)
    else:
        v = tl.load(v_ptrs + slot[:, None] * stride_v)
    acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), _e4m3_to_bf16(v))
    return acc, m_new, l_i


@triton.jit
def _attend_chunk(
    Q,
    K_CACHE,
    V_CACHE,
    PAGE_TABLE,
    TREE_MASK,
    stride_pt,
    stride_k,
    stride_v,
    qk_scale_log2,
    req,
    kvh,
    kv_len,
    start,
    end,
    Q_LEN: tl.constexpr,
    HQ: tl.constexpr,
    HKV: tl.constexpr,
    D: tl.constexpr,
    WINDOW: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """The KV head's Q_LEN x G query rows of request ``req`` over its keys [start, end):
    normalized outputs and log2-sum-exps (-inf: no visible key) per row."""
    G: tl.constexpr = HQ // HKV
    first_pos = kv_len - Q_LEN
    rows = tl.arange(0, BLOCK_M)
    row_ok = rows < Q_LEN * G
    tok = rows // G
    head = kvh * G + rows % G
    cols = tl.arange(0, D)
    tok_g = req * Q_LEN + tok
    q = tl.load(
        Q + (tok_g * HQ + head)[:, None] * D + cols[None, :],
        mask=row_ok[:, None],
        other=0.0,
    )
    q_pos = first_pos + tok
    tree = None
    if TREE_MASK is not None:
        tree = tl.load(TREE_MASK + tok_g, mask=row_ok, other=1).to(tl.int32)
        q_pos = first_pos - 1
        for j in tl.static_range(Q_LEN):
            q_pos += (tree >> j) & 1

    m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, D], tl.float32)
    pt_row = PAGE_TABLE + req.to(tl.int64) * stride_pt
    k_ptrs = K_CACHE + kvh * D + cols[None, :]
    v_ptrs = V_CACHE + kvh * D + cols[None, :]
    tile_args = (q, q_pos, pt_row, k_ptrs, v_ptrs, stride_k, stride_v, qk_scale_log2)
    # Every row sees [all_lo, all_hi) (start <= all_lo <= all_hi); tiles inside skip the masks.
    all_hi = tl.maximum(tl.minimum(end, first_pos + 1), start)
    n0 = start
    if WINDOW >= 0:
        all_lo = tl.minimum(tl.maximum(start, kv_len - 1 - WINDOW), all_hi)
        for t0 in range(start, all_lo, BLOCK_N):
            acc, m_i, l_i = _attend_tile(
                acc, m_i, l_i, tile_args, t0, all_lo, WINDOW, BLOCK_N, True
            )
        n0 = all_lo
    n_full = tl.maximum(all_hi - n0, 0) // BLOCK_N
    for i in range(0, n_full):
        acc, m_i, l_i = _attend_tile(
            acc, m_i, l_i, tile_args, n0 + i * BLOCK_N, end, WINDOW, BLOCK_N, False
        )
    for t0 in range(n0 + n_full * BLOCK_N, end, BLOCK_N):
        acc, m_i, l_i = _attend_tile(
            acc, m_i, l_i, tile_args, t0, end, WINDOW, BLOCK_N, True, tree, first_pos
        )

    has = l_i > 0.0
    lse = tl.where(has, m_i + tl.log2(tl.where(has, l_i, 1.0)), float("-inf"))
    return acc / tl.where(has, l_i, 1.0)[:, None], lse


@triton.jit
def _split_kv_partial_kernel(
    Q,  # [T, HQ * D] fp8, T = batch * Q_LEN tokens, request-major
    K_CACHE,  # fp8, slot s at K_CACHE + s * stride_k, [HKV, D] contiguous
    V_CACHE,  # fp8, likewise
    PAGE_TABLE,  # [batch, >= max cached tokens] int32 slots
    CACHE_SEQLENS,  # [batch] int32
    TREE_MASK,  # [T] uint8 or None: bit j of token r set iff block token j is r's ancestor
    PART_O,  # [NUM_SPLITS, T, HQ, D] fp32 normalized partial outputs
    PART_LSE,  # [NUM_SPLITS, T, HQ] fp32 partial log2-sum-exp (-inf: empty)
    stride_pt,
    stride_k,
    stride_v,
    num_tokens,
    qk_scale_log2,
    Q_LEN: tl.constexpr,
    HQ: tl.constexpr,
    HKV: tl.constexpr,
    D: tl.constexpr,
    WINDOW: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    USE_PDL: tl.constexpr = False,
):
    if USE_PDL:
        # PDL: no load before this wait (Q and the new K/V rows); then let the combine launch.
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    G: tl.constexpr = HQ // HKV
    split = tl.program_id(0)
    req = tl.program_id(1) // HKV
    kvh = tl.program_id(1) % HKV

    kv_len = tl.load(CACHE_SEQLENS + req)
    lo, span, chunk = _split_chunk(kv_len, Q_LEN, WINDOW, NUM_SPLITS, BLOCK_N)
    start = lo + split * chunk
    end = tl.minimum(start + chunk, kv_len)
    if start >= end:
        return  # empty split; the combine skips it

    o, lse = _attend_chunk(
        Q,
        K_CACHE,
        V_CACHE,
        PAGE_TABLE,
        TREE_MASK,
        stride_pt,
        stride_k,
        stride_v,
        qk_scale_log2,
        req,
        kvh,
        kv_len,
        start,
        end,
        Q_LEN,
        HQ,
        HKV,
        D,
        WINDOW,
        BLOCK_M,
        BLOCK_N,
    )
    rows = tl.arange(0, BLOCK_M)
    row_ok = rows < Q_LEN * G
    cols = tl.arange(0, D)
    part_row = (
        split.to(tl.int64) * num_tokens * HQ
        + (req * Q_LEN + rows // G) * HQ
        + kvh * G
        + rows % G
    )
    tl.store(PART_O + part_row[:, None] * D + cols[None, :], o, mask=row_ok[:, None])
    tl.store(PART_LSE + part_row, lse, mask=row_ok)


# Per (query row, head), in FP32: out = sum_s o_s * 2^(lse_s - max) / sum_s 2^(lse_s - max).
@triton.jit
def _split_kv_combine_kernel(
    PART_O,
    PART_LSE,
    CACHE_SEQLENS,
    OUT,  # [n_rows, D] bf16
    n_rows,
    Q_LEN: tl.constexpr,
    HQ: tl.constexpr,
    WINDOW: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    SPLITS_P2: tl.constexpr,
    D: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_R: tl.constexpr,
    USE_PDL: tl.constexpr = False,
):
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    rows = tl.program_id(0) * BLOCK_R + tl.arange(0, BLOCK_R)
    row_ok = rows < n_rows
    kv_len = tl.load(CACHE_SEQLENS + rows // (Q_LEN * HQ), mask=row_ok, other=0)
    lo, span, chunk = _split_chunk(kv_len, Q_LEN, WINDOW, NUM_SPLITS, BLOCK_N)
    n_used = tl.cdiv(span, chunk)  # non-empty splits
    sp = tl.arange(0, SPLITS_P2)
    cols = tl.arange(0, D)
    idx = sp[None, :].to(tl.int64) * n_rows + rows[:, None]
    ok = row_ok[:, None] & (sp[None, :] < n_used[:, None])
    lse = tl.load(PART_LSE + idx, mask=ok, other=float("-inf"))
    m = tl.max(lse, 1)
    m = tl.where(m == float("-inf"), 0.0, m)
    w = tl.exp2(lse - m[:, None])  # [R, S]; masked slots weigh 0
    w_sum = tl.sum(w, 1)
    o = tl.load(
        PART_O + idx[:, :, None] * D + cols[None, None, :],
        mask=ok[:, :, None],
        other=0.0,
    )
    out = tl.sum(o * w[:, :, None], 1) / tl.where(w_sum > 0.0, w_sum, 1.0)[:, None]
    tl.store(
        OUT + rows[:, None].to(tl.int64) * D + cols[None, :],
        out.to(OUT.dtype.element_ty),
        mask=row_ok[:, None],
    )


@triton.jit
def _key_split(CACHE_SEQLENS, batch, max_programs, BLOCK_B: tl.constexpr, MIN_KEYS: tl.constexpr):
    """Lengths, their inclusive prefix sums, the total T and the number of programs per KV head
    that split the T concatenated keys (at least MIN_KEYS each)."""
    b = tl.arange(0, BLOCK_B)
    lens = tl.load(CACHE_SEQLENS + b, mask=b < batch, other=0)
    cum = tl.cumsum(lens, 0)
    total = tl.sum(lens).to(tl.int64)
    return lens, cum, total, tl.minimum(max_programs, tl.maximum(total // MIN_KEYS, 1))


@triton.jit
def _persistent_partial_kernel(
    Q,
    K_CACHE,
    V_CACHE,
    PAGE_TABLE,
    CACHE_SEQLENS,
    TREE_MASK,
    PART_O,  # [slots, HKV, BLOCK_M, D] fp32; program c's part of request b is slot c + b
    PART_LSE,  # [slots, HKV, BLOCK_M] fp32
    stride_pt,
    stride_k,
    stride_v,
    batch,
    qk_scale_log2,
    Q_LEN: tl.constexpr,
    HQ: tl.constexpr,
    HKV: tl.constexpr,
    D: tl.constexpr,
    BLOCK_B: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    MIN_KEYS: tl.constexpr,
):
    """Program (c, KV head) of a one-wave grid: keys [c T / P, (c + 1) T / P) of all requests'
    T keys end to end, one partial per request it touches (full attention only)."""
    tl.extra.cuda.gdc_wait()
    tl.extra.cuda.gdc_launch_dependents()
    c = tl.program_id(0)
    kvh = tl.program_id(1)
    lens, cum, total, progs = _key_split(
        CACHE_SEQLENS, batch, tl.num_programs(0), BLOCK_B, MIN_KEYS
    )
    if c >= progs:
        return
    x = c * total // progs
    hi = (c + 1) * total // progs
    rows = tl.arange(0, BLOCK_M)
    row_ok = rows < Q_LEN * (HQ // HKV)
    cols = tl.arange(0, D)
    while x < hi:
        req = tl.sum((cum <= x).to(tl.int32))
        kv_len = tl.load(CACHE_SEQLENS + req)
        first = tl.sum(tl.where(tl.arange(0, BLOCK_B) < req, lens, 0)).to(tl.int64)
        end = tl.minimum(hi - first, kv_len)
        o, lse = _attend_chunk(
            Q,
            K_CACHE,
            V_CACHE,
            PAGE_TABLE,
            TREE_MASK,
            stride_pt,
            stride_k,
            stride_v,
            qk_scale_log2,
            req,
            kvh,
            kv_len,
            (x - first).to(tl.int32),
            end.to(tl.int32),
            Q_LEN,
            HQ,
            HKV,
            D,
            -1,
            BLOCK_M,
            BLOCK_N,
        )
        part_row = ((c + req).to(tl.int64) * HKV + kvh) * BLOCK_M + rows
        tl.store(PART_O + part_row[:, None] * D + cols[None, :], o, mask=row_ok[:, None])
        tl.store(PART_LSE + part_row, lse, mask=row_ok)
        x = first + end


# Per (query row, head): the FP32 merge of _split_kv_combine_kernel over the slots of the
# programs that cover the row's request, SLOT_BLOCK at a time in program order.
@triton.jit
def _persistent_combine_kernel(
    PART_O,
    PART_LSE,
    CACHE_SEQLENS,
    OUT,  # [batch * Q_LEN * HQ, D] bf16
    batch,
    max_programs,
    Q_LEN: tl.constexpr,
    HQ: tl.constexpr,
    HKV: tl.constexpr,
    D: tl.constexpr,
    BLOCK_B: tl.constexpr,
    BLOCK_M: tl.constexpr,
    MIN_KEYS: tl.constexpr,
    SLOT_BLOCK: tl.constexpr,
):
    tl.extra.cuda.gdc_wait()
    tl.extra.cuda.gdc_launch_dependents()
    G: tl.constexpr = HQ // HKV
    row = tl.program_id(0)
    req = row // (Q_LEN * HQ)
    head = row % HQ
    lens, cum, total, progs = _key_split(
        CACHE_SEQLENS, batch, max_programs, BLOCK_B, MIN_KEYS
    )
    kv_len = tl.load(CACHE_SEQLENS + req)
    first = tl.sum(tl.where(tl.arange(0, BLOCK_B) < req, lens, 0)).to(tl.int64)
    t = tl.maximum(total, 1)
    c_lo = ((first + 1) * progs + t - 1) // t - 1
    c_hi = ((first + kv_len) * progs + t - 1) // t - 1
    n_slots = tl.where(kv_len > 0, c_hi - c_lo + 1, 0).to(tl.int32)
    r = ((row // HQ) % Q_LEN) * G + head % G
    base = ((c_lo + req) * HKV + head // G) * BLOCK_M + r
    cols = tl.arange(0, D)
    m = tl.full((), float("-inf"), tl.float32)
    w_sum = tl.zeros((), tl.float32)
    acc = tl.zeros([D], tl.float32)
    for s0 in range(0, n_slots, SLOT_BLOCK):
        sl = s0 + tl.arange(0, SLOT_BLOCK)
        ok = sl < n_slots
        idx = base + sl.to(tl.int64) * (HKV * BLOCK_M)
        lse = tl.load(PART_LSE + idx, mask=ok, other=float("-inf"))
        m_new = tl.maximum(m, tl.max(lse, 0))
        m_ref = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.exp2(m - m_ref)
        w = tl.exp2(lse - m_ref)
        o = tl.load(PART_O + idx[:, None] * D + cols[None, :], mask=ok[:, None], other=0.0)
        acc = acc * alpha + tl.sum(o * w[:, None], 0)
        w_sum = w_sum * alpha + tl.sum(w, 0)
        m = m_new
    out = acc / tl.where(w_sum > 0.0, w_sum, 1.0)
    tl.store(OUT + row.to(tl.int64) * D + cols, out.to(OUT.dtype.element_ty))


_LOG2_E = 1.4426950408889634  # the kernels keep scores and log-sum-exps in base 2


def supports_fp8_split_kv(
    batch: int,
    q_len: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    window: int,
    tree: bool = False,
) -> bool:
    """q_len <= 16, <= 128 query rows per KV head, head_dim 64 (the tuned shape).
    ``tree``: the caller passes a ``tree_mask``, which only these kernels read."""
    if num_q_heads % num_kv_heads or head_dim != 64:
        return False
    if window >= 0 and batch > 8 and not tree:
        return False  # larger sliding-window batches: FA3 already fills the GPU
    return 1 <= q_len <= 16 and q_len * (num_q_heads // num_kv_heads) <= 128


# One wave of the persistent kernel: its tile (BLOCK_M 64, BLOCK_N 64, 4 warps) is compiled
# to at most 128 registers per thread, so four CTAs fill an SM's 64K registers.
_PERSISTENT_CTAS_PER_SM = 4
_PERSISTENT_MIN_BATCH = 8
_MIN_KEYS = 256


def _persistent_split_kv(
    q, k_cache, v_cache, page_table, cache_seqlens, q_len, qk_scale_log2, out, tree_mask
):
    num_tokens, hq, d = q.shape
    batch, hkv = cache_seqlens.shape[0], k_cache.shape[-2]
    progs = max(1, _PERSISTENT_CTAS_PER_SM * _num_sms(q.device) // hkv)
    block_b = triton.next_power_of_2(batch)
    part_o = q.new_empty((progs + batch, hkv, 64, d), dtype=torch.float32)
    part_lse = q.new_empty((progs + batch, hkv, 64), dtype=torch.float32)
    _persistent_partial_kernel[(progs, hkv)](
        q,
        k_cache,
        v_cache,
        page_table,
        cache_seqlens,
        tree_mask,
        part_o,
        part_lse,
        page_table.stride(0),
        k_cache.stride(0),
        v_cache.stride(0),
        batch,
        qk_scale_log2,
        Q_LEN=q_len,
        HQ=hq,
        HKV=hkv,
        D=d,
        BLOCK_B=block_b,
        BLOCK_M=64,
        BLOCK_N=64,
        MIN_KEYS=_MIN_KEYS,
        num_warps=4,
        num_stages=3,
        maxnreg=128,
        launch_pdl=True,
    )
    _persistent_combine_kernel[(num_tokens * hq,)](
        part_o,
        part_lse,
        cache_seqlens,
        out,
        batch,
        progs,
        Q_LEN=q_len,
        HQ=hq,
        HKV=hkv,
        D=d,
        BLOCK_B=block_b,
        BLOCK_M=64,
        MIN_KEYS=_MIN_KEYS,
        SLOT_BLOCK=16,
        num_warps=1,
        launch_pdl=True,
    )


def fp8_split_kv_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    page_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    q_len: int,
    softmax_scale: float,
    window: int = -1,
    out: Optional[torch.Tensor] = None,
    tree_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """``q``: [batch * q_len, HQ, D] fp8, request-major; caches: [slots, (1,) HKV, D] fp8;
    ``page_table[b, p]``: slot of position ``p`` of request ``b``. Returns BF16 like q.
    On SM90 the Triton kernels also launch as PDL dependents of the previous kernel. The CUDA kernel is always a PDL
    launch and reads cache_seqlens / page_table before its wait.
    ``tree_mask``: [batch * q_len] uint8 ancestor bits per query token (a token tree)."""
    num_tokens, hq, d = q.shape
    batch = cache_seqlens.shape[0]
    assert num_tokens == batch * q_len, "fixed q_len per request"
    hkv = k_cache.shape[-2]
    for c in (k_cache, v_cache):
        assert (
            c.stride(-1) == 1
            and c.stride(-2) == d
            and (c.dim() == 3 or c.shape[1] == 1)
        )
    qk_scale_log2 = softmax_scale * _LOG2_E
    g = hq // hkv
    block_m = max(16, triton.next_power_of_2(q_len * g))
    if (
        window < 0
        and block_m == 64
        and batch >= _PERSISTENT_MIN_BATCH
        and torch.cuda.get_device_capability(q.device) == (9, 0)
    ):
        if out is None:
            out = q.new_empty(q.shape, dtype=torch.bfloat16)
        _persistent_split_kv(
            q, k_cache, v_cache, page_table, cache_seqlens, q_len, qk_scale_log2, out, tree_mask
        )
        return out
    split_mult = 4 if batch <= 8 else 8
    block_n = 128 if (batch == 1 and window < 0) or block_m < 64 else 64
    num_stages = 2 if window >= 0 else 3
    # About split_mult programs per SM; depends only on the batch shape (graph-safe).
    sms, heads = _num_sms(q.device), batch * hkv
    splits = min(-(-split_mult * sms // heads), _CTAS_PER_SM * sms // heads)
    splits = max(1, min(128, splits))
    if window >= 0:
        splits = min(splits, max(1, -(-(window + 64) // 128)))
    part_o = q.new_empty((splits, num_tokens, hq, d), dtype=torch.float32)
    part_lse = q.new_empty((splits, num_tokens, hq), dtype=torch.float32)
    _split_kv_partial_kernel[(splits, heads)](
        q,
        k_cache,
        v_cache,
        page_table,
        cache_seqlens,
        tree_mask,
        part_o,
        part_lse,
        page_table.stride(0),
        k_cache.stride(0),
        v_cache.stride(0),
        num_tokens,
        qk_scale_log2,
        Q_LEN=q_len,
        HQ=hq,
        HKV=hkv,
        D=d,
        WINDOW=window,
        NUM_SPLITS=splits,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        USE_PDL=True,
        num_warps=4,
        num_stages=num_stages,
        launch_pdl=True,
    )
    if out is None:
        out = q.new_empty(q.shape, dtype=torch.bfloat16)
    n_rows = num_tokens * hq
    splits_p2 = triton.next_power_of_2(splits)
    block_r = triton.next_power_of_2(max(1, min(16, 4096 // (splits_p2 * d))))
    _split_kv_combine_kernel[(triton.cdiv(n_rows, block_r),)](
        part_o,
        part_lse,
        cache_seqlens,
        out,
        n_rows,
        Q_LEN=q_len,
        HQ=hq,
        WINDOW=window,
        NUM_SPLITS=splits,
        SPLITS_P2=splits_p2,
        D=d,
        BLOCK_N=block_n,
        BLOCK_R=block_r,
        USE_PDL=True,
        num_warps=4,
        launch_pdl=True,
    )
    return out
