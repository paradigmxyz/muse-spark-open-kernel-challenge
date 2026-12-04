"""Fused gated GQA attention for a speculative verify block over a paged FP8 KV cache.

Replaces, per attention layer of a target-verify forward:
    q, k = qk_rms_norm(qkv) (+ interleaved RoPE)
    kv_cache[cache_loc] = fp8(k), fp8(v)
    o = paged_causal_attention(fp8(q), kv_cache, page_table, window)
    out = rms_norm(o) * sigmoid(gate)

Two launches:

1. ``_verify_split_kernel`` (grid: requests * KV heads, splits). A program owns one
   KV head of one request, its query heads for all block tokens, and one split of
   the cached range. It streams its split of the cache through the page table with
   an online softmax (QK^T as an FP8 MMA, P and V in fp16 for the PV MMA) and writes
   a normalized partial output and its log2-sum-exp. The last split also builds the
   block's own K/V, stores them at ``cache_loc`` and attends them causally from
   registers, so no program reads a row another program writes.
2. ``_verify_combine_kernel`` (grid: tokens * query heads) merges the splits and
   applies the output norm and gate.

Used in MuseSpark1x attention. The query scale is folded into the softmax scale.
"""

from __future__ import annotations

import functools
from typing import Optional

import torch
import triton
import triton.language as tl

from sglang.kernels.jit.utils import is_arch_support_pdl

HEAD_DIM = 64
LOG2E = 1.4426950408889634
# Cached keys per MMA tile; one tile is a [query rows, 64] x [64, 64] FP8 dot.
BLOCK_N = 64
# A split shorter than two tiles is mostly launch and merge overhead.
MIN_CHUNK = 128
MAX_SPLITS = 128
# One program keeps every query row of its KV head in registers; 64 is the largest
# row count measured on H200 (8 block tokens x 8 query heads per KV head).
MAX_QUERY_ROWS = 64
# Programs per SM that keep the FP8 MMA and softmax chains of an SM overlapped.
# Measured on H200 (132 SMs): full-context layers are bound by the per-program chain
# and want many short splits; a 2048-key window wants fewer, longer ones.
FULL_PROGRAMS_PER_SM = 8
WINDOW_PROGRAMS_PER_SM = 2


@triton.jit
def _rope(x, x_partner, pos, COS_SIN, d, valid, D: tl.constexpr):
    # Interleaved pairs through RotaryEmbedding's table ([max_pos, D] fp32, cos
    # then sin halves), as the per-stage QK norm kernel rotates them.
    row = COS_SIN + pos.to(tl.int64)[:, None] * D + (d // 2)[None, :]
    cos = tl.load(row, mask=valid[:, None], other=1.0)
    sin = tl.load(row + D // 2, mask=valid[:, None], other=0.0)
    is_even = (d % 2 == 0)[None, :]
    return tl.where(is_even, x * cos - x_partner * sin, x_partner * sin + x * cos)


@triton.jit
def _softmax_pv(s, v, m_i, l_i, acc, qk_scale):
    # Online softmax in log2 units; m_i is the running max already scaled.
    m_new = tl.maximum(m_i, tl.max(s, 1) * qk_scale)
    alpha = tl.exp2(m_i - m_new)
    p = tl.exp2(s * qk_scale - m_new[:, None])
    l_i = l_i * alpha + tl.sum(p, 1)
    acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), v.to(tl.float16))
    return m_new, l_i, acc


@triton.jit
def _cached_tile(
    q,
    t,  # [BLOCK_N] cached positions of this tile
    hi,
    first_visible,  # [M] lowest position each query row may attend
    page_table_row,
    K_CACHE,
    V_CACHE,
    h0,
    d,
    m_i,
    l_i,
    acc,
    qk_scale,
    HKV: tl.constexpr,
    WINDOW: tl.constexpr,
    MASKED: tl.constexpr,
):
    if MASKED:
        in_range = t < hi
        slot = tl.load(page_table_row + t, mask=in_range, other=0)
        off = (slot.to(tl.int64) * HKV + h0) * 64
        key_mask = in_range[:, None]
        k = tl.load(K_CACHE + off[:, None] + d[None, :], mask=key_mask, other=0.0)
        v = tl.load(V_CACHE + off[:, None] + d[None, :], mask=key_mask, other=0.0)
    else:
        slot = tl.load(page_table_row + t)
        off = (slot.to(tl.int64) * HKV + h0) * 64
        k = tl.load(K_CACHE + off[:, None] + d[None, :])
        v = tl.load(V_CACHE + off[:, None] + d[None, :])
    s = tl.dot(q, tl.trans(k))
    if MASKED:
        valid = in_range[None, :]
        if WINDOW > 0:
            valid = valid & (t[None, :] >= first_visible[:, None])
        s = tl.where(valid, s, float("-inf"))
    return _softmax_pv(s, v, m_i, l_i, acc, qk_scale)


@triton.jit
def _verify_split_kernel(
    QKV,  # [T, (2*HQ + 2*HKV) * 64] bf16, q | k | v | gate
    POS,  # [T] positions, consecutive within a request; only read when ROPE
    K_CACHE,  # [slots, HKV, 64] fp8 e4m3, page size 1; the block's rows are written
    V_CACHE,
    PAGE_TABLE,  # [B, >= max cached tokens] int32 slot per cached position
    CACHE_SEQLENS,  # [B] int32 cached tokens including the block
    CACHE_LOC,  # [T] slot of each block token; slot 0 is never written
    COS_SIN,  # [max_pos, 64] fp32, cos then sin halves; only read when ROPE
    O_PART,  # [T, HQ, num_splits, 64] fp32
    LSE_PART,  # [T, HQ, num_splits] fp32, log2 units
    page_table_stride,
    max_cached,  # page-table width; bounds every page-table read
    qk_scale,  # softmax scale * log2(e)
    num_splits,
    EPS: tl.constexpr,
    HQ: tl.constexpr,
    HKV: tl.constexpr,
    L: tl.constexpr,
    G: tl.constexpr,
    M: tl.constexpr,
    LT: tl.constexpr,
    WINDOW: tl.constexpr,
    ROPE: tl.constexpr,
    BLOCK_N: tl.constexpr,
    TAIL_SPLIT: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    D: tl.constexpr = 64
    W: tl.constexpr = (2 * HQ + 2 * HKV) * D
    ROWS: tl.constexpr = L * G
    if USE_PDL:
        # The combine kernel may launch now; it waits before reading the partials.
        tl.extra.cuda.gdc_launch_dependents()
    # Programs of one split for adjacent KV heads run side by side.
    split = tl.program_id(1)
    pg = tl.program_id(0)
    b = pg // HKV
    h0 = pg % HKV
    # Cached tokens before the block; clamped so a stale length cannot index
    # outside the page-table row.
    seq = tl.load(CACHE_SEQLENS + b) - L
    seq = tl.minimum(tl.maximum(seq, 0), max_cached)

    d = tl.arange(0, D)

    # Query row r = j * G + g: block token j, query head h0 * G + g.
    r = tl.arange(0, M)
    j = (r % ROWS) // G
    g = r % G
    row_valid = r < ROWS
    tok = (b * L + j).to(tl.int64)
    q_addr = (tok * W + (h0 * G + g) * D)[:, None] + d[None, :]
    x = tl.load(QKV + q_addr, mask=row_valid[:, None], other=0.0).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x, 1) / D + EPS)
    x = (x * inv[:, None]).to(tl.bfloat16).to(tl.float32)
    if ROPE:
        # A request's block positions are consecutive, so only its first is read.
        pos0 = tl.load(POS + b.to(tl.int64) * L)
        x_partner = tl.load(QKV + (q_addr ^ 1), mask=row_valid[:, None], other=0.0)
        x_partner = (x_partner.to(tl.float32) * inv[:, None]).to(tl.bfloat16)
        x = _rope(x, x_partner.to(tl.float32), pos0 + j, COS_SIN, d, row_valid, D)
    # As the per-stage chain does: bf16 out of the QK norm, then E4M3 for an FP8 cache.
    q = x.to(tl.bfloat16).to(tl.float32).to(tl.float8e4nv)

    # Row j attends cached [seq + j - WINDOW + 1, seq) and block tokens i <= j, so
    # the cached range any row needs is [start, seq).
    if WINDOW > 0:
        start = tl.maximum(seq - WINDOW + 1, 0)
    else:
        start = seq * 0
    first_visible = seq + j - WINDOW + 1
    # Split s covers [start + s*chunk, min(start + (s+1)*chunk, seq)); with
    # TAIL_SPLIT the last split's range is empty and it only handles the block.
    n = seq - start
    chunk = tl.cdiv(tl.cdiv(n, num_splits - TAIL_SPLIT), BLOCK_N) * BLOCK_N
    lo = start + split * chunk
    hi = tl.minimum(lo + chunk, seq)

    m_i = tl.full([M], -1.0e30, tl.float32)
    l_i = tl.zeros([M], tl.float32)
    acc = tl.zeros([M, D], tl.float32)
    n_off = tl.arange(0, BLOCK_N)
    page_table_row = PAGE_TABLE + b.to(tl.int64) * page_table_stride
    # Whole tiles of a full-context layer run unmasked; the remainder, and every
    # tile of a windowed layer, is masked.
    if WINDOW > 0:
        bulk_hi = lo
    else:
        bulk_hi = lo + (tl.maximum(hi - lo, 0) // BLOCK_N) * BLOCK_N
    for t0 in range(lo, bulk_hi, BLOCK_N):
        m_i, l_i, acc = _cached_tile(
            q,
            t0 + n_off,
            hi,
            first_visible,
            page_table_row,
            K_CACHE,
            V_CACHE,
            h0,
            d,
            m_i,
            l_i,
            acc,
            qk_scale,
            HKV,
            WINDOW,
            False,
        )
    for t0 in range(bulk_hi, hi, BLOCK_N):
        m_i, l_i, acc = _cached_tile(
            q,
            t0 + n_off,
            hi,
            first_visible,
            page_table_row,
            K_CACHE,
            V_CACHE,
            h0,
            d,
            m_i,
            l_i,
            acc,
            qk_scale,
            HKV,
            WINDOW,
            True,
        )

    if split == num_splits - 1:
        # The block's own tokens, positions seq + i. Their slots are disjoint from
        # every cached slot, so these writes never alias a row any split reads.
        i = tl.arange(0, LT)
        i_valid = i < L
        new_tok = (b * L + i).to(tl.int64)
        k_addr = (new_tok * W + (HQ + h0) * D)[:, None] + d[None, :]
        kx = tl.load(QKV + k_addr, mask=i_valid[:, None], other=0.0).to(tl.float32)
        kx = kx * tl.rsqrt(tl.sum(kx * kx, 1) / D + EPS)[:, None]
        kx = kx.to(tl.bfloat16).to(tl.float32)
        if ROPE:
            ks = tl.load(QKV + (k_addr ^ 1), mask=i_valid[:, None], other=0.0)
            ks = ks.to(tl.float32)
            ks = ks * tl.rsqrt(tl.sum(ks * ks, 1) / D + EPS)[:, None]
            ks = ks.to(tl.bfloat16).to(tl.float32)
            kx = _rope(kx, ks, pos0 + i, COS_SIN, d, i_valid, D)
        k8 = kx.to(tl.bfloat16).to(tl.float32).to(tl.float8e4nv)
        v_addr = (new_tok * W + (HQ + HKV + h0) * D)[:, None] + d[None, :]
        vx = tl.load(QKV + v_addr, mask=i_valid[:, None], other=0.0).to(tl.float32)
        v8 = vx.to(tl.float8e4nv)
        loc = tl.load(CACHE_LOC + new_tok, mask=i_valid, other=0).to(tl.int64)
        # Slot zero is reserved for CUDA-graph padding.
        store_mask = (i_valid & (loc != 0))[:, None]
        dst = (loc * HKV + h0) * D
        tl.store(K_CACHE + dst[:, None] + d[None, :], k8, mask=store_mask)
        tl.store(V_CACHE + dst[:, None] + d[None, :], v8, mask=store_mask)
        s = tl.dot(q, tl.trans(k8))
        valid = i_valid[None, :] & (i[None, :] <= j[:, None])
        if WINDOW > 0:
            valid = valid & (i[None, :] >= (j - WINDOW + 1)[:, None])
        s = tl.where(valid, s, float("-inf"))
        m_i, l_i, acc = _softmax_pv(s, v8, m_i, l_i, acc, qk_scale)

    lse = tl.where(l_i > 0, m_i + tl.log2(tl.maximum(l_i, 1e-30)), float("-inf"))
    o = acc / tl.maximum(l_i, 1e-30)[:, None]
    part = (tok * HQ + h0 * G + g) * num_splits + split
    tl.store(LSE_PART + part, lse, mask=row_valid)
    tl.store(O_PART + (part * D)[:, None] + d[None, :], o, mask=row_valid[:, None])


@triton.jit
def _verify_combine_kernel(
    O_PART,
    LSE_PART,
    QKV,
    OUT,  # [T, HQ * 64] bf16
    num_splits,
    EPS: tl.constexpr,
    HQ: tl.constexpr,
    HKV: tl.constexpr,
    SPLIT_BLOCK: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    D: tl.constexpr = 64
    W: tl.constexpr = (2 * HQ + 2 * HKV) * D
    pid = tl.program_id(0)  # token * HQ + query head
    tok = pid // HQ
    hq = pid % HQ
    d = tl.arange(0, D)
    sidx = tl.arange(0, SPLIT_BLOCK)
    split_mask = sidx < num_splits
    base = pid.to(tl.int64) * num_splits
    gate_addr = tok.to(tl.int64) * W + (HQ + 2 * HKV) * D + hq * D + d
    gate = tl.load(QKV + gate_addr).to(tl.float32)
    if USE_PDL:
        # Everything below reads the split kernel's partials.
        tl.extra.cuda.gdc_wait()
    lse = tl.load(LSE_PART + base + sidx, mask=split_mask, other=float("-inf"))
    o = tl.load(
        O_PART + (base + sidx)[:, None] * D + d[None, :],
        mask=split_mask[:, None],
        other=0.0,
    )
    w = tl.exp2(lse - tl.max(lse, 0))
    a = tl.sum(o * w[:, None], 0) / tl.sum(w, 0)
    inv = tl.rsqrt(tl.sum(a * a, 0) / D + EPS)
    y = a * inv * tl.sigmoid(gate)
    tl.store(OUT + pid.to(tl.int64) * D + d, y.to(tl.bfloat16))


@functools.lru_cache(maxsize=None)
def _num_sm(device: torch.device) -> int:
    return torch.cuda.get_device_properties(device).multi_processor_count


def verify_num_splits(
    *, batch_size: int, num_kv_heads: int, window: int, max_cached: int, num_sm: int
) -> tuple[int, int]:
    """``(num_splits, tail_split)`` for a launch; any ``num_splits >= 1 + tail_split``
    partitions the cached range exactly, this only picks how many.

    Enough splits to put the target number of programs on every SM, but none
    shorter than ``MIN_CHUNK`` keys of the widest range a request can have. A
    windowed layer gets one extra split that only handles the block's own tokens,
    which keeps them off the critical path of the last cached split.
    """
    programs = batch_size * num_kv_heads
    if window > 0:
        target, widest, tail_split = WINDOW_PROGRAMS_PER_SM * num_sm, window, 1
    else:
        target, widest, tail_split = FULL_PROGRAMS_PER_SM * num_sm, max_cached, 0
    widest = max(1, min(widest, max_cached))
    num_splits = min(
        triton.cdiv(target, programs), triton.cdiv(widest, MIN_CHUNK), MAX_SPLITS
    )
    return max(1, num_splits) + tail_split, tail_split


def muse_spark_verify_attention_supported(
    *,
    qkv: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    page_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    cache_loc: torch.Tensor,
    positions: Optional[torch.Tensor],
    cos_sin_cache: Optional[torch.Tensor],
    block_len: int,
    num_q_heads: int,
    num_kv_heads: int,
) -> bool:
    """Shape, dtype and layout contract of ``muse_spark_verify_attention``."""
    width = (2 * num_q_heads + 2 * num_kv_heads) * HEAD_DIM
    kv_shape = (num_kv_heads, HEAD_DIM)
    if block_len < 1 or num_q_heads % num_kv_heads:
        return False
    num_tokens = qkv.shape[0]
    batch_size = num_tokens // block_len
    return (
        block_len * (num_q_heads // num_kv_heads) <= MAX_QUERY_ROWS
        and qkv.is_cuda
        and qkv.dtype == torch.bfloat16
        and qkv.dim() == 2
        and qkv.shape[1] == width
        and qkv.is_contiguous()
        and num_tokens > 0
        and num_tokens == batch_size * block_len
        and all(
            cache.dtype == torch.float8_e4m3fn
            and cache.dim() == 3
            and cache.shape[1:] == kv_shape
            and cache.is_contiguous()
            for cache in (k_cache, v_cache)
        )
        and page_table.dtype == torch.int32
        and page_table.dim() == 2
        and page_table.shape[0] >= batch_size
        and page_table.stride(1) == 1
        and cache_seqlens.dtype == torch.int32
        and cache_seqlens.dim() == 1
        and cache_seqlens.shape[0] >= batch_size
        and cache_seqlens.is_contiguous()
        and cache_loc.dtype in (torch.int32, torch.int64)
        and cache_loc.dim() == 1
        and cache_loc.shape[0] >= num_tokens
        and cache_loc.is_contiguous()
        and (
            positions is None
            or (
                positions.dtype in (torch.int32, torch.int64)
                and positions.dim() == 1
                and positions.shape[0] >= num_tokens
                and positions.is_contiguous()
                and cos_sin_cache is not None
                and cos_sin_cache.dtype == torch.float32
                and cos_sin_cache.dim() == 2
                and cos_sin_cache.shape[1] == HEAD_DIM
                and cos_sin_cache.is_contiguous()
            )
        )
    )


def muse_spark_verify_attention(
    *,
    qkv: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    page_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    cache_loc: torch.Tensor,
    positions: Optional[torch.Tensor],
    cos_sin_cache: Optional[torch.Tensor],
    block_len: int,
    num_q_heads: int,
    num_kv_heads: int,
    softmax_scale: float,
    window: int,
    eps: float,
) -> torch.Tensor:
    """Causal gated attention of ``block_len`` new tokens per request over a paged
    FP8 E4M3 KV cache (page size 1, unit K/V scales), storing the block's K/V.

    ``qkv`` is ``[batch * block_len, (2*num_q_heads + 2*num_kv_heads) * 64]`` bf16,
    request-major, laid out ``q | k | v | gate``. Request ``b`` has
    ``cache_seqlens[b] - block_len`` cached tokens whose slots are
    ``page_table[b, :that]``; block token ``j`` attends them and block tokens
    ``<= j``, limited to the last ``window`` positions including itself when
    ``window > 0``. ``k_cache`` / ``v_cache`` are ``[slots, num_kv_heads, 64]`` and
    receive the block's K/V at ``cache_loc`` (slot 0 is skipped). With
    ``positions``, RoPE is applied through ``cos_sin_cache`` (RotaryEmbedding's
    ``[max_pos, 64]`` fp32 table); positions must be consecutive within a request's
    block (only the block's first position is read). Returns
    ``rms_norm(attention) * sigmoid(gate)`` as ``[tokens, num_q_heads * 64]`` bf16.

    Callers check ``muse_spark_verify_attention_supported`` first.
    """
    device = qkv.device
    num_tokens = qkv.shape[0]
    batch_size = num_tokens // block_len
    group = num_q_heads // num_kv_heads
    use_rope = positions is not None
    max_cached = page_table.shape[1]
    num_splits, tail_split = verify_num_splits(
        batch_size=batch_size,
        num_kv_heads=num_kv_heads,
        window=window,
        max_cached=max_cached,
        num_sm=_num_sm(device),
    )
    o_part = torch.empty(
        (num_tokens, num_q_heads, num_splits, HEAD_DIM),
        dtype=torch.float32,
        device=device,
    )
    lse_part = torch.empty(
        (num_tokens, num_q_heads, num_splits), dtype=torch.float32, device=device
    )
    out = torch.empty(
        (num_tokens, num_q_heads * HEAD_DIM), dtype=torch.bfloat16, device=device
    )
    use_pdl = is_arch_support_pdl()

    _verify_split_kernel[(batch_size * num_kv_heads, num_splits)](
        qkv,
        positions if use_rope else qkv,
        k_cache,
        v_cache,
        page_table,
        cache_seqlens,
        cache_loc,
        cos_sin_cache if use_rope else lse_part,
        o_part,
        lse_part,
        page_table.stride(0),
        max_cached,
        softmax_scale * LOG2E,
        num_splits,
        EPS=eps,
        HQ=num_q_heads,
        HKV=num_kv_heads,
        L=block_len,
        G=group,
        M=max(16, triton.next_power_of_2(block_len * group)),
        LT=max(16, triton.next_power_of_2(block_len)),
        WINDOW=window,
        ROPE=use_rope,
        BLOCK_N=BLOCK_N,
        TAIL_SPLIT=tail_split,
        USE_PDL=use_pdl,
        num_warps=4,
        num_stages=6,
    )
    split_block = max(2, triton.next_power_of_2(num_splits))
    _verify_combine_kernel[(num_tokens * num_q_heads,)](
        o_part,
        lse_part,
        qkv,
        out,
        num_splits,
        EPS=eps,
        HQ=num_q_heads,
        HKV=num_kv_heads,
        SPLIT_BLOCK=split_block,
        USE_PDL=use_pdl,
        num_warps=4 if split_block >= 64 else 1,
        **({"launch_pdl": True} if use_pdl else {}),
    )
    return out
