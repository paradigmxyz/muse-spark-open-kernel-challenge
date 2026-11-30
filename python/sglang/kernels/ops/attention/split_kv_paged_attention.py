"""Split-KV verify attention over a paged FP8 KV cache.

For GQA layers with few KV heads per rank, FA3's paged-KV path reads each token's
cache row once per KV head (each CTA owns one head), gathering it row by row
through the page table and transposing FP8 V in the kernel. Here one program
owns one KV head of a span of a request's keys and gathers each token's rows;
a request's KV heads are adjacent in the grid, so they run together and the
rest of each row they read comes from L2. A second kernel merges the spans.
It takes the forwards with many query rows per KV head (speculative verify);
fewer rows (plain decode) keep FA3.

Forwards of up to 512 tokens under a window have two more forms of the span
kernel: one without a loop for spans of a single tile (few requests), and one
that skips the mask on the tiles every query sees (many requests).

Scores take the FP8 query and keys as FA3 does; P @ V runs in FP16 (FP8 values
convert to FP16 exactly) with FP32 accumulation. The merge can end with a
weightless per-head RMS norm and a sigmoid gate of the output
(``out_norm_gate``). On GPUs with programmatic dependent launch, each kernel's
prologue overlaps the end of the kernel before it.
"""

from typing import Optional, Tuple

import torch
import triton
import triton.language as tl

from sglang.kernels.jit.utils import is_arch_support_pdl
from sglang.srt.utils import get_device_core_count

_LOG2E = 1.4426950408889634


@triton.jit
def _split_bounds(
    cache_seqlens,
    cu_seqlens_q,
    b,
    split,
    window_left,
    NUM_SPLITS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HAS_WINDOW: tl.constexpr,
):
    """This split's keys [start, end) of request b, split evenly (in BLOCK_N
    tiles) from the request's actual length. The tiles before full_end are
    visible to every query of the request, so they skip the mask."""
    seqlen = tl.load(cache_seqlens + b)
    q_start = tl.load(cu_seqlens_q + b)
    q_len = tl.load(cu_seqlens_q + b + 1) - q_start
    q_pos0 = seqlen - q_len
    lo = 0
    if HAS_WINDOW:
        lo = tl.maximum(q_pos0 - window_left, 0)
    chunk = tl.maximum(tl.cdiv(tl.cdiv(seqlen - lo, NUM_SPLITS), BLOCK_N), 1) * BLOCK_N
    start = lo + split * chunk
    end = tl.minimum(start + chunk, seqlen)
    if HAS_WINDOW:
        # Short spans: one masked loop pipelines better than split loops.
        full_end = start
    else:
        # Keys up to the first query's position are visible to every query.
        full_end = tl.maximum(tl.minimum(end, q_pos0 + 1) - start, 0)
        full_end = start + full_end // BLOCK_N * BLOCK_N
    return q_start, q_len, q_pos0, start, end, full_end


@triton.jit
def _gather_rows(
    K_cache,
    V_cache,
    pt_row,
    stride_kn,
    stride_vn,
    offs_n,
    mask_n,
    cols,
    MASKED: tl.constexpr,
):
    """The K and V rows ([BLOCK_N, len(cols)]) of keys offs_n via the page table."""
    if MASKED:
        slot = tl.load(pt_row + offs_n, mask=mask_n, other=0).to(tl.int64)
        k = tl.load(
            K_cache + slot[:, None] * stride_kn + cols[None, :],
            mask=mask_n[:, None],
            other=0.0,
        )
        v = tl.load(
            V_cache + slot[:, None] * stride_vn + cols[None, :],
            mask=mask_n[:, None],
            other=0.0,
        )
    else:
        slot = tl.load(pt_row + offs_n).to(tl.int64)
        k = tl.load(K_cache + slot[:, None] * stride_kn + cols[None, :])
        v = tl.load(V_cache + slot[:, None] * stride_vn + cols[None, :])
    return k, v


@triton.jit
def _online_softmax(
    s,
    v,
    m_i,
    l_i,
    acc,
    offs_n,
    end,
    q_pos,
    window_left,
    qk_scale,
    MASKED: tl.constexpr,
    HAS_WINDOW: tl.constexpr,
    hides_keys=True,
):
    """Fold one tile of raw scores s [rows, BLOCK_N] and its values into the
    running max, sum and output of each query row (q_pos: the row's position).
    A masked tile keeps the keys key_lo <= key <= key_hi of each row, tested
    as one unsigned compare of key - key_lo against the row's key count;
    hides_keys: whether the tile hides any key from any row (else the test is
    skipped)."""
    if MASKED:
        if hides_keys:
            key_hi = tl.minimum(q_pos, end - 1)
            key_lo = tl.zeros_like(q_pos)
            if HAS_WINDOW:
                key_lo = tl.maximum(q_pos - window_left, 0)
            span = tl.maximum(key_hi - key_lo + 1, 0).to(tl.uint32, bitcast=True)
            rel = (offs_n[None, :] - key_lo[:, None]).to(tl.uint32, bitcast=True)
            s = tl.where(rel < span[:, None], s, float("-inf"))
    m_new = tl.maximum(m_i, tl.max(s, 1))
    m_use = m_new
    if MASKED:
        m_use = tl.where(m_new == float("-inf"), 0.0, m_new)
    p = tl.math.exp2(s * qk_scale - (m_use * qk_scale)[:, None])
    alpha = tl.math.exp2((m_i - m_use) * qk_scale)
    l_i = l_i * alpha + tl.sum(p, 1)
    acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), v.to(tl.float16))
    return m_new, l_i, acc


@triton.jit
def _store_partial(
    O_part, LSE_part, m_i, l_i, acc, split, tok, head, dims, row_valid, qk_scale,
    stride_os, stride_ot, stride_oh, stride_ls, stride_lt,
):  # fmt: skip
    """Store a span's output and log-sum-exp for its query rows (tok, head) as
    their partial number `split`."""
    o_off = (
        split * stride_os + tok[:, None] * stride_ot + head[:, None] * stride_oh
        + dims[None, :]
    )  # fmt: skip
    lse_off = split * stride_ls + tok * stride_lt + head
    has_keys = l_i > 0
    lse = tl.where(has_keys, m_i * qk_scale + tl.math.log2(l_i), float("-inf"))
    out = acc / tl.where(has_keys, l_i, 1.0)[:, None]
    tl.store(O_part + o_off, out, mask=row_valid[:, None])
    tl.store(LSE_part + lse_off, lse, mask=row_valid)


@triton.jit
def _span_tile(
    q,
    m_i,
    l_i,
    acc,
    K_cache,
    V_cache,
    pt_row,
    stride_kn,
    stride_vn,
    n0,
    end,
    q_pos,
    window_left,
    qk_scale,
    cols,
    BLOCK_N: tl.constexpr,
    MASKED: tl.constexpr,
    HAS_WINDOW: tl.constexpr,
    hides_keys=True,
):
    # hides_keys: see _online_softmax.
    offs_n = n0 + tl.arange(0, BLOCK_N)
    mask_n = offs_n < end
    k, v = _gather_rows(
        K_cache, V_cache, pt_row, stride_kn, stride_vn, offs_n, mask_n, cols,
        MASKED,
    )  # fmt: skip
    s = tl.dot(q, tl.trans(k))
    return _online_softmax(
        s, v, m_i, l_i, acc, offs_n, end, q_pos, window_left, qk_scale,
        MASKED, HAS_WINDOW, hides_keys,
    )  # fmt: skip


@triton.jit
def _split_kv_per_head_kernel(
    Q,
    K_cache,
    V_cache,
    page_table,
    cache_seqlens,
    cu_seqlens_q,
    O_part,
    LSE_part,
    qk_scale,
    window_left,
    stride_qt,
    stride_qh,
    stride_kn,
    stride_vn,
    stride_pt,
    stride_os,
    stride_ot,
    stride_oh,
    stride_ls,
    stride_lt,
    NUM_SPLITS: tl.constexpr,
    KV_HEADS: tl.constexpr,
    GROUP: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    QLEN: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HAS_WINDOW: tl.constexpr,
    USE_PDL: tl.constexpr = False,
    SEEN_TILES: tl.constexpr = False,
):
    # One KV head per program.
    b = tl.program_id(0) // KV_HEADS
    kv_head = tl.program_id(0) % KV_HEADS
    split = tl.program_id(1)
    q_start, q_len, q_pos0, start, end, full_end = _split_bounds(
        cache_seqlens, cu_seqlens_q, b, split, window_left, NUM_SPLITS, BLOCK_N,
        HAS_WINDOW,
    )  # fmt: skip
    if start >= end:
        return
    if USE_PDL:
        # The query and this step's cache rows come from the previous kernel
        # (the lengths above were written before the step).
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()

    # Row r: query r // GROUP, head r % GROUP of this KV head's group.
    rows = tl.arange(0, QLEN * GROUP)
    dims = tl.arange(0, HEAD_DIM)
    qi = rows // GROUP
    head = kv_head * GROUP + rows % GROUP
    row_valid = qi < q_len
    tok = (q_start + qi).to(tl.int64)
    q = tl.load(
        Q + tok[:, None] * stride_qt + head[:, None] * stride_qh + dims[None, :],
        mask=row_valid[:, None],
        other=0.0,
    )
    q = q.to(K_cache.dtype.element_ty)
    q_pos = q_pos0 + qi
    cols = kv_head * HEAD_DIM + dims

    m_i = tl.full([QLEN * GROUP], float("-inf"), tl.float32)
    l_i = tl.zeros([QLEN * GROUP], tl.float32)
    acc = tl.zeros([QLEN * GROUP, HEAD_DIM], tl.float32)
    pt_row = page_table + b.to(tl.int64) * stride_pt
    if SEEN_TILES:
        # The keys every query of the request sees.
        seen_lo = tl.maximum(q_pos0 + q_len - 1 - window_left, 0)
        seen_hi = tl.minimum(q_pos0 + 1, end)
        for n0 in range(start, end, BLOCK_N):
            m_i, l_i, acc = _span_tile(
                q, m_i, l_i, acc, K_cache, V_cache, pt_row, stride_kn, stride_vn,
                n0, end, q_pos, window_left, qk_scale, cols, BLOCK_N,
                True, True, (n0 < seen_lo) | (n0 + BLOCK_N > seen_hi),
            )  # fmt: skip
    else:
        for n0 in range(start, full_end, BLOCK_N):
            m_i, l_i, acc = _span_tile(
                q, m_i, l_i, acc, K_cache, V_cache, pt_row, stride_kn, stride_vn,
                n0, end, q_pos, window_left, qk_scale, cols, BLOCK_N,
                False, HAS_WINDOW,
            )  # fmt: skip
        for n0 in range(full_end, end, BLOCK_N):
            m_i, l_i, acc = _span_tile(
                q, m_i, l_i, acc, K_cache, V_cache, pt_row, stride_kn, stride_vn,
                n0, end, q_pos, window_left, qk_scale, cols, BLOCK_N,
                True, HAS_WINDOW,
            )  # fmt: skip

    _store_partial(
        O_part, LSE_part, m_i, l_i, acc, split, tok, head, dims, row_valid, qk_scale,
        stride_os, stride_ot, stride_oh, stride_ls, stride_lt,
    )  # fmt: skip


@triton.jit
def _split_kv_tile_kernel(
    Q, K_cache, V_cache, page_table, cache_seqlens, cu_seqlens_q,
    O_part, LSE_part, qk_scale, window_left, stride_qt, stride_qh, stride_kn,
    stride_vn, stride_pt, stride_os, stride_ot, stride_oh, stride_ls, stride_lt,
    NUM_SPLITS: tl.constexpr,
    KV_HEADS: tl.constexpr,
    GROUP: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    QLEN: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HAS_WINDOW: tl.constexpr,
    USE_PDL: tl.constexpr = False,
    EARLY_MERGE: tl.constexpr = False,
):  # fmt: skip
    # The per-head form for spans of one BLOCK_N tile, no loop.
    if USE_PDL and EARLY_MERGE:
        # The merge kernel reads only the lengths before its own wait.
        tl.extra.cuda.gdc_launch_dependents()
    b = tl.program_id(0) // KV_HEADS
    kv_head = tl.program_id(0) % KV_HEADS
    split = tl.program_id(1)
    q_start, q_len, q_pos0, start, end, full_end = _split_bounds(
        cache_seqlens, cu_seqlens_q, b, split, window_left, NUM_SPLITS, BLOCK_N,
        HAS_WINDOW,
    )  # fmt: skip
    if start >= end:
        return
    rows = tl.arange(0, QLEN * GROUP)
    dims = tl.arange(0, HEAD_DIM)
    qi = rows // GROUP
    head = kv_head * GROUP + rows % GROUP
    row_valid = qi < q_len
    tok = (q_start + qi).to(tl.int64)
    q_pos = q_pos0 + qi
    cols = kv_head * HEAD_DIM + dims
    pt_row = page_table + b.to(tl.int64) * stride_pt
    offs_n = start + tl.arange(0, BLOCK_N)
    mask_n = offs_n < end
    is_new = mask_n & (offs_n >= q_pos0)
    is_old = offs_n < tl.minimum(end, q_pos0)
    # Every key's slot, then the older keys' rows: the page table was written before
    # the step and rows below q_pos0 by earlier forwards, none by a kernel of this one.
    slot = tl.load(pt_row + offs_n, mask=mask_n, other=0).to(tl.int64)
    k_ptr = K_cache + slot[:, None] * stride_kn + cols[None, :]
    v_ptr = V_cache + slot[:, None] * stride_vn + cols[None, :]
    k = tl.load(k_ptr, mask=is_old[:, None], other=0.0)
    v = tl.load(v_ptr, mask=is_old[:, None], other=0.0).to(tl.float16)
    # Each row's visible keys [key_lo, key_hi], as _online_softmax masks them.
    key_hi = tl.minimum(q_pos, end - 1)
    key_lo = tl.zeros_like(q_pos)
    if HAS_WINDOW:
        key_lo = tl.maximum(q_pos - window_left, 0)
    span = tl.maximum(key_hi - key_lo + 1, 0).to(tl.uint32, bitcast=True)
    rel = (offs_n[None, :] - key_lo[:, None]).to(tl.uint32, bitcast=True)
    seen = rel < span[:, None]
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        if not EARLY_MERGE:
            tl.extra.cuda.gdc_launch_dependents()
    if end > q_pos0:
        # This step's rows, written by the previous kernel: read after the wait above.
        k2 = tl.load(k_ptr, mask=is_new[:, None], other=0.0)
        v2 = tl.load(v_ptr, mask=is_new[:, None], other=0.0)
        k = tl.where(is_new[:, None], k2, k)
        v = tl.where(is_new[:, None], v2.to(tl.float16), v)
    q = tl.load(
        Q + tok[:, None] * stride_qt + head[:, None] * stride_qh + dims[None, :],
        mask=row_valid[:, None],
        other=0.0,
    )
    q = q.to(K_cache.dtype.element_ty)
    s = tl.where(seen, tl.dot(q, tl.trans(k)), float("-inf"))
    m_i = tl.max(s, 1)
    m_use = tl.where(m_i == float("-inf"), 0.0, m_i)
    p = tl.math.exp2(s * qk_scale - (m_use * qk_scale)[:, None])
    l_i = tl.sum(p, 1)
    acc = tl.dot(p.to(tl.float16), v)
    _store_partial(
        O_part, LSE_part, m_i, l_i, acc, split, tok, head, dims, row_valid, qk_scale,
        stride_os, stride_ot, stride_oh, stride_ls, stride_lt,
    )  # fmt: skip


@triton.jit
def _split_kv_combine_kernel(
    O_part,
    LSE_part,
    Out,
    Gate,
    cache_seqlens,
    cu_seqlens_q,
    window_left,
    eps,
    stride_os,
    stride_ot,
    stride_oh,
    stride_ls,
    stride_lt,
    stride_out_t,
    stride_out_h,
    stride_gt,
    NUM_SPLITS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_S: tl.constexpr,
    HAS_WINDOW: tl.constexpr,
    HAS_NORM_GATE: tl.constexpr,
    HEADS: tl.constexpr,
    USE_PDL: tl.constexpr = False,
):
    # HEADS consecutive heads of one query per program.
    if USE_PDL:
        # The next kernel (the output projection) streams its weights from now;
        # its own PDL wait still covers this kernel's writes.
        tl.extra.cuda.gdc_launch_dependents()
    b = tl.program_id(0)
    qi = tl.program_id(1)
    head = tl.program_id(2) * HEADS + tl.arange(0, HEADS)
    q_start = tl.load(cu_seqlens_q + b)
    q_len = tl.load(cu_seqlens_q + b + 1) - q_start
    if qi >= q_len:
        return
    seqlen = tl.load(cache_seqlens + b)
    lo = 0
    if HAS_WINDOW:
        lo = tl.maximum(seqlen - q_len - window_left, 0)
    # The splits the forward kernel gave keys (as _split_bounds).
    chunk = tl.maximum(tl.cdiv(tl.cdiv(seqlen - lo, NUM_SPLITS), BLOCK_N), 1) * BLOCK_N
    n_splits = tl.cdiv(seqlen - lo, chunk)
    tok = (q_start + qi).to(tl.int64)
    dims = tl.arange(0, HEAD_DIM)
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    if HAS_NORM_GATE:
        # Ordered by this kernel's own wait above, in every form: the gate and
        # the partials are read only after the kernels that write them are done.
        g = tl.load(
            Gate + tok * stride_gt + head[:, None] * HEAD_DIM + dims[None, :]
        ).to(tl.float32)

    lse_base = LSE_part + tok * stride_lt + head
    o_base = O_part + tok * stride_ot + head[:, None] * stride_oh + dims[None, :]
    m = tl.full([HEADS], float("-inf"), tl.float32)
    w_sum = tl.zeros([HEADS], tl.float32)
    acc = tl.zeros([HEADS, HEAD_DIM], tl.float32)
    for s0 in range(0, n_splits, BLOCK_S):
        s = s0 + tl.arange(0, BLOCK_S)
        smask = s < n_splits
        lse = tl.load(
            lse_base[None, :] + s[:, None] * stride_ls,
            mask=smask[:, None],
            other=float("-inf"),
        )
        # A split whose keys this query cannot see stored zeros and an LSE of
        # -inf (a zero weight), so its output loads need not wait for the LSE.
        o = tl.load(
            o_base[None, :, :] + s[:, None, None] * stride_os,
            mask=smask[:, None, None],
            other=0.0,
        )
        m_new = tl.maximum(m, tl.max(lse, 0))
        m_use = tl.where(m_new == float("-inf"), 0.0, m_new)
        rescale = tl.math.exp2(m - m_use)
        w = tl.math.exp2(lse - m_use[None, :])
        w_sum = w_sum * rescale + tl.sum(w, 0)
        acc = acc * rescale[:, None] + tl.sum(o * w[:, :, None], 0)
        m = m_new
    # A request without keys (a padded batch slot) reads as zeros.
    out = acc / tl.where(w_sum > 0, w_sum, 1.0)[:, None]
    out = out.to(Out.dtype.element_ty)
    if HAS_NORM_GATE:
        # rms_norm(o) * sigmoid(gate) of the rounded output o, the weightless
        # per-head norm and gate a separate kernel would apply.
        x = out.to(tl.float32)
        rstd = tl.rsqrt(tl.sum(x * x, 1) / HEAD_DIM + eps)
        out = (x * rstd[:, None] * tl.sigmoid(g)).to(Out.dtype.element_ty)
    tl.store(
        Out + tok * stride_out_t + head[:, None] * stride_out_h + dims[None, :], out
    )


# (BLOCK_N, programs per SM, pipeline stages), tuned on H100-class GPUs: four
# programs fit an SM, so the grid runs in a single wave, and the row gathers
# need five stages in flight to cover their latency over long contexts.
_LAUNCH_CONFIG = (64, 4, 5)
# At most this many splits of one request's keys per SM.
_MAX_SPLITS_PER_SM = 2
# Programs per SM of the per-head kernel's seen-tiles form (157 registers).
_SEEN_TILES_PROGRAMS_PER_SM = 3


def split_kv_attention_supported(
    q: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor, max_seqlen_q: int
) -> bool:
    """Whether split_kv_paged_attention takes these operands: an FP8 (e4m3) paged
    cache whose slots are contiguous [kv_heads, head_dim] rows, head_dim 64 (the
    width its tiles are tuned for; wider heads keep FA3), a power-of-two group
    size, and per request 16 to 64 query rows per KV head (enough to fill an MMA
    tile on their own) over single-token pages (over larger pages FA3's
    bulk-copy path is faster for these blocks)."""
    if q.dim() != 3 or k_cache.dim() != 4 or q.shape[0] == 0:
        return False
    num_heads, head_dim = q.shape[1], q.shape[2]
    page_size, kv_heads = k_cache.shape[1], k_cache.shape[2]
    if kv_heads == 0 or num_heads % kv_heads:
        return False
    group = num_heads // kv_heads
    qlen = triton.next_power_of_2(max(int(max_seqlen_q), 1))
    if group & (group - 1):
        return False
    return (
        16 <= group * qlen <= 64
        and page_size == 1
        and head_dim == 64
        and k_cache.dtype == torch.float8_e4m3fn
        and v_cache.dtype == k_cache.dtype
        and v_cache.shape == k_cache.shape
        and k_cache.shape[3] == head_dim
        and q.dtype in (torch.bfloat16, torch.float16, torch.float8_e4m3fn)
        and q.stride(2) == 1
        and all(
            c.stride(3) == 1
            and c.stride(2) == head_dim
            and c.stride(0) == page_size * c.stride(1)
            for c in (k_cache, v_cache)
        )
    )


def split_kv_paged_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    page_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    max_seqlen_q: int,
    softmax_scale: float,
    max_keys: int,
    window_left: int = -1,
    out: Optional[torch.Tensor] = None,
    out_norm_gate: Optional[Tuple[torch.Tensor, float]] = None,
) -> torch.Tensor:
    """Causal attention of each request's last q_len tokens over its paged cache,
    with flash_attn_with_kvcache's operands (see split_kv_attention_supported).

    cache_seqlens: keys per request, this step's tokens included; max_keys:
    the context length, which sizes the grid (a request may run a few draft
    tokens past it). window_left >= 0 limits each query to keys at most
    window_left behind it. out_norm_gate: optional (gate, eps): each head's
    output o becomes rms_norm(o, eps) * sigmoid(gate), o rounded to BF16 first.
    With it under PDL, the single-tile form lets the caller's next kernel launch
    before the kernel that wrote q ends: it must wait before it reads anything
    other than its weights. The grid depends only on the batch size,
    max_seqlen_q and max_keys, so the call can be captured in a CUDA graph.
    """
    num_tokens, num_heads, head_dim = q.shape
    page_size, kv_heads = k_cache.shape[1], k_cache.shape[2]
    group = num_heads // kv_heads
    batch = cache_seqlens.shape[0]
    qlen = triton.next_power_of_2(max(int(max_seqlen_q), 1))
    assert group * qlen >= 16, "see split_kv_attention_supported"
    # A window bounds the keys of a request's step whatever the request's
    # length. max_keys alone (the context length) does not: a verify step's
    # draft tokens can run past it.
    window_keys = window_left + int(max_seqlen_q)
    keys_bounded = 0 <= window_left and window_keys <= max_keys
    if keys_bounded:
        max_keys = window_keys
    block_n, programs_per_sm, num_stages = _LAUNCH_CONFIG
    programs_per_split = batch * kv_heads
    num_splits = max(
        1,
        min(
            programs_per_sm * get_device_core_count() // max(programs_per_split, 1),
            # Past a couple of splits per SM (a long context over one or two
            # requests), merging that many partials costs more than the extra
            # programs add in loads in flight.
            _MAX_SPLITS_PER_SM * get_device_core_count(),
            triton.cdiv(max_keys, block_n),
        ),
    )
    max_tiles = triton.cdiv(max_keys, block_n)
    # The single-tile form: a tile per program, where that grid fits the SMs in
    # one wave (num_splits is capped at programs_per_sm programs per SM). Its
    # kernel has no loop, so it needs the bound that keeps a split to a tile.
    tile_form = keys_bounded and num_tokens <= 512 and num_splits == max_tiles
    # Windowed spans of several tiles in decode-sized forwards: tiles inside
    # every query's window skip the mask (a grid of three programs per SM).
    seen_tiles = window_left >= 0 and num_tokens <= 512 and num_splits < max_tiles
    if seen_tiles:
        num_splits = max(
            1,
            min(
                _SEEN_TILES_PROGRAMS_PER_SM
                * get_device_core_count()
                // programs_per_split,
                num_splits,
            ),
        )

    has_window = window_left >= 0
    if out is None:
        out = q.new_empty((num_tokens, num_heads, head_dim), dtype=torch.bfloat16)
    o_part = torch.empty(
        (num_splits, num_tokens, num_heads, head_dim),
        dtype=torch.float32,
        device=q.device,
    )
    lse_part = torch.empty(
        (num_splits, num_tokens, num_heads), dtype=torch.float32, device=q.device
    )
    args = (
        q,
        k_cache,
        v_cache,
        page_table,
        cache_seqlens,
        cu_seqlens_q,
        o_part,
        lse_part,
        softmax_scale * _LOG2E,
        window_left,
        q.stride(0),
        q.stride(1),
        k_cache.stride(1),
        v_cache.stride(1),
        page_table.stride(0),
        o_part.stride(0),
        o_part.stride(1),
        o_part.stride(2),
        lse_part.stride(0),
        lse_part.stride(1),
    )
    pdl = {"USE_PDL": True, "launch_pdl": True} if is_arch_support_pdl() else {}
    meta = dict(
        **pdl,
        NUM_SPLITS=num_splits,
        KV_HEADS=kv_heads,
        GROUP=group,
        HEAD_DIM=head_dim,
        QLEN=qlen,
        BLOCK_N=block_n,
        HAS_WINDOW=has_window,
        num_warps=4,
    )
    # The single-tile form with the fused epilogue launches the merge early.
    early_merge = tile_form and bool(pdl) and out_norm_gate is not None
    if tile_form:
        _split_kv_tile_kernel[(batch * kv_heads, num_splits)](
            *args, **meta, EARLY_MERGE=early_merge
        )
    else:
        _split_kv_per_head_kernel[(batch * kv_heads, num_splits)](
            *args, **meta, SEEN_TILES=seen_tiles, num_stages=num_stages
        )
    if out_norm_gate is not None:
        gate, eps = out_norm_gate
        assert gate.shape == (num_tokens, num_heads * head_dim) and gate.stride(1) == 1
        if hasattr(gate, "side"):  # its GEMM's side stream: joined; the merge reads the gate after its own wait
            torch.cuda.current_stream().wait_stream(gate.side)
    else:
        gate, eps = out, 0.0
    # Group a query's heads into one program once the grid has a few programs
    # per SM anyway (many query rows); each program merges BLOCK_S splits of all
    # its heads at a time.
    heads = 1
    while (
        heads < num_heads
        and num_heads % (2 * heads) == 0
        and num_tokens * num_heads // (2 * heads) >= 2 * get_device_core_count()
    ):
        heads *= 2
    # Many splits (long contexts over few requests) leave few programs with
    # long merges: give each more warps and a wider block of splits per step.
    # Below that, 128 per step: the merge's loop takes every split in one pass.
    combine_warps, splits_per_step = (8, 256) if num_splits >= 128 else (2, 128)
    _split_kv_combine_kernel[(batch, int(max_seqlen_q), num_heads // heads)](
        o_part,
        lse_part,
        out,
        gate,
        cache_seqlens,
        cu_seqlens_q,
        window_left,
        eps,
        o_part.stride(0),
        o_part.stride(1),
        o_part.stride(2),
        lse_part.stride(0),
        lse_part.stride(1),
        out.stride(0),
        out.stride(1),
        gate.stride(0),
        NUM_SPLITS=num_splits,
        HEAD_DIM=head_dim,
        BLOCK_N=block_n,
        BLOCK_S=min(splits_per_step // heads, triton.next_power_of_2(num_splits)),
        HAS_WINDOW=has_window,
        HAS_NORM_GATE=out_norm_gate is not None,
        HEADS=heads,
        num_warps=combine_warps,
        num_stages=3,
        **pdl,
    )
    return out
