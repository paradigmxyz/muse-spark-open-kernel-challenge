# okc: problem=muse_attention_decode
#
# Third-party notices.
#
# Vendored attention kernels (names ATTN_* / _attn_* / attn_*, the ATTN_CUDA_SRC / ATTN_CPP_SRC sources): https://github.com/vjeux/okc-2026,
# commit f35a41ee1c13e316dabbf772830d47b23b453393, file muse_attention_decode.py.
# Copyright (c) 2026 vjeux. Licensed under the Apache License, Version 2.0: http://www.apache.org/licenses/LICENSE-2.0
# Modified: names changed, setup replaced, kernels extended.
#
# QK-norm and KV-store prologue (_qk_norm_kv_store_kernel) and the cache layout:
# https://github.com/sgl-project/sglang, commit a55ab7d5ae1bba59ac351e55026fe7f7644ecc5f, file fused_qk_norm.py.
# Copyright 2023-2024 SGLang Team. Licensed under the Apache License, Version 2.0:
# http://www.apache.org/licenses/LICENSE-2.0
# Modified: stores slot 0, divides K / V by the cache scales, skips the bf16 K output.

"""Decode attention for Muse Spark (problem muse_attention_decode): paged FP8 KV cache, BF16 queries and output, H200.

Layout of this file, in order:
  - model constants, Config / Inputs;
  - Triton split-KV kernels and their merges (one of them in Gluon), with their split tuning and route table TRITON_ROUTES;
  - kernel_fn, which runs each call on its route row;
  - the verify-full module: its Triton prologue and merge, the verify-full CUDA source and its split plan;
  - the route table ATTN_ROUTES and the route lookup _attn_route;
  - the attention module: its CUDA source and the host helpers that plan and launch it.
CUDA modules compile at import with load_inline.

Routing: _attn_route maps a call's shape (batch, q_len, layer kind, head layout, page size, theta) to one row of ATTN_ROUTES
(12 routes, by verify, sliding, batch tier) or, for every other shape and every fallback, of TRITON_ROUTES (by verify,
sliding, batch range). The rows hold the per-shape choices: launch form and plan, verify-full variant, split policy, merge.
Which kernels the 12 routes run:
  - 10 routes run the attention module: all decode shapes (q_len 1) and the verify shapes batch 1 sliding, batch 1 full,
    batch 16 sliding, batch 32 sliding. Each picks a template instance for its shape and is one launch per call, except
    verify sliding batch 1 / 16 and the batch 1 full shapes, which finalize in a second grid (attn_finalize_kernel) launched with
    programmatic dependent launch. Verify sliding batch 1 splits each key split over token half x KV head (4 CTAs of 128 threads).
  - verify full batch 16 / 32 (backend "vfull") run the warp-specialised verify-full CUDA kernel, then a merge launched
    with programmatic dependent launch (queued while the split kernel runs, waiting on griddepcontrol.wait): the Triton
    _merge_norm_gate_kernel (REQUEST_SPLITS) at batch 16 and the Gluon _merge_norm_gate_gluon_kernel at batch 32.
  - Other shapes: batches up to 64 with the routes' head layout and page size take the route of their batch tier
    (full 2-8 -> 1, sliding 2-4 -> 32, 5-24 -> 16, 25-64 -> 32), so verify full batches 2-8 run the attention
    module and verify full batches 9-64 the verify-full kernel (which also takes verify full 2-8 when the attention module
    does not); the rest run the Triton split-KV kernels.

Precision, by tensor:
  - K / V cache: FP8 E4M3, read as stored; new K / V rows are written as E4M3.
  - q: rounded to FP8 E4M3 for the score product on verify. On decode, the attention module's q_len 1 path rounds q x sm_scale x
    qk_scale_factor x k_scale x log2(e) to f16 for mma.sync, saturating to the largest finite f16; the Triton fallback uses E4M3.
  - Scores q K^T: accumulated in FP32, except FP16 accumulation on the q_len 8 attention-module instances of verify full
    batch 1 and verify sliding batch 1 / 16 / 32 (V1FH) and on the verify full batch 16 vfull instance, whose P is then
    formed from the f16 score (below).
  - P = ex2.approx(score - row offset), rounded to nearest: E4M3 for the verify wgmma products, f16 for the decode mma.sync
    products and the Triton kernels; on the five verify routes P is instead a linear-mantissa exp2 written straight as its
    E4M3 code: an f16 y = x + 135 whose low byte is the code (exponent floor(x) + 7, mantissa the fraction of x, so P is 1 to
    1.0615 times 2^x for x >= -6, then E4M3 mantissa rounding). y is formed two ways:
      - verify full batch 32 (vx_y2h): the FP32 score and the scale each rounded to f16 (about 2^-11 relative each), then
        one f16x2 FMA (HFMA2) with the bias on the f16 1/8 grid;
      - verify full batch 16 (vx_yhs): the f16-accumulated score times the f16 scale plus the bias, one HFMA2 (f16 1/8 grid);
      - verify full batch 1 and verify sliding batch 1 / 16 / 32 (vx_yh): the f16-accumulated score times the f16 scale
        plus the bias (f16 1/8 grid, clamped to 6e4 so it stays finite; the offset rounded up on verify full batch 1)
        in one HFMA2.
    For x in [-7, -6) the code is 8 frac(x) = 0 to 7, an
    E4M3 subnormal worth code x 2^-9: below 2^x by up to 4.4 times, and 0 for x < -6.875. So the smallest nonzero code is
    worth 2^-9 and P below about 2^-7 of the code's scale reads as 0, where cvt.rn keeps values down to 2^-9 (2^-10 rounds
    to 0 or 2^-9); at the 2^0 scale of verify sliding batch 16 / 32, P below 2^-6 (a score more than 6 below the offset)
    is a subnormal code and P below 2^-6.875 is 0. The row sums use the same codes. The row offset is
    - the running row max (online softmax) in the verify-full kernel (P scaled by 2^8 there), the Triton kernels and the
      generic q_len 1 attention-module instances (of the 12 routes: decode full batch 16 / 32). On verify full batch 16 / 32
      the row max lags: P is scaled by 2^5 at the row max (offset on the f16 1/8 grid), and the max moves (O and the row sums
      rescaled) only when a score passes it by more than 3.5 in log2 units (a code past 124: 126 = 448 less the f16 margin);
    - a lazy offset in every q_len 8 attention-module instance and the q_len 1 exact-shape per-request instances (of the
      12 routes: decode sliding batch 1 / 16 / 32, decode full batch 1): set to the row max of the row's first tile and
      moved up (O and the row sum rescaled) only when a score passes it by 8 in log2 units, so P <= 2^8, inside E4M3's
      finite range.
      On verify sliding batch 16 / 32 the codes are of P x 2^0, with the offset moved when a score passes it by 8.5
      (at most 2^8.5 x 1.0615 = 384); on verify full batch 1
      of P x 2^1, with the offset moved when a code passes 126 (a score past the offset + 7.75).
      On q_len 8 the row sum comes from the same rounded E4M3 P that enters the PV product (a ones column of V^T), so O and
      its normaliser see the same values; P far below the offset rounds to E4M3 subnormals or to 0.
  - Split partial sums: the attention module's split partials of O are added into BF16 workspace rows (red.add.bf16x2: each
    add rounds to BF16), their row sums in FP32, and the finalize sums the rows in FP32; the verify-full
    kernel's partials stay FP32. Output rounded to BF16 once. The Triton fallback takes f16 P and V into the product.
  - Output gate: sigmoid(x) = 0.5 + 0.5 tanh(x / 2) with tanh.approx.f32 (CUDA kernels and the Triton / Gluon merges).
  - RoPE sin / cos: the hardware approximations (sin.approx / cos.approx, __sincosf).
  - Output: BF16 after the RMS norm and the gate. fp32 sums arrive in hardware order, so their last bits vary between runs.

Other techniques in this file:
  - A producer warpgroup that copies K / V into shared memory while the consumer warps compute: decode full batch 16 / 32,
    verify sliding batch 32 and verify full batch 16 / 32.
  - Decode full batch 16 / 32: an L2 evict_first policy on the K / V gather, since every row is read once.
  - Triton path: verify full batch 1's top-level merge runs at 4 warps per (token, head) instead of 8.
  - Template instances with compile-time fields, selected from (batch, q_len, layer kind).
"""

import hashlib
from typing import TypedDict


import torch
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

from sglang.kernels.ops.muse_spark_v12.fused_qk_norm import _triton_config


class Config(TypedDict):
    batch: int            # B
    q_len: int            # L: 1 for decode, 8 for a verify block (causal inside it)
    num_q_heads: int      # Hq: 16 per GPU under TP8
    num_kv_heads: int     # Hkv: 2; each serves Hq / Hkv query heads
    head_dim: int         # 64
    page_size: int
    window: int           # 2048 on sliding-window layers (a token and the 2,047 before it); 0 = all
    rope_theta: float     # 500000 on sliding-window layers; 0 = no RoPE
    qk_scale_factor: float
    sm_scale: float       # 1/8
    kv_scale: float


class Inputs(TypedDict):
    qkv: torch.Tensor          # bfloat16 [B, L, (2*Hq + 2*Hkv)*64], 2304 under tp8: q (Hq*64), keys (Hkv*64),
                               # values (Hkv*64), the output gate's logits (Hq*64)
    positions: torch.Tensor    # int64 [B*L], each new token's position
    cache_loc: torch.Tensor    # int64 [B*L], each new token's flat cache row
    cache_seqlens: torch.Tensor  # int32 [B], seq_lens + L
    cu_seqlens_q: torch.Tensor   # int32 [B+1], 0, L, 2L, ...
    scheduler_metadata: torch.Tensor | None  # int32, FA3's tile schedule on full-attention decode steps
    k_cache: torch.Tensor     # float8_e4m3fn [pages, page_size, Hkv, 64], written in place
    v_cache: torch.Tensor     # float8_e4m3fn [pages, page_size, Hkv, 64], written in place
    k_scale: torch.Tensor     # float32 [], key = e4m3 * k_scale
    v_scale: torch.Tensor     # float32 [], value = e4m3 * v_scale
    page_table: torch.Tensor  # int32 [B, max_pages], physical page of each logical page (-1 unused)
    seq_lens: torch.Tensor    # int32 [B], cached tokens per request; the block starts at this position
    config: Config


RMS_EPS = 1e-5
FP8 = torch.float8_e4m3fn
_ROPE = {}
ROPE_THETA_SLIDING = 500000.0  # the sliding layers' theta: the attention module and the prologue's in-kernel sin / cos take it
FP8_MAX = tl.constexpr(448.0)


# Prologue of the Triton path. Each (token, head) row of the fused QKV output: Q and K are RMS-normalised, x / sqrt(mean(x^2) +
# eps), and rotated by RoPE on sliding layers; K and V go to E4M3 at their cache rows and Q to E4M3 for the score product.
# One fused kernel does all of it, so the attention kernel starts from finished rows.
@triton.jit
def _qk_norm_kv_store_kernel(QKV, Q_OUT, POS, INV_FREQ, K_CACHE, V_CACHE, CACHE_LOC, K_SCALE, V_SCALE, eps,
                             stride_qkv, n_rows, NUM_Q_HEADS: tl.constexpr, NUM_KV_HEADS: tl.constexpr,
                             D: tl.constexpr, BD: tl.constexpr, BLOCK_M: tl.constexpr, HAS_ROPE: tl.constexpr,
                             SCALES_BEFORE_WAIT: tl.constexpr = False, SKIP_UNIT_SCALE: tl.constexpr = False):
    # FP8 KV store path: stores slot 0 too (it is live here), divide k/v by the cache scales as set_kv_buffer does,
    # and skip the bf16 k output nobody reads. One (token, head) row per lane; Q, K, V heads.
    # The verify-full path loads the scales before the wait and skips the division when both are 1.
    if SCALES_BEFORE_WAIT:
        ks = tl.load(K_SCALE)
        vs = tl.load(V_SCALE)
    tl.extra.cuda.gdc_wait()
    tl.extra.cuda.gdc_launch_dependents()
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    row_mask = rows < n_rows
    cols = tl.arange(0, BD)
    mask = row_mask[:, None] & (cols < D)[None, :]
    HEADS: tl.constexpr = NUM_Q_HEADS + 2 * NUM_KV_HEADS
    token = rows // HEADS
    head = rows % HEADS
    is_q = head < NUM_Q_HEADS
    is_k = (head >= NUM_Q_HEADS) & (head < NUM_Q_HEADS + NUM_KV_HEADS)
    is_v = head >= NUM_Q_HEADS + NUM_KV_HEADS

    src = token * stride_qkv + head * D
    raw = tl.load(QKV + src[:, None] + cols[None, :], mask=mask, other=0.0)
    x = raw.to(tl.float32)
    var = tl.sum(tl.where(mask, x * x, 0.0), axis=1) * (1.0 / D)
    rstd = tl.rsqrt(var + eps)
    x = x * rstd[:, None]
    if HAS_ROPE:
        # Rope reads the bf16-rounded row.
        x = x.to(QKV.dtype.element_ty).to(tl.float32)
        xp = tl.load(QKV + src[:, None] + (cols ^ 1)[None, :], mask=mask, other=0.0).to(tl.float32)
        xp = (xp * rstd[:, None]).to(QKV.dtype.element_ty).to(tl.float32)
        pos = tl.load(POS + token, mask=row_mask, other=0).to(tl.int64)
        # sin / cos of pos * INV_FREQ in the kernel (fp64 range reduction)
        ang = pos.to(tl.float32)[:, None] * tl.load(INV_FREQ + cols // 2)[None, :]
        a64 = ang.to(tl.float64)
        r = (a64 - tl.extra.cuda.libdevice.rint(a64 * 0.15915494309189535) * 6.283185307179586).to(tl.float32)
        cos = tl.inline_asm_elementwise("cos.approx.ftz.f32 $0, $1;", "=f,f", [r], dtype=tl.float32, is_pure=True, pack=1)
        sin = tl.inline_asm_elementwise("sin.approx.ftz.f32 $0, $1;", "=f,f", [r], dtype=tl.float32, is_pure=True, pack=1)
        x = tl.where((cols % 2 == 0)[None, :], x * cos - xp * sin, xp * sin + x * cos)
    x = x.to(QKV.dtype.element_ty).to(tl.float32)
    kv = tl.where(is_v[:, None], raw.to(tl.float32), x)
    # bf16 tensor / fp32 scalar -> bf16, with IEEE division, then the E4M3 cast.
    if not SCALES_BEFORE_WAIT:
        ks = tl.load(K_SCALE)
        vs = tl.load(V_SCALE)
    if SKIP_UNIT_SCALE:
        if (ks != 1.0) | (vs != 1.0):
            kv = (kv * tl.inline_asm_elementwise("rcp.approx.ftz.f32 $0, $1;", "=f,f", [tl.where(is_v, vs, ks)], dtype=tl.float32, is_pure=True, pack=1)[:, None]).to(QKV.dtype.element_ty).to(tl.float32)
    else:
        kv = (kv * tl.inline_asm_elementwise("rcp.approx.ftz.f32 $0, $1;", "=f,f", [tl.where(is_v, vs, ks)], dtype=tl.float32, is_pure=True, pack=1)[:, None]).to(QKV.dtype.element_ty).to(tl.float32)
    kv = tl.minimum(tl.maximum(kv, -FP8_MAX), FP8_MAX)
    loc = tl.load(CACHE_LOC + token, mask=row_mask, other=0).to(tl.int64)
    kv_head = tl.where(is_v, head - NUM_Q_HEADS - NUM_KV_HEADS, head - NUM_Q_HEADS)
    kv_dst = loc * (NUM_KV_HEADS * D) + kv_head * D
    tl.store(K_CACHE + kv_dst[:, None] + cols[None, :], kv, mask=mask & is_k[:, None])
    tl.store(V_CACHE + kv_dst[:, None] + cols[None, :], kv, mask=mask & is_v[:, None])
    q_dst = tl.where(is_q, (token * NUM_Q_HEADS + head) * D, 0)
    tl.store(Q_OUT + q_dst[:, None] + cols[None, :], x, mask=mask & is_q[:, None])


@triton.jit
def _tile(q, k, v, t, pos, end, m_i, l_i, acc, scale, MASK: tl.constexpr, WINDOW: tl.constexpr):
    # One BLOCK_N tile of online softmax; P and V enter the product as fp16, the sum is fp32.
    sc = tl.dot(q, tl.trans(k))
    if MASK:
        valid = (t < end)[None, :] & (t[None, :] <= pos[:, None])
        if WINDOW > 0:
            valid = valid & (t[None, :] > pos[:, None] - WINDOW)
        sc = tl.where(valid, sc, float("-inf"))
    m_new = tl.maximum(m_i, tl.max(sc, 1))
    ms = m_new * scale
    # (m_i - m_new) first: an FMA of m_i * scale - ms would leave a huge residual at the -1e30 floor
    # (exp2 of it = inf, then 0 * inf = NaN on rows with no keys yet).
    alpha = tl.exp2((m_i - m_new) * scale)
    p = tl.exp2(sc * scale - ms[:, None])
    l_i = l_i * alpha + tl.sum(p, 1)
    # P <= 1 times 2^14 stays below fp16 max; exact power-of-two scale, undone at the end.
    pv = tl.dot((p * 16384.0).to(tl.float16), v.to(tl.float16))
    acc_new = acc * alpha[:, None] + pv
    return m_new, l_i, acc_new


@triton.jit
def _load_kv(K_CACHE, V_CACHE, pt, t, end, kv0, cols, HKV: tl.constexpr, PS: tl.constexpr, D: tl.constexpr):
    page = tl.load(pt + t // PS, mask=t < end, other=0)
    off = (page.to(tl.int64) * PS + t % PS)[:, None] * (HKV * D) + kv0 + cols[None, :]
    k = tl.load(K_CACHE + off, mask=(t < end)[:, None], other=0.0)
    v = tl.load(V_CACHE + off, mask=(t < end)[:, None], other=0.0)
    return k, v


# Split-KV attention. Each CTA owns one (request, KV head group, split) and walks its keys in tiles with an online softmax:
# for scores s = q k^T * scale it keeps the running maximum m, the sum l of exp2(s - m) and O = sum of exp2(s - m) V, so no
# score matrix is stored. It writes the partial (O, l) of its split to MID_O / MID_LSE. Every key of the split is read.
# Splits exist so the CTAs fill whole waves on the machine.
@triton.jit
def _attn_split_kernel(Q, K_CACHE, V_CACHE, PAGE_TABLE, CACHE_SEQLENS, K_SCALE, V_SCALE, MID_O, MID_LSE,
                       qk_scale, stride_pt, HQ, NSPLIT, HKV: tl.constexpr, L: tl.constexpr, G: tl.constexpr,
                       KVH: tl.constexpr, M: tl.constexpr, PS: tl.constexpr, WINDOW: tl.constexpr,
                       BLOCK_N: tl.constexpr, D: tl.constexpr,
                       EARLY: tl.constexpr = False, REUSE_PAGE0: tl.constexpr = False):
    # One CTA: request b, KV split s, KV heads kvh0 .. kvh0+KVH-1. M tile rows = (kv head, q head in
    # group, block token); q rows are zero outside their kv head's 64 columns, so one dot over the
    # whole KVH*64-byte cache row scores every head at once.
    b = tl.program_id(2)  # kv-head CTAs fastest
    s = tl.program_id(1)
    kvh0 = tl.program_id(0) * KVH
    rows = tl.arange(0, M)
    h = rows // (G * L)
    g = (rows // L) % G
    j = rows % L
    row_ok = rows < KVH * G * L
    cols = tl.arange(0, KVH * D)
    qhead = (kvh0 + h) * G + g
    total = tl.load(CACHE_SEQLENS + b)
    seq = total - L
    lo = 0
    if WINDOW > 0:
        lo = tl.maximum(seq - WINDOW + 1, 0)
    chunk = tl.cdiv(tl.cdiv(total - lo, NSPLIT), BLOCK_N) * BLOCK_N
    start = lo + s * chunk
    end = tl.minimum(start + chunk, total)
    # Before the wait only immutable inputs: lengths, page table. q and the new cache rows come from
    # the prologue, so they are read after it.
    t = start + tl.arange(0, BLOCK_N)
    page0 = tl.load(PAGE_TABLE + b * stride_pt + t // PS, mask=t < end, other=0)
    tl.extra.cuda.gdc_wait()
    if EARLY:
        tl.extra.cuda.gdc_launch_dependents()  # early trigger (small sliding grids: the TRITON_ROUTES row's early field)
    q_mask = row_ok[:, None] & ((cols // D)[None, :] == h[:, None])
    q_off = ((b * L + j) * HQ + qhead)[:, None] * D + (cols % D)[None, :]
    q = tl.load(Q + q_off, mask=q_mask, other=0.0)
    pos = seq + j
    scale = qk_scale * tl.load(K_SCALE) * 1.4426950408889634
    m_i = tl.full([M], -1e30, tl.float32)  # running max of raw scores (scale > 0 commutes with max)
    l_i = tl.zeros([M], tl.float32)
    acc = tl.zeros([M, KVH * D], tl.float32)
    pt = PAGE_TABLE + b * stride_pt
    kv0 = kvh0 * D
    if L > 1:
        # Keys in [safe_lo, safe_hi) are visible to every row: whole tiles inside it skip the mask. Tiles
        # step from start; the masked head (window edge) and tail (causal block, split end) run apart.
        safe_lo = 0
        if WINDOW > 0:
            safe_lo = tl.maximum(seq + L - WINDOW, 0)
        safe_hi = tl.minimum(seq + 1, end)
        mid_lo = tl.minimum(start + tl.cdiv(tl.maximum(safe_lo - start, 0), BLOCK_N) * BLOCK_N, end)
        mid_hi = tl.maximum(tl.minimum(start + tl.maximum(safe_hi - start, 0) // BLOCK_N * BLOCK_N, end), mid_lo)
        for t0 in range(start, mid_lo, BLOCK_N):
            t = t0 + tl.arange(0, BLOCK_N)
            if REUSE_PAGE0:  # verify sliding batch 16: tile 0's indices = the pre-wait page0 (same values)
                pg = tl.load(pt + t // PS, mask=(t < end) & (t0 != start), other=0)
                pg = tl.where(t0 == start, page0, pg)
                off = (pg.to(tl.int64) * PS + t % PS)[:, None] * (HKV * D) + kv0 + cols[None, :]
                k = tl.load(K_CACHE + off, mask=(t < end)[:, None], other=0.0)
                v = tl.load(V_CACHE + off, mask=(t < end)[:, None], other=0.0)
            else:
                k, v = _load_kv(K_CACHE, V_CACHE, pt, t, end, kv0, cols, HKV, PS, D)
            m_i, l_i, acc = _tile(q, k, v, t, pos, end, m_i, l_i, acc, scale, True, WINDOW)
        # Page indices one tile ahead, so each iteration waits on one gather, not two.
        t = mid_lo + tl.arange(0, BLOCK_N)
        if REUSE_PAGE0:  # verify sliding batch 16: no head tile -> the mid loop's first indices = page0 (all lanes < mid_hi when the loop runs)
            page = tl.where(mid_lo == start, page0, tl.load(pt + t // PS, mask=(t < mid_hi) & (mid_lo != start), other=0))
        else:
            page = tl.load(pt + t // PS, mask=t < mid_hi, other=0)
        for t0 in range(mid_lo, mid_hi, BLOCK_N):
            t = t0 + tl.arange(0, BLOCK_N)
            tn = t + BLOCK_N
            page_next = tl.load(pt + tn // PS, mask=tn < mid_hi, other=0)
            off = (page.to(tl.int64) * PS + t % PS)[:, None] * (HKV * D) + kv0 + cols[None, :]
            k = tl.load(K_CACHE + off)
            v = tl.load(V_CACHE + off)
            m_i, l_i, acc = _tile(q, k, v, t, pos, end, m_i, l_i, acc, scale, False, WINDOW)
            page = page_next
        for t0 in range(mid_hi, end, BLOCK_N):
            t = t0 + tl.arange(0, BLOCK_N)
            k, v = _load_kv(K_CACHE, V_CACHE, pt, t, end, kv0, cols, HKV, PS, D)
            m_i, l_i, acc = _tile(q, k, v, t, pos, end, m_i, l_i, acc, scale, True, WINDOW)
    else:
        # Decode: every key below end is causal; one masked loop (fewer registers than three).
        page = page0
        for t0 in range(start, end, BLOCK_N):
            t = t0 + tl.arange(0, BLOCK_N)
            tn = t + BLOCK_N
            page_next = tl.load(pt + tn // PS, mask=tn < end, other=0)
            off = (page.to(tl.int64) * PS + t % PS)[:, None] * (HKV * D) + kv0 + cols[None, :]
            k = tl.load(K_CACHE + off, mask=(t < end)[:, None], other=0.0)
            v = tl.load(V_CACHE + off, mask=(t < end)[:, None], other=0.0)
            m_i, l_i, acc = _tile(q, k, v, t, pos, end, m_i, l_i, acc, scale, True, WINDOW)
            page = page_next
    if not EARLY:
        tl.extra.cuda.gdc_launch_dependents()
    l_safe = tl.where(l_i > 0, l_i, 1.0)
    acc = acc * (1.0 / 16384.0)
    o = acc / l_safe[:, None] * tl.load(V_SCALE)
    lse = tl.where(l_i > 0, m_i * scale + tl.log2(l_safe), -1e30)  # finite: the merge subtracts the max lse
    dst = ((b * L + j) * HQ + qhead) * NSPLIT + s
    tl.store(MID_O + dst[:, None] * D + (cols % D)[None, :], o, mask=q_mask)
    tl.store(MID_LSE + dst, lse, mask=row_ok)


# Second half of the Triton path: combines the split partials into O = sum over splits of exp2(l_i - l) O_i / W, then writes
# rmsnorm(O) * sigmoid(gate) as BF16. Launched with PDL while the split kernel runs; it waits on that kernel's trigger.
@triton.jit
def _merge_norm_gate_kernel(MID_O, MID_LSE, QKV, OUT, stride_qkv, gate_off, eps, HQ, NSPLIT,
                            SP: tl.constexpr, D: tl.constexpr, num_tokens=0, REQUEST_SPLITS: tl.constexpr = False):
    # One (token, head): fixed-order (tree) merge of its per-split partials, then RMSNorm x sigmoid(gate).
    # REQUEST_SPLITS (verify full batch 16): each row's split count sits after the lse rows; only those splits exist,
    # and splits SP .. 2 * SP - 1 are read only by requests that have them, so the usual request pays for SP lanes.
    tok = tl.program_id(0)
    head = tl.program_id(1)
    sp = tl.arange(0, SP)
    cols = tl.arange(0, D)
    base = (tok * HQ + head) * NSPLIT
    gate = tl.load(QKV + tok * stride_qkv + gate_off + head * D + cols).to(tl.float32)  # done before the prologue
    tl.extra.cuda.gdc_wait()
    pmask = sp < NSPLIT
    if REQUEST_SPLITS:
        request_splits = tl.load(MID_LSE + num_tokens * HQ * NSPLIT + tok * HQ + head).to(tl.int32)
        pmask = sp < request_splits
    lse = tl.load(MID_LSE + base + sp, mask=pmask, other=float("-inf"))
    top = tl.max(lse, 0)
    if REQUEST_SPLITS:
        high_mask = sp + SP < request_splits
        high_lse = tl.full([SP], float("-inf"), tl.float32)
        if request_splits > SP:
            high_lse = tl.load(MID_LSE + base + SP + sp, mask=high_mask, other=float("-inf"))
            top = tl.maximum(top, tl.max(high_lse, 0))
    w = tl.exp2(lse - top)
    part = tl.load(MID_O + (base + sp)[:, None] * D + cols[None, :], mask=pmask[:, None], other=0.0).to(tl.float32)
    weighted = tl.sum(w[:, None] * part, 0)
    weight = tl.sum(w, 0)
    if REQUEST_SPLITS:
        if request_splits > SP:
            high_w = tl.exp2(high_lse - top)
            high_part = tl.load(MID_O + (base + SP + sp)[:, None] * D + cols[None, :], mask=high_mask[:, None], other=0.0).to(tl.float32)
            weighted += tl.sum(high_w[:, None] * high_part, 0)
            weight += tl.sum(high_w, 0)
    o = weighted * tl.inline_asm_elementwise("rcp.approx.ftz.f32 $0, $1;", "=f,f", [tl.broadcast_to(weight, [D])], dtype=tl.float32, is_pure=True, pack=1)
    o = o.to(tl.bfloat16).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(o * o, 0) * (1.0 / D) + eps)
    sig = 0.5 + 0.5 * tl.inline_asm_elementwise("tanh.approx.f32 $0, $1;", "=f,f", [0.5 * gate], dtype=tl.float32, is_pure=True, pack=1)
    tl.store(OUT + (tok * HQ + head) * D + cols, (o * rstd * sig).to(tl.bfloat16))

GLUON_MERGE_HEADS_PER_CTA, GLUON_MERGE_SPLIT_CHUNK = 4, 8  # Gluon merge: query heads per CTA, splits per chunk
from triton.experimental import gluon as _gluon
from triton.experimental.gluon import language as _gl

# The same combine, norm and gate as _merge_norm_gate_kernel, in Gluon at 32 lanes per warp on the exact shapes where it is
# routed.
@_gluon.jit
def _merge_norm_gate_gluon_kernel(MID_O, MID_LSE, QKV, OUT, stride_qkv, gate_off, eps, HQ, NSPLIT,
                    SP: _gl.constexpr, D: _gl.constexpr, R: _gl.constexpr, CH: _gl.constexpr):
    L3: _gl.constexpr = _gl.BlockedLayout([1, CH, 2], [1, 1, 32], [R, 1, 1], [2, 1, 0])
    L2: _gl.constexpr = _gl.SliceLayout(1, L3)   # [R, D]
    LS: _gl.constexpr = _gl.SliceLayout(2, L3)   # [R, CH]
    LW: _gl.constexpr = _gl.BlockedLayout([1, 1], [1, 32], [R, 1], [1, 0])  # [R, SP]: lse over the lanes
    tok = _gl.program_id(0)
    h2 = _gl.program_id(1) * R + _gl.arange(0, R, layout=_gl.SliceLayout(1, L2))
    hw = _gl.program_id(1) * R + _gl.arange(0, R, layout=_gl.SliceLayout(1, LW))
    cols = _gl.arange(0, D, layout=_gl.SliceLayout(0, L2))
    gate = _gl.load(QKV + tok * stride_qkv + gate_off + h2[:, None] * D + cols[None, :]).to(_gl.float32)  # before the wait
    hw = _gl.inline_asm_elementwise("griddepcontrol.wait; mov.u32 $0, $1;", "=r,r", [hw], dtype=_gl.int32, is_pure=False, pack=1)
    hs = _gl.convert_layout(hw, _gl.SliceLayout(1, LS))   # (from the waited value: chunk 0's loads stay behind the wait)
    base = (tok * HQ + hs) * NSPLIT
    o3 = _gl.arange(0, D, layout=_gl.SliceLayout(0, _gl.SliceLayout(1, L3)))
    sp0 = _gl.arange(0, CH, layout=_gl.SliceLayout(0, LS))   # chunk 0's loads issue with the lse row (not after its max)
    lse0 = _gl.load(MID_LSE + base[:, None] + sp0[None, :], mask=(sp0 < NSPLIT)[None, :], other=float("-inf"))
    part0 = _gl.load(MID_O + ((base[:, None] + sp0[None, :]) * D)[:, :, None] + o3[None, None, :], mask=(sp0 < NSPLIT)[None, :, None], other=0.0).to(_gl.float32)
    spw = _gl.arange(0, SP, layout=_gl.SliceLayout(0, LW))
    lsew = _gl.load(MID_LSE + ((tok * HQ + hw) * NSPLIT)[:, None] + spw[None, :], mask=(spw < NSPLIT)[None, :], other=float("-inf"))
    mx = _gl.max(lsew, 1)
    den = _gl.sum(_gl.exp2(lsew - mx[:, None]), 1)
    mxs = _gl.convert_layout(mx, _gl.SliceLayout(1, LS))
    acc = _gl.sum(_gl.exp2(lse0 - mxs[:, None])[:, :, None] * part0, 1)
    for c in range(1, SP // CH):
        sp = c * CH + _gl.arange(0, CH, layout=_gl.SliceLayout(0, LS))
        lse = _gl.load(MID_LSE + base[:, None] + sp[None, :], mask=(sp < NSPLIT)[None, :], other=float("-inf"))
        w = _gl.exp2(lse - mxs[:, None])
        offs = ((base[:, None] + sp[None, :]) * D)[:, :, None] + o3[None, None, :]
        part = _gl.load(MID_O + offs, mask=(sp < NSPLIT)[None, :, None], other=0.0).to(_gl.float32)
        acc += _gl.sum(w[:, :, None] * part, 1)
    o = acc * _gl.inline_asm_elementwise("rcp.approx.ftz.f32 $0, $1;", "=f,f", [_gl.convert_layout(den, _gl.SliceLayout(1, L2))], dtype=_gl.float32, is_pure=True, pack=1)[:, None]
    o = o.to(_gl.bfloat16).to(_gl.float32)
    rstd = _gl.rsqrt(_gl.sum(o * o, 1) * (1.0 / D) + eps)
    sig = 0.5 + 0.5 * _gl.inline_asm_elementwise("tanh.approx.f32 $0, $1;", "=f,f", [0.5 * gate], dtype=_gl.float32, is_pure=True, pack=1)
    _gl.store(OUT + (tok * HQ + h2)[:, None] * D + cols[None, :], (o * rstd[:, None] * sig).to(_gl.bfloat16))


def _gluon_merge_warmup():
    """Compile the merge's specialisations up front so no compile lands in a timed call."""
    hq, d = 16, 64
    grid, kw = (1, hq // GLUON_MERGE_HEADS_PER_CTA), dict(D=d, R=GLUON_MERGE_HEADS_PER_CTA, CH=GLUON_MERGE_SPLIT_CHUNK, num_warps=GLUON_MERGE_HEADS_PER_CTA, launch_pdl=True)
    for dt in (torch.float32,):
        for n in range(1, 65):
            _merge_norm_gate_gluon_kernel.warmup(dt, torch.float32, torch.bfloat16, torch.bfloat16, (hq + 4) * d, hq * d, 1e-5, hq, n, grid=grid,
                                   SP=max(GLUON_MERGE_SPLIT_CHUNK, triton.next_power_of_2(n)), **kw)
    # The same keys from real tensors: anything warmup missed compiles here, not in a call.
    qkv, ml = torch.empty((1, (hq + 4) * d), dtype=torch.bfloat16), torch.empty(1, dtype=torch.float32)
    out = torch.empty(1, dtype=torch.bfloat16)
    for dt in (torch.float32,):
        mo = torch.empty(1, dtype=dt)
        for n in range(1, 65):
            _merge_norm_gate_gluon_kernel.run(mo, ml, qkv, out, qkv.stride(0), hq * d, 1e-5, hq, n, grid=grid, warmup=True,
                                    SP=max(GLUON_MERGE_SPLIT_CHUNK, triton.next_power_of_2(n)), **kw)

_gluon_merge_warmup()


def _gluon_merge(merge, cfg, mid_o, mid_lse, qkv, out, gate_off, eps, hq, nsplit, d):
    """The split-KV merge of a call (both split-KV paths): launch the Gluon 4-row merge when the route row's merge is "gluon",
    and the call is a key compiled at import (q_len 8, 16 heads of 64, up to 64 FP32 splits); False -> the caller
    runs its Triton merge."""
    if not (merge == "gluon" and cfg["q_len"] == 8 and nsplit <= 64 and d == 64 and hq == 16):
        return False
    _merge_norm_gate_gluon_kernel[(out.shape[0], hq // GLUON_MERGE_HEADS_PER_CTA)](
        mid_o, mid_lse, qkv, out, qkv.stride(0), gate_off, eps, hq, nsplit,
        SP=max(GLUON_MERGE_SPLIT_CHUNK, triton.next_power_of_2(nsplit)), D=d, R=GLUON_MERGE_HEADS_PER_CTA, CH=GLUON_MERGE_SPLIT_CHUNK, num_warps=GLUON_MERGE_HEADS_PER_CTA, launch_pdl=True)
    return True


def _split_tuning(cfg, device, cell, ctas, max_ctx):
    """Tile, warp and stage settings and the split count of _split_kv_attention."""
    batch, length, window = cfg["batch"], cfg["q_len"], cfg["window"]
    # (CTAs per SM, keys per tile, warps, stages) by layer kind:
    verify_full_small = length > 1 and not window and (batch < VERIFY_FULL_SMALL_BATCH or length > 8)  # 128-row tiles take 128 keys
    cps, block_n, warps, stages, maxnreg = (VERIFY_FULL_SMALL if verify_full_small
                                            else TUNE[(length > 1, window > 0)])
    if not window and length == 1 and batch < FULL_DECODE_W4_BATCH:
        warps = 4
    if cell is not None:
        cps, block_n, warps, stages, maxnreg = cell[:5]
    min_chunk = MIN_CHUNK_WINDOW if window else MIN_CHUNK
    if cell is not None and len(cell) > 7:
        min_chunk = cell[7]
    # Full layers: floor, so the grid fills whole waves of cps CTAs per SM. Sliding layers keep ceiling rounding.
    slots = cps * _sms(device)
    target = triton.cdiv(slots, ctas) if window else slots // ctas
    if cell is not None and cell[6] == "floorfix":
        target = max(1, slots // ctas)
    nsplit = max(1, min(target, triton.cdiv(max_ctx, min_chunk), MAX_SPLITS))
    if cell is not None and cell[6] != "ceil":
        # Dead-split fix: the kernel rounds each chunk up to whole tiles, so fewer splits may cover the window.
        nsplit = triton.cdiv(max_ctx, triton.cdiv(triton.cdiv(max_ctx, nsplit), block_n) * block_n)
    if not window and length == 1:  # sized from the allocated capacity; lengths read on device. Whole waves
        kcap = triton.cdiv(max_ctx, MAX_KEYS_PER_SPLIT)
        if kcap > nsplit:
            nsplit = max(1, min(triton.cdiv(kcap * ctas, slots) * slots // ctas, MAX_SPLITS))
    return nsplit, block_n, warps, stages, maxnreg


def _split_kv_attention(data, q, qkv, route):
    """Split-KV attention over the paged FP8 cache plus the fused merge and norm-gate, on route (a TRITON_ROUTES row). Split
    count from shapes only (batch, head groups)."""
    cfg = data["config"]
    batch, length = cfg["batch"], cfg["q_len"]
    hq, hkv, d, ps = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"], cfg["page_size"]
    window = cfg["window"]
    device = qkv.device
    tokens = batch * length
    # Decode: both KV heads per CTA (block-diagonal q against the whole 128 B row; 8 rows per head
    # would underfill a 16-row MMA anyway). Verify: one KV head per CTA, 64 rows, no wasted MMA work.
    kvh = 2 if hkv % 2 == 0 and length == 1 else 1
    cell = (route["cell"] if hq == 16 and hkv == 2  # the row's split config at the routes' head layout
            else DP_VERIFY_SLIDE if window and length > 1 and hq != 16 and batch >= DP_VERIFY_SLIDE_MIN_BATCH else None)
    if cell is not None:
        kvh = cell[5]
    groups = hq // hkv
    m = max(64 if length > 1 else 16, triton.next_power_of_2(kvh * groups * length))  # 64-row tiles: the unused rows are masked
    page_table = data["page_table"]
    max_ctx = page_table.shape[1] * ps
    if window:
        max_ctx = min(max_ctx, window + length - 1)
    ctas = batch * (hkv // kvh)
    nsplit, block_n, warps, stages, maxnreg = _split_tuning(cfg, device, cell, ctas, max_ctx)
    mid_o = torch.empty((tokens, hq, nsplit, d), dtype=torch.float32, device=device)
    mid_lse = torch.empty((tokens, hq, nsplit), dtype=torch.float32, device=device)
    _attn_split_kernel[(hkv // kvh, nsplit, batch)](
        q, data["k_cache"], data["v_cache"], page_table, data["cache_seqlens"], data["k_scale"], data["v_scale"],
        mid_o, mid_lse, cfg["sm_scale"] * cfg["qk_scale_factor"], page_table.stride(0), hq, nsplit,
        HKV=hkv, L=length, G=groups, KVH=kvh, M=m, PS=ps, WINDOW=window, BLOCK_N=block_n, D=d,
        num_warps=warps, num_stages=stages, launch_pdl=True,
        EARLY=route["early"], REUSE_PAGE0=route["reuse_page0"] and hq == 16 and hkv == 2,
        **({} if maxnreg is None else {"maxnreg": maxnreg}))
    out = torch.empty((tokens, hq * d), dtype=torch.bfloat16, device=device)
    if not _gluon_merge(route["merge"], cfg, mid_o, mid_lse, qkv, out, (hq + 2 * hkv) * d, RMS_EPS, hq, nsplit, d):
        _merge_norm_gate_kernel[(tokens, hq)](
            mid_o, mid_lse, qkv, out, qkv.stride(0), (hq + 2 * hkv) * d, RMS_EPS, hq, nsplit,
            SP=triton.next_power_of_2(nsplit), D=d, num_warps=route["merge_warps"] or (1 if nsplit <= MERGE_W1_MAX else 8),
            launch_pdl=True)
    return out


MERGE_W1_MAX = 64  # merge at one warp per (token, head) up to this many splits
VERIFY_FULL_B1_MERGE_WARPS = 4  # verify full batch 1 top-level merge at 4 warps
MIN_CHUNK = 128   # keys per split at least
MAX_KEYS_PER_SPLIT = 7000  # full decode: bounds split length so long contexts use enough splits
MIN_CHUNK_WINDOW = 64
FULL_DECODE_W4_BATCH = 2
SLIDE_DECODE_TILE32 = (2, 32, 4, 2, None, 2, 'ceil', 32)  # 32-key tiles and splits (8th field: min keys per split)
SLIDE_VERIFY_ONE_STAGE = (4, 64, 4, 1, None, 1, "ceil")      # register loads (num_stages 1)
SLIDE_DECODE_WHOLE_WAVES = (3, 64, 4, 2, None, 2, 'floorfix')  # decode
SLIDE_DECODE_SIX_CTAS = (6, 64, 2, 3, None, 2, 'floorfix')  # 6 CTAs/SM x 2 warps, 3 stages
SLIDE_VERIFY_WHOLE_WAVES = (3, 64, 4, 3, None, 1, 'floorfix')  # verify
DP_VERIFY_SLIDE = (4, 64, 4, 3, None, 1, 'ceil')  # sliding verify without 16 q heads, batch >= DP_VERIFY_SLIDE_MIN_BATCH
DP_VERIFY_SLIDE_MIN_BATCH = 13


def _triton_route(cell=None, early=False, reuse_page0=False, merge="triton", merge_warps=None):
    """One TRITON_ROUTES row. cell: the split config that replaces TUNE (_split_tuning) at the routes' head layout (16 q heads,
    2 KV heads), None = TUNE; early: PDL trigger right after the split's wait (the merge launches early and parks in its own
    wait); reuse_page0: tile 0's page indices = the pre-wait load (routes' head layout); merge: "gluon" = the Gluon merge where
    it compiled (_gluon_merge), else the Triton merge at merge_warps warps (None: 1 up to MERGE_W1_MAX splits, else 8)."""
    return dict(backend="triton", cell=cell, early=early, reuse_page0=reuse_page0, merge=merge, merge_warps=merge_warps)


# Triton split-KV route table, for every shape without an ATTN_ROUTES row and every fallback: (verify, sliding, last batch)
# -> row; a row takes the batches after the previous row of its (verify, sliding) up to its last batch. Sliding = any
# nonzero window here (the Triton kernels' test). Tile, warp and stage defaults: TUNE.
TRITON_ROUTES = {
    (False, False, float("inf")): _triton_route(),
    (True, False, 1): _triton_route(merge_warps=VERIFY_FULL_B1_MERGE_WARPS),
    (True, False, 31): _triton_route(),
    (True, False, 32): _triton_route(merge="gluon"),
    (True, False, float("inf")): _triton_route(),
    (False, True, 4): _triton_route(SLIDE_DECODE_TILE32, early=True),
    (False, True, 6): _triton_route(early=True),
    (False, True, 8): _triton_route(),
    (False, True, 12): _triton_route(SLIDE_DECODE_WHOLE_WAVES),
    (False, True, 16): _triton_route(SLIDE_DECODE_SIX_CTAS),
    (False, True, 40): _triton_route(SLIDE_DECODE_WHOLE_WAVES),
    (False, True, float("inf")): _triton_route(),
    (True, True, 5): _triton_route(SLIDE_VERIFY_ONE_STAGE, early=True),
    (True, True, 8): _triton_route(SLIDE_VERIFY_ONE_STAGE),
    (True, True, 11): _triton_route(SLIDE_VERIFY_WHOLE_WAVES),
    (True, True, 12): _triton_route(SLIDE_VERIFY_ONE_STAGE),
    (True, True, 13): _triton_route(SLIDE_VERIFY_WHOLE_WAVES),
    (True, True, 14): _triton_route(SLIDE_VERIFY_ONE_STAGE),
    (True, True, 15): _triton_route(SLIDE_VERIFY_WHOLE_WAVES),
    (True, True, 16): _triton_route(SLIDE_VERIFY_WHOLE_WAVES, reuse_page0=True),
    (True, True, 22): _triton_route(SLIDE_VERIFY_WHOLE_WAVES),
    (True, True, 24): _triton_route(SLIDE_VERIFY_ONE_STAGE),
    (True, True, 31): _triton_route(SLIDE_VERIFY_WHOLE_WAVES),
    (True, True, 32): _triton_route(SLIDE_VERIFY_WHOLE_WAVES, merge="gluon"),
    (True, True, 39): _triton_route(SLIDE_VERIFY_WHOLE_WAVES),
    (True, True, 43): _triton_route(),
    (True, True, 44): _triton_route(SLIDE_VERIFY_ONE_STAGE),
    (True, True, 49): _triton_route(SLIDE_VERIFY_WHOLE_WAVES),
    (True, True, 200): _triton_route(),
    (True, True, float("inf")): _triton_route(SLIDE_VERIFY_ONE_STAGE),
}
TUNE = {(False, False): (8, 64, 2, 3, None), (False, True): (2, 64, 4, 2, None),
        (True, False): (4, 64, 4, 3, 128), (True, True): (2, 64, 4, 3, None)}
VERIFY_FULL_SMALL_BATCH = 8  # verify full below this batch: 128-key tiles, 2 CTAs/SM, ceiling rounding
VERIFY_FULL_SMALL = (2, 128, 4, 3, None)
MAX_SPLITS = 256
_SMS = {}


def _sms(device):
    if device not in _SMS:
        _SMS[device] = torch.cuda.get_device_properties(device).multi_processor_count
    return _SMS[device]


def _inv_freq(theta, d, device):
    """[d / 2] float32 inv_freq, 1 / theta^(2i / d) (the kernels take cos / sin of pos * inv_freq); zeros at theta 0 (no RoPE)."""
    key = (float(theta), d, str(device))
    if key not in _ROPE:
        _ROPE[key] = (1.0 / (theta ** (torch.arange(0, d, 2, dtype=torch.float, device=device) / d)) if theta
                      else torch.zeros(d // 2, device=device))
    return _ROPE[key]


def kernel_fn(data):
    """One attention call: the shape's route row (_attn_route) picks the attention module, the verify-full path or the Triton split-KV kernels."""
    cfg = data["config"]
    route = _attn_route(cfg)
    if route["backend"] == "attn":
        attn_out = _attn_launch(data, route)
        if attn_out is not None:
            return attn_out
        route = _attn_route(cfg, attn=False)  # the attention module declined the call (sizes / layout)
    if route["backend"] == "vfull":
        return _vfull_kernel_fn(data, route)
    batch, length = cfg["batch"], cfg["q_len"]
    hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    tokens = batch * length
    qkv = data["qkv"].view(tokens, -1)
    device = qkv.device

    k_cache, v_cache = data["k_cache"], data["v_cache"]
    rope = bool(cfg["rope_theta"])
    # One kernel: QK-norm (+ RoPE), k/v to E4M3 at their cache rows, q to E4M3.
    q = torch.empty((tokens, hq * d), dtype=FP8, device=device)
    n_rows = tokens * (hq + 2 * hkv)
    block_m, num_warps = _triton_config(n_rows)
    _qk_norm_kv_store_kernel[(triton.cdiv(n_rows, block_m),)](
        qkv, q, data["positions"] if rope else qkv,
        _inv_freq(cfg["rope_theta"], d, device) if rope else qkv,  # INV_FREQ (qkv: unused placeholder)
        k_cache.view(-1, hkv * d), v_cache.view(-1, hkv * d), data["cache_loc"],
        data["k_scale"], data["v_scale"], RMS_EPS, qkv.stride(0), n_rows,
        NUM_Q_HEADS=hq, NUM_KV_HEADS=hkv, D=d, BD=triton.next_power_of_2(d), BLOCK_M=block_m,
        HAS_ROPE=rope, num_warps=num_warps, launch_pdl=True)

    return _split_kv_attention(data, q, qkv, route).view(batch, length, hq * d)


# ==== verify-full module: split-KV attention ====


# The verify-full module is the verify-full path (verify full batches 9 to 64 via the verify-full rows of ATTN_ROUTES, which
# hold its per-batch choices; 2 to 8 when the attention module declines). Its prologue and merge
# are _qk_norm_kv_store_kernel and _merge_norm_gate_kernel with the switches above; on the rows' exact batches the prologue
# is folded into the verify-full kernel instead (prologue fold).

def _vfull_split_plan(vf, ex, tail, batch, hkv, max_ctx, device):
    """Split count of the verify-full kernel and its tail / length-plan words, from the route row's vfull fields vf (ex: its
    exact-batch instance at this batch, else None; tail: the batch's tail entry), SMs, batch and heads; each CTA divides the
    device seq_lens and splits past the end stay empty."""
    tail_word = plan_word = 0
    kv_ctas = batch * (hkv // 2)
    ctas_per_sm = 4 if (batch in vf["two_waves"]
        and 2 * _sms(device) // kv_ctas * kv_ctas < VFULL_FILL_MAX * 2 * _sms(device)) else (ex["cps"] if ex else _VFULL_GENERAL_CPS)
    nsplit_fill = ctas_per_sm * _sms(device) // kv_ctas
    nsplit_keys = triton.cdiv(max_ctx, vf["keys_per_split"])
    if nsplit_keys > nsplit_fill:  # sized from the allocated capacity; lengths read on device. Whole waves
        nsplit_fill = triton.cdiv(nsplit_keys * kv_ctas, ctas_per_sm * _sms(device)) * (ctas_per_sm * _sms(device)) // kv_ctas
    nsplit = max(1, min(nsplit_fill, triton.cdiv(max_ctx, MIN_CHUNK), MAX_SPLITS))
    if tail and tail[0]:
        tail_splits = min(255, tail[0] if tail[0] > 0 else max(1, nsplit * -tail[0] // 2))  # < 0: -1 = half, -2 = all of nsplit
        nsplit += tail_splits
        tail_word = (tail_splits | tail[1] << 8) << 16
    if ex and ex["apportioned"] and hkv == 2 and not tail_word:  # CTAs dealt to requests by length
        plan_word = (0x8000 | min(2 * _sms(device) // batch, nsplit) * batch) << 16  # capacity can bound the keys below 2 CTAs / SM
        nsplit = ex["apportioned"]
    return nsplit, tail_word, plan_word


def _vfull_attention(data, q, qkv, vf, tail):
    """Split-KV attention over the paged FP8 cache plus the fused merge and norm-gate. Split count from shapes only (batch, head groups)."""
    cfg = data['config']
    batch, length = (cfg['batch'], cfg['q_len'])
    hq, hkv, d, ps = (cfg['num_q_heads'], cfg['num_kv_heads'], cfg['head_dim'], cfg['page_size'])
    fold = q is qkv  # the caller passed the fused qkv as q (the prologue node is folded into vfull)
    device = qkv.device
    tokens = batch * length
    page_table = data['page_table']
    split_row_word = fast_path_bits = 0  # fast_path_bits = runtime mode bits (ps bits 43-46)
    ex = vf["exact"] if batch == vf["exact"]["batch"] else None  # the row's exact-batch instance
    nsplit, tail_word, plan_word = _vfull_split_plan(vf, ex, tail, batch, hkv, page_table.shape[1] * ps, device)
    mid_o = torch.empty((tokens, hq, nsplit, d), dtype=torch.float32, device=device)
    mid_lse = torch.empty((tokens, hq, nsplit + bool(plan_word)), dtype=torch.float32, device=device)  # length plan: lse rows, then each row's split count
    out = torch.empty((tokens, hq * d), dtype=torch.bfloat16, device=device)
    variant = VFULL_VAR_QKPAIR if batch in vf["qkpair"] else VFULL_VAR_PLAIN
    if ex and not tail_word:  # the exact batch's warp-specialised variant
        variant = ex["ws"]
        if ex["split_row"] or plan_word:  # SM count in tail bits 16-25 turns on the resident plan
            split_row_word = (_sms(device) << 16) << 16
        if fold:  # q = the fused qkv, rows computed in the kernel; fold_bits: the folded kernel's fast paths
            variant, fast_path_bits = ex["fold"], ex["fold_bits"]
    (ex["entry"] if ex else _vfull_general)(VFULL_TAIL_VARIANT[variant] if tail_word else variant, q.data_ptr(), data['k_cache'].data_ptr(),
        data['v_cache'].data_ptr(), page_table.data_ptr(), data['cache_seqlens'].data_ptr(), data['cache_loc'].data_ptr(),
        data['k_scale'].data_ptr(), data['v_scale'].data_ptr(), mid_o.data_ptr(), mid_lse.data_ptr(),
        cfg['sm_scale'] * cfg['qk_scale_factor'], page_table.stride(0), batch, hq, hkv, nsplit,
        ps | tail_word | plan_word | split_row_word | fast_path_bits, torch.cuda.current_stream(device).cuda_stream)
    if not _gluon_merge(ex["merge"] if ex else "triton", cfg, mid_o, mid_lse, qkv, out, (hq + 2 * hkv) * d, RMS_EPS, hq, nsplit, d):
        _merge_norm_gate_kernel[tokens, hq](mid_o, mid_lse, qkv, out, qkv.stride(0), (hq + 2 * hkv) * d, RMS_EPS, hq,
            nsplit, SP=nsplit // 2 if plan_word else triton.next_power_of_2(nsplit), D=d, num_warps=1 if nsplit <= 64 else 8, launch_pdl=True,
            num_tokens=tokens, REQUEST_SPLITS=bool(plan_word))
    return out
# Two-wave split count (4 CTAs / SM, on a row's two_waves batches) where one wave (2 x SMs // CTAs) fills below this share.
VFULL_FILL_MAX = 0.95
# vfull()'s var argument (enum VfVar in VFULL_CUDA_SRC)
VFULL_VAR_PLAIN, VFULL_VAR_QKPAIR, VFULL_VAR_TAIL, VFULL_VAR_TAIL_QKPAIR = 1, 2, 8, 9
VFULL_VAR_WS_QKPAIR, VFULL_VAR_WS, VFULL_VAR_WS_QKPAIR_FOLD, VFULL_VAR_WS_FOLD = 12, 13, 16, 17
VFULL_TAIL_VARIANT = {VFULL_VAR_PLAIN: VFULL_VAR_TAIL, VFULL_VAR_QKPAIR: VFULL_VAR_TAIL_QKPAIR}  # variant -> its tail-split variant
PTX_HELPERS_SRC = r"""// PTX helpers shared by the vfull and attention modules (prepended to both VFULL_CUDA_SRC and ATTN_CUDA_SRC)
#include <stdint.h>
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
// cp.async of 16 B; src_bytes < 16 zero-fills the rest (0: 16 zero bytes)
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, int src_bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(src_bytes));
}
__device__ __forceinline__ void cp_async4(uint32_t dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(dst), "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }
// Shared-memory mbarriers of this CTA, addressed by shared address (uint32_t) or by pointer.
__device__ __forceinline__ void mbar_init_n(uint32_t bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_init_n(uint64_t* bar, int count) { mbar_init_n(smem_u32(bar), count); }
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* bar) { mbar_arrive(smem_u32(bar)); }
// unbounded wait for a phase (producer / consumer hand-off)
__device__ __forceinline__ void mbar_wait_full(uint32_t bar, int parity) {
  asm volatile("{\n.reg .pred q;\nWAIT_%=:\nmbarrier.try_wait.parity.shared::cta.b64 q, [%0], %1;\n@!q bra WAIT_%=;\n}\n"
               ::"r"(bar), "r"(parity) : "memory");
}
__device__ __forceinline__ void mbar_wait_full(uint64_t* bar, int parity) { mbar_wait_full(smem_u32(bar), parity); }
// the mbarrier receives one arrival when all of this thread's earlier cp.async copies have landed
__device__ __forceinline__ void cp_async_mbar_arrive(uint32_t bar) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void cp_async_mbar_arrive(uint64_t* bar) { cp_async_mbar_arrive(smem_u32(bar)); }
// ---- sm_90 warpgroup MMA helpers ----
__device__ __forceinline__ void fence_proxy_async() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
__device__ __forceinline__ void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void wgmma_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory"); }
// sm_90 shared-memory matrix descriptor: start, LBO, SBO (bytes >> 4), layout (1: 128 B swizzle, 2: 64 B).
__device__ __forceinline__ uint64_t gdesc(uint32_t addr, uint32_t lbo, uint32_t sbo, uint64_t layout) {
  return (uint64_t)((addr & 0x3FFFF) >> 4) | ((uint64_t)(lbo >> 4) << 16) | ((uint64_t)(sbo >> 4) << 32) | (layout << 62);
}
// K-major operand with 64-byte rows, 64B swizzle (8-row atoms of 512 bytes)
__device__ __forceinline__ uint64_t desc_sw64(uint32_t addr) { return gdesc(addr, 16, 512, 2); }
// D[64x72] += A[64x32] (e4m3, registers) * B[72x32]^T (e4m3, K-major shared memory): d = 32 + 4 accumulators
__device__ __forceinline__ void wgmma_m64n72k32_e4m3(float* d, float* e, const uint32_t* a, uint64_t desc) {
  asm volatile(
      "{\n"
      "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35}, "
      "{%36, %37, %38, %39}, %40, 1, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
        "+f"(e[0]), "+f"(e[1]), "+f"(e[2]), "+f"(e[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
// two floats -> two e4m3 bytes (lo in the low byte), saturating
__device__ __forceinline__ uint32_t e4m3x2f(float lo, float hi) {
  uint16_t r; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo)); return r;
}
// four floats -> four e4m3 bytes (x0 in the low byte), saturating
__device__ __forceinline__ uint32_t e4m3x4f(float x0, float x1, float x2, float x3) { return e4m3x2f(x0, x1) | (e4m3x2f(x2, x3) << 16); }
__device__ __forceinline__ float ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
// Linear-mantissa exp2 straight to E4M3 codes (the verify instances' P: vx_y2h / vx_yh below): y = max(fma(s, a2, b2), 128)
// as one f16x2 FMA on the f16 score and scale. On [128, 256) the f16 step is 1 / 8, so
// the low byte of each half is 8 (y - 128) = 8 (floor(e) + 7) + 8 frac(e), the
// E4M3 code of 2^e with the fraction as its mantissa (e = y - 135; 1 + f >= 2^f, at most 6.15 % above 2^e) for e >= -6. For e in
// [-7, -6) the code 8 frac(e) is 0 to 7, an E4M3 subnormal (code x 2^-9, up to 4.4 times below 2^e; at a 2^0 scale, as
// V2X uses, P below 2^-6 is a subnormal code and P below 2^-6.875 is 0). y <= 128 (e <= -7, masked
// -inf scores) gives code 0. A code above 126 (448; 127 is NaN) shows as a half above 0x587e; callers keep codes <= 126.
__device__ __forceinline__ uint32_t vx_hmax(uint32_t a, uint32_t b) { uint32_t r; asm("max.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b)); return r; }
__device__ __forceinline__ uint32_t vx_hmin(uint32_t a, uint32_t b) { uint32_t r; asm("min.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b)); return r; }
constexpr uint32_t VX_CODE126 = 0x587e587eu;   // both halves at 143.75 = code 126 (448, the largest finite E4M3)
// MAXPACK-Y: f16x2 add, f16x2 broadcast, larger half as f32
__device__ __forceinline__ uint32_t mp_hadd(uint32_t a, uint32_t b) { uint32_t r; asm("add.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b)); return r; }
__device__ __forceinline__ uint32_t mp_h2(float x) { uint32_t r; asm("cvt.rn.f16x2.f32 %0, %1, %1;" : "=r"(r) : "f"(x)); return r; }
__device__ __forceinline__ float mp_h2maxf(uint32_t r) {
  float lo, hi;
  asm("{.reg .b16 l, h;\n mov.b32 {l, h}, %2;\n cvt.f32.f16 %0, l;\n cvt.f32.f16 %1, h;\n}" : "=f"(lo), "=f"(hi) : "r"(r));
  return fmaxf(lo, hi);
}
// PK-FIRST: the raw score pair rounded to f16x2 first, then y = s a2 + b2 in one HFMA2 (a2 = sc, b2 = 135 - q on the 1/8 grid), then
// the same max with 128: codes of 2^(s sc - q) with the score and scale rounded to f16 (~2^-11 relative each)
__device__ __forceinline__ uint32_t vx_h2dup(float x) { uint32_t r; asm("{ .reg .f16 h; cvt.rn.f16.f32 h, %1; mov.b32 %0, {h, h}; }" : "=r"(r) : "f"(x)); return r; }
__device__ __forceinline__ uint32_t vx_h2dup_sf(float x) { uint32_t r; asm("cvt.rn.satfinite.f16x2.f32 %0, %1, %1;" : "=r"(r) : "f"(x)); return r; }  // (vfull: past 65504 clamps, never inf)
__device__ __forceinline__ uint32_t vx_y2h(float x0, float x1, uint32_t a2, uint32_t b2) {  // codes of x0 (byte 0) and x1 (byte 2)
  uint32_t h, r; asm("cvt.rn.satfinite.f16x2.f32 %0, %1, %2;" : "=r"(h) : "f"(x1), "f"(x0));   // (satfinite: a raw score past 65504 clamps, never inf)
  asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(h), "r"(a2), "r"(b2)); return vx_hmax(r, 0x58005800u);
}
__device__ __forceinline__ float vx_grid8(float x) { return rintf(8.f * x) * 0.125f; }  // the offset on the f16 1/8 grid
__device__ __forceinline__ float vx_grid8c(float x) { return ceilf(8.f * x) * 0.125f; }  // the same, rounded up (P <= 1 at the set)
"""

VFULL_CUDA_SRC = PTX_HELPERS_SRC + r"""
#include <type_traits>

// Kernel variants, the template parameter VF: batches 16 and 32 read the SM count field of tail, batch 16 also its fast-path and length-plan bits.
constexpr int VF_GENERAL = 0, VF_BATCH32 = 1, VF_BATCH16 = 2;
// vfull_kernel's MODE_: MODE_ % 100 = pipeline (0 plain, 4 paired QK, 9 / 10 the warp-specialised paired / plain);
// >= 200 warp-specialised (producer warpgroup), >= 500 prologue folded in.
constexpr int VM_PLAIN = 0, VM_QKPAIR = 4, VM_WS_QKPAIR = 309, VM_WS = 310, VM_WS_QKPAIR_FOLD = 609, VM_WS_FOLD = 610;
// vfull_launch()'s var argument (the Python side's VFULL_VAR_* constants hold the same values).
enum VfVar { VAR_PLAIN = 1, VAR_QKPAIR = 2, VAR_TAIL = 8, VAR_TAIL_QKPAIR = 9, VAR_WS_QKPAIR = 12, VAR_WS = 13, VAR_WS_QKPAIR_FOLD = 16, VAR_WS_FOLD = 17 };
constexpr int TAIL_EARLY_TILE0 = 1 << 30;  // runtime bit of tail (VM_WS_QKPAIR_FOLD only)

// Verify-full split-KV attention with wgmma: one CTA = (request b, split s, KV heads 2z and 2z + 1), one
// warpgroup per KV head; 64 rows per warpgroup = 8 q heads x 8 tokens (warp w: rows 0..7 q head 2w, rows
// 8..15 q head 2w + 1, token = row % 8). The CTA gathers whole 128 B cache rows (both heads' K or V: a
// gather of one 128 B row, not two 64 B halves). 64-key tiles. Raw FP8 K/V in an
// NS-stage cp.async ring (128 B rows, 128 B swizzle = the wgmma K-major layout, so QK reads each head's
// 64 columns of K straight from it); page indices in a cp.async ring PD tiles further ahead.
// QK: wgmma m64n64k32 e4m3 (q FP8 in registers, K FP8 from smem), fp32 accumulation (f16 on the batch 16 fold instance).
// V: FP8 -> fp16 (packed cvt, exact) one tile ahead into 3 buffers (128 B rows, 128 B swizzle, MN-major).
// PV: fp8 x fp8: wgmma m64n64k32 e4m3, P x 2^8 in e4m3 registers (cvt.rn.satfinite), V^T in smem
// (K-major [dim][key], 64 B swizzle) by an FA3-style ldmatrix.trans / prmt / stmatrix transpose that replaces the
// fp16 convert; keys inside each 16-key block in the S fragment's order {2t, 2t+1, 8+2t, 9+2t}. lse - 8 for the merge.
// Overlap (warp-specialised instances): PV(i) runs during the next step's wait for its tile; QK(i) during the convert of
// tile i + 1's V.
constexpr int BN = 64, NT = 256, NS = 4, PD = 3, PRING = 8, NVH = 2;  // PRING >= NS - 1 + PD, PD >= NS - 2
constexpr int KV_STAGE = BN * 128;    // raw FP8 bytes of K (or V) per stage: 128 B rows
constexpr int H_TILE = BN * 64 * 2;   // one head's fp16 V tile
__device__ __forceinline__ float fold_bf2f(uint32_t u16) { return __uint_as_float(u16 << 16); }
__device__ __forceinline__ float fold_rbf(float x) { uint16_t r; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(x)); return __uint_as_float((uint32_t)r << 16); }
constexpr int smem_bytes() { return 2 * NS * KV_STAGE + NVH * 2 * H_TILE + PRING * BN * 4 + 2 * NS * 8 + 8; }

//  mbarrier ring (full: 128 producer cp.async arrivals per stage, WS instances only; empty: 8 warp arrivals once QK has read the stage); this CTA's own
// shared-memory mbarriers only: cp.async arrivals of this CTA (mb_full) or this CTA's warps (mb_empty, nr_bar).
__device__ __forceinline__ void wg_bar(int id) { asm volatile("bar.sync %0, 128;" :: "r"(id) : "memory"); }
// Pin accumulator registers after a wgmma wait: the asm outputs of wgmma look final to the compiler at
// issue time, so without this it may move reads of S / o above the wait.
__device__ __forceinline__ void reg_fence(float* r) {
#pragma unroll
  for (int i = 0; i < 32; ++i) asm volatile("" : "+f"(r[i]) :: "memory");
}
__device__ __forceinline__ void pin_a2(uint32_t (*pa)[4]) {  // the fp8 PV's two A fragments
#pragma unroll
  for (int i = 0; i < 2; ++i)
#pragma unroll
    for (int j = 0; j < 4; ++j) asm volatile("" : "+r"(pa[i][j]) :: "memory");
}
__device__ __forceinline__ void wg_qk(float* d, const uint32_t* a, uint64_t desc, int scale_d) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %38, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, p, 1, 1;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
                   "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]),
                   "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]),
                   "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "n"(0), "r"(scale_d));
}
__device__ __forceinline__ void reg_fence36(float* r) {
#pragma unroll
  for (int i = 0; i < 36; ++i) asm volatile("" : "+f"(r[i]) :: "memory");
}
__device__ __forceinline__ void wg_qk_fp8_pair(float* d, const uint32_t (*a)[4], uint64_t desc, uint64_t desc2) {  // both QK k32 steps in one asm, D write-only (no incoming D dependency)
  asm volatile("{ .reg .pred p; setp.ne.b32 p, 0, 0; "
               "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %40, p, 1, 1; "
               "setp.ne.b32 p, 1, 0; "
               "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%36,%37,%38,%39}, %41, p, 1, 1; }"
               : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]),
                   "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]), "=f"(d[16]),
                   "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]), "=f"(d[24]), "=f"(d[25]),
                   "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31])
               : "r"(a[0][0]), "r"(a[0][1]), "r"(a[0][2]), "r"(a[0][3]), "r"(a[1][0]), "r"(a[1][1]), "r"(a[1][2]), "r"(a[1][3]), "l"(desc), "l"(desc2)
               : "memory");
}
__device__ __forceinline__ void wg_qk_fp8_pair_h(float* d, const uint32_t (*a)[4], uint64_t desc, uint64_t desc2) {
  uint32_t t[16];
  asm volatile("{ .reg .pred p; setp.ne.b32 p, 0, 0; "
               "wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %24, p, 1, 1; "
               "setp.ne.b32 p, 1, 0; "
               "wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%20,%21,%22,%23}, %25, p, 1, 1; }"
               : "=r"(t[0]), "=r"(t[1]), "=r"(t[2]), "=r"(t[3]), "=r"(t[4]), "=r"(t[5]), "=r"(t[6]), "=r"(t[7]),
                 "=r"(t[8]), "=r"(t[9]), "=r"(t[10]), "=r"(t[11]), "=r"(t[12]), "=r"(t[13]), "=r"(t[14]), "=r"(t[15])
               : "r"(a[0][0]), "r"(a[0][1]), "r"(a[0][2]), "r"(a[0][3]), "r"(a[1][0]), "r"(a[1][1]), "r"(a[1][2]), "r"(a[1][3]), "l"(desc), "l"(desc2)
               : "memory");
#pragma unroll
  for (int i = 0; i < 16; ++i) d[i] = __uint_as_float(t[i]);
}
__device__ __forceinline__ void reg_fence16(float* r) {
#pragma unroll
  for (int i = 0; i < 16; ++i) asm volatile("" : "+f"(r[i]) :: "memory");
}
__device__ __forceinline__ uint32_t vx_yhs(float w, uint32_t a2, uint32_t b2) {  // vx_y2h on an f16x2 score pair already in f16
  uint32_t r; asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(__float_as_uint(w)), "r"(a2), "r"(b2)); return vx_hmax(r, 0x58005800u);
}
__device__ __forceinline__ float vx_hneg(float w, int hi) {  // one half of an f16x2 pair set to -inf
  const uint32_t u = __float_as_uint(w);
  return __uint_as_float(hi ? ((u & 0x0000ffffu) | 0xfc000000u) : ((u & 0xffff0000u) | 0x0000fc00u));
}
__device__ __forceinline__ uint64_t mkdesc(uint32_t lo, uint32_t hi) {
  uint64_t r; asm("mov.b64 %0, {%1, %2};" : "=l"(r) : "r"(lo), "r"(hi)); return r;
}

// Unequal key split of one request row at verify full batch 32. The block scheduler places CTAs in linear-id order, so
// at 2 CTAs / SM the CTAs with linear id >= SM count start as the second CTA on an SM that already runs one. Such a
// second-wave CTA's splits get (1000 - deficit) / 1000 of a first-wave split's keys (deficit in per mille).
__device__ __forceinline__ int split_capacity(int n, int n_first, int deficit) {  // key weight of splits [0, n), the first n_first in the first wave (< 2^19)
  return 1000 * min(n, n_first) + (1000 - deficit) * max(0, n - n_first);
}
__device__ __forceinline__ int split_boundary(int total, int c, int ct) {  // 64-key boundary at weight fraction c / ct of total keys
  return min((int)((unsigned)(total + BN - 1) / BN * (unsigned)c / (unsigned)ct) * BN, total);
}
constexpr int SECOND_WAVE_WEIGHT_DEFICIT = 125;  // per mille of a first resident's keys
constexpr int LENGTH_PLAN_WEIGHT_DEFICIT = 100;  // the same, for the batch-16 length plan
constexpr int MIN_REQUEST_SPLIT_KEYS = 128;  // a shorter piece would only add a merge partial
constexpr int NEW_ROW_SPLIT_KEYS = 96;  // the request's last split also writes the step's own K / V rows: it counts this many keys short
// Which CTA serves which split at verify full batch 32. An SM's second resident runs at about (1000 - SECOND_WAVE_WEIGHT_DEFICIT) / 1000 of its first resident's
// key rate, and CTAs reach SMs in linear id order, so ids below the SM count are first residents. Every request keeps nsplit CTAs and
// takes as many first residents as its share of the keys needs, so requests of different lengths finish together. Largest remainder
// over at most 32 requests, one per lane, from the call's lengths: every CTA computes the same plan, with no table and no cross-CTA sync.
// Lengths too uneven for that plan: first residents dealt evenly.
__device__ __forceinline__ void resident_plan(const int* seqlens, int nsplit, int sms, int& b, int& s, int& first_wave_splits, int& request_keys) {
  constexpr float second_weight = (1000 - SECOND_WAVE_WEIGHT_DEFICIT) / 1000.f;
  const int B = gridDim.x, ln = threadIdx.x & 31, id = blockIdx.x + B * blockIdx.y;
  const int first_total = min(sms, B * nsplit);
  const int keys = ln < B ? seqlens[ln] : 0;
  const float capacity = first_total + (B * nsplit - first_total) * second_weight;
  const float want = (__fdividef((float)keys, (float)__reduce_add_sync(0xffffffffu, keys)) * capacity - nsplit * second_weight) * (1.f / (1.f - second_weight));
  float want_upto = ln < B ? fmaxf(0.f, fminf((float)nsplit, want)) : 0.f;  // clamped: lengths too uneven keep the plan, bounded
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const float below = __shfl_up_sync(0xffffffffu, want_upto, o);
    if (ln >= o) want_upto += below;
  }
  const float per_want = __fdividef((float)first_total, __shfl_sync(0xffffffffu, want_upto, 31));
  const int running = (int)(want_upto * per_want + 0.5f), running_below = __shfl_up_sync(0xffffffffu, running, 1);
  const int firsts = ln < B ? min(nsplit, ln ? running - running_below : running) : 0;  // this request's part of the rounded running count
  int firsts_upto = firsts, seconds_upto = ln < B ? nsplit - firsts : 0;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int f = __shfl_up_sync(0xffffffffu, firsts_upto, o), n = __shfl_up_sync(0xffffffffu, seconds_upto, o);
    if (ln >= o) { firsts_upto += f; seconds_upto += n; }
  }
  const int placed_firsts = __shfl_sync(0xffffffffu, firsts_upto, 31);
  const bool first = id < placed_firsts;
  const int pos = first ? id : id - placed_firsts, upto = first ? firsts_upto : seconds_upto;
  b = __ffs(__ballot_sync(0xffffffffu, ln < B && pos < upto)) - 1;
  first_wave_splits = __shfl_sync(0xffffffffu, firsts, b);
  request_keys = __shfl_sync(0xffffffffu, keys, b);
  const int in_wave = pos - (__shfl_sync(0xffffffffu, upto, b) - (first ? first_wave_splits : nsplit - first_wave_splits));
  s = first ? in_wave : first_wave_splits + in_wave;
}
// Inclusive sum of v over lanes 0 .. this lane.
template <int LANES, typename T> __device__ __forceinline__ T lanes_upto(T v) {
#pragma unroll
  for (int o = 1; o < LANES; o <<= 1) {
    const T below = __shfl_up_sync(0xffffffffu, v, o);
    if ((threadIdx.x & 31) >= o) v += below;
  }
  return v;
}
// This request's part of a running count: rounding the running sum instead of each part keeps the parts' total exact.
__device__ __forceinline__ int part_of_running(int upto) {
  const int below = __shfl_up_sync(0xffffffffu, upto, 1);
  return (threadIdx.x & 31) ? upto - below : upto;
}

// Which CTA serves which split at verify full batch 16. An SM's second resident runs at about (1000 - SECOND_WAVE_WEIGHT_DEFICIT) / 1000 of its first resident's
// key rate, and CTAs reach SMs in linear id order, so ids below the SM count are first residents. Requests keep even CTA counts when
// firsts alone can balance them (past the merge's first chunk a request pays for a second one);
// otherwise a request's CTA count follows its share of the keys (at least 1, at most nsplit, each CTA at least MIN_REQUEST_SPLIT_KEYS keys). Each request then takes as many
// first residents as it needs to finish with the others. Requests the bounds clip leave their firsts to the rest in proportion. One lane
// per request (B = LANES requests): every CTA computes the same plan from the call's lengths, with no table and no cross-CTA sync.
// False: this CTA has no split (the nsplit bound left CTAs over).
template <int LANES>
__device__ __forceinline__ bool length_plan(const int* seqlens, int nsplit, int sms, int& b, int& s, int& first_wave_splits, int& pieces, int& request_keys) {
  constexpr float second_weight = (1000 - LENGTH_PLAN_WEIGHT_DEFICIT) / 1000.f;
  const int ctas = LANES * gridDim.y, ln = threadIdx.x & 31, id = blockIdx.x + LANES * blockIdx.y;
  const int keys = ln < LANES ? seqlens[ln] : 0;
  const int keys_upto = lanes_upto<LANES>(keys);
  const float per_key = __fdividef(1.f, (float)__shfl_sync(0xffffffffu, keys_upto, LANES - 1));
  const int even_ctas = ctas / LANES, even_firsts = min(sms, ctas);
  const float even_rate = (float)keys * per_key * (even_firsts + (ctas - even_firsts) * second_weight);
  const bool firsts_balance = __all_sync(0xffffffffu, ln >= LANES || (even_rate >= even_ctas * second_weight && even_rate <= even_ctas));
  const int piece_bound = min(nsplit, max(1, (keys + MIN_REQUEST_SPLIT_KEYS - 1) / MIN_REQUEST_SPLIT_KEYS));
  const int request_ctas = firsts_balance ? even_ctas : min(piece_bound, part_of_running((int)((float)keys_upto * per_key * (ctas - LANES) + 0.5f) + ln + 1));
  const int launched = __shfl_sync(0xffffffffu, lanes_upto<LANES>(request_ctas), LANES - 1);
  const int first_total = min(sms, launched);
  const float capacity = first_total + (launched - first_total) * second_weight;
  const float want = max(0.f, min((float)request_ctas, ((float)keys * per_key * capacity - request_ctas * second_weight) * (1.f / (1.f - second_weight))));
  const float want_upto = lanes_upto<LANES>(want);
  const float per_want = __fdividef((float)first_total, __shfl_sync(0xffffffffu, want_upto, LANES - 1));
  const int firsts = min(request_ctas, part_of_running((int)(want_upto * per_want + 0.5f)));
  const int firsts_upto = lanes_upto<LANES>(firsts), seconds_upto = lanes_upto<LANES>(request_ctas - firsts);
  const int placed_firsts = __shfl_sync(0xffffffffu, firsts_upto, LANES - 1);
  const bool first = id < placed_firsts;
  const int pos = first ? id : id - placed_firsts, upto = first ? firsts_upto : seconds_upto;
  const unsigned serving = __ballot_sync(0xffffffffu, ln < LANES && pos < upto);
  if (!serving) return false;
  b = __ffs(serving) - 1;
  first_wave_splits = __shfl_sync(0xffffffffu, firsts, b);
  pieces = __shfl_sync(0xffffffffu, request_ctas, b);
  request_keys = __shfl_sync(0xffffffffu, keys, b);
  const int in_wave = pos - (__shfl_sync(0xffffffffu, upto, b) - (first ? first_wave_splits : pieces - first_wave_splits));
  s = first ? in_wave : first_wave_splits + in_wave;
  return true;
}
// The batch's page-index rows (folded instances: whole, the capacity, with no wait for the lengths; else to the real length) into L2 while the plan runs: of ctas planned CTAs, CTA id prefetches
// slice id of every row (one bulk prefetch per request, lane = request). evict_last: the K / V stream
// passing through L2 does not push them out before the producer reads them.
__device__ __forceinline__ void prefetch_page_rows(const int* pt, int stride_pt, int pss, int keys) {
  const int ln = threadIdx.x, ctas = gridDim.x * gridDim.y, id = blockIdx.x + gridDim.x * blockIdx.y;
  const uint64_t row = (uint64_t)(pt + (int64_t)ln * stride_pt), bytes = 4ull * (uint64_t)((keys + (1 << pss) - 1) >> pss);
  const uint64_t lo = (row + bytes * id / ctas + 15) & ~15ull, hi = (row + bytes * (id + 1) / ctas) & ~15ull;  // 16 B granules inside the row
  if (hi <= lo) return;
  uint64_t keep;
  asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(keep));
  asm volatile("cp.async.bulk.prefetch.L2.global.L2::cache_hint [%0], %1, %2;" ::"l"(lo), "r"((uint32_t)(hi - lo)), "l"(keep) : "memory");
}
template <int VF, int MODE_, bool TL = false>
__global__ void __launch_bounds__(MODE_ >= 200 ? NT + 128 : NT, 2) vfull_kernel(
    const uint8_t* __restrict__ q, const uint8_t* __restrict__ kc, const uint8_t* __restrict__ vc,
    const int* __restrict__ pt, const int* __restrict__ seqlens, const int64_t* __restrict__ cl, const float* __restrict__ kscale,
    const float* __restrict__ vscale, float* __restrict__ mid_o, float* __restrict__ mid_lse, float qk_scale,
    int stride_pt, int hq, int hkv, int nsplit, int pss, int tail) {  // pss: log2 of the page size; tail: S2 | pct << 8 | SMs << 16 | fast-path bit; batch 16's length plan: 0x8000 | CTAs in the low bits
  constexpr int MODE = MODE_ % 100;
  constexpr bool FOLD = MODE_ >= 500;  //   q + the step's own K / V rows computed in the kernel (no prologue kernel)
  constexpr float LB = FOLD ? 5.f : 8.f;  // P is 2^LB at the row max (folded instances: 2^5, the row max lags)
  constexpr bool WS = MODE_ >= 200;
  const int pmask = (1 << pss) - 1;
  static_assert(PRING >= NS - 1 + PD && PD >= NS - 2 && (PRING & (PRING - 1)) == 0, "page ring");
  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = smem_raw;  // swizzle atoms need 1024 B alignment: the dynamic window starts at 0
  if (smem_u32(smem_raw) & 1023) __trap();
  uint8_t* Ks = smem;                          // [NS][64 keys][128 B], 16 B chunk c at c ^ (key & 7)
  uint8_t* Vs = smem + NS * KV_STAGE;          // same
  uint8_t* Vh = smem + 2 * NS * KV_STAGE;      // [NVH][2 heads][64 keys][128 B] fp16, chunk c at c ^ (key & 7)
  int* Pg = reinterpret_cast<int*>(Vh + NVH * 2 * H_TILE);  // [PRING][64] page indices of tile i at slot (i & (PRING - 1))
  const uint32_t mb_full = smem_u32(Pg + PRING * BN), mb_empty = mb_full + NS * 8;  // [NS] each, 8 B
  const uint32_t nr_bar = mb_empty + NS * 8;  //   the step's own K / V rows written (8 consumer warps arrive)
  if constexpr (FOLD) asm volatile("griddepcontrol.wait;" ::: "memory");  // node 1: no input read before the wait
  int b = blockIdx.x, s = blockIdx.y, tot_s = -1, first_wave_splits = -1, pieces = nsplit;  // tot_s: request length from the plan's lanes; pieces: request b's CTAs
  if constexpr ((VF == VF_BATCH16 || VF == VF_BATCH32) && WS && !TL) {  // planned grids: one CTA per (request, piece), gridDim.x requests
    if (((tail >> 16) & 1023) && gridDim.z == 1 && threadIdx.x < gridDim.x) prefetch_page_rows(pt, stride_pt, pss, FOLD ? stride_pt << pss : seqlens[threadIdx.x]);
  }
  if constexpr (VF == VF_BATCH32 && WS && !TL) {
    if (((tail >> 16) & 1023) && gridDim.z == 1) resident_plan(seqlens, nsplit, (tail >> 16) & 1023, b, s, first_wave_splits, tot_s);
  }
  if constexpr (VF == VF_BATCH16 && WS && !TL) {
    if (((tail >> 16) & 1023) && gridDim.z == 1 &&
        !length_plan<16>(seqlens, nsplit, (tail >> 16) & 1023, b, s, first_wave_splits, pieces, tot_s)) return;
  }
  const int tid = threadIdx.x, lane = tid & 31, w = (tid >> 5) & 3, g = lane >> 2, t4 = lane & 3;
  const int hl = __shfl_sync(0xffffffffu, tid >> 7, 0), h = 2 * blockIdx.z + hl;  // this warpgroup's KV head (a lane-0 broadcast:
  // warp-uniform to ptxas, so its descriptor words and barrier id stay in uniform registers)
  const int total = tot_s >= 0 ? tot_s : seqlens[b], seq = total - 8;
  int start, end;
  if (const int s2 = TL ? tail & 255 : 0) {  //  splits s >= S1 = nsplit - S2 own the first pct % of the keys (64-key chunks)
    const int s1 = nsplit - s2, tk = (total * (tail >> 8) / 100 / s2 + BN - 1) / BN * BN, head = min(s2 * tk, total);
    const int c1 = ((total - head + s1 - 1) / s1 + BN - 1) / BN * BN;
    if (s < s1) { start = head + s * c1; end = min(start + c1, total); }
    else { start = (s - s1) * tk; end = min(start + tk, head); }
  } else if (VF == VF_BATCH32 && WS && !TL && ((tail >> 16) & 1023)) {
    const int H = (tail >> 16) & 1023, gx = gridDim.x, zb = b + gx * nsplit * blockIdx.z;  // H = SM count
    const int uH = first_wave_splits >= 0 ? first_wave_splits : H > zb ? (H - zb + gx - 1) / gx : 0;  // splits u < uH run on first residents
    const int wt = split_capacity(nsplit, uH, SECOND_WAVE_WEIGHT_DEFICIT);
    start = split_boundary(total, split_capacity(s, uH, SECOND_WAVE_WEIGHT_DEFICIT), wt);
    end = split_boundary(total, split_capacity(s + 1, uH, SECOND_WAVE_WEIGHT_DEFICIT), wt);
  } else if (VF == VF_BATCH16 && WS && !TL && ((tail >> 16) & 1023)) {
    const int wt = split_capacity(pieces, first_wave_splits, LENGTH_PLAN_WEIGHT_DEFICIT);
    start = min(split_boundary(total + NEW_ROW_SPLIT_KEYS, split_capacity(s, first_wave_splits, LENGTH_PLAN_WEIGHT_DEFICIT), wt), total);
    end = min(split_boundary(total + NEW_ROW_SPLIT_KEYS, split_capacity(s + 1, first_wave_splits, LENGTH_PLAN_WEIGHT_DEFICIT), wt), total);
  } else {
    const int chunk = ((total + nsplit - 1) / nsplit + BN - 1) / BN * BN;
    start = s * chunk; end = min(start + chunk, total);
  }
  const int ntiles = end > start ? (end - start + BN - 1) / BN : 0;
  const bool has_new = FOLD && end > max(start, seq);  // this CTA's range holds some of the step's own keys
  const int* ptb = pt + (int64_t)b * stride_pt;
  const uint32_t rowb = (uint32_t)hkv * 64;  //  32 x 32 -> 64 row offsets
  const int kv_off = blockIdx.z * 128 + (tid & 7) * 16;
  const int jn_ = max(0, (max(start, seq) - start) / BN);  // first tile that holds a key >= seq

  // Page indices of tile i (entries t0 >> pss .. last key >> pss, at most 64) -> slot (i & (PRING - 1)).
  const int ptid = WS ? tid - NT : tid;  //  page-index lanes = the producer warpgroup's first 64 threads
  auto issue_pages = [&](int i) {
    const int t0 = start + i * BN;
    if (pss == 0 && t0 + BN <= end) {
      if (ptid < BN) cp_async4(smem_u32(Pg + ((i & (PRING - 1))) * BN + ptid), ptb + t0 + ptid);
      return;
    }
    if (ptid < BN && t0 < end) {
      const int e0 = t0 >> pss, e1 = (min(t0 + BN, end) - 1) >> pss;
      if (e0 + ptid <= e1) cp_async4(smem_u32(Pg + ((i & (PRING - 1))) * BN + ptid), ptb + e0 + ptid);
    }
  };
  const int is_k0 = tid >> 3;
  const uint32_t is_d0 = (uint32_t)(is_k0 * 128 + (((tid & 7) ^ (is_k0 & 7)) << 4));
  const uint32_t is_d1 = is_d0 + 32 * 128;  // key + 32: same swizzle ((k + 32) & 7 == k & 7)
  const uint8_t* kcb = kc + kv_off;
  const uint8_t* vcb = vc + kv_off;
  const uint32_t ks0 = smem_u32(Ks), vs0 = smem_u32(Vs);
  auto issue = [&](int i) {
    const int t0 = start + i * BN;
    const int* pg = Pg + (i & (PRING - 1)) * BN;
    const uint32_t kb = ks0 + (i % NS) * KV_STAGE, vb = vs0 + (i % NS) * KV_STAGE;
    if (pss == 0 && t0 + BN <= end) {  //  fast path with constant 16 B copies
      const uint64_t f0 = (uint64_t)(uint32_t)pg[is_k0] * rowb, f1 = (uint64_t)(uint32_t)pg[is_k0 + 32] * rowb;
      cp_async16(kb + is_d0, kcb + f0, 16); cp_async16(kb + is_d1, kcb + f1, 16);
      cp_async16(vb + is_d0, vcb + f0, 16); cp_async16(vb + is_d1, vcb + f1, 16);
      return;
    }
    const int e0 = t0 >> pss, tk0 = t0 + is_k0, tk1 = tk0 + 32;
    const bool ok0 = tk0 < end, ok1 = tk1 < end;
    const int r0 = ok0 ? (pg[(tk0 >> pss) - e0] << pss) + (tk0 & pmask) : 0;
    const int r1 = ok1 ? (pg[(tk1 >> pss) - e0] << pss) + (tk1 & pmask) : 0;
    const uint64_t o0 = (uint64_t)(uint32_t)r0 * rowb, o1 = (uint64_t)(uint32_t)r1 * rowb;
    cp_async16(kb + is_d0, kcb + o0, ok0 ? 16 : 0); cp_async16(kb + is_d1, kcb + o1, ok1 ? 16 : 0);
    cp_async16(vb + is_d0, vcb + o0, ok0 ? 16 : 0); cp_async16(vb + is_d1, vcb + o1, ok1 ? 16 : 0);
  };
  //  K and V rows of tile i from the 128 producer threads: keys ptid / 8 + 16 u (u < 4), 16 B chunk ptid & 7 (same
  // destinations / swizzle as issue: (k + 16 u) & 7 == k & 7), K and V: 8 copies per thread.
  const int ws_k = ptid >> 3;
  const uint32_t ws_d = (uint32_t)(ws_k * 128 + (((ptid & 7) ^ (ws_k & 7)) << 4));
  auto issue_ws = [&](int i) {
    const int t0 = start + i * BN;
    const int* pg = Pg + (i & (PRING - 1)) * BN;
    const uint32_t kb = ks0 + (i % NS) * KV_STAGE + ws_d, vb = vs0 + (i % NS) * KV_STAGE + ws_d;
    if (pss == 0 && t0 + BN <= end) {  // full tile, page size 1: constant 16 B copies
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const uint64_t f = (uint64_t)(uint32_t)pg[ws_k + 16 * u] * rowb;
        cp_async16(kb + u * 16 * 128, kcb + f, 16); cp_async16(vb + u * 16 * 128, vcb + f, 16);
      }
      return;
    }
    const int e0 = t0 >> pss;
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int tk = t0 + ws_k + 16 * u;
      const bool ok = tk < end;
      const int r = ok ? (pg[(tk >> pss) - e0] << pss) + (tk & pmask) : 0;
      const uint64_t o = (uint64_t)(uint32_t)r * rowb;
      cp_async16(kb + u * 16 * 128, kcb + o, ok ? 16 : 0); cp_async16(vb + u * 16 * 128, vcb + o, ok ? 16 : 0);
    }
  };
  // V^T (fp8, K-major [64 dims][64 keys], 64 B swizzle: 16 B chunk ^ ((dim >> 1) & 3)) of tile i, this warpgroup's
  // head, into its buffer i % NVH: per warp 2 x ldmatrix.x4.trans (two 8-key groups, 4 x 16 dims) -> prmt 0x6420 /
  // 0x7531 (4 keys of one dim per register, in the S fragment's key order) -> 2 x stmatrix.x4.
  uint32_t cv_s, cv_d, cv_d2, cv_p0, cv_p1;
  {
    const int wl = (tid >> 5) & 3, ln = tid & 31, mm = ln >> 3, rr = ln & 7;
    const int k1 = 16 * wl + rr, c = 4 * hl + mm, dim0 = 16 * mm + 2 * rr;
    cv_s = smem_u32(Vs) + k1 * 128 + ((c ^ (k1 & 7)) << 4);
    cv_d = smem_u32(Vh) + hl * H_TILE + dim0 * 64 + ((wl ^ ((dim0 >> 1) & 3)) << 4);
    const uint32_t hi = (rr >> 2) & 1;
    if constexpr (VF == VF_BATCH32) cv_d2 = cv_d + 64u * (1u - hi);
    cv_d += 64u * hi;
    cv_p0 = (ln >> 4) ? 0x7531u : 0x6420u;  // data rows 4..7 live in lanes 16..31
    cv_p1 = (ln >> 4) ? 0x6420u : 0x7531u;
  }
  if constexpr (MODE_ == VM_WS_QKPAIR_FOLD || MODE_ == VM_WS_FOLD) {  // shfl (opaque to ptxas) keeps convert's 4 offsets live in registers;
    const int vq_ln = tid & 31;  // without it the loop rebuilds them from the lane id every tile
    cv_s = __shfl_sync(0xffffffffu, cv_s, vq_ln); cv_d = __shfl_sync(0xffffffffu, cv_d, vq_ln);
    cv_p0 = __shfl_sync(0xffffffffu, cv_p0, vq_ln); cv_p1 = __shfl_sync(0xffffffffu, cv_p1, vq_ln);
  }
  auto convert = [&](int i) {
    uint32_t ra[4], rb[4];
    {
      const uint32_t s1 = cv_s + (i % NS) * KV_STAGE;  // key k1; key k1 + 8 at +1024 (same swizzle row)
      asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                   : "=r"(ra[0]), "=r"(ra[1]), "=r"(ra[2]), "=r"(ra[3]) : "r"(s1));
      asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4+1024];"
                   : "=r"(rb[0]), "=r"(rb[1]), "=r"(rb[2]), "=r"(rb[3]) : "r"(s1));
    }
    uint32_t ev[4], od[4];
#pragma unroll
    for (int dg = 0; dg < 4; ++dg) { ev[dg] = __byte_perm(ra[dg], rb[dg], cv_p0); od[dg] = __byte_perm(ra[dg], rb[dg], cv_p1); }
    const uint32_t d = cv_d + (i % NVH) * 2 * H_TILE, d2 = VF == VF_BATCH32 ? cv_d2 + (i % NVH) * 2 * H_TILE : d ^ 64u;
    asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};"
                 :: "r"(d), "r"(ev[0]), "r"(ev[1]), "r"(ev[2]), "r"(ev[3]) : "memory");
    asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};"
                 :: "r"(d2), "r"(od[0]), "r"(od[1]), "r"(od[2]), "r"(od[3]) : "memory");
  };

  if constexpr (WS) {  //  full = 128 producer cp.async arrivals per stage, empty = 8 consumer warps
    if (tid == 0) {
#pragma unroll
      for (int i = 0; i < NS; ++i) { mbar_init_n(mb_full + 8 * i, 128); mbar_init_n(mb_empty + 8 * i, NT / 32); }
      if constexpr (FOLD) mbar_init_n(nr_bar, NT / 32);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();  // the last CTA-wide barrier: roles split here
    if (tid >= NT) {  // producer warpgroup: page indices PD tiles ahead of K / V, K / V NS - 1 tiles ahead of the consumers
      asm volatile("setmaxnreg.dec.sync.aligned.u32 32;\n" ::: "memory");
#pragma unroll
      for (int i = 0; i < NS - 1 + PD; ++i) issue_pages(i);  // immutable inputs, before the wait
      cp_commit();
      // tile 0's page indices straight to registers (immutable inputs, before the wait), its K / V cp.async right
      // after the wait; the same commit group as the loop's j = 0 (K / V + tile NS - 1 + PD's pages), so later counts hold.
      const bool f2 = (MODE_ == VM_WS_QKPAIR_FOLD || MODE_ == VM_WS_FOLD) && (tail & TAIL_EARLY_TILE0) && ntiles > 0;
      int pr[4];
      if (f2) {
#pragma unroll
        for (int u = 0; u < 4; ++u) { const int tk = start + ws_k + 16 * u; pr[u] = tk < end ? ptb[tk >> pss] : 0; }
      }
      asm volatile("griddepcontrol.wait;" ::: "memory");
      bool nr_ok = false;
      if (f2) {
        if constexpr (FOLD) { if (has_new && start + BN > seq) { mbar_wait_full(nr_bar, 0); nr_ok = true; } }
        const uint32_t kb = ks0 + ws_d, vb = vs0 + ws_d;
#pragma unroll
        for (int u = 0; u < 4; ++u) {
          const int tk = start + ws_k + 16 * u;
          const bool ok = tk < end;
          const uint64_t o = (uint64_t)(uint32_t)(ok ? (pr[u] << pss) + (tk & pmask) : 0) * rowb;
          cp_async16(kb + u * 16 * 128, kcb + o, ok ? 16 : 0); cp_async16(vb + u * 16 * 128, vcb + o, ok ? 16 : 0);
        }
        cp_async_mbar_arrive(mb_full);
        if (NS - 1 + PD < ntiles) issue_pages(NS - 1 + PD);
        cp_commit();
        cp_wait<1>();  // tiles 0 .. NS - 2 + PD's page indices (tile 0's K / V group stays in flight)
      } else {
        cp_wait<0>();
      }
      asm volatile("bar.sync 3, 128;" ::: "memory");  // tiles 0 .. NS - 2 + PD's page indices visible to the warpgroup
      for (int j = f2 ? 1 : 0; j < ntiles; ++j) {
        if (j >= 1) {  // tile j's page indices (committed NS - 1 + PD groups back) landed + visible; slot of tile j - 2 free
          cp_wait<NS - 2 + PD>();
          asm volatile("bar.sync 3, 128;" ::: "memory");
        }
        if (j >= NS) mbar_wait_full(mb_empty + 8 * (j % NS), (j / NS - 1) & 1);  // tile j - NS read by both warpgroups' QK
        if constexpr (FOLD) {  // the first tile holding a key >= seq reads rows the consumer warps write (they arrive on nr_bar)
          if (has_new && !nr_ok && start + (j + 1) * BN > seq) { mbar_wait_full(nr_bar, 0); nr_ok = true; }
        }
        issue_ws(j);
        cp_async_mbar_arrive(mb_full + 8 * (j % NS));
        if (j + NS - 1 + PD < ntiles) issue_pages(j + NS - 1 + PD);
        cp_commit();
      }
      cp_wait<0>();
      return;
    }
    asm volatile("setmaxnreg.inc.sync.aligned.u32 104;\n" ::: "memory");
    asm volatile("griddepcontrol.wait;" ::: "memory");  // before q (the prologue writes it)
  } else {
  // Page indices of tiles 0 .. NS - 2 + PD: immutable inputs, issued before the wait.
#pragma unroll
  for (int i = 0; i < NS - 1 + PD; ++i) issue_pages(i);
  cp_commit();
  asm volatile("griddepcontrol.wait;" ::: "memory");
  cp_wait<0>(); __syncthreads();  // tiles 0 .. NS - 2's page indices
#pragma unroll
  for (int i = 0; i < NS - 1; ++i) {
    if (i < ntiles) issue(i);
    cp_commit();
  }
  }  // !WS

  // q fragments (wgmma A, FP8, like mma m16n8k32): rows g (q head 2w) and g + 8 (q head 2w + 1), token g.
  uint32_t qa[2][4];
  if constexpr (FOLD) {  //  prologue folded into this kernel
    const int S_ = (2 * hq + 2 * hkv) * 64;  // fused qkv row, elements
    const uint8_t* qkvb = reinterpret_cast<const uint8_t*>(q);
    const int qh0 = h * (hq / hkv) + 2 * w;
    uint2 v[2][4];
    const uint8_t* base = qkvb + ((int64_t)(b * 8 + g) * S_ + (int64_t)qh0 * 64 + 4 * t4) * 2;
#pragma unroll
    for (int hd = 0; hd < 2; ++hd)
#pragma unroll
      for (int j = 0; j < 4; ++j) v[hd][j] = *reinterpret_cast<const uint2*>(base + hd * 128 + j * 32);
    // the step's own K / V rows, spread over the 8 warps (head = r & 1), issued before the q math so their loads overlap it
    const int wid = tid >> 5;
    uint32_t raw[4];
#pragma unroll
    for (int ri = 0; ri < 4; ++ri) {
      const int r = wid + 8 * ri;
      const int kind = r >> 4, tok = (r >> 1) & 7, hd = r & 1, t = seq + tok;
      raw[ri] = 0;
      if (t >= start && t < end) raw[ri] = *reinterpret_cast<const uint32_t*>(qkvb + ((int64_t)(b * 8 + tok) * S_ + (int64_t)(hq + kind * hkv + 2 * blockIdx.z + hd) * 64 + 2 * lane) * 2);
    }
#pragma unroll
    for (int hd = 0; hd < 2; ++hd) {
      float x[16], ss = 0.f;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        x[4 * j + 0] = fold_bf2f(v[hd][j].x & 0xffffu); x[4 * j + 1] = fold_bf2f(v[hd][j].x >> 16);
        x[4 * j + 2] = fold_bf2f(v[hd][j].y & 0xffffu); x[4 * j + 3] = fold_bf2f(v[hd][j].y >> 16);
      }
#pragma unroll
      for (int e = 0; e < 16; ++e) ss += x[e] * x[e];
      ss += __shfl_xor_sync(0xffffffffu, ss, 1);
      ss += __shfl_xor_sync(0xffffffffu, ss, 2);
      const float rs = rsqrtf(ss * (1.0f / 64.0f) + 1e-05f);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const uint32_t pk = e4m3x2f(fold_rbf(x[4 * j] * rs), fold_rbf(x[4 * j + 1] * rs)) | (e4m3x2f(fold_rbf(x[4 * j + 2] * rs), fold_rbf(x[4 * j + 3] * rs)) << 16);
        qa[j >> 1][(j & 1) * 2 + hd] = pk;
      }
    }
    const float ksc = kscale[0], vsc = vscale[0];
#pragma unroll
    for (int ri = 0; ri < 4; ++ri) {
      const int r = wid + 8 * ri;
      const int kind = r >> 4, tok = (r >> 1) & 7, hd = r & 1, t = seq + tok;
      if (t >= start && t < end) {  // warp-uniform
        float x0 = fold_bf2f(raw[ri] & 0xffffu), x1 = fold_bf2f(raw[ri] >> 16);
        if (kind == 0) {
          float ss = x0 * x0 + x1 * x1;
#pragma unroll
          for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
          const float rs = rsqrtf(ss * (1.0f / 64.0f) + 1e-05f);
          x0 = fold_rbf(x0 * rs); x1 = fold_rbf(x1 * rs);
        }
        const float rsc = __fdividef(1.f, kind ? vsc : ksc);   // one reciprocal, then multiplies (as the attention module's store)
        x0 = fminf(fmaxf(fold_rbf(x0 * rsc), -448.0f), 448.0f);
        x1 = fminf(fmaxf(fold_rbf(x1 * rsc), -448.0f), 448.0f);
        const int64_t slot = cl[b * 8 + tok];
        uint8_t* dstb = const_cast<uint8_t*>(kind ? vc : kc) + slot * (hkv * 64) + (2 * blockIdx.z + hd) * 64 + 2 * lane;
        *reinterpret_cast<uint16_t*>(dstb) = (uint16_t)e4m3x2f(x0, x1);
      }
    }
    // The producer reads these rows back through cp.async. Within 32 tiles a gpu fence orders the store; past that nr_bar does: mbarrier.arrive releases, try_wait acquires, and a non-bulk cp.async reads through the generic proxy.
    if (jn_ < 32) __threadfence();
    __syncwarp();
    if (lane == 0) mbar_arrive(nr_bar);
  } else {
    const int qh0 = h * (hq / hkv) + 2 * w;
    const uint8_t* q0 = q + ((int64_t)(b * 8 + g) * hq + qh0) * 64 + 4 * t4;
    const uint8_t* q1 = q0 + 64;
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      qa[ks][0] = *reinterpret_cast<const uint32_t*>(q0 + ks * 32);
      qa[ks][1] = *reinterpret_cast<const uint32_t*>(q1 + ks * 32);
      qa[ks][2] = *reinterpret_cast<const uint32_t*>(q0 + ks * 32 + 16);
      qa[ks][3] = *reinterpret_cast<const uint32_t*>(q1 + ks * 32 + 16);
    }
  }
  const float sc = qk_scale * kscale[0] * 1.4426950408889634f;
  const int pos = seq + g;
  float m0 = -1e30f, m1 = -1e30f, l0, l1;
  float yb0 = 135.f - vx_grid8(m0 * sc - LB), yb1 = 135.f - vx_grid8(m1 * sc - LB);  // folded instances: the y bias of rows g / g + 8 (on the 1/8 grid)
  float o[36], sa[32];
#pragma unroll
  for (int n = 0; n < 36; ++n) o[n] = 0.f;
#pragma unroll
  for (int v = 0; v < NVH; ++v)   // V rows 64..71 = E4M3 1.0: the m64n72 PV wgmma leaves the row sums in o[32..35]
    *reinterpret_cast<uint32_t*>(Vh + (v * 2 + hl) * H_TILE + 4096 + 4 * (tid & 127)) = 0x38383838u;

  // QK of tile i into S (two k32 steps; the first overwrites S).
  // Descriptors built once; a tile only adds its stage offset (start address field = byte address >> 4).
  const uint64_t kdesc0 = gdesc(smem_u32(Ks) + 64 * hl, 16, 1024, 1);  // this head's 64 columns of K
  const uint32_t kd_lo = (uint32_t)kdesc0, kd_hi = (uint32_t)(kdesc0 >> 32);
  const uint64_t vt0 = desc_sw64(smem_u32(Vh) + hl * H_TILE);
  const uint32_t vt_lo = (uint32_t)vt0, vt_hi = (uint32_t)(vt0 >> 32);
  auto qk = [&](int i, float* S) {
    const uint32_t kdl = kd_lo + (uint32_t)((i % NS) * (KV_STAGE >> 4));  //  low-word add
    const uint64_t kd = mkdesc(kdl, kd_hi);
    wgmma_fence();
    if constexpr (FOLD && MODE == 9) {
      wg_qk_fp8_pair_h(S, qa, kd, mkdesc(kdl + 2, kd_hi));
    } else {
      if (MODE == 4 || MODE == 9) {
        wg_qk_fp8_pair(S, qa, kd, mkdesc(kdl + 2, kd_hi));
      } else {
        wg_qk(S, qa[0], kd, 0);
        wg_qk(S, qa[1], mkdesc(kdl + 2, kd_hi), 1);
      }
    }
    wgmma_commit();
  };
  if (ntiles > 0) {
    if constexpr (WS) mbar_wait_full(mb_full, 0); else cp_wait<NS - 2>();
    fence_proxy_async();
    if (!WS) __syncthreads();
    convert(0);
  }
  uint32_t pa_carried[2][4];   // warp-specialised: P of PV(i), still read by it in flight until step i + 1's wait
  auto step = [&](int i, float* Sc, auto first) {
    uint32_t pa_step[2][4];
    uint32_t (&pa)[2][4] = *(WS ? &pa_carried : &pa_step);   // P of this step's PV
    if constexpr (WS) {
      // Tile i + 1 landed (the producer warpgroup's copies) while PV(i - 1) still runs; then PV(i - 1) retired and its P / O
      // registers released; the named barrier orders every warp's PV(i - 1) completion before convert(i + 1) rewrites that V
      // buffer ((i + 1) % NVH == (i - 1) % NVH), this warpgroup's V buffer for tile i (written and fenced) before PV(i), and
      // releases the slot of tile i - 1 (both warpgroups' QK) before tile i + NS - 1 overwrites it. (QK(i) is not issued over a
      // pending PV(i - 1): two pending groups make ptxas serialise every wgmma, C7514.)
      if (i + 1 < ntiles) mbar_wait_full(mb_full + 8 * ((i + 1) % NS), ((i + 1) / NS) & 1);
      wgmma_wait<0>();
      pin_a2(pa);
      reg_fence36(o);
      fence_proxy_async();
      wg_bar(1 + hl);
    } else {
    cp_wait<NS - 3>();  // tile i + 1 landed (this thread's copies)
    fence_proxy_async();         // ... visible to wgmma, as are V fp16 buffer stores
    __syncthreads();       // ... and everyone's; tile i's V buffer written; iteration i - 1's reads done
    if (i + NS - 1 < ntiles) issue(i + NS - 1);
    if (i + NS - 1 + PD < ntiles) issue_pages(i + NS - 1 + PD);
    cp_commit();
    }
    const bool next = i + 1 < ntiles;
    qk(i, Sc);
    // V^T of tile i + 1 while QK(i) runs (its K / V landed at the top of this step; its buffer was last read
    // by PV(i - 1), retired above (WS) or at the end of the last step); the next step's fence + barrier order it before PV(i + 1).
    if (next) convert(i + 1);
    wgmma_wait<0>(); if constexpr (FOLD && MODE == 9) reg_fence16(Sc); else reg_fence(Sc); reg_fence36(o);  // QK(i) and PV(i - 1)
    if (WS) { __syncwarp(); if (lane == 0) mbar_arrive(mb_empty + 8 * (i % NS)); }  // QK(i) has read stage i

    const int t0 = start + i * BN;
    if (t0 + BN > min(end, seq + 1)) {  // masked tile: split end or the causal block
#pragma unroll
      for (int j = 0; j < 8; ++j)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int key = t0 + 8 * j + 2 * t4 + e;
          if (!(key < end && key <= pos)) {
            if constexpr (FOLD && MODE == 9) { Sc[2 * j] = vx_hneg(Sc[2 * j], e); Sc[2 * j + 1] = vx_hneg(Sc[2 * j + 1], e); }
            else { Sc[4 * j + e] = -INFINITY; Sc[4 * j + 2 + e] = -INFINITY; }
          }
        }
    }
    if constexpr (FOLD) {
      // Lagged row max + linear-mantissa P (vx_y2h: f16-rounded FP32 score and scale; batch 16 vx_yhs: the f16-accumulated
      // score; one HFMA2 either way): code of P = 2^(s sc - (m sc - LB)),
      // b = 135 - (m sc - LB) on the f16 1/8 grid. m moves only when a code of the warp's rows would pass 126 (a score more than
      // about 8.75 - LB above m): those rows take the tile's max and O and the row sums are rescaled (after the pack).
      // No vote, no rescale: the a0 == a1 == 1 skip is part of it. A row with no valid key keeps
      // m = -1e30 (b finite, its -inf scores give code 0).
      uint32_t y[8], z[8];  // packed y of S n-tile j: row g (y) and row g + 8 (z)
      auto pack = [&]() {
        // e4m3 A fragments (k32): k-step kk, 16-key block 2kk + hi = S n-tiles j0 = 4kk + 2hi, j1 = j0 + 1; one PRMT per register.
#pragma unroll
        for (int kk = 0; kk < 2; ++kk)
#pragma unroll
          for (int hi = 0; hi < 2; ++hi) {
            const int j0 = 4 * kk + 2 * hi, j1 = j0 + 1;
            pa[kk][2 * hi] = __byte_perm(y[j0], y[j1], 0x6420);  // row g
            pa[kk][2 * hi + 1] = __byte_perm(z[j0], z[j1], 0x6420);  // row g + 8
          }
      };
      auto rescale = [&](float a0, float a1) {
#pragma unroll
        for (int n = 0; n < 8; ++n) { o[4 * n] *= a0; o[4 * n + 1] *= a0; o[4 * n + 2] *= a1; o[4 * n + 3] *= a1; }
        o[32] *= a0; o[33] *= a0; o[34] *= a1; o[35] *= a1;
      };
      const uint32_t sc2 = vx_h2dup_sf(sc);
      if constexpr (decltype(first)::value) {
        // tile 0: the exact tile max (FP32 scores; batch 16: the f16 scores, clamped to 65504), tested with the fp32 form of the
        // pack (y <= 143.5: f16 rounding margin below code 126)
        float tm0 = -INFINITY, tm1 = -INFINITY;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          if constexpr (MODE == 9) {
          tm0 = fmaxf(tm0, fminf(mp_h2maxf(__float_as_uint(Sc[2 * j])), 65504.f));
          tm1 = fmaxf(tm1, fminf(mp_h2maxf(__float_as_uint(Sc[2 * j + 1])), 65504.f));
          } else {
          tm0 = fmaxf(tm0, fmaxf(Sc[4 * j], Sc[4 * j + 1]));
          tm1 = fmaxf(tm1, fmaxf(Sc[4 * j + 2], Sc[4 * j + 3]));
          }
        }
        const bool rs = __any_sync(0xffffffffu, fmaf(tm0, sc, yb0) > 143.5f || fmaf(tm1, sc, yb1) > 143.5f);
        float a0 = 1.f, a1 = 1.f;
        if (rs) {
          float mx0 = fmaxf(m0, tm0), mx1 = fmaxf(m1, tm1);
          mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 1)); mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 2));
          mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 1)); mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 2));
          const float n0 = vx_grid8(mx0 * sc - LB), n1 = vx_grid8(mx1 * sc - LB);
          a0 = ex2((135.f - yb0) - n0); a1 = ex2((135.f - yb1) - n1);   // the grid offsets the P used, old over new
          m0 = mx0; m1 = mx1;
          yb0 = 135.f - n0; yb1 = 135.f - n1;
        }
        const uint32_t bb0 = vx_h2dup_sf(yb0), bb1 = vx_h2dup_sf(yb1);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          if constexpr (MODE == 9) { y[j] = vx_hmin(vx_yhs(Sc[2 * j], sc2, bb0), VX_CODE126); z[j] = vx_hmin(vx_yhs(Sc[2 * j + 1], sc2, bb1), VX_CODE126); }
          else { y[j] = vx_hmin(vx_y2h(Sc[4 * j], Sc[4 * j + 1], sc2, bb0), VX_CODE126); z[j] = vx_hmin(vx_y2h(Sc[4 * j + 2], Sc[4 * j + 3], sc2, bb1), VX_CODE126); }
        }
        pack();
        if (rs) rescale(a0, a1);  // after the pack (the scores are dead by then)
      } else {
        // later tiles: pack first, then test the packed values (each half in [128, inf] after the clamp: a half above 0x587E =
        // 143.75 = code 126 sets bit 15 of half + 0x2781, and the low half never carries)
        const uint32_t bb0 = vx_h2dup_sf(yb0), bb1 = vx_h2dup_sf(yb1);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          if constexpr (MODE == 9) { y[j] = vx_yhs(Sc[2 * j], sc2, bb0); z[j] = vx_yhs(Sc[2 * j + 1], sc2, bb1); }
          else { y[j] = vx_y2h(Sc[4 * j], Sc[4 * j + 1], sc2, bb0); z[j] = vx_y2h(Sc[4 * j + 2], Sc[4 * j + 3], sc2, bb1); }
        }
        uint32_t ov = vx_hmax(y[0], z[0]);
#pragma unroll
        for (int j = 1; j < 8; ++j) ov = vx_hmax(ov, vx_hmax(y[j], z[j]));
        if (__any_sync(0xffffffffu, ((ov + 0x27812781u) & 0x80008000u) != 0u)) {
          // each row's max y (4 lanes per row); d = min(0, 135 + LB - max y) moves the row max to 135 + LB (P = 2^LB, as the exact
          // move to the tile max does). y, d and yb are on the 1/8 grid, so y + d is exact in f16 and bb stays exact.
          uint32_t r0 = y[0], r1 = z[0];
#pragma unroll
          for (int j = 1; j < 8; ++j) { r0 = vx_hmax(r0, y[j]); r1 = vx_hmax(r1, z[j]); }
          float u0 = fminf(mp_h2maxf(r0), 65504.f), u1 = fminf(mp_h2maxf(r1), 65504.f);   // (an overflowed half is inf: d stays finite)
          u0 = fmaxf(u0, __shfl_xor_sync(0xffffffff, u0, 1)); u0 = fmaxf(u0, __shfl_xor_sync(0xffffffff, u0, 2));
          u1 = fmaxf(u1, __shfl_xor_sync(0xffffffff, u1, 1)); u1 = fmaxf(u1, __shfl_xor_sync(0xffffffff, u1, 2));
          const float d0 = fminf(0.f, 135.f + LB - u0), d1 = fminf(0.f, 135.f + LB - u1);
          yb0 += d0; yb1 += d1;
          const uint32_t e0 = mp_h2(d0), e1 = mp_h2(d1);
#pragma unroll
          for (int j = 0; j < 8; ++j) { y[j] = vx_hmin(vx_hmax(mp_hadd(y[j], e0), 0x58005800u), VX_CODE126); z[j] = vx_hmin(vx_hmax(mp_hadd(z[j], e1), 0x58005800u), VX_CODE126); }
          rescale(ex2(d0), ex2(d1));
        }
        pack();
      }
    } else {
    float mx0 = m0, mx1 = m1;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      mx0 = fmaxf(mx0, fmaxf(Sc[4 * j], Sc[4 * j + 1]));
      mx1 = fmaxf(mx1, fmaxf(Sc[4 * j + 2], Sc[4 * j + 3]));
    }
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 1)); mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 2));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 1)); mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 2));
    // (m - m_new) first: at the -1e30 floor an FMA would leave a huge residual.
    const float a0 = ex2((m0 - mx0) * sc), a1 = ex2((m1 - mx1) * sc);
    m0 = mx0; m1 = mx1;
    const float bs0 = mx0 * sc - 8.f, bs1 = mx1 * sc - 8.f;  // P x 2^8 (<= 256 < 448) in e4m3
    float pf[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float p0 = ex2(fmaf(Sc[4 * j], sc, -bs0)), p1 = ex2(fmaf(Sc[4 * j + 1], sc, -bs0));
      const float p2 = ex2(fmaf(Sc[4 * j + 2], sc, -bs1)), p3 = ex2(fmaf(Sc[4 * j + 3], sc, -bs1));
      pf[j][0] = p0; pf[j][1] = p1; pf[j][2] = p2; pf[j][3] = p3;
    }
    // e4m3 A fragments (k32): k-step kk, 16-key block 2kk + hi = S n-tiles j0 = 4kk + 2hi, j1 = j0 + 1.
#pragma unroll
    for (int kk = 0; kk < 2; ++kk)
#pragma unroll
      for (int hi = 0; hi < 2; ++hi) {
        const int j0 = 4 * kk + 2 * hi, j1 = j0 + 1;
#pragma unroll
        for (int r2 = 0; r2 < 2; ++r2) {  // 0: row g (p0, p1); 1: row g + 8 (p2, p3)
          uint16_t lo, hw;
          asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(lo) : "f"(pf[j0][2 * r2 + 1]), "f"(pf[j0][2 * r2]));
          asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(hw) : "f"(pf[j1][2 * r2 + 1]), "f"(pf[j1][2 * r2]));
          pa[kk][2 * hi + r2] = (uint32_t)lo | ((uint32_t)hw << 16);
        }
      }
#pragma unroll
    for (int n = 0; n < 8; ++n) { o[4 * n] *= a0; o[4 * n + 1] *= a0; o[4 * n + 2] *= a1; o[4 * n + 3] *= a1; }
    o[32] *= a0; o[33] *= a0; o[34] *= a1; o[35] *= a1;
    }
    const uint32_t vtl = vt_lo + (uint32_t)((i % NVH) * 2 * (H_TILE >> 4));  // V^T, 64 B swizzle (low-word add)
    const uint64_t vt = mkdesc(vtl, vt_hi);
    wgmma_fence();
    wgmma_m64n72k32_e4m3(o, o + 32, pa[0], vt);
    wgmma_m64n72k32_e4m3(o, o + 32, pa[1], mkdesc(vtl + 2, vt_hi));  // + 32 B: keys 32 .. 63
    wgmma_commit();
    if constexpr (!WS) {   // retire PV(i) here: the next QK must not run while PV(i)'s A registers (P) are still read
      wgmma_wait<0>();
      pin_a2(pa);
      reg_fence36(o);
    }
  };
  // Two steps per trip: ptxas miscompiles the rolled one-step loop.
  if constexpr (FOLD) {  // tile 0 sets the row offset exactly; later tiles test the lagged max on the packed values
    if (ntiles > 0) step(0, sa, std::true_type{});
    if (ntiles > 1) step(1, sa, std::false_type{});
    for (int i = 2; i < ntiles; i += 2) {
      step(i, sa, std::false_type{});
      if (i + 1 < ntiles) step(i + 1, sa, std::false_type{});
    }
  } else {
    for (int i = 0; i < ntiles; i += 2) {
      step(i, sa, std::true_type{});
      if (i + 1 < ntiles) step(i + 1, sa, std::true_type{});
    }
  }
  wgmma_wait<0>();   // the last PV (warp-specialised: still in flight)
  if constexpr (WS) pin_a2(pa_carried);
  reg_fence36(o);
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  l0 = o[32]; l1 = o[34];
  const float vs = vscale[0];
  const float r0 = l0 > 0.f ? __fdividef(vs, l0) : 0.f, r1 = l1 > 0.f ? __fdividef(vs, l1) : 0.f;  // l >= 2^LB: in __fdividef's range
  const int64_t row0 = (int64_t)(b * 8 + g) * hq + h * (hq / hkv) + 2 * w;
  const int64_t dst0 = row0 * nsplit + s;
  const int64_t dst1 = dst0 + nsplit;  // next q head
#pragma unroll
  for (int n = 0; n < 8; ++n) {
    *reinterpret_cast<float2*>(mid_o + dst0 * 64 + 8 * n + 2 * t4) = make_float2(o[4 * n] * r0, o[4 * n + 1] * r0);
    *reinterpret_cast<float2*>(mid_o + dst1 * 64 + 8 * n + 2 * t4) = make_float2(o[4 * n + 2] * r1, o[4 * n + 3] * r1);
  }
  if (t4 == 0) {
    // finite floor for a row with no P: the merge subtracts the row's max lse, and -inf - -inf would be NaN
    mid_lse[dst0] = l0 > 0.f ? (FOLD ? (135.f - yb0) + __log2f(l0) : m0 * sc + __log2f(l0) - LB) : -1e30f;
    mid_lse[dst1] = l1 > 0.f ? (FOLD ? (135.f - yb1) + __log2f(l1) : m1 * sc + __log2f(l1) - LB) : -1e30f;
    if (VF == VF_BATCH16 && (tail & 0x8000) && s == 0) {  // one word per row: every merge CTA reads its own, not one shared line
      const int64_t split_counts = (int64_t)gridDim.x * 8 * hq * nsplit;
      mid_lse[split_counts + row0] = (float)pieces;
      mid_lse[split_counts + row0 + 1] = (float)pieces;
    }
  }
}

// Kernel attributes (set once, at load) and the CTAs / SM of one instance.
template <int VF, int MODE, bool TL>
static int64_t instance_occupancy() {
  auto kern = vfull_kernel<VF, MODE, TL>;
  constexpr int SM = smem_bytes();
  cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SM);
  cudaFuncSetAttribute(kern, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  int n = 0;
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, kern, MODE >= 200 ? NT + 128 : NT, SM);
  return n;
}

template <int VF, int MODE, bool TL>
static int64_t instance_launch(int64_t q, int64_t kc, int64_t vc, int64_t pt, int64_t sl, int64_t cl, int64_t ks, int64_t vs, int64_t mo,
                               int64_t ml, double qk_scale, int64_t stride_pt, int64_t batch, int64_t hq, int64_t hkv,
                               int64_t nsplit, int64_t ps, int64_t stream) {
  auto kern = vfull_kernel<VF, MODE, TL>;
  constexpr int SM = smem_bytes();
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(batch, (ps >> 16) & 0x8000 ? ((ps >> 16) & 0x7fff) / batch : nsplit, hkv / 2);  // bit 0x8000: length plan, low bits = CTAs
  cfg.blockDim = dim3(MODE >= 200 ? NT + 128 : NT);  // NT, + 128 producer threads for the warp-specialised modes
  cfg.dynamicSmemBytes = SM;
  cfg.stream = (cudaStream_t)stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  return (int64_t)cudaLaunchKernelEx(&cfg, kern, (const uint8_t*)q, (const uint8_t*)kc, (const uint8_t*)vc, (const int*)pt,
                     (const int*)sl, (const int64_t*)cl, (const float*)ks, (const float*)vs, (float*)mo, (float*)ml, (float)qk_scale,
                     (int)stride_pt, (int)hq, (int)hkv, (int)nsplit, __builtin_ctz((unsigned)(ps & 0xffff)), (int)(ps >> 16));
}

// The instance of variant var (enum VfVar) in kernel variant VF: calls f(mode, tail_splits) with vfull_kernel's MODE_ and TL as
// integral constants and returns its result; -1 when VF has no such variant.
template <int VF, class F>
static int64_t with_instance(int64_t var, F f) {
  using std::false_type, std::true_type;
  using P = std::integral_constant<int, VM_PLAIN>;
  using QP = std::integral_constant<int, VM_QKPAIR>;
  if (var == VAR_PLAIN) return f(P{}, false_type{});
  if constexpr (VF == VF_GENERAL) {
    if (var == VAR_QKPAIR) return f(QP{}, false_type{});  // same pipeline, paired QK
    if (var == VAR_TAIL) return f(P{}, true_type{});  // tail splits
    if (var == VAR_TAIL_QKPAIR) return f(QP{}, true_type{});
  } else if constexpr (VF == VF_BATCH32) {
    if (var == VAR_WS) return f(std::integral_constant<int, VM_WS>{}, false_type{});  // warp-specialised
    if (var == VAR_WS_FOLD) return f(std::integral_constant<int, VM_WS_FOLD>{}, false_type{});  // prologue folded
  } else {
    if (var == VAR_QKPAIR) return f(QP{}, false_type{});  // same pipeline, paired QK
    if (var == VAR_WS_QKPAIR) return f(std::integral_constant<int, VM_WS_QKPAIR>{}, false_type{});  // warp-specialised, paired QK
    if (var == VAR_WS_QKPAIR_FOLD) return f(std::integral_constant<int, VM_WS_QKPAIR_FOLD>{}, false_type{});  // prologue folded
  }
  return -1;
}

// Raw pointers in, so this file needs no torch headers (compile time).
template <int VF>
int64_t vfull_occupancy(int64_t var) {
  return with_instance<VF>(var, [](auto mode, auto tail_splits) { return instance_occupancy<VF, decltype(mode)::value, decltype(tail_splits)::value>(); });
}
template <int VF>
int64_t vfull_launch(int64_t var, int64_t q, int64_t kc, int64_t vc, int64_t pt, int64_t sl, int64_t cl, int64_t ks, int64_t vs, int64_t mo,
                     int64_t ml, double qk_scale, int64_t stride_pt, int64_t batch, int64_t hq, int64_t hkv, int64_t nsplit,
                     int64_t ps, int64_t stream) {
  return with_instance<VF>(var, [&](auto mode, auto tail_splits) {
    return instance_launch<VF, decltype(mode)::value, decltype(tail_splits)::value>(q, kc, vc, pt, sl, cl, ks, vs, mo, ml, qk_scale,
                                                                                    stride_pt, batch, hq, hkv, nsplit, ps, stream);
  });
}
template decltype(vfull_occupancy<VF_GENERAL>) vfull_occupancy<VF_GENERAL>;
template decltype(vfull_occupancy<VF_BATCH32>) vfull_occupancy<VF_BATCH32>;
template decltype(vfull_occupancy<VF_BATCH16>) vfull_occupancy<VF_BATCH16>;
template decltype(vfull_launch<VF_GENERAL>) vfull_launch<VF_GENERAL>;
template decltype(vfull_launch<VF_BATCH32>) vfull_launch<VF_BATCH32>;
template decltype(vfull_launch<VF_BATCH16>) vfull_launch<VF_BATCH16>;
"""
VFULL_CPP_SRC = r"""
constexpr int VF_GENERAL = 0, VF_BATCH32 = 1, VF_BATCH16 = 2;  // VFULL_CUDA_SRC's kernel variants
template <int VF>
int64_t vfull_occupancy(int64_t var);
template <int VF>
int64_t vfull_launch(int64_t var, int64_t q, int64_t kc, int64_t vc, int64_t pt, int64_t sl, int64_t cl, int64_t ks, int64_t vs, int64_t mo,
                     int64_t ml, double qk_scale, int64_t stride_pt, int64_t batch, int64_t hq, int64_t hkv, int64_t nsplit,
                     int64_t ps, int64_t stream);
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("vfull_general", torch::wrap_pybind_function(vfull_launch<VF_GENERAL>), "vfull");
  m.def("vfull_batch16", torch::wrap_pybind_function(vfull_launch<VF_BATCH16>), "vfull");
  m.def("vfull_batch32", torch::wrap_pybind_function(vfull_launch<VF_BATCH32>), "vfull");
  m.def("vfull_general_occupancy", torch::wrap_pybind_function(vfull_occupancy<VF_GENERAL>), "CTAs / SM");
  m.def("vfull_batch16_occupancy", torch::wrap_pybind_function(vfull_occupancy<VF_BATCH16>), "CTAs / SM");
  m.def("vfull_batch32_occupancy", torch::wrap_pybind_function(vfull_occupancy<VF_BATCH32>), "CTAs / SM");
}
"""
VFULL_FLAGS = ['-O3', '-gencode=arch=compute_90a,code=sm_90a', '-ftz=true']


def _build(name, cpp, cuda, flags, **kw):
    """One load_inline module, named name + a hash of its sources and nvcc flags."""
    return load_inline(name=name + hashlib.sha1((cpp + cuda + "".join(flags)).encode()).hexdigest()[:12], cpp_sources=[cpp],
                       cuda_sources=[cuda], extra_cuda_cflags=list(flags), verbose=False, **kw)


_VFULL_MOD = _build("vfull_attn_", VFULL_CPP_SRC, VFULL_CUDA_SRC, VFULL_FLAGS, extra_cflags=["-O3"])  # the verify-full variants, one module
_vfull_general, _vfull_batch16, _vfull_batch32 = _VFULL_MOD.vfull_general, _VFULL_MOD.vfull_batch16, _VFULL_MOD.vfull_batch32


def _vfull_occupancy(entry, var):
    """CTAs / SM of verify-full variant var on entry ("general", "batch16", "batch32"); the first query sets the instance's kernel
    attributes."""
    return getattr(_VFULL_MOD, "vfull_" + entry + "_occupancy")(var)


_VFULL_GENERAL_CPS = max(1, _vfull_occupancy("general", VFULL_VAR_PLAIN))
for _v in (VFULL_VAR_QKPAIR, VFULL_VAR_TAIL, VFULL_VAR_TAIL_QKPAIR):
    _vfull_occupancy("general", _v)  # configure kernel attributes once at load
_VFULL_BATCH32_CPS = max(1, _vfull_occupancy("batch32", VFULL_VAR_PLAIN))
for _v in (VFULL_VAR_WS, VFULL_VAR_WS_FOLD):
    _vfull_occupancy("batch32", _v)
_VFULL_BATCH16_CPS = max(1, _vfull_occupancy("batch16", VFULL_VAR_PLAIN))
for _v in (VFULL_VAR_QKPAIR, VFULL_VAR_WS_QKPAIR, VFULL_VAR_WS_QKPAIR_FOLD):
    _vfull_occupancy("batch16", _v)


def _vfull_kernel_fn(data, route):
    """Verify full batches 2 to 64 on route (a verify-full ATTN_ROUTES row): the prologue (Triton, or folded into the
    verify-full kernel), the verify-full kernel and its merge."""
    cfg = data['config']
    batch, length = (cfg['batch'], cfg['q_len'])
    hq, hkv, d = (cfg['num_q_heads'], cfg['num_kv_heads'], cfg['head_dim'])
    tokens = batch * length
    qkv = data['qkv'].view(tokens, -1)
    device = qkv.device
    k_cache, v_cache = (data['k_cache'], data['v_cache'])
    rope = bool(cfg['rope_theta'])
    vf = route["vfull"]
    tail = vf["tail"].get(batch)  # (tail splits, pct) or None
    # prologue fold at the row's exact batch (the route already fixed q_len 8, window 0, head size 64, 8 q heads per KV head,
    # power-of-2 pages; the exact batches have no tail splits)
    if batch == vf["exact"]["batch"] and not rope:
        return _vfull_attention(data, qkv, qkv, vf, tail).view(batch, length, hq * d)  # no prologue node
    q = torch.empty((tokens, hq * d), dtype=FP8, device=device)
    n_rows = tokens * (hq + 2 * hkv)
    block_m, num_warps = _triton_config(n_rows)
    _qk_norm_kv_store_kernel[triton.cdiv(n_rows, block_m),](qkv, q, data['positions'] if rope else qkv,
        _inv_freq(cfg['rope_theta'], d, device) if rope else qkv, k_cache.view(-1, hkv * d),  # INV_FREQ (qkv: unused placeholder)
        v_cache.view(-1, hkv * d), data['cache_loc'], data['k_scale'], data['v_scale'], RMS_EPS, qkv.stride(0), n_rows,
        NUM_Q_HEADS=hq, NUM_KV_HEADS=hkv, D=d, BD=triton.next_power_of_2(d), BLOCK_M=block_m, HAS_ROPE=rope,
        num_warps=num_warps, launch_pdl=True, SCALES_BEFORE_WAIT=True, SKIP_UNIT_SCALE=True)
    return _vfull_attention(data, q, qkv, vf, tail).view(batch, length, hq * d)


# Attention-module launch forms: the rows of launch()'s FORMS table, same order. DEC / VER = q_len 1 / 8; REQ = per-request
# grid (splits x requests); ONE_TILE = one tile per split (the splits cover the window); B1 = one request; FLAT = all requests'
# keys end to end over the CTAs; COOP = finalize behind a grid barrier (launch() falls back to the row without it when the grid
# is not resident). Rows named by a shape are that shape's exact instance.
(ATTN_FORM_DEC_REQ, ATTN_FORM_DEC_REQ_COOP, ATTN_FORM_DEC_ONE_TILE, ATTN_FORM_DEC_ONE_TILE_COOP, ATTN_FORM_DEC_B1,
 ATTN_FORM_DEC_B1_COOP, ATTN_FORM_DEC_B1_ONE_TILE, ATTN_FORM_DEC_B1_ONE_TILE_COOP, ATTN_FORM_DEC_FLAT, ATTN_FORM_DEC_FLAT_EVICT_FIRST,
 ATTN_FORM_DEC_FULL_B16, ATTN_FORM_DEC_FULL_B32, ATTN_FORM_DEC_SLIDE_B1, ATTN_FORM_DEC_SLIDE_B16, ATTN_FORM_DEC_SLIDE_B32,
 ATTN_FORM_DEC_FULL_B1, ATTN_FORM_VER_REQ, ATTN_FORM_VER_REQ_COOP, ATTN_FORM_VER_ONE_TILE, ATTN_FORM_VER_ONE_TILE_COOP,
 ATTN_FORM_VER_B1, ATTN_FORM_VER_B1_COOP, ATTN_FORM_VER_B1_ONE_TILE, ATTN_FORM_VER_B1_ONE_TILE_COOP, ATTN_FORM_VER_FLAT,
 ATTN_FORM_VER_FLAT_COOP, ATTN_FORM_VER_TOKEN_SPLIT, ATTN_FORM_VER_SLIDE_B1, ATTN_FORM_VER_FULL_B1, ATTN_FORM_VER_SLIDE_B16,
 ATTN_FORM_VER_PRODUCER) = range(31)
# Per-request forms by (q_len, one request, one tile per split, cooperative finalize).
ATTN_REQUEST_FORMS = {
    (1, False, False, 0): ATTN_FORM_DEC_REQ, (1, False, False, 1): ATTN_FORM_DEC_REQ_COOP,
    (1, False, True, 0): ATTN_FORM_DEC_ONE_TILE, (1, False, True, 1): ATTN_FORM_DEC_ONE_TILE_COOP,
    (1, True, False, 0): ATTN_FORM_DEC_B1, (1, True, False, 1): ATTN_FORM_DEC_B1_COOP,
    (1, True, True, 0): ATTN_FORM_DEC_B1_ONE_TILE, (1, True, True, 1): ATTN_FORM_DEC_B1_ONE_TILE_COOP,
    (8, False, False, 0): ATTN_FORM_VER_REQ, (8, False, False, 1): ATTN_FORM_VER_REQ_COOP,
    (8, False, True, 0): ATTN_FORM_VER_ONE_TILE, (8, False, True, 1): ATTN_FORM_VER_ONE_TILE_COOP,
    (8, True, False, 0): ATTN_FORM_VER_B1, (8, True, False, 1): ATTN_FORM_VER_B1_COOP,
    (8, True, True, 0): ATTN_FORM_VER_B1_ONE_TILE, (8, True, True, 1): ATTN_FORM_VER_B1_ONE_TILE_COOP,
}


def _route(backend, exact=None, plans=None, evict_first=False, token_split=False, split_finalize=False, producer=False,
           vfull=None):
    """One ATTN_ROUTES row. "attn" rows: exact = (batch, window, form, n_splits, nc, coop): the route's exact shape, its launch
    form (ATTN_FORM_*) and plan; the same numbers as that form's EXACT_* row in ATTN_CUDA_SRC. plans: batch -> (n_splits, nc, coop) over the general plan (_attn_plan), any window. Options of the generic
    forms: evict_first (flat q_len 1: K / V copies with evict_first), token_split (one request, one tile per split: two token
    halves per split), split_finalize (8 splits per request at the plans' batches: finalize in a second grid) and producer
    (the producer-warpgroup instance); the last two at the exact window only.
    "vfull" rows: vfull = dict(batches: the batches the row takes; qkpair: those on the paired-QK variant, the rest plain;
    two_waves: those whose split count may take 4 CTAs / SM (VFULL_FILL_MAX); keys_per_split: keys per split before the split
    count grows; tail: batch -> (tail splits, pct), tail splits over the first pct % of the keys (no entry or (0, 0) = off;
    < 0: -1 = nsplit / 2, -2 = nsplit); exact: the exact-batch instance: batch, module entry and its CTAs / SM (cps), the
    warp-specialised variant ws and its prologue-fold variant fold (fold_bits: extra mode bits with it), apportioned
    (most splits one request takes in the length plan, 0 = none), split_row (second-wave key split) and merge (_gluon_merge))."""
    return dict(backend=backend, exact=exact, plans=plans or {}, evict_first=evict_first, token_split=token_split,
                split_finalize=split_finalize, producer=producer, vfull=vfull)


# Route table: (verify, sliding, batch tier) -> route; kernel_fn dispatches on its backend. "attn" = the attention module;
# "vfull" = the verify-full module. _attn_route looks a shape up; shapes with no row take their TRITON_ROUTES row.
ATTN_ROUTES = {
    (False, True, 1): _route("attn", exact=(1, 2048, ATTN_FORM_DEC_SLIDE_B1, 32, 1, 0)),
    (False, True, 16): _route("attn", exact=(16, 2048, ATTN_FORM_DEC_SLIDE_B16, 8, 1, 0), plans={16: (8, 1, 0)}),
    (False, True, 32): _route("attn", exact=(32, 2048, ATTN_FORM_DEC_SLIDE_B32, 8, 1, 0)),
    (False, False, 1): _route("attn", exact=(1, 0, ATTN_FORM_DEC_FULL_B1, 252, 8, 0), plans={1: (252, 8, 0)}),
    (False, False, 16): _route("attn", exact=(16, 0, ATTN_FORM_DEC_FULL_B16, 264, 1, 0), evict_first=True),
    (False, False, 32): _route("attn", exact=(32, 0, ATTN_FORM_DEC_FULL_B32, 264, 1, 0), evict_first=True),
    (True, True, 1): _route("attn", exact=(1, 2048, ATTN_FORM_VER_SLIDE_B1, 33, 1, 1), token_split=True),
    (True, True, 16): _route("attn", exact=(16, 2048, ATTN_FORM_VER_SLIDE_B16, 8, 1, 1),
                             plans={16: (8, 1, 1), 5: (8, 2, 1), 6: (8, 2, 1), 7: (8, 2, 1), 8: (8, 2, 1)}, split_finalize=True),
    (True, True, 32): _route("attn", exact=(32, 2048, ATTN_FORM_VER_PRODUCER, 4, 1, 1),
                             plans={32: (4, 1, 1), 2: (4, 1, 1), 3: (4, 1, 1), 4: (4, 1, 1)}, split_finalize=True, producer=True),
    (True, False, 1): _route("attn", exact=(1, 0, ATTN_FORM_VER_FULL_B1, 252, 8, 1)),
    # verify full 9-24 / 25-64 (2-8 when the attention module declines); exact batch 16 / 32: warp-specialised variants
    (True, False, 16): _route("vfull", vfull=dict(
        batches=range(2, 25), qkpair=range(6, 25), two_waves=(), keys_per_split=10000,
        tail=dict.fromkeys(range(14, 25), (-1, 6)) | {16: (0, 0), 17: (-1, 4), 19: (-2, 10)},
        exact=dict(batch=16, entry=_vfull_batch16, cps=_VFULL_BATCH16_CPS, ws=VFULL_VAR_WS_QKPAIR, fold=VFULL_VAR_WS_QKPAIR_FOLD,
                   fold_bits=1 << 46,  # TAIL_EARLY_TILE0
                   apportioned=64,  # CTAs dealt to requests by length, up to 64 per request (merge SP 32)
                   split_row=False, merge="triton"))),
    (True, False, 32): _route("vfull", vfull=dict(
        batches=range(25, 65), qkpair=(), two_waves=(*range(25, 41), *range(45, 65)), keys_per_split=27000,
        tail=dict.fromkeys(range(25, 65), (-1, 6)) | {25: (0, 0), 27: (0, 0), 31: (0, 0), 32: (0, 0), 35: (-1, 4),
                                                     38: (-1, 8), 41: (-2, 10), 49: (-2, 10), 53: (-2, 10), 64: (-2, 10)},
        exact=dict(batch=32, entry=_vfull_batch32, cps=_VFULL_BATCH32_CPS, ws=VFULL_VAR_WS, fold=VFULL_VAR_WS_FOLD,
                   fold_bits=1 << 46, apportioned=0, split_row=True, merge="gluon"))),
}


def _attn_route(cfg, attn=True):
    """The shape's route row: an ATTN_ROUTES row ("attn": the attention module, "vfull": the verify-full module) or else its
    TRITON_ROUTES row (the Triton split-KV kernels). attn=False: the attention module declined the call, skip its rows.
      - "attn" rows: 16 q heads, 2 KV heads, head size 64, page size 1, q_len 1 / 8, no RoPE or the sliding
        layers' theta; the row of (verify, sliding, batch tier), tier: full 2-8 -> 1, sliding 2-4 -> 32, 5-24 -> 16, 25-64 -> 32,
        else the batch (those routes' kernels take any batch, an exact-shape instance only its own); a tier other than the
        batch only at window 0 / 2048.
      - "vfull" rows: verify full, head size 64, 8 q heads per KV head, even KV heads, power-of-2 pages, in
        the row's batches."""
    b, verify = cfg["batch"], cfg["q_len"] > 1
    if (attn and cfg["num_q_heads"] == 16 and cfg["num_kv_heads"] == 2 and cfg["head_dim"] == 64
            and cfg["page_size"] == 1 and cfg["q_len"] in (1, 8) and cfg["rope_theta"] in (0, ROPE_THETA_SLIDING)):
        sliding = cfg["window"] > 0
        tier = 1 if 2 <= b <= 8 and not sliding else 32 if 2 <= b <= 4 or 25 <= b <= 64 else 16 if 5 <= b <= 24 else b
        route = ATTN_ROUTES.get((verify, sliding, tier))
        if route is not None and route["backend"] == "attn" and (tier == b or cfg["window"] in (0, 2048)):
            return route
    if (cfg["q_len"] == 8 and cfg["window"] == 0 and cfg["head_dim"] == 64
            and cfg["num_q_heads"] == 8 * cfg["num_kv_heads"] and cfg["num_kv_heads"] % 2 == 0
            and cfg["page_size"] & (cfg["page_size"] - 1) == 0):
        for route in ATTN_ROUTES.values():
            if route["backend"] == "vfull" and b in route["vfull"]["batches"]:
                return route
    return next(r for (v, s, last), r in TRITON_ROUTES.items() if (v, s) == (verify, bool(cfg["window"])) and b <= last)


# ---------------------------------------------------------------------------------------------------------------------
ATTN_HEAD_DIM = 64
ATTN_Q_HEADS = 16
ATTN_MAX_BATCH = 512
ATTN_MAX_SPLITS = 1024
ATTN_TILE_KEYS = 64
ATTN_INDEX_LIMIT = 1 << 31
ATTN_CACHE_BYTES_LIMIT = 1 << 32  # FP8 K / V caches: the kernels address them with 32-bit byte offsets
ATTN_WORKSPACE_MIN_ROWS = 1 << 15
LOG2E = 1.4426950408889634
ATTN_PLAN_HEADROOM_NUM = 21
ATTN_PLAN_HEADROOM_DEN = 22
ATTN_CUDA_SRC = PTX_HELPERS_SRC + r"""// attention module
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <type_traits>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda.h>
#include <stdint.h>

namespace {

__device__ __noinline__ void spin_fail() { __trap(); }   // (out of line: keeps the trap off the polling loop's code)
#define SPIN_T0 unsigned _spin_n = 0   /* an iteration count */
#define SPIN_CHECK do { if (++_spin_n > (1u << 24)) spin_fail(); } while (0)
// ws_cnt offsets. Synchronisation words only, zero at entry and exit of every call; nothing derived from inputs survives a call.
constexpr int WS_MERGE = 0;     // keys per request
constexpr int WS_COOP = 8192;   // cooperative barrier: splits arrived per slot
constexpr int WS_GRID = 30020;  // flat grid barrier: CTAs arrived
// attn_kernel's MODE template parameter: named bits. The value is part of each instance's symbol, and a bit marked
// 'separates' is tested only through the instance ids below (it gives an exact-field build its own instance).
constexpr int MODE_PLAIN = 1;              // bits 0-1, launch mode: 1 plain split-KV, 3 cooperative finalize, 0 p.coop at run time (flat)
constexpr int MODE_COOP = 3;
constexpr int MODE_ONE_TILE = 4;           // sliding window covered by the splits: every split holds at most one tile
constexpr int MODE_B1 = 8;                 // batch-1 build (EX 2 with this bit: one request); at q_len 1 the cooperative build is shared by all batches
constexpr int MODE_TOKEN_SPLIT = 16;       // q_len 8: two CTAs per split, 4 tokens each
constexpr int MODE_KV_EVICT_FIRST = 64;    // flat q_len 1: K / V copies with the L2 evict_first policy
constexpr int MODE_LAZY = 128;             // q_len 1 per-request: lazy offset, f16 P; at q_len 8 it separates instances 65675 / 327839
constexpr int MODE_B32 = 256;              // separates the batch 32 exact-field instances from batch 16
constexpr int MODE_EXACT_FLAT = 512;       // separates the exact-field flat instances from the run-time one
constexpr int MODE_NO_COOP = 8192;         // the cooperative-shaped build finalizes by the last-arriving split block, no grid barrier
constexpr int MODE_SPLIT_FIN = 65536;      // finalize in a second grid (attn_finalize_kernel)
constexpr int MODE_WS = 131072;            // set by attn_kernel for EX 4: per-request kernel with a producer warpgroup
constexpr int MODE_HEAD_SPLIT = 262144;    // q_len 8 token split: each CTA also takes one KV head (128 threads, one warpgroup, one CTA per SM)
// Instances of the 12 routes (verify sliding batch 32 is <8, false, MODE_COOP, 4>).
constexpr int I_DEC_SLIDE_B1 = MODE_LAZY | MODE_B1 | MODE_ONE_TILE | MODE_PLAIN;                    // 141
constexpr int I_DEC_SLIDE_B16 = MODE_LAZY | MODE_PLAIN;                                             // 129
constexpr int I_DEC_SLIDE_B32 = MODE_B32 | MODE_LAZY | MODE_PLAIN;                                  // 385
constexpr int I_FULL_B1 = MODE_LAZY | MODE_B1 | MODE_COOP;                                          // 139: the batch 1 full body
constexpr int I_VER_FULL_B1 = MODE_SPLIT_FIN | I_FULL_B1;                                           // 65675
constexpr int I_DEC_FULL_B1 = MODE_SPLIT_FIN | MODE_NO_COOP | I_FULL_B1;                            // 73867
constexpr int I_DEC_FULL_FLAT = MODE_KV_EVICT_FIRST;                                                // 64 (fields from Params)
constexpr int I_DEC_FULL_B16 = MODE_EXACT_FLAT | MODE_KV_EVICT_FIRST;                               // 576
constexpr int I_DEC_FULL_B32 = MODE_EXACT_FLAT | MODE_B32 | MODE_KV_EVICT_FIRST;                    // 832
constexpr int I_VER_TOKEN_SPLIT = MODE_TOKEN_SPLIT | MODE_B1 | MODE_ONE_TILE | MODE_COOP;           // 31
constexpr int I_VER_SLIDE_B1 = MODE_HEAD_SPLIT | MODE_SPLIT_FIN | MODE_LAZY | I_VER_TOKEN_SPLIT;    // 327839: finalize grid
constexpr int I_VER_SLIDE_B16 = MODE_SPLIT_FIN | MODE_COOP;                                         // 65539
// batch 1 full and verify sliding batch 1 / 16 (split finalize): the attention grid releases the finalize grid right after its own
// wait, and the finalize runs its body once with memory off before its wait (attn_finalize_kernel EARLY)
template <bool FLAT, int MODE>
constexpr bool fin_early() {
  return !FLAT && (MODE & MODE_SPLIT_FIN) != 0 &&
         ((MODE & (MODE_EXACT_FLAT - 1)) == I_FULL_B1 || MODE == I_VER_SLIDE_B1 || MODE == I_VER_SLIDE_B16);
}
#define WSP_NP 128
template <int L, bool F, bool W = F>   // W = warp-specialized (producer warpgroup); W && !F = the per-request kernel with producers
struct Cfg {
  static constexpr int NT = (L == 1) ? 128 : 256;   // consumer threads per CTA
  // flat kernel on sm_90: one extra producer warp issues every K/V copy (warp specialization), so the
  // consumers never stall in cp.async issue; the stages are handed over with mbarriers
  static constexpr bool WS = W;
  static constexpr int NP = WS ? ((W && !F) ? WSP_NP : 128) : 0;
  static constexpr int NTX = NT + NP;                     // threads per CTA
  static constexpr int MINB = (W && !F) ? 1 : 2;
  // setmaxnreg split of the CTA's registers (launch: 65536 / (MINB * NTX), rounded down to 8)
  static constexpr int BASEREGS = (65536 / (MINB * NTX)) / 8 * 8 > 255 ? 248 : (65536 / (MINB * NTX)) / 8 * 8;
  static constexpr int PREGS = (L == 1) ? 56 : 32;
  static constexpr int CREGS = ((BASEREGS * NTX - PREGS * NP) / (NT > 0 ? NT : 1)) / 8 * 8 > 248
                                   ? 248 : ((BASEREGS * NTX - PREGS * NP) / (NT > 0 ? NT : 1)) / 8 * 8;
  static constexpr int STAGES = F ? ((L == 1) ? 3 : 4) : 3;
  // producer passes: NP/8 rows each must tile the 64-row tile exactly (else rows go missing and the consumers wait
  // forever on the stage barrier)
  static_assert(!WS || (NP % 8 == 0 && NP >= 8 && 64 % (NP >= 8 ? NP / 8 : 1) == 0),
                "producer threads must cover a tile in whole passes");
};
constexpr int TILE = 64;
constexpr int STAGES = 4;
// Head layout of every routed shape (the Python route checks it): 16 query heads and 2 KV heads of 64 dims per GPU,
// page size 1 (a page-table entry is a cache row), FP8 caches below 4 GB (32-bit byte offsets).
constexpr int Hq = 16;
constexpr int Hkv = 2;
constexpr int ROWB = Hkv * 64;              // bytes per cache row and per tile row: 2 KV heads x 64
constexpr int STAGE_BYTES = TILE * ROWB;     // 8 KB per stage for K (same for V)
constexpr int IDX_SLOTS = 2 * STAGES;
constexpr int MAXB = 512;               // flat partition: requests per call
constexpr int MAXSEG = 64;              // flat partition: segments per CTA

struct Params {
  // by 64 B constant line (Params starts at c[0x0][0x210]): the first chain's scalars, the prologue's tensors, the exit's
  const int* seq_lens;
  const int* page_table;
  int max_pages, window, B, n_splits;
  unsigned ns_magic;    // ceil(2^32 / n_splits) (0: n_splits == 1)
  int nc, ld_qkv, rope;
  const __nv_bfloat16* qkv;
  const int64_t* cache_loc;
  uint8_t* k_cache;
  uint8_t* v_cache;
  const float* k_scale;
  const float* v_scale;
  const float* inv_freq;
  __nv_bfloat16* out;
  // Workspaces from import, synchronisation words and accumulators only: zero at entry and exit of every call; nothing derived
  // from inputs survives a call. ws_acc: BF16 partial-O rows (read through a bf16 view), ws_l: FP32 row sums (the last CTA resets them); ws_cnt: arrival counters at the
  // WS_* offsets (the last arriver resets them).
  float* ws_acc;
  float* ws_l;
  int* ws_cnt;
  int flat;
  float scale_log2;   // sm_scale * qk_scale_factor * log2(e)
  int coop;
};

__device__ __forceinline__ void cp_async16_pred(uint32_t dst, const void* src, int src_bytes, bool pred) {
  // predicated copy (no branch): pred = 0 issues nothing, src_bytes = 0 zero-fills
  asm volatile("{\n .reg .pred q;\n setp.ne.b32 q, %3, 0;\n @q cp.async.cg.shared.global [%0], [%1], 16, %2;\n}\n"
               ::"r"(dst), "l"(src), "r"(src_bytes), "r"((int)pred));
}

// ---- sm_90 TMA row loads tracked by one mbarrier per pipeline stage ----
__device__ __forceinline__ void mbar_fence_init() {
  asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* bar, int bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
}
// plain bulk copy global -> shared (16-byte aligned, multiple of 16 bytes), completion on an mbarrier
__device__ __forceinline__ void bulk_load(void* dst, const void* src, int bytes, uint64_t* bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
               ::"r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ uint64_t evict_first_policy() {
  uint64_t p; asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p;
}
__device__ __forceinline__ void cp_async16_ef(uint32_t dst, const void* src, uint64_t pol) {
  asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, 16, %2;\n" ::"r"(dst), "l"(src), "l"(pol));
}
// 16 zero bytes into shared memory through the same cp.async path (no global read)
__device__ __forceinline__ void cp_async16_zero(uint32_t dst, const void* any_src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;\n" ::"r"(dst), "l"(any_src));
}
// barrier over one warpgroup (named barriers 3 and 4)
__device__ __forceinline__ void wgsync(int wg) {
  asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
}
// full-CTA barrier reached from different PCs by the producer and consumer role copies (barrier.sync without .aligned)
__device__ __forceinline__ void role_split_sync() {
  asm volatile("barrier.sync 0;\n" ::: "memory");
}
template <bool WS, int NT>
__device__ __forceinline__ void csync() {
  if constexpr (WS) asm volatile("bar.sync 1, %0;\n" ::"n"(NT) : "memory");
  else __syncthreads();
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
  return d;
}
// two e4m3 (HIGH 16 bits of x) -> f16x2: ptxas folds the half select into F2FP's operand (.H1), no SHF
__device__ __forceinline__ uint32_t cvt2h(uint32_t x) {
  uint32_t d;
  asm("{\n\t.reg .b16 t;\n\tmov.b32 {_, t}, %1;\n\tcvt.rn.f16x2.e4m3x2 %0, t;\n\t}" : "=r"(d) : "r"(x));
  return d;
}
// two e4m3 (low 16 bits of x) -> f16x2 (low byte -> low half)
__device__ __forceinline__ uint32_t cvt2(uint32_t x) {
  uint32_t d;
  asm("{\n\t.reg .b16 t;\n\tmov.b32 {t, _}, %1;\n\tcvt.rn.f16x2.e4m3x2 %0, t;\n\t}" : "=r"(d) : "r"(x));
  return d;
}
__device__ __forceinline__ uint32_t pack_h2(float lo, float hi) {
  __half2 h = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&h);
}
// packed f16 pair; a value past the f16 range becomes the largest finite f16 of its sign
__device__ __forceinline__ uint32_t pack_h2_satfinite(float lo, float hi) {
  uint32_t r; asm("cvt.rn.satfinite.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo)); return r;
}
__device__ __forceinline__ void mma_f16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                        uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}


__device__ __forceinline__ uint4 lds128(const uint8_t* p) { return *reinterpret_cast<const uint4*>(p); }
__device__ __forceinline__ uint2 lds64(const uint8_t* p) { return *reinterpret_cast<const uint2*>(p); }

// V B-fragments for 16 keys starting at kb (rows kb+2tig, +1, +8, +9), head hk, dims 8g..8g+7.
__device__ __forceinline__ void load_v_frags(const uint8_t* V, int kb, int hk, int g, int tig, uint32_t* b0,
                                             uint32_t* b1) {
  const int ch = hk * 4 + (g >> 1), off = (g & 1) * 8;
  const int k0 = kb + 2 * tig, k1 = k0 + 1;
  const uint2 v0 = lds64(V + k0 * ROWB + ((ch ^ (k0 & 7)) << 4) + off);
  const uint2 v1 = lds64(V + k1 * ROWB + ((ch ^ (k1 & 7)) << 4) + off);
  const uint2 v2 = lds64(V + (k0 + 8) * ROWB + ((ch ^ ((k0 + 8) & 7)) << 4) + off);
  const uint2 v3 = lds64(V + (k1 + 8) * ROWB + ((ch ^ ((k1 + 8) & 7)) << 4) + off);
  uint32_t x;
  x = prmt(v0.x, v1.x, 0x5140); b0[0] = cvt2(x); b0[1] = cvt2h(x);
  x = prmt(v0.x, v1.x, 0x7362); b0[2] = cvt2(x); b0[3] = cvt2h(x);
  x = prmt(v0.y, v1.y, 0x5140); b0[4] = cvt2(x); b0[5] = cvt2h(x);
  x = prmt(v0.y, v1.y, 0x7362); b0[6] = cvt2(x); b0[7] = cvt2h(x);
  x = prmt(v2.x, v3.x, 0x5140); b1[0] = cvt2(x); b1[1] = cvt2h(x);
  x = prmt(v2.x, v3.x, 0x7362); b1[2] = cvt2(x); b1[3] = cvt2h(x);
  x = prmt(v2.y, v3.y, 0x5140); b1[4] = cvt2(x); b1[5] = cvt2h(x);
  x = prmt(v2.y, v3.y, 0x7362); b1[6] = cvt2(x); b1[7] = cvt2h(x);
}

// Barrier of n arrivals on a counter at zero: each arrival is one acq_rel atom.inc that wraps to zero on the n-th, so the last arriver's
// reset is its arrival. A waiter's own arrival made the counter nonzero, so reading zero means all have arrived; the next launch
// starts after this grid has exited. True for the last arriver.
__device__ __forceinline__ bool cnt_arrive(int* c, int n) {
  uint32_t old;
  asm volatile("atom.acq_rel.gpu.global.inc.u32 %0, [%1], %2;\n" : "=r"(old) : "l"(c), "r"((uint32_t)(n - 1)) : "memory");
  return (int)old == n - 1;
}
__device__ __forceinline__ void cnt_wait_zero(const int* c) {
  int v;
  SPIN_T0;
  for (;;) {
    asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(c) : "memory");
    if (v == 0) break;
    SPIN_CHECK;
    __nanosleep(64);
  }
}
__device__ __forceinline__ void red_f32(float* a, float x) {
  asm volatile("red.global.add.f32 [%0], %1;" ::"l"(a), "f"(x) : "memory");
}
__device__ __forceinline__ void red_v2_bf16(void* a, const uint32_t x, const uint32_t y) {
  asm volatile("red.global.add.noftz.v2.bf16x2 [%0], {%1, %2};" ::"l"(a), "r"(x), "r"(y) : "memory");
}
//  16-byte red of 8 bf16 values (4 x bf16x2), rounded to bf16 at every add
__device__ __forceinline__ void red_v4_bf16(void* a, const uint4 v) {
  asm volatile("red.global.add.noftz.v4.bf16x2 [%0], {%1, %2, %3, %4};" ::"l"(a), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}


__device__ __forceinline__ void ldsm_x4_t(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
// four 8x8 b16 matrices from registers to shared memory (each lane gives one row address: lanes 8m..8m+7 the
// rows of matrix m; thread t holds row t/4, bytes 4(t%4)..4(t%4)+3 of each matrix)
__device__ __forceinline__ void stsm_x4(uint32_t addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n" ::"r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3)
               : "memory");
}


// ---- sm_90 warpgroup MMA helpers (fence / commit / wait, desc_sw64, m64n72k32 in PTX_HELPERS_SRC) ----
__device__ __forceinline__ void reg_fence(float& r) { asm volatile("" : "+f"(r)::"memory"); }
// D[64x64] (+)= A[64x32] (e4m3, shared memory descriptor) * B[64x32]^T (e4m3, shared memory descriptor)
__device__ __forceinline__ void wgmma_m64n64k32_e4m3_ss(float* d, uint64_t da, uint64_t db, int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
      "%32, %33, p, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "l"(da), "l"(db), "r"(scale_d));
}
// D[64x64] (+)= A * B^T as above, f16 accumulation: register 2 nt + hf holds scores (row g + 8 hf, keys 8 nt + 2 tig, +1)
// as a half pair (V1FH)
__device__ __forceinline__ void wgmma_m64n64k32_e4m3_ss_h(uint32_t* d, uint64_t da, uint64_t db, int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %18, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, "
      "%16, %17, p, 1, 1;\n}\n"
      : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]),
        "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15])
      : "l"(da), "l"(db), "r"(scale_d));
}
// vx_y2h on a score pair already in f16: y = max(fma(s, a2, b2), 128), codes of s (byte 0) and s' (byte 2)
__device__ __forceinline__ uint32_t vx_yh(uint32_t sp, uint32_t a2, uint32_t b2) {
  uint32_t r; asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(sp), "r"(a2), "r"(b2)); return vx_hmax(r, 0x58005800u);
}
// the last PV split by N, dims 0-31 | dims 32-63 + the 8 ones
// columns (row sum), so the first half's workspace reds issue while the second half's wgmma runs
__device__ __forceinline__ void wgmma_m64n32k32_e4m3(float* d, const uint32_t* a, uint64_t desc) {
  asm volatile(
      "{\n"
      "wgmma.mma_async.sync.aligned.m64n32k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, "
      "{%16, %17, %18, %19}, %20, 1, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
__device__ __forceinline__ void wgmma_m64n40k32_e4m3(float* d, float* e, const uint32_t* a, uint64_t desc) {
  asm volatile(
      "{\n"
      "wgmma.mma_async.sync.aligned.m64n40k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19}, "
      "{%20, %21, %22, %23}, %24, 1, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(e[0]), "+f"(e[1]), "+f"(e[2]), "+f"(e[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
// floor(x / d) for 0 <= x < 2^24 and 1 <= d < 2^24 through the float reciprocal (one correction step):
// shorter than an integer division, which matters in once-per-launch (cold) code
__device__ __forceinline__ int fdiv_i(int x, int d) {
  // approximate reciprocal (MUFU.RCP, no IEEE slow-path call: the correction below absorbs its error)
  const float rd = __fdividef(1.f, __int2float_rn(d));
  int q = __float2int_rz(__int2float_rn(x) * rd);
  const int r = x - q * d;
  q += (r >= d) - (r < 0);
  return q;
}
// sigmoid for the output gate: 0.5 + 0.5 tanh(x / 2) with the hardware tanh
__device__ __forceinline__ float sigm(float x) {
  float t;
  asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x));
  return fmaf(0.5f, t, 0.5f);
}
__device__ __forceinline__ int copy_of(int x, int n) {
  if (n == 1) return 0;
  return x - fdiv_i(x, n) * n;
}
// Programmatic dependent launch (sm_90): wait for the preceding grid (the one writing qkv) before the first qkv read;
// let the next grid start its own prologue once the main loop is done. Both are no-ops for a plain launch.
__device__ __forceinline__ void pdl_wait() {
  asm volatile("griddepcontrol.wait;" ::: "memory");
}
__device__ __forceinline__ void pdl_launch_dependents() {
  // called after the tile loop: the dependent grid launches once every CTA has passed it or exited
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}
typedef int ix_t;
__device__ __forceinline__ const uint8_t* cache_row(const uint8_t* base, int64_t row, int col_bytes) {
  return base + ((uint32_t)row * ROWB + (uint32_t)col_bytes);
}
// `for (e = tid; e < N; e += NTH)` with a compile-time trip count: fully unrolled, the tail predicated (the
// once-executed prologue loops otherwise keep branches)
template <int N, int NTH, class F>
__device__ __forceinline__ void tfor(int tid, F&& f) {
#pragma unroll
  for (int e0 = 0; e0 < N; e0 += NTH) {
    const int e = e0 + tid;
    if ((N % NTH) == 0 || e < N) f(e);
  }
}
// four f16 (two f16x2 words, low first) -> four e4m3 bytes (low byte first)
__device__ __forceinline__ uint32_t pack_e4m3x4(uint32_t h01, uint32_t h23) {
  __half2_raw a, b;
  a.x = (unsigned short)(h01 & 0xffffu); a.y = (unsigned short)(h01 >> 16);
  b.x = (unsigned short)(h23 & 0xffffu); b.y = (unsigned short)(h23 >> 16);
  const uint32_t lo = __nv_cvt_halfraw2_to_fp8x2(a, __NV_SATFINITE, __NV_E4M3);
  const uint32_t hi = __nv_cvt_halfraw2_to_fp8x2(b, __NV_SATFINITE, __NV_E4M3);
  return (lo & 0xffffu) | (hi << 16);
}


__device__ __forceinline__ float quad_max(float v) {
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
  return v;
}
__device__ __forceinline__ float quad_sum(float v) {
  v += __shfl_xor_sync(0xffffffffu, v, 1);
  v += __shfl_xor_sync(0xffffffffu, v, 2);
  return v;
}
__device__ __forceinline__ float oct_sum(float v) {
  v += __shfl_xor_sync(0xffffffffu, v, 1);
  v += __shfl_xor_sync(0xffffffffu, v, 2);
  v += __shfl_xor_sync(0xffffffffu, v, 4);
  return v;
}
// The finalize's tail for one (row, 8-dim part): RMS norm over the row's 64 dims (8 lanes; ss = this lane's sum of y^2)
// and the sigmoid gate (graw: this part's 8 BF16 gate values), returned as 8 packed BF16 outputs.
__device__ __forceinline__ uint4 norm_gate_bf16(const float (&y)[8], float ss, const uint4& graw) {
  ss = oct_sum(ss);
  const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
  const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw);
  uint4 ov;
  uint32_t* ow = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
  for (int e = 0; e < 4; ++e) {
    const float2 gt = __bfloat1622float2(g2[e]);
    const float s0 = sigm(gt.x), s1 = sigm(gt.y);
    __nv_bfloat162 r2 = __floats2bfloat162_rn(y[2 * e] * rn * s0, y[2 * e + 1] * rn * s1);
    ow[e] = *reinterpret_cast<uint32_t*>(&r2);
  }
  return ov;
}
// The finalize for one (row, 8-dim part): y (the summed partial O) scaled by vscale / lsum (0 for a row with no keys), then
// norm_gate_bf16.
__device__ __forceinline__ uint4 finalize_row(float (&y)[8], float lsum, float vscale, const uint4& graw) {
  const float inv = lsum > 0.f ? __fdividef(vscale, lsum) : 0.f;
  float ss = 0.f;
#pragma unroll
  for (int e = 0; e < 8; ++e) { y[e] = y[e] * inv; ss += y[e] * y[e]; }
  return norm_gate_bf16(y, ss, graw);
}

template <int L, bool F, bool W = F>   // W selects the producer form's ring depth
struct Smem {
  uint8_t k[Cfg<L, F, W>::STAGES * STAGE_BYTES];
  uint8_t v[Cfg<L, F, W>::STAGES * STAGE_BYTES];
  uint64_t pbar[4];   // producer mode: page-index slots landed (TMA)
  alignas(128) int pidx[4][80];   // producer mode: page indices of upcoming tiles (16-byte aligned window)
  uint64_t full[8];   // producer mode: stage landed (32 producer lanes arrive as their copies complete)
  uint64_t empty[8];  // producer mode: stage consumed (one arrival per consumer warp)
  int idx[2 * Cfg<L, F, W>::STAGES * TILE];
  // raw q rows of the block (bf16, prologue only) | L==8: the current tile's K and V in f16 (2 x 2 x 64 x 64)
  // L == 8: q staging (producer mode) before the loop, then the per-tile f16 V copy -- or, FP8 PV, per tile
  // (double buffer) and KV head, V^T as 72 rows (64 dims + 8 rows of ones for the row sums) x 64 keys (permuted to
  // the P register order), K-major with 64B swizzle: 4 x 4608 bytes
  alignas(1024) uint8_t kvq[(L == 1) ? L * 16 * 64 * 2 : 18432];
  // L == 8 with FP8 PV and the block's e4m3 queries per KV head (64 rows x 64 dims, K-major, 64B swizzle)
  alignas(1024) uint8_t q8s[(L == 8) ? 8192 : 16];
  __device__ __forceinline__ __nv_bfloat16* qst() { return reinterpret_cast<__nv_bfloat16*>(kvq); }
  __nv_bfloat16 kvst[L * 4 * 64];   // raw k (2 heads) then v (2 heads) rows per token
  uint8_t kn[L * ROWB];        // new keys of the block, [j][2 heads x 64] e4m3
  uint8_t vn[L * ROWB];
  float cs[L * 32];
  float sn[L * 32];
  float ifreq[32];          // RoPE inverse frequencies (staged with cp.async)
  float scl[4];             // k_scale, v_scale
  long long cloc[L];        // cache rows of the block's tokens
  int flag;
  alignas(8) int cum[F ? MAXB + 1 : 1];
  int seg[F ? MAXSEG : 1][3];
  int nseg;
  int fcs, fce;             // this CTA's key range (warp 0 -> everyone)
};


// Workspace copy `slot` (= request x copies + copy) of one (token j, head hh, 8-dim part): its partial O and row sum
// (L2 loads), added into y / lsum, and the slot zeroed for the next call. PRED: the loads and stores are predicated on act
// (zeros when off) instead of branched around, so act = false runs the same instructions without touching memory.
template <int L, bool PRED = false>
__device__ __forceinline__ void ws_load(const Params& p, const int slot, const int j, const int hh, const int part,
                                        float4& xa, float4& xb, float& lc, const bool act = true) {
  //  the workspace copies are bf16 rows of 64 values; 16 bytes = this part's 8 dims
  const __nv_bfloat16* acc = reinterpret_cast<const __nv_bfloat16*>(p.ws_acc) + ((ix_t)(slot * L + j) * 16 + hh) * 64 + part * 8;
  uint4 xr;
  if constexpr (PRED) {
    xr = make_uint4(0, 0, 0, 0);
    lc = 0.f;
    asm volatile("{.reg .pred q; setp.ne.b32 q, %6, 0; @q ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%5]; @q ld.global.cg.f32 %4, [%7];}"
                 : "+r"(xr.x), "+r"(xr.y), "+r"(xr.z), "+r"(xr.w), "+f"(lc)
                 : "l"(acc), "r"((int)act), "l"(p.ws_l + (slot * L + j) * 16 + hh));
  } else {
    xr = __ldcg(reinterpret_cast<const uint4*>(acc));
  }
  const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xr);
  const float2 f0 = __bfloat1622float2(x2[0]), f1 = __bfloat1622float2(x2[1]), f2 = __bfloat1622float2(x2[2]), f3 = __bfloat1622float2(x2[3]);
  xa = make_float4(f0.x, f0.y, f1.x, f1.y);
  xb = make_float4(f2.x, f2.y, f3.x, f3.y);
  if constexpr (!PRED) lc = __ldcg(p.ws_l + (slot * L + j) * 16 + hh);
}
template <int L, bool PRED = false>
__device__ __forceinline__ void ws_zero(const Params& p, const int slot, const int j, const int hh, const int part,
                                        const bool act = true) {
  __nv_bfloat16* acc = reinterpret_cast<__nv_bfloat16*>(p.ws_acc) + ((ix_t)(slot * L + j) * 16 + hh) * 64 + part * 8;
  if constexpr (PRED) {
    asm volatile("{.reg .pred q, z; setp.ne.b32 q, %2, 0; setp.eq.and.b32 z, %3, 0, q; @q st.global.v4.u32 [%0], {0, 0, 0, 0};"
                 " @z st.global.f32 [%1], 0f00000000;}" :: "l"(acc), "l"(p.ws_l + (slot * L + j) * 16 + hh), "r"((int)act), "r"(part));
  } else {
    *reinterpret_cast<uint4*>(acc) = make_uint4(0, 0, 0, 0);
    if (part == 0) p.ws_l[(slot * L + j) * 16 + hh] = 0.f;
  }
}
template <int L, bool PRED = false>
__device__ __forceinline__ void ws_add_zero(const Params& p, const int slot, const int j, const int hh, const int part,
                                            const float4& xa, const float4& xb, const float lc, float (&y)[8], float& lsum,
                                            const bool act = true) {
  y[0] += xa.x; y[1] += xa.y; y[2] += xa.z; y[3] += xa.w;
  y[4] += xb.x; y[5] += xb.y; y[6] += xb.z; y[7] += xb.w;
  lsum += lc;
  ws_zero<L, PRED>(p, slot, j, hh, part, act);
}
// Sum the nc workspace copies of one (row, 8-dim part) of request b, token j, head hh, and zero them. Copies in
// groups of 4 (loads of a group in flight together): one compact loop body, since this runs once per launch from a
// cold instruction cache. PRED: act predicates the memory operations only (see ws_load).
template <int L, bool PRED = false>
__device__ __forceinline__ void sum_copies(const Params& p, const int b, const int j, const int hh, const int part,
                                           const bool act, float (&y)[8], float& lsum) {
  if (p.nc == 1) {   // one copy (the common case): no copy loop, no per-copy branches
    if (PRED || act) {
      float4 xa, xb;
      float lc;
      ws_load<L, PRED>(p, b, j, hh, part, xa, xb, lc, act);
      ws_add_zero<L, PRED>(p, b, j, hh, part, xa, xb, lc, y, lsum, act);
    }
    return;
  }
  if (p.nc == 8) {   // eight copies (the one-request q_len 8 plan): every copy's loads in one round trip
    if (PRED || act) {
      float4 xa[8], xb[8];
      float lc[8];
#pragma unroll
      for (int c = 0; c < 8; ++c) ws_load<L, PRED>(p, b * 8 + c, j, hh, part, xa[c], xb[c], lc[c], act);
#pragma unroll
      for (int c = 0; c < 8; ++c) ws_add_zero<L, PRED>(p, b * 8 + c, j, hh, part, xa[c], xb[c], lc[c], y, lsum, act);
    }
    return;
  }
#pragma unroll 1
  for (int c0 = 0; c0 < p.nc; c0 += 4) {
    float4 xa[4], xb[4];
    float lc[4];
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int c = c0 + u;
      xa[u] = make_float4(0.f, 0.f, 0.f, 0.f);
      xb[u] = make_float4(0.f, 0.f, 0.f, 0.f);
      lc[u] = 0.f;
      if ((PRED || act) && c < p.nc) ws_load<L, PRED>(p, b * p.nc + c, j, hh, part, xa[u], xb[u], lc[u], act);
    }
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int c = c0 + u;
      if ((PRED || act) && c < p.nc) ws_add_zero<L, PRED>(p, b * p.nc + c, j, hh, part, xa[u], xb[u], lc[u], y, lsum, act);
    }
  }
}

// Last-CTA finalize of a request with one workspace copy: sum, normalize, rmsnorm * sigmoid(gate), store,
// reset the workspace.
template <int L, int NT>
__device__ __forceinline__ void finalize_one_copy(const Params& p, const int b, const float vscale) {
  const int tid = threadIdx.x;
  constexpr int PASSES = L * 16 / (NT / 8);
  constexpr int GP = PASSES >= 2 ? 2 : 1;
  const int part = tid & 7;
#pragma unroll 1
  for (int p0 = 0; p0 < PASSES; p0 += GP) {
    float4 xa[GP], xb[GP];
    float lc[GP];
    uint4 graw[GP];
#pragma unroll
    for (int u = 0; u < GP; ++u) {
      const int rr = (p0 + u) * (NT / 8) + (tid >> 3);
      const int j = rr >> 4, hh = rr & 15;
      ws_load<L>(p, b, j, hh, part, xa[u], xb[u], lc[u]);
      graw[u] = *reinterpret_cast<const uint4*>(p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (Hq + 2 * Hkv) * 64 + hh * 64 + part * 8);
    }
#pragma unroll
    for (int u = 0; u < GP; ++u) {
      const int rr = (p0 + u) * (NT / 8) + (tid >> 3);
      const int j = rr >> 4, hh = rr & 15;
      ws_zero<L>(p, b, j, hh, part);
      // finalize_row's arithmetic with the scale folded into y's initialiser (finalize_row here reorders two register moves)
      const float inv = lc[u] > 0.f ? __fdividef(vscale, lc[u]) : 0.f;
      float y[8] = {xa[u].x * inv, xa[u].y * inv, xa[u].z * inv, xa[u].w * inv,
                    xb[u].x * inv, xb[u].y * inv, xb[u].z * inv, xb[u].w * inv};
      float ss = 0.f;
#pragma unroll
      for (int e = 0; e < 8; ++e) ss += y[e] * y[e];
      const uint4 ov = norm_gate_bf16(y, ss, graw[u]);
      *reinterpret_cast<uint4*>(p.out + (ix_t)(b * L + j) * (Hq * 64) + hh * 64 + part * 8) = ov;
    }
  }
}

// The step's own K / V rows (staged in S.kn / S.vn) that fall in tile i, copied into its stage st over the CTA's
// threads; true when the tile has any.
template <int L, int NT, class SM>
__device__ __forceinline__ bool copy_new_rows(SM& S, int i, int st, int start, int seq, int end, int tid) {
  const int t0 = start + i * TILE;
  const int lo = max(t0, seq), hi = min(t0 + TILE, end);
  if (lo < hi) {
    for (int e = tid; e < (hi - lo) * 8; e += NT) {
      const int pos = lo + (e >> 3), c = e & 7, r = pos - t0;
      const int sw = ((c ^ (r & 7)) << 4);
      *reinterpret_cast<uint4*>(S.k + st * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.kn + (pos - seq) * ROWB + c * 16);
      *reinterpret_cast<uint4*>(S.v + st * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + c * 16);
    }
    if (L == 8) fence_proxy_async();
  }
  return lo < hi;
}
template <int L, int NT, class SM>
__device__ __noinline__ bool ws_patch_ni(SM* Sp, int i, int st, int start, int seq, int end, int tid) {
  return copy_new_rows<L, NT>(*Sp, i, st, start, seq, end, tid);
}

// One segment [start, end) of request b of the request's key positions: prologue (q staging, QK norm, RoPE, the
// step's own K / V rows), the tile loop (ROLE 1 producer copies; ROLE 0 / 2 consumers: QK, softmax, PV), then the
// merge into the workspace and, where this CTA finishes the row, the finalize. Returns early for split-finalize builds.
template <int L, bool FLAT, int ROLE, int MODE = 0>
__device__ __forceinline__ bool segment(const Params& p, Smem<L, FLAT, FLAT || ((MODE & MODE_WS) != 0)>& S, const int b_, const bool first,
                                        const int start_, const int end_, const int seq_, const int n_keys_,
                                        const int copy_, const int chunk_,
                                        const bool skip_init_ = false, const int seq_real_ = -1) {
  // per-segment values as lane-0 broadcasts: provably warp-uniform, so ptxas keeps the address math
  // derived from them in uniform registers (they come from shared memory or per-CTA math, uniform but unproven)
#define UNI(x) __shfl_sync(0xffffffffu, (x), 0)
  const int b = UNI(b_), start = UNI(start_), end = UNI(end_), seq = UNI(seq_);
  const int n_keys = UNI(n_keys_), copy = UNI(copy_), chunk = UNI(chunk_);
#undef UNI
  // MODE (bits above namespace scope): the per-request (non-flat) kernel is built once per launch mode, so each build carries
  // only its own epilogue (once-per-launch code runs from a cold instruction cache)
  constexpr bool ONE = !FLAT && (MODE & MODE_ONE_TILE) != 0;
  constexpr bool CAP_SPLITS = !FLAT && (MODE & (MODE_EXACT_FLAT - 1)) == I_FULL_B1;   // batch 1 full: splits over the capacity
  constexpr bool KV_EVICT_FIRST = FLAT && L == 1 && (MODE & MODE_KV_EVICT_FIRST) != 0;
  constexpr bool MMA_F16_SCORES = !FLAT && L == 1 && !ONE && (MODE & MODE_LAZY) != 0;   // L = 1 instances on the mma_f16 path
  const bool M_COOP = (MODE & MODE_NO_COOP) ? false : ((MODE & MODE_COOP) == 0 ? p.coop != 0 : (MODE & MODE_COOP) == MODE_COOP);
  constexpr bool PRODUCER_WG = FLAT || ((MODE & MODE_WS) != 0);
  constexpr bool HEAD_SPLIT = !FLAT && L == 8 && (MODE & MODE_HEAD_SPLIT) != 0;
  const int head_block = HEAD_SPLIT ? (int)(blockIdx.x & 1u) : 0;   // head split: this CTA's KV head
  constexpr int NT = HEAD_SPLIT ? 128 : Cfg<L, FLAT, PRODUCER_WG>::NT;
  constexpr int STAGES = Cfg<L, FLAT, PRODUCER_WG>::STAGES;
  // flat q_len 8 with FP8 PV: the producer warps (idle most of the time) build each tile's V^T for the PV wgmma
  constexpr int IDX_SLOTS = 2 * STAGES;
  constexpr bool WS = Cfg<L, FLAT, PRODUCER_WG>::WS;
  // (the warp index as a lane-0 broadcast, so ptxas can prove it warp-uniform and keep the addresses
  // derived from it (KV head, descriptors, buffers) in uniform registers)
  const int tid = threadIdx.x, lane = tid & 31, warp = __shfl_sync(0xffffffffu, tid >> 5, 0);
  const int g = lane >> 2, tig = lane & 3;
  const int split = first ? 0 : 1;
  constexpr bool TOK2 = !FLAT && L == 8 && (MODE & MODE_TOKEN_SPLIT) != 0;
  const int tkh = TOK2 ? (int)((HEAD_SPLIT ? blockIdx.x >> 1 : blockIdx.x) & 1u) : 0;   // token half: tokens 4 tkh .. 4 tkh + 3
  const int bpc = TOK2 ? 2 * b + tkh : b;                      // coop counter slot
  constexpr bool SPLIT_LAST_PV = !FLAT && TOK2 && MODE == I_VER_SLIDE_B1;
  static_assert(!SPLIT_LAST_PV || ONE, "SPLIT_LAST_PV: the one tile is the last tile");
  const int ntiles = ONE ? 1 : (end - start + TILE - 1) / TILE;   // (ONE: a CTA without keys returned earlier)

  if constexpr (WS) {
    constexpr int NP = Cfg<L, FLAT, PRODUCER_WG>::NP;
    constexpr int PR = NP / 8;            // rows per producer pass
    constexpr int PK = TILE / PR;         // passes per tile
    if (!skip_init_) {   // (the first segment's barriers were set up at kernel start)
      if (ROLE == 2 && tid == 0) {   // fresh phases for this segment (the previous one ended with every stage consumed)
        for (int st = 0; st < STAGES; ++st) {
          mbar_init_n(&S.full[st], NP);
          mbar_init_n(&S.empty[st], NT);   //  one warpgroup per head takes each tile
        }
        mbar_fence_init();
      }
      role_split_sync();
    }
    if constexpr (ROLE == 1) {
      const int q = tid - NT;
      const int ch = q & 7, r0 = q >> 3;
      const int* ptr = p.page_table + (ix_t)b * p.max_pages;
      const int cache_end = min(end, seq);
      int pg[PK];
      static_assert(PR % 8 == 0, "pfast: the swizzle chunk is the same for all of a thread's rows");
      const uint32_t pcol = (uint32_t)(ch * 16);
      const uint32_t pso = r0 * ROWB + ((ch ^ (r0 & 7)) << 4);
      const uint64_t evict_first_pol = KV_EVICT_FIRST ? evict_first_policy() : 0ull;
      constexpr bool PAGES_BY_BULK_COPY = (L == 1) || (PRODUCER_WG && !FLAT);
      // page indices by TMA: one 64-entry box per tile, PD tiles ahead, PS slots, producer barrier per tile
      constexpr int PS = 4, PD = (PRODUCER_WG && !FLAT) ? 2 : 2;   // page indices PD tiles ahead (PD <= PS - 1)
      if constexpr (PAGES_BY_BULK_COPY) {
          if (q == 0) {
            for (int st = 0; st < PS; ++st) mbar_init_n(&S.pbar[st], 1);
            mbar_fence_init();
          }
          asm volatile("bar.sync 2, %0;\n" ::"n"(NP) : "memory");
      }
      // the 16-byte aligned window holding the tile's page indices; the table's last entries past a whole window load one by one
      const long long pt_total = (long long)p.B * p.max_pages;
      auto fetch_pages = [&](int x) {
        if (q == 0 && x < ntiles) {
          const int slot = x % PS;
          const long long e0 = (long long)b * p.max_pages + (start + x * TILE);
          const long long w0 = e0 & -4;
          const long long w1 = min(pt_total, (e0 + 64 + 3) & -4), wf = w1 & -4;
          for (long long e = wf; e < w1; ++e) S.pidx[slot][e - w0] = __ldg(p.page_table + e);
          const int bytes = (int)(wf - w0) * 4;
          mbar_expect_tx(&S.pbar[slot], bytes);
          if (bytes) {
            fence_proxy_async();   // the slot's earlier generic reads (ordered here by bar.sync 2) before the async-proxy rewrite
            bulk_load(&S.pidx[slot][0], p.page_table + w0, bytes, &S.pbar[slot]);
          }
        }
      };
      if constexpr (PAGES_BY_BULK_COPY) {
        for (int x = 0; x < PD; ++x) fetch_pages(x);
      }
      auto load_pages_t = [&](int x, int* dst) {
        const int slot = x % PS;
        mbar_wait_full(&S.pbar[slot], (x / PS) & 1);
        const int fp = start + x * TILE;
        const int dl = (int)(((long long)b * p.max_pages + fp) & 3);   // window offset of the first page
#pragma unroll
        for (int k = 0; k < PK; ++k) {
          const int pos = start + x * TILE + r0 + PR * k;
          dst[k] = (pos < cache_end) ? S.pidx[slot][pos - fp + dl] : 0;
        }
      };
      auto load_pages = [&](int x, int* dst) {
#pragma unroll
        for (int k = 0; k < PK; ++k) {
          const int pos = start + x * TILE + r0 + PR * k;
          dst[k] = (x < ntiles && pos < cache_end) ? __ldg(ptr + pos) : 0;
        }
      };
      if constexpr (!PAGES_BY_BULK_COPY) load_pages(0, pg);
      uint32_t kcur = KV_EVICT_FIRST ? smem_u32(S.k) + pso : 0u;
      uint32_t vcur = KV_EVICT_FIRST ? smem_u32(S.v) + pso : 0u;
      for (int x = 0; x < ntiles; ++x) {
        const int st = x % STAGES;
        int pgn[PK];
        if constexpr (PAGES_BY_BULK_COPY) {
          fetch_pages(x + PD);
          load_pages_t(x, pg);
        } else {
          load_pages(x + 1, pgn);   // in flight while this tile's copies issue
        }
        if (x >= STAGES) mbar_wait_full(&S.empty[st], ((x / STAGES) - 1) & 1);
        const uint32_t kb = smem_u32(S.k + st * STAGE_BYTES), vb = smem_u32(S.v + st * STAGE_BYTES);
        // common tiles (every row cached): one multiply-add per row, no per-row
        // branches (the producer's instructions take issue slots from the consumers on the same SMSPs)
        if (start + x * TILE + TILE <= cache_end) {
#pragma unroll
          for (int k = 0; k < PK; ++k) {
            const uint32_t off = (uint32_t)pg[k] * ROWB + pcol;
            if constexpr (KV_EVICT_FIRST) {
              cp_async16_ef(kcur + k * (PR * ROWB), p.k_cache + off, evict_first_pol);
              cp_async16_ef(vcur + k * (PR * ROWB), p.v_cache + off, evict_first_pol);
            } else {
              cp_async16(kb + pso + k * (PR * ROWB), p.k_cache + off, 16);
              cp_async16(vb + pso + k * (PR * ROWB), p.v_cache + off, 16);
            }
          }
        } else
#pragma unroll
        for (int k = 0; k < PK; ++k) {
          const int r = r0 + PR * k;
          const int pos = start + x * TILE + r;
          const uint32_t so = r * ROWB + ((ch ^ (r & 7)) << 4);
          if (pos < cache_end) {
            const uint32_t off = (uint32_t)pg[k] * ROWB + (uint32_t)(ch * 16);
            if constexpr (KV_EVICT_FIRST) {
              cp_async16_ef(kcur + k * (PR * ROWB), p.k_cache + off, evict_first_pol);
              cp_async16_ef(vcur + k * (PR * ROWB), p.v_cache + off, evict_first_pol);
            } else {
              cp_async16(kb + so, p.k_cache + off, 16);
              cp_async16(vb + so, p.v_cache + off, 16);
            }
          } else if (pos >= end) {
            cp_async16_zero(kb + so, p.k_cache);
            cp_async16_zero(vb + so, p.v_cache);
          }
        }
        cp_async_mbar_arrive(&S.full[st]);
        if constexpr (KV_EVICT_FIRST) {
          if (st == STAGES - 1) { kcur -= (STAGES - 1) * STAGE_BYTES; vcur -= (STAGES - 1) * STAGE_BYTES; }
          else { kcur += STAGE_BYTES; vcur += STAGE_BYTES; }
        }
        if constexpr (PAGES_BY_BULK_COPY) {
          asm volatile("bar.sync 2, %0;\n" ::"n"(NP) : "memory");   // slot x % PS is free for tile x + PS
        } else {
#pragma unroll
          for (int k = 0; k < PK; ++k) pg[k] = pgn[k];
        }
      }
        cp_wait<0>();
        role_split_sync();   // matches the consumers' end-of-segment barrier
      return true;
    }
  }
  if constexpr (ROLE != 1) {
  const int prow = tid >> 1, phalf = tid & 1;
  const int* pt_row = p.page_table + (ix_t)b * p.max_pages;
  const int part = tid & 7;

  // ---- producer helpers ----
  // K/V: thread -> 16-byte chunk (tid & 7) of rows (tid >> 3) + 16*k: a warp copies 4 whole 128-byte rows.
  // New-token rows come from S.kn / S.vn; rows past the range are zeroed.
  // (head split: 4 threads per row, the 4 chunks of this CTA's KV head)
  const int cchunk = HEAD_SPLIT ? 4 * head_block + (tid & 3) : tid & 7, crow0 = HEAD_SPLIT ? tid >> 2 : tid >> 3;
  constexpr int RPP = HEAD_SPLIT ? 32 : NT / 8;   // rows per pass
  auto issue_kv = [&](int x, bool with_new) {
    const int st = x % STAGES;
    const int* idxs = &S.idx[(x % IDX_SLOTS) * TILE];
    bool generic = false;   // st.shared into a K stage: the wgmma (async proxy) needs a proxy fence
    // every row of the tile cached (pos < min(end, seq)): one multiply-add
    // per row, no per-row branches (the per-request issue runs from a cold instruction cache, mostly once)
    if (with_new && start + x * TILE + TILE <= min(end, seq)) {   // (in-loop issues only: the
      // prologue's cold copy of the tile-0 issue stays the plain one)
      const uint32_t kst = smem_u32(S.k + st * STAGE_BYTES), vst = smem_u32(S.v + st * STAGE_BYTES);
      const uint32_t col = (uint32_t)(cchunk * 16);
#pragma unroll
      for (int k = 0; k < TILE / RPP; ++k) {
        const int r = crow0 + RPP * k;
        const uint32_t so = r * ROWB + ((cchunk ^ (r & 7)) << 4);
        const uint32_t off = (uint32_t)idxs[r] * ROWB + col;
        cp_async16(kst + so, p.k_cache + off, 16);
        cp_async16(vst + so, p.v_cache + off, 16);
      }
      return;
    }
#pragma unroll
    for (int k = 0; k < TILE / RPP; ++k) {
      const int r = crow0 + RPP * k;
      const int pos = start + x * TILE + r;
      const int sw = ((cchunk ^ (r & 7)) << 4);
      uint8_t* dk = S.k + st * STAGE_BYTES + r * ROWB + sw;
      uint8_t* dv = S.v + st * STAGE_BYTES + r * ROWB + sw;
      if (pos < end && pos < seq) {
        const uint32_t off = (uint32_t)idxs[r] * ROWB + (uint32_t)(cchunk * 16);
        cp_async16(smem_u32(dk), p.k_cache + off, 16);
        cp_async16(smem_u32(dv), p.v_cache + off, 16);
      } else if (pos < end) {
        if (with_new) {
          *reinterpret_cast<uint4*>(dk) = *reinterpret_cast<const uint4*>(S.kn + (pos - seq) * ROWB + cchunk * 16);
          *reinterpret_cast<uint4*>(dv) = *reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + cchunk * 16);
          generic = true;
        }
      } else {   // past the range: masked out of S; V must be finite (P = 0 times V)
        *reinterpret_cast<uint4*>(dk) = make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(dv) = make_uint4(0, 0, 0, 0);
      }
    }
    if (L == 8 && generic) fence_proxy_async();
  };
  auto issue_idx = [&](int y) {
    if (phalf == 0 && prow < TILE && y < ntiles) {
      const int pos = start + y * TILE + prow;
      if (pos < end && pos < seq) cp_async4(smem_u32(&S.idx[(y % IDX_SLOTS) * TILE + prow]), pt_row + pos);
    }
  };
  auto ws_acquire = [&](int i, int st) {
    mbar_wait_full(&S.full[st], (i / STAGES) & 1);
    return copy_new_rows<L, NT>(S, i, st, start, seq, end, tid);
  };

  // ---- 1. page indices of the first STAGES-1 tiles; raw q / k / v rows into registers ----
  int tidL = tid, partL = part;   // (re-read after the page-index copies are issued)
  constexpr int QPASS = L * 16 / RPP;            // L*16 rows, RPP rows per pass
  const bool has_new = end > seq;
  constexpr int KPASS = (L * 4 + RPP - 1) / RPP; // L*4 rows (k, v of 2 heads), RPP rows per pass
  constexpr bool Q_FOUR_THREADS_PER_ROW = L == 8 && !(WS && FLAT);
  constexpr bool INDEX_GROUP_FIRST = !WS;
  {
  if constexpr (!WS) {
#pragma unroll
    for (int y = 0; y < STAGES - 1; ++y) {
      if constexpr (CAP_SPLITS) {   // bounded by the split's capacity range, not the length (not loaded yet)
        const int pos = start + y * TILE + prow;
        if (phalf == 0 && prow < TILE && pos < min(start + chunk, p.max_pages)) cp_async4(smem_u32(&S.idx[(y % IDX_SLOTS) * TILE + prow]), pt_row + pos);
      } else {
        issue_idx(y);
      }
    }
  }
  cp_commit();
  if constexpr (CAP_SPLITS) {
    if (start >= end) {   // a split past the length: no keys
      cp_wait<0>();
      return true;
    }
  }

  pdl_wait();   // qkv (q, new k / v, gate) is the preceding kernel's output; nothing above reads or writes it
  // batch 1 full: the finalize grid only reads qkv before its own wait, which this CTA has just passed, so it may launch now and
  // sit resident behind the whole attention grid instead of starting at the end of the tile loop
  if constexpr (fin_early<FLAT, MODE>()) pdl_launch_dependents();
  // raw q rows: L*16 rows x 128 B = 8 chunks of 16 B per row
  // (head split: only this CTA's 4 tokens x 8 query heads)
  tfor<(HEAD_SPLIT ? L * 4 * 8 : L * 16 * 8), NT>(tidL, [&](int e) {   // (straight-line: no loop branches on the once-path)
    const int rr = HEAD_SPLIT ? (4 * tkh + (e >> 6)) * 16 + head_block * 8 + ((e >> 3) & 7) : e >> 3, ch = e & 7;
    const int j = rr >> 4, hh = rr & 15;
    cp_async16(smem_u32(&S.qst()[rr * 64 + ch * 8]), p.qkv + (ix_t)(b * L + j) * p.ld_qkv + hh * 64 + ch * 8, 16);
  });
  if (has_new) {
    tfor<(HEAD_SPLIT ? L * 2 * 8 : L * 4 * 8), NT>(tidL, [&](int e) {   // (straight-line: no loop branches on the once-path)
      const int rr = HEAD_SPLIT ? (e >> 6) * (2 * L) + 2 * ((e >> 3) & 7) + head_block : e >> 3, ch = e & 7;
      const int kind = rr / (2 * L), jj = (rr % (2 * L)) >> 1, hh = rr & 1;
      const int col = (kind == 0 ? Hq : Hq + Hkv) * 64 + hh * 64 + ch * 8;
      cp_async16(smem_u32(&S.kvst[rr * 64 + ch * 8]), p.qkv + (ix_t)(b * L + jj) * p.ld_qkv + col, 16);
    });
  }
  // small per-call constants: staged with the same group instead of cold loads in the middle of the prologue
  if (tidL < 8) cp_async16(smem_u32(&S.ifreq[tidL * 4]), p.inv_freq + tidL * 4, 16);
  else if (tidL == 8) cp_async4(smem_u32(&S.scl[0]), p.k_scale);
  else if (tidL == 9) cp_async4(smem_u32(&S.scl[1]), p.v_scale);
  else if (tidL >= 16 && tidL < 16 + L) {
    const int jj = tidL - 16;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(smem_u32(&S.cloc[jj])), "l"(p.cache_loc + b * L + jj));
  }
  cp_commit();
  if (split == 0) {
    tfor<L * 16, NT>(tidL, [&](int e) {   // (straight-line: no loop branches on the once-path)
      const __nv_bfloat16* gp = p.qkv + (ix_t)(b * L + (e >> 4)) * p.ld_qkv + (Hq + 2 * Hkv) * 64 + (e & 15) * 64;
      asm volatile("prefetch.global.L2 [%0];" ::"l"(gp));
    });
  }

  // ---- 2. K/V of the first STAGES-1 tiles in flight as soon as their page indices land ----
  // (per-request kernels): wait for the page-index group only (committed first, 256 B); the q / new
  // k,v / constants group (up to 16 KB) may still be in flight while the K/V copies go out
  cp_wait<INDEX_GROUP_FIRST ? 1 : 0>();
  csync<WS, NT>();
  if constexpr (!FLAT && !WS) {
    // speculated length (batch 1): the real cache_seqlens value has landed by now. On a miss nothing global has been
    // written: drain the copies and let the caller redo the segment with the real length
    if (seq_real_ >= 0 && seq_real_ != seq) {
      cp_wait<0>();
      __syncthreads();
      return false;
    }
  }
  if constexpr (!WS) {
    constexpr int PRE = STAGES - 1;   // two streams: one cp.async group per tile, the loop issues pairs
    bool one = false;
    if (ONE) {
      one = true;
      const uint32_t kst = smem_u32(S.k), vst = smem_u32(S.v);
      const uint32_t col = (uint32_t)(cchunk * 16);
      const int cend = min(end, seq);
#pragma unroll
      for (int k = 0; k < TILE / RPP; ++k) {
        const int r = crow0 + RPP * k;
        const uint32_t so = r * ROWB + ((cchunk ^ (r & 7)) << 4);
          const int pr = start + r;
          const bool cached = pr < cend;
          const bool doit = cached || pr >= end;
          uint32_t ixr;
          ixr = (uint32_t)S.idx[r];
          const uint32_t off = ixr * ROWB + col;   // (zero-filled index past the cached rows)
          cp_async16_pred(kst + so, p.k_cache + off, cached ? 16 : 0, doit);
          cp_async16_pred(vst + so, p.v_cache + off, cached ? 16 : 0, doit);
      }
#pragma unroll
      for (int k = 0; k < STAGES - 1; ++k) cp_commit();
    }
    if (!one) {
#pragma unroll
    for (int k = 0; k < STAGES - 1; ++k) {   // (unrolled: no loop branches; rolled: one copy of the issue code)
      if (k < PRE && k < ntiles) issue_kv(k, false);
      issue_idx(k + STAGES - 1);
      if (k < PRE - 1 || k == STAGES - 2) cp_commit();
    }
    }
  }
  }

  if constexpr (INDEX_GROUP_FIRST) {   // the q group (all but the STAGES-1 K/V groups just committed), visible to every thread
    cp_wait<STAGES - 1>();
    csync<WS, NT>();
  }
  // ---- 3. while they load: RoPE table, queries, the block's new keys / values ----
  if (p.rope) {
    tfor<L * 32, NT>(tidL, [&](int e) {   // (straight-line: no loop branches on the once-path)
      const int j = e >> 5, i = e & 31;
      const float ang = (float)(seq + j) * S.ifreq[i];   // fp32 angle
      float sv, cv;
      // Cody-Waite reduction mod 2 pi with a 3-part constant (6.25 has 5 significant bits: exact products),
      // then the hardware sin / cos on [-pi, pi]
      const float kq = rintf(ang * 0.15915493667125702f);
      float rr = fmaf(-kq, 6.25f, ang);
      rr = fmaf(-kq, 0.03318530693650246f, rr);
      rr = fmaf(-kq, 2.430837753308879e-10f, rr);
      __sincosf(rr, &sv, &cv);
      S.cs[e] = cv;
      S.sn[e] = sv;
    });
  }
  csync<WS, NT>();

  const float kscale = S.scl[0], vscale = S.scl[1];
  const float sl2 = p.scale_log2 * kscale;

  if constexpr (Q_FOUR_THREADS_PER_ROW) {
    // (q_len 8, QDIRECT): four threads per query row, 16 dims each (half the passes of the 8-thread
    // layout, two shuffle levels instead of three, one 16-byte e4m3 store); same math per element
    constexpr int RP4 = NT / 4;                    // rows per pass
    constexpr int QP4 = TOK2 ? 1 : L * 16 / RP4;
    const int q4 = tidL & 3;
#pragma unroll
    for (int ps = 0; ps < QP4; ++ps) {
      const int rr = HEAD_SPLIT ? (4 * tkh + (tidL >> 5)) * 16 + head_block * 8 + ((tidL >> 2) & 7) : (TOK2 ? 64 * tkh : ps * RP4) + (tidL >> 2);
      const int j = rr >> 4, hh = rr & 15;
      const uint4 qa = *reinterpret_cast<const uint4*>(&S.qst()[rr * 64 + q4 * 16]);
      const uint4 qb = *reinterpret_cast<const uint4*>(&S.qst()[rr * 64 + q4 * 16 + 8]);
      const __nv_bfloat162* ha = reinterpret_cast<const __nv_bfloat162*>(&qa);
      const __nv_bfloat162* hb = reinterpret_cast<const __nv_bfloat162*>(&qb);
      float x[16];
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float2 fa = __bfloat1622float2(ha[e]);
        const float2 fb = __bfloat1622float2(hb[e]);
        x[2 * e] = fa.x; x[2 * e + 1] = fa.y;
        x[8 + 2 * e] = fb.x; x[8 + 2 * e + 1] = fb.y;
      }
      float ss = 0.f;
#pragma unroll
      for (int e = 0; e < 16; ++e) ss += x[e] * x[e];
      ss += __shfl_xor_sync(0xffffffffu, ss, 1);
      ss += __shfl_xor_sync(0xffffffffu, ss, 2);
      const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
      for (int e = 0; e < 16; ++e) x[e] *= r;
      if (p.rope) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const int i = q4 * 8 + e;
          const float c = S.cs[j * 32 + i], sn = S.sn[j * 32 + i];
          const float a0 = x[2 * e], a1 = x[2 * e + 1];
          x[2 * e] = a0 * c - a1 * sn;
          x[2 * e + 1] = a0 * sn + a1 * c;
        }
      }
      const int hk4 = hh >> 3, gg4 = hh & 7;
      const int r4 = TOK2 ? 16 * (j - 4 * tkh) + gg4 : j * 8 + gg4, kb = q4 * 16;
      *reinterpret_cast<uint4*>(S.q8s + hk4 * 4096 + r4 * 64 + (((kb >> 4) ^ ((r4 >> 1) & 3)) << 4)) =
          make_uint4(e4m3x4f(x[0], x[1], x[2], x[3]), e4m3x4f(x[4], x[5], x[6], x[7]),
                     e4m3x4f(x[8], x[9], x[10], x[11]), e4m3x4f(x[12], x[13], x[14], x[15]));
      if (TOK2) {   // the padding row of this slab
        const int z4 = r4 + 8;
        *reinterpret_cast<uint4*>(S.q8s + hk4 * 4096 + z4 * 64 + (((kb >> 4) ^ ((z4 >> 1) & 3)) << 4)) = make_uint4(0, 0, 0, 0);
      }
    }
  } else
#pragma unroll
  for (int ps = 0; ps < QPASS; ++ps) {
    const int rr = ps * RPP + (tidL >> 3);
    const int j = rr >> 4, hh = rr & 15;
    const uint4 qv = *reinterpret_cast<const uint4*>(&S.qst()[rr * 64 + partL * 8]);
    const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&qv);
    float x[8];
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float2 f = __bfloat1622float2(h2[e]);
      x[2 * e] = f.x;
      x[2 * e + 1] = f.y;
    }
    float ss = 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) ss += x[e] * x[e];
    ss = oct_sum(ss);
    const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
    for (int e = 0; e < 8; ++e) x[e] *= r;
    if (p.rope) {
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int i = partL * 4 + e;
        const float c = S.cs[j * 32 + i], sn = S.sn[j * 32 + i];
        const float a0 = x[2 * e], a1 = x[2 * e + 1];
        x[2 * e] = a0 * c - a1 * sn;
        x[2 * e + 1] = a0 * sn + a1 * c;
      }
    }
    // f16 query pre-scaled to log2 units, staged in the (still free) last pipeline stage
    uint4 qw;
    uint32_t* qwp = reinterpret_cast<uint32_t*>(&qw);
    const float qsc = (L == 8) ? 1.f : sl2;
    const int hk = hh >> 3, gg = hh & 7;
#pragma unroll
    for (int e = 0; e < 4; ++e) qwp[e] = pack_h2_satfinite(x[2 * e] * qsc, x[2 * e + 1] * qsc);
    if constexpr (L == 1) { const uint32_t t1 = qwp[1]; qwp[1] = qwp[2]; qwp[2] = t1; }   // (quad order 0,2,1,3)
    if constexpr (WS) {   // in place over the raw row (same thread, same 16 bytes)
      *reinterpret_cast<uint4*>(S.kvq + rr * 128 + partL * 16) = qw;
    } else {
      uint8_t* qs = (hk ? S.v : S.k) + (STAGES - 1) * STAGE_BYTES;
      *reinterpret_cast<uint4*>(qs + (j * 8 + gg) * 128 + partL * 16) = qw;
    }
  }
  // the e4m3 q tile (st.shared) is read by the wgmma after the loop's first barrier; at verify full batch 1 with new keys
  // the new-key fence below (same thread, before that barrier) orders these stores too
  if constexpr (Q_FOUR_THREADS_PER_ROW) {
    if (!(L == 8 && (MODE & (MODE_EXACT_FLAT - 1)) == I_FULL_B1 && !WS && has_new)) fence_proxy_async();
  }

  if (has_new) {
#pragma unroll
    for (int ps = 0; ps < KPASS; ++ps) {
      const int rr = HEAD_SPLIT ? (tidL >> 6) * (2 * L) + 2 * ((tidL >> 3) & 7) + head_block : ps * RPP + (tidL >> 3);
      const bool live = rr < L * 4;
      const int kind = rr / (2 * L);
      const int jj = (rr % (2 * L)) >> 1, hh = rr & 1;
      float x[8];
      const uint4 kvv = live ? *reinterpret_cast<const uint4*>(&S.kvst[rr * 64 + partL * 8]) : make_uint4(0, 0, 0, 0);
      const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&kvv);
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float2 f = __bfloat1622float2(h2[e]);
        x[2 * e] = f.x;
        x[2 * e + 1] = f.y;
      }
      float ss = 0.f;
#pragma unroll
      for (int e = 0; e < 8; ++e) ss += x[e] * x[e];
      ss = oct_sum(ss);   // every lane of the warp (rows of both kinds share warps)
      float sc;
      if (kind == 0) {
        const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
        for (int e = 0; e < 8; ++e) x[e] *= r;
        if (p.rope && live) {
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const int i = partL * 4 + e;
            const float c = S.cs[jj * 32 + i], sn = S.sn[jj * 32 + i];
            const float a0 = x[2 * e], a1 = x[2 * e + 1];
            x[2 * e] = a0 * c - a1 * sn;
            x[2 * e + 1] = a0 * sn + a1 * c;
          }
        }
        sc = __fdividef(1.f, kscale);   // MUFU.RCP: no IEEE slow-path call and its branches on the once-path
      } else {
        sc = __fdividef(1.f, vscale);
      }
      if (live) {
        uint32_t w0 = 0, w1 = 0;
#pragma unroll
        for (int e = 0; e < 4; e += 2) {
          w0 |= (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(x[e] * sc, x[e + 1] * sc), __NV_SATFINITE, __NV_E4M3) << (8 * e);
          w1 |= (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(x[4 + e] * sc, x[5 + e] * sc), __NV_SATFINITE, __NV_E4M3) << (8 * e);
        }
        uint8_t* dst = (kind == 0 ? S.kn : S.vn) + jj * ROWB + hh * 64 + partL * 8;
        *reinterpret_cast<uint2*>(dst) = make_uint2(w0, w1);
        const int pos = seq + jj;
        if (pos >= start && pos < end) {
          const int64_t row = S.cloc[jj];
          uint8_t* g8 = const_cast<uint8_t*>(cache_row(kind == 0 ? p.k_cache : p.v_cache, row, hh * 64 + partL * 8));
          *reinterpret_cast<uint2*>(g8) = make_uint2(w0, w1);
        }
      }
    }
  }
  csync<WS, NT>();
  if (!WS && has_new) {
    // new-token rows of the tiles already issued (their cached rows are in flight with cp.async)
    for (int x = 0; x < (STAGES - 1) && x < ntiles; ++x) {
      const int st = x % STAGES;
#pragma unroll
      for (int k = 0; k < TILE / RPP; ++k) {
        const int r = crow0 + RPP * k;
        const int pos = start + x * TILE + r;
        if (pos >= seq && pos < end) {
          const int sw = ((cchunk ^ (r & 7)) << 4);
          *reinterpret_cast<uint4*>(S.k + st * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.kn + (pos - seq) * ROWB + cchunk * 16);
          *reinterpret_cast<uint4*>(S.v + st * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + cchunk * 16);
        }
      }
    }
    if (L == 8) fence_proxy_async();   // new keys written with st.shared, read by the QK wgmma
  }

  // ---- consumer state ----
  constexpr int MT = 1;                    // m-tiles per warp
  constexpr int NROW = (L == 1) ? 1 : 2;   // rows per thread
  // (lane-0 broadcasts, so ptxas keeps them in uniform registers instead of re-deriving them every tile)
  const int hk = __shfl_sync(0xffffffffu, (L == 1) ? (warp & 1) : HEAD_SPLIT ? head_block : ((warp & 7) >> 2), 0);      // L==8: warpgroup = KV head
  const int wsub = __shfl_sync(0xffffffffu, (L == 1) ? (warp >> 1) : (warp & 3), 0);    // L==1: key half; L==8: m-tile (tokens 2*wsub, 2*wsub+1)
  const int wgi = hk;          // named barrier of this warpgroup
  float o[MT][8][4];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt)
#pragma unroll
    for (int t = 0; t < 8; ++t)
#pragma unroll
      for (int e = 0; e < 4; ++e) o[mt][t][e] = 0.f;
  float m_r[NROW], l_r[NROW];
#pragma unroll
  for (int r = 0; r < NROW; ++r) { m_r[r] = -INFINITY; l_r[r] = 0.f; }
  // tiles with no window / causal / range edge skip the per-element mask
  const int lo_all = (L == 1 || !p.window) ? start : max(start, seq + (L - 1) - p.window + 1);
  const int hi_all = __shfl_sync(0xffffffffu, min(end - 1, seq), 0);

  if constexpr (L == 1) {
  // Q A-fragments (f16, pre-scaled to log2 units) for 4 k-steps of 16 dims: thread holds dims
  // 16*tig + 4*ks + {0,1} and + {2,3} ; the K B-fragments use the same dims.
  uint32_t qa[4][2];
  {
    const uint8_t* qs = WS ? S.kvq + hk * 8 * 128 : (hk ? S.v : S.k) + (STAGES - 1) * STAGE_BYTES;
    const uint4 l0 = *reinterpret_cast<const uint4*>(qs + g * 128 + 32 * tig);
    const uint4 l1 = *reinterpret_cast<const uint4*>(qs + g * 128 + 32 * tig + 16);
    // (chunk words stored (0, 2, 1, 3): l0 = {ks0, ks1, ks0, ks1 }, l1 the same for ks 2, 3)
    qa[0][0] = l0.x; qa[0][1] = l0.y; qa[1][0] = l0.z; qa[1][1] = l0.w;
    qa[2][0] = l1.x; qa[2][1] = l1.y; qa[3][0] = l1.z; qa[3][1] = l1.w;
  }

  for (int i = 0; i < ntiles; ++i) {
    if constexpr (WS) {
      if (ws_acquire(i, i % STAGES)) csync<WS, NT>();
    } else {
      cp_wait<STAGES - 2>();
      __syncthreads();
      if (i + STAGES - 1 < ntiles) issue_kv(i + STAGES - 1, true);
      issue_idx(i + 2 * STAGES - 2);
      cp_commit();
    }

    const uint8_t* K = S.k + (i % STAGES) * STAGE_BYTES;
    const uint8_t* V = S.v + (i % STAGES) * STAGE_BYTES;
    const int t0 = start + i * TILE;
    const bool interior = (t0 >= lo_all) && (t0 + TILE - 1 <= hi_all);
    // warp: kv head hk, keys [32*wsub, 32*wsub+32) of the tile
    float s[4][4];
    uint32_t kw[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int key = 32 * wsub + 8 * nt + g;
      const uint4 kb = lds128(K + key * ROWB + (((hk * 4 + tig) ^ (key & 7)) << 4));
      kw[nt][0] = kb.x; kw[nt][1] = kb.y; kw[nt][2] = kb.z; kw[nt][3] = kb.w;
    }
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {   // (unpadded quads; even k-steps -> rows g of se, odd -> rows g+8 of so)
      float se[4] = {0.f, 0.f, 0.f, 0.f}, so[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        mma_f16(se, qa[2 * h][0], qa[2 * h][1], qa[2 * h + 1][0], qa[2 * h + 1][1], cvt2(kw[nt][2 * h]), cvt2h(kw[nt][2 * h]));
        mma_f16(so, qa[2 * h][0], qa[2 * h][1], qa[2 * h + 1][0], qa[2 * h + 1][1], cvt2(kw[nt][2 * h + 1]), cvt2h(kw[nt][2 * h + 1]));
      }
      s[nt][0] = se[0] + so[2]; s[nt][1] = se[1] + so[3]; s[nt][2] = 0.f; s[nt][3] = 0.f;
    }
    if (!interior) {
#pragma unroll
      for (int nt = 0; nt < 4; ++nt)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int pos = t0 + 32 * wsub + 8 * nt + 2 * tig + e;
          if (pos >= end) s[nt][e] = -INFINITY;
        }
    }
    if constexpr (!MMA_F16_SCORES) {
    float mx = -INFINITY;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) mx = fmaxf(mx, fmaxf(s[nt][0], s[nt][1]));
    mx = quad_max(mx);
    const float m_new = fmaxf(m_r[0], mx);
    if (m_new != -INFINITY) {
      const float alpha = ex2(m_r[0] - m_new);
      m_r[0] = m_new;
      float ls = 0.f;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const float pv = ex2(s[nt][e] - m_new);
          s[nt][e] = pv;
          ls += pv;
        }
      if constexpr (ONE) {   // (the only tile: o = 0 and l = 0, alpha would only multiply zeros)
        l_r[0] = ls;
      } else {
        l_r[0] = l_r[0] * alpha + ls;
#pragma unroll
        for (int t = 0; t < 8; ++t) { o[0][t][0] *= alpha; o[0][t][1] *= alpha; }
      }
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        uint32_t b0[8], b1[8];
        load_v_frags(V, 32 * wsub + 16 * ks, hk, g, tig, b0, b1);
        const uint32_t a0 = pack_h2(s[2 * ks][0], s[2 * ks][1]);
        const uint32_t a2 = pack_h2(s[2 * ks + 1][0], s[2 * ks + 1][1]);
#pragma unroll
        for (int t = 0; t < 8; ++t) mma_f16(o[0][t], a0, 0u, a2, 0u, b0[t], b1[t]);
      }
    }
    } else {
    float mx = -INFINITY;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) mx = fmaxf(mx, fmaxf(s[nt][0], s[nt][1]));
    if (i == 0) {
      mx = quad_max(mx);
      m_r[0] = (mx == -INFINITY) ? 0.f : mx;
    } else if (__any_sync(0xffffffffu, mx > m_r[0] + 8.f)) {   // lazy offset: rescale only when a score runs past it
      mx = quad_max(mx);
      const float nm = fmaxf(mx, m_r[0]);
      const float alpha = ex2(m_r[0] - nm);
      m_r[0] = nm;
#pragma unroll
      for (int t = 0; t < 8; ++t) { o[0][t][0] *= alpha; o[0][t][1] *= alpha; }
      l_r[0] *= alpha;
    }
    const float off = m_r[0];
    uint32_t pa[4];   // f16x2 P: pa[nt] = (P[nt][0], P[nt][1])
    float ls = 0.f;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const float p0 = ex2(s[nt][0] - off), p1 = ex2(s[nt][1] - off);
      ls += p0 + p1;
      pa[nt] = pack_h2(p0, p1);
    }
    l_r[0] += ls;
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      uint32_t b0[8], b1[8];
      load_v_frags(V, 32 * wsub + 16 * ks, hk, g, tig, b0, b1);
#pragma unroll
      for (int t = 0; t < 8; ++t) mma_f16(o[0][t], pa[2 * ks], 0u, pa[2 * ks + 1], 0u, b0[t], b1[t]);
    }
    }
    if constexpr (WS) {   // this warp is done with the stage
      __syncwarp();
      mbar_arrive(&S.empty[i % STAGES]);
    }
  }
  pdl_launch_dependents();
  } else {
  // ---- L == 8 on sm_90: QK^T with FP8 wgmma straight from the FP8 K tile in shared memory (warpgroup =
  // KV head, 64 rows = 8 tokens x 8 heads, K-major 128B-swizzled B operand), PV with FP8 wgmma from a
  // per-tile V^T built in shared memory. Softmax with a lazily updated per-row offset; row sums from a ones column.
  uint32_t qa8[2][4];   // e4m3 A fragments, k-steps of 32 dims
  if constexpr (!Q_FOUR_THREADS_PER_ROW) {
    const uint8_t* qs = (hk ? S.v : S.k) + (STAGES - 1) * STAGE_BYTES;   // f16 staging, row = j*8 + g
    const int r0 = 16 * wsub + g, r1 = r0 + 8;
    // producer mode: in place in S.kvq, row j*16 + hk*8 + g
    const uint8_t* q0 = WS ? S.kvq + ((r0 >> 3) * 16 + hk * 8 + (r0 & 7)) * 128 : qs + r0 * 128;
    const uint8_t* q1 = WS ? S.kvq + ((r1 >> 3) * 16 + hk * 8 + (r1 & 7)) * 128 : qs + r1 * 128;
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {        // dims 32*ks + 16*hf + 4*tig .. +3
        const int dofs = (32 * ks + 16 * hf + 4 * tig) * 2;
        const uint2 lo = *reinterpret_cast<const uint2*>(q0 + dofs);
        const uint2 hi = *reinterpret_cast<const uint2*>(q1 + dofs);
        qa8[ks][2 * hf] = pack_e4m3x4(lo.x, lo.y);
        qa8[ks][2 * hf + 1] = pack_e4m3x4(hi.x, hi.y);
      }
    }
       // the A tile for the SS QK^T wgmma
#pragma unroll
      for (int ks = 0; ks < 2; ++ks)
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          const int kb = 32 * ks + 16 * hf + 4 * tig;
          *reinterpret_cast<uint32_t*>(S.q8s + hk * 4096 + r0 * 64 + (((kb >> 4) ^ ((r0 >> 1) & 3)) << 4) + (kb & 15)) =
              qa8[ks][2 * hf];
          *reinterpret_cast<uint32_t*>(S.q8s + hk * 4096 + r1 * 64 + (((kb >> 4) ^ ((r1 >> 1) & 3)) << 4) + (kb & 15)) =
              qa8[ks][2 * hf + 1];
        }
      fence_proxy_async();   // read by the wgmma after the loop's first barrier
  }
  float cr[2] = {0.f, 0.f};   // per-row offsets (log2 units), rows g and g+8
  const float ssc = sl2;   // raw score -> log2 units
  float lacc[4] = {0.f, 0.f, 0.f, 0.f};
  bool first = true;
     // the zero init stays before the loop, so ptxas does not sink these moves into the first QK^T
    float* oz = &o[0][0][0];   // wgmma's pipeline stage (warning every wgmma of the kernel serialized)
#pragma unroll
    for (int e = 0; e < 32; ++e) reg_fence(oz[e]);
#pragma unroll
    for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
  // FP8 PV: the per-CTA kernels
  // transpose roles (warpgroup = head): warp wq takes keys 16wq..16wq+15, lane = (q, w) of the ldmatrix fragments
  const int vwq = warp & 3, vq = lane & 3, vw = lane >> 2;   // (warp: uniform)
  const uint32_t vsel0 = (vw >= 4) ? 0x7531u : 0x6420u, vsel1 = (vw >= 4) ? 0x6420u : 0x7531u;
  const int vr0 = (vw >= 4) ? 1 : 0;   // rows d + vr0 then d + 1 - vr0 (bank spread)
  // hoisted addressing (registers are tight in the flat kernel): V^T row n = 16*dgrp + 2*vw + r has swizzle chunk
  // vwq ^ (vw & 3) for every dgrp, so the 8 stores per tile are one per-thread base plus immediates; the two
  // ldmatrix rows are key = 16*vwq + 8*(mat & 1) + (lane & 7) with chunk (4*hk + 2u + (mat >> 1)) ^ (lane & 7)
  const uint32_t vt_off0 = 128 * vw + ((vwq ^ (vw & 3)) << 4) + 4 * vq + 64 * vr0;
  const uint32_t vt_off1 = 128 * vw + ((vwq ^ (vw & 3)) << 4) + 4 * vq + 64 * (1 - vr0);
  const int vkey_t = 16 * vwq + 8 * ((lane >> 3) & 1) + (lane & 7);
  const uint32_t vld_off0 = vkey_t * ROWB + (((4 * hk + 0 + ((lane >> 3) >> 1)) ^ (lane & 7)) << 4);
  // the V^T stores as two stmatrix.x4 per thread (instead of eight 4-byte stores). For ldmatrix group u,
  // matrix m = 2*g2 + ab holds, in row j, the 16 key bytes of V^T row 16(2u+g2) + 2j + (ab ^ (j >= 4)) (the same
  // rows and the same half swap for bank spread as the per-thread stores: thread (q, w) supplies row j = w)
  const int stj = lane & 7, stm = lane >> 3;
  const uint32_t vst_off = 1024 * (stm >> 1) + 128 * stj + 64 * ((stm & 1) ^ (stj >> 2)) + ((vwq ^ (stj & 3)) << 4);
  constexpr bool VT_BY_STSM = !FLAT;
  // P fragments of the in-flight PV wgmma: kept live (fenced) until the next wgmma wait, so the compiler cannot
  // hand their registers to anything the next tile writes before that
  uint32_t pa[2][4] = {{0u, 0u, 0u, 0u}, {0u, 0u, 0u, 0u}};
  // per-tile addressing as loop-carried values instead of re-derived from i every tile: stage and
  // full-barrier phase counters, wgmma descriptors as base + stage offset (the 14-bit address field takes it without
  // a carry: shared memory < 256 KB), the V^T buffer and its descriptor toggled, new-row tiles found once
  int st_c = 0;
  uint32_t ph_c = 0u;
  // descriptor low words broadcast from lane 0: a shuffle result is uniform and is not rematerialized, so the
  // bases stay in uniform registers (the high words are constants); +st*512 / +2 never carry out of the low word
  const uint32_t qlo0 = __shfl_sync(0xffffffffu, (uint32_t)((smem_u32(S.q8s) + hk * 4096) >> 4) | 0x10000u, 0);
  const uint32_t klo0 = __shfl_sync(0xffffffffu, (uint32_t)((smem_u32(S.k) + hk * 64) >> 4) | 0x10000u, 0);
  const uint64_t qdesc0 = ((uint64_t)((512 >> 4) | (2u << 30)) << 32) | qlo0;
  const uint32_t vsrc0 = smem_u32(S.v);
  uint8_t* vtb_c = S.kvq + hk * 4608;
  const uintptr_t vtb_x = uintptr_t(S.kvq + hk * 4608) ^ uintptr_t(S.kvq + (2 + hk) * 4608);
  uint64_t vdesc_c = desc_sw64(smem_u32(S.kvq + hk * 4608));
  const uint64_t vdesc_x = vdesc_c ^ desc_sw64(smem_u32(S.kvq + (2 + hk) * 4608));
  constexpr bool VERIFY_FULL_B1 = !FLAT && !WS && L == 8 && (MODE & (MODE_EXACT_FLAT - 1)) == I_FULL_B1;
  static_assert(!VERIFY_FULL_B1 || ((MODE & (MODE_LAZY - 1)) == (MODE_B1 | MODE_COOP) && STAGES == 3 && TILE / (NT / 8) == 2), "VERIFY_FULL_B1: batch 1, q_len 8, full layer only");
  //  per-thread V^T offsets / selectors and copy bases, computed once and pinned through an identity SHFL (ptxas does
  // not re-derive a shuffle result from tid inside the loop; an empty asm only stops the front end)
  auto full1_pin = [&](uint32_t x) {
    if constexpr (VERIFY_FULL_B1) asm volatile("shfl.sync.idx.b32 %0, %0, %1, 0x1f, 0xffffffff;" : "+r"(x) : "r"(lane));
    return x;
  };
  const uint32_t full1_vld0 = full1_pin(vld_off0), full1_vld1 = full1_pin(vld_off0 ^ 32u), full1_vst = full1_pin(vst_off);
  const uint32_t full1_sel0 = full1_pin(vsel0), full1_sel1 = full1_pin(vsel1);
  //  issue_kv's fast branch (every row cached: tile x < full1_nf) and issue_idx with per-thread bases computed once
  const int full1_m = min(end, seq) - start;
  const int full1_nf = VERIFY_FULL_B1 ? __shfl_sync(0xffffffffu, (full1_m > 0) ? full1_m / TILE : 0, 0) : 0;   // x < full1_nf <=> start + x TILE + TILE <= min(end, seq)
  const int full1_md = full1_m - prow;   // issue_idx: pos = start + y TILE + prow < min(end, seq) <=> y TILE < full1_md
  const int full1_ny = (int)full1_pin((phalf == 0 && prow < TILE) ? min(ntiles, full1_md > 0 ? (full1_md + TILE - 1) / TILE : 0) : 0);
  const uint32_t full1_kso = full1_pin(crow0 * ROWB + ((cchunk ^ (crow0 & 7)) << 4));   // row crow0 + 32: + 32 ROWB (same r & 7)
  const uint32_t full1_col = full1_pin((uint32_t)(cchunk * 16));
  const uint32_t full1_ird = full1_pin(4u * crow0), full1_iwr = full1_pin(smem_u32(&S.idx[prow]));   // (read: byte offset in S.idx)
  const int* full1_ip = pt_row + (start + prow + 2 * (STAGES - 1) * TILE);   // tile i + 4's page index source, loop-carried
  // idx slots of tiles i + 2 (read) and i + 4 (write) and the stage of tile i + 2, as uniform byte offsets
  uint32_t full1_rdb = VERIFY_FULL_B1 ? __shfl_sync(0xffffffffu, 2u * TILE * 4u, 0) : 0u, full1_wrb = VERIFY_FULL_B1 ? __shfl_sync(0xffffffffu, 4u * TILE * 4u, 0) : 0u;
  uint32_t full1_kst = VERIFY_FULL_B1 ? __shfl_sync(0xffffffffu, 2u * STAGE_BYTES, 0) : 0u;
  //  V^T buffer (32-bit smem address) and the PV descriptor low word, XOR-toggled; high word constant
  uint32_t full1_vtb = smem_u32(S.kvq + hk * 4608), full1_vdl = (uint32_t)vdesc_c;
  const uint32_t full1_vtbx = VERIFY_FULL_B1 ? __shfl_sync(0xffffffffu, full1_vtb ^ smem_u32(S.kvq + (2 + hk) * 4608), 0) : 0u;
  const uint32_t full1_vdlx = VERIFY_FULL_B1 ? __shfl_sync(0xffffffffu, (uint32_t)vdesc_x, 0) : 0u;
  constexpr uint64_t FULL1_PV_DESC_HI = (uint64_t)((512 >> 4) | (2u << 30)) << 32;   // desc_sw64's high word
  const int i_new = seq > start ? (seq - start) / TILE : 0;   // first tile that can hold the block's new rows
  uint32_t r_lo = 0x7fffffffu, r_span = 0u;
  if constexpr (WS) {
    const int hi2 = min(end - 1, seq - 1);
    const int a = (lo_all - start + TILE - 1) / TILE;
    const int z = hi2 - (TILE - 1) - start;
    const int bz = z >= 0 ? z / TILE : -1;
    r_lo = __shfl_sync(0xffffffffu, bz >= a ? (uint32_t)a : 0x7fffffffu, 0);
    r_span = __shfl_sync(0xffffffffu, bz >= a ? (uint32_t)(bz - a) : 0u, 0);
  }
  const int nit = ntiles;
  // verify sliding batch 16: the PV of tile i runs under tile i + 1's copies and transpose; V^T is double-buffered
  constexpr bool PV_UNDER_NEXT_TILE = !FLAT && L == 8 && MODE == I_VER_SLIDE_B16;
  constexpr int LOOP_UNROLL = (WS && FLAT) ? 2 : 1;   // (pragma arguments are not macro-expanded;
  // plain split-KV with many tiles per CTA unrolled)
#pragma unroll (LOOP_UNROLL)
  for (int jj = 0; jj < nit; ++jj) {
    const int i = jj;
      if constexpr (WS) {
      // tile i landed (+ new rows); previous tile's PV of this warpgroup done (its V16 half is free). The two
      // warpgroups (one per KV head) only meet when both must: tile 0 (q staging) and tiles with new rows.
      bool patched;
        mbar_wait_full(&S.full[st_c], ph_c);
        patched = ((uint32_t)i - r_lo > r_span) && (i >= i_new) && ws_patch_ni<L, NT>(&S, i, st_c, start, seq, end, tid);
      if (patched || i == 0) csync<WS, NT>();
      // (FP8 PV: V^T is double-buffered and each warp's wgmma wait already covers the PV that read this tile's
      // buffer, so the tile needs no warpgroup barrier before its transpose)
    } else {
      cp_wait<STAGES - 2>();
      __syncthreads();       // tile i landed; previous tile's PV done (V16 free)
    }

    const int st = st_c;
    // P of the verify instances (vx_yh codes): V2X on verify sliding batch 16 / 32, P x 2^0 (code <= 124 under the fp32
    // check at offset + 8.5 below); V1FX on verify full batch 1, P x 2^1, its offset check on the codes of each half (offset + 7.75)
    constexpr bool V1FX = VERIFY_FULL_B1;
    constexpr bool V2X = !FLAT && L == 8 && (MODE == I_VER_SLIDE_B16 || MODE == I_VER_SLIDE_B1 || (MODE & MODE_WS) != 0);
    constexpr bool V1FH = V1FX || V2X;   // f16 QK accumulation on the V1FX / V2X builds (v1 f, v16 s / v32 s, v1 s)
    float s[V1FH ? 1 : 32];
    uint32_t sh[V1FH ? 16 : 1];
    wgmma_fence();
      const uint32_t kl = klo0 + (uint32_t)(st * (STAGE_BYTES >> 4));
      const uint64_t kd = ((uint64_t)((1024 >> 4) | (1u << 30)) << 32) | kl;
      const uint64_t kd2 = ((uint64_t)((1024 >> 4) | (1u << 30)) << 32) | (kl + 2u);
      const uint64_t qd2 = ((uint64_t)((512 >> 4) | (2u << 30)) << 32) | (qlo0 + 2u);
      if constexpr (V1FH) {
        wgmma_m64n64k32_e4m3_ss_h(sh, qdesc0, kd, 0);
        wgmma_m64n64k32_e4m3_ss_h(sh, qd2, kd2, 1);
      } else {
       wgmma_m64n64k32_e4m3_ss(s, qdesc0, kd, 0);
      wgmma_m64n64k32_e4m3_ss(s, qd2, kd2, 1);
      }
    wgmma_commit();
    if constexpr (VERIFY_FULL_B1) {
      if (i + STAGES - 1 < full1_nf) {   // issue_kv's fast branch
        const uint32_t kst = smem_u32(S.k) + full1_kst, vst = smem_u32(S.v) + full1_kst;
#pragma unroll
        for (int k = 0; k < 2; ++k) {
          const uint32_t pg = *reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint8_t*>(S.idx) + full1_ird + full1_rdb + k * (NT / 8) * 4);
          const uint32_t off = pg * ROWB + full1_col;
          cp_async16(kst + full1_kso + k * ((NT / 8) * ROWB), p.k_cache + off, 16);
          cp_async16(vst + full1_kso + k * ((NT / 8) * ROWB), p.v_cache + off, 16);
        }
      } else if (i + STAGES - 1 < ntiles) issue_kv(i + STAGES - 1, true);   // (rare: new rows / range end / ...)
      static_assert(!VERIFY_FULL_B1 || TILE == 64, "");
      if (i + 2 * STAGES - 2 < full1_ny) cp_async4(full1_iwr + full1_wrb, full1_ip);
      cp_commit();
    } else if constexpr (!WS) {   // the copies for tile i + STAGES - 1
      if (i + STAGES - 1 < ntiles) issue_kv(i + STAGES - 1, true);
      issue_idx(i + 2 * STAGES - 2);
      cp_commit();
    }
    if constexpr (FLAT) {
      // the previous tile's PV (committed before this QK^T) is done: its P registers are free for the transpose
      // below (the flat kernel's 104-register consumers spilled there) and o / lacc are settled
      wgmma_wait<1>();
#pragma unroll
      for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
      float* od0 = &o[0][0][0];
#pragma unroll
      for (int e = 0; e < 32; ++e) reg_fence(od0[e]);
#pragma unroll
      for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
    }
    // this head's V^T for this tile (PV reads it asynchronously: double buffer per stream)
    uint8_t* vtb = vtb_c;
      if (!VERIFY_FULL_B1 && jj == 0) {   // rows 64..71 of this head's two V^T buffers: e4m3 ones (0x38), so the PV
                                     // wgmma also produces the row sums (after the first barrier: the q staging shares this space)
        const int wt = tid & 127;
        *reinterpret_cast<uint2*>(S.kvq + ((0 + (wt >> 6)) * 2 + hk) * 4608 + 4096 + (wt & 63) * 8) =
            make_uint2(0x38383838u, 0x38383838u);
      }
         // meanwhile: this head's V tile -> V^T (FP8, 72 x 64, keys in P-register order: k = 4q + 2h + b for
        // key = 8h + 2q + b within each 16-key block), two ldmatrix.trans (b16 pairs) + byte permutes per thread
      const uint32_t vsrc = vsrc0 + st * STAGE_BYTES;
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        uint32_t r0, r1, r2, r3;
        if constexpr (VERIFY_FULL_B1) {
          ldsm_x4_t(vsrc + (u ? full1_vld1 : full1_vld0), r0, r1, r2, r3);
          stsm_x4(full1_vtb + full1_vst + 2048 * u, prmt(r0, r1, full1_sel0), prmt(r0, r1, full1_sel1),
                  prmt(r2, r3, full1_sel0), prmt(r2, r3, full1_sel1));
          continue;
        }
        ldsm_x4_t(vsrc + (u ? (vld_off0 ^ 32u) : vld_off0), r0, r1, r2, r3);   // (off1 == off0 ^ 32)
        // r0/r1: dims group 2u (h = 0 / 1), r2/r3: dims group 2u+1
        if constexpr (VT_BY_STSM) {
          stsm_x4(smem_u32(vtb) + vst_off + 2048 * u, prmt(r0, r1, vsel0), prmt(r0, r1, vsel1), prmt(r2, r3, vsel0),
                  prmt(r2, r3, vsel1));
        } else {
#pragma unroll
        for (int g2 = 0; g2 < 2; ++g2) {
          const uint32_t R0 = g2 ? r2 : r0, R1 = g2 ? r3 : r1;
          const uint32_t w0 = prmt(R0, R1, vsel0), w1 = prmt(R0, R1, vsel1);
          *reinterpret_cast<uint32_t*>(vtb + vt_off0 + 1024 * (2 * u + g2)) = w0;   // row 16(2u+g2) + 2vw + vr0
          *reinterpret_cast<uint32_t*>(vtb + vt_off1 + 1024 * (2 * u + g2)) = w1;   // row 16(2u+g2) + 2vw + 1 - vr0
        }
        }
      }
      // (V^T is written with st.shared and read by the PV wgmma: the async-proxy fence and the warpgroup barrier
      // come just before the PV)
    wgmma_wait<0>();
    if constexpr (V1FH) {
#pragma unroll
      for (int e = 0; e < 16; ++e) asm volatile("" : "+r"(sh[e])::"memory");
    } else {
#pragma unroll
    for (int e = 0; e < 32; ++e) reg_fence(s[e]);
    }
#pragma unroll
      for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
    if constexpr (PV_UNDER_NEXT_TILE) {   // this wait also covered the previous tile's PV: o and the row sums are settled
      float* od_settled = &o[0][0][0];
#pragma unroll
      for (int e = 0; e < 32; ++e) reg_fence(od_settled[e]);
#pragma unroll
      for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
    }
    if constexpr (WS) {   // K (wgmma) and V (conversion) of the stage are consumed
      mbar_arrive(&S.empty[st]);
    }

    const bool common_t = WS && ((uint32_t)i - r_lo <= r_span);
    const int t0 = start + i * TILE;
    const bool interior = common_t || ((t0 >= lo_all) && (t0 + TILE - 1 <= hi_all));
    if (!interior) {
#pragma unroll
      for (int hf = 0; hf < (TOK2 ? 1 : 2); ++hf) {
        const int pj = TOK2 ? seq + 4 * tkh + wsub : seq + 2 * wsub + hf;
        const int vlo = p.window ? max(start, pj - p.window + 1) : start;
        const int vhi = min(end - 1, pj);
#pragma unroll
        for (int nt = 0; nt < 8; ++nt)
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const int pos = t0 + 8 * nt + 2 * tig + e;
            if (pos < vlo || pos > vhi) {
              if constexpr (V1FH) sh[2 * nt + hf] = e ? ((sh[2 * nt + hf] & 0x0000ffffu) | 0xfc000000u) : ((sh[2 * nt + hf] & 0xffff0000u) | 0x0000fc00u);
              else s[4 * nt + 2 * hf + e] = -INFINITY;
            }
          }
      }
    }
    const bool chk = (FLAT || V1FX) && !first;   // flat / V1FX: the offset check runs on the packed P below
    float mlo = -INFINITY, mhi = -INFINITY;
    if (!chk) {
    if constexpr (V1FH) {
      uint32_t m0 = sh[0], m1 = sh[1];
#pragma unroll
      for (int nt = 1; nt < 8; ++nt) { m0 = vx_hmax(m0, sh[2 * nt]); m1 = vx_hmax(m1, sh[2 * nt + 1]); }
      mlo = mp_h2maxf(m0); mhi = mp_h2maxf(m1);
    } else
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      mlo = fmaxf(mlo, fmaxf(s[4 * nt], s[4 * nt + 1]));
      mhi = fmaxf(mhi, fmaxf(s[4 * nt + 2], s[4 * nt + 3]));
    }
    }
    // the threshold check needs no row reduction: any element past the offset + 8 shows in its own thread's
    // partial max; only the (rare) offset move and the first tile reduce over the row's quad
    if (!chk) {
      mlo *= ssc;   // scores -> log2 units (ssc > 0; ssc = 1 when the query was pre-scaled)
      mhi *= ssc;
    }
    float dlo, dhi;
    if (first) {
       mlo = quad_max(mlo); if (!TOK2) mhi = quad_max(mhi); 
      dlo = (mlo == -INFINITY) ? 0.f : (V1FX ? vx_grid8c(mlo) : mlo);
      dhi = (TOK2 || mhi == -INFINITY) ? 0.f : (V1FX ? vx_grid8c(mhi) : mhi);
      cr[0] = dlo; cr[1] = dhi;
      if constexpr (VERIFY_FULL_B1) {
        const int wt = tid & 127;
        *reinterpret_cast<uint2*>(S.kvq + ((0 + (wt >> 6)) * 2 + hk) * 4608 + 4096 + (wt & 63) * 8) =
            make_uint2(0x38383838u, 0x38383838u);
      }
      first = false;
    } else {
      dlo = cr[0]; dhi = cr[1];   // lazy offset: set at the first tile, moved when the running max exceeds it by 8; O is normalised by the matching sum
      constexpr float OLIM = V2X ? 8.5f : 8.f;   // V2X: P x 2^0 keeps its largest code at 2^8.5 x 1.0615
      if (!FLAT && !V1FX && __any_sync(0xffffffffu, (mlo > cr[0] + OLIM || (!TOK2 && mhi > cr[1] + OLIM)))) {
        // rare: a score grew past 2^8 relative to the offset -> move the offset up, rescale the state
         mlo = quad_max(mlo); if (!TOK2) mhi = quad_max(mhi);    // (warp-uniform branch: full-mask shuffles)
        const float nlo = fmaxf(mlo, cr[0]), nhi = fmaxf(mhi, cr[1]);
        const float alo = ex2(cr[0] - nlo), ahi = ex2(cr[1] - nhi);
        // (the previous tile's PV wgmma completed at this tile's wgmma wait)
#pragma unroll
        for (int t = 0; t < 8; ++t) { o[0][t][0] *= alo; o[0][t][1] *= alo; o[0][t][2] *= ahi; o[0][t][3] *= ahi; }
        lacc[0] *= alo; lacc[1] *= alo; lacc[2] *= ahi; lacc[3] *= ahi;   // (FP8 PV: the row sums live here too)
        cr[0] = nlo; cr[1] = nhi;
        dlo = nlo; dhi = nhi;
      }
    }
       // P (e4m3, registers, k-steps of 32 permuted keys) x V^T (e4m3, K-major, 72 columns: 64 dims + 8 copies of
        // the row sum) as an asynchronous wgmma; the next tile's wgmma wait covers it before P, o or V^T are reused
      if constexpr (FLAT) {
        auto pack2 = [&]() {   // both halves of P from the scores (32 independent chains)
#pragma unroll
          for (int kk = 0; kk < 2; ++kk) {
            const float* sv = s + 16 * kk;
            pa[kk][0] = e4m3x4f(ex2(fmaf(sv[0], ssc, -dlo)), ex2(fmaf(sv[1], ssc, -dlo)), ex2(fmaf(sv[4], ssc, -dlo)), ex2(fmaf(sv[5], ssc, -dlo)));
            pa[kk][1] = e4m3x4f(ex2(fmaf(sv[2], ssc, -dhi)), ex2(fmaf(sv[3], ssc, -dhi)), ex2(fmaf(sv[6], ssc, -dhi)), ex2(fmaf(sv[7], ssc, -dhi)));
            pa[kk][2] = e4m3x4f(ex2(fmaf(sv[8], ssc, -dlo)), ex2(fmaf(sv[9], ssc, -dlo)), ex2(fmaf(sv[12], ssc, -dlo)), ex2(fmaf(sv[13], ssc, -dlo)));
            pa[kk][3] = e4m3x4f(ex2(fmaf(sv[10], ssc, -dhi)), ex2(fmaf(sv[11], ssc, -dhi)), ex2(fmaf(sv[14], ssc, -dhi)), ex2(fmaf(sv[15], ssc, -dhi)));
          }
        };
        pack2();
        if (chk) {
          // an e4m3 byte above 0x78 (P > 256: a score past its row's offset + 8) sets bit 7 when 0x07 is added
          constexpr uint32_t PB = 0x07070707u;
          const uint32_t ov = ((pa[0][0] + PB) | (pa[0][1] + PB) | (pa[0][2] + PB) | (pa[0][3] + PB) |
                               (pa[1][0] + PB) | (pa[1][1] + PB) | (pa[1][2] + PB) | (pa[1][3] + PB)) & 0x80808080u;
          if (__any_sync(0xffffffffu, ov != 0u)) {
            // rare: offsets up to the tile's row maxima, state rescaled (no PV of this tile issued yet; the previous
            // tile's finished at its end), both halves repacked (P <= 1 afterwards: one pass)
            float hlo = -INFINITY, hhi = -INFINITY;
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
              hlo = fmaxf(hlo, fmaxf(s[4 * nt], s[4 * nt + 1]));
              hhi = fmaxf(hhi, fmaxf(s[4 * nt + 2], s[4 * nt + 3]));
            }
            hlo = quad_max(hlo) * ssc;
            hhi = quad_max(hhi) * ssc;
            const float nlo = V1FX ? vx_grid8c(fmaxf(hlo, cr[0])) : fmaxf(hlo, cr[0]), nhi = V1FX ? vx_grid8c(fmaxf(hhi, cr[1])) : fmaxf(hhi, cr[1]);
            const float alo = ex2(cr[0] - nlo), ahi = ex2(cr[1] - nhi);
#pragma unroll
            for (int t = 0; t < 8; ++t) { o[0][t][0] *= alo; o[0][t][1] *= alo; o[0][t][2] *= ahi; o[0][t][3] *= ahi; }
            lacc[0] *= alo; lacc[1] *= alo; lacc[2] *= ahi; lacc[3] *= ahi;
            cr[0] = nlo; cr[1] = nhi;
            dlo = nlo; dhi = nhi;
            pack2();
          }
        }
        float* odk = &o[0][0][0];
#pragma unroll
        for (int e = 0; e < 32; ++e) reg_fence(odk[e]);
#pragma unroll
        for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
#pragma unroll
        for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
        fence_proxy_async();   // every warp's V^T for this tile written (and visible to the async proxy)
        wgsync(wgi);
        wgmma_fence();
          wgmma_m64n72k32_e4m3(odk, lacc, pa[0], vdesc_c);
          wgmma_m64n72k32_e4m3(odk, lacc, pa[1], vdesc_c + 2);
        wgmma_commit();
      }
#pragma unroll
      for (int kk = 0; kk < (FLAT ? 0 : 2); ++kk) {
        const float* sv = s + 16 * kk;
        if constexpr (V1FX) {
          auto pack = [&]() {   // codes of P x 2^1 (b = 135 + 1 - d); true if one passed 126 (a score past the offset + 7.75)
            const float blo = 136.f - dlo, bhi = 136.f - dhi;
            const uint32_t sc2 = vx_h2dup(ssc), bblo = vx_h2dup(fminf(blo, 6.0e4f)), bbhi = vx_h2dup(fminf(bhi, 6.0e4f));   // f16 bias clamp
            const uint32_t y0 = vx_yh(sh[8 * kk + 0], sc2, bblo), y1 = vx_yh(sh[8 * kk + 2], sc2, bblo);
            const uint32_t y2 = vx_yh(sh[8 * kk + 1], sc2, bbhi), y3 = vx_yh(sh[8 * kk + 3], sc2, bbhi);
            const uint32_t y4 = vx_yh(sh[8 * kk + 4], sc2, bblo), y5 = vx_yh(sh[8 * kk + 6], sc2, bblo);
            const uint32_t y6 = vx_yh(sh[8 * kk + 5], sc2, bbhi), y7 = vx_yh(sh[8 * kk + 7], sc2, bbhi);
            pa[kk][0] = __byte_perm(y0, y1, 0x6420); pa[kk][1] = __byte_perm(y2, y3, 0x6420);
            pa[kk][2] = __byte_perm(y4, y5, 0x6420); pa[kk][3] = __byte_perm(y6, y7, 0x6420);
            const uint32_t ym = vx_hmax(vx_hmax(vx_hmax(y0, y1), vx_hmax(y2, y3)), vx_hmax(vx_hmax(y4, y5), vx_hmax(y6, y7)));
            return max(ym & 0xffffu, ym >> 16) > 0x587eu;
          };
          const bool ov = pack();
          if (kk == 1 && chk) wgmma_wait<0>();   // the half-0 PV, on the uniform path (the rescale below may scale o)
          if (chk && __any_sync(0xffffffffu, ov)) {
            // rare: offsets up to this half's row maxima (codes <= 64 afterwards), state rescaled, this half repacked; on half 1
            // the half-0 PV wgmma may still accumulate into o, so it is waited for first
            float hlo = mp_h2maxf(vx_hmax(vx_hmax(sh[8 * kk + 0], sh[8 * kk + 2]), vx_hmax(sh[8 * kk + 4], sh[8 * kk + 6])));
            float hhi = mp_h2maxf(vx_hmax(vx_hmax(sh[8 * kk + 1], sh[8 * kk + 3]), vx_hmax(sh[8 * kk + 5], sh[8 * kk + 7])));
            hlo = quad_max(hlo) * ssc;
            hhi = quad_max(hhi) * ssc;
            const float nlo = V1FX ? vx_grid8c(fmaxf(hlo, cr[0])) : fmaxf(hlo, cr[0]), nhi = V1FX ? vx_grid8c(fmaxf(hhi, cr[1])) : fmaxf(hhi, cr[1]);
            const float alo = ex2(cr[0] - nlo), ahi = ex2(cr[1] - nhi);
            if (kk == 1) {   // (half-0 PV waited above, uniformly)
              float* odw = &o[0][0][0];
#pragma unroll
              for (int e = 0; e < 32; ++e) reg_fence(odw[e]);
#pragma unroll
              for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
            }
#pragma unroll
            for (int t = 0; t < 8; ++t) { o[0][t][0] *= alo; o[0][t][1] *= alo; o[0][t][2] *= ahi; o[0][t][3] *= ahi; }
            lacc[0] *= alo; lacc[1] *= alo; lacc[2] *= ahi; lacc[3] *= ahi;
            cr[0] = nlo; cr[1] = nhi;
            dlo = nlo; dhi = nhi;
            pack();
          }
        } else if constexpr (V2X) {   // codes of P x 2^0 (b = 135 + 0 - d)
          const float blo = 135.f - dlo, bhi = 135.f - dhi;
          const uint32_t sc2 = vx_h2dup(ssc), bblo = vx_h2dup(fminf(blo, 6.0e4f)), bbhi = vx_h2dup(fminf(bhi, 6.0e4f));   // f16 bias clamp
          pa[kk][0] = __byte_perm(vx_yh(sh[8 * kk + 0], sc2, bblo), vx_yh(sh[8 * kk + 2], sc2, bblo), 0x6420);
          pa[kk][1] = TOK2 ? 0u : __byte_perm(vx_yh(sh[8 * kk + 1], sc2, bbhi), vx_yh(sh[8 * kk + 3], sc2, bbhi), 0x6420);
          pa[kk][2] = __byte_perm(vx_yh(sh[8 * kk + 4], sc2, bblo), vx_yh(sh[8 * kk + 6], sc2, bblo), 0x6420);
          pa[kk][3] = TOK2 ? 0u : __byte_perm(vx_yh(sh[8 * kk + 5], sc2, bbhi), vx_yh(sh[8 * kk + 7], sc2, bbhi), 0x6420);
        } else {
        pa[kk][0] = e4m3x4f(ex2(fmaf(sv[0], ssc, -dlo)), ex2(fmaf(sv[1], ssc, -dlo)), ex2(fmaf(sv[4], ssc, -dlo)), ex2(fmaf(sv[5], ssc, -dlo)));
        pa[kk][1] = TOK2 ? 0u : e4m3x4f(ex2(fmaf(sv[2], ssc, -dhi)), ex2(fmaf(sv[3], ssc, -dhi)), ex2(fmaf(sv[6], ssc, -dhi)), ex2(fmaf(sv[7], ssc, -dhi)));
        pa[kk][2] = e4m3x4f(ex2(fmaf(sv[8], ssc, -dlo)), ex2(fmaf(sv[9], ssc, -dlo)), ex2(fmaf(sv[12], ssc, -dlo)), ex2(fmaf(sv[13], ssc, -dlo)));
        pa[kk][3] = TOK2 ? 0u : e4m3x4f(ex2(fmaf(sv[10], ssc, -dhi)), ex2(fmaf(sv[11], ssc, -dhi)), ex2(fmaf(sv[14], ssc, -dhi)), ex2(fmaf(sv[15], ssc, -dhi)));
        }
           // each half of P goes to the tensor cores as soon as it is packed
          float* od = &o[0][0][0];
          if (kk == 0) {   // every warp's V^T for this tile written (and visible to the async proxy)
            fence_proxy_async();
            wgsync(wgi);
          }
          if (kk == 0) {
#pragma unroll
            for (int e = 0; e < 32; ++e) reg_fence(od[e]);
#pragma unroll
            for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
          }
#pragma unroll
          for (int e = 0; e < 4; ++e) asm volatile("" : "+r"(pa[kk][e]));
          wgmma_fence();
          if (SPLIT_LAST_PV) {   //  V^T rows 32..71 start 32 x 64 B = 2048 B on (4 sw64 atoms: +128 in the desc)
            // kk 0 is split too (one group {n32, n40}): ptxas serializes every wgmma of the instance otherwise
            wgmma_m64n32k32_e4m3(od, pa[kk], vdesc_c + 2 * kk);
            if (kk == 1) wgmma_commit();
            wgmma_m64n40k32_e4m3(od + 16, lacc, pa[kk], vdesc_c + 2 * kk + 128);
          } else
          wgmma_m64n72k32_e4m3(od, lacc, pa[kk], VERIFY_FULL_B1 ? (FULL1_PV_DESC_HI | (full1_vdl + 2u * kk)) : vdesc_c + 2 * kk);
          wgmma_commit();
      }
      float* od = &o[0][0][0];
           // done before the next tile (no wgmma in flight across the loop edge)
          if constexpr (!SPLIT_LAST_PV && !PV_UNDER_NEXT_TILE) {   // (ONE tile, no next tile; the exit below waits per half)
          wgmma_wait<0>();
#pragma unroll
          for (int e = 0; e < 32; ++e) reg_fence(od[e]);
#pragma unroll
          for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
#pragma unroll
          for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
          }
      if (++st_c == STAGES) { st_c = 0; ph_c ^= 1u; }
      if constexpr (VERIFY_FULL_B1) {
        full1_vtb ^= full1_vtbx;
        full1_vdl ^= full1_vdlx;
      } else {
      vtb_c = reinterpret_cast<uint8_t*>(reinterpret_cast<uintptr_t>(vtb_c) ^ vtb_x);
      vdesc_c ^= vdesc_x;
      }
      if constexpr (VERIFY_FULL_B1) {
        full1_rdb = full1_rdb == (IDX_SLOTS - 1) * TILE * 4u ? 0u : full1_rdb + TILE * 4u;
        full1_wrb = full1_wrb == (IDX_SLOTS - 1) * TILE * 4u ? 0u : full1_wrb + TILE * 4u;
        full1_kst = full1_kst == (STAGES - 1) * STAGE_BYTES ? 0u : full1_kst + STAGE_BYTES;
        full1_ip += TILE;
      }
  }
  pdl_launch_dependents();
  if constexpr (SPLIT_LAST_PV) {   //  dims 0-31 red while the dims 32-63 + ones wgmma runs, then the rest + the row sum
    float* od = &o[0][0][0];
    const int j = 4 * tkh + wsub, hh = hk * 8 + g;
    __nv_bfloat16* acc = reinterpret_cast<__nv_bfloat16*>(p.ws_acc) + ((ix_t)((b * p.nc + copy) * L + j) * 16 + hh) * 64;
    const bool odd = tig & 1;
    const float mr = first ? -INFINITY : cr[0];
    const float f = (mr == -INFINITY) ? 0.f : ex2(fminf(mr, 126.f) - 38.f);
    auto red2 = [&](const int t) {   // the generic exit's lane-pair swap: one 8-byte red.v2.bf16x2 per t pair
      const float a0 = o[0][t][0] * f, a1 = o[0][t][1] * f;
      const float b0 = o[0][t + 1][0] * f, b1 = o[0][t + 1][1] * f;
      const float s0 = odd ? a0 : b0, s1 = odd ? a1 : b1;
      const float r0 = __shfl_xor_sync(0xffffffffu, s0, 1), r1 = __shfl_xor_sync(0xffffffffu, s1, 1);
      const __nv_bfloat162 w0 = __floats2bfloat162_rn(odd ? r0 : a0, odd ? r1 : a1);
      const __nv_bfloat162 w1 = __floats2bfloat162_rn(odd ? b0 : r0, odd ? b1 : r1);
      red_v2_bf16(acc + 8 * (t + (odd ? 1 : 0)) + 4 * (tig >> 1), *reinterpret_cast<const uint32_t*>(&w0), *reinterpret_cast<const uint32_t*>(&w1));
    };
    wgmma_wait<1>();   // kk 0 (n32 + n40) and kk 1 dims 0-31 (n32) landed
#pragma unroll
    for (int e = 0; e < 16; ++e) reg_fence(od[e]);
    red2(0);
    red2(2);
    __syncwarp();   // (no SASS; a scheduling fence: without it ptxas hoists the wait below over these reds)
    wgmma_wait<0>();
#pragma unroll
    for (int e = 16; e < 32; ++e) reg_fence(od[e]);
#pragma unroll
    for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
    red2(4);
    red2(6);
    const float lsum = quad_sum(0.25f * lacc[0]);
    if (tig == 0) red_f32(p.ws_l + ((b * p.nc + copy) * L + j) * 16 + hh, lsum * f);
  }
  wgmma_wait<0>();
#pragma unroll
    for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
  {
    float* od = &o[0][0][0];
#pragma unroll
    for (int e = 0; e < 32; ++e) reg_fence(od[e]);
#pragma unroll
    for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
  }
  m_r[0] = first ? -INFINITY : cr[0];
  m_r[1] = first ? -INFINITY : cr[1];
  l_r[0] = 0.25f * lacc[0];   // every lane of the quad holds the full row sum; the epilogue quad-sums
  l_r[1] = 0.25f * lacc[2];
  }

  // ---- merge: rescale to the fixed reference 2^0 and accumulate with FP32 atomics ----
  bool do_red = true;
  if (L == 1) {
    // warps 2,3 (second key half) hand their state to warps 0,1 (same heads) through shared memory
    cp_wait<0>();
    csync<WS, NT>();
    float* xs = reinterpret_cast<float*>(S.k) + ((warp & 1) * 32 + lane) * 18;
    if (wsub == 1) {
      xs[0] = m_r[0];
      xs[1] = l_r[0];
#pragma unroll
      for (int t = 0; t < 8; ++t) { xs[2 + 2 * t] = o[0][t][0]; xs[3 + 2 * t] = o[0][t][1]; }
    }
    csync<WS, NT>();
    if (wsub == 0) {
      const float m1 = xs[0], l1 = xs[1];
      const float mm = fmaxf(m_r[0], m1);
      const float f0 = (m_r[0] == -INFINITY) ? 0.f : ex2(m_r[0] - mm);
      const float f1 = (m1 == -INFINITY) ? 0.f : ex2(m1 - mm);
      m_r[0] = mm;
      l_r[0] = l_r[0] * f0 + l1 * f1;
#pragma unroll
      for (int t = 0; t < 8; ++t) {
        o[0][t][0] = o[0][t][0] * f0 + xs[2 + 2 * t] * f1;
        o[0][t][1] = o[0][t][1] * f0 + xs[3 + 2 * t] * f1;
      }
    } else {
      do_red = false;
    }
  }
  if (!SPLIT_LAST_PV && do_red) {   // (one branch, not one per row: the post-loop merge runs straight-line from a cold cache)
#pragma unroll
  for (int r = 0; r < (TOK2 ? 1 : NROW); ++r) {
    const int mt = r >> 1, hf = r & 1;
    const int j = (L == 1) ? 0 : TOK2 ? 4 * tkh + wsub : 2 * (wsub + mt) + hf;
    const int hh = hk * 8 + g;
    const float lsum = quad_sum(l_r[r]);
    const float f = (m_r[r] == -INFINITY) ? 0.f : ex2(fminf(m_r[r], 126.f) - 38.f);
    __nv_bfloat16* acc = reinterpret_cast<__nv_bfloat16*>(p.ws_acc) + ((ix_t)((b * p.nc + copy) * L + j) * 16 + hh) * 64;
    if constexpr (L == 1) {   // column c of n-tiles 0..7 = dims 16*tig + 8*c + 0..7 (8 consecutive bf16, 16-byte aligned)
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        uint4 v;
        uint32_t* w = reinterpret_cast<uint32_t*>(&v);
#pragma unroll
        for (int t = 0; t < 8; t += 2) {
          const __nv_bfloat162 b2 = __floats2bfloat162_rn(o[mt][t][2 * hf + c] * f, o[mt][t + 1][2 * hf + c] * f);
          w[t >> 1] = *reinterpret_cast<const uint32_t*>(&b2);
        }
        red_v4_bf16(acc + 16 * tig + 8 * c, v);
      }
    } else if constexpr (!TOK2) {   // one 16-byte red.v4.bf16x2 per (row, 8 dims)
      const bool o1 = tig & 1, o2 = tig & 2;
#pragma unroll
      for (int G = 0; G < 8; G += 4) {
        uint32_t a[4];   // a[i]: dims 8 (G + i) + 2 tig + {0, 1}
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const __nv_bfloat162 w = __floats2bfloat162_rn(o[mt][G + i][2 * hf] * f, o[mt][G + i][2 * hf + 1] * f);
          a[i] = *reinterpret_cast<const uint32_t*>(&w);
        }
#pragma unroll
        for (int i = 0; i < 4; i += 2) {
          const uint32_t q = __shfl_xor_sync(0xffffffffu, o1 ? a[i] : a[i + 1], 1);
          a[i] = o1 ? q : a[i];
          a[i + 1] = o1 ? a[i + 1] : q;
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const uint32_t q = __shfl_xor_sync(0xffffffffu, o2 ? a[i] : a[i + 2], 2);
          a[i] = o2 ? q : a[i];
          a[i + 2] = o2 ? a[i + 2] : q;
        }
        red_v4_bf16(acc + 8 * (G + tig), make_uint4(a[0], a[1], a[2], a[3]));   // 16 B aligned: the host checks ws_acc
      }
    } else {   // the lane-pair swap, then ONE 8-byte red.v2.bf16x2 per t pair
      const bool odd = tig & 1;
#pragma unroll
      for (int t = 0; t < 8; t += 2) {
        const float a0 = o[mt][t][2 * hf] * f, a1 = o[mt][t][2 * hf + 1] * f;
        const float b0 = o[mt][t + 1][2 * hf] * f, b1 = o[mt][t + 1][2 * hf + 1] * f;
        const float s0 = odd ? a0 : b0, s1 = odd ? a1 : b1;
        const float r0 = __shfl_xor_sync(0xffffffffu, s0, 1), r1 = __shfl_xor_sync(0xffffffffu, s1, 1);
        const __nv_bfloat162 w0 = __floats2bfloat162_rn(odd ? r0 : a0, odd ? r1 : a1);
        const __nv_bfloat162 w1 = __floats2bfloat162_rn(odd ? b0 : r0, odd ? b1 : r1);
        red_v2_bf16(acc + 8 * (t + (odd ? 1 : 0)) + 4 * (tig >> 1), *reinterpret_cast<const uint32_t*>(&w0), *reinterpret_cast<const uint32_t*>(&w1));
      }
    }
    if (tig == 0) red_f32(p.ws_l + ((b * p.nc + copy) * L + j) * 16 + hh, lsum * f);
  }
  }
  // (last-CTA finalizes): no per-thread fences; one acq_rel atomic by thread 0 after the CTA barrier
  // releases every thread's reds (cumulativity through bar.sync) and acquires the
  // others' for the last CTA's reads
  // the same for the cooperative grids (the barrier's arrive is an acq_rel atomic after a CTA barrier)
  if constexpr ((MODE & MODE_SPLIT_FIN) != 0) return true;   // split finalize: attn_finalize_kernel finalizes after this grid
  csync<WS, NT>();
  if ((FLAT && (L == 8)) && M_COOP) {
    // flat cooperative mode: every request is finalized after all CTAs have merged all their segments
  } else if (!FLAT && M_COOP) {
    const int split_idx = TOK2 ? (int)(blockIdx.x >> 1) : (int)blockIdx.x;
    int nact = fdiv_i(n_keys + chunk - 1, chunk);    // splits with keys
    int R = fdiv_i((TOK2 ? L * 8 : L * 16) + nact - 1, nact);          // rows per CTA
    // keep both divisions above the barrier wait (ptxas otherwise sinks them below the spin, where
    // they are first used); volatile asm keeps program order
    asm volatile("" : "+r"(nact), "+r"(R));
    const int r_lo = (TOK2 ? L * 8 * tkh : 0) + split_idx * R, r_hi = min(TOK2 ? L * 8 * (tkh + 1) : L * 16, r_lo + R);
    const int part = tid & 7;
    // gate row of a finalize row (qkv is an input: readable before the barrier)
    auto gate_row = [&](int rr) {
      return rr < r_hi ? *reinterpret_cast<const uint4*>(p.qkv + (ix_t)(b * L + (rr >> 4)) * p.ld_qkv + (Hq + 2 * Hkv) * 64 + (rr & 15) * 64 + part * 8)
                       : make_uint4(0, 0, 0, 0);
    };
    const uint4 graw_first = gate_row(r_lo + (tid >> 3));   // the first pass's gate rows load while the barrier waits
      if (tid == 0) {
      int* c = p.ws_cnt + WS_COOP + bpc;   // one arrival per split with keys
      if (cnt_arrive(c, nact)) {
      } else {
        cnt_wait_zero(c);
      }
    }
    csync<WS, NT>();
    for (int rbase = r_lo; rbase < r_hi; rbase += NT / 8) {   // warp-uniform trip count (shuffles below)
      const int rr = rbase + (tid >> 3);
      const bool act = rr < r_hi;
      const int j = act ? rr >> 4 : 0, hh = act ? rr & 15 : 0;
      const uint4 graw = rbase == r_lo ? graw_first : gate_row(rr);
      float y[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      float lsum = 0.f;
      if (p.nc == 1) {   // one copy: read now, zero after the output store
        if (act) {
          float4 xa, xb;
          float lc;
          ws_load<L>(p, b, j, hh, part, xa, xb, lc);
          y[0] = xa.x; y[1] = xa.y; y[2] = xa.z; y[3] = xa.w; y[4] = xb.x; y[5] = xb.y; y[6] = xb.z; y[7] = xb.w;
          lsum = lc;
        }
      } else {
        sum_copies<L>(p, b, j, hh, part, act, y, lsum);
      }
      const uint4 ov = finalize_row(y, lsum, vscale, graw);
      if (act) *reinterpret_cast<uint4*>(p.out + (ix_t)(b * L + j) * (Hq * 64) + hh * 64 + part * 8) = ov;
      if (act && p.nc == 1) ws_zero<L>(p, b, j, hh, part);   // the copy's row back to zero for the next call
    }
  } else {
  if (tid == 0) {
    const int mine = end - start;
    int old;
    asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n" : "=r"(old) : "l"(p.ws_cnt + WS_MERGE + b), "r"(mine) : "memory");
    S.flag = (old + mine == n_keys);
  }
  csync<WS, NT>();
  if (S.flag) {
  // ---- last CTA: sum the copies, normalize, rmsnorm * sigmoid(gate), store; reset the workspace ----
  if (p.nc == 1) {
    finalize_one_copy<L, NT>(p, b, vscale);
  } else
  {
    const int part = tid & 7;
    for (int rr = tid >> 3; rr < L * 16; rr += NT / 8) {
      const int j = rr >> 4, hh = rr & 15;
      float y[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      float lsum = 0.f;
      const uint4 graw = *reinterpret_cast<const uint4*>(p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (Hq + 2 * Hkv) * 64 + hh * 64 + part * 8);
      sum_copies<L>(p, b, j, hh, part, true, y, lsum);
      const uint4 ov = finalize_row(y, lsum, vscale, graw);
      *reinterpret_cast<uint4*>(p.out + (ix_t)(b * L + j) * (Hq * 64) + hh * 64 + part * 8) = ov;
    }
  }
  if (tid == 0) p.ws_cnt[WS_MERGE + b] = 0;
  }
  }
     // consumers' shared memory is reused by the next segment
   if constexpr (WS) role_split_sync();   // shared memory is reused by the next segment
   else __syncthreads();
  }
  return true;
}

template <int L, bool WS, int NT>
__device__ __forceinline__ void flat_finalize(const Params& p) {
  const int tid = threadIdx.x;
  pdl_wait();   // a CTA without segments has not waited yet (the gate rows are qkv)
  const int G = gridDim.x * gridDim.y;
  const int c = blockIdx.x + gridDim.x * blockIdx.y;
     // (thread 0's acq_rel arrive releases the CTA's reds)
  csync<WS, NT>();
  if (tid == 0) {
    int* ac = p.ws_cnt + WS_GRID;
    if (!cnt_arrive(ac, G)) cnt_wait_zero(ac);
  }
  csync<WS, NT>();
  const int rows = p.B * L * 16;
  const int R = fdiv_i(rows + G - 1, G);
  const int r_lo = c * R, r_hi = min(rows, r_lo + R);
  const float vscale = __ldg(p.v_scale);
  const int part = tid & 7;
  for (int rbase = r_lo; rbase < r_hi; rbase += NT / 8) {   // warp-uniform trip count (shuffles below)
    const int r = rbase + (tid >> 3);
    const bool act = r < r_hi;
    const int b = act ? r / (L * 16) : 0, rr = act ? r % (L * 16) : 0;
    const int j = rr >> 4, hh = rr & 15;
    const uint4 graw = act ? *reinterpret_cast<const uint4*>(p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (Hq + 2 * Hkv) * 64 + hh * 64 + part * 8)
                           : make_uint4(0, 0, 0, 0);
    float y[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float lsum = 0.f;
    sum_copies<L>(p, b, j, hh, part, act, y, lsum);
    const uint4 ov = finalize_row(y, lsum, vscale, graw);
    if (act) *reinterpret_cast<uint4*>(p.out + (ix_t)(b * L + j) * (Hq * 64) + hh * 64 + part * 8) = ov;
  }
}

// One body for every shape. EX 0: all fields from Params. EX 1 (batch 1 sliding), 2 (per-request), 3 (flat): the fields below are compile-time
// constants, and launch() takes an EX instance only after checking every field against them. EX 4: the fields stay in Params; the kernel adds a producer warpgroup
// (128 threads, setmaxnreg 32 / 232, one CTA per SM), so the consumers never issue a K / V copy; the epilogue and every memory ordering are the per-request kernel's own.
// exact-shape table {
// The fixed fields of each exact-shape instance (EX 1-3): exact_fields compiles them in, and launch() takes the instance
// only when the call's fields equal them (exact_match). One row per instance; the head layout (Hq, Hkv, ROWB) is
// compile-time in every instance. ns_magic = ceil(2^32 / n_splits). EXACT_<form>: batch, window, n_splits, nc, coop of
// that form's exact shape (ATTN_ROUTES carries the same numbers); flat = EX 3.
struct ExactRow { int B, window, n_splits, nc, coop, flat; };
#define EXACT_DEC_SLIDE_B1 1, 2048, 32, 1, 0
#define EXACT_DEC_SLIDE_B16 16, 2048, 8, 1, 0
#define EXACT_DEC_SLIDE_B32 32, 2048, 8, 1, 0
#define EXACT_DEC_FULL_B1 1, 0, 252, 8, 0
#define EXACT_DEC_FULL_B16 16, 0, 264, 1, 0
#define EXACT_DEC_FULL_B32 32, 0, 264, 1, 0
#define EXACT_VER_SLIDE_B1 1, 2048, 33, 1, 1
#define EXACT_VER_FULL_B1 1, 0, 252, 8, 1
template <int L, int MODE, int EX>
constexpr ExactRow exact_row() {
  if constexpr (EX == 1) return L == 1 ? ExactRow{EXACT_DEC_SLIDE_B1, 0} : ExactRow{EXACT_VER_SLIDE_B1, 0};
  else if constexpr (EX == 2 && (MODE & (MODE_EXACT_FLAT - 1)) == I_FULL_B1)
    return (MODE & MODE_NO_COOP) ? ExactRow{EXACT_DEC_FULL_B1, 0} : ExactRow{EXACT_VER_FULL_B1, 0};
  else if constexpr (EX == 2 && MODE == I_DEC_SLIDE_B16) return ExactRow{EXACT_DEC_SLIDE_B16, 0};
  else if constexpr (EX == 2 && MODE == I_DEC_SLIDE_B32) return ExactRow{EXACT_DEC_SLIDE_B32, 0};
  else if constexpr (EX == 3 && MODE == I_DEC_FULL_B16) return ExactRow{EXACT_DEC_FULL_B16, 1};
  else {
    static_assert(EX == 3 && MODE == I_DEC_FULL_B32, "exact-shape instance without a row");
    return ExactRow{EXACT_DEC_FULL_B32, 1};
  }
}
constexpr unsigned split_magic(int n) { return (unsigned)(((1ull << 32) + (unsigned long long)n - 1) / (unsigned long long)n); }
template <int L, int MODE, int EX>
static bool exact_match(const Params& p, int coop) {
  constexpr ExactRow r = exact_row<L, MODE, EX>();
  return p.flat == r.flat && p.B == r.B && p.window == r.window && p.nc == r.nc && p.n_splits == r.n_splits &&
         p.ns_magic == split_magic(r.n_splits) && coop == r.coop;
}
// } exact-shape table
template <int L, int MODE, int EX>
__device__ __forceinline__ void exact_fields(Params& p) {
  constexpr ExactRow r = exact_row<L, MODE, EX>();
  p.B = r.B; p.window = r.window; p.n_splits = r.n_splits; p.nc = r.nc; p.coop = r.coop; p.flat = r.flat;
  p.ns_magic = split_magic(r.n_splits);
}
// attn_kernel: QK-norm / RoPE / K-V store prologue, split-KV attention, merge and finalize (RMS norm, gate, BF16 out) in one grid.
// Inputs: Params (qkv, paged FP8 K / V caches, page table, lengths, scales, workspace). L = q_len (1 or 8).
// Grid: per-request (FLAT false): (splits [x 2 with MODE_TOKEN_SPLIT, x 4 with MODE_HEAD_SPLIT], requests); flat (FLAT true): (CTAs),
//   each CTA an equal share of all requests' keys laid end to end, as a list of segments.
// Block: Cfg<L, FLAT, W>::NTX threads: NT consumers (one warpgroup per KV head at q_len 8; 128 threads at q_len 1) plus,
//   flat or EX 4, a producer warpgroup that copies K / V tiles into a shared-memory stage ring (mbarrier full / empty).
// Merge: red atomics of rescaled partial O (BF16) and row sums (FP32) into ws_acc / ws_l; the finalize runs in the last CTA of a
//   request (counter in ws_cnt), after a grid barrier (cooperative), or in attn_finalize_kernel (MODE_SPLIT_FIN).
// Precision: as the module docstring states. MODE bits and EX: see MODE_* above and exact_fields.
// ws_acc, ws_l, ws_cnt: zero at entry and exit of every call; nothing derived from inputs survives a call.
template <int L, bool FLAT, int MODE = 0, int EX = 0>
__global__ void __launch_bounds__(Cfg<L, FLAT, FLAT || EX == 4>::NTX, Cfg<L, FLAT, FLAT || EX == 4>::MINB) attn_kernel(const __grid_constant__ Params p_in) {
  constexpr bool W = EX == 4;
  std::conditional_t<(EX >= 1 && EX <= 3), Params, const Params&> p = p_in;
  if constexpr (EX >= 1 && EX <= 3) exact_fields<L, MODE, EX>(p);
  pdl_wait();   // node 1: no input read before the wait (producer warps included)
  constexpr int NT = Cfg<L, FLAT>::NT;
  constexpr int STAGES = Cfg<L, FLAT>::STAGES;
  constexpr int IDX_SLOTS = 2 * STAGES;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  // 1024-byte aligned base: the 128B-swizzled tiles must start on swizzle-pattern boundaries (wgmma)
  Smem<L, FLAT, FLAT || W>& S = *reinterpret_cast<Smem<L, FLAT, FLAT || W>*>(smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u));
  if (!FLAT) {
    // grid (n_splits, B): request b, split s of its window / context
    constexpr bool B1 = EX == 1 || (EX == 2 && (MODE & (MODE_LAZY - 1)) == (MODE_B1 | MODE_COOP));
    const int split = (MODE & MODE_HEAD_SPLIT) ? (int)(blockIdx.x >> 2) : (MODE & MODE_TOKEN_SPLIT) ? (int)(blockIdx.x >> 1) : (int)blockIdx.x, b = B1 ? 0 : (int)blockIdx.y;
    const int seq_ld = __ldg(p.seq_lens + b);
    // batch 1: speculate seq = width - L, so the window's page indices go out with the length load; segment() checks
    // the real length before any K/V address or softmax work and a miss redoes the segment with it
    constexpr bool SPEC = B1 && !W;
    // batch 1 full (no window): splits over the table's capacity, max_pages + L keys from 0 (seq <= max_pages), so a split's range
    // needs no length; segment() masks by the length and returns from a split past it
    constexpr bool CAP = !FLAT && (MODE & (MODE_EXACT_FLAT - 1)) == I_FULL_B1;
    static_assert(!CAP || (EX == 2 && !W), "capacity splits: the exact batch 1 full rows (window 0)");
    auto per_request = [&](auto role) {   // (one copy per role, so ptxas allocates each under its setmaxnreg budget)
    constexpr int ROLE = decltype(role)::value;
    int seq = SPEC && p.window ? p.max_pages - L : seq_ld;
    for (;;) {
    const int lo = p.window ? max(0, seq + 1 - p.window) : 0;
    const int n_keys = seq + L - lo;
    // plain split-KV: whole tiles per split (the per-CTA tile count is what costs); trailing splits may get no keys:
    // they skip the workspace merge (the merge counts keys, the cooperative finalize counts the splits with keys).
    const int ntl = (((CAP ? p.max_pages + L : n_keys) + 63) >> 6) + p.n_splits - 1;
    const int chunk = (p.ns_magic ? (int)__umulhi((unsigned)ntl, p.ns_magic) : ntl) << 6;
    int start = lo + split * chunk;
    int end = min(seq + L, start + chunk);
    if (CAP ? start >= p.max_pages + L : start >= end) {
      if (SPEC && seq != seq_ld) { seq = seq_ld; continue; }   // (an empty split only on the real length)
      return;
    }
    if (segment<L, FLAT, ROLE, MODE | (W ? MODE_WS : 0)>(p, S, b, split == 0, start, end, seq, n_keys, EX == 3 ? split - fdiv_i(split, p.nc) * p.nc : copy_of(split, p.nc),
                                  chunk, false, SPEC && p.window ? seq_ld : -1))
      return;
    seq = seq_ld;   // (miss: the segment again with the real length)
    }
    };
    if constexpr (W) {
      if (threadIdx.x >= NT) {   // producer warpgroup
        asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(Cfg<L, false, true>::PREGS));
        per_request(std::integral_constant<int, 1>());
      } else {   // consumer warpgroups (one per KV head)
        asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(Cfg<L, false, true>::CREGS));
        per_request(std::integral_constant<int, 2>());
      }
      return;
    } else {
      per_request(std::integral_constant<int, 0>());
      return;
    }
  }
  if constexpr (FLAT) {   // (the flat kernel always has the producer warpgroup: Cfg<L, true>::WS)
  // every request boundary costs a CTA that crosses it a whole extra segment (q staging, pipeline refill,
  // merge), so the shares are cut in a virtual key space with SEGMENT_COST_KEYS keys inserted before each
  // request after the first, then mapped back (a CTA crossing a boundary gets SEGMENT_COST_KEYS fewer real keys).
  // SEGMENT_COST_KEYS is that segment's cost in keys.
  constexpr int SEGMENT_COST_KEYS = (L == 8) ? 600 : (MODE == I_DEC_FULL_B16 ? 500 : 400);
  // virtual -> real key position: the last request whose virtual start (cum[b] + b * SEGMENT_COST_KEYS) is <= v
  auto vmap = [&](int v) -> int {
    int lo_b = 0, hi_b = p.B - 1;
    while (lo_b < hi_b) {
      const int mid = (lo_b + hi_b + 1) >> 1;
      if (S.cum[mid] + mid * SEGMENT_COST_KEYS <= v) lo_b = mid; else hi_b = mid - 1;
    }
    return min(v - lo_b * SEGMENT_COST_KEYS, S.cum[lo_b + 1]);
  };
  // segment list in shared memory (keeps the per-segment loop state out of registers): the requests that real key
  // range [cs, ce) covers, with each one's part of it; one thread writes it
  auto build_segments = [&](int cs, int ce) {
    int b = 0, n = 0;
    while (S.cum[b + 1] <= cs) ++b;
    for (; b < p.B && S.cum[b] < ce && n < MAXSEG; ++b) {
      S.seg[n][0] = b;
      S.seg[n][1] = max(cs, S.cum[b]) - S.cum[b];
      S.seg[n][2] = min(ce, S.cum[b + 1]) - S.cum[b];
      ++n;
    }
    S.nseg = n;
  };
  // grid (G): CTA c takes keys [c*T/G, (c+1)*T/G) of all requests' keys laid end to end (equal work)
  // warp 0 computes the key range and the segment list right after its prefix sums (one request per lane)
  constexpr bool fpart = L == 1;   // (compile time: no run-time branch in the main flow)
  if constexpr (L == 1) {
    if (threadIdx.x == 32) {   // the first segment's stage barriers (segment skips its init for that segment)
      for (int st = 0; st < Cfg<L, FLAT>::STAGES; ++st) {
        mbar_init_n(&S.full[st], Cfg<L, FLAT>::NP);
        mbar_init_n(&S.empty[st], Cfg<L, FLAT>::NT);
      }
      mbar_fence_init();
    }
  }
  if (threadIdx.x < 32) {
    int run = 0;
    int incl_l = 0, n_l = 0, seq_l = 0;
    for (int b0 = 0; b0 < p.B; b0 += 32) {
      const int b = b0 + (int)threadIdx.x;
      int n = 0;
      if (b < p.B) {
        const int seq = __ldg(p.seq_lens + b);
        const int lo = p.window ? max(0, seq + 1 - p.window) : 0;
        n = seq + L - lo;
        seq_l = seq;
      }
      int incl = n;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const int t = __shfl_up_sync(0xffffffffu, incl, o);
        if ((int)threadIdx.x >= o) incl += t;
      }
      if (b < p.B) S.cum[b + 1] = run + incl;
      run += __shfl_sync(0xffffffffu, incl, 31);
      incl_l = incl;
      n_l = n;
    }
    if (threadIdx.x == 0) S.cum[0] = 0;
    if (fpart && p.B > 32) {   // many requests: the generic partition by lane 0 (after the whole prefix sum)
      __syncwarp();
      if (threadIdx.x == 0) {
        const int64_t Tg = (int64_t)S.cum[p.B] + (SEGMENT_COST_KEYS > 0 ? (int64_t)(p.B - 1) * SEGMENT_COST_KEYS : 0);
        int csg = (int)((int64_t)blockIdx.x * Tg / gridDim.x), ceg = (int)((int64_t)(blockIdx.x + 1) * Tg / gridDim.x);
        if (SEGMENT_COST_KEYS > 0) {
          csg = vmap(csg);
          ceg = vmap(ceg);
        }
        build_segments(csg, ceg);
        S.fcs = csg;
        S.fce = ceg;
      }
    } else if (fpart) {   // (one iteration above: lane b holds cum[b + 1] = incl_l, cum[b] = incl_l - n_l; lanes >= B: n = 0)
      const unsigned FULL = 0xffffffffu;
      const int lane_f = (int)threadIdx.x;
      const int excl = incl_l - n_l;
      const int64_t Tf = (int64_t)__shfl_sync(FULL, incl_l, 31) + (SEGMENT_COST_KEYS > 0 ? (int64_t)(p.B - 1) * SEGMENT_COST_KEYS : 0);
      const int cf = blockIdx.x, Gf = EX == 3 ? p.n_splits : (int)gridDim.x;   // EX 3: n_splits is the exact row's constexpr (= the grid)
      int csf = (int)((int64_t)cf * Tf / Gf), cef = (int)((int64_t)(cf + 1) * Tf / Gf);
      if (SEGMENT_COST_KEYS > 0) {   // virtual -> real: the last request whose virtual start (cum[b] + b * SEGMENT_COST_KEYS) is <= v
        const int vstart = excl + lane_f * SEGMENT_COST_KEYS;
        const unsigned ms = __ballot_sync(FULL, lane_f < p.B && vstart <= csf);
        const unsigned me = __ballot_sync(FULL, lane_f < p.B && vstart <= cef);
        const int bs = 31 - __clz(ms), be = 31 - __clz(me);   // (lane 0 always qualifies: virtual start 0)
        const int is = __shfl_sync(FULL, incl_l, bs), ie = __shfl_sync(FULL, incl_l, be);
        csf = min(csf - bs * SEGMENT_COST_KEYS, is);
        cef = min(cef - be * SEGMENT_COST_KEYS, ie);
      }
      // segment list: the requests with cum[b + 1] > cs and cum[b] < ce (a contiguous run of lanes)
      const bool in = lane_f < p.B && incl_l > csf && excl < cef;
      const unsigned mi = __ballot_sync(FULL, in);
      const int rank = __popc(mi & ((1u << lane_f) - 1u));
      if (in && rank < MAXSEG) {
        S.seg[rank][0] = lane_f;
        S.seg[rank][1] = max(csf, excl) - excl;
        S.seg[rank][2] = min(cef, incl_l) - excl;
      }
      if (lane_f == 0) {
        S.nseg = min(__popc(mi), MAXSEG);
        S.fcs = csf;
        S.fce = cef;
      }
      if (mi != 0u && csf < cef) {
        const int b0 = __ffs(mi) - 1;
        const int seqb = __shfl_sync(FULL, seq_l, b0), exb = __shfl_sync(FULL, excl, b0), inb = __shfl_sync(FULL, incl_l, b0);
        const int lob = p.window ? max(0, seqb + 1 - p.window) : 0;
        const int s0 = max(csf, exb) - exb + lob, s1 = min(cef, inb) - exb + lob;
        const int cend = min(min(s1, seqb), s0 + Cfg<L, FLAT>::STAGES * TILE);
        if (cend > s0) {
          const long long e0 = (long long)b0 * p.max_pages + s0;
          const long long e1 = (long long)b0 * p.max_pages + (cend - 1);
          const long long l0 = e0 >> 5, l1 = e1 >> 5;   // 128-byte lines of int32 page indices
          if (l0 + lane_f <= l1) asm volatile("prefetch.global.L2 [%0];" ::"l"(p.page_table + ((l0 + lane_f) << 5)));
        }
      }
    }
  }
  __syncthreads();
  const int64_t T0 = S.cum[p.B];
  const int64_t T = T0 + (int64_t)(p.B - 1) * SEGMENT_COST_KEYS;
  const int c = blockIdx.x, G = EX == 3 ? p.n_splits : (int)gridDim.x;   // EX 3: n_splits is the exact row's constexpr (= the grid)
  int cs, ce;
  if constexpr (fpart) {   // (computed by warp 0)
    cs = S.fcs;
    ce = S.fce;
  } else {
    cs = (int)((int64_t)c * T / G);
    ce = (int)((int64_t)(c + 1) * T / G);
  }
  if (!fpart) {   // virtual -> real key positions
    cs = vmap(cs);
    ce = vmap(ce);
  }
  if (cs >= ce) {
    if constexpr (L == 8) {
      if (p.coop) {   // still part of the grid-wide finalize
        if (threadIdx.x < Cfg<L, FLAT>::NT) flat_finalize<L, true, Cfg<L, FLAT>::NT>(p);
      }
    }
    return;
  }
  if (threadIdx.x == 0 && !fpart) build_segments(cs, ce);
  if (!fpart) __syncthreads();   // (warp 0 wrote the list before the barrier above)
  const int nseg = S.nseg;
  auto run_segments = [&](auto role) {
    constexpr int R = decltype(role)::value;
#pragma unroll 1
    for (int k = 0; k < nseg; ++k) {
      const int b = S.seg[k][0];
      const int seq = __ldg(p.seq_lens + b);
      const int lo = p.window ? max(0, seq + 1 - p.window) : 0;
      const int n_keys = seq + L - lo;
      const int s0 = S.seg[k][1] + lo, s1 = S.seg[k][2] + lo;
      if (s0 < s1) {
        segment<L, FLAT, R, MODE>(p, S, b, s0 == lo, s0, s1, seq, n_keys, EX == 3 ? c - fdiv_i(c, p.nc) * p.nc : copy_of(c, p.nc), 0,
                            L == 1 && k == 0);
      }
    }
       // the producer leaves with its copies landed
  };
  // separate code for the two roles, so the producer warpgroup can hand its registers to the consumers
  if (threadIdx.x >= Cfg<L, FLAT>::NT) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(Cfg<L, FLAT>::PREGS));
    run_segments(std::integral_constant<int, 1>());
  } else {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(Cfg<L, FLAT>::CREGS));
    run_segments(std::integral_constant<int, 2>());
    if constexpr (L == 8) {
      if (p.coop) flat_finalize<L, true, Cfg<L, FLAT>::NT>(p);
    }
  }
  }
}

}  // namespace

// ws_acc, ws_l, ws_cnt: zero at entry and exit of every call; nothing derived from inputs survives a call.
template <int L, bool EARLY>   // grid (L * 16 / rows per CTA, B), block 8 threads per row; EARLY: launched early (fin_early)
__global__ void __launch_bounds__(128, 2) attn_finalize_kernel(const __grid_constant__ Params p) {   // finalize as its own grid behind the attention grid (PDL)
  const int tid = threadIdx.x, b = blockIdx.y, part = tid & 7;
  const int rr = blockIdx.x * (blockDim.x >> 3) + (tid >> 3), j = rr >> 4, hh = rr & 15;
  const uint4 graw = *reinterpret_cast<const uint4*>(p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (Hq + 2 * Hkv) * 64 + hh * 64 + part * 8);   // qkv is ready: attention's trigger is past its own wait
  pdl_launch_dependents();
  uint4 ov;
  if constexpr (EARLY) {
  // two trips through one body (not unrolled, so both run the same instructions): trip 0 with every memory operation
  // predicated off while attention's grid runs, which fetches the body's instructions under the wait; trip 1 finalizes
#pragma unroll 1
  for (int trip = 0; trip < 2; ++trip) {
    const bool act = trip == 1;
    if (act) pdl_wait();   // attention's grid is complete: its reds are performed and visible
    const float vscale = act ? __ldg(p.v_scale) : 1.f;
    float y[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float lsum = 0.f;
    sum_copies<L, true>(p, b, j, hh, part, act, y, lsum);
    ov = finalize_row(y, lsum, vscale, graw);
  }
  } else {
  pdl_wait();   // attention's grid is complete: its reds are performed and visible
  const float vscale = __ldg(p.v_scale);
  float y[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  float lsum = 0.f;
  sum_copies<L>(p, b, j, hh, part, true, y, lsum);
  ov = finalize_row(y, lsum, vscale, graw);
  }
  *reinterpret_cast<uint4*>(p.out + (ix_t)(b * L + j) * (Hq * 64) + hh * 64 + part * 8) = ov;
}

// launch forms {
// One row per way the module launches an attn_kernel instance; the Python route table picks the row (ATTN_FORM_* there,
// same order). coop: the instance finalizes behind a grid barrier, so its whole grid must be resident; when it is not,
// launch() takes fallback (the occupancy guard). gx: CTAs per split (2: two token halves, 4: token half x KV head). fin_rows: rows per CTA of the
// second grid (attn_finalize_kernel) that runs the finalize, 0 = none. exact: the row's compile-time fields (exact_row) are checked against the
// call's; a mismatch takes generic.
typedef void (*KernFn)(const Params);
typedef bool (*ExactFn)(const Params&);
struct Form {
  KernFn kern;
  int ntx, smem, coop, gx, fin_rows, fallback, generic;
  ExactFn exact;
  KernFn fin;
  int rows;   // rows per request
};
template <int L, int MODE, int EX>
static ExactFn exact_fn() {
  if constexpr (EX >= 1 && EX <= 3) return [](const Params& p) { return exact_match<L, MODE, EX>(p, p.coop); };
  else return nullptr;
}
template <int L, bool FLAT, int MODE = 0, int EX = 0>
static Form form(int coop, int fallback = -1, int gx = 1, int fin_rows = 0, int generic = -1) {
  constexpr bool W = FLAT || EX == 4;
  return Form{attn_kernel<L, FLAT, MODE, EX>, (MODE & MODE_HEAD_SPLIT) ? 128 : Cfg<L, FLAT, W>::NTX, (int)sizeof(Smem<L, FLAT, W>) + 1024, coop, gx,
              fin_rows, fallback, generic, exact_fn<L, MODE, EX>(), attn_finalize_kernel<L, fin_early<FLAT, MODE>()>, L * 16};
}
enum {
  DEC_REQ, DEC_REQ_COOP, DEC_ONE_TILE, DEC_ONE_TILE_COOP, DEC_B1, DEC_B1_COOP, DEC_B1_ONE_TILE, DEC_B1_ONE_TILE_COOP,
  DEC_FLAT, DEC_FLAT_EVICT_FIRST, DEC_FULL_B16, DEC_FULL_B32, DEC_SLIDE_B1, DEC_SLIDE_B16, DEC_SLIDE_B32, DEC_FULL_B1,
  VER_REQ, VER_REQ_COOP, VER_ONE_TILE, VER_ONE_TILE_COOP, VER_B1, VER_B1_COOP, VER_B1_ONE_TILE, VER_B1_ONE_TILE_COOP,
  VER_FLAT, VER_FLAT_COOP, VER_TOKEN_SPLIT, VER_SLIDE_B1, VER_FULL_B1, VER_SLIDE_B16, VER_PRODUCER, N_FORMS
};
static const Form FORMS[N_FORMS] = {
    // q_len 1. Per request (the cooperative build is shared by all batches), one tile per split, one request.
    form<1, false, MODE_PLAIN>(0), form<1, false, MODE_B1 | MODE_COOP>(1, DEC_REQ),
    form<1, false, MODE_ONE_TILE | MODE_PLAIN>(0), form<1, false, MODE_B1 | MODE_ONE_TILE | MODE_COOP>(1, DEC_ONE_TILE),
    form<1, false, MODE_B1 | MODE_PLAIN>(0), form<1, false, MODE_B1 | MODE_COOP>(1, DEC_B1),
    form<1, false, MODE_B1 | MODE_ONE_TILE | MODE_PLAIN>(0), form<1, false, MODE_B1 | MODE_ONE_TILE | MODE_COOP>(1, DEC_B1_ONE_TILE),
    form<1, true>(0), form<1, true, I_DEC_FULL_FLAT>(0),                                 // flat; flat with evict_first K / V copies
    form<1, true, I_DEC_FULL_B16, 3>(0, -1, 1, 0, DEC_FLAT_EVICT_FIRST),               // decode full batch 16
    form<1, true, I_DEC_FULL_B32, 3>(0, -1, 1, 0, DEC_FLAT_EVICT_FIRST),               // decode full batch 32
    form<1, false, I_DEC_SLIDE_B1, 1>(0, -1, 1, 0, DEC_B1_ONE_TILE),                    // decode sliding batch 1
    form<1, false, I_DEC_SLIDE_B16, 2>(0, -1, 1, 0, DEC_REQ),                           // decode sliding batch 16
    form<1, false, I_DEC_SLIDE_B32, 2>(0, -1, 1, 0, DEC_REQ),                           // decode sliding batch 32
    form<1, false, I_DEC_FULL_B1, 2>(0, -1, 1, 1, DEC_B1),                              // decode full batch 1: finalize grid
    // q_len 8
    form<8, false, MODE_PLAIN>(0), form<8, false, MODE_COOP>(1, VER_REQ),
    form<8, false, MODE_ONE_TILE | MODE_PLAIN>(0), form<8, false, MODE_ONE_TILE | MODE_COOP>(1, VER_ONE_TILE),
    form<8, false, MODE_B1 | MODE_PLAIN>(0), form<8, false, MODE_B1 | MODE_COOP>(1, VER_B1),
    form<8, false, MODE_B1 | MODE_ONE_TILE | MODE_PLAIN>(0), form<8, false, MODE_B1 | MODE_ONE_TILE | MODE_COOP>(1, VER_B1_ONE_TILE),
    form<8, true>(0), form<8, true>(1, VER_FLAT),
    form<8, false, I_VER_TOKEN_SPLIT>(1, VER_B1_ONE_TILE_COOP, 2),                      // two token halves per split
    form<8, false, I_VER_SLIDE_B1, 1>(1, VER_TOKEN_SPLIT, 4, 16, VER_TOKEN_SPLIT),       // verify sliding batch 1: token half x KV head, finalize grid
    form<8, false, I_VER_FULL_B1, 2>(1, VER_B1_COOP, 1, 8, VER_B1_COOP),                // verify full batch 1: finalize grid
    form<8, false, I_VER_SLIDE_B16>(1, VER_REQ_COOP, 1, 16),                            // verify sliding batch 16: finalize grid
    form<8, false, MODE_COOP, 4>(1, VER_REQ_COOP),                                      // verify sliding batch 32: producer warpgroup
};
// } launch forms
// ---- decode sliding batch 1: one 16-CTA cluster per KV head, partials pushed to rank 0 over DSMEM ----
// Cluster h = KV head h (blockIdx.x >> 4), rank r = keys [lo + 128 r, lo + 128 r + 128) of the window [lo, seq]. Each CTA:
// q of its 8 heads (RMS norm, RoPE, f16 pre-scaled to log2 units), K rows register-direct, V rows to shared memory,
// S^T = K Q^T and O^T = V^T P^T on mma.sync m16n8k16 (f16 in, FP32 accumulate), softmax over its 128 keys. The rank holding
// the new token writes its E4M3 key / value row to the cache and uses the same bytes. Partials: FP32 O[8][64] and (m, l)
// per head, st.async into rank 0's slot [r]; rank 0 merges the 16 slots in rank order, then RMS norm x sigmoid(gate).
constexpr int CL_KEYS = 128;                   // keys per CTA (16 ranks x 128 = the 2048-key window)
constexpr int CL_SLOT = 64 + 4;                // receive slot per source rank (floats): O[64] of the owner's head, m, l, pad
constexpr int CL_TX = 16 * (64 + 2) * 4;       // bytes each owner (ranks 0-7, head = rank) expects per call
constexpr int CL_VROW = 80;                    // V row stride in shared memory (64 B + pad: the PV loads' 4 key rows hit 4 bank groups)
constexpr int CL_PROW = 136;                   // P row stride (f16): the 8 heads' rows on distinct banks
constexpr int CL_SMEM = 120 * 1024;            // dynamic shared memory: one CTA per SM, so the clusters spread over 32 SMs
struct ClusterSmem {
  float recv[16][CL_SLOT];                     // owners: the 16 ranks' partials of head rank
  float4 red[8][16];                           // owners: the merge's 8 rank-pair partials
  float lred[8];
  uint8_t v[CL_KEYS][CL_VROW];                 // this CTA's V rows (E4M3)
  uint32_t qh[8][36];                          // q, f16x2, 32 words per head + pad
  uint16_t pf[8][CL_PROW];                     // P (f16) per head and key
  float wmax[4][8], wsum[4][8];                // per-warp row max / sum
  uint8_t knew[64];                            // the new token's E4M3 key row (this KV head)
  uint4 craw[80], cifr[80];                    // per thread (cp.async group 0): its q / k / v part, RoPE inv_freq part
  uint2 cgate[16];                             // owners, threads 0-15: their 4 gate values
  float cscl[80][2];                           // per thread: k_scale, v_scale
  uint64_t bar;                                // rank 0: receive barrier (tx count)
};
static_assert(sizeof(ClusterSmem) <= CL_SMEM, "cluster shared memory");
__device__ __forceinline__ int ld_nc_s32(const void* a) { int r; asm volatile("ld.global.nc.s32 %0, [%1];" : "=r"(r) : "l"(a)); return r; }
__device__ __forceinline__ uint4 ld_nc_v4(const void* a) {
  uint4 r;
  asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(a));
  return r;
}
__device__ __forceinline__ uint32_t cluster_rank() { uint32_t r; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r)); return r; }
// RoPE angle pos * inv_freq reduced mod 2 pi (Cody-Waite, 3-part constant), then the hardware sin / cos (the segment prologue's form)
__device__ __forceinline__ void rope_sincos(int pos, float inv_freq, float& sn, float& cs) {
  const float ang = (float)pos * inv_freq;
  const float kq = rintf(ang * 0.15915493667125702f);
  float rr = fmaf(-kq, 6.25f, ang);
  rr = fmaf(-kq, 0.03318530693650246f, rr);
  rr = fmaf(-kq, 2.430837753308879e-10f, rr);
  __sincosf(rr, &sn, &cs);
}
// 8 BF16 (one 16-byte part of a row) -> RMS-normalized FP32 over the row's 64 dims (8 lanes, oct_sum); RoPE pairs 4 part ..
// at pos when rope
__device__ __forceinline__ void norm_rope8(const uint4& raw, int part, int pos, bool rope, const float4& if0, float (&x)[8]) {
  const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
  for (int e = 0; e < 4; ++e) {
    const float2 f = __bfloat1622float2(h2[e]);
    x[2 * e] = f.x;
    x[2 * e + 1] = f.y;
  }
  float ss = 0.f;
#pragma unroll
  for (int e = 0; e < 8; ++e) ss += x[e] * x[e];
  ss = oct_sum(ss);
  const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
  for (int e = 0; e < 8; ++e) x[e] *= r;
  if (rope) {
    const float fr[4] = {if0.x, if0.y, if0.z, if0.w};
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      float sn, cs;
      rope_sincos(pos, fr[e], sn, cs);
      const float a0 = x[2 * e], a1 = x[2 * e + 1];
      x[2 * e] = a0 * cs - a1 * sn;
      x[2 * e + 1] = a0 * sn + a1 * cs;
    }
  }
}
__global__ void __launch_bounds__(128, 1) slide_b1_cluster_kernel(const __grid_constant__ Params p) {
  extern __shared__ __align__(16) uint8_t cl_raw[];
  ClusterSmem& S = *reinterpret_cast<ClusterSmem*>(cl_raw);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
  const int hk = (int)(blockIdx.x >> 4), rank = (int)cluster_rank();
  if (rank < 8 && tid == 0) {   // the owners' receive barrier (shared memory only), visible cluster-wide after the cluster barrier
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(smem_u32(&S.bar)) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(&S.bar)), "r"(CL_TX) : "memory");
  }
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  asm volatile("barrier.cluster.wait.aligned;" ::: "memory");   // rank 0's receive barrier is initialised (ranks launch together)
  pdl_wait();   // node 1: no input read before the wait

  // ---- lengths: the window's page indices go out with the length load (speculated seq = width - 1), checked below ----
  const int seq_ld = ld_nc_s32(p.seq_lens);
  const int part = tid & 7, qh_row = tid >> 3;   // threads 0-63: q head qh_row, dims 8 part ..; 64-71 new k, 72-79 new v
  const bool qthr = tid < 64, kthr = tid >= 64 && tid < 72, vthr = tid >= 72 && tid < 80;
  const int qcol = qthr ? (hk * 8 + qh_row) * 64 : kthr ? (Hq + hk) * 64 : (Hq + Hkv + hk) * 64;
  // group 0 (cp.async, ahead of the page-dependent copies): each thread's q / k / v part, gate part, inv_freq part and scales
  if (tid < 80) {
    cp_async16(smem_u32(&S.craw[tid]), p.qkv + qcol + part * 8, 16);
    cp_async16(smem_u32(&S.cifr[tid]), p.inv_freq + 4 * part, p.rope ? 16 : 0);
    cp_async4(smem_u32(&S.cscl[tid][0]), p.k_scale);
    cp_async4(smem_u32(&S.cscl[tid][1]), p.v_scale);
  }
  if (rank < 8 && tid < 16)
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" :: "r"(smem_u32(&S.cgate[tid])), "l"(p.qkv + (Hq + 2 * Hkv) * 64 + (hk * 8 + rank) * 64 + 4 * tid));
  cp_commit();
  // lane (g, t) of warp w: key rows kl = 32 w + 16 mt + 8 hf + g, bytes 16 t .. 16 t + 15 of each (K to registers, V to smem)
  int seq = p.max_pages - 1;
  int pg[2][2];
  auto load_pages = [&](int sq) {
    const int lo = max(0, sq + 1 - p.window), nk = min(CL_KEYS, sq + 1 - lo - CL_KEYS * rank);
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        const int kl = 32 * warp + 16 * mt + 8 * hf + g;
        const int pos = lo + CL_KEYS * rank + kl;
        pg[mt][hf] = (kl < nk && pos < sq) ? ld_nc_s32(p.page_table + pos) : -1;   // -1: masked or the new token
      }
  };
  load_pages(seq);
  if (seq_ld != seq) {   // speculation miss (uniform): the real length's rows
    seq = seq_ld;
    load_pages(seq);
  }
  const int lo = max(0, seq + 1 - p.window);
  const int nk = max(0, min(CL_KEYS, seq + 1 - lo - CL_KEYS * rank));   // this CTA's keys
  const int knew_l = seq - lo - CL_KEYS * rank;                         // the new token's local key (in [0, 128) on one rank)
  uint4 kr[2][2];
#pragma unroll
  for (int mt = 0; mt < 2; ++mt)
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
      const uint32_t off = (uint32_t)pg[mt][hf] * ROWB + hk * 64 + 16 * t;
      kr[mt][hf] = pg[mt][hf] >= 0 ? ld_nc_v4(p.k_cache + off) : make_uint4(0, 0, 0, 0);
    }
#pragma unroll
  for (int mt = 0; mt < 2; ++mt)
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
      const int kl = 32 * warp + 16 * mt + 8 * hf + g;
      const bool ld = pg[mt][hf] >= 0;
      const uint32_t off = (uint32_t)pg[mt][hf] * ROWB + hk * 64 + 16 * t;
      if (kl != knew_l) cp_async16_pred(smem_u32(&S.v[kl][16 * t]), p.v_cache + (ld ? off : 0), ld ? 16 : 0, true);   // zero-filled when masked
    }
  cp_commit();
  cp_wait<1>();   // group 0 (this thread's own copies)
  const uint4 raw = tid < 80 ? S.craw[tid] : make_uint4(0, 0, 0, 0);
  const uint4 ifr = tid < 80 ? S.cifr[tid] : make_uint4(0, 0, 0, 0);
  const float4 if0 = make_float4(__uint_as_float(ifr.x), __uint_as_float(ifr.y), __uint_as_float(ifr.z), __uint_as_float(ifr.w));
  const float kscale = tid < 80 ? S.cscl[tid][0] : 1.f, vscale = tid < 80 ? S.cscl[tid][1] : 1.f;

  // ---- q (8 heads) and, on the rank holding it, the new key / value row ----
  float x[8];
  norm_rope8(raw, part, seq, p.rope != 0, if0, x);   // every thread (8-lane shuffles): q rows, the new k row; unused elsewhere
  if (qthr) {
    const float sl2 = p.scale_log2 * kscale;
#pragma unroll
    for (int e = 0; e < 4; ++e) S.qh[qh_row][4 * part + e] = pack_h2_satfinite(x[2 * e] * sl2, x[2 * e + 1] * sl2);
  }
  if (knew_l >= 0 && knew_l < CL_KEYS && (kthr || vthr)) {   // k: normalized + RoPE (x); v: the raw values
    float xv[8];
    const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float2 f = __bfloat1622float2(h2[e]);
      xv[2 * e] = f.x;
      xv[2 * e + 1] = f.y;
    }
    const float inv = __fdividef(1.f, kthr ? kscale : vscale);
    float y[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) y[e] = (kthr ? x[e] : xv[e]) * inv;
    const uint2 w = make_uint2(e4m3x4f(y[0], y[1], y[2], y[3]), e4m3x4f(y[4], y[5], y[6], y[7]));
    const int64_t loc = __ldg(p.cache_loc);
    *reinterpret_cast<uint2*>((kthr ? p.k_cache : p.v_cache) + loc * ROWB + hk * 64 + part * 8) = w;
    *reinterpret_cast<uint2*>(kthr ? &S.knew[part * 8] : &S.v[knew_l][part * 8]) = w;
  }
  cp_wait<0>();
  __syncthreads();

  // ---- S^T = K Q^T: m = keys (2 tiles per warp), n = 8 heads, k = 64 dims; k-step s, column c of {2t, 2t+1, 2t+8, 2t+9}
  // <-> dim 16 t + 4 s + {0, 1, 2, 3}, so a lane's K operand is one 16-byte chunk per row ----
#pragma unroll
  for (int mt = 0; mt < 2; ++mt)
#pragma unroll
    for (int hf = 0; hf < 2; ++hf)
      if (32 * warp + 16 * mt + 8 * hf + g == knew_l) kr[mt][hf] = *reinterpret_cast<const uint4*>(&S.knew[16 * t]);
  float sc[2][4];
#pragma unroll
  for (int mt = 0; mt < 2; ++mt) {
    sc[mt][0] = sc[mt][1] = sc[mt][2] = sc[mt][3] = 0.f;
    const uint32_t* ka = reinterpret_cast<const uint32_t*>(&kr[mt][0]);
    const uint32_t* kb = reinterpret_cast<const uint32_t*>(&kr[mt][1]);
#pragma unroll
    for (int s = 0; s < 4; ++s)
      mma_f16(sc[mt], cvt2(ka[s]), cvt2(kb[s]), cvt2h(ka[s]), cvt2h(kb[s]), S.qh[g][8 * t + 2 * s], S.qh[g][8 * t + 2 * s + 1]);
  }
  // c0 (key g, head 2t), c1 (g, 2t + 1), c2 (g + 8, 2t), c3 (g + 8, 2t + 1); masked keys -> -inf
  float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
  for (int mt = 0; mt < 2; ++mt)
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
      if (32 * warp + 16 * mt + 8 * hf + g >= nk) sc[mt][2 * hf] = sc[mt][2 * hf + 1] = -INFINITY;
      mx0 = fmaxf(mx0, sc[mt][2 * hf]);
      mx1 = fmaxf(mx1, sc[mt][2 * hf + 1]);
    }
#pragma unroll
  for (int o = 4; o < 32; o <<= 1) {
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, o));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, o));
  }
  if (g == 0) { S.wmax[warp][2 * t] = mx0; S.wmax[warp][2 * t + 1] = mx1; }
  __syncthreads();
  float m0 = fmaxf(fmaxf(S.wmax[0][2 * t], S.wmax[1][2 * t]), fmaxf(S.wmax[2][2 * t], S.wmax[3][2 * t]));
  float m1 = fmaxf(fmaxf(S.wmax[0][2 * t + 1], S.wmax[1][2 * t + 1]), fmaxf(S.wmax[2][2 * t + 1], S.wmax[3][2 * t + 1]));
  const float b0 = m0 == -INFINITY ? 0.f : m0, b1 = m1 == -INFINITY ? 0.f : m1;
  float l0 = 0.f, l1 = 0.f;
#pragma unroll
  for (int mt = 0; mt < 2; ++mt)
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
      const int kl = 32 * warp + 16 * mt + 8 * hf + g;
      const __half p0 = __float2half_rn(ex2(sc[mt][2 * hf] - b0)), p1 = __float2half_rn(ex2(sc[mt][2 * hf + 1] - b1));
      l0 += __half2float(p0);
      l1 += __half2float(p1);
      S.pf[2 * t][kl] = __half_as_ushort(p0);
      S.pf[2 * t + 1][kl] = __half_as_ushort(p1);
    }
#pragma unroll
  for (int o = 4; o < 32; o <<= 1) {
    l0 += __shfl_xor_sync(0xffffffffu, l0, o);
    l1 += __shfl_xor_sync(0xffffffffu, l1, o);
  }
  if (g == 0) { S.wsum[warp][2 * t] = l0; S.wsum[warp][2 * t + 1] = l1; }
  __syncthreads();

  // ---- O^T = V^T P^T: m = 16 dims per warp (row g <-> dim 16 w + 2 g, row g + 8 <-> dim 16 w + 2 g + 1), n = 8 heads,
  // k = 128 keys in 8 steps ----
  float o[4] = {0.f, 0.f, 0.f, 0.f};
  const int d0 = 16 * warp + 2 * g;
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    const int k0 = 16 * s + 2 * t;
    const uint32_t x01 = (uint32_t)*reinterpret_cast<const uint16_t*>(&S.v[k0][d0]) | ((uint32_t)*reinterpret_cast<const uint16_t*>(&S.v[k0 + 1][d0]) << 16);
    const uint32_t x23 = (uint32_t)*reinterpret_cast<const uint16_t*>(&S.v[k0 + 8][d0]) | ((uint32_t)*reinterpret_cast<const uint16_t*>(&S.v[k0 + 9][d0]) << 16);
    const uint32_t y01 = __byte_perm(x01, 0, 0x3120), y23 = __byte_perm(x23, 0, 0x3120);   // (k0 d0, k1 d0, k0 d1, k1 d1)
    mma_f16(o, cvt2(y01), cvt2h(y01), cvt2(y23), cvt2h(y23),
            *reinterpret_cast<const uint32_t*>(&S.pf[g][k0]), *reinterpret_cast<const uint32_t*>(&S.pf[g][k0 + 8]));
  }

  // ---- push: O (heads 2t, 2t + 1; dims d0, d0 + 1) and (m, l) into rank 0's slot [rank]; then ranks 1-15 exit ----
  // ---- push: head 2t's and 2t + 1's partials to their owners (rank = head), slot [rank]; (m, l) of head tid from tid < 8 ----
  uint32_t dst0, bar0, dst1, bar1;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dst0) : "r"(smem_u32(&S.recv[rank][d0])), "r"(2 * t));
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(bar0) : "r"(smem_u32(&S.bar)), "r"(2 * t));
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dst1) : "r"(smem_u32(&S.recv[rank][d0])), "r"(2 * t + 1));
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(bar1) : "r"(smem_u32(&S.bar)), "r"(2 * t + 1));
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];" :: "r"(dst0), "f"(o[0]), "f"(o[2]), "r"(bar0) : "memory");
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];" :: "r"(dst1), "f"(o[1]), "f"(o[3]), "r"(bar1) : "memory");
  if (tid < 8) {
    const float lsum = S.wsum[0][tid] + S.wsum[1][tid] + S.wsum[2][tid] + S.wsum[3][tid];
    const float mrow = fmaxf(fmaxf(S.wmax[0][tid], S.wmax[1][tid]), fmaxf(S.wmax[2][tid], S.wmax[3][tid]));
    uint32_t dm, bm;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dm) : "r"(smem_u32(&S.recv[rank][64])), "r"(tid));
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(bm) : "r"(smem_u32(&S.bar)), "r"(tid));
    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];" :: "r"(dm), "f"(mrow), "f"(lsum), "r"(bm) : "memory");
  }
  if (rank >= 8) return;

  // ---- owner of head rank (ranks 0-7), all 128 threads: thread (rg, dq) merges ranks 2 rg, 2 rg + 1 at dims 4 dq ..; an 8-way
  // tree over rg in shared memory; lanes 0-15 finalize the head (RMS norm over 64 dims, sigmoid gate) and store ----
  SPIN_T0;
  for (;;) {   // hang guard: SPIN_CHECK (a lost push traps)
    uint32_t done;
    asm volatile("{\n .reg .pred q;\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 q, [%1], 0;\n selp.u32 %0, 1, 0, q;\n}"
                 : "=r"(done) : "r"(smem_u32(&S.bar)) : "memory");
    if (done) break;
    SPIN_CHECK;
  }
  const int dq = tid & 15, rg = tid >> 4;
  float mr[16];
#pragma unroll
  for (int r = 0; r < 16; ++r) mr[r] = S.recv[r][64];
#pragma unroll
  for (int lv = 0; lv < 4; ++lv)
#pragma unroll
    for (int r = 0; r < 8; ++r)
      if (r < (8 >> lv)) mr[r] = fmaxf(mr[r], mr[r + (8 >> lv)]);
  const float mm = mr[0];
  const float ma = S.recv[2 * rg][64], mb = S.recv[2 * rg + 1][64];
  const float f0 = ma == -INFINITY ? 0.f : ex2(ma - mm), f1 = mb == -INFINITY ? 0.f : ex2(mb - mm);
  const float4 a = *reinterpret_cast<const float4*>(&S.recv[2 * rg][4 * dq]), c = *reinterpret_cast<const float4*>(&S.recv[2 * rg + 1][4 * dq]);
  S.red[rg][dq] = make_float4(f0 * a.x + f1 * c.x, f0 * a.y + f1 * c.y, f0 * a.z + f1 * c.z, f0 * a.w + f1 * c.w);
  if (dq == 0) S.lred[rg] = f0 * S.recv[2 * rg][65] + f1 * S.recv[2 * rg + 1][65];
  __syncthreads();
  if (tid >= 16) return;
  float4 v[8];
  float lv[8];
#pragma unroll
  for (int r = 0; r < 8; ++r) { v[r] = S.red[r][dq]; lv[r] = S.lred[r]; }
#pragma unroll
  for (int lw = 0; lw < 3; ++lw)
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      const int w = 4 >> lw;
      if (r < w) {
        v[r] = make_float4(v[r].x + v[r + w].x, v[r].y + v[r + w].y, v[r].z + v[r + w].z, v[r].w + v[r + w].w);
        lv[r] += lv[r + w];
      }
    }
  const float inv = lv[0] > 0.f ? __fdividef(vscale, lv[0]) : 0.f;
  const float y0 = v[0].x * inv, y1 = v[0].y * inv, y2 = v[0].z * inv, y3 = v[0].w * inv;
  float ss = y0 * y0 + y1 * y1 + y2 * y2 + y3 * y3;
#pragma unroll
  for (int o2 = 1; o2 < 16; o2 <<= 1) ss += __shfl_xor_sync(0x0000ffffu, ss, o2);
  const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
  const uint2 gw = S.cgate[tid];
  const float2 g01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gw.x)), g23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gw.y));
  const __nv_bfloat162 r01 = __floats2bfloat162_rn(y0 * rn * sigm(g01.x), y1 * rn * sigm(g01.y));
  const __nv_bfloat162 r23 = __floats2bfloat162_rn(y2 * rn * sigm(g23.x), y3 * rn * sigm(g23.y));
  *reinterpret_cast<uint2*>(p.out + (hk * 8 + rank) * 64 + 4 * dq) = make_uint2(*reinterpret_cast<const uint32_t*>(&r01), *reinterpret_cast<const uint32_t*>(&r23));
}


// Launch FORMS row f: kernel attributes and occupancy once per row, the occupancy guard (a cooperative row whose grid is
// not resident falls back), then the launch.
static void launch(const Params& p, dim3 grid, cudaStream_t stream, int f) {
  static int occ[N_FORMS], ready[N_FORMS], nsm = 0;
  if (nsm == 0) {
    int dev;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
  }
  Params q = p;
  for (;;) {
    const Form& r = FORMS[f];
    if (!ready[f]) {
      cudaFuncSetAttribute(r.kern, cudaFuncAttributeMaxDynamicSharedMemorySize, r.smem);
      cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ[f], r.kern, r.ntx, r.smem);
      if (f == DEC_SLIDE_B1) {   // its exact launch runs slide_b1_cluster_kernel
        cudaFuncSetAttribute(slide_b1_cluster_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, CL_SMEM);
        cudaFuncSetAttribute(slide_b1_cluster_kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
      }
      ready[f] = 1;
    }
    q.coop = r.coop;
    if (r.exact && !r.exact(q)) { f = r.generic; continue; }
    if (r.coop && (long long)grid.x * r.gx * grid.y > (long long)occ[f] * nsm) { f = r.fallback; continue; }
    break;
  }
  const Form& r = FORMS[f];
  if (f == DEC_SLIDE_B1) {   // the exact decode sliding batch 1 row: one 16-CTA cluster per KV head
    cudaLaunchConfig_t c = {};
    c.gridDim = dim3(16 * Hkv, 1, 1);
    c.blockDim = dim3(128, 1, 1);
    c.dynamicSmemBytes = CL_SMEM;
    c.stream = stream;
    cudaLaunchAttribute a;
    a.id = cudaLaunchAttributeClusterDimension;
    a.val.clusterDim.x = 16;
    a.val.clusterDim.y = 1;
    a.val.clusterDim.z = 1;
    c.attrs = &a;
    c.numAttrs = 1;
    cudaLaunchKernelEx(&c, slide_b1_cluster_kernel, q);
    return;
  }
  grid.x *= r.gx;
  r.kern<<<grid, r.ntx, r.smem, stream>>>(q);
  if (r.fin_rows) {
    cudaLaunchConfig_t c2 = {};
    c2.gridDim = dim3(r.rows / r.fin_rows, grid.y, 1);
    c2.blockDim = dim3(r.fin_rows * 8, 1, 1);
    c2.stream = stream;
    cudaLaunchAttribute a2;
    a2.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    a2.val.programmaticStreamSerializationAllowed = 1;
    c2.attrs = &a2;
    c2.numAttrs = 1;
    cudaLaunchKernelEx(&c2, r.fin, q);
  }
}

void run(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor k_cache,
         torch::Tensor v_cache, torch::Tensor page_table, torch::Tensor k_scale, torch::Tensor v_scale,
         torch::Tensor inv_freq, torch::Tensor out, torch::Tensor ws_acc, torch::Tensor ws_l,
         torch::Tensor ws_cnt, int64_t B, int64_t window,
         int64_t rope, int64_t n_splits, int64_t flat, int64_t nc, double scale_log2,
         int64_t form) {
  Params p;
  p.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
  p.seq_lens = seq_lens.data_ptr<int>();
  p.cache_loc = cache_loc.data_ptr<int64_t>();
  p.k_cache = reinterpret_cast<uint8_t*>(k_cache.data_ptr());
  p.v_cache = reinterpret_cast<uint8_t*>(v_cache.data_ptr());
  p.page_table = page_table.data_ptr<int>();
  p.k_scale = k_scale.data_ptr<float>();
  p.v_scale = v_scale.data_ptr<float>();
  p.inv_freq = inv_freq.data_ptr<float>();
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.ws_acc = ws_acc.data_ptr<float>();
  p.ws_l = ws_l.data_ptr<float>();
  p.ws_cnt = ws_cnt.data_ptr<int>();
  p.B = (int)B;
  p.max_pages = (int)page_table.size(1);
  p.window = (int)window; p.rope = (int)rope; p.n_splits = (int)n_splits; p.flat = (int)flat; p.nc = (int)nc;
  p.ns_magic = split_magic((int)n_splits);  // n_splits <= ATTN_MAX_SPLITS (the Python side declines more)
  p.ld_qkv = (int)qkv.size(-1);
  p.scale_log2 = (float)scale_log2;
  dim3 grid((unsigned)n_splits, flat ? 1u : (unsigned)B);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  launch(p, grid, stream, (int)form);   // form: the FORMS row the route table picked (it fixes q_len)
}
"""
ATTN_CPP_SRC = r"""
void run(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor k_cache,
         torch::Tensor v_cache, torch::Tensor page_table, torch::Tensor k_scale, torch::Tensor v_scale,
         torch::Tensor inv_freq, torch::Tensor out, torch::Tensor ws_acc, torch::Tensor ws_l,
         torch::Tensor ws_cnt, int64_t B, int64_t window,
         int64_t rope, int64_t n_splits, int64_t flat, int64_t nc, double scale_log2,
         int64_t form);
"""
def _at_least_one(n, cap):
    """n clamped to [1, cap]: splits per request (cap: one per tile) or workspace copies."""
    return max(1, min(n, cap))

def _attn_headroom(target):
    """The per-request grids run slightly below the CTA target."""
    return target * ATTN_PLAN_HEADROOM_NUM // ATTN_PLAN_HEADROOM_DEN

def _attn_plan(B, L, window, max_pages, device):
    """Launch plan for a shape (page size 1): n_splits CTAs per request or, flat, over all requests; nc workspace copies."""
    sms = _sms(device)
    target = 2 * sms
    if not window and 1 < B <= ATTN_MAX_BATCH:
        return dict(n_splits=max(1, target), flat=1, nc=1)
    # grid sized from the allocated page capacity; lengths read on device
    keys_max = min(window + L - 1, max_pages) if window else max_pages
    tiles = max(1, (keys_max + ATTN_TILE_KEYS - 1) // ATTN_TILE_KEYS)
    reqs = B
    if not window:
        if L == 8:
            n = _at_least_one(tiles, _attn_headroom(target) // reqs)
            return dict(n_splits=n, flat=0, nc=_at_least_one(n, 8))
        n = _at_least_one(tiles, target // reqs)
        return dict(n_splits=n, flat=0, nc=_at_least_one(n, 4), coop=0)
    if L == 8 and reqs < 16:
        n = _at_least_one(tiles, target // reqs)
        return dict(n_splits=n, flat=0, nc=1, coop=1)
    if L == 8:
        n = _at_least_one(tiles, (target if reqs >= 24 else sms) // reqs)
        return dict(n_splits=n, flat=0, nc=1, coop=1)
    n = _at_least_one(tiles, target // reqs)
    return dict(n_splits=n, flat=0, nc=1)


def _attn_coop(plan, B, L, device):
    """Cooperative finalize (grid barrier) unless the plan sets it: flat q_len 8 when the grid is one wave; per request from
    64 splits when the grid is one wave."""
    if "coop" in plan:
        return int(plan["coop"])
    n = plan["n_splits"]
    if plan["flat"]:
        return int(L == 8 and n <= 2 * _sms(device))
    return 0 if n < 64 else int(n * B <= 2 * _sms(device))


def _attn_form(route, L, B, window, n, flat, nc, coop):
    """The launch form (FORMS row) of a plan: the route's exact-shape form when the call is its exact shape (batch, window
    and plan; launch() checks the same fields again and else takes the form's generic row), else the generic form of its
    grid with the route's options."""
    if route["exact"] is not None:
        batch, ex_window, ex_form, ex_n, ex_nc, ex_coop = route["exact"]
        if (B, window, n, nc, coop) == (batch, ex_window, ex_n, ex_nc, ex_coop):
            return ex_form
    at_window = route["exact"] is not None and window == route["exact"][1]
    if flat:
        if L == 8:
            return ATTN_FORM_VER_FLAT_COOP if coop else ATTN_FORM_VER_FLAT
        f = ATTN_FORM_DEC_FLAT_EVICT_FIRST if route["evict_first"] else ATTN_FORM_DEC_FLAT
    else:
        one_tile = bool(window) and n * ATTN_TILE_KEYS >= window + L - 1
        f = ATTN_REQUEST_FORMS[(L, B == 1, one_tile, coop)]
        if route["token_split"] and f == ATTN_FORM_VER_B1_ONE_TILE_COOP:
            f = ATTN_FORM_VER_TOKEN_SPLIT
        if route["split_finalize"] and at_window and f == ATTN_FORM_VER_REQ_COOP and B in route["plans"] and n == 8:
            f = ATTN_FORM_VER_SLIDE_B16
        if route["producer"] and at_window and f == ATTN_FORM_VER_REQ_COOP:
            f = ATTN_FORM_VER_PRODUCER
    return f


def _attn_launch(data, route):
    """Plan (splits, copies, cooperative) and launch form of one call on route (an ATTN_ROUTES row), then the launch: the
    kernel's output (it also wrote the new K / V cache rows), or None (sizes / layout / workspace do not fit) = kernel_fn takes
    the next route; nothing has launched on None."""
    if not _attn_fits(data):
        return None
    cfg = data['config']
    B, L = (cfg['batch'], cfg['q_len'])
    hq, d = (cfg['num_q_heads'], cfg['head_dim'])
    qkv = data['qkv']
    device = qkv.device
    window = cfg['window']
    page_table = data['page_table']
    plan = _attn_plan(B, L, window, page_table.shape[1], device)
    if B in route["plans"]:
        plan.update(zip(("n_splits", "nc", "coop"), route["plans"][B]))
    n_splits, flat, nc = (plan['n_splits'], plan['flat'], plan['nc'])
    coop = _attn_coop(plan, B, L, device)
    form = _attn_form(route, L, B, window, n_splits, flat, nc, coop)
    ws = _attn_workspace(B * nc * L * ATTN_Q_HEADS, device)
    if ws is None or n_splits > ATTN_MAX_SPLITS:
        return None
    ws_acc, ws_l, ws_cnt = ws
    out = torch.empty((B, L, hq * d), dtype=torch.bfloat16, device=device)
    scale_log2 = cfg['sm_scale'] * cfg['qk_scale_factor'] * LOG2E
    _ATTN_MOD.run(qkv, data['seq_lens'], data['cache_loc'], data['k_cache'], data['v_cache'], page_table,
        data['k_scale'], data['v_scale'], _inv_freq(cfg['rope_theta'], ATTN_HEAD_DIM, device), out, ws_acc, ws_l, ws_cnt, B, window, 1
        if cfg['rope_theta'] else 0, n_splits, flat, nc, scale_log2, form)
    return out

def _attn_fits(data):
    """Sizes the CUDA path's 32-bit indexing covers (caches below 4 GB; larger ones go to split-KV). Tensor metadata only."""
    cfg = data['config']
    out_elems = cfg['batch'] * cfg['q_len'] * cfg['num_q_heads'] * cfg['head_dim']
    return (data['qkv'].numel() < ATTN_INDEX_LIMIT and data['page_table'].numel() < ATTN_INDEX_LIMIT and out_elems < ATTN_INDEX_LIMIT
            and data['k_cache'].numel() < ATTN_CACHE_BYTES_LIMIT and data['v_cache'].numel() < ATTN_CACHE_BYTES_LIMIT)


def _attn_workspace(n_rows, device):
    """the attention kernel's FP32 accumulators and counters, allocated at import (see the Params comment)."""
    ws = _ATTN_WS.get(str(device))
    return ws if ws is not None and ws[1].numel() >= n_rows else None


ATTN_FLAGS = VFULL_FLAGS + ['--expt-relaxed-constexpr']  # -ftz=true comes with VFULL_FLAGS
_ATTN_MOD = _build("attn_", ATTN_CPP_SRC, ATTN_CUDA_SRC, ATTN_FLAGS, functions=['run'])  # the attention kernel's load_inline module
_attn_dev = torch.device("cuda", torch.cuda.current_device())
_ATTN_WS = {str(_attn_dev): (torch.zeros(ATTN_WORKSPACE_MIN_ROWS * ATTN_HEAD_DIM, dtype=torch.float32, device=_attn_dev),  # (acc, l, cnt)
                            torch.zeros(ATTN_WORKSPACE_MIN_ROWS, dtype=torch.float32, device=_attn_dev),
                            torch.zeros(ATTN_WORKSPACE_MIN_ROWS, dtype=torch.int32, device=_attn_dev))}
_sms(_attn_dev)
for _rope_theta in (ROPE_THETA_SLIDING, 0.0):  # the sliding layers' table and the attention module's no-RoPE zeros
    _inv_freq(_rope_theta, ATTN_HEAD_DIM, _attn_dev)

