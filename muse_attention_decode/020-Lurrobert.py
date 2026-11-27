# okc: problem=muse_attention_decode
# opus-attn-v1s base_p03 (10-28): 63dcf4bc (2.847 judged, lseunb merges) with its dlw block replaced by attn-v1f h2.py's (cand_hk dhk for v1s + dhk<1> for d1s, B==1 sliding -> (token, kv head) clusters)
# opus-attn-t1 dlw block (c6, okc/muse_attention_decode/opus_t1/make_dlw.py) for decode/verify sliding b<=4/5
# Portions derived from vjeux/okc-2026 (Apache License 2.0), https://github.com/vjeux/okc-2026
# claude-attn-fix lseunb: true-LSE split merges (fixed-reference fast path, exact branch for flagged partials), see claude_fix/lseunb.py
"""Gated attention decode as ONE kernel per call (SGLang runs 5-6): CUDA (decode, full layers, long
context) or Triton (the rest); verify blocks on full layers at batch >= 16 still use SGLang's path.

Each CTA owns (request b, a group of HPC kv heads, a split s of the past keys):
  prologue   RMS-norm (+ interleaved RoPE on sliding layers) of its queries, straight from qkv.
  new keys   the last split normalizes (+ RoPE) the block's new keys, rounds keys and values to
             FP8 exactly as stored, writes them to the cache rows in cache_loc, and attends them
             from registers (causal inside the block), so nobody waits for the cache write.
  past keys  K/V rows gathered through the page table; QK and PV on tensor cores (E4M3 -> F16 is
             exact, queries stay 16-bit), online softmax inside the CTA. With HPC=2 a CTA reads
             whole 128-byte rows (both kv heads) and uses block-diagonal queries.
  combine    each CTA scales its partial (sum p*v, sum p) to a common reference (logit 0: q and k
             are RMS-normed, so |logit| <= 5.47*8*|k|/8 ~ 47 and exp stays far inside FP32) and
             adds it into an FP32 workspace with atomics; the last CTA of each (b, group)
             normalizes, applies rmsnorm * sigmoid(gate), writes BF16 and re-zeroes the workspace.
"""

import json
import math
import os
import time
from typing import TypedDict

import torch
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline
from concurrent.futures import ThreadPoolExecutor
_PAR_BUILDS = []  # c5-stack-attn v27: import-time CUDA builds run in parallel threads at the end of the file (nvcc runs in subprocesses; decode LEARNINGS 109 -> 46 s)
from sgl_kernel.flash_attn import flash_attn_with_kvcache, get_scheduler_metadata
from sglang.kernels.ops.kvcache.kvcache import store_cache
from sglang.kernels.ops.muse_spark_v12.fused_qk_norm import FusedQKNorm
from sglang.kernels.ops.muse_spark_v12.norm_gate import rms_norm_gate



class Config(TypedDict):
    batch: int            # B
    q_len: int            # L: 1 for decode, 8 for a speculative verify block (causal inside it)
    num_q_heads: int      # Hq: 16 per GPU under TP8
    num_kv_heads: int     # Hkv: 2; each serves Hq / Hkv query heads
    head_dim: int         # 64
    page_size: int        # 1 in the scored cases (as SGLang serves Muse on H200), 64 in some tests
    window: int           # 2048 on sliding-window layers (a token and the 2,047 before it); 0 = all
    rope_theta: float     # 500000 on sliding-window layers; 0 = no RoPE
    qk_scale_factor: float
    sm_scale: float       # 1/8
    kv_scale: float       # the cache scales' value: 1 in the scored cases (SGLang leaves them unset)


class Inputs(TypedDict):
    qkv: torch.Tensor          # bfloat16 [B, L, (2*Hq + 2*Hkv)*64]: q | k | v | gate per token
    positions: torch.Tensor    # int64 [B*L], each new token's position (seq_lens[b] + i)
    cache_loc: torch.Tensor    # int64 [B*L], each new token's flat cache row
    cache_seqlens: torch.Tensor  # int32 [B], seq_lens + L
    cu_seqlens_q: torch.Tensor   # int32 [B+1], 0, L, 2L, ...
    scheduler_metadata: torch.Tensor | None
    k_cache: torch.Tensor     # float8_e4m3fn [pages, page_size, Hkv, 64], written in place
    v_cache: torch.Tensor     # float8_e4m3fn [pages, page_size, Hkv, 64], written in place
    k_scale: torch.Tensor     # float32 [], key = e4m3 * k_scale
    v_scale: torch.Tensor     # float32 [], value = e4m3 * v_scale
    page_table: torch.Tensor  # int32 [B, max_pages]
    seq_lens: torch.Tensor    # int32 [B], cached tokens per request
    config: Config


LAB = False              # import-time lab on synthetic inputs (check runs only)
LAB_V9 = True
LAB_BUDGET_S = 240.0
LAB_CUDA_ONLY = True
USE_CUDA = True
VERIFY_VM = 1           # pi-b10-1 p03_vm1 4222f14b; verify kernel: 0 = v7, 1/2 = v9 mma.sync, 3 = wgmma (E-A2), 5 = wgmma + smem index ring (E-A4),
                        # 6 = 5 with per-warpgroup half-row loads and one named barrier per tile (E-A6)
DECODE_VM = 1           # decode kernel: 0 = register page-index queue, 1 = smem index ring (E-A5)
VERIFY_CUDA_KEYS = 4 * 65536    # verify on full layers -> CUDA VM5 when batch * max_len >= this (E-A5: B=4 58.4 vs
                                # Triton 60.4 us, B=2 38.6 vs 36.0; B=8 94 vs SGLang 113 / Triton 164)
FORCE_VERIFY_CUDA = False       # tests only (work/box_lab.py): every verify block on a full layer -> CUDA
FORCE_SLIDE_CUDA = False        # tests only: every sliding layer -> the CUDA sliding kernel
SLAB_ROUTES = True              # slab + merge path (codex-attn C7, generalized) for decode sliding B<=4 and B=1 full
RMS_EPS = 1e-5
LOG2E = 1.4426950408889634
NUM_SMS = 132
WS_ROWS = 16384          # (token, q head) rows the combine workspace holds
WS_COUNTERS = 8192
FP8 = torch.float8_e4m3fn
ROPE_POSITIONS = 1 << 21  # as SGLang's cos/sin cache


@triton.jit
def _attn_kernel(
    qkv_ptr, kc_ptr, vc_ptr, pt_ptr, seq_ptr, loc_ptr, ksc_ptr, vsc_ptr, cos_ptr, sin_ptr,
    out_ptr, ws_ptr, wsl_ptr, cnt_ptr,
    pt_stride, n_split,
    TMAX: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr, G: tl.constexpr, HPC: tl.constexpr,
    L: tl.constexpr, R: tl.constexpr, D: tl.constexpr, PAGE: tl.constexpr,
    W: tl.constexpr, ROPE: tl.constexpr, QK_SCALE: tl.constexpr, SCALE_LOG2: tl.constexpr,
    EPS: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_L: tl.constexpr,
):
    KD: tl.constexpr = HPC * D
    BLOCK_M: tl.constexpr = L * R
    QKV_W: tl.constexpr = (2 * HQ + 2 * HKV) * D
    ROW_W: tl.constexpr = HKV * D
    NHG: tl.constexpr = HKV // HPC

    s = tl.program_id(0)
    b = tl.program_id(1)
    hg = tl.program_id(2)
    h0 = hg * HPC
    qh0 = h0 * G

    seq = tl.load(seq_ptr + b)
    ksc = tl.load(ksc_ptr)
    vsc = tl.load(vsc_ptr)

    # ---- queries: row m = j*R + r (block token j, local q head r); col c = local kv head c//D, dim c%D
    m_idx = tl.arange(0, BLOCK_M)
    jm = m_idx // R
    rm = m_idx % R
    c = tl.arange(0, KD)
    dd = c % D
    row_ok = rm < HPC * G
    diag = (c[None, :] // D) == (rm[:, None] // G)
    qmask = row_ok[:, None] & diag
    tokm = b * L + jm
    q_off = tokm[:, None] * QKV_W + (qh0 + rm)[:, None] * D + dd[None, :]
    x = tl.load(qkv_ptr + q_off, mask=qmask, other=0.0).to(tl.float32)
    rq = tl.rsqrt(tl.sum(x * x, axis=1) / D + EPS) * QK_SCALE
    q = x * rq[:, None]
    if ROPE:
        xp = tl.load(qkv_ptr + (q_off ^ 1), mask=qmask, other=0.0).to(tl.float32) * rq[:, None]
        cs_off = tl.minimum(seq + jm, TMAX - 1)[:, None] * (D // 2) + (dd // 2)[None, :]
        sgn = tl.where((dd % 2) == 0, -1.0, 1.0)
        q = q * tl.load(cos_ptr + cs_off) + sgn[None, :] * xp * tl.load(sin_ptr + cs_off)
    q16 = q.to(tl.float16)
    kscale = ksc * SCALE_LOG2

    m_i = tl.full([BLOCK_M], -1.0e30, tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, KD], tl.float32)

    # ---- the block's own new keys/values (last split): norm, RoPE, FP8 as stored, write, attend
    if s == n_split - 1:
        jn = tl.arange(0, BLOCK_L)
        nok = jn < L
        tokn = b * L + jn
        k_off = tokn[None, :] * QKV_W + HQ * D + h0 * D + c[:, None]          # [KD, BLOCK_L]
        kx = tl.load(qkv_ptr + k_off, mask=nok[None, :], other=0.0).to(tl.float32)
        kk = kx * kx
        rk = tl.zeros([KD, BLOCK_L], tl.float32)
        for hh in tl.static_range(HPC):
            sel = (c // D) == hh
            ssum = tl.sum(tl.where(sel[:, None], kk, 0.0), axis=0)
            rk = tl.where(sel[:, None], tl.rsqrt(ssum / D + EPS)[None, :], rk)
        kn = kx * rk
        if ROPE:
            kxp = tl.load(qkv_ptr + (k_off ^ 1), mask=nok[None, :], other=0.0).to(tl.float32) * rk
            ck_off = tl.minimum(seq + jn, TMAX - 1)[None, :] * (D // 2) + (dd // 2)[:, None]
            sgnk = tl.where((dd % 2) == 0, -1.0, 1.0)
            kn = kn * tl.load(cos_ptr + ck_off) + sgnk[:, None] * kxp * tl.load(sin_ptr + ck_off)
        kq = (kn / ksc).to(tl.float8e4nv)
        loc = tl.load(loc_ptr + tokn, mask=nok, other=0)
        tl.store(kc_ptr + loc[None, :] * ROW_W + h0 * D + c[:, None], kq, mask=nok[None, :])
        v_off = tokn[:, None] * QKV_W + (HQ + HKV) * D + h0 * D + c[None, :]   # [BLOCK_L, KD]
        vx = tl.load(qkv_ptr + v_off, mask=nok[:, None], other=0.0).to(tl.float32)
        vq = (vx / vsc).to(tl.float8e4nv)
        tl.store(vc_ptr + loc[:, None] * ROW_W + h0 * D + c[None, :], vq, mask=nok[:, None])
        sc = tl.dot(q16, kq.to(tl.float16)) * kscale
        vis = nok[None, :] & (jn[None, :] <= jm[:, None])
        sc = tl.where(vis, sc, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(sc, axis=1))
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(sc - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), vq.to(tl.float16))
        m_i = m_new

    # ---- past keys of this split
    if W > 0:
        lo_all = tl.maximum(seq - (W - 1), 0)
    else:
        lo_all = seq * 0
    n_past = seq - lo_all
    per = tl.cdiv(tl.cdiv(n_past, n_split), BLOCK_N) * BLOCK_N
    lo = lo_all + s * per
    hi = tl.minimum(lo + per, seq)
    lim = seq + jm - (W - 1)
    nn = tl.arange(0, BLOCK_N)
    for start in range(lo, hi, BLOCK_N):
        pos = start + nn
        ok = pos < hi
        pg = tl.load(pt_ptr + b * pt_stride + pos // PAGE, mask=ok, other=0)
        row = pg.to(tl.int64) * PAGE + (pos % PAGE)
        kt = tl.load(kc_ptr + row[None, :] * ROW_W + h0 * D + c[:, None], mask=ok[None, :], other=0.0)
        sc = tl.dot(q16, kt.to(tl.float16)) * kscale
        if W > 0:
            vis = ok[None, :] & (pos[None, :] >= lim[:, None])
        else:
            vis = ok[None, :] & (jm >= 0)[:, None]
        sc = tl.where(vis, sc, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(sc, axis=1))
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(sc - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        vt = tl.load(vc_ptr + row[:, None] * ROW_W + h0 * D + c[None, :], mask=ok[:, None], other=0.0)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), vt.to(tl.float16))
        m_i = m_new

    # ---- common reference (logit 0), then atomics into the workspace
    fin = tl.exp2(m_i - 56.0)
    acc = acc * (fin * vsc)[:, None]
    l_i = l_i * fin
    hrow = tokm * HQ + qh0 + rm
    w_off = hrow[:, None] * D + dd[None, :]
    tl.atomic_add(ws_ptr + w_off, acc, mask=qmask, sem="relaxed")
    tl.atomic_add(wsl_ptr + hrow, l_i, mask=row_ok, sem="relaxed")
    tl.debug_barrier()
    cidx = b * NHG + hg
    done = tl.atomic_add(cnt_ptr + cidx, 1, sem="acq_rel")
    if done == n_split - 1:
        tot = tl.atomic_xchg(ws_ptr + w_off, tl.zeros([BLOCK_M, KD], tl.float32), mask=qmask, sem="relaxed")
        lt = tl.atomic_xchg(wsl_ptr + hrow, tl.zeros([BLOCK_M], tl.float32), mask=row_ok, sem="relaxed")
        lt = tl.where(row_ok, lt, 1.0)
        o = tl.where(qmask, tot / lt[:, None], 0.0)
        ro = tl.rsqrt(tl.sum(o * o, axis=1) / D + EPS)
        g_off = tokm[:, None] * QKV_W + (HQ + 2 * HKV) * D + (qh0 + rm)[:, None] * D + dd[None, :]
        g = tl.load(qkv_ptr + g_off, mask=qmask, other=0.0).to(tl.float32)
        y = o * ro[:, None] * tl.sigmoid(g)
        tl.store(out_ptr + w_off, y.to(tl.bfloat16), mask=qmask)
        tl.atomic_xchg(cnt_ptr + cidx, 0)


@triton.jit
def _q_tile(qkv_ptr, cos_ptr, sin_ptr, seq, tokm, jm, qh, row_ok, dd,
            QKV_W: tl.constexpr, D: tl.constexpr, ROPE: tl.constexpr, TMAX: tl.constexpr,
            QK_SCALE: tl.constexpr, EPS: tl.constexpr, Q8: tl.constexpr):
    """[BLOCK_M, D] queries of q heads qh (per row): RMS-norm, RoPE, as F16 (x 5.473) or E4M3 (without)."""
    off = tokm[:, None] * QKV_W + qh[:, None] * D + dd[None, :]
    x = tl.load(qkv_ptr + off, mask=row_ok[:, None], other=0.0).to(tl.float32)
    r = tl.rsqrt(tl.sum(x * x, axis=1) / D + EPS)
    q = x * r[:, None]
    if ROPE:
        xp = tl.load(qkv_ptr + (off ^ 1), mask=row_ok[:, None], other=0.0).to(tl.float32) * r[:, None]
        cs = tl.minimum(seq + jm, TMAX - 1)[:, None] * (D // 2) + (dd // 2)[None, :]
        sgn = tl.where((dd % 2) == 0, -1.0, 1.0)
        q = q * tl.load(cos_ptr + cs) + sgn[None, :] * xp * tl.load(sin_ptr + cs)
    if Q8:
        return q.to(tl.float8e4nv)
    return (q * QK_SCALE).to(tl.float16)


@triton.jit
def _new_kv(qkv_ptr, kc_ptr, vc_ptr, loc_ptr, cos_ptr, sin_ptr, seq, b, h, ksc, vsc, dd,
            HQ: tl.constexpr, HKV: tl.constexpr, L: tl.constexpr, D: tl.constexpr, ROPE: tl.constexpr,
            TMAX: tl.constexpr, EPS: tl.constexpr, BLOCK_L: tl.constexpr, Q8: tl.constexpr):
    """The block's new key (as [D, BLOCK_L]) and value ([BLOCK_L, D]) of kv head h: norm, RoPE, FP8 as
    stored, written to the cache rows in cache_loc."""
    QKV_W: tl.constexpr = (2 * HQ + 2 * HKV) * D
    ROW_W: tl.constexpr = HKV * D
    jn = tl.arange(0, BLOCK_L)
    nok = jn < L
    tokn = b * L + jn
    k_off = tokn[None, :] * QKV_W + HQ * D + h * D + dd[:, None]
    kx = tl.load(qkv_ptr + k_off, mask=nok[None, :], other=0.0).to(tl.float32)
    rk = tl.rsqrt(tl.sum(kx * kx, axis=0) / D + EPS)
    kn = kx * rk[None, :]
    if ROPE:
        kxp = tl.load(qkv_ptr + (k_off ^ 1), mask=nok[None, :], other=0.0).to(tl.float32) * rk[None, :]
        cs = tl.minimum(seq + jn, TMAX - 1)[None, :] * (D // 2) + (dd // 2)[:, None]
        sgn = tl.where((dd % 2) == 0, -1.0, 1.0)
        kn = kn * tl.load(cos_ptr + cs) + sgn[:, None] * kxp * tl.load(sin_ptr + cs)
    kq = (kn / ksc).to(tl.float8e4nv)
    loc = tl.load(loc_ptr + tokn, mask=nok, other=0)
    tl.store(kc_ptr + loc[None, :] * ROW_W + h * D + dd[:, None], kq, mask=nok[None, :])
    v_off = tokn[:, None] * QKV_W + (HQ + HKV) * D + h * D + dd[None, :]
    vx = tl.load(qkv_ptr + v_off, mask=nok[:, None], other=0.0).to(tl.float32)
    vq = (vx / vsc).to(tl.float8e4nv)
    tl.store(vc_ptr + loc[:, None] * ROW_W + h * D + dd[None, :], vq, mask=nok[:, None])
    if Q8:
        return kq, vq.to(tl.float16)
    return kq.to(tl.float16), vq.to(tl.float16)


@triton.jit
def _soft_step(q, kt, vt, vis, m_i, l_i, acc, kscale):
    sc = tl.dot(q, kt) * kscale
    sc = tl.where(vis, sc, float("-inf"))
    m_new = tl.maximum(m_i, tl.max(sc, axis=1))
    alpha = tl.exp2(m_i - m_new)
    p = tl.exp2(sc - m_new[:, None])
    l_i = l_i * alpha + tl.sum(p, axis=1)
    acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), vt)
    return m_new, l_i, acc


@triton.jit
def _push(ws_ptr, wsl_ptr, acc, l_i, m_i, vsc, hrow, row_ok, dd, D: tl.constexpr):
    fin = tl.exp2(m_i - 56.0)
    tl.atomic_add(ws_ptr + hrow[:, None] * D + dd[None, :], acc * (fin * vsc)[:, None], mask=row_ok[:, None],
                  sem="relaxed")
    tl.atomic_add(wsl_ptr + hrow, l_i * fin, mask=row_ok, sem="relaxed")


@triton.jit
def _final(qkv_ptr, out_ptr, ws_ptr, wsl_ptr, hrow, tokm, qh, row_ok, dd,
           QKV_W: tl.constexpr, GATE0: tl.constexpr, D: tl.constexpr, BLOCK_M: tl.constexpr, EPS: tl.constexpr):
    w_off = hrow[:, None] * D + dd[None, :]
    tot = tl.atomic_xchg(ws_ptr + w_off, tl.zeros([BLOCK_M, D], tl.float32), mask=row_ok[:, None], sem="relaxed")
    lt = tl.atomic_xchg(wsl_ptr + hrow, tl.zeros([BLOCK_M], tl.float32), mask=row_ok, sem="relaxed")
    lt = tl.where(row_ok, lt, 1.0)
    o = tl.where(row_ok[:, None], tot / lt[:, None], 0.0)
    ro = tl.rsqrt(tl.sum(o * o, axis=1) / D + EPS)
    g = tl.load(qkv_ptr + tokm[:, None] * QKV_W + GATE0 + qh[:, None] * D + dd[None, :], mask=row_ok[:, None],
                other=0.0).to(tl.float32)
    tl.store(out_ptr + w_off, (o * ro[:, None] * tl.sigmoid(g)).to(tl.bfloat16), mask=row_ok[:, None])


@triton.jit
def _attn2_kernel(
    qkv_ptr, kc_ptr, vc_ptr, pt_ptr, seq_ptr, loc_ptr, ksc_ptr, vsc_ptr, cos_ptr, sin_ptr,
    out_ptr, ws_ptr, wsl_ptr, cnt_ptr,
    pt_stride, n_split,
    TMAX: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr, G: tl.constexpr,
    L: tl.constexpr, R: tl.constexpr, D: tl.constexpr, PAGE: tl.constexpr,
    W: tl.constexpr, ROPE: tl.constexpr, QK_SCALE: tl.constexpr, SCALE_LOG2: tl.constexpr,
    EPS: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_L: tl.constexpr, Q8: tl.constexpr,
):
    """Two kv heads per CTA with per-head tiles (no block-diagonal waste): both 64 B halves of every
    cache row are read by the same CTA, so DRAM sees whole 128 B rows."""
    BLOCK_M: tl.constexpr = L * R
    QKV_W: tl.constexpr = (2 * HQ + 2 * HKV) * D
    ROW_W: tl.constexpr = HKV * D
    NHG: tl.constexpr = HKV // 2

    s = tl.program_id(0)
    b = tl.program_id(1)
    hg = tl.program_id(2)
    h0 = hg * 2

    seq = tl.load(seq_ptr + b)
    ksc = tl.load(ksc_ptr)
    vsc = tl.load(vsc_ptr)
    if Q8:
        kscale = ksc * SCALE_LOG2 * QK_SCALE
    else:
        kscale = ksc * SCALE_LOG2

    m_idx = tl.arange(0, BLOCK_M)
    jm = m_idx // R
    rm = m_idx % R
    row_ok = rm < G
    dd = tl.arange(0, D)
    tokm = b * L + jm
    qha = h0 * G + rm
    qhb = qha + G
    qa = _q_tile(qkv_ptr, cos_ptr, sin_ptr, seq, tokm, jm, qha, row_ok, dd, QKV_W, D, ROPE, TMAX, QK_SCALE, EPS, Q8)
    qb = _q_tile(qkv_ptr, cos_ptr, sin_ptr, seq, tokm, jm, qhb, row_ok, dd, QKV_W, D, ROPE, TMAX, QK_SCALE, EPS, Q8)

    ma = tl.full([BLOCK_M], -1.0e30, tl.float32)
    la = tl.zeros([BLOCK_M], tl.float32)
    aa = tl.zeros([BLOCK_M, D], tl.float32)
    mb = tl.full([BLOCK_M], -1.0e30, tl.float32)
    lb = tl.zeros([BLOCK_M], tl.float32)
    ab = tl.zeros([BLOCK_M, D], tl.float32)

    if s == n_split - 1:
        jn = tl.arange(0, BLOCK_L)
        vis = (jn < L)[None, :] & (jn[None, :] <= jm[:, None])
        ka, va = _new_kv(qkv_ptr, kc_ptr, vc_ptr, loc_ptr, cos_ptr, sin_ptr, seq, b, h0, ksc, vsc, dd,
                         HQ, HKV, L, D, ROPE, TMAX, EPS, BLOCK_L, Q8)
        ma, la, aa = _soft_step(qa, ka, va, vis, ma, la, aa, kscale)
        kb, vb = _new_kv(qkv_ptr, kc_ptr, vc_ptr, loc_ptr, cos_ptr, sin_ptr, seq, b, h0 + 1, ksc, vsc, dd,
                         HQ, HKV, L, D, ROPE, TMAX, EPS, BLOCK_L, Q8)
        mb, lb, ab = _soft_step(qb, kb, vb, vis, mb, lb, ab, kscale)

    if W > 0:
        lo_all = tl.maximum(seq - (W - 1), 0)
    else:
        lo_all = seq * 0
    n_past = seq - lo_all
    per = tl.cdiv(tl.cdiv(n_past, n_split), BLOCK_N) * BLOCK_N
    lo = lo_all + s * per
    hi = tl.minimum(lo + per, seq)
    lim = seq + jm - (W - 1)
    nn = tl.arange(0, BLOCK_N)
    for start in range(lo, hi, BLOCK_N):
        pos = start + nn
        ok = pos < hi
        pg = tl.load(pt_ptr + b * pt_stride + pos // PAGE, mask=ok, other=0)
        row = pg.to(tl.int64) * PAGE + (pos % PAGE)
        kbase = kc_ptr + row[None, :] * ROW_W + h0 * D + dd[:, None]
        vbase = vc_ptr + row[:, None] * ROW_W + h0 * D + dd[None, :]
        k0 = tl.load(kbase, mask=ok[None, :], other=0.0)
        k1 = tl.load(kbase + D, mask=ok[None, :], other=0.0)
        v0 = tl.load(vbase, mask=ok[:, None], other=0.0)
        v1 = tl.load(vbase + D, mask=ok[:, None], other=0.0)
        if W > 0:
            vis = ok[None, :] & (pos[None, :] >= lim[:, None])
        else:
            vis = ok[None, :] & (jm >= 0)[:, None]
        if Q8:
            ma, la, aa = _soft_step(qa, k0, v0.to(tl.float16), vis, ma, la, aa, kscale)
            mb, lb, ab = _soft_step(qb, k1, v1.to(tl.float16), vis, mb, lb, ab, kscale)
        else:
            ma, la, aa = _soft_step(qa, k0.to(tl.float16), v0.to(tl.float16), vis, ma, la, aa, kscale)
            mb, lb, ab = _soft_step(qb, k1.to(tl.float16), v1.to(tl.float16), vis, mb, lb, ab, kscale)

    hra = tokm * HQ + qha
    hrb = tokm * HQ + qhb
    _push(ws_ptr, wsl_ptr, aa, la, ma, vsc, hra, row_ok, dd, D)
    _push(ws_ptr, wsl_ptr, ab, lb, mb, vsc, hrb, row_ok, dd, D)
    tl.debug_barrier()
    cidx = b * NHG + hg
    done = tl.atomic_add(cnt_ptr + cidx, 1, sem="acq_rel")
    if done == n_split - 1:
        _final(qkv_ptr, out_ptr, ws_ptr, wsl_ptr, hra, tokm, qha, row_ok, dd, QKV_W, (HQ + 2 * HKV) * D, D,
               BLOCK_M, EPS)
        _final(qkv_ptr, out_ptr, ws_ptr, wsl_ptr, hrb, tokm, qhb, row_ok, dd, QKV_W, (HQ + 2 * HKV) * D, D,
               BLOCK_M, EPS)
        tl.atomic_xchg(cnt_ptr + cidx, 0)


# ---- sliding verify (q_len 8): codex-attn C7 (sci N097), plain FP32 split slabs + a separate merge
@triton.jit
def _slab_kernel(
    qkv_ptr, kc_ptr, vc_ptr, pt_ptr, seq_ptr, loc_ptr, ksc_ptr, vsc_ptr, cos_ptr, sin_ptr,
    out_ptr, ws_ptr, wsl_ptr, cnt_ptr,
    pt_stride, n_split, batch,
    TMAX: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr, G: tl.constexpr, HPC: tl.constexpr,
    L: tl.constexpr, R: tl.constexpr, D: tl.constexpr, PAGE: tl.constexpr,
    W: tl.constexpr, ROPE: tl.constexpr, QK_SCALE: tl.constexpr, SCALE_LOG2: tl.constexpr,
    EPS: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_L: tl.constexpr, PDL: tl.constexpr, DEDICATED: tl.constexpr,
):
    KD: tl.constexpr = HPC * D
    BLOCK_M: tl.constexpr = L * R
    QKV_W: tl.constexpr = (2 * HQ + 2 * HKV) * D
    ROW_W: tl.constexpr = HKV * D
    NHG: tl.constexpr = HKV // HPC

    if PDL:
        tl.extra.cuda.gdc_launch_dependents()
    s = tl.program_id(0)
    b = tl.program_id(1)
    hg = tl.program_id(2)
    h0 = hg * HPC
    qh0 = h0 * G

    seq = tl.load(seq_ptr + b)
    ksc = tl.load(ksc_ptr)
    vsc = tl.load(vsc_ptr)

    # ---- queries: row m = j*R + r (block token j, local q head r); col c = local kv head c//D, dim c%D
    m_idx = tl.arange(0, BLOCK_M)
    jm = m_idx // R
    rm = m_idx % R
    c = tl.arange(0, KD)
    dd = c % D
    row_ok = rm < HPC * G
    diag = (c[None, :] // D) == (rm[:, None] // G)
    qmask = row_ok[:, None] & diag
    tokm = b * L + jm
    q_off = tokm[:, None] * QKV_W + (qh0 + rm)[:, None] * D + dd[None, :]
    x = tl.load(qkv_ptr + q_off, mask=qmask, other=0.0).to(tl.float32)
    rq = tl.rsqrt(tl.sum(x * x, axis=1) / D + EPS) * QK_SCALE
    q = x * rq[:, None]
    if ROPE:
        xp = tl.load(qkv_ptr + (q_off ^ 1), mask=qmask, other=0.0).to(tl.float32) * rq[:, None]
        cs_off = tl.minimum(seq + jm, TMAX - 1)[:, None] * (D // 2) + (dd // 2)[None, :]
        sgn = tl.where((dd % 2) == 0, -1.0, 1.0)
        q = q * tl.load(cos_ptr + cs_off) + sgn[None, :] * xp * tl.load(sin_ptr + cs_off)
    q16 = q.to(tl.float16)
    kscale = ksc * SCALE_LOG2

    m_i = tl.full([BLOCK_M], -1.0e30, tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, KD], tl.float32)

    # ---- the block's own new keys/values (last split): norm, RoPE, FP8 as stored, write, attend
    if s == n_split - 1:
        jn = tl.arange(0, BLOCK_L)
        nok = jn < L
        tokn = b * L + jn
        k_off = tokn[None, :] * QKV_W + HQ * D + h0 * D + c[:, None]          # [KD, BLOCK_L]
        kx = tl.load(qkv_ptr + k_off, mask=nok[None, :], other=0.0).to(tl.float32)
        kk = kx * kx
        rk = tl.zeros([KD, BLOCK_L], tl.float32)
        for hh in tl.static_range(HPC):
            sel = (c // D) == hh
            ssum = tl.sum(tl.where(sel[:, None], kk, 0.0), axis=0)
            rk = tl.where(sel[:, None], tl.rsqrt(ssum / D + EPS)[None, :], rk)
        kn = kx * rk
        if ROPE:
            kxp = tl.load(qkv_ptr + (k_off ^ 1), mask=nok[None, :], other=0.0).to(tl.float32) * rk
            ck_off = tl.minimum(seq + jn, TMAX - 1)[None, :] * (D // 2) + (dd // 2)[:, None]
            sgnk = tl.where((dd % 2) == 0, -1.0, 1.0)
            kn = kn * tl.load(cos_ptr + ck_off) + sgnk[:, None] * kxp * tl.load(sin_ptr + ck_off)
        kq = (kn / ksc).to(tl.float8e4nv)
        loc = tl.load(loc_ptr + tokn, mask=nok, other=0)
        tl.store(kc_ptr + loc[None, :] * ROW_W + h0 * D + c[:, None], kq, mask=nok[None, :])
        v_off = tokn[:, None] * QKV_W + (HQ + HKV) * D + h0 * D + c[None, :]   # [BLOCK_L, KD]
        vx = tl.load(qkv_ptr + v_off, mask=nok[:, None], other=0.0).to(tl.float32)
        vq = (vx / vsc).to(tl.float8e4nv)
        tl.store(vc_ptr + loc[:, None] * ROW_W + h0 * D + c[None, :], vq, mask=nok[:, None])
        sc = tl.dot(q16, kq.to(tl.float16)) * kscale
        vis = nok[None, :] & (jn[None, :] <= jm[:, None])
        sc = tl.where(vis, sc, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(sc, axis=1))
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(sc - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), vq.to(tl.float16))
        m_i = m_new

    # ---- past keys of this split
    if W > 0:
        lo_all = tl.maximum(seq - (W - 1), 0)
    else:
        lo_all = seq * 0
    n_past = seq - lo_all
    per = tl.cdiv(tl.cdiv(n_past, n_split - (1 if DEDICATED else 0)), BLOCK_N) * BLOCK_N
    lo = lo_all + s * per
    hi = tl.minimum(lo + per, seq)
    lim = seq + jm - (W - 1)
    nn = tl.arange(0, BLOCK_N)
    for start in range(lo, hi, BLOCK_N):
        pos = start + nn
        ok = pos < hi
        pg = tl.load(pt_ptr + b * pt_stride + pos // PAGE, mask=ok, other=0)
        row = pg.to(tl.int64) * PAGE + (pos % PAGE)
        kt = tl.load(kc_ptr + row[None, :] * ROW_W + h0 * D + c[:, None], mask=ok[None, :], other=0.0)
        sc = tl.dot(q16, kt.to(tl.float16)) * kscale
        if W > 0:
            vis = ok[None, :] & (pos[None, :] >= lim[:, None])
        else:
            vis = ok[None, :] & (jm >= 0)[:, None]
        sc = tl.where(vis, sc, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(sc, axis=1))
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(sc - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        vt = tl.load(vc_ptr + row[:, None] * ROW_W + h0 * D + c[None, :], mask=ok[:, None], other=0.0)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), vt.to(tl.float16))
        m_i = m_new

    # ---- common reference (logit 0), then atomics into the workspace
    fin = tl.exp2(m_i - 56.0)
    acc = acc * (fin * vsc)[:, None]
    l_i = l_i * fin
    hrow = tokm * HQ + qh0 + rm
    w_off = hrow[:, None] * D + dd[None, :]
    soff = s * batch * L * HQ
    tl.store(ws_ptr + soff * D + w_off, acc, mask=qmask)
    tl.store(wsl_ptr + soff + hrow, l_i, mask=row_ok)


@triton.jit
def _slab_merge(qkv_ptr, out_ptr, ws_ptr, wsl_ptr,
                NROWS: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr, L: tl.constexpr,
                SPLIT: tl.constexpr, BS: tl.constexpr, BR: tl.constexpr, EPS: tl.constexpr, PDL: tl.constexpr):
    rr=tl.program_id(0)*BR+tl.arange(0,BR)
    ss=tl.arange(0,BS)
    dd=tl.arange(0,64)
    tok=rr//HQ; head=rr%HQ
    gate=tl.load(qkv_ptr+tok[:,None]*(2*HQ+2*HKV)*64+(HQ+2*HKV)*64+head[:,None]*64+dd[None,:],
                 mask=(rr<NROWS)[:,None],other=0.).to(tl.float32)
    sig=tl.sigmoid(gate)
    if PDL:
        tl.extra.cuda.gdc_wait()
    # [split,row,dim], summed across split with a single output owner.
    aa=tl.load(ws_ptr+ss[:,None,None]*NROWS*64+rr[None,:,None]*64+dd[None,None,:],
               mask=(ss<SPLIT)[:,None,None]&(rr<NROWS)[None,:,None],other=0.)
    ll=tl.load(wsl_ptr+ss[:,None]*NROWS+rr[None,:],
               mask=(ss<SPLIT)[:,None]&(rr<NROWS)[None,:],other=0.)
    z=tl.sum(aa,0); l=tl.sum(ll,0)
    o=z/l[:,None]
    rn=tl.rsqrt(tl.sum(o*o,1)/64+EPS)
    tl.store(out_ptr+rr[:,None]*64+dd[None,:],(o*rn[:,None]*sig).to(tl.bfloat16),
              mask=(rr<NROWS)[:,None])


def _run_slabs(data, ctas=396):
    cfg=data['config']; qkv=data['qkv']; pt=data['page_table']
    b,l,hq,hkv,d,page=[cfg[k] for k in ('batch','q_len','num_q_heads','num_kv_heads','head_dim','page_size')]
    opts=dict(ctas=396)
    plan=_plan(cfg,pt.shape[1]*page,opts)
    hpc=plan['hpc']; nrows=b*l*hq
    keys=min(pt.shape[1]*page,cfg['window']) if cfg['window'] else pt.shape[1]*page   # full layers: whole table
    tiles=triton.cdiv(keys,plan['bn'])
    target=max(1,ctas//(b*(hkv//hpc)))
    ns=triton.cdiv(tiles,triton.cdiv(tiles,target))
    groups=b*(hkv//hpc)
    dedicated=(triton.cdiv(tiles,ns)==1 and
               triton.cdiv(groups*(ns+1),NUM_SMS)==triton.cdiv(groups*ns,NUM_SMS))
    ns+=int(dedicated)
    br=1 if nrows<=256 else 4
    pdl=triton.cdiv(nrows,br)<=4*NUM_SMS
    ws=torch.empty((ns,nrows,64),device=qkv.device,dtype=torch.float32)
    wsl=torch.empty((ns,nrows),device=qkv.device,dtype=torch.float32)
    out=torch.empty((b,l,hq*d),device=qkv.device,dtype=torch.bfloat16)
    ct,st=_rope_table(cfg['rope_theta'] or 500000.,d,qkv.device)
    _slab_kernel[(ns,b,hkv//hpc)](qkv,data['k_cache'],data['v_cache'],pt,data['seq_lens'],data['cache_loc'],
        data['k_scale'],data['v_scale'],ct,st,out,ws,wsl,out,pt.stride(0),ns,b,
        TMAX=ROPE_POSITIONS,HQ=hq,HKV=hkv,G=hq//hkv,HPC=hpc,L=l,R=plan['r'],D=d,PAGE=page,
        W=cfg['window'],ROPE=bool(cfg['rope_theta']),QK_SCALE=float(cfg['qk_scale_factor']),
        SCALE_LOG2=float(cfg['sm_scale'])*LOG2E,EPS=RMS_EPS,BLOCK_N=plan['bn'],BLOCK_L=16,PDL=pdl,DEDICATED=dedicated,launch_pdl=pdl,
        num_warps=plan['warps'],num_stages=plan['stages'])
    _slab_merge[(triton.cdiv(nrows,br),)](qkv,out,ws,wsl,NROWS=nrows,HQ=hq,HKV=hkv,L=l,
        SPLIT=ns,BS=triton.next_power_of_2(ns),BR=br,EPS=RMS_EPS,PDL=pdl,launch_pdl=pdl,num_warps=4)
    return out


# ---------------------------------------------------------------- host side

_STATE = {}
_INV = {}


def _workspace(device):
    st = _STATE.get(device)
    if st is None:
        st = (torch.zeros(WS_ROWS * 64, dtype=torch.float32, device=device),
              torch.zeros(WS_ROWS, dtype=torch.float32, device=device),
              torch.zeros(WS_COUNTERS, dtype=torch.int32, device=device))
        _STATE[device] = st
    return st


def _rope_table(theta, d, device):
    """cos | sin of pos * inv_freq for pos < ROPE_POSITIONS, fp32, the same products the reference takes
    (a model constant, as SGLang's RotaryEmbedding cache)."""
    key = (float(theta), d, device)
    t = _INV.get(key)
    if t is None:
        inv = 1.0 / (theta ** (torch.arange(0, d, 2, dtype=torch.float, device=device) / d))
        cos = torch.empty((ROPE_POSITIONS, d // 2), dtype=torch.float32, device=device)
        sin = torch.empty_like(cos)
        step = 1 << 18
        for at in range(0, ROPE_POSITIONS, step):
            ang = torch.arange(at, at + step, device=device).float()[:, None] * inv[None, :]
            cos[at:at + step] = ang.cos()
            sin[at:at + step] = ang.sin()
        t = (cos, sin)
        _INV[key] = t
    return t


def _plan(cfg, max_len, over=None):
    """Launch shape from config and tensor shapes only (never from values). Frozen from lab runs
    d6c677a555644b53 and 9a23e3c57baa4c88: HPC=1 when RoPE runs (sliding), HPC=2 (whole 128 B rows) for
    full decode, 528 CTAs for decode sliding, more CTAs and 3 stages for long full layers."""
    batch, length = cfg["batch"], cfg["q_len"]
    hq, hkv, window = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["window"]
    g = hq // hkv
    keys = min(max_len, window) if window else max_len
    if length == 1 and not window and hkv % 2 == 0:
        hpc, block_n, warps, stages = 2, 128, 4, 3
        ctas = 1056 if batch * keys >= 4 * 132 * 1024 else 264
    elif length == 1:
        hpc, block_n, warps, stages, ctas = 1, 64, 4, 2, 528
    elif window:
        hpc, block_n, warps, stages, ctas = 1, 64, 4, 2, 264
    else:
        hpc, block_n, warps, stages, ctas = 1, 128, 4, 3, 264
    k2 = q8 = False
    if over:
        k2 = over.get("k2", k2)
        q8 = over.get("q8", q8)
        if k2:
            hpc = 2
        hpc = over.get("hpc", hpc)
        block_n = over.get("bn", block_n)
        warps = over.get("warps", warps)
        stages = over.get("stages", stages)
        ctas = over.get("ctas", ctas)
    r = hpc * g
    while length * r < 16:
        r *= 2
    r2 = g
    while length * r2 < 16:
        r2 *= 2
    groups = batch * (hkv // hpc)
    tiles = triton.cdiv(keys, block_n)
    split = max(1, min(tiles, triton.cdiv(ctas, groups)))
    if over and "split" in over:
        split = over["split"]
    return dict(hpc=hpc, r=r, r2=r2, bn=block_n, warps=warps, stages=stages, split=split, k2=k2, q8=q8)


def _run(data, plan=None, over=None):
    cfg = data["config"]
    batch, length = cfg["batch"], cfg["q_len"]
    hq, hkv, d, page = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"], cfg["page_size"]
    qkv = data["qkv"]
    if not qkv.is_contiguous():
        qkv = qkv.contiguous()
    pt = data["page_table"]
    if plan is None:
        plan = _plan(cfg, pt.shape[1] * page, over)
    device = qkv.device
    ws, wsl, cnt = _workspace(device)
    theta = cfg["rope_theta"]
    cos_t, sin_t = _rope_table(theta if theta else 500000.0, d, device)
    out = torch.empty((batch, length, hq * d), dtype=torch.bfloat16, device=device)
    hpc = plan["hpc"]
    grid = (plan["split"], batch, hkv // hpc)
    if plan.get("k2"):
        _attn2_kernel[grid](
            qkv, data["k_cache"], data["v_cache"], pt, data["seq_lens"], data["cache_loc"],
            data["k_scale"], data["v_scale"], cos_t, sin_t, out, ws, wsl, cnt,
            pt.stride(0), plan["split"],
            TMAX=ROPE_POSITIONS, HQ=hq, HKV=hkv, G=hq // hkv, L=length, R=plan["r2"],
            D=d, PAGE=page, W=cfg["window"], ROPE=bool(theta), QK_SCALE=float(cfg["qk_scale_factor"]),
            SCALE_LOG2=float(cfg["sm_scale"]) * LOG2E, EPS=RMS_EPS,
            BLOCK_N=plan["bn"], BLOCK_L=16, Q8=bool(plan.get("q8")), num_warps=plan["warps"],
            num_stages=plan["stages"],
        )
        return out
    _attn_kernel[grid](
        qkv, data["k_cache"], data["v_cache"], pt, data["seq_lens"], data["cache_loc"],
        data["k_scale"], data["v_scale"], cos_t, sin_t, out, ws, wsl, cnt,
        pt.stride(0), plan["split"],
        TMAX=ROPE_POSITIONS, HQ=hq, HKV=hkv, G=hq // hkv, HPC=hpc, L=length, R=plan["r"], D=d, PAGE=page,
        W=cfg["window"], ROPE=bool(theta), QK_SCALE=float(cfg["qk_scale_factor"]),
        SCALE_LOG2=float(cfg["sm_scale"]) * LOG2E, EPS=RMS_EPS,
        BLOCK_N=plan["bn"], BLOCK_L=16, num_warps=plan["warps"], num_stages=plan["stages"],
    )
    return out



# ---------------------------------------------------------------- CUDA kernel (load_inline, ~30 s build)

# dedup_src.py: line runs shared by the CUDA sources below, stored once (values are byte-identical)
# dedup_src.py: line runs shared by the CUDA sources below, stored once (values are byte-identical)
_DE0 = r"""DEVI unsigned short f2_to_e4m3x2(float lo, float hi) {
  unsigned short r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(r) : "f"(hi), "f"(lo));
  return r;
}
DEVI unsigned e4m3x2_to_f16x2(unsigned short v) {
  unsigned r;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(r) : "h"(v));
  return r;
}
DEVI unsigned f2_to_f16x2(float lo, float hi) {
  unsigned r;
  asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
DEVI unsigned f2_to_bf16x2(float lo, float hi) {
  unsigned r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
DEVI float fast_exp2(float x) {
  float r;
  asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x));
  return r;
}
"""
_DE1 = r"""DEVI void ldsm_x4_trans(unsigned* r, unsigned addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
DEVI unsigned prmt(unsigned a, unsigned sel) {
  unsigned r;
  asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(r) : "r"(a), "r"(0u), "r"(sel));
  return r;
}
"""
_DE2 = r"""      const unsigned char* kst = is_new ? newst : ring + (t % NSTAGE) * STAGE;
      const unsigned char* vst = kst + (is_new ? NEWROWS : BN) * KROW;
      const int pos0 = (is_new ? seq : lo + t * BN) + kbase;
      float sc[4] = {0.f, 0.f, 0.f, 0.f};
      {
        const unsigned ka = smem_u32(kst + (kbase + g) * KROW + hh * HD + c * 8);
#pragma unroll
        for (int k2 = 0; k2 < 2; ++k2) {
          unsigned a[4];
          lds64(ka + k2 * 32, a[0], a[2]);
          lds64(ka + 8 * KROW + k2 * 32, a[1], a[3]);
          mma_e4m3(sc, a, qb[k2][0], qb[k2][1]);
        }
      }
      // keys g (sc[0], sc[1]) and g+8 (sc[2], sc[3]); queries 2c, 2c+1
      bool v0, v8;
      if (is_new) {
        v0 = g < L;
        v8 = (g + 8) < L;
      } else {
        v0 = (pos0 + g < hi) && (pos0 + g >= wlo);
        v8 = (pos0 + g + 8 < hi) && (pos0 + g + 8 >= wlo);
      }
      sc[0] = v0 ? sc[0] * sl2 : -INFINITY;
      sc[1] = v0 ? sc[1] * sl2 : -INFINITY;
      sc[2] = v8 ? sc[2] * sl2 : -INFINITY;
      sc[3] = v8 ? sc[3] * sl2 : -INFINITY;
      float mx0 = fmaxf(sc[0], sc[2]), mx1 = fmaxf(sc[1], sc[3]);
#pragma unroll
      for (int sh = 4; sh < 32; sh <<= 1) {
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, sh));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, sh));
      }
      const bool grow = (mx0 > mref0 + RESCALE_T) || (mx1 > mref1 + RESCALE_T);
      if (__any_sync(0xffffffffu, grow)) {
        const float n0 = fmaxf(mref0, mx0), n1 = fmaxf(mref1, mx1);
        const float a0 = fast_exp2(mref0 - n0), a1 = fast_exp2(mref1 - n1);
        mref0 = n0;
        mref1 = n1;
        l0 *= a0;
        l1 *= a1;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          o[i][0] *= a0;
          o[i][1] *= a1;
          o[i][2] *= a0;
          o[i][3] *= a1;
        }
      }
      sc[0] = fast_exp2(sc[0] - mref0);
      sc[1] = fast_exp2(sc[1] - mref1);
      sc[2] = fast_exp2(sc[2] - mref0);
      sc[3] = fast_exp2(sc[3] - mref1);
      l0 += sc[0] + sc[2];
      l1 += sc[1] + sc[3];
      // P^T B fragment via movmatrix: (keys 0-7) and (keys 8-15) blocks
      const unsigned pb0 = movm_trans(f2_to_f16x2(sc[0], sc[1]));
      const unsigned pb1 = movm_trans(f2_to_f16x2(sc[2], sc[3]));
      const int vkey = kbase + (vmat >> 1) * 8 + vr;
#pragma unroll
      for (int jj = 0; jj < 2; ++jj) {
        unsigned rv[4];
        ldsm_x4_trans(rv, smem_u32(vst + vkey * KROW + hh * HD + jj * 32 + (vmat & 1) * 16));
        unsigned ae[4], ao[4];
#pragma unroll
        for (int m = 0; m < 4; ++m) {
          ae[m] = e4m3x2_to_f16x2((unsigned short)prmt(rv[m], 0x0020u));
          ao[m] = e4m3x2_to_f16x2((unsigned short)prmt(rv[m], 0x0031u));
        }
        // A fragment order: a0a1 (row g, keys 0-7) = M0, a2a3 (row g+8) = M1, a4a5 (keys 8-15) = M2, a6a7 = M3
        mma_f16(o[2 * jj], ae, pb0, pb1);
        mma_f16(o[2 * jj + 1], ao, pb0, pb1);
      }
    }
    cp_wait<0>();
    __syncthreads();
    // ---- partials at the logit-0 reference into smem: xo[warp][query 0..7][64 dims]
    float* xo = reinterpret_cast<float*>(ring);
    float* xl = xo + 8 * 8 * 64;
#pragma unroll
    for (int sh = 4; sh < 32; sh <<= 1) {
      l0 += __shfl_xor_sync(0xffffffffu, l0, sh);
      l1 += __shfl_xor_sync(0xffffffffu, l1, sh);
    }
    const float f0 = fast_exp2(mref0 - LSE_REF), f1 = fast_exp2(mref1 - LSE_REF);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int jj = i >> 1, par = i & 1;
      const int dlo = 2 * (16 * jj + g) + par, dhi = 2 * (16 * jj + 8 + g) + par;
      xo[(warp * 8 + 2 * c) * 64 + dlo] = o[i][0] * f0 * vsc;
      xo[(warp * 8 + 2 * c + 1) * 64 + dlo] = o[i][1] * f1 * vsc;
      xo[(warp * 8 + 2 * c) * 64 + dhi] = o[i][2] * f0 * vsc;
      xo[(warp * 8 + 2 * c + 1) * 64 + dhi] = o[i][3] * f1 * vsc;
    }
    if (g == 0) {
      xl[warp * 8 + 2 * c] = l0 * f0;
      xl[warp * 8 + 2 * c + 1] = l1 * f1;
    }
    __syncthreads();
    for (int it = tid; it < 2 * 8 * 16; it += NTHR) {        // (head, q head, 4 dims)
      const int d4 = it & 15, gq = (it >> 4) & 7, h_ = it >> 7;
      float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f, lsum = 0.f;
#pragma unroll
      for (int k = 0; k < KS; ++k) {
        const int w = h_ + 2 * k;
        const float4 v = *reinterpret_cast<const float4*>(xo + (w * 8 + gq) * 64 + d4 * 4);
        a0 += v.x; a1 += v.y; a2 += v.z; a3 += v.w;
        lsum += xl[w * 8 + gq];
      }
      const size_t wrow = (size_t)b * hq + (h0 + h_) * 8 + gq;
      float* dst = p.ws + wrow * HD + d4 * 4;
"""
_DE3 = r"""      const unsigned char* kst = is_new ? newst : ring + (t % NSTAGE) * STAGE;
      const unsigned char* vst = kst + (is_new ? NEWROWS : BN) * KROW;
      const int pos0 = is_new ? seq : lo + t * BN;
      float sc[NTL][4];
#pragma unroll
      for (int nt = 0; nt < NTL; ++nt) {
#pragma unroll
        for (int e = 0; e < 4; ++e) sc[nt][e] = 0.f;
        const unsigned kaddr = smem_u32(kst + (nt * 8 + g) * KROW + hh * HD + c * 8);
#pragma unroll
        for (int k2 = 0; k2 < 2; ++k2) {
          unsigned b0, b1;
          lds64(kaddr + k2 * 32, b0, b1);
          mma_e4m3(sc[nt], qa[k2], b0, b1);
        }
      }
      const bool interior = !is_new && (pos0 + BN <= hi) && (pos0 >= wlo + L - 1);
      float mx0 = NEG_BIG, mx1 = NEG_BIG;
      if (interior) {
#pragma unroll
        for (int nt = 0; nt < NTL; ++nt) {
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            sc[nt][e] *= sl2;
            sc[nt][2 + e] *= sl2;
            mx0 = fmaxf(mx0, sc[nt][e]);
            mx1 = fmaxf(mx1, sc[nt][2 + e]);
          }
        }
      } else {
#pragma unroll
        for (int nt = 0; nt < NTL; ++nt) {
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const int kk = nt * 8 + c * 2 + e;
            bool w0, w1;
            if (is_new) {
              w0 = (kk < L) && (kk <= jr0);
              w1 = (kk < L) && (kk <= jr1);
            } else {
              const int pos = pos0 + kk;
              w0 = (pos < hi) && (pos >= wlo + jr0);
              w1 = (pos < hi) && (pos >= wlo + jr1);
            }
            sc[nt][e] = w0 ? sc[nt][e] * sl2 : -INFINITY;
            sc[nt][2 + e] = w1 ? sc[nt][2 + e] * sl2 : -INFINITY;
            mx0 = fmaxf(mx0, sc[nt][e]);
            mx1 = fmaxf(mx1, sc[nt][2 + e]);
          }
        }
      }
      mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
      mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
      mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
      mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
      const bool grow = (mx0 > m0r + RESCALE_T) || (mx1 > m1r + RESCALE_T);
      if (__any_sync(0xffffffffu, grow)) {
        const float n0 = fmaxf(m0r, mx0), n1 = fmaxf(m1r, mx1);
        const float a0 = fast_exp2(m0r - n0), a1 = fast_exp2(m1r - n1);
        m0r = n0;
        m1r = n1;
        l0r *= a0;
        l1r *= a1;
#pragma unroll
        for (int nd = 0; nd < 8; ++nd) {
          o[nd][0] *= a0;
          o[nd][1] *= a0;
          o[nd][2] *= a1;
          o[nd][3] *= a1;
        }
      }
#pragma unroll
      for (int nt = 0; nt < NTL; ++nt) {
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          sc[nt][e] = fast_exp2(sc[nt][e] - m0r);
          sc[nt][2 + e] = fast_exp2(sc[nt][2 + e] - m1r);
          l0r += sc[nt][e];
          l1r += sc[nt][2 + e];
        }
      }
#pragma unroll
      for (int kq = 0; kq < KW / 16; ++kq) {
        unsigned pa[4];
        pa[0] = f2_to_f16x2(sc[2 * kq][0], sc[2 * kq][1]);
        pa[1] = f2_to_f16x2(sc[2 * kq][2], sc[2 * kq][3]);
        pa[2] = f2_to_f16x2(sc[2 * kq + 1][0], sc[2 * kq + 1][1]);
        pa[3] = f2_to_f16x2(sc[2 * kq + 1][2], sc[2 * kq + 1][3]);
        const int key = kq * 16 + (vmat & 1) * 8 + vr;
#pragma unroll
        for (int jj = 0; jj < 2; ++jj) {
          unsigned rv[4];
          ldsm_x4_trans(rv, smem_u32(vst + key * KROW + hh * HD + jj * 32 + (vmat >> 1) * 16));
          const unsigned e0 = e4m3x2_to_f16x2((unsigned short)prmt(rv[0], 0x0020u));
          const unsigned o0 = e4m3x2_to_f16x2((unsigned short)prmt(rv[0], 0x0031u));
          const unsigned e1 = e4m3x2_to_f16x2((unsigned short)prmt(rv[1], 0x0020u));
          const unsigned o1 = e4m3x2_to_f16x2((unsigned short)prmt(rv[1], 0x0031u));
          const unsigned e2 = e4m3x2_to_f16x2((unsigned short)prmt(rv[2], 0x0020u));
          const unsigned o2 = e4m3x2_to_f16x2((unsigned short)prmt(rv[2], 0x0031u));
          const unsigned e3 = e4m3x2_to_f16x2((unsigned short)prmt(rv[3], 0x0020u));
          const unsigned o3 = e4m3x2_to_f16x2((unsigned short)prmt(rv[3], 0x0031u));
          mma_f16(o[4 * jj + 0], pa, e0, e1);
          mma_f16(o[4 * jj + 1], pa, o0, o1);
          mma_f16(o[4 * jj + 2], pa, e2, e3);
          mma_f16(o[4 * jj + 3], pa, o2, o3);
        }
      }
    }
    cp_wait<0>();
    __syncthreads();
    // verify: one partial per row -> straight to the workspace (dims un-permuted)
    float l0 = l0r, l1 = l1r;
    l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
    l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
"""
_DE4 = r"""      const unsigned char* kst = is_new ? newst : ring + (t % NSTAGE) * STG;
      const unsigned char* vst = kst + (is_new ? NEWROWS : BN) * KR;
      const int pos0 = is_new ? seq : lo + t * BN;
      unsigned char* vbuf = vh3 + (DB ? (t & 1) * 2 * BN * 128 : 0);
      const unsigned long long kdesc0 = wg_desc(smem_u32(kst) + wg * HD);
      const unsigned long long vdesc0 = wg_desc(smem_u32(vbuf) + wg * BN * 128);
      const bool interior = !is_new && (pos0 + BN <= hi) && (pos0 >= wlo + L - 1);
      {   // V (fp8, both heads, 128 B rows) -> f16 [head][key][128 B] with the 128B swizzle (chunk ^ key & 7)
        const int nrows = is_new ? NEWROWS : BN;
#pragma unroll
        for (int i = 0; i < BN * 16 / NTHR; ++i) {
          const int u = tid + i * NTHR;
          const int key = u >> 4, q8 = u & 15;
          if (key < nrows) {
            unsigned w0, w1;
            lds64(smem_u32(vst + key * KR + q8 * 8), w0, w1);
            uint4 h;
            cvt_v4(w0, h.x, h.y);
            cvt_v4(w1, h.z, h.w);
            *reinterpret_cast<uint4*>(vbuf + (q8 >> 3) * BN * 128 + key * 128 + (((q8 & 7) ^ (key & 7)) << 4)) = h;
          }
        }
      }
      if (!(p.dbg & 16)) fence_async_smem();
      if constexpr (DB) {
        // VM 4: PV of the previous tile rides in the same wgmma batch as this tile's QK; one wait retires both;
        // the next tile's CTA barrier orders this tile's V conversion before its PV (no second barrier).
        float sc[32];
        wg_fence();
        if (is_new) {
          wg_qk16_ss_first(sc, qdesc0, kdesc0);
          wg_qk16_ss(sc, qdesc0 + 2, kdesc0 + 2, 1);
        } else {
          wg_qk64_ss_first(sc, qdesc0, kdesc0);
          wg_qk64_ss(sc, qdesc0 + 2, kdesc0 + 2, 1);
        }
        if (pk == 4) {
#pragma unroll
          for (int kq = 0; kq < 4; ++kq) wg_pv(o, pp[kq], vprev + (unsigned long long)(kq * 2048 >> 4));
        }
        wg_commit();
        wg_wait0();
        if (is_new)
          wg_soft<16>(sc, pp, o, m0r, m1r, l0r, l1r, false, true, pos0, hi, wlo, jr0, jr1, c, sl2);
        else
          wg_soft<64>(sc, pp, o, m0r, m1r, l0r, l1r, interior, false, pos0, hi, wlo, jr0, jr1, c, sl2);
        pk = is_new ? 1 : 4;
        vprev = vdesc0;
        continue;
      }
      if (is_new)
        wg_tile<16, true>(kdesc0, vdesc0, qa, o, m0r, m1r, l0r, l1r, false, true, pos0, hi, wlo, jr0, jr1, c, sl2);
      else
        wg_tile<64, true>(kdesc0, vdesc0, qa, o, m0r, m1r, l0r, l1r, interior, false, pos0, hi, wlo, jr0, jr1, c, sl2);
    }
    if constexpr (DB) {   // the last tile's PV (its V conversion is ordered by this barrier)
      __syncthreads();
      if (pk) {
        wg_fence();
        wg_pv(o, pp[0], vprev);
        if (pk == 4) {
#pragma unroll
          for (int kq = 1; kq < 4; ++kq) wg_pv(o, pp[kq], vprev + (unsigned long long)(kq * 2048 >> 4));
        }
        wg_commit();
        wg_wait0();
      }
    }
    cp_wait<0>();
    __syncthreads();
    float l0 = l0r, l1 = l1r;
    l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
    l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
    const float e0 = fast_exp2(m0r - LSE_REF), e1 = fast_exp2(m1r - LSE_REF);
    const float f0 = e0 * vsc, f1 = e1 * vsc;
    const size_t wr0 = (size_t)(b * L + jr0) * hq + (h0 + wg) * 8 + g;
    const size_t wr1 = (size_t)(b * L + jr1) * hq + (h0 + wg) * 8 + g;
#pragma unroll
    for (int nd = 0; nd < 8; ++nd) {
      const int dim = 8 * nd + 2 * c;
"""
_DE5 = r"""#ifndef LSE_HREF
#define LSE_HREF 16.0f   // claude-attn-fix lseunb: fixed reference of in-window partials (log2)
#define LSE_HLO -72.0f   // window of a partial's running max (log2) that is stored at LSE_HREF
#define LSE_HHI 80.0f
#define LSE_NAN __int_as_float(0x7fc00000)   // l slot of a partial stored at its own max
#endif
#ifndef LSE_REF
#define LSE_REF 56.0f  // claude-attn-fix lsefix: partial sums kept at 2^(m - 56), not 2^m (FP32 overflow at logit ~83 otherwise)
#endif
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
// ---- fused gated attention decode (one launch per call). No torch deps here.
// CTA = (split s, request b, kv-head pair hg). 256 threads = 8 warps.
//   warp w: local kv head hh = w & 1; decode (L=1): key slice ks = w >> 1 (4 slices of 16 keys per 64-key tile);
//   verify (L=8): row half rh = (w >> 1) & 1 (tokens 4rh..4rh+3), key half kh = w >> 2 (32 keys per tile).
// Tiles of 64 keys: K and V rows of both kv heads (128 B each) land in a 4-stage cp.async ring (fp8),
// V is converted once per tile to an f16 buffer (ldmatrix.trans for the PV B operand).
// QK: mma m16n8k32 e4m3 (queries rounded to E4M3 after RMS-norm/RoPE, as FA3 does), PV: mma m16n8k16 f16.
// The block's new tokens are one extra tile written from registers (also stored to the cache).
// Combine: every partial is scaled to the logit-0 reference (|logit| <= ~47 since q and k are RMS-normed),
// merged across warps in smem, added into an fp32 workspace with atomics; the last CTA of (b, hg) finishes
// o / l -> rmsnorm -> * sigmoid(gate) -> bf16 and re-zeroes the workspace.

#define DEVI __device__ __forceinline__

struct AttnParams {
  const unsigned short* qkv;   // bf16 bits [B*L, (2*hq + 2*hkv) * 64]
  unsigned char* kc;           // e4m3 [rows, hkv * 64]
  unsigned char* vc;
  const int* pt;               // [B, pt_stride]
  const int* seq;              // [B]
  const long long* loc;        // [B*L]
  const float* ksc;
  const float* vsc;
  const float* cos_t;          // [tmax, 32]
  const float* sin_t;
  unsigned short* out;         // bf16 [B*L, hq * 64]
  float* ws;                   // [B*L*hq*64]
  float* wsl;                  // [B*L*hq]
  unsigned* cnt;               // [B * hkv/2]
  int pt_stride, n_split, hq, hkv, page_shift, window, rope, tmax;
  float scale_log2;            // sm_scale * log2(e) * qk_scale_factor (k_scale applied in-kernel)
  int dbg;                     // lab ablations: 1 no q math, 2 no tile compute, 4 no combine, 8 no new tokens
};

constexpr int HD = 64;
constexpr int BN = 64;
constexpr int NTHR = 256;
constexpr int KROW = 144;                  // smem bytes per fp8 key row (both heads 128 B + 16 pad)
constexpr int VROW = 272;                  // smem bytes per f16 V row (2 heads * 64 * 2 B + 16 pad)
constexpr int STAGE = BN * KROW * 2;       // K rows then V rows
constexpr float NEG_BIG = -1.0e30f;

DEVI unsigned smem_u32(const void* p) { return (unsigned)__cvta_generic_to_shared(p); }

DEVI void cp_async4(unsigned dst, const void* src, bool valid) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" :: "r"(dst), "l"(src), "r"(valid ? 4 : 0));
}
"""
_DE6 = r"""// One verify tile (v9) for warp (head, m-tile): S = Q K^T (e4m3 mma, K from the fp8 ring), online softmax with lazy
// rescale, then (after the CTA barrier that completes the shared f16 V tile) O += P V via ldmatrix.trans.
// NTL = 8-key n-tiles in this tile (8 for 64 past keys, 2 for the block's new keys).
template <int NTL>
DEVI void verify_tile(const unsigned kaddr, const unsigned vaddr, const unsigned (&qa)[2][4], float (&o)[8][4],
                      float& m0r, float& m1r, float& l0r, float& l1r, const bool interior, const bool is_new,
                      const int pos0, const int hi, const int wlo, const int jr0, const int jr1, const int c,
                      const float sl2) {
  constexpr float RESCALE_T = 8.0f;
  float sc[NTL][4];
#pragma unroll
  for (int nt = 0; nt < NTL; ++nt) {
#pragma unroll
    for (int e = 0; e < 4; ++e) sc[nt][e] = 0.f;
#pragma unroll
    for (int k2 = 0; k2 < 2; ++k2) {
      unsigned b0, b1;
      lds64(kaddr + nt * 8 * KROW + k2 * 32, b0, b1);
      mma_e4m3(sc[nt], qa[k2], b0, b1);
    }
  }
  if (!interior) {
#pragma unroll
    for (int nt = 0; nt < NTL; ++nt) {
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int kk = nt * 8 + c * 2 + e;
        bool w0, w1;
        if (is_new) {
          w0 = (kk < 8) && (kk <= jr0);
          w1 = (kk < 8) && (kk <= jr1);
        } else {
          const int pos = pos0 + kk;
          w0 = (pos < hi) && (pos >= wlo + jr0);
          w1 = (pos < hi) && (pos >= wlo + jr1);
        }
        if (!w0) sc[nt][e] = -INFINITY;
        if (!w1) sc[nt][2 + e] = -INFINITY;
      }
    }
  }
  float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
  for (int nt = 0; nt < NTL; ++nt) {
    mx0 = fmaxf(mx0, fmaxf(sc[nt][0], sc[nt][1]));
    mx1 = fmaxf(mx1, fmaxf(sc[nt][2], sc[nt][3]));
  }
  mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
  mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
  mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
  mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
  mx0 *= sl2;
  mx1 *= sl2;
  const bool grow = (mx0 > m0r + RESCALE_T) || (mx1 > m1r + RESCALE_T);
  if (__any_sync(0xffffffffu, grow)) {
    const float n0 = fmaxf(m0r, mx0), n1 = fmaxf(m1r, mx1);
    const float a0 = fast_exp2(m0r - n0), a1 = fast_exp2(m1r - n1);
    m0r = n0;
    m1r = n1;
    l0r *= a0;
    l1r *= a1;
#pragma unroll
    for (int nd = 0; nd < 8; ++nd) {
      o[nd][0] *= a0;
      o[nd][1] *= a0;
      o[nd][2] *= a1;
      o[nd][3] *= a1;
    }
  }
  const float nm0 = -m0r, nm1 = -m1r;
#pragma unroll
  for (int nt = 0; nt < NTL; ++nt) {
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      sc[nt][e] = fast_exp2(fmaf(sc[nt][e], sl2, nm0));
      sc[nt][2 + e] = fast_exp2(fmaf(sc[nt][2 + e], sl2, nm1));
      l0r += sc[nt][e];
      l1r += sc[nt][2 + e];
    }
  }
  unsigned pa[NTL / 2][4];
#pragma unroll
  for (int kq = 0; kq < NTL / 2; ++kq) {
    pa[kq][0] = f2_to_f16x2(sc[2 * kq][0], sc[2 * kq][1]);
    pa[kq][1] = f2_to_f16x2(sc[2 * kq][2], sc[2 * kq][3]);
    pa[kq][2] = f2_to_f16x2(sc[2 * kq + 1][0], sc[2 * kq + 1][1]);
    pa[kq][3] = f2_to_f16x2(sc[2 * kq + 1][2], sc[2 * kq + 1][3]);
  }
  __syncthreads();   // the shared f16 V tile is complete
#pragma unroll
  for (int kq = 0; kq < NTL / 2; ++kq) {
#pragma unroll
    for (int dp = 0; dp < 4; ++dp) {
      unsigned rv[4];
      ldsm_x4_trans(rv, vaddr + kq * 16 * VROW + dp * 32);
      mma_f16(o[2 * dp], pa[kq], rv[0], rv[1]);
      mma_f16(o[2 * dp + 1], pa[kq], rv[2], rv[3]);
    }
  }
}

// ---- wgmma (VM 3): one warpgroup per kv head, M = 64 rows (8 tokens x 8 q heads), A operands from registers
DEVI void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
DEVI void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
DEVI void wg_wait0() { asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory"); }
// smem matrix descriptor, 128B swizzle, LBO = SBO = 1024 B (8 rows x 128 B; LBO unused for one atom per row)
DEVI unsigned long long wg_desc(unsigned addr) {
  return (unsigned long long)((addr & 0x3FFFFu) >> 4) | (64ull << 16) | (64ull << 32) | (1ull << 62);
}
// S[64 x 64] (+)= Q[64 x 32] (e4m3 regs) * K^T (e4m3, K-major smem)
DEVI void wg_qk64(float* d, const unsigned* a, unsigned long long desc, int acc) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
      "{%32, %33, %34, %35}, %36, p, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(acc));
}
// first k-step: D = A * B (scale-d = 0); write-only outputs so no non-wgmma instruction defines the accumulators
DEVI void wg_qk64_first(float* d, const unsigned* a, unsigned long long desc) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, 0, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
      "{%32, %33, %34, %35}, %36, p, 1, 1;\n}\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]),
        "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]),
        "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]),
        "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
DEVI void wg_qk16_first(float* d, const unsigned* a, unsigned long long desc) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, 0, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, p, 1, 1;\n}\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
// SS variants: A (Q) from smem too
DEVI void wg_qk64_ss(float* d, unsigned long long adesc, unsigned long long bdesc, int acc) {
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
      : "l"(adesc), "l"(bdesc), "r"(acc));
}
DEVI void wg_qk64_ss_first(float* d, unsigned long long adesc, unsigned long long bdesc) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, 0, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
      "%32, %33, p, 1, 1;\n}\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]),
        "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]),
        "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]),
        "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31])
      : "l"(adesc), "l"(bdesc));
}
DEVI void wg_qk16_ss(float* d, unsigned long long adesc, unsigned long long bdesc, int acc) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %10, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7}, %8, %9, p, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "l"(adesc), "l"(bdesc), "r"(acc));
}
DEVI void wg_qk16_ss_first(float* d, unsigned long long adesc, unsigned long long bdesc) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, 0, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7}, %8, %9, p, 1, 1;\n}\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7])
      : "l"(adesc), "l"(bdesc));
}
DEVI void wg_qk16(float* d, const unsigned* a, unsigned long long desc, int acc) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %13, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, p, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(acc));
}
// O[64 x 64] += P[64 x 16] (f16 regs) * V[16 keys x 64 dims] (f16 smem, MN-major -> trans-b = 1)
DEVI void wg_pv(float* d, const unsigned* a, unsigned long long desc) {
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
      "{%32, %33, %34, %35}, %36, 1, 1, 1, 1;\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}

DEVI void wg_bar(int id) {   // named barrier 1 or 2 for one warpgroup (immediate ids: ptxas reserves only these)
  if (id == 1) asm volatile("bar.sync 1, 128;\n" ::: "memory");
  else asm volatile("bar.sync 2, 128;\n" ::: "memory");
}
DEVI void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }

// Softmax of one wgmma S tile (VM 4): mask, row max, lazy rescale of o / l, exp2, row sums, P as f16 A fragments.
template <int NK>
DEVI void wg_soft(float (&s)[32], unsigned (&pa)[4][4], float (&o)[32], float& m0r, float& m1r, float& l0r,
                  float& l1r, const bool interior, const bool is_new, const int pos0, const int hi, const int wlo,
                  const int jr0, const int jr1, const int c, const float sl2) {
  constexpr float RESCALE_T = 8.0f;
  constexpr int NT = NK / 8;
  if (!interior) {
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int kk = nt * 8 + c * 2 + e;
        bool w0, w1;
        if (is_new) {
          w0 = (kk < 8) && (kk <= jr0);
          w1 = (kk < 8) && (kk <= jr1);
        } else {
          const int pos = pos0 + kk;
          w0 = (pos < hi) && (pos >= wlo + jr0);
          w1 = (pos < hi) && (pos >= wlo + jr1);
        }
        if (!w0) s[4 * nt + e] = -INFINITY;
        if (!w1) s[4 * nt + 2 + e] = -INFINITY;
      }
    }
  }
  float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    mx0 = fmaxf(mx0, fmaxf(s[4 * nt], s[4 * nt + 1]));
    mx1 = fmaxf(mx1, fmaxf(s[4 * nt + 2], s[4 * nt + 3]));
  }
  mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
  mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
  mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
  mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
  mx0 *= sl2;
  mx1 *= sl2;
  const bool grow = (mx0 > m0r + RESCALE_T) || (mx1 > m1r + RESCALE_T);
  if (__any_sync(0xffffffffu, grow)) {
    const float n0 = fmaxf(m0r, mx0), n1 = fmaxf(m1r, mx1);
    const float a0 = fast_exp2(m0r - n0), a1 = fast_exp2(m1r - n1);
    m0r = n0;
    m1r = n1;
    l0r *= a0;
    l1r *= a1;
#pragma unroll
    for (int nd = 0; nd < 8; ++nd) {
      o[4 * nd] *= a0;
      o[4 * nd + 1] *= a0;
      o[4 * nd + 2] *= a1;
      o[4 * nd + 3] *= a1;
    }
  }
  const float nm0 = -m0r, nm1 = -m1r;
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      s[4 * nt + e] = fast_exp2(fmaf(s[4 * nt + e], sl2, nm0));
      s[4 * nt + 2 + e] = fast_exp2(fmaf(s[4 * nt + 2 + e], sl2, nm1));
      l0r += s[4 * nt + e];
      l1r += s[4 * nt + 2 + e];
    }
  }
#pragma unroll
  for (int kq = 0; kq < NK / 16; ++kq) {
    pa[kq][0] = f2_to_f16x2(s[8 * kq + 0], s[8 * kq + 1]);
    pa[kq][1] = f2_to_f16x2(s[8 * kq + 2], s[8 * kq + 3]);
    pa[kq][2] = f2_to_f16x2(s[8 * kq + 4], s[8 * kq + 5]);
    pa[kq][3] = f2_to_f16x2(s[8 * kq + 6], s[8 * kq + 7]);
  }
}

// One verify tile with wgmma (VM 3). NK = keys in the tile (64 past, 16 new). kdesc0: K rows of this tile at the
// head's 64-byte offset; vdesc0: f16 V of this head. s[] layout per warp = mma.sync m16n8 accumulators per n-tile.
template <int NK, bool WAIT_PV, bool CTA_SYNC = true>
DEVI void wg_tile(const unsigned long long kdesc0, const unsigned long long vdesc0, const unsigned (&qa)[2][4],
                  float (&o)[32], float& m0r, float& m1r, float& l0r, float& l1r, const bool interior,
                  const bool is_new, const int pos0, const int hi, const int wlo, const int jr0, const int jr1,
                  const int c, const float sl2) {
  constexpr float RESCALE_T = 8.0f;
  constexpr int NT = NK / 8;
  float s[NK / 2];
  wg_fence();
  if constexpr (NK == 64) {
    wg_qk64_first(s, qa[0], kdesc0);
    wg_qk64(s, qa[1], kdesc0 + 2, 1);       // +32 B along K inside the 128 B swizzle row
  } else {
    wg_qk16_first(s, qa[0], kdesc0);
    wg_qk16(s, qa[1], kdesc0 + 2, 1);
  }
  wg_commit();
  wg_wait0();
  if (!interior) {
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int kk = nt * 8 + c * 2 + e;
        bool w0, w1;
        if (is_new) {
          w0 = (kk < 8) && (kk <= jr0);
          w1 = (kk < 8) && (kk <= jr1);
        } else {
          const int pos = pos0 + kk;
          w0 = (pos < hi) && (pos >= wlo + jr0);
          w1 = (pos < hi) && (pos >= wlo + jr1);
        }
        if (!w0) s[4 * nt + e] = -INFINITY;
        if (!w1) s[4 * nt + 2 + e] = -INFINITY;
      }
    }
  }
  float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    mx0 = fmaxf(mx0, fmaxf(s[4 * nt], s[4 * nt + 1]));
    mx1 = fmaxf(mx1, fmaxf(s[4 * nt + 2], s[4 * nt + 3]));
  }
  mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
  mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
  mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
  mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
  mx0 *= sl2;
  mx1 *= sl2;
  const bool grow = (mx0 > m0r + RESCALE_T) || (mx1 > m1r + RESCALE_T);
  if (__any_sync(0xffffffffu, grow)) {
    const float n0 = fmaxf(m0r, mx0), n1 = fmaxf(m1r, mx1);
    const float a0 = fast_exp2(m0r - n0), a1 = fast_exp2(m1r - n1);
    m0r = n0;
    m1r = n1;
    l0r *= a0;
    l1r *= a1;
#pragma unroll
    for (int nd = 0; nd < 8; ++nd) {
      o[4 * nd] *= a0;
      o[4 * nd + 1] *= a0;
      o[4 * nd + 2] *= a1;
      o[4 * nd + 3] *= a1;
    }
  }
  const float nm0 = -m0r, nm1 = -m1r;
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      s[4 * nt + e] = fast_exp2(fmaf(s[4 * nt + e], sl2, nm0));
      s[4 * nt + 2 + e] = fast_exp2(fmaf(s[4 * nt + 2 + e], sl2, nm1));
      l0r += s[4 * nt + e];
      l1r += s[4 * nt + 2 + e];
    }
  }
  unsigned pa[NK / 16][4];
#pragma unroll
  for (int kq = 0; kq < NK / 16; ++kq) {
    pa[kq][0] = f2_to_f16x2(s[8 * kq + 0], s[8 * kq + 1]);
    pa[kq][1] = f2_to_f16x2(s[8 * kq + 2], s[8 * kq + 3]);
    pa[kq][2] = f2_to_f16x2(s[8 * kq + 4], s[8 * kq + 5]);
    pa[kq][3] = f2_to_f16x2(s[8 * kq + 6], s[8 * kq + 7]);
  }
  if constexpr (CTA_SYNC) __syncthreads();   // the shared f16 V tile is complete
  wg_fence();
#pragma unroll
  for (int kq = 0; kq < NK / 16; ++kq) wg_pv(o, pa[kq], vdesc0 + (unsigned long long)(kq * 2048 >> 4));
  wg_commit();
  if constexpr (WAIT_PV) wg_wait0();   // else: the next tile's QK wait (wait_group 0) retires this PV
}

"""
_DE7 = r"""  };
  float4 qcos[QIT], qsin[QIT], kcos, ksin;
  if (p.rope) {
#pragma unroll
    for (int i = 0; i < QIT; ++i) {
      const int it = tid + i * NTHR;
      const int r = (it >> 3) % HROWS, pp = it & 7;
      const int pos = min(seq + (r >> 3), p.tmax - 1);
      qcos[i] = __ldg(reinterpret_cast<const float4*>(p.cos_t + (size_t)pos * 32 + pp * 4));
      qsin[i] = __ldg(reinterpret_cast<const float4*>(p.sin_t + (size_t)pos * 32 + pp * 4));
    }
    const int pos = min(seq + nj, p.tmax - 1);
    kcos = __ldg(reinterpret_cast<const float4*>(p.cos_t + (size_t)pos * 32 + npp * 4));
    ksin = __ldg(reinterpret_cast<const float4*>(p.sin_t + (size_t)pos * 32 + npp * 4));
  }

  // ---- 3. start the ring (all threads: 4 x 16 B per tile)
"""
_DE8 = r"""    }
    cp_commit();
  };
  // VM 6: warpgroup wg loads only its kv head's 64-byte half of every K/V row (thread i: rows i>>2 and +32,
  // 16-byte chunk 4 wg + (i & 3)), keeps its own page-index ring, converts the V bytes it copied itself.
  const int i6 = tid & 127, wg6 = tid >> 7;
  const int r6 = i6 >> 2, part6 = 4 * wg6 + (i6 & 3);
  int* idx6 = idxr + wg6 * IDXD * BN;
  auto idx6_issue = [&](int t) {
    if (i6 < BN) {
      const int pos = lo + t * BN + i6;
      const bool v = (t < nt_past) && (pos < hi);
"""
_DE9 = r"""      partial_write<SLABS>(dst + 0, a0);
      partial_write<SLABS>(dst + 1, a1);
      partial_write<SLABS>(dst + 2, a2);
      partial_write<SLABS>(dst + 3, a3);
      if (d4 == 0) partial_write<SLABS>(p.wsl + wrow, lsum);
    }
  } else if constexpr (VM == 0) {
    // ================= verify: warp = (head hh, m-tile rest): rows 16*rest.. = tokens 2rest, 2rest+1 x 8 heads
    const int mt = rest;
    unsigned qa[2][4];
#pragma unroll
    for (int k2 = 0; k2 < 2; ++k2) {
      const unsigned base = smem_u32(qs + (hh * HROWS + mt * 16) * 64 + k2 * 32 + c * 8);
      lds64(base + g * 64, qa[k2][0], qa[k2][2]);
      lds64(base + (g + 8) * 64, qa[k2][1], qa[k2][3]);
    }
    const int jr0 = 2 * mt, jr1 = 2 * mt + 1;
    float o[8][4];
#pragma unroll
    for (int nd = 0; nd < 8; ++nd)
#pragma unroll
      for (int e = 0; e < 4; ++e) o[nd][e] = 0.f;
    float m0r = NEG_BIG, m1r = NEG_BIG, l0r = 0.f, l1r = 0.f;

    for (int t = 0; t < n_tiles; ++t) {
      cp_wait<NSTAGE - 2>();
      __syncthreads();
      if constexpr (IDXS) {
        const int tn = t + NSTAGE - 1;
        const int ra = ridx(tn, kl), rb = ridx(tn, kl + 32);
        idx_issue(tn + IDXL);
        issue(tn, ra, rb);
      } else {
        const int ra = q0[0], rb = q1[0];
#pragma unroll
        for (int i = 0; i < QD - 1; ++i) {
          q0[i] = q0[i + 1];
          q1[i] = q1[i + 1];
        }
        q0[QD - 1] = row_of(t + NSTAGE - 1 + QD, kl);
        q1[QD - 1] = row_of(t + NSTAGE - 1 + QD, kl + 32);
        issue(t + NSTAGE - 1, ra, rb);
      }
      const bool is_new = (t >= nt_past);
"""
_DE10 = r"""    const bool rl0 = l0 > 0.f && !(m0r > LSE_HLO && m0r < LSE_HHI), rl1 = l1 > 0.f && !(m1r > LSE_HLO && m1r < LSE_HHI);   // claude-attn-fix lseunb
    const float f0 = rl0 ? 1.f : fast_exp2(m0r - LSE_HREF), f1 = rl1 ? 1.f : fast_exp2(m1r - LSE_HREF);
    const size_t wr0 = ((size_t)(b * L + jr0) * hq + (h0 + hh) * 8 + g) * p.n_split + s;
    const size_t wr1 = ((size_t)(b * L + jr1) * hq + (h0 + hh) * 8 + g) * p.n_split + s;
#pragma unroll
    for (int nd = 0; nd < 8; ++nd) {
      const int jj = nd >> 2, sub = nd & 3;
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int dim = 2 * (16 * jj + 8 * (sub >> 1) + 2 * c + e) + (sub & 1);
        partial_write<SLABS>(p.ws + wr0 * HD + dim, o[nd][e] * f0 * vsc);
        partial_write<SLABS>(p.ws + wr1 * HD + dim, o[nd][2 + e] * f1 * vsc);
      }
    }
    if (c == 0) {
      partial_write<SLABS>(p.wsl + wr0, rl0 ? LSE_NAN : l0 * f0);
      partial_write<SLABS>(p.wsl + wr1, rl1 ? LSE_NAN : l1 * f1);
      if constexpr (SLABS) {
"""
_DE11 = r"""      }
    }
  } else if constexpr (VM < 3) {
    // ================= verify v9: warp = (head hh, m-tile mt) as above; the V tile is converted to f16 ONCE per tile
    // into vh (shared by the 4 m-tile warps of each head), PV reads it with ldmatrix.trans.
    const int mt = rest;
    unsigned qa[2][4];
#pragma unroll
    for (int k2 = 0; k2 < 2; ++k2) {
      const unsigned base = smem_u32(qs + (hh * HROWS + mt * 16) * 64 + k2 * 32 + c * 8);
      lds64(base + g * 64, qa[k2][0], qa[k2][2]);
      lds64(base + (g + 8) * 64, qa[k2][1], qa[k2][3]);
    }
    const int jr0 = 2 * mt, jr1 = 2 * mt + 1;
    float o[8][4];
#pragma unroll
    for (int nd = 0; nd < 8; ++nd)
#pragma unroll
      for (int e = 0; e < 4; ++e) o[nd][e] = 0.f;
    float m0r = NEG_BIG, m1r = NEG_BIG, l0r = 0.f, l1r = 0.f;
    unsigned char* vh = newst + 2 * NEWROWS * KROW;   // f16 V [BN keys][VROW]: head 0 dims | head 1 dims
    const unsigned vaddr = smem_u32(vh) + ((vmat & 1) * 8 + vr) * VROW + hh * 128 + (vmat >> 1) * 16;

    for (int t = 0; t < n_tiles; ++t) {
      cp_wait<NSTAGE - 2>();
      __syncthreads();
      if constexpr (IDXS) {
        const int tn = t + NSTAGE - 1;
        const int ra = ridx(tn, kl), rb = ridx(tn, kl + 32);
        idx_issue(tn + IDXL);
        issue(tn, ra, rb);
      } else {
        const int ra = q0[0], rb = q1[0];
#pragma unroll
        for (int i = 0; i < QD - 1; ++i) {
          q0[i] = q0[i + 1];
          q1[i] = q1[i + 1];
        }
        q0[QD - 1] = row_of(t + NSTAGE - 1 + QD, kl);
        q1[QD - 1] = row_of(t + NSTAGE - 1 + QD, kl + 32);
        issue(t + NSTAGE - 1, ra, rb);
      }
      const bool is_new = (t >= nt_past);
"""
_DE12 = r"""      {   // V (fp8, both heads) -> f16 into vh: 16 units of 8 B per key row, 4 units per thread
        const int nrows = is_new ? NEWROWS : BN;
#pragma unroll
        for (int i = 0; i < BN * 16 / NTHR; ++i) {
          const int u = tid + i * NTHR;
          const int key = u >> 4, q8 = u & 15;
          if (key < nrows) {
            unsigned w0, w1;
            lds64(smem_u32(vst + key * KROW + q8 * 8), w0, w1);
            uint4 h;
            if constexpr (VM == 1) {
              cvt_v4(w0, h.x, h.y);
              cvt_v4(w1, h.z, h.w);
            } else {
              int_v4(w0, h.x, h.y);
              int_v4(w1, h.z, h.w);
            }
            *reinterpret_cast<uint4*>(vh + key * VROW + q8 * 16) = h;
          }
        }
      }
      const unsigned kaddr = smem_u32(kst + g * KROW + hh * HD + c * 8);
      const bool interior = !is_new && (pos0 + BN <= hi) && (pos0 >= wlo + L - 1);
      if (is_new)
        verify_tile<2>(kaddr, vaddr, qa, o, m0r, m1r, l0r, l1r, false, true, pos0, hi, wlo, jr0, jr1, c, sl2);
      else
        verify_tile<8>(kaddr, vaddr, qa, o, m0r, m1r, l0r, l1r, interior, false, pos0, hi, wlo, jr0, jr1, c, sl2);
    }
    cp_wait<0>();
    __syncthreads();
    float l0 = l0r, l1 = l1r;
    l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
    l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
    const bool rl0 = l0 > 0.f && !(m0r > LSE_HLO && m0r < LSE_HHI), rl1 = l1 > 0.f && !(m1r > LSE_HLO && m1r < LSE_HHI);   // claude-attn-fix lseunb
    const float e0 = rl0 ? 1.f : fast_exp2(m0r - LSE_HREF), e1 = rl1 ? 1.f : fast_exp2(m1r - LSE_HREF);
    const float vs = vsc * (VM == 2 ? 256.f : 1.f);   // VM 2 holds V * 2^-8
    const float f0 = e0 * vs, f1 = e1 * vs;
    const size_t wr0 = ((size_t)(b * L + jr0) * hq + (h0 + hh) * 8 + g) * p.n_split + s;
    const size_t wr1 = ((size_t)(b * L + jr1) * hq + (h0 + hh) * 8 + g) * p.n_split + s;
#pragma unroll
    for (int nd = 0; nd < 8; ++nd) {
      const int dim = 8 * nd + 2 * c;
      partial_write<SLABS>(reinterpret_cast<float2*>(p.ws + wr0 * HD + dim), make_float2(o[nd][0] * f0, o[nd][1] * f0));
      partial_write<SLABS>(reinterpret_cast<float2*>(p.ws + wr1 * HD + dim), make_float2(o[nd][2] * f1, o[nd][3] * f1));
    }
    if (c == 0) {
      partial_write<SLABS>(p.wsl + wr0, rl0 ? LSE_NAN : l0 * e0);
      partial_write<SLABS>(p.wsl + wr1, rl1 ? LSE_NAN : l1 * e1);
      if constexpr (SLABS) {
"""
_DE13 = r"""    }
  } else {
    // ================= verify VM 3 (wgmma): warpgroup wg = kv head, warp w4 of it = rows 16 w4.. (tokens 2w4, 2w4+1)
    const int wg = warp >> 2;
    const int w4 = warp & 3;
    unsigned qa[2][4];                 // e4m3 A fragments, natural dim order (K is read by wgmma unpermuted)
    if constexpr (VM != 4) {
#pragma unroll
      for (int k2 = 0; k2 < 2; ++k2) {
        const unsigned base = smem_u32(qs + (wg * HROWS + w4 * 16) * 64 + k2 * 32 + c * 4);
        qa[k2][0] = lds32(base + g * 64);
        qa[k2][1] = lds32(base + (g + 8) * 64);
        qa[k2][2] = lds32(base + g * 64 + 16);
        qa[k2][3] = lds32(base + (g + 8) * 64 + 16);
      }
    }
    const unsigned long long qdesc0 = wg_desc(smem_u32(qs) + wg * HD);   // VM 4: Q rows as K rows
    const int jr0 = 2 * w4, jr1 = 2 * w4 + 1;
    float o[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) o[i] = 0.f;
    float m0r = NEG_BIG, m1r = NEG_BIG, l0r = 0.f, l1r = 0.f;
    constexpr bool DB = (VM == 4);     // double-buffered f16 V; PV(t-1) issued with QK(t), 1 CTA barrier per tile
    unsigned pp[4][4];                 // VM 4: P of the previous tile (f16 A fragments), pk of its k16 chunks
    int pk = 0;
    unsigned long long vprev = 0;

"""
_DE14 = r"""}

void attn_run(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq,
              torch::Tensor loc, torch::Tensor ksc, torch::Tensor vsc, torch::Tensor cos_t, torch::Tensor sin_t,
              torch::Tensor out, torch::Tensor ws, torch::Tensor wsl, torch::Tensor cnt, int64_t L, int64_t n_split,
              int64_t hq, int64_t hkv, int64_t page_shift, int64_t window, int64_t rope, double scale_log2,
              int64_t nstage, int64_t dbg, int64_t vm) {
  AttnParams prm;
  prm.qkv = reinterpret_cast<const unsigned short*>(qkv.data_ptr());
  prm.kc = reinterpret_cast<unsigned char*>(kc.data_ptr());
  prm.vc = reinterpret_cast<unsigned char*>(vc.data_ptr());
  prm.pt = pt.data_ptr<int>();
  prm.seq = seq.data_ptr<int>();
  prm.loc = reinterpret_cast<const long long*>(loc.data_ptr<int64_t>());
  prm.ksc = ksc.data_ptr<float>();
  prm.vsc = vsc.data_ptr<float>();
  prm.cos_t = cos_t.data_ptr<float>();
  prm.sin_t = sin_t.data_ptr<float>();
  prm.out = reinterpret_cast<unsigned short*>(out.data_ptr());
  prm.ws = ws.data_ptr<float>();
  prm.wsl = wsl.data_ptr<float>();
  prm.cnt = reinterpret_cast<unsigned*>(cnt.data_ptr<int>());
  prm.pt_stride = (int)pt.stride(0);
  prm.n_split = (int)n_split;
  prm.hq = (int)hq;
  prm.hkv = (int)hkv;
  prm.page_shift = (int)page_shift;
  prm.window = (int)window;
  prm.rope = (int)rope;
  prm.tmax = (int)cos_t.size(0);
  prm.scale_log2 = (float)scale_log2;
  prm.dbg = (int)dbg;
"""
_DE15 = r"""  constexpr int KW = BN / KS;                   // keys per warp per tile (16 or 64)
  constexpr int NTL = KW / 8;                   // S n-tiles per warp
  constexpr int HROWS = (L == 1) ? 16 : L * 8;  // rows per head in the q tile (decode padded to 16)
  constexpr int QIT = (2 * HROWS * 8 + NTHR - 1) / NTHR;
  constexpr int NEWROWS = (L == 1) ? 16 : (VM == 0 ? 64 : 16);   // key rows of the new-token tile that warps read
  constexpr int QD = 4;                         // page-index lookahead past the ring (tiles)

  extern __shared__ __align__(128) unsigned char smem_raw[];
  // VM 3 (wgmma): 1024-aligned base; K rows are 128 B with the 128B swizzle (chunk ^ row&7), no pad.
  constexpr int KR = (VM >= 3) ? 128 : KROW;                    // smem bytes per K / V row
  constexpr int STG = BN * KR * 2;                              // ring stage: K rows then V rows
  unsigned char* smem = smem_raw;
  if constexpr (VM >= 3) smem = smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u);
  unsigned char* ring = smem;                                  // NSTAGE * STG
  unsigned char* vh3 = ring + NSTAGE * STG;                    // VM 3: f16 V [2 heads][64 keys][128 B], 128B swizzle
"""
_DE16 = r"""        const int ra = ridx(tn, kl), rb = ridx(tn, kl + BN / 2);
        idx_issue(tn + IDXL);
        issue(tn, ra, rb, (tn % NSTAGE) * STAGE);
      } else {
        const int ra = q0[0], rb = q1[0];
#pragma unroll
        for (int i = 0; i < QD - 1; ++i) {
          q0[i] = q0[i + 1];
          q1[i] = q1[i + 1];
        }
        q0[QD - 1] = row_of(t + NSTAGE - 1 + QD, kl);
        q1[QD - 1] = row_of(t + NSTAGE - 1 + QD, kl + BN / 2);
        issue(t + NSTAGE - 1, ra, rb, ((t + NSTAGE - 1) % NSTAGE) * STAGE);
      }
      const bool is_new = (t >= nt_past);
      if (p.dbg & 2) continue;
      const unsigned char* kst = is_new ? newst : ring + (t % NSTAGE) * STAGE;
      const unsigned char* vst = kst + (is_new ? NEWROWS : BN) * KROW;
      const int pos0 = is_new ? seq : lo + t * BN;
"""
_DE17 = r"""      mx0 = fmaxf(mx0, fmaxf(s[4 * nt], s[4 * nt + 1]));
      mx1 = fmaxf(mx1, fmaxf(s[4 * nt + 2], s[4 * nt + 3]));
    }
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
    mx0 *= sl2;
    mx1 *= sl2;
    const float n0 = fmaxf(m0r, mx0), n1 = fmaxf(m1r, mx1);
    const float a0 = fast_exp2(m0r - n0), a1 = fast_exp2(m1r - n1);
    m0r = n0;
    m1r = n1;
    l0r *= a0;
    l1r *= a1;
#pragma unroll
    for (int nd = 0; nd < 8; ++nd) {
      o[4 * nd] *= a0;
      o[4 * nd + 1] *= a0;
      o[4 * nd + 2] *= a1;
      o[4 * nd + 3] *= a1;
    }
    const float nm0 = -m0r, nm1 = -m1r;
    t0 = 0.f;
    t1 = 0.f;
#pragma unroll
"""
_DE18 = r"""    pa[kq][0] = f2_to_f16x2(p[8 * kq + 0], p[8 * kq + 1]);
    pa[kq][1] = f2_to_f16x2(p[8 * kq + 2], p[8 * kq + 3]);
    pa[kq][2] = f2_to_f16x2(p[8 * kq + 4], p[8 * kq + 5]);
    pa[kq][3] = f2_to_f16x2(p[8 * kq + 6], p[8 * kq + 7]);
  }
  const bool bad = !(t0 <= LIM) || !(t1 <= LIM);
  if (__any_sync(0xffffffffu, bad)) {
"""
_DE19 = r"""    for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        p[4 * nt + e] = fast_exp2(fmaf(s[4 * nt + e], sl2, nm0));
        p[4 * nt + 2 + e] = fast_exp2(fmaf(s[4 * nt + 2 + e], sl2, nm1));
        t0 += p[4 * nt + e];
        t1 += p[4 * nt + 2 + e];
      }
    }
"""
_DE20 = r"""#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
      "%32, %33, p, 1, 1;\n}\n"
"""
_DE21 = r"""    const int t0 = start + i * TILE;
    const int lo = max(t0, seq), hi = min(t0 + TILE, end);
    if (lo < hi) {   // same for every consumer thread
      for (int e = tid; e < (hi - lo) * 8; e += NT) {
        const int pos = lo + (e >> 3), c = e & 7, r = pos - t0;
        const int sw = ((c ^ (r & 7)) << 4);
        *reinterpret_cast<uint4*>(S.k + st * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.kn + (pos - seq) * ROWB + c * 16);
"""
_DE22 = r"""      uint32_t pa[4][4];
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        pa[ks][0] = ex2h2(fmaf(s[8 * ks], ssc, -dlo), fmaf(s[8 * ks + 1], ssc, -dlo));
        pa[ks][1] = ex2h2(fmaf(s[8 * ks + 2], ssc, -dhi), fmaf(s[8 * ks + 3], ssc, -dhi));
        pa[ks][2] = ex2h2(fmaf(s[8 * ks + 4], ssc, -dlo), fmaf(s[8 * ks + 5], ssc, -dlo));
        pa[ks][3] = ex2h2(fmaf(s[8 * ks + 6], ssc, -dhi), fmaf(s[8 * ks + 7], ssc, -dhi));
      }
"""
_DE23 = r"""      const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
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
"""
_DE24 = r"""        rank = (other > 0 && other - 1 < c) ? 1 : 0;
      }
      S.vidx = v ? -1 : (int)(smid * 2 + rank);
    }
    __syncthreads();
    if (S.vidx >= 0) {
      vc = S.vidx;
      const int64_t sp = vc >> 1, r = vc & 1;
      cs = (int)(T * (2048 * sp + r * p.w0) / (1024LL * G));
      ce = (int)(T * (2048 * sp + (r ? 2048 : p.w0)) / (1024LL * G));
    }
  }
"""
_DE25 = r"""  static EncodeTiledFn encode = nullptr;
  if (!encode) {
    void* fn = nullptr;
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &fn, cudaEnableDefault, &q);
    TORCH_CHECK(fn != nullptr, "cuTensorMapEncodeTiled unavailable");
    encode = reinterpret_cast<EncodeTiledFn>(fn);
  }
"""
_DD0 = ''.join((
    r"""#ifndef LSE_REF
#define LSE_REF 56.0f  // claude-attn-fix lsefix: partial sums kept at 2^(m - 56), not 2^m (FP32 overflow at logit ~83 otherwise)
#endif
// ---- fused gated attention decode (one launch per call). No torch deps here.
// CTA = (split s, request b, kv-head pair hg). 256 threads = 8 warps.
//   warp w: local kv head hh = w & 1; decode (L=1): key slice ks = w >> 1 (4 slices of 16 keys per 64-key tile);
//   verify (L=8): row half rh = (w >> 1) & 1 (tokens 4rh..4rh+3), key half kh = w >> 2 (32 keys per tile).
// Tiles of 64 keys: K and V rows of both kv heads (128 B each) land in a 4-stage cp.async ring (fp8),
// V is converted once per tile to an f16 buffer (ldmatrix.trans for the PV B operand).
// QK: mma m16n8k32 e4m3 (queries rounded to E4M3 after RMS-norm/RoPE, as FA3 does), PV: mma m16n8k16 f16.
// The block's new tokens are one extra tile written from registers (also stored to the cache).
// Combine: every partial is scaled to the logit-0 reference (|logit| <= ~47 since q and k are RMS-normed),
// merged across warps in smem, added into an fp32 workspace with atomics; the last CTA of (b, hg) finishes
// o / l -> rmsnorm -> * sigmoid(gate) -> bf16 and re-zeroes the workspace.

#define DEVI __device__ __forceinline__

struct AttnParams {
  const unsigned short* qkv;   // bf16 bits [B*L, (2*hq + 2*hkv) * 64]
  unsigned char* kc;           // e4m3 [rows, hkv * 64]
  unsigned char* vc;
  const int* pt;               // [B, pt_stride]
  const int* seq;              // [B]
  const long long* loc;        // [B*L]
  const float* ksc;
  const float* vsc;
  const float* cos_t;          // [tmax, 32]
  const float* sin_t;
  unsigned short* out;         // bf16 [B*L, hq * 64]
  float* ws;                   // [B*L*hq*64]
  float* wsl;                  // [B*L*hq]
  unsigned* cnt;               // [B * hkv/2]
  int pt_stride, n_split, hq, hkv, page_shift, window, rope, tmax;
  float scale_log2;            // sm_scale * log2(e) * qk_scale_factor (k_scale applied in-kernel)
  int dbg;                     // lab ablations: 1 no q math, 2 no tile compute, 4 no combine, 8 no new tokens
};

constexpr int HD = 64;
constexpr int BN = 64;
constexpr int NTHR = 256;
constexpr int KROW = 144;                  // smem bytes per fp8 key row (both heads 128 B + 16 pad)
constexpr int VROW = 272;                  // smem bytes per f16 V row (2 heads * 64 * 2 B + 16 pad)
constexpr int STAGE = BN * KROW * 2;       // K rows then V rows
constexpr float NEG_BIG = -1.0e30f;

DEVI unsigned smem_u32(const void* p) { return (unsigned)__cvta_generic_to_shared(p); }

DEVI void cp_async4(unsigned dst, const void* src, bool valid) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" :: "r"(dst), "l"(src), "r"(valid ? 4 : 0));
}
DEVI void cp_async16(unsigned dst, const void* src, bool valid) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(valid ? 16 : 0));
}
DEVI void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> DEVI void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N)); }

DEVI float bf16_to_f(unsigned short v) { return __uint_as_float(((unsigned)v) << 16); }

""",
    _DE0,
    r"""
DEVI void mma_e4m3(float* d, const unsigned* a, unsigned b0, unsigned b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
DEVI void mma_f16(float* d, const unsigned* a, unsigned b0, unsigned b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
""",
    _DE1,
    r"""DEVI void lds64(unsigned addr, unsigned& a, unsigned& b) {
  asm volatile("ld.shared.v2.b32 {%0, %1}, [%2];\n" : "=r"(a), "=r"(b) : "r"(addr));
}
DEVI unsigned movm_trans(unsigned a) {
  unsigned r;
  asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;\n" : "=r"(r) : "r"(a));
  return r;
}
DEVI unsigned lds32(unsigned addr) {
  unsigned v;
  asm volatile("ld.shared.b32 %0, [%1];\n" : "=r"(v) : "r"(addr));
  return v;
}

DEVI void mbar_init(unsigned addr, unsigned count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(addr), "r"(count));
}
DEVI void mbar_wait(unsigned addr, unsigned parity) {
  asm volatile(
      "{\n"
      ".reg .pred P1;\n"
      "LAB_WAIT:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
      "@P1 bra DONE;\n"
      "bra LAB_WAIT;\n"
      "DONE:\n"
      "}\n" :: "r"(addr), "r"(parity));
}
DEVI void mbar_arrive(unsigned addr) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(addr));
}
DEVI void cp_async_mbar_arrive(unsigned addr) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" :: "r"(addr));
}
DEVI void cp_async_wait_all() { asm volatile("cp.async.wait_all;\n" ::); }
DEVI void consumer_sync() { asm volatile("bar.sync 1, 256;\n" ::); }

// 4 e4m3 (one word) -> 2 f16x2, exact (conversion pipe)
DEVI void cvt_v4(unsigned w, unsigned& lo, unsigned& hi) {
  asm("{\n.reg .b16 a, b;\nmov.b32 {a, b}, %2;\ncvt.rn.f16x2.e4m3x2 %0, a;\ncvt.rn.f16x2.e4m3x2 %1, b;\n}\n"
      : "=r"(lo), "=r"(hi) : "r"(w));
}
// x = b0 | b1 << 16 (e4m3 bytes) -> f16x2 bits of value * 2^-8, exact (integer pipe): s eeee mmm -> s 0eeee mmm0000000
DEVI unsigned e4m3p_f16s8(unsigned x) { return (x + (x & 0x00800080u)) << 7; }
DEVI void int_v4(unsigned w, unsigned& lo, unsigned& hi) {
  lo = e4m3p_f16s8(prmt(w, 0x4140u));
  hi = e4m3p_f16s8(prmt(w, 0x4342u));
}

""",
))
_DD1 = r"""  }
  mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
  mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
  mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
  mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
  mx0 *= sl2;
  mx1 *= sl2;
  const bool grow = (mx0 > m0r + RESCALE_T) || (mx1 > m1r + RESCALE_T);
  if (__any_sync(0xffffffffu, grow)) {
    const float n0 = fmaxf(m0r, mx0), n1 = fmaxf(m1r, mx1);
    const float a0 = fast_exp2(m0r - n0), a1 = fast_exp2(m1r - n1);
    m0r = n0;
    m1r = n1;
    l0r *= a0;
    l1r *= a1;
#pragma unroll
    for (int nd = 0; nd < 8; ++nd) {
"""
_DD2 = r"""}
// S[64 x 64] (+)= Q[64 x 32] (e4m3 regs) * K^T (e4m3, K-major smem)
DEVI void wg_qk64(float* d, const unsigned* a, unsigned long long desc, int acc) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
      "{%32, %33, %34, %35}, %36, p, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(acc));
}
// first k-step: D = A * B (scale-d = 0); write-only outputs so no non-wgmma instruction defines the accumulators
DEVI void wg_qk64_first(float* d, const unsigned* a, unsigned long long desc) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, 0, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
      "{%32, %33, %34, %35}, %36, p, 1, 1;\n}\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]),
        "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]),
        "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]),
        "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
DEVI void wg_qk16_first(float* d, const unsigned* a, unsigned long long desc) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, 0, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, p, 1, 1;\n}\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
// SS variants: A (Q) from smem too
DEVI void wg_qk64_ss(float* d, unsigned long long adesc, unsigned long long bdesc, int acc) {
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
      : "l"(adesc), "l"(bdesc), "r"(acc));
}
DEVI void wg_qk64_ss_first(float* d, unsigned long long adesc, unsigned long long bdesc) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, 0, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
      "%32, %33, p, 1, 1;\n}\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]),
        "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]),
        "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]),
        "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31])
      : "l"(adesc), "l"(bdesc));
}
DEVI void wg_qk16_ss(float* d, unsigned long long adesc, unsigned long long bdesc, int acc) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %10, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7}, %8, %9, p, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "l"(adesc), "l"(bdesc), "r"(acc));
}
DEVI void wg_qk16_ss_first(float* d, unsigned long long adesc, unsigned long long bdesc) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, 0, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7}, %8, %9, p, 1, 1;\n}\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7])
      : "l"(adesc), "l"(bdesc));
}
DEVI void wg_qk16(float* d, const unsigned* a, unsigned long long desc, int acc) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %13, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, p, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(acc));
}
// O[64 x 64] += P[64 x 16] (f16 regs) * V[16 keys x 64 dims] (f16 smem, MN-major -> trans-b = 1)
DEVI void wg_pv(float* d, const unsigned* a, unsigned long long desc) {
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
      "{%32, %33, %34, %35}, %36, 1, 1, 1, 1;\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}

DEVI void wg_bar(int id) {   // named barrier 1 or 2 for one warpgroup (immediate ids: ptxas reserves only these)
  if (id == 1) asm volatile("bar.sync 1, 128;\n" ::: "memory");
  else asm volatile("bar.sync 2, 128;\n" ::: "memory");
}
DEVI void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }

// Softmax of one wgmma S tile (VM 4): mask, row max, lazy rescale of o / l, exp2, row sums, P as f16 A fragments.
template <int NK>
DEVI void wg_soft(float (&s)[32], unsigned (&pa)[4][4], float (&o)[32], float& m0r, float& m1r, float& l0r,
                  float& l1r, const bool interior, const bool is_new, const int pos0, const int hi, const int wlo,
                  const int jr0, const int jr1, const int c, const float sl2) {
  constexpr float RESCALE_T = 8.0f;
  constexpr int NT = NK / 8;
  if (!interior) {
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int kk = nt * 8 + c * 2 + e;
        bool w0, w1;
        if (is_new) {
          w0 = (kk < 8) && (kk <= jr0);
          w1 = (kk < 8) && (kk <= jr1);
        } else {
          const int pos = pos0 + kk;
          w0 = (pos < hi) && (pos >= wlo + jr0);
          w1 = (pos < hi) && (pos >= wlo + jr1);
        }
        if (!w0) s[4 * nt + e] = -INFINITY;
        if (!w1) s[4 * nt + 2 + e] = -INFINITY;
      }
    }
  }
  float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    mx0 = fmaxf(mx0, fmaxf(s[4 * nt], s[4 * nt + 1]));
    mx1 = fmaxf(mx1, fmaxf(s[4 * nt + 2], s[4 * nt + 3]));
  }
  mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
  mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
  mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
  mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
  mx0 *= sl2;
  mx1 *= sl2;
  const bool grow = (mx0 > m0r + RESCALE_T) || (mx1 > m1r + RESCALE_T);
  if (__any_sync(0xffffffffu, grow)) {
    const float n0 = fmaxf(m0r, mx0), n1 = fmaxf(m1r, mx1);
    const float a0 = fast_exp2(m0r - n0), a1 = fast_exp2(m1r - n1);
    m0r = n0;
    m1r = n1;
    l0r *= a0;
    l1r *= a1;
#pragma unroll
    for (int nd = 0; nd < 8; ++nd) {
      o[4 * nd] *= a0;
      o[4 * nd + 1] *= a0;
      o[4 * nd + 2] *= a1;
      o[4 * nd + 3] *= a1;
    }
  }
  const float nm0 = -m0r, nm1 = -m1r;
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      s[4 * nt + e] = fast_exp2(fmaf(s[4 * nt + e], sl2, nm0));
      s[4 * nt + 2 + e] = fast_exp2(fmaf(s[4 * nt + 2 + e], sl2, nm1));
      l0r += s[4 * nt + e];
      l1r += s[4 * nt + 2 + e];
    }
  }
#pragma unroll
  for (int kq = 0; kq < NK / 16; ++kq) {
    pa[kq][0] = f2_to_f16x2(s[8 * kq + 0], s[8 * kq + 1]);
    pa[kq][1] = f2_to_f16x2(s[8 * kq + 2], s[8 * kq + 3]);
    pa[kq][2] = f2_to_f16x2(s[8 * kq + 4], s[8 * kq + 5]);
    pa[kq][3] = f2_to_f16x2(s[8 * kq + 6], s[8 * kq + 7]);
  }
}

// One verify tile with wgmma (VM 3). NK = keys in the tile (64 past, 16 new). kdesc0: K rows of this tile at the
// head's 64-byte offset; vdesc0: f16 V of this head. s[] layout per warp = mma.sync m16n8 accumulators per n-tile.
template <int NK, bool WAIT_PV, bool CTA_SYNC = true>
DEVI void wg_tile(const unsigned long long kdesc0, const unsigned long long vdesc0, const unsigned (&qa)[2][4],
                  float (&o)[32], float& m0r, float& m1r, float& l0r, float& l1r, const bool interior,
                  const bool is_new, const int pos0, const int hi, const int wlo, const int jr0, const int jr1,
                  const int c, const float sl2) {
  constexpr float RESCALE_T = 8.0f;
  constexpr int NT = NK / 8;
  float s[NK / 2];
  wg_fence();
  if constexpr (NK == 64) {
    wg_qk64_first(s, qa[0], kdesc0);
    wg_qk64(s, qa[1], kdesc0 + 2, 1);       // +32 B along K inside the 128 B swizzle row
  } else {
    wg_qk16_first(s, qa[0], kdesc0);
    wg_qk16(s, qa[1], kdesc0 + 2, 1);
  }
  wg_commit();
  wg_wait0();
  if (!interior) {
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int kk = nt * 8 + c * 2 + e;
        bool w0, w1;
        if (is_new) {
          w0 = (kk < 8) && (kk <= jr0);
          w1 = (kk < 8) && (kk <= jr1);
        } else {
          const int pos = pos0 + kk;
          w0 = (pos < hi) && (pos >= wlo + jr0);
          w1 = (pos < hi) && (pos >= wlo + jr1);
        }
        if (!w0) s[4 * nt + e] = -INFINITY;
        if (!w1) s[4 * nt + 2 + e] = -INFINITY;
      }
    }
  }
  float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    mx0 = fmaxf(mx0, fmaxf(s[4 * nt], s[4 * nt + 1]));
    mx1 = fmaxf(mx1, fmaxf(s[4 * nt + 2], s[4 * nt + 3]));
  }
  mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
  mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
  mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
  mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
  mx0 *= sl2;
  mx1 *= sl2;
  const bool grow = (mx0 > m0r + RESCALE_T) || (mx1 > m1r + RESCALE_T);
  if (__any_sync(0xffffffffu, grow)) {
    const float n0 = fmaxf(m0r, mx0), n1 = fmaxf(m1r, mx1);
    const float a0 = fast_exp2(m0r - n0), a1 = fast_exp2(m1r - n1);
    m0r = n0;
    m1r = n1;
    l0r *= a0;
    l1r *= a1;
#pragma unroll
    for (int nd = 0; nd < 8; ++nd) {
      o[4 * nd] *= a0;
      o[4 * nd + 1] *= a0;
      o[4 * nd + 2] *= a1;
      o[4 * nd + 3] *= a1;
    }
  }
  const float nm0 = -m0r, nm1 = -m1r;
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      s[4 * nt + e] = fast_exp2(fmaf(s[4 * nt + e], sl2, nm0));
      s[4 * nt + 2 + e] = fast_exp2(fmaf(s[4 * nt + 2 + e], sl2, nm1));
      l0r += s[4 * nt + e];
      l1r += s[4 * nt + 2 + e];
    }
  }
  unsigned pa[NK / 16][4];
#pragma unroll
  for (int kq = 0; kq < NK / 16; ++kq) {
    pa[kq][0] = f2_to_f16x2(s[8 * kq + 0], s[8 * kq + 1]);
    pa[kq][1] = f2_to_f16x2(s[8 * kq + 2], s[8 * kq + 3]);
    pa[kq][2] = f2_to_f16x2(s[8 * kq + 4], s[8 * kq + 5]);
    pa[kq][3] = f2_to_f16x2(s[8 * kq + 6], s[8 * kq + 7]);
  }
  if constexpr (CTA_SYNC) __syncthreads();   // the shared f16 V tile is complete
  wg_fence();
#pragma unroll
  for (int kq = 0; kq < NK / 16; ++kq) wg_pv(o, pa[kq], vdesc0 + (unsigned long long)(kq * 2048 >> 4));
  wg_commit();
  if constexpr (WAIT_PV) wg_wait0();   // else: the next tile's QK wait (wait_group 0) retires this PV
}

"""
_DD3 = r"""  unsigned char* newst = qs + 2 * HROWS * 64;                  // [2][NEWROWS][KR] e4m3 (K rows, V rows)
  // VM 4: page indices travel through an smem ring by 4-byte cp.async, IDXL tiles ahead of their K/V issue, so no
  // register ever waits on a page-table load inside the loop (the register queue's WAW stall cost a DRAM trip/tile)
  constexpr bool IDXS = (L != 1) ? (VM >= 4) : (VM == 1);
  constexpr int IDXD = 8, IDXL = NSTAGE;
  int* idxr = reinterpret_cast<int*>(newst + 2 * NEWROWS * KR);    // [IDXD][BN]
  __shared__ int s_last;
"""
_DD4 = r"""  // ---- 5. new keys/values (last split): norm (+ RoPE), FP8 as stored, to the cache and registers
  unsigned kn0 = 0, kn1 = 0, vn0 = 0, vn1 = 0;
  if (last_split && warp < (16 * L + 31) / 32 && !(p.dbg & 8)) {
    float x[8], v[8];
    const unsigned w4[4] = {kraw.x, kraw.y, kraw.z, kraw.w};
    const unsigned v4[4] = {vraw.x, vraw.y, vraw.z, vraw.w};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      x[2 * k] = __uint_as_float(w4[k] << 16);
      x[2 * k + 1] = __uint_as_float(w4[k] & 0xffff0000u);
      v[2 * k] = __uint_as_float(v4[k] << 16);
      v[2 * k + 1] = __uint_as_float(v4[k] & 0xffff0000u);
    }
    float ss = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) ss += x[k] * x[k];
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    const float rn = rsqrtf(ss * (1.0f / HD) + 1e-5f);
#pragma unroll
    for (int k = 0; k < 8; ++k) x[k] *= rn;
    if (p.rope) {
      const float cv[4] = {kcos.x, kcos.y, kcos.z, kcos.w};
      const float sv[4] = {ksin.x, ksin.y, ksin.z, ksin.w};
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float e = x[2 * k], o = x[2 * k + 1];
        x[2 * k] = e * cv[k] - o * sv[k];
        x[2 * k + 1] = e * sv[k] + o * cv[k];
      }
    }
"""
_DD5 = r"""  if (own_new) {
    const int ob = nhh * HD + npp * 8;                       // byte offset in the 128 B row
    const int kob = (VM >= 3) ? ((((ob >> 4) ^ (nj & 7)) << 4) | (ob & 15)) : ob;
    *reinterpret_cast<uint2*>(newst + nj * KR + kob) = make_uint2(kn0, kn1);
    *reinterpret_cast<uint2*>(newst + (NEWROWS + nj) * KR + ob) = make_uint2(vn0, vn1);
  }
"""
_DD6 = r"""    if (last_split) __syncthreads();
  }

  // ---- 6. per-warp roles. QK uses a k-permutation shared by Q and K: mma k = 4c+i <-> dim 8c+i and
  // k = 16+4c+i <-> dim 8c+4+i (within each 32-dim block), so each thread's two k-chunks are one 64-bit load.
  const int hh = warp & 1;
  const int rest = warp >> 1;
  const float sl2 = p.scale_log2 * ksc;
"""
_DD7 = r"""  const int vmat = lane >> 3, vr = lane & 7;
  constexpr float RESCALE_T = 8.0f;     // lazy rescaling: keep the reference max until a row grows by 2^8

  if constexpr (L == 1) {
    // ================= decode, swapped: S^T = K Q^T (16 keys x 8 queries), O^T = V^T P^T (64 dims x 8 queries)
    const int kbase = rest * KW;           // 16 keys of each 64-key tile
    unsigned qb[2][2];                     // B fragments of Q^T: query g, k-blocks of 32 dims
#pragma unroll
    for (int k2 = 0; k2 < 2; ++k2) lds64(smem_u32(qs + (hh * HROWS + g) * 64 + k2 * 32 + c * 8), qb[k2][0], qb[k2][1]);
    float o[4][4];                         // O^T m-tiles: (pairs 0-15 even, odd), (pairs 16-31 even, odd)
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
      for (int e = 0; e < 4; ++e) o[i][e] = 0.f;
    float mref0 = NEG_BIG, mref1 = NEG_BIG, l0 = 0.f, l1 = 0.f;   // queries 2c, 2c+1

    for (int t = 0; t < n_tiles; ++t) {
      cp_wait<NSTAGE - 2>();
      __syncthreads();
      if constexpr (IDXS) {
        const int tn = t + NSTAGE - 1;
        const int ra = ridx(tn, kl), rb = ridx(tn, kl + 32);
        idx_issue(tn + IDXL);
        issue(tn, ra, rb);
      } else {
        const int ra = q0[0], rb = q1[0];
#pragma unroll
        for (int i = 0; i < QD - 1; ++i) {
          q0[i] = q0[i + 1];
          q1[i] = q1[i + 1];
        }
        q0[QD - 1] = row_of(t + NSTAGE - 1 + QD, kl);
        q1[QD - 1] = row_of(t + NSTAGE - 1 + QD, kl + 32);
        issue(t + NSTAGE - 1, ra, rb);
      }
      const bool is_new = (t >= nt_past);
      if ((is_new && kbase >= L) || (p.dbg & 2)) continue;
"""
_DD8 = ''.join((
    _DE2,
))
_DD9 = r"""        issue(tn, ra, rb);
      } else {
        const int ra = q0[0], rb = q1[0];
#pragma unroll
        for (int i = 0; i < QD - 1; ++i) {
          q0[i] = q0[i + 1];
          q1[i] = q1[i + 1];
        }
        q0[QD - 1] = row_of(t + NSTAGE - 1 + QD, kl);
        q1[QD - 1] = row_of(t + NSTAGE - 1 + QD, kl + 32);
        issue(t + NSTAGE - 1, ra, rb);
      }
      const bool is_new = (t >= nt_past);
"""
_DD10 = ''.join((
    '      if (p.dbg & 2) continue;\n',
    _DE3,
    r"""    const float f0 = fast_exp2(m0r - LSE_REF), f1 = fast_exp2(m1r - LSE_REF);
    const size_t wr0 = (size_t)(b * L + jr0) * hq + (h0 + hh) * 8 + g;
    const size_t wr1 = (size_t)(b * L + jr1) * hq + (h0 + hh) * 8 + g;
#pragma unroll
    for (int nd = 0; nd < 8; ++nd) {
      const int jj = nd >> 2, sub = nd & 3;
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int dim = 2 * (16 * jj + 8 * (sub >> 1) + 2 * c + e) + (sub & 1);
""",
))
_DD11 = r"""      const unsigned char* kst = is_new ? newst : ring + (t % NSTAGE) * STAGE;
      const unsigned char* vst = kst + (is_new ? NEWROWS : BN) * KROW;
      const int pos0 = is_new ? seq : lo + t * BN;
      {   // V (fp8, both heads) -> f16 into vh: 16 units of 8 B per key row, 4 units per thread
        const int nrows = is_new ? NEWROWS : BN;
#pragma unroll
        for (int i = 0; i < BN * 16 / NTHR; ++i) {
          const int u = tid + i * NTHR;
          const int key = u >> 4, q8 = u & 15;
          if (key < nrows) {
            unsigned w0, w1;
            lds64(smem_u32(vst + key * KROW + q8 * 8), w0, w1);
            uint4 h;
            if constexpr (VM == 1) {
              cvt_v4(w0, h.x, h.y);
              cvt_v4(w1, h.z, h.w);
            } else {
              int_v4(w0, h.x, h.y);
              int_v4(w1, h.z, h.w);
            }
            *reinterpret_cast<uint4*>(vh + key * VROW + q8 * 16) = h;
          }
        }
      }
      const unsigned kaddr = smem_u32(kst + g * KROW + hh * HD + c * 8);
      const bool interior = !is_new && (pos0 + BN <= hi) && (pos0 >= wlo + L - 1);
      if (is_new)
        verify_tile<2>(kaddr, vaddr, qa, o, m0r, m1r, l0r, l1r, false, true, pos0, hi, wlo, jr0, jr1, c, sl2);
      else
        verify_tile<8>(kaddr, vaddr, qa, o, m0r, m1r, l0r, l1r, interior, false, pos0, hi, wlo, jr0, jr1, c, sl2);
    }
    cp_wait<0>();
    __syncthreads();
    float l0 = l0r, l1 = l1r;
    l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
    l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
"""
_DD12 = ''.join((
    r"""    for (int t = 0; t < n_tiles; ++t) {
      cp_wait<NSTAGE - 2>();
      if (!(p.dbg & 48)) fence_async_smem();   // cp.async K rows -> visible to the wgmma (async proxy)
      __syncthreads();
      if constexpr (IDXS) {
        const int tn = t + NSTAGE - 1;
        const int ra = ridx(tn, kl), rb = ridx(tn, kl + 32);
        idx_issue(tn + IDXL);            // joins this tile's commit group
        issue(tn, ra, rb);
      } else {
        const int ra = q0[0], rb = q1[0];
#pragma unroll
        for (int i = 0; i < QD - 1; ++i) {
          q0[i] = q0[i + 1];
          q1[i] = q1[i + 1];
        }
        q0[QD - 1] = row_of(t + NSTAGE - 1 + QD, kl);
        q1[QD - 1] = row_of(t + NSTAGE - 1 + QD, kl + 32);
        issue(t + NSTAGE - 1, ra, rb);
      }
      const bool is_new = (t >= nt_past);
      if (p.dbg & 2) continue;
""",
    _DE4,
))
_DD13 = r"""template <int L, int NSTAGE, int VM>
constexpr int attn_smem_bytes() {
  if (VM >= 3) return 1024 + NSTAGE * BN * 128 * 2 + ((VM == 4 || VM == 6) ? 2 : 1) * 2 * BN * 128 + 2 * L * 8 * 64 + 2 * 16 * 128
                      + (VM >= 4 ? 8 * BN * 4 : 0) + (VM == 6 ? 8 * BN * 4 : 0);
  return NSTAGE * STAGE + 2 * ((L == 1) ? 16 : L * 8) * 64 + 2 * ((L == 1) ? 16 : (VM == 0 ? 64 : 16)) * KROW
         + ((L != 1 && VM != 0) ? BN * VROW : 0) + ((L == 1 && VM == 1) ? 8 * BN * 4 : 0);
}
"""
_DD14 = r"""
template <int L, int NS, int VM>
static void attn_launch_t(const AttnParams& prm, dim3 grid, cudaStream_t st) {
  constexpr int smem = attn_smem_bytes<L, NS, VM>();
  static bool init = false;
  if (!init) {
    cudaFuncSetAttribute(attn_fused<L, NS, VM>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    init = true;
  }
"""
_DD15 = r"""}

void attn_run(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq,
              torch::Tensor loc, torch::Tensor ksc, torch::Tensor vsc, torch::Tensor cos_t, torch::Tensor sin_t,
              torch::Tensor out, torch::Tensor ws, torch::Tensor wsl, torch::Tensor cnt, int64_t L, int64_t n_split,
              int64_t hq, int64_t hkv, int64_t page_shift, int64_t window, int64_t rope, double scale_log2,
              int64_t nstage, int64_t dbg, int64_t vm) {
  AttnParams prm;
  prm.qkv = reinterpret_cast<const unsigned short*>(qkv.data_ptr());
  prm.kc = reinterpret_cast<unsigned char*>(kc.data_ptr());
  prm.vc = reinterpret_cast<unsigned char*>(vc.data_ptr());
  prm.pt = pt.data_ptr<int>();
  prm.seq = seq.data_ptr<int>();
  prm.loc = reinterpret_cast<const long long*>(loc.data_ptr<int64_t>());
  prm.ksc = ksc.data_ptr<float>();
  prm.vsc = vsc.data_ptr<float>();
  prm.cos_t = cos_t.data_ptr<float>();
  prm.sin_t = sin_t.data_ptr<float>();
  prm.out = reinterpret_cast<unsigned short*>(out.data_ptr());
  prm.ws = ws.data_ptr<float>();
  prm.wsl = wsl.data_ptr<float>();
  prm.cnt = reinterpret_cast<unsigned*>(cnt.data_ptr<int>());
  prm.pt_stride = (int)pt.stride(0);
  prm.n_split = (int)n_split;
  prm.hq = (int)hq;
  prm.hkv = (int)hkv;
  prm.page_shift = (int)page_shift;
  prm.window = (int)window;
  prm.rope = (int)rope;
  prm.tmax = (int)cos_t.size(0);
  prm.scale_log2 = (float)scale_log2;
  prm.dbg = (int)dbg;
  dim3 grid((unsigned)n_split, (unsigned)pt.size(0), (unsigned)(hkv / 2));
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
"""
_DD16 = ''.join((
    _DE5,
    r"""DEVI void cp_async16(unsigned dst, const void* src, bool valid) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(valid ? 16 : 0));
}
DEVI void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> DEVI void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N)); }

DEVI float bf16_to_f(unsigned short v) { return __uint_as_float(((unsigned)v) << 16); }

""",
    _DE0,
    r"""
DEVI void mma_e4m3(float* d, const unsigned* a, unsigned b0, unsigned b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
DEVI void mma_f16(float* d, const unsigned* a, unsigned b0, unsigned b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
""",
    _DE1,
    r"""DEVI void lds64(unsigned addr, unsigned& a, unsigned& b) {
  asm volatile("ld.shared.v2.b32 {%0, %1}, [%2];\n" : "=r"(a), "=r"(b) : "r"(addr));
}
DEVI unsigned movm_trans(unsigned a) {
  unsigned r;
  asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;\n" : "=r"(r) : "r"(a));
  return r;
}
DEVI unsigned lds32(unsigned addr) {
  unsigned v;
  asm volatile("ld.shared.b32 %0, [%1];\n" : "=r"(v) : "r"(addr));
  return v;
}

DEVI void mbar_init(unsigned addr, unsigned count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(addr), "r"(count));
}
DEVI void mbar_wait(unsigned addr, unsigned parity) {
  asm volatile(
      "{\n"
      ".reg .pred P1;\n"
      "LAB_WAIT:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
      "@P1 bra DONE;\n"
      "bra LAB_WAIT;\n"
      "DONE:\n"
      "}\n" :: "r"(addr), "r"(parity));
}
DEVI void mbar_arrive(unsigned addr) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(addr));
}
DEVI void cp_async_mbar_arrive(unsigned addr) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" :: "r"(addr));
}
DEVI void cp_async_wait_all() { asm volatile("cp.async.wait_all;\n" ::); }
DEVI void consumer_sync() { asm volatile("bar.sync 1, 256;\n" ::); }

// 4 e4m3 (one word) -> 2 f16x2, exact (conversion pipe)
DEVI void cvt_v4(unsigned w, unsigned& lo, unsigned& hi) {
  asm("{\n.reg .b16 a, b;\nmov.b32 {a, b}, %2;\ncvt.rn.f16x2.e4m3x2 %0, a;\ncvt.rn.f16x2.e4m3x2 %1, b;\n}\n"
      : "=r"(lo), "=r"(hi) : "r"(w));
}
// x = b0 | b1 << 16 (e4m3 bytes) -> f16x2 bits of value * 2^-8, exact (integer pipe): s eeee mmm -> s 0eeee mmm0000000
DEVI unsigned e4m3p_f16s8(unsigned x) { return (x + (x & 0x00800080u)) << 7; }
DEVI void int_v4(unsigned w, unsigned& lo, unsigned& hi) {
  lo = e4m3p_f16s8(prmt(w, 0x4140u));
  hi = e4m3p_f16s8(prmt(w, 0x4342u));
}

""",
    _DE6,
))
_DD17 = r"""template <bool SLABS> DEVI void partial_write(float* p, float value) {
  if constexpr (SLABS) *p = value; else atomicAdd(p, value);
}
template <bool SLABS> DEVI void partial_write(float2* p, float2 value) {
  if constexpr (SLABS) *p = value; else atomicAdd(p, value);
}
template <int L, int NSTAGE, int VM, bool SLABS>
__global__ void __launch_bounds__(NTHR, 2) attn_fused(AttnParams p) {
  // warp w: local kv head hh = w & 1, rest = w >> 1.  decode: key slice = rest (16 keys of each 64-key tile);
  // verify: m-tile = rest (16 rows = tokens 2*rest, 2*rest+1 x 8 q heads), all 64 keys.
  constexpr int KS = (L == 1) ? 4 : 1;          // key slices across warps
  constexpr int KW = BN / KS;                   // keys per warp per tile (16 or 64)
  constexpr int NTL = KW / 8;                   // S n-tiles per warp
  constexpr int HROWS = (L == 1) ? 16 : L * 8;  // rows per head in the q tile (decode padded to 16)
  constexpr int QIT = (2 * HROWS * 8 + NTHR - 1) / NTHR;
  constexpr int NEWROWS = (L == 1) ? 16 : (VM == 0 ? 64 : 16);   // key rows of the new-token tile that warps read
  constexpr int QD = 4;                         // page-index lookahead past the ring (tiles)

  extern __shared__ __align__(128) unsigned char smem_raw[];
  // VM 3 (wgmma): 1024-aligned base; K rows are 128 B with the 128B swizzle (chunk ^ row&7), no pad.
  constexpr int KR = (VM >= 3) ? 128 : KROW;                    // smem bytes per K / V row
  constexpr int STG = BN * KR * 2;                              // ring stage: K rows then V rows
  unsigned char* smem = smem_raw;
  if constexpr (VM >= 3) smem = smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u);
  unsigned char* ring = smem;                                  // NSTAGE * STG
  unsigned char* vh3 = ring + NSTAGE * STG;                    // VM 3: f16 V [2 heads][64 keys][128 B], 128B swizzle
"""
_DD18 = ''.join((
    r"""  if constexpr (SLABS) {


    if (p.dbg & 64) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  }


  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int g = lane >> 2;
  const int c = lane & 3;
  const int s = blockIdx.x;
  const int b = blockIdx.y;
  const int hg = blockIdx.z;
  const int h0 = hg * 2;
  const int hq = p.hq, hkv = p.hkv;
  const int qkv_w = (2 * hq + 2 * hkv) * HD;
  const int row_w = hkv * HD;
  const int page = 1 << p.page_shift;
  const bool last_split = (s == p.n_split - 1);

  // ---- 1. loads that need nothing: seq, raw queries, raw new k/v
  const int seq = __ldg(p.seq + b);
  uint4 qraw[QIT];
#pragma unroll
  for (int i = 0; i < QIT; ++i) {
    const int it = tid + i * NTHR;
    const int prow = it >> 3, pp = it & 7;
    const int hh = prow / HROWS, r = prow % HROWS;
    const int j = r >> 3, gq = r & 7;
    qraw[i] = make_uint4(0u, 0u, 0u, 0u);
    if (it < 2 * HROWS * 8 && r < L * 8)
      qraw[i] = __ldg(reinterpret_cast<const uint4*>(p.qkv + (size_t)(b * L + j) * qkv_w + ((h0 + hh) * 8 + gq) * HD + pp * 8));
  }
  const bool own_new = last_split && tid < 16 * L;
  const int nrow = tid >> 3, nj = nrow >> 1, nhh = nrow & 1, npp = tid & 7;
  uint4 kraw = make_uint4(0u, 0u, 0u, 0u), vraw = kraw;
  if (own_new) {
    const size_t base = (size_t)(b * L + nj) * qkv_w;
    kraw = __ldg(reinterpret_cast<const uint4*>(p.qkv + base + (hq + h0 + nhh) * HD + npp * 8));
    vraw = __ldg(reinterpret_cast<const uint4*>(p.qkv + base + (hq + hkv + h0 + nhh) * HD + npp * 8));
  }
  const float ksc = __ldg(p.ksc);
  const float vsc = __ldg(p.vsc);
  const int* ptb = p.pt + (size_t)b * p.pt_stride;

  // ---- 2. this CTA's past keys and the first page indices
  const int lo_all = p.window > 0 ? max(seq - (p.window - 1), 0) : 0;
  const int n_past = seq - lo_all;
  const int per = ((n_past + p.n_split - 1) / p.n_split + BN - 1) / BN * BN;
  const int lo = lo_all + s * per;
  const int hi = min(lo + per, seq);
  const int nt_past = hi > lo ? (hi - lo + BN - 1) / BN : 0;
  const int n_tiles = nt_past + (last_split ? 1 : 0);
  const int kl = tid >> 3;
  const int part = tid & 7;
  auto row_of = [&](int t, int k) -> int {
    const int pos = lo + t * BN + k;
    if (t >= nt_past || pos >= hi) return -1;
    const int pg = __ldg(ptb + (pos >> p.page_shift));
    return pg * page + (pos & (page - 1));
  };
  int r0[NSTAGE - 1], r1[NSTAGE - 1], q0[QD], q1[QD];
  if constexpr (!IDXS) {
#pragma unroll
    for (int t = 0; t < NSTAGE - 1; ++t) {
      r0[t] = row_of(t, kl);
      r1[t] = row_of(t, kl + 32);
    }
#pragma unroll
    for (int i = 0; i < QD; ++i) {
      q0[i] = row_of(NSTAGE - 1 + i, kl);
      q1[i] = row_of(NSTAGE - 1 + i, kl + 32);
    }
  }
  auto idx_issue = [&](int t) {     // page indices of tile t -> idxr[t % IDXD] (threads 0..BN-1, one key each)
    if (tid < BN) {
      const int pos = lo + t * BN + tid;
      const bool v = (t < nt_past) && (pos < hi);
      cp_async4(smem_u32(idxr + (t % IDXD) * BN + tid), ptb + (v ? (pos >> p.page_shift) : 0), v);
    }
  };
  auto ridx = [&](int t, int k) -> int {   // flat row of key k of tile t from the index ring (-1 = none)
    const int pos = lo + t * BN + k;
    if (t >= nt_past || pos >= hi) return -1;
    return idxr[(t % IDXD) * BN + k] * page + (pos & (page - 1));
""",
    _DE7,
    r"""  auto issue = [&](int t, int ra, int rb) {
    if (t < nt_past) {
      const unsigned dk0 = smem_u32(ring + (t % NSTAGE) * STG);
      const unsigned dv = dk0 + BN * KR + part * 16;
      const size_t off = (size_t)h0 * HD + part * 16;
      const size_t oa = (size_t)(ra >= 0 ? ra : 0) * row_w + off;
      const size_t ob = (size_t)(rb >= 0 ? rb : 0) * row_w + off;
      const int ch0 = (VM >= 3) ? (part ^ (kl & 7)) : part;    // (kl + 32) & 7 == kl & 7
      cp_async16(dk0 + kl * KR + ch0 * 16, p.kc + oa, ra >= 0);
      cp_async16(dk0 + (kl + 32) * KR + ch0 * 16, p.kc + ob, rb >= 0);
      cp_async16(dv + kl * KR, p.vc + oa, ra >= 0);
      cp_async16(dv + (kl + 32) * KR, p.vc + ob, rb >= 0);
""",
    _DE8,
    r"""      cp_async4(smem_u32(idx6 + (t % IDXD) * BN + i6), ptb + (v ? (pos >> p.page_shift) : 0), v);
    }
  };
  auto issue6 = [&](int t) {
    if (t < nt_past) {
      const unsigned dk0 = smem_u32(ring + (t % NSTAGE) * STG);
      const size_t off = (size_t)h0 * HD + part6 * 16;
""",
))
_DD19 = ''.join((
    _DE9,
    '      if (p.dbg & 2) continue;\n',
    _DE3,
    _DE10,
    '        if (rl0) { p.wsl[(size_t)gridDim.x * gridDim.y * L * p.hq + wr0] = m0r; p.wsl[2 * (size_t)gridDim.x * gridDim.y * L * p.hq + wr0] = l0; }\n        if (rl1) { p.wsl[(size_t)gridDim.x * gridDim.y * L * p.hq + wr1] = m1r; p.wsl[2 * (size_t)gridDim.x * gridDim.y * L * p.hq + wr1] = l1; }\n',
    _DE11,
    '      if (p.dbg & 2) continue;\n      const unsigned char* kst = is_new ? newst : ring + (t % NSTAGE) * STAGE;\n      const unsigned char* vst = kst + (is_new ? NEWROWS : BN) * KROW;\n      const int pos0 = is_new ? seq : lo + t * BN;\n',
    _DE12,
    '        if (rl0) { p.wsl[(size_t)gridDim.x * gridDim.y * L * p.hq + wr0] = m0r; p.wsl[2 * (size_t)gridDim.x * gridDim.y * L * p.hq + wr0] = l0; }\n        if (rl1) { p.wsl[(size_t)gridDim.x * gridDim.y * L * p.hq + wr1] = m1r; p.wsl[2 * (size_t)gridDim.x * gridDim.y * L * p.hq + wr1] = l1; }\n      }\n',
    _DE13,
))
_DD20 = r"""      __syncthreads();
      if constexpr (IDXS) {
        const int tn = t + NSTAGE - 1;
        const int ra = ridx(tn, kl), rb = ridx(tn, kl + 32);
        idx_issue(tn + IDXL);            // joins this tile's commit group
        issue(tn, ra, rb);
      } else {
        const int ra = q0[0], rb = q1[0];
#pragma unroll
        for (int i = 0; i < QD - 1; ++i) {
          q0[i] = q0[i + 1];
          q1[i] = q1[i + 1];
        }
        q0[QD - 1] = row_of(t + NSTAGE - 1 + QD, kl);
        q1[QD - 1] = row_of(t + NSTAGE - 1 + QD, kl + 32);
        issue(t + NSTAGE - 1, ra, rb);
      }
      const bool is_new = (t >= nt_past);
"""
_DD21 = r"""      const unsigned char* kst = is_new ? newst : ring + (t % NSTAGE) * STG;
      const unsigned char* vst = kst + (is_new ? NEWROWS : BN) * KR;
      const int pos0 = is_new ? seq : lo + t * BN;
      unsigned char* vbuf = vh3 + (DB ? (t & 1) * 2 * BN * 128 : 0);
      const unsigned long long kdesc0 = wg_desc(smem_u32(kst) + wg * HD);
      const unsigned long long vdesc0 = wg_desc(smem_u32(vbuf) + wg * BN * 128);
      const bool interior = !is_new && (pos0 + BN <= hi) && (pos0 >= wlo + L - 1);
      {   // V (fp8, both heads, 128 B rows) -> f16 [head][key][128 B] with the 128B swizzle (chunk ^ key & 7)
        const int nrows = is_new ? NEWROWS : BN;
#pragma unroll
        for (int i = 0; i < BN * 16 / NTHR; ++i) {
          const int u = tid + i * NTHR;
          const int key = u >> 4, q8 = u & 15;
          if (key < nrows) {
            unsigned w0, w1;
            lds64(smem_u32(vst + key * KR + q8 * 8), w0, w1);
            uint4 h;
            cvt_v4(w0, h.x, h.y);
            cvt_v4(w1, h.z, h.w);
            *reinterpret_cast<uint4*>(vbuf + (q8 >> 3) * BN * 128 + key * 128 + (((q8 & 7) ^ (key & 7)) << 4)) = h;
          }
        }
      }
"""
_DD22 = r"""      if constexpr (DB) {
        // VM 4: PV of the previous tile rides in the same wgmma batch as this tile's QK; one wait retires both;
        // the next tile's CTA barrier orders this tile's V conversion before its PV (no second barrier).
        float sc[32];
        wg_fence();
        if (is_new) {
          wg_qk16_ss_first(sc, qdesc0, kdesc0);
          wg_qk16_ss(sc, qdesc0 + 2, kdesc0 + 2, 1);
        } else {
          wg_qk64_ss_first(sc, qdesc0, kdesc0);
          wg_qk64_ss(sc, qdesc0 + 2, kdesc0 + 2, 1);
        }
        if (pk == 4) {
#pragma unroll
          for (int kq = 0; kq < 4; ++kq) wg_pv(o, pp[kq], vprev + (unsigned long long)(kq * 2048 >> 4));
        }
        wg_commit();
        wg_wait0();
        if (is_new)
          wg_soft<16>(sc, pp, o, m0r, m1r, l0r, l1r, false, true, pos0, hi, wlo, jr0, jr1, c, sl2);
        else
          wg_soft<64>(sc, pp, o, m0r, m1r, l0r, l1r, interior, false, pos0, hi, wlo, jr0, jr1, c, sl2);
        pk = is_new ? 1 : 4;
        vprev = vdesc0;
        continue;
      }
      if (is_new)
        wg_tile<16, true>(kdesc0, vdesc0, qa, o, m0r, m1r, l0r, l1r, false, true, pos0, hi, wlo, jr0, jr1, c, sl2);
      else
        wg_tile<64, true>(kdesc0, vdesc0, qa, o, m0r, m1r, l0r, l1r, interior, false, pos0, hi, wlo, jr0, jr1, c, sl2);
    }
    if constexpr (DB) {   // the last tile's PV (its V conversion is ordered by this barrier)
      __syncthreads();
      if (pk) {
        wg_fence();
        wg_pv(o, pp[0], vprev);
        if (pk == 4) {
#pragma unroll
          for (int kq = 1; kq < 4; ++kq) wg_pv(o, pp[kq], vprev + (unsigned long long)(kq * 2048 >> 4));
        }
        wg_commit();
        wg_wait0();
      }
    }
    cp_wait<0>();
"""
_DD23 = r"""    const bool rl0 = l0 > 0.f && !(m0r > LSE_HLO && m0r < LSE_HHI), rl1 = l1 > 0.f && !(m1r > LSE_HLO && m1r < LSE_HHI);   // claude-attn-fix lseunb
    const float e0 = rl0 ? 1.f : fast_exp2(m0r - LSE_HREF), e1 = rl1 ? 1.f : fast_exp2(m1r - LSE_HREF);
    const float f0 = e0 * vsc, f1 = e1 * vsc;
    const size_t wr0 = ((size_t)(b * L + jr0) * hq + (h0 + wg) * 8 + g) * p.n_split + s;
    const size_t wr1 = ((size_t)(b * L + jr1) * hq + (h0 + wg) * 8 + g) * p.n_split + s;
#pragma unroll
    for (int nd = 0; nd < 8; ++nd) {
      const int dim = 8 * nd + 2 * c;
      partial_write<SLABS>(reinterpret_cast<float2*>(p.ws + wr0 * HD + dim), make_float2(o[4 * nd] * f0, o[4 * nd + 1] * f0));
      partial_write<SLABS>(reinterpret_cast<float2*>(p.ws + wr1 * HD + dim), make_float2(o[4 * nd + 2] * f1, o[4 * nd + 3] * f1));
    }
    if (c == 0) {
      partial_write<SLABS>(p.wsl + wr0, rl0 ? LSE_NAN : l0 * e0);
      partial_write<SLABS>(p.wsl + wr1, rl1 ? LSE_NAN : l1 * e1);
      if constexpr (SLABS) {
        if (rl0) { p.wsl[(size_t)gridDim.x * gridDim.y * L * p.hq + wr0] = m0r; p.wsl[2 * (size_t)gridDim.x * gridDim.y * L * p.hq + wr0] = l0; }
        if (rl1) { p.wsl[(size_t)gridDim.x * gridDim.y * L * p.hq + wr1] = m1r; p.wsl[2 * (size_t)gridDim.x * gridDim.y * L * p.hq + wr1] = l1; }
      }
    }
  }
  if constexpr (SLABS) return;
  __threadfence();
  __syncthreads();
  if (tid == 0) {
    const unsigned done = atomicAdd(p.cnt + b * (hkv / 2) + hg, 1u);
    s_last = (done == (unsigned)(p.n_split - 1));
  }
  __syncthreads();
  if (!s_last) return;
  __threadfence();
  // ---- 9. finalize (b, hg): rows (token j, 16 q heads), 8 threads per row, 8 dims each
  for (int it = tid; it < L * 16 * 8; it += NTHR) {
    const int row = it >> 3, pp = it & 7;
    const int j = row >> 4, ql = row & 15;
    const int qh = h0 * 8 + ql;
    const size_t wrow = (size_t)(b * L + j) * hq + qh;
    const uint4 graw = __ldg(reinterpret_cast<const uint4*>(p.qkv + (size_t)(b * L + j) * qkv_w + (hq + 2 * hkv) * HD + qh * HD + pp * 8));
    float* src = p.ws + wrow * HD + pp * 8;
    float y[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) y[i] = atomicExch(src + i, 0.f);
    float l = 0.f;
    if (pp == 0) l = atomicExch(p.wsl + wrow, 0.f);
    l = __shfl_sync(0xffffffffu, l, lane & ~7);
    const float inv_l = 1.f / l;
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) { y[i] *= inv_l; ss += y[i] * y[i]; }
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    const float rn = rsqrtf(ss * (1.0f / HD) + 1e-5f);
    const unsigned gw[4] = {graw.x, graw.y, graw.z, graw.w};
    unsigned ow[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float g0 = __uint_as_float(gw[i] << 16), g1 = __uint_as_float(gw[i] & 0xffff0000u);
      const float s0 = 1.f / (1.f + __expf(-g0)), s1 = 1.f / (1.f + __expf(-g1));
      ow[i] = f2_to_bf16x2(y[2 * i] * rn * s0, y[2 * i + 1] * rn * s1);
    }
    *reinterpret_cast<uint4*>(p.out + (size_t)(b * L + j) * hq * HD + qh * HD + pp * 8) = make_uint4(ow[0], ow[1], ow[2], ow[3]);
  }
  if (tid == 0) p.cnt[b * (hkv / 2) + hg] = 0u;
}

template <int L, int NSTAGE, int VM>
constexpr int attn_smem_bytes() {
"""
_DD24 = ''.join((
    r"""
template <int L, int NS, int VM, bool SLABS>
static void attn_launch_t(const AttnParams& prm, dim3 grid, cudaStream_t st) {
  constexpr int smem = attn_smem_bytes<L, NS, VM>();
  static bool init = false;
  if (!init) {
    cudaFuncSetAttribute(attn_fused<L, NS, VM, SLABS>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    init = true;
  }

  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid; cfg.blockDim = NTHR; cfg.dynamicSmemBytes = smem; cfg.stream = st;
  cudaLaunchAttribute attr = {};
  if (prm.dbg & 64) {
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = &attr; cfg.numAttrs = 1;
  }
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, attn_fused<L, NS, VM, SLABS>, prm));
""",
    _DE14,
    '  dim3 grid((unsigned)n_split, (unsigned)pt.size(0), (unsigned)(hkv / 2));\n  cudaStream_t st = at::cuda::getCurrentCUDAStream();\n\n',
))
_DD25 = r"""#ifndef LSE_REF
#define LSE_REF 56.0f  // claude-attn-fix lsefix: partial sums kept at 2^(m - 56), not 2^m (FP32 overflow at logit ~83 otherwise)
#endif

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
// ---- fused gated attention decode (one launch per call). No torch deps here.
// CTA = (split s, request b, kv-head pair hg). 256 threads = 8 warps.
//   warp w: local kv head hh = w & 1; decode (L=1): key slice ks = w >> 1 (4 slices of 16 keys per 64-key tile);
//   verify (L=8): row half rh = (w >> 1) & 1 (tokens 4rh..4rh+3), key half kh = w >> 2 (32 keys per tile).
// Tiles of 64 keys: K and V rows of both kv heads (128 B each) land in a 4-stage cp.async ring (fp8),
// V is converted once per tile to an f16 buffer (ldmatrix.trans for the PV B operand).
// QK: mma m16n8k32 e4m3 (queries rounded to E4M3 after RMS-norm/RoPE, as FA3 does), PV: mma m16n8k16 f16.
// The block's new tokens are one extra tile written from registers (also stored to the cache).
// Combine: every partial is scaled to the logit-0 reference (|logit| <= ~47 since q and k are RMS-normed),
// merged across warps in smem, added into an fp32 workspace with atomics; the last CTA of (b, hg) finishes
// o / l -> rmsnorm -> * sigmoid(gate) -> bf16 and re-zeroes the workspace.

#define DEVI __device__ __forceinline__

struct AttnParams {
  const unsigned short* qkv;   // bf16 bits [B*L, (2*hq + 2*hkv) * 64]
  unsigned char* kc;           // e4m3 [rows, hkv * 64]
  unsigned char* vc;
  const int* pt;               // [B, pt_stride]
  const int* seq;              // [B]
  const long long* loc;        // [B*L]
  const float* ksc;
  const float* vsc;
  const float* cos_t;          // [tmax, 32]
  const float* sin_t;
  unsigned short* out;         // bf16 [B*L, hq * 64]
  float* ws;                   // [B*L*hq*64]
  float* wsl;                  // [B*L*hq]
  unsigned* cnt;               // [B * hkv/2]
  int pt_stride, n_split, hq, hkv, page_shift, window, rope, tmax;
  float scale_log2;            // sm_scale * log2(e) * qk_scale_factor (k_scale applied in-kernel)
  int dbg;                     // lab ablations: 1 no q math, 2 no tile compute, 4 no combine, 8 no new tokens
};

constexpr int HD = 64;
"""
_DD26 = r"""DEVI void wg_qk64(float* d, const unsigned* a, unsigned long long desc, int acc) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
      "{%32, %33, %34, %35}, %36, p, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(acc));
}
"""
_DD27 = r"""DEVI void wg_qk64_first(float* d, const unsigned* a, unsigned long long desc) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, 0, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
      "{%32, %33, %34, %35}, %36, p, 1, 1;\n}\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]),
        "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]),
        "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]),
        "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
"""
_DD28 = r"""DEVI void wg_pv(float* d, const unsigned* a, unsigned long long desc) {
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
      "{%32, %33, %34, %35}, %36, 1, 1, 1, 1;\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
"""
_DD29 = r"""DEVI void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }

// Softmax of one wgmma S tile (VM 4): mask, row max, lazy rescale of o / l, exp2, row sums, P as f16 A fragments.
template <int NK>
DEVI void wg_soft(float (&s)[32], unsigned (&pa)[4][4], float (&o)[32], float& m0r, float& m1r, float& l0r,
                  float& l1r, const bool interior, const bool is_new, const int pos0, const int hi, const int wlo,
                  const int jr0, const int jr1, const int c, const float sl2) {
  constexpr float RESCALE_T = 8.0f;
  constexpr int NT = NK / 8;
  if (!interior) {
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int kk = nt * 8 + c * 2 + e;
        bool w0, w1;
        if (is_new) {
          w0 = (kk < 8) && (kk <= jr0);
          w1 = (kk < 8) && (kk <= jr1);
        } else {
          const int pos = pos0 + kk;
          w0 = (pos < hi) && (pos >= wlo + jr0);
          w1 = (pos < hi) && (pos >= wlo + jr1);
        }
        if (!w0) s[4 * nt + e] = -INFINITY;
        if (!w1) s[4 * nt + 2 + e] = -INFINITY;
      }
    }
  }
  float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    mx0 = fmaxf(mx0, fmaxf(s[4 * nt], s[4 * nt + 1]));
    mx1 = fmaxf(mx1, fmaxf(s[4 * nt + 2], s[4 * nt + 3]));
  }
  mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
  mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
  mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
  mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
  mx0 *= sl2;
  mx1 *= sl2;
  const bool grow = (mx0 > m0r + RESCALE_T) || (mx1 > m1r + RESCALE_T);
  if (__any_sync(0xffffffffu, grow)) {
    const float n0 = fmaxf(m0r, mx0), n1 = fmaxf(m1r, mx1);
    const float a0 = fast_exp2(m0r - n0), a1 = fast_exp2(m1r - n1);
    m0r = n0;
    m1r = n1;
    l0r *= a0;
    l1r *= a1;
#pragma unroll
    for (int nd = 0; nd < 8; ++nd) {
      o[4 * nd] *= a0;
      o[4 * nd + 1] *= a0;
      o[4 * nd + 2] *= a1;
      o[4 * nd + 3] *= a1;
    }
  }
  const float nm0 = -m0r, nm1 = -m1r;
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      s[4 * nt + e] = fast_exp2(fmaf(s[4 * nt + e], sl2, nm0));
      s[4 * nt + 2 + e] = fast_exp2(fmaf(s[4 * nt + 2 + e], sl2, nm1));
      l0r += s[4 * nt + e];
      l1r += s[4 * nt + 2 + e];
    }
  }
#pragma unroll
  for (int kq = 0; kq < NK / 16; ++kq) {
    pa[kq][0] = f2_to_f16x2(s[8 * kq + 0], s[8 * kq + 1]);
    pa[kq][1] = f2_to_f16x2(s[8 * kq + 2], s[8 * kq + 3]);
    pa[kq][2] = f2_to_f16x2(s[8 * kq + 4], s[8 * kq + 5]);
    pa[kq][3] = f2_to_f16x2(s[8 * kq + 6], s[8 * kq + 7]);
  }
}

// One verify tile with wgmma (VM 3). NK = keys in the tile (64 past, 16 new). kdesc0: K rows of this tile at the
// head's 64-byte offset; vdesc0: f16 V of this head. s[] layout per warp = mma.sync m16n8 accumulators per n-tile.
"""
_DD30 = ''.join((
    r"""template <int NK, bool WAIT_PV>
DEVI void wg_tile(const unsigned long long kdesc0, const unsigned long long vdesc0, const unsigned (&qa)[2][4],
                  float (&o)[32], float& m0r, float& m1r, float& l0r, float& l1r, const bool interior,
                  const bool is_new, const int pos0, const int hi, const int wlo, const int jr0, const int jr1,
                  const int c, const float sl2) {
  constexpr float RESCALE_T = 8.0f;
  constexpr int NT = NK / 8;
  float s[NK / 2];
  wg_fence();
  if constexpr (NK == 64) {
    wg_qk64_first(s, qa[0], kdesc0);
    wg_qk64(s, qa[1], kdesc0 + 2, 1);       // +32 B along K inside the 128 B swizzle row
  } else {
    wg_qk16_first(s, qa[0], kdesc0);
    wg_qk16(s, qa[1], kdesc0 + 2, 1);
  }
  wg_commit();
  wg_wait0();
  if (!interior) {
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int kk = nt * 8 + c * 2 + e;
        bool w0, w1;
        if (is_new) {
          w0 = (kk < 8) && (kk <= jr0);
          w1 = (kk < 8) && (kk <= jr1);
        } else {
          const int pos = pos0 + kk;
          w0 = (pos < hi) && (pos >= wlo + jr0);
          w1 = (pos < hi) && (pos >= wlo + jr1);
        }
        if (!w0) s[4 * nt + e] = -INFINITY;
        if (!w1) s[4 * nt + 2 + e] = -INFINITY;
      }
    }
  }
  float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    mx0 = fmaxf(mx0, fmaxf(s[4 * nt], s[4 * nt + 1]));
    mx1 = fmaxf(mx1, fmaxf(s[4 * nt + 2], s[4 * nt + 3]));
  }
  mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
  mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
  mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
  mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
  mx0 *= sl2;
  mx1 *= sl2;
  const bool grow = (mx0 > m0r + RESCALE_T) || (mx1 > m1r + RESCALE_T);
  if (__any_sync(0xffffffffu, grow)) {
    const float n0 = fmaxf(m0r, mx0), n1 = fmaxf(m1r, mx1);
    const float a0 = fast_exp2(m0r - n0), a1 = fast_exp2(m1r - n1);
    m0r = n0;
    m1r = n1;
    l0r *= a0;
    l1r *= a1;
#pragma unroll
    for (int nd = 0; nd < 8; ++nd) {
      o[4 * nd] *= a0;
      o[4 * nd + 1] *= a0;
      o[4 * nd + 2] *= a1;
      o[4 * nd + 3] *= a1;
    }
  }
  const float nm0 = -m0r, nm1 = -m1r;
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      s[4 * nt + e] = fast_exp2(fmaf(s[4 * nt + e], sl2, nm0));
      s[4 * nt + 2 + e] = fast_exp2(fmaf(s[4 * nt + 2 + e], sl2, nm1));
      l0r += s[4 * nt + e];
      l1r += s[4 * nt + 2 + e];
    }
  }
  unsigned pa[NK / 16][4];
#pragma unroll
  for (int kq = 0; kq < NK / 16; ++kq) {
    pa[kq][0] = f2_to_f16x2(s[8 * kq + 0], s[8 * kq + 1]);
    pa[kq][1] = f2_to_f16x2(s[8 * kq + 2], s[8 * kq + 3]);
    pa[kq][2] = f2_to_f16x2(s[8 * kq + 4], s[8 * kq + 5]);
    pa[kq][3] = f2_to_f16x2(s[8 * kq + 6], s[8 * kq + 7]);
  }
  __syncthreads();   // the shared f16 V tile is complete
  wg_fence();
#pragma unroll
  for (int kq = 0; kq < NK / 16; ++kq) wg_pv(o, pa[kq], vdesc0 + (unsigned long long)(kq * 2048 >> 4));
  wg_commit();
  if constexpr (WAIT_PV) wg_wait0();   // else: the next tile's QK wait (wait_group 0) retires this PV
}

template <int L, int NSTAGE, int VM>
__global__ void __launch_bounds__(NTHR, 2) attn_fused(const AttnParams p) {
  // warp w: local kv head hh = w & 1, rest = w >> 1.  decode: key slice = rest (16 keys of each 64-key tile);
  // verify: m-tile = rest (16 rows = tokens 2*rest, 2*rest+1 x 8 q heads), all 64 keys.
  constexpr int KS = (L == 1) ? 4 : 1;          // key slices across warps
""",
    _DE15,
    r"""  unsigned char* qs = (VM >= 3) ? vh3 + (VM == 4 ? 2 : 1) * 2 * BN * 128 : smem + NSTAGE * STAGE;   // [2][HROWS][64] e4m3
  unsigned char* newst = qs + 2 * HROWS * 64;                  // [2][NEWROWS][KR] e4m3 (K rows, V rows)
  // VM 4: page indices travel through an smem ring by 4-byte cp.async, IDXL tiles ahead of their K/V issue, so no
  // register ever waits on a page-table load inside the loop (the register queue's WAW stall cost a DRAM trip/tile)
  constexpr bool IDXS = (L != 1) ? (VM >= 4) : (VM == 1);
  constexpr int IDXD = 8, IDXL = NSTAGE;
  int* idxr = reinterpret_cast<int*>(newst + 2 * NEWROWS * KR);    // [IDXD][BN]
""",
))
_DD31 = r"""  float* slab = p.ws + (size_t)blockIdx.x * gridDim.y * L * p.hq * HD;
  float* slab_l = p.wsl + (size_t)blockIdx.x * gridDim.y * L * p.hq;
  if (p.dbg & 128) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");


  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int g = lane >> 2;
  const int c = lane & 3;
  const int s = blockIdx.x;
  const int b = blockIdx.y;
  const int hg = blockIdx.z;
  const int h0 = hg * 2;
  const int hq = p.hq, hkv = p.hkv;
  const int qkv_w = (2 * hq + 2 * hkv) * HD;
  const int row_w = hkv * HD;
  const int page = 1 << p.page_shift;
  const bool last_split = false;

  // ---- 1. loads that need nothing: seq, raw queries, raw new k/v
"""
_DD32 = r"""
  // ---- 6. per-warp roles. QK uses a k-permutation shared by Q and K: mma k = 4c+i <-> dim 8c+i and
  // k = 16+4c+i <-> dim 8c+4+i (within each 32-dim block), so each thread's two k-chunks are one 64-bit load.
  const int hh = warp & 1;
  const int rest = warp >> 1;
  const float sl2 = p.scale_log2 * ksc;
  const int wlo = (p.window > 0) ? seq - (p.window - 1) : -0x3fffffff;
  const int vmat = lane >> 3, vr = lane & 7;
  constexpr float RESCALE_T = 8.0f;     // lazy rescaling: keep the reference max until a row grows by 2^8

  if constexpr (L == 1) {
    // ================= decode, swapped: S^T = K Q^T (16 keys x 8 queries), O^T = V^T P^T (64 dims x 8 queries)
    const int kbase = rest * KW;           // 16 keys of each 64-key tile
    unsigned qb[2][2];                     // B fragments of Q^T: query g, k-blocks of 32 dims
#pragma unroll
    for (int k2 = 0; k2 < 2; ++k2) lds64(smem_u32(qs + (hh * HROWS + g) * 64 + k2 * 32 + c * 8), qb[k2][0], qb[k2][1]);
    float o[4][4];                         // O^T m-tiles: (pairs 0-15 even, odd), (pairs 16-31 even, odd)
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
      for (int e = 0; e < 4; ++e) o[i][e] = 0.f;
    float mref0 = NEG_BIG, mref1 = NEG_BIG, l0 = 0.f, l1 = 0.f;   // queries 2c, 2c+1

"""
_DD33 = r"""      // claude-attn max-free softmax (attn-142): exact max only when a partial P sum leaves the f16 range
      float p0 = fast_exp2(sc[0] - mref0), p1 = fast_exp2(sc[1] - mref1);
      float p2 = fast_exp2(sc[2] - mref0), p3 = fast_exp2(sc[3] - mref1);
      if (__any_sync(0xffffffffu, !(p0 + p2 <= 32768.f) || !(p1 + p3 <= 32768.f))) {
        float mx0 = fmaxf(sc[0], sc[2]), mx1 = fmaxf(sc[1], sc[3]);
#pragma unroll
        for (int sh = 4; sh < 32; sh <<= 1) {
          mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, sh));
          mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, sh));
        }
        const float n0 = fmaxf(mref0, mx0), n1 = fmaxf(mref1, mx1);
        const float a0 = fast_exp2(mref0 - n0), a1 = fast_exp2(mref1 - n1);
        mref0 = n0;
        mref1 = n1;
        l0 *= a0;
        l1 *= a1;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          o[i][0] *= a0;
          o[i][1] *= a1;
          o[i][2] *= a0;
          o[i][3] *= a1;
        }
        p0 = fast_exp2(sc[0] - mref0);
        p1 = fast_exp2(sc[1] - mref1);
        p2 = fast_exp2(sc[2] - mref0);
        p3 = fast_exp2(sc[3] - mref1);
      }
      sc[0] = p0;
      sc[1] = p1;
      sc[2] = p2;
      sc[3] = p3;
      l0 += sc[0] + sc[2];
      l1 += sc[1] + sc[3];
      // P^T B fragment via movmatrix: (keys 0-7) and (keys 8-15) blocks
      const unsigned pb0 = movm_trans(f2_to_f16x2(sc[0], sc[1]));
      const unsigned pb1 = movm_trans(f2_to_f16x2(sc[2], sc[3]));
      const int vkey = kbase + (vmat >> 1) * 8 + vr;
#pragma unroll
      for (int jj = 0; jj < 2; ++jj) {
        unsigned rv[4];
        ldsm_x4_trans(rv, smem_u32(vst + vkey * KROW + hh * HD + jj * 32 + (vmat & 1) * 16));
        unsigned ae[4], ao[4];
#pragma unroll
        for (int m = 0; m < 4; ++m) {
"""
_DD34 = r"""      float* dst = slab + wrow * HD + d4 * 4;
      dst[0] = a0;
      dst[1] = a1;
      dst[2] = a2;
      dst[3] = a3;
      if (d4 == 0) slab_l[wrow] = lsum;
    }
  } else if constexpr (VM == 0) {
    // ================= verify: warp = (head hh, m-tile rest): rows 16*rest.. = tokens 2rest, 2rest+1 x 8 heads
    const int mt = rest;
    unsigned qa[2][4];
#pragma unroll
    for (int k2 = 0; k2 < 2; ++k2) {
      const unsigned base = smem_u32(qs + (hh * HROWS + mt * 16) * 64 + k2 * 32 + c * 8);
      lds64(base + g * 64, qa[k2][0], qa[k2][2]);
      lds64(base + (g + 8) * 64, qa[k2][1], qa[k2][3]);
    }
    const int jr0 = 2 * mt, jr1 = 2 * mt + 1;
    float o[8][4];
#pragma unroll
    for (int nd = 0; nd < 8; ++nd)
#pragma unroll
      for (int e = 0; e < 4; ++e) o[nd][e] = 0.f;
    float m0r = NEG_BIG, m1r = NEG_BIG, l0r = 0.f, l1r = 0.f;

    for (int t = 0; t < n_tiles; ++t) {
      cp_wait<NSTAGE - 2>();
      __syncthreads();
      if constexpr (IDXS) {
        const int tn = t + NSTAGE - 1;
        const int ra = ridx(tn, kl), rb = ridx(tn, kl + 32);
        idx_issue(tn + IDXL);
        issue(tn, ra, rb);
      } else {
        const int ra = q0[0], rb = q1[0];
#pragma unroll
        for (int i = 0; i < QD - 1; ++i) {
          q0[i] = q0[i + 1];
          q1[i] = q1[i + 1];
        }
        q0[QD - 1] = row_of(t + NSTAGE - 1 + QD, kl);
        q1[QD - 1] = row_of(t + NSTAGE - 1 + QD, kl + 32);
        issue(t + NSTAGE - 1, ra, rb);
      }
      const bool is_new = (t >= nt_past);
"""
_DD35 = r"""        slab[wr0 * HD + dim] = o[nd][e] * f0 * vsc;
        slab[wr1 * HD + dim] = o[nd][2 + e] * f1 * vsc;
      }
    }
    if (c == 0) {
      slab_l[wr0] = l0 * f0;
      slab_l[wr1] = l1 * f1;
    }
  } else if constexpr (VM < 3) {
    // ================= verify v9: warp = (head hh, m-tile mt) as above; the V tile is converted to f16 ONCE per tile
    // into vh (shared by the 4 m-tile warps of each head), PV reads it with ldmatrix.trans.
    const int mt = rest;
    unsigned qa[2][4];
#pragma unroll
    for (int k2 = 0; k2 < 2; ++k2) {
      const unsigned base = smem_u32(qs + (hh * HROWS + mt * 16) * 64 + k2 * 32 + c * 8);
      lds64(base + g * 64, qa[k2][0], qa[k2][2]);
      lds64(base + (g + 8) * 64, qa[k2][1], qa[k2][3]);
    }
    const int jr0 = 2 * mt, jr1 = 2 * mt + 1;
    float o[8][4];
#pragma unroll
    for (int nd = 0; nd < 8; ++nd)
#pragma unroll
      for (int e = 0; e < 4; ++e) o[nd][e] = 0.f;
    float m0r = NEG_BIG, m1r = NEG_BIG, l0r = 0.f, l1r = 0.f;
    unsigned char* vh = newst + 2 * NEWROWS * KROW;   // f16 V [BN keys][VROW]: head 0 dims | head 1 dims
    const unsigned vaddr = smem_u32(vh) + ((vmat & 1) * 8 + vr) * VROW + hh * 128 + (vmat >> 1) * 16;

    for (int t = 0; t < n_tiles; ++t) {
      cp_wait<NSTAGE - 2>();
      __syncthreads();
      if constexpr (IDXS) {
        const int tn = t + NSTAGE - 1;
        const int ra = ridx(tn, kl), rb = ridx(tn, kl + 32);
        idx_issue(tn + IDXL);
        issue(tn, ra, rb);
      } else {
        const int ra = q0[0], rb = q1[0];
#pragma unroll
        for (int i = 0; i < QD - 1; ++i) {
          q0[i] = q0[i + 1];
          q1[i] = q1[i + 1];
        }
        q0[QD - 1] = row_of(t + NSTAGE - 1 + QD, kl);
        q1[QD - 1] = row_of(t + NSTAGE - 1 + QD, kl + 32);
        issue(t + NSTAGE - 1, ra, rb);
      }
      const bool is_new = (t >= nt_past);
"""
_DD36 = r"""      *reinterpret_cast<float2*>(slab + wr0 * HD + dim) = make_float2(o[nd][0] * f0, o[nd][1] * f0);
      *reinterpret_cast<float2*>(slab + wr1 * HD + dim) = make_float2(o[nd][2] * f1, o[nd][3] * f1);
    }
    if (c == 0) {
      slab_l[wr0] = l0 * e0;
      slab_l[wr1] = l1 * e1;
    }
  } else {
    // ================= verify VM 3 (wgmma): warpgroup wg = kv head, warp w4 of it = rows 16 w4.. (tokens 2w4, 2w4+1)
    const int wg = warp >> 2;
    const int w4 = warp & 3;
    unsigned qa[2][4];                 // e4m3 A fragments, natural dim order (K is read by wgmma unpermuted)
    if constexpr (VM != 4) {
#pragma unroll
      for (int k2 = 0; k2 < 2; ++k2) {
        const unsigned base = smem_u32(qs + (wg * HROWS + w4 * 16) * 64 + k2 * 32 + c * 4);
        qa[k2][0] = lds32(base + g * 64);
        qa[k2][1] = lds32(base + (g + 8) * 64);
        qa[k2][2] = lds32(base + g * 64 + 16);
        qa[k2][3] = lds32(base + (g + 8) * 64 + 16);
      }
    }
    const unsigned long long qdesc0 = wg_desc(smem_u32(qs) + wg * HD);   // VM 4: Q rows as K rows
    const int jr0 = 2 * w4, jr1 = 2 * w4 + 1;
    float o[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) o[i] = 0.f;
    float m0r = NEG_BIG, m1r = NEG_BIG, l0r = 0.f, l1r = 0.f;
    constexpr bool DB = (VM == 4);     // double-buffered f16 V; PV(t-1) issued with QK(t), 1 CTA barrier per tile
    unsigned pp[4][4];                 // VM 4: P of the previous tile (f16 A fragments), pk of its k16 chunks
    int pk = 0;
    unsigned long long vprev = 0;

"""
_DD37 = r"""      *reinterpret_cast<float2*>(slab + wr0 * HD + dim) = make_float2(o[4 * nd] * f0, o[4 * nd + 1] * f0);
      *reinterpret_cast<float2*>(slab + wr1 * HD + dim) = make_float2(o[4 * nd + 2] * f1, o[4 * nd + 3] * f1);
    }
    if (c == 0) {
      slab_l[wr0] = l0 * e0;
      slab_l[wr1] = l1 * e1;
    }
  }
}
template <int L, int NSTAGE, int VM>
constexpr int attn_smem_bytes() {
"""
_DD38 = r"""DEVI void wg_pv_first(float* d, const unsigned* a, unsigned long long desc) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, 0, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
      "{%32, %33, %34, %35}, %36, p, 1, 1, 1;\n}\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]),
        "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]),
        "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]),
        "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}

"""
_DD39 = r"""  torch::Tensor ksc,torch::Tensor vsc,torch::Tensor co,torch::Tensor si,torch::Tensor ws,torch::Tensor wsl,
  int64_t hq,int64_t hkv,int64_t ps,int64_t window,double sl2,int64_t tn,bool pdl) {
  AttnParams p={};p.qkv=(const unsigned short*)qkv.data_ptr();p.kc=(unsigned char*)kc.data_ptr();p.vc=(unsigned char*)vc.data_ptr();
  p.pt=pt.data_ptr<int>();p.seq=seq.data_ptr<int>();p.ksc=ksc.data_ptr<float>();p.vsc=vsc.data_ptr<float>();
  p.cos_t=co.data_ptr<float>();p.sin_t=si.data_ptr<float>();p.ws=ws.data_ptr<float>();p.wsl=wsl.data_ptr<float>();
  p.hq=hq;p.hkv=hkv;p.page_shift=ps;p.window=window;p.scale_log2=sl2;p.pt_stride=pt.stride(0);p.tmax=co.size(0);
"""
_DD40 = ''.join((
    r"""
DEVI uint4 ldg_nc_v4(const void* ptr) {
  uint4 r;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(ptr));
  return r;
}
DEVI float ldg_nc_f32(const float* ptr) {
  float r;
  asm volatile("ld.global.nc.f32 %0, [%1];" : "=f"(r) : "l"(ptr));
  return r;
}
DEVI unsigned smem_u32(const void* p) { return (unsigned)__cvta_generic_to_shared(p); }

DEVI void cp_async4(unsigned dst, const void* src, bool valid) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" :: "r"(dst), "l"(src), "r"(valid ? 4 : 0));
}
DEVI void cp_async16(unsigned dst, const void* src, bool valid) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(valid ? 16 : 0));
}
DEVI void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> DEVI void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N)); }

DEVI float bf16_to_f(unsigned short v) { return __uint_as_float(((unsigned)v) << 16); }

""",
    _DE0,
    r"""
DEVI void mma_e4m3(float* d, const unsigned* a, unsigned b0, unsigned b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
DEVI void mma_f16(float* d, const unsigned* a, unsigned b0, unsigned b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
""",
    _DE1,
    r"""DEVI void lds64(unsigned addr, unsigned& a, unsigned& b) {
  asm volatile("ld.shared.v2.b32 {%0, %1}, [%2];\n" : "=r"(a), "=r"(b) : "r"(addr));
}
DEVI unsigned movm_trans(unsigned a) {
  unsigned r;
  asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;\n" : "=r"(r) : "r"(a));
  return r;
}
DEVI unsigned lds32(unsigned addr) {
  unsigned v;
  asm volatile("ld.shared.b32 %0, [%1];\n" : "=r"(v) : "r"(addr));
  return v;
}

DEVI void mbar_init(unsigned addr, unsigned count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(addr), "r"(count));
}
DEVI void mbar_wait(unsigned addr, unsigned parity) {
  asm volatile(
      "{\n"
      ".reg .pred P1;\n"
      "LAB_WAIT:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
      "@P1 bra DONE;\n"
      "bra LAB_WAIT;\n"
      "DONE:\n"
      "}\n" :: "r"(addr), "r"(parity));
}
DEVI void mbar_arrive(unsigned addr) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(addr));
}
DEVI void cp_async_mbar_arrive(unsigned addr) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" :: "r"(addr));
}
DEVI void cp_async_wait_all() { asm volatile("cp.async.wait_all;\n" ::); }
DEVI void consumer_sync() { asm volatile("bar.sync 1, 256;\n" ::); }

// 4 e4m3 (one word) -> 2 f16x2, exact (conversion pipe)
DEVI void cvt_v4(unsigned w, unsigned& lo, unsigned& hi) {
  asm("{\n.reg .b16 a, b;\nmov.b32 {a, b}, %2;\ncvt.rn.f16x2.e4m3x2 %0, a;\ncvt.rn.f16x2.e4m3x2 %1, b;\n}\n"
      : "=r"(lo), "=r"(hi) : "r"(w));
}
// x = b0 | b1 << 16 (e4m3 bytes) -> f16x2 bits of value * 2^-8, exact (integer pipe): s eeee mmm -> s 0eeee mmm0000000
DEVI unsigned e4m3p_f16s8(unsigned x) { return (x + (x & 0x00800080u)) << 7; }
DEVI void int_v4(unsigned w, unsigned& lo, unsigned& hi) {
  lo = e4m3p_f16s8(prmt(w, 0x4140u));
  hi = e4m3p_f16s8(prmt(w, 0x4342u));
}

// One verify tile (v9) for warp (head, m-tile): S = Q K^T (e4m3 mma, K from the fp8 ring), online softmax with lazy
// rescale, then (after the CTA barrier that completes the shared f16 V tile) O += P V via ldmatrix.trans.
// NTL = 8-key n-tiles in this tile (8 for 64 past keys, 2 for the block's new keys).
template <int NTL>
DEVI void verify_tile(const unsigned kaddr, const unsigned vaddr, const unsigned (&qa)[2][4], float (&o)[8][4],
                      float& m0r, float& m1r, float& l0r, float& l1r, const bool interior, const bool is_new,
                      const int pos0, const int hi, const int wlo, const int jr0, const int jr1, const int c,
                      const float sl2) {
  constexpr float RESCALE_T = 8.0f;
  float sc[NTL][4];
#pragma unroll
  for (int nt = 0; nt < NTL; ++nt) {
#pragma unroll
    for (int e = 0; e < 4; ++e) sc[nt][e] = 0.f;
#pragma unroll
    for (int k2 = 0; k2 < 2; ++k2) {
      unsigned b0, b1;
      lds64(kaddr + nt * 8 * KROW + k2 * 32, b0, b1);
      mma_e4m3(sc[nt], qa[k2], b0, b1);
    }
  }
  if (!interior) {
#pragma unroll
    for (int nt = 0; nt < NTL; ++nt) {
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int kk = nt * 8 + c * 2 + e;
        bool w0, w1;
        if (is_new) {
          w0 = (kk < 8) && (kk <= jr0);
          w1 = (kk < 8) && (kk <= jr1);
        } else {
          const int pos = pos0 + kk;
""",
))
_DD41 = r"""#pragma unroll
    for (int i = 0; i < QIT; ++i) {
      const int it = (tid + i * NTHR + ((int)blockIdx.x * 72)) & (QIT * NTHR - 1);   // chain: rotated q order
      const int r = (it >> 3) % HROWS, pp = it & 7;
      const int pos = min(seq + (r >> 3), p.tmax - 1);
      qcos[i] = __ldg(reinterpret_cast<const float4*>(p.cos_t + (size_t)pos * 32 + pp * 4));
      qsin[i] = __ldg(reinterpret_cast<const float4*>(p.sin_t + (size_t)pos * 32 + pp * 4));
    }
    const int pos = min(seq + nj, p.tmax - 1);
    kcos = __ldg(reinterpret_cast<const float4*>(p.cos_t + (size_t)pos * 32 + npp * 4));
    ksin = __ldg(reinterpret_cast<const float4*>(p.sin_t + (size_t)pos * 32 + npp * 4));
  }

  // ---- 3. start the ring (all threads: 4 x 16 B per tile)
  auto issue = [&](int t, int ra, int rb) {
    if (t < nt_past) {
"""
_DD42 = r"""    float inv_ksc, inv_vsc;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(inv_ksc) : "f"(ksc));
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(inv_vsc) : "f"(vsc));
    inv_ksc = fmaf(inv_ksc, fmaf(-ksc, inv_ksc, 1.0f), inv_ksc);
    inv_vsc = fmaf(inv_vsc, fmaf(-vsc, inv_vsc, 1.0f), inv_vsc);
#pragma unroll
    for (int k = 0; k < 8; ++k) {    // the reference quantizes x / scale
      x[k] *= inv_ksc;
      v[k] *= inv_vsc;
    }
    kn0 = f2_to_e4m3x2(x[0], x[1]) | ((unsigned)f2_to_e4m3x2(x[2], x[3]) << 16);
    kn1 = f2_to_e4m3x2(x[4], x[5]) | ((unsigned)f2_to_e4m3x2(x[6], x[7]) << 16);
    vn0 = f2_to_e4m3x2(v[0], v[1]) | ((unsigned)f2_to_e4m3x2(v[2], v[3]) << 16);
    vn1 = f2_to_e4m3x2(v[4], v[5]) | ((unsigned)f2_to_e4m3x2(v[6], v[7]) << 16);
    if (own_new) {
      const long long rowc = p.loc[b * L + nj];
      const size_t off = (size_t)rowc * row_w + (h0 + nhh) * HD + npp * 8;
      *reinterpret_cast<uint2*>(p.kc + off) = make_uint2(kn0, kn1);
      *reinterpret_cast<uint2*>(p.vc + off) = make_uint2(vn0, vn1);
    }
  }
  if constexpr (VM == 4) fence_async_smem();   // q tile -> async proxy (wgmma A operand)
  __syncthreads();
  if (own_new) {
    const int ob = nhh * HD + npp * 8;                       // byte offset in the 128 B row
    const int kob = (VM >= 3) ? ((((ob >> 4) ^ (nj & 7)) << 4) | (ob & 15)) : ob;
    *reinterpret_cast<uint2*>(newst + nj * KR + kob) = make_uint2(kn0, kn1);
"""
_DD43 = r"""  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg,attn_fused<L,NS,VM>,prm));
}

void attn_run(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq,
              torch::Tensor loc, torch::Tensor ksc, torch::Tensor vsc, torch::Tensor cos_t, torch::Tensor sin_t,
              torch::Tensor out, torch::Tensor ws, torch::Tensor wsl, torch::Tensor cnt, int64_t L, int64_t n_split,
              int64_t hq, int64_t hkv, int64_t page_shift, int64_t window, int64_t rope, double scale_log2,
              int64_t nstage, int64_t dbg, int64_t vm) {
  AttnParams prm;
  prm.qkv = reinterpret_cast<const unsigned short*>(qkv.data_ptr());
  prm.kc = reinterpret_cast<unsigned char*>(kc.data_ptr());
  prm.vc = reinterpret_cast<unsigned char*>(vc.data_ptr());
  prm.pt = pt.data_ptr<int>();
  prm.seq = seq.data_ptr<int>();
  prm.loc = reinterpret_cast<const long long*>(loc.data_ptr<int64_t>());
  prm.ksc = ksc.data_ptr<float>();
  prm.vsc = vsc.data_ptr<float>();
  prm.cos_t = cos_t.data_ptr<float>();
  prm.sin_t = sin_t.data_ptr<float>();
  prm.out = reinterpret_cast<unsigned short*>(out.data_ptr());
  prm.ws = ws.data_ptr<float>();
  prm.wsl = wsl.data_ptr<float>();
  prm.cnt = reinterpret_cast<unsigned*>(cnt.data_ptr<int>());
  prm.pt_stride = (int)pt.stride(0);
  prm.n_split = (int)n_split;
  prm.hq = (int)hq;
  prm.hkv = (int)hkv;
  prm.page_shift = (int)page_shift;
  prm.window = (int)window;
  prm.rope = (int)rope;
  prm.tmax = (int)cos_t.size(0);
  prm.scale_log2 = (float)scale_log2;
  prm.dbg = (int)dbg;
"""
_DD44 = r"""    const float nm0 = -m0r, nm1 = -m1r;
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        p[4 * nt + e] = fast_exp2(fmaf(s[4 * nt + e], sl2, nm0));
        p[4 * nt + 2 + e] = fast_exp2(fmaf(s[4 * nt + 2 + e], sl2, nm1));
        t0 += p[4 * nt + e];
        t1 += p[4 * nt + 2 + e];
      }
    }
#pragma unroll
    for (int kq = 0; kq < NK / 16; ++kq) {
      pa[kq][0] = f2_to_f16x2(p[8 * kq + 0], p[8 * kq + 1]);
      pa[kq][1] = f2_to_f16x2(p[8 * kq + 2], p[8 * kq + 3]);
      pa[kq][2] = f2_to_f16x2(p[8 * kq + 4], p[8 * kq + 5]);
      pa[kq][3] = f2_to_f16x2(p[8 * kq + 6], p[8 * kq + 7]);
    }
"""
_DD45 = r"""      const float cv[4] = {kcos.x, kcos.y, kcos.z, kcos.w};
      const float sv[4] = {ksin.x, ksin.y, ksin.z, ksin.w};
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float e = x[2 * k], o = x[2 * k + 1];
        x[2 * k] = e * cv[k] - o * sv[k];
        x[2 * k + 1] = e * sv[k] + o * cv[k];
      }
    }
"""
_DD46 = ''.join((
    r"""constexpr int BN = 32;
constexpr int NTHR = 128;
constexpr int KROW = 144;                  // smem bytes per fp8 key row (both heads 128 B + 16 pad)
constexpr int VROW = 272;                  // smem bytes per f16 V row (2 heads * 64 * 2 B + 16 pad)
constexpr int STAGE = BN * KROW * 2;       // K rows then V rows
constexpr float NEG_BIG = -1.0e30f;

DEVI unsigned smem_u32(const void* p) { return (unsigned)__cvta_generic_to_shared(p); }

DEVI void cp_async4(unsigned dst, const void* src, bool valid) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" :: "r"(dst), "l"(src), "r"(valid ? 4 : 0));
}
DEVI void cp_async16(unsigned dst, const void* src, bool valid) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(valid ? 16 : 0));
}
DEVI void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> DEVI void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N)); }

DEVI float bf16_to_f(unsigned short v) { return __uint_as_float(((unsigned)v) << 16); }

""",
    _DE0,
    r"""
DEVI void mma_e4m3(float* d, const unsigned* a, unsigned b0, unsigned b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
DEVI void mma_f16(float* d, const unsigned* a, unsigned b0, unsigned b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
""",
    _DE1,
    r"""DEVI void lds64(unsigned addr, unsigned& a, unsigned& b) {
  asm volatile("ld.shared.v2.b32 {%0, %1}, [%2];\n" : "=r"(a), "=r"(b) : "r"(addr));
}
DEVI unsigned movm_trans(unsigned a) {
  unsigned r;
  asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;\n" : "=r"(r) : "r"(a));
  return r;
}
DEVI unsigned lds32(unsigned addr) {
  unsigned v;
  asm volatile("ld.shared.b32 %0, [%1];\n" : "=r"(v) : "r"(addr));
  return v;
}

DEVI void mbar_init(unsigned addr, unsigned count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(addr), "r"(count));
}
DEVI void mbar_wait(unsigned addr, unsigned parity) {
  asm volatile(
      "{\n"
      ".reg .pred P1;\n"
      "LAB_WAIT:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
      "@P1 bra DONE;\n"
      "bra LAB_WAIT;\n"
      "DONE:\n"
      "}\n" :: "r"(addr), "r"(parity));
}
DEVI void mbar_arrive(unsigned addr) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(addr));
}
DEVI void cp_async_mbar_arrive(unsigned addr) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" :: "r"(addr));
}
DEVI void cp_async_wait_all() { asm volatile("cp.async.wait_all;\n" ::); }
DEVI void consumer_sync() { asm volatile("bar.sync 1, 256;\n" ::); }

// 4 e4m3 (one word) -> 2 f16x2, exact (conversion pipe)
DEVI void cvt_v4(unsigned w, unsigned& lo, unsigned& hi) {
  asm("{\n.reg .b16 a, b;\nmov.b32 {a, b}, %2;\ncvt.rn.f16x2.e4m3x2 %0, a;\ncvt.rn.f16x2.e4m3x2 %1, b;\n}\n"
      : "=r"(lo), "=r"(hi) : "r"(w));
}
// x = b0 | b1 << 16 (e4m3 bytes) -> f16x2 bits of value * 2^-8, exact (integer pipe): s eeee mmm -> s 0eeee mmm0000000
DEVI unsigned e4m3p_f16s8(unsigned x) { return (x + (x & 0x00800080u)) << 7; }
DEVI void int_v4(unsigned w, unsigned& lo, unsigned& hi) {
  lo = e4m3p_f16s8(prmt(w, 0x4140u));
  hi = e4m3p_f16s8(prmt(w, 0x4342u));
}

""",
    _DE6,
    'template <int L, int NSTAGE, int VM, bool VLOOK = false, bool FAST_PRO = false>\n__global__ void __launch_bounds__(NTHR, 2) attn_fused(const AttnParams p) {\n  // warp w: local kv head hh = w & 1, rest = w >> 1.  decode: key slice = rest (16 keys of each 64-key tile);\n  // verify: m-tile = rest (16 rows = tokens 2*rest, 2*rest+1 x 8 q heads), all 64 keys.\n  constexpr int KS = (L == 1) ? NTHR / 64 : 1;          // key slices across warps\n',
    _DE15,
    "  unsigned char* qs = (VM >= 3) ? vh3 + ((VM == 4 || VM == 6) ? 2 : 1) * 2 * BN * 128 : smem + NSTAGE * STAGE;   // [2][HROWS][64] e4m3\n  unsigned char* newst = qs + 2 * HROWS * 64;                  // [2][NEWROWS][KR] e4m3 (K rows, V rows)\n  // VM 4: page indices travel through an smem ring by 4-byte cp.async, IDXL tiles ahead of their K/V issue, so no\n  // register ever waits on a page-table load inside the loop (the register queue's WAW stall cost a DRAM trip/tile)\n",
))
_DD47 = r"""  const int seq = __shfl_sync(0xffffffffu, __ldg(p.seq + b), 0);
  uint4 qraw[QIT];
#pragma unroll
  for (int i = 0; i < QIT; ++i) {
    const int it = tid + i * NTHR;
    const int prow = it >> 3, pp = it & 7;
    const int hh = prow / HROWS, r = prow % HROWS;
    const int j = r >> 3, gq = r & 7;
    qraw[i] = make_uint4(0u, 0u, 0u, 0u);
    if (it < 2 * HROWS * 8 && r < L * 8)
      qraw[i] = __ldg(reinterpret_cast<const uint4*>(p.qkv + (size_t)(b * L + j) * qkv_w + ((h0 + hh) * 8 + gq) * HD + pp * 8));
  }
  const bool own_new = last_split && tid < 16 * L;
  const int nrow = tid >> 3, nj = nrow >> 1, nhh = nrow & 1, npp = tid & 7;
  uint4 kraw = make_uint4(0u, 0u, 0u, 0u), vraw = kraw;
  if (own_new) {
    const size_t base = (size_t)(b * L + nj) * qkv_w;
    kraw = __ldg(reinterpret_cast<const uint4*>(p.qkv + base + (hq + h0 + nhh) * HD + npp * 8));
    vraw = __ldg(reinterpret_cast<const uint4*>(p.qkv + base + (hq + hkv + h0 + nhh) * HD + npp * 8));
  }
  const float ksc = __ldg(p.ksc);
  const float vsc = __ldg(p.vsc);
  const int* ptb = p.pt + (size_t)b * p.pt_stride;

  // ---- 2. this CTA's past keys and the first page indices
  const int lo_all = p.window > 0 ? max(seq - (p.window - 1), 0) : 0;
  const int n_past = seq - lo_all;
  const int past_splits = p.n_split;
  const int per = ((n_past + past_splits - 1) / past_splits + BN - 1) / BN * BN;
  const int lo = lo_all + s * per;
  const int hi = min(lo + per, seq);
  const int nt_past = hi > lo ? (hi - lo + BN - 1) / BN : 0;
  const int n_tiles = nt_past + (last_split ? 1 : 0);
  const int kl = tid >> 3;
  const int part = tid & 7;
  auto row_of = [&](int t, int k) -> int {
    const int pos = lo + t * BN + k;
    if (t >= nt_past || pos >= hi) return -1;
    const int pg = __ldg(ptb + (pos >> p.page_shift));
    return pg * page + (pos & (page - 1));
  };
  int r0[NSTAGE - 1], r1[NSTAGE - 1], q0[QD], q1[QD];
"""
_DD48 = ''.join((
    r"""      r1[t] = row_of(t, kl + BN / 2);
    }
#pragma unroll
    for (int i = 0; i < QD; ++i) {
      q0[i] = row_of(NSTAGE - 1 + i, kl);
      q1[i] = row_of(NSTAGE - 1 + i, kl + BN / 2);
    }
  }
  auto idx_issue = [&](int t) {     // page indices of tile t -> idxr[t % IDXD] (threads 0..BN-1, one key each)
    if (tid < BN) {
      const int pos = lo + t * BN + tid;
      const bool v = (t < nt_past) && (pos < hi);
      cp_async4(smem_u32(idxr + (t & (IDXD - 1)) * BN + tid), ptb + (v ? (pos >> p.page_shift) : 0), v);
    }
  };
  auto ridx = [&](int t, int k) -> int {   // flat row of key k of tile t from the index ring (-1 = none)
    const int raw = idxr[(t & (IDXD - 1)) * BN + k];
    const int pos = lo + t * BN + k;
    return (t < nt_past && pos < hi) ? (raw * page + (pos & (page - 1))) : -1;
""",
    _DE7,
    r"""  const size_t kv_off = (size_t)h0 * HD + part * 16;
  const unsigned char* kc_base = p.kc + kv_off;
  const unsigned char* vc_base = p.vc + kv_off;
  auto issue = [&](int t, int ra, int rb, unsigned stg_off) {
    if (t < nt_past) {
      const unsigned dk0 = smem_u32(ring) + stg_off;
      const unsigned dv = dk0 + BN * KR + part * 16;
      const size_t oa = (size_t)(ra >= 0 ? ra : 0) * row_w;
      const size_t ob = (size_t)(rb >= 0 ? rb : 0) * row_w;
      const int ch0 = (VM >= 3) ? (part ^ (kl & 7)) : part;    // (kl + BN / 2) & 7 == kl & 7
      cp_async16(dk0 + kl * KR + ch0 * 16, kc_base + oa, ra >= 0);
      cp_async16(dk0 + (kl + BN / 2) * KR + ch0 * 16, kc_base + ob, rb >= 0);
      cp_async16(dv + kl * KR, vc_base + oa, ra >= 0);
      cp_async16(dv + (kl + BN / 2) * KR, vc_base + ob, rb >= 0);
""",
    _DE8,
    r"""      cp_async4(smem_u32(idx6 + (t & (IDXD - 1)) * BN + i6), ptb + (v ? (pos >> p.page_shift) : 0), v);
    }
  };
  auto issue6 = [&](int t) {
    if (t < nt_past) {
      const unsigned dk0 = smem_u32(ring + (t % NSTAGE) * STG);
      const size_t off = (size_t)h0 * HD + part6 * 16;
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        const int rr = r6 + 32 * u;
        const int pos = lo + t * BN + rr;
        const bool v = pos < hi;
        const int row = v ? idx6[(t & (IDXD - 1)) * BN + rr] * page + (pos & (page - 1)) : 0;
        cp_async16(dk0 + rr * 128 + ((part6 ^ (rr & 7)) << 4), p.kc + (size_t)row * row_w + off, v);
        cp_async16(dk0 + BN * 128 + rr * 128 + part6 * 16, p.vc + (size_t)row * row_w + off, v);
      }
    }
  };
  if constexpr (VM == 6) {
    for (int t = 0; t < NSTAGE - 1 + IDXL; ++t) idx6_issue(t);
    cp_commit();
    cp_async_wait_all();
    wg_bar(1 + wg6);
#pragma unroll
    for (int t = 0; t < NSTAGE - 1; ++t) {
      issue6(t);
      cp_commit();
    }
  } else if constexpr (IDXS) {
    for (int t = 0; t < NSTAGE - 1 + IDXL; ++t) idx_issue(t);
    cp_commit();
    cp_async_wait_all();
    __syncthreads();
#pragma unroll
    for (int t = 0; t < NSTAGE - 1; ++t) issue(t, ridx(t, kl), ridx(t, kl + BN / 2), t * STAGE);
  } else {
#pragma unroll
    for (int t = 0; t < NSTAGE - 1; ++t) issue(t, r0[t], r1[t], t * STAGE);
  }
  if (last_split) {   // zero the new-token tile (rows >= L must not hold NaN patterns)
    uint4* z4 = reinterpret_cast<uint4*>(newst);
    for (int i = tid; i < 2 * NEWROWS * KR / 16; i += NTHR) z4[i] = make_uint4(0u, 0u, 0u, 0u);
  }

  // ---- 4. queries: RMS-norm (+ RoPE), E4M3, into qs[hh][r][64]; rows r = j * 8 + gq
#pragma unroll
  for (int i = 0; i < QIT; ++i) {
    const int it = tid + i * NTHR;
    const int prow = it >> 3, pp = it & 7;
    const int hh = prow / HROWS, r = prow % HROWS;
    float x[8];
    const unsigned w4[4] = {qraw[i].x, qraw[i].y, qraw[i].z, qraw[i].w};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      x[2 * k] = __uint_as_float(w4[k] << 16);
      x[2 * k + 1] = __uint_as_float(w4[k] & 0xffff0000u);
    }
    float ss = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) ss += x[k] * x[k];
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    float rn = rsqrtf(ss * (1.0f / HD) + 1e-5f);
    if (0) rn = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) x[k] *= rn;
    if (p.rope) {
      const float cv[4] = {qcos[i].x, qcos[i].y, qcos[i].z, qcos[i].w};
      const float sv[4] = {qsin[i].x, qsin[i].y, qsin[i].z, qsin[i].w};
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float e = x[2 * k], o = x[2 * k + 1];
        x[2 * k] = e * cv[k] - o * sv[k];
        x[2 * k + 1] = e * sv[k] + o * cv[k];
      }
    }
    const unsigned q01 = f2_to_e4m3x2(x[0], x[1]), q23 = f2_to_e4m3x2(x[2], x[3]);
    const unsigned q45 = f2_to_e4m3x2(x[4], x[5]), q67 = f2_to_e4m3x2(x[6], x[7]);
    if (it < 2 * HROWS * 8) {
      if constexpr (VM == 4) {   // [64 rows][128 B = head 0 | head 1], 128B swizzle (as K): A operand from smem
        const int ob = hh * HD + pp * 8;
        *reinterpret_cast<uint2*>(qs + r * 128 + ((((ob >> 4) ^ (r & 7)) << 4) | (ob & 15))) =
            make_uint2(q01 | (q23 << 16), q45 | (q67 << 16));
      } else {
        *reinterpret_cast<uint2*>(qs + (hh * HROWS + r) * 64 + pp * 8) = make_uint2(q01 | (q23 << 16), q45 | (q67 << 16));
      }
    }
  }

  // ---- 5. new keys/values (last split): norm (+ RoPE), FP8 as stored, to the cache and registers
  unsigned kn0 = 0, kn1 = 0, vn0 = 0, vn1 = 0;
  if (last_split && warp < (16 * L + 31) / 32 && !(p.dbg & 8)) {
    float x[8], v[8];
    const unsigned w4[4] = {kraw.x, kraw.y, kraw.z, kraw.w};
    const unsigned v4[4] = {vraw.x, vraw.y, vraw.z, vraw.w};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      x[2 * k] = __uint_as_float(w4[k] << 16);
      x[2 * k + 1] = __uint_as_float(w4[k] & 0xffff0000u);
      v[2 * k] = __uint_as_float(v4[k] << 16);
      v[2 * k + 1] = __uint_as_float(v4[k] & 0xffff0000u);
    }
    float ss = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) ss += x[k] * x[k];
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    const float rn = rsqrtf(ss * (1.0f / HD) + 1e-5f);
#pragma unroll
    for (int k = 0; k < 8; ++k) x[k] *= rn;
    if (p.rope) {
      const float cv[4] = {kcos.x, kcos.y, kcos.z, kcos.w};
      const float sv[4] = {ksin.x, ksin.y, ksin.z, ksin.w};
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float e = x[2 * k], o = x[2 * k + 1];
        x[2 * k] = e * cv[k] - o * sv[k];
        x[2 * k + 1] = e * sv[k] + o * cv[k];
      }
    }
    if constexpr (FAST_PRO) {
      float inv_ksc, inv_vsc;
      asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(inv_ksc) : "f"(ksc));
      asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(inv_vsc) : "f"(vsc));
      inv_ksc = fmaf(inv_ksc, fmaf(-ksc, inv_ksc, 1.0f), inv_ksc);
      inv_vsc = fmaf(inv_vsc, fmaf(-vsc, inv_vsc, 1.0f), inv_vsc);
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        x[k] *= inv_ksc;
        v[k] *= inv_vsc;
      }
    } else {
#pragma unroll
      for (int k = 0; k < 8; ++k) {    // the reference quantizes x / scale
        x[k] = __fdiv_rn(x[k], ksc);
        v[k] = __fdiv_rn(v[k], vsc);
      }
    }
    kn0 = f2_to_e4m3x2(x[0], x[1]) | ((unsigned)f2_to_e4m3x2(x[2], x[3]) << 16);
    kn1 = f2_to_e4m3x2(x[4], x[5]) | ((unsigned)f2_to_e4m3x2(x[6], x[7]) << 16);
    vn0 = f2_to_e4m3x2(v[0], v[1]) | ((unsigned)f2_to_e4m3x2(v[2], v[3]) << 16);
    vn1 = f2_to_e4m3x2(v[4], v[5]) | ((unsigned)f2_to_e4m3x2(v[6], v[7]) << 16);
    if (own_new) {
      const long long rowc = p.loc[b * L + nj];
      const size_t off = (size_t)rowc * row_w + (h0 + nhh) * HD + npp * 8;
      *reinterpret_cast<uint2*>(p.kc + off) = make_uint2(kn0, kn1);
      *reinterpret_cast<uint2*>(p.vc + off) = make_uint2(vn0, vn1);
    }
  }
  if constexpr (VM == 4) fence_async_smem();   // q tile -> async proxy (wgmma A operand)
""",
))
_DD49 = ''.join((
    r"""        const int tn = t + NSTAGE - 1;
        int raw0, raw1;
        asm volatile("ld.shared.b32 %0, [%2];\n\tld.shared.b32 %1, [%2+64];\n"
                     : "=r"(raw0), "=r"(raw1) : "r"(smem_u32(idxr + ((tn & (IDXD - 1)) * BN) + kl)));
        idx_issue(tn + IDXL);
        if (tn < nt_past) {
          const int posa = lo + tn * BN + kl, posb = posa + BN / 2;
          const bool va = posa < hi, vb = posb < hi;
          const int ra = va ? (raw0 * page + (posa & (page - 1))) : 0;
          const int rb = vb ? (raw1 * page + (posb & (page - 1))) : 0;
          const unsigned dk0 = smem_u32(ring) + stg_iss;
          const unsigned dv = dk0 + BN * KR + part * 16;
          const int ch0 = (VM >= 3) ? (part ^ (kl & 7)) : part;
          cp_async16(dk0 + kl * KR + ch0 * 16, kc_base + (size_t)ra * row_w, va);
          cp_async16(dk0 + (kl + BN / 2) * KR + ch0 * 16, kc_base + (size_t)rb * row_w, vb);
          cp_async16(dv + kl * KR, vc_base + (size_t)ra * row_w, va);
          cp_async16(dv + (kl + BN / 2) * KR, vc_base + (size_t)rb * row_w, vb);
        }
        cp_commit();
      } else {
        const int ra = q0[0], rb = q1[0];
#pragma unroll
        for (int i = 0; i < QD - 1; ++i) {
          q0[i] = q0[i + 1];
          q1[i] = q1[i + 1];
        }
        q0[QD - 1] = row_of(t + NSTAGE - 1 + QD, kl);
        q1[QD - 1] = row_of(t + NSTAGE - 1 + QD, kl + BN / 2);
        issue(t + NSTAGE - 1, ra, rb, stg_iss);
      }
      const unsigned char* kst = ring + stg_cur;
      stg_cur = (stg_cur == (NSTAGE - 1) * STAGE) ? 0u : stg_cur + STAGE;
      if constexpr (VLOOK) stg_cur = __shfl_sync(0xffffffffu, stg_cur, 0);
      constexpr bool is_new = false;
      const unsigned char* vst = kst + (is_new ? NEWROWS : BN) * KROW;
      const int pos0 = (is_new ? seq : lo + t * BN) + kbase;
      const int vkey = kbase + (vmat >> 1) * 8 + vr;
      unsigned vraw_next[2][4];
      if constexpr (VLOOK) {
#pragma unroll
        for (int jj = 0; jj < 2; ++jj)
          ldsm_x4_trans(vraw_next[jj], smem_u32(vst + vkey * KROW + hh * HD + jj * 32 + (vmat & 1) * 16));
      }
      float sc[4] = {0.f, 0.f, 0.f, 0.f};
      {
        const unsigned ka = smem_u32(kst + (kbase + g) * KROW + hh * HD + c * 8);
#pragma unroll
        for (int k2 = 0; k2 < 2; ++k2) {
          unsigned a[4];
          lds64(ka + k2 * 32, a[0], a[2]);
          lds64(ka + 8 * KROW + k2 * 32, a[1], a[3]);
          mma_e4m3(sc, a, qb[k2][0], qb[k2][1]);
        }
      }
      // keys g (sc[0], sc[1]) and g+8 (sc[2], sc[3]); queries 2c, 2c+1
      bool v0, v8;
      if constexpr (VLOOK) {
        v0 = (pos0 + g < hi);
        v8 = (pos0 + g + 8 < hi);
      } else {
        v0 = (pos0 + g < hi) && (pos0 + g >= wlo);
        v8 = (pos0 + g + 8 < hi) && (pos0 + g + 8 >= wlo);
      }
      sc[0] = v0 ? sc[0] * sl2 : -INFINITY;
      sc[1] = v0 ? sc[1] * sl2 : -INFINITY;
      sc[2] = v8 ? sc[2] * sl2 : -INFINITY;
      sc[3] = v8 ? sc[3] * sl2 : -INFINITY;
      // claude-attn max-free softmax (attn-142): exact max only when a partial P sum leaves the f16 range
      float p0 = fast_exp2(sc[0] - mref0), p1 = fast_exp2(sc[1] - mref1);
      float p2 = fast_exp2(sc[2] - mref0), p3 = fast_exp2(sc[3] - mref1);
      if (__any_sync(0xffffffffu, !(p0 + p2 <= 32768.f) || !(p1 + p3 <= 32768.f))) {
        float mx0 = fmaxf(sc[0], sc[2]), mx1 = fmaxf(sc[1], sc[3]);
#pragma unroll
        for (int sh = 4; sh < 32; sh <<= 1) {
          mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, sh));
          mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, sh));
        }
        const float n0 = fmaxf(mref0, mx0), n1 = fmaxf(mref1, mx1);
        const float a0 = fast_exp2(mref0 - n0), a1 = fast_exp2(mref1 - n1);
        mref0 = n0;
        mref1 = n1;
        l0 *= a0;
        l1 *= a1;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          o[i][0] *= a0;
          o[i][1] *= a1;
          o[i][2] *= a0;
          o[i][3] *= a1;
        }
        p0 = fast_exp2(sc[0] - mref0);
        p1 = fast_exp2(sc[1] - mref1);
        p2 = fast_exp2(sc[2] - mref0);
        p3 = fast_exp2(sc[3] - mref1);
      }
      sc[0] = p0;
      sc[1] = p1;
      sc[2] = p2;
      sc[3] = p3;
      l0 += sc[0] + sc[2];
      l1 += sc[1] + sc[3];
      // P^T B fragment via movmatrix: (keys 0-7) and (keys 8-15) blocks
      const unsigned pb0 = movm_trans(f2_to_f16x2(sc[0], sc[1]));
      const unsigned pb1 = movm_trans(f2_to_f16x2(sc[2], sc[3]));
#pragma unroll
      for (int jj = 0; jj < 2; ++jj) {
        unsigned rv_loc[4];
        if constexpr (!VLOOK)
          ldsm_x4_trans(rv_loc, smem_u32(vst + vkey * KROW + hh * HD + jj * 32 + (vmat & 1) * 16));
        const unsigned* rv = VLOOK ? vraw_next[jj] : rv_loc;
        unsigned ae[4], ao[4];
#pragma unroll
        for (int m = 0; m < 4; ++m) {
          cvt_v4(prmt(rv[m], 0x3120u), ae[m], ao[m]);
        }
        // A fragment order: a0a1 (row g, keys 0-7) = M0, a2a3 (row g+8) = M1, a4a5 (keys 8-15) = M2, a6a7 = M3
        mma_f16(o[2 * jj], ae, pb0, pb1);
        mma_f16(o[2 * jj + 1], ao, pb0, pb1);
      }
    }
    cp_wait<0>();
    __syncthreads();
    // ---- partials at the logit-0 reference into smem: xo[warp][query 0..7][64 dims]
    auto swz = [](int q) { return ((q >> 1) & 1) | ((q & 4) << 2); };
    float* xo = reinterpret_cast<float*>(ring);
    float* xl = xo + (NTHR / 32) * 8 * 64;
#pragma unroll
    for (int sh = 4; sh < 32; sh <<= 1) {
      l0 += __shfl_xor_sync(0xffffffffu, l0, sh);
      l1 += __shfl_xor_sync(0xffffffffu, l1, sh);
    }
    const float f0 = fast_exp2(mref0 - LSE_REF), f1 = fast_exp2(mref1 - LSE_REF);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int jj = i >> 1, par = i & 1;
      const int dlo = 2 * (16 * jj + g) + par, dhi = 2 * (16 * jj + 8 + g) + par;
      xo[(warp * 8 + 2 * c) * 64 + (dlo ^ swz(2 * c))] = o[i][0] * f0 * vsc;
      xo[(warp * 8 + 2 * c + 1) * 64 + (dlo ^ swz(2 * c + 1))] = o[i][1] * f1 * vsc;
      xo[(warp * 8 + 2 * c) * 64 + (dhi ^ swz(2 * c))] = o[i][2] * f0 * vsc;
      xo[(warp * 8 + 2 * c + 1) * 64 + (dhi ^ swz(2 * c + 1))] = o[i][3] * f1 * vsc;
    }
    if (g == 0) {
      xl[warp * 8 + 2 * c] = l0 * f0;
      xl[warp * 8 + 2 * c + 1] = l1 * f1;
    }
    __syncthreads();
    for (int it = tid; it < 2 * 8 * 16; it += NTHR) {        // (head, q head, 4 dims)
      const int d4 = it & 15, gq = (it >> 4) & 7, h_ = it >> 7;
      float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f, lsum = 0.f;
#pragma unroll
      for (int k = 0; k < KS; ++k) {
        const int w = h_ + 2 * k;
        const float4 v = *reinterpret_cast<const float4*>(xo + (w * 8 + gq) * 64 + ((d4 * 4) ^ (swz(gq) & ~3)));
        a0 += v.x; a1 += v.y; a2 += v.z; a3 += v.w;
        lsum += xl[w * 8 + gq];
      }
      const size_t wrow = (size_t)b * hq + (h0 + h_) * 8 + gq;
      float* dst = slab + wrow * HD + d4 * 4;
      if (swz(gq) & 1) {
        float t = a0; a0 = a1; a1 = t;
        t = a2; a2 = a3; a3 = t;
      }
      *reinterpret_cast<float4*>(dst) = make_float4(a0, a1, a2, a3);
      if (d4 == 0) slab_l[wrow] = lsum;
    }
  } else if constexpr (VM == 0) {
    // ================= verify: warp = (head hh, m-tile rest): rows 16*rest.. = tokens 2rest, 2rest+1 x 8 heads
    const int mt = rest;
    unsigned qa[2][4];
#pragma unroll
    for (int k2 = 0; k2 < 2; ++k2) {
      const unsigned base = smem_u32(qs + (hh * HROWS + mt * 16) * 64 + k2 * 32 + c * 8);
      lds64(base + g * 64, qa[k2][0], qa[k2][2]);
      lds64(base + (g + 8) * 64, qa[k2][1], qa[k2][3]);
    }
    const int jr0 = 2 * mt, jr1 = 2 * mt + 1;
    float o[8][4];
#pragma unroll
    for (int nd = 0; nd < 8; ++nd)
#pragma unroll
      for (int e = 0; e < 4; ++e) o[nd][e] = 0.f;
    float m0r = NEG_BIG, m1r = NEG_BIG, l0r = 0.f, l1r = 0.f;

    for (int t = 0; t < n_tiles; ++t) {
      cp_wait<NSTAGE - 2>();
      __syncthreads();
      if constexpr (IDXS) {
        const int tn = t + NSTAGE - 1;
""",
    _DE16,
    r"""      float sc[NTL][4];
#pragma unroll
      for (int nt = 0; nt < NTL; ++nt) {
#pragma unroll
        for (int e = 0; e < 4; ++e) sc[nt][e] = 0.f;
        const unsigned kaddr = smem_u32(kst + (nt * 8 + g) * KROW + hh * HD + c * 8);
#pragma unroll
        for (int k2 = 0; k2 < 2; ++k2) {
          unsigned b0, b1;
          lds64(kaddr + k2 * 32, b0, b1);
          mma_e4m3(sc[nt], qa[k2], b0, b1);
        }
      }
      const bool interior = !is_new && (pos0 + BN <= hi) && (pos0 >= wlo + L - 1);
      float mx0 = NEG_BIG, mx1 = NEG_BIG;
      if (interior) {
#pragma unroll
        for (int nt = 0; nt < NTL; ++nt) {
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            sc[nt][e] *= sl2;
            sc[nt][2 + e] *= sl2;
            mx0 = fmaxf(mx0, sc[nt][e]);
            mx1 = fmaxf(mx1, sc[nt][2 + e]);
          }
        }
      } else {
#pragma unroll
        for (int nt = 0; nt < NTL; ++nt) {
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const int kk = nt * 8 + c * 2 + e;
            bool w0, w1;
            if (is_new) {
              w0 = (kk < L) && (kk <= jr0);
              w1 = (kk < L) && (kk <= jr1);
            } else {
              const int pos = pos0 + kk;
              w0 = (pos < hi) && (pos >= wlo + jr0);
              w1 = (pos < hi) && (pos >= wlo + jr1);
            }
            sc[nt][e] = w0 ? sc[nt][e] * sl2 : -INFINITY;
            sc[nt][2 + e] = w1 ? sc[nt][2 + e] * sl2 : -INFINITY;
            mx0 = fmaxf(mx0, sc[nt][e]);
            mx1 = fmaxf(mx1, sc[nt][2 + e]);
          }
        }
      }
      mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
      mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
      mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
      mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
      const bool grow = (mx0 > m0r + RESCALE_T) || (mx1 > m1r + RESCALE_T);
      if (__any_sync(0xffffffffu, grow)) {
        const float n0 = fmaxf(m0r, mx0), n1 = fmaxf(m1r, mx1);
        const float a0 = fast_exp2(m0r - n0), a1 = fast_exp2(m1r - n1);
        m0r = n0;
        m1r = n1;
        l0r *= a0;
        l1r *= a1;
#pragma unroll
        for (int nd = 0; nd < 8; ++nd) {
          o[nd][0] *= a0;
          o[nd][1] *= a0;
          o[nd][2] *= a1;
          o[nd][3] *= a1;
        }
      }
#pragma unroll
      for (int nt = 0; nt < NTL; ++nt) {
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          sc[nt][e] = fast_exp2(sc[nt][e] - m0r);
          sc[nt][2 + e] = fast_exp2(sc[nt][2 + e] - m1r);
          l0r += sc[nt][e];
          l1r += sc[nt][2 + e];
        }
      }
#pragma unroll
      for (int kq = 0; kq < KW / 16; ++kq) {
        unsigned pa[4];
        pa[0] = f2_to_f16x2(sc[2 * kq][0], sc[2 * kq][1]);
        pa[1] = f2_to_f16x2(sc[2 * kq][2], sc[2 * kq][3]);
        pa[2] = f2_to_f16x2(sc[2 * kq + 1][0], sc[2 * kq + 1][1]);
        pa[3] = f2_to_f16x2(sc[2 * kq + 1][2], sc[2 * kq + 1][3]);
        const int key = kq * 16 + (vmat & 1) * 8 + vr;
#pragma unroll
        for (int jj = 0; jj < 2; ++jj) {
          unsigned rv[4];
          ldsm_x4_trans(rv, smem_u32(vst + key * KROW + hh * HD + jj * 32 + (vmat >> 1) * 16));
          const unsigned e0 = e4m3x2_to_f16x2((unsigned short)prmt(rv[0], 0x0020u));
          const unsigned o0 = e4m3x2_to_f16x2((unsigned short)prmt(rv[0], 0x0031u));
          const unsigned e1 = e4m3x2_to_f16x2((unsigned short)prmt(rv[1], 0x0020u));
          const unsigned o1 = e4m3x2_to_f16x2((unsigned short)prmt(rv[1], 0x0031u));
          const unsigned e2 = e4m3x2_to_f16x2((unsigned short)prmt(rv[2], 0x0020u));
          const unsigned o2 = e4m3x2_to_f16x2((unsigned short)prmt(rv[2], 0x0031u));
          const unsigned e3 = e4m3x2_to_f16x2((unsigned short)prmt(rv[3], 0x0020u));
          const unsigned o3 = e4m3x2_to_f16x2((unsigned short)prmt(rv[3], 0x0031u));
          mma_f16(o[4 * jj + 0], pa, e0, e1);
          mma_f16(o[4 * jj + 1], pa, o0, o1);
          mma_f16(o[4 * jj + 2], pa, e2, e3);
          mma_f16(o[4 * jj + 3], pa, o2, o3);
        }
      }
    }
    cp_wait<0>();
    __syncthreads();
    // verify: one partial per row -> straight to the workspace (dims un-permuted)
    float l0 = l0r, l1 = l1r;
    l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
    l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
    const float f0 = fast_exp2(m0r - LSE_REF), f1 = fast_exp2(m1r - LSE_REF);
    const size_t wr0 = (size_t)(b * L + jr0) * hq + (h0 + hh) * 8 + g;
    const size_t wr1 = (size_t)(b * L + jr1) * hq + (h0 + hh) * 8 + g;
#pragma unroll
    for (int nd = 0; nd < 8; ++nd) {
      const int jj = nd >> 2, sub = nd & 3;
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int dim = 2 * (16 * jj + 8 * (sub >> 1) + 2 * c + e) + (sub & 1);
        slab[wr0 * HD + dim] = o[nd][e] * f0 * vsc;
        slab[wr1 * HD + dim] = o[nd][2 + e] * f1 * vsc;
      }
    }
    if (c == 0) {
      slab_l[wr0] = l0 * f0;
      slab_l[wr1] = l1 * f1;
    }
  } else if constexpr (VM < 3) {
    // ================= verify v9: warp = (head hh, m-tile mt) as above; the V tile is converted to f16 ONCE per tile
    // into vh (shared by the 4 m-tile warps of each head), PV reads it with ldmatrix.trans.
    const int mt = rest;
    unsigned qa[2][4];
#pragma unroll
    for (int k2 = 0; k2 < 2; ++k2) {
      const unsigned base = smem_u32(qs + (hh * HROWS + mt * 16) * 64 + k2 * 32 + c * 8);
      lds64(base + g * 64, qa[k2][0], qa[k2][2]);
      lds64(base + (g + 8) * 64, qa[k2][1], qa[k2][3]);
    }
    const int jr0 = 2 * mt, jr1 = 2 * mt + 1;
    float o[8][4];
#pragma unroll
    for (int nd = 0; nd < 8; ++nd)
#pragma unroll
      for (int e = 0; e < 4; ++e) o[nd][e] = 0.f;
    float m0r = NEG_BIG, m1r = NEG_BIG, l0r = 0.f, l1r = 0.f;
    unsigned char* vh = newst + 2 * NEWROWS * KROW;   // f16 V [BN keys][VROW]: head 0 dims | head 1 dims
    const unsigned vaddr = smem_u32(vh) + ((vmat & 1) * 8 + vr) * VROW + hh * 128 + (vmat >> 1) * 16;

    for (int t = 0; t < n_tiles; ++t) {
      cp_wait<NSTAGE - 2>();
      __syncthreads();
      if constexpr (IDXS) {
        const int tn = t + NSTAGE - 1;
""",
    _DE16,
    r"""      {   // V (fp8, both heads) -> f16 into vh: 16 units of 8 B per key row, 4 units per thread
        const int nrows = is_new ? NEWROWS : BN;
#pragma unroll
        for (int i = 0; i < BN * 16 / NTHR; ++i) {
          const int u = tid + i * NTHR;
          const int key = u >> 4, q8 = u & 15;
          if (key < nrows) {
            unsigned w0, w1;
            lds64(smem_u32(vst + key * KROW + q8 * 8), w0, w1);
            uint4 h;
            if constexpr (VM == 1) {
              cvt_v4(w0, h.x, h.y);
              cvt_v4(w1, h.z, h.w);
            } else {
              int_v4(w0, h.x, h.y);
              int_v4(w1, h.z, h.w);
            }
            *reinterpret_cast<uint4*>(vh + key * VROW + q8 * 16) = h;
          }
        }
      }
      const unsigned kaddr = smem_u32(kst + g * KROW + hh * HD + c * 8);
      const bool interior = !is_new && (pos0 + BN <= hi) && (pos0 >= wlo + L - 1);
      if (is_new)
        verify_tile<2>(kaddr, vaddr, qa, o, m0r, m1r, l0r, l1r, false, true, pos0, hi, wlo, jr0, jr1, c, sl2);
      else
        verify_tile<8>(kaddr, vaddr, qa, o, m0r, m1r, l0r, l1r, interior, false, pos0, hi, wlo, jr0, jr1, c, sl2);
    }
    cp_wait<0>();
    __syncthreads();
    float l0 = l0r, l1 = l1r;
    l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
    l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
    const float e0 = fast_exp2(m0r - LSE_REF), e1 = fast_exp2(m1r - LSE_REF);
    const float vs = vsc * (VM == 2 ? 256.f : 1.f);   // VM 2 holds V * 2^-8
    const float f0 = e0 * vs, f1 = e1 * vs;
    const size_t wr0 = (size_t)(b * L + jr0) * hq + (h0 + hh) * 8 + g;
    const size_t wr1 = (size_t)(b * L + jr1) * hq + (h0 + hh) * 8 + g;
#pragma unroll
    for (int nd = 0; nd < 8; ++nd) {
      const int dim = 8 * nd + 2 * c;
      *reinterpret_cast<float2*>(slab + wr0 * HD + dim) = make_float2(o[nd][0] * f0, o[nd][1] * f0);
      *reinterpret_cast<float2*>(slab + wr1 * HD + dim) = make_float2(o[nd][2] * f1, o[nd][3] * f1);
    }
    if (c == 0) {
      slab_l[wr0] = l0 * e0;
      slab_l[wr1] = l1 * e1;
""",
    _DE13,
    r"""    if constexpr (VM == 6) {
      for (int t = 0; t < n_tiles; ++t) {
        // this head's f16 V [64 keys][128 B] (128B swizzle), double-buffered: PV(t-2) is retired by every warp
        // of the warpgroup before barrier t-1, so tile t may overwrite its buffer before barrier t
        unsigned char* vb6 = vh3 + ((t & 1) * 2 + wg) * BN * 128;
        const unsigned long long vdesc6 = wg_desc(smem_u32(vb6));
        cp_wait<NSTAGE - 2>();                             // this thread's copies of tile t have landed
        const bool is_new = (t >= nt_past);
        const unsigned char* kst = is_new ? newst : ring + (t % NSTAGE) * STG;
        const unsigned char* vst = kst + (is_new ? NEWROWS : BN) * KR;
#pragma unroll
        for (int u = 0; u < 2; ++u) {                      // convert the V bytes this thread copied (16 fp8 per row)
          const int rr = r6 + 32 * u;
          if (!is_new || rr < NEWROWS) {
            const uint4 w = *reinterpret_cast<const uint4*>(vst + rr * KR + part6 * 16);
            uint4 h0v, h1v;
            cvt_v4(w.x, h0v.x, h0v.y);
            cvt_v4(w.y, h0v.z, h0v.w);
            cvt_v4(w.z, h1v.x, h1v.y);
            cvt_v4(w.w, h1v.z, h1v.w);
            const int ch = 2 * (part6 & 3);
            *reinterpret_cast<uint4*>(vb6 + rr * 128 + ((ch ^ (rr & 7)) << 4)) = h0v;
            *reinterpret_cast<uint4*>(vb6 + rr * 128 + (((ch + 1) ^ (rr & 7)) << 4)) = h1v;
          }
        }
        if (!(p.dbg & 16)) fence_async_smem();             // cp.async K + converted V -> async proxy (wgmma)
        wg_bar(1 + wg);                                    // this head's K(t) and V(t) are complete
        issue6(t + NSTAGE - 1);                            // into tile t-1's slot halves (retired by this warpgroup)
        idx6_issue(t + NSTAGE - 1 + IDXL);
        cp_commit();
        if (p.dbg & 2) continue;
        const int pos0 = is_new ? seq : lo + t * BN;
        const unsigned long long kdesc0 = wg_desc(smem_u32(kst) + wg * HD);
        const bool interior = !is_new && (pos0 + BN <= hi) && (pos0 >= wlo + L - 1);
        if (is_new)
          wg_tile<16, true, false>(kdesc0, vdesc6, qa, o, m0r, m1r, l0r, l1r, false, true, pos0, hi, wlo, jr0, jr1, c, sl2);
        else
          wg_tile<64, true, false>(kdesc0, vdesc6, qa, o, m0r, m1r, l0r, l1r, interior, false, pos0, hi, wlo, jr0, jr1, c,
                                   sl2);
      }
    } else
    for (int t = 0; t < n_tiles; ++t) {
      cp_wait<NSTAGE - 2>();
      if (!(p.dbg & 48)) fence_async_smem();   // cp.async K rows -> visible to the wgmma (async proxy)
      __syncthreads();
      if constexpr (IDXS) {
        const int tn = t + NSTAGE - 1;
        const int ra = ridx(tn, kl), rb = ridx(tn, kl + BN / 2);
        idx_issue(tn + IDXL);            // joins this tile's commit group
        issue(tn, ra, rb, (tn % NSTAGE) * STAGE);
      } else {
        const int ra = q0[0], rb = q1[0];
#pragma unroll
        for (int i = 0; i < QD - 1; ++i) {
          q0[i] = q0[i + 1];
          q1[i] = q1[i + 1];
        }
        q0[QD - 1] = row_of(t + NSTAGE - 1 + QD, kl);
        q1[QD - 1] = row_of(t + NSTAGE - 1 + QD, kl + BN / 2);
        issue(t + NSTAGE - 1, ra, rb, ((t + NSTAGE - 1) % NSTAGE) * STAGE);
      }
      const bool is_new = (t >= nt_past);
      if (p.dbg & 2) continue;
""",
    _DE4,
    r"""      *reinterpret_cast<float2*>(slab + wr0 * HD + dim) = make_float2(o[4 * nd] * f0, o[4 * nd + 1] * f0);
      *reinterpret_cast<float2*>(slab + wr1 * HD + dim) = make_float2(o[4 * nd + 2] * f1, o[4 * nd + 3] * f1);
    }
    if (c == 0) {
      slab_l[wr0] = l0 * e0;
      slab_l[wr1] = l1 * e1;
    }
  }
}
""",
))
_DD50 = ''.join((
    r"""  static bool init = false;
  if (!init) {
    cudaFuncSetAttribute(attn_fused<L, NS, VM, VLOOK, FAST_PRO>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    init = true;
  }
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = grid; cfg.blockDim = dim3(NTHR); cfg.dynamicSmemBytes = smem; cfg.stream = st;
  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  if (prm.dbg & 128) { cfg.attrs = &attr; cfg.numAttrs = 1; }
  cudaLaunchKernelEx(&cfg, attn_fused<L, NS, VM, VLOOK, FAST_PRO>, prm);
""",
    _DE14,
))
_DD51 = ''.join((
    r"""
// ---- claude-attn VM 11 helpers
DEVI int swzv(int key) { return (key & 1) | (((key >> 4) & 3) << 1); }   // V row chunk swizzle (ldmatrix.trans rows)
DEVI unsigned prmt2(unsigned a, unsigned b, unsigned sel) {
  unsigned r;
  asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
  return r;
}
DEVI unsigned long long wg_desc64(unsigned addr) {   // K-major, 64B swizzle: 64 B rows, 8-row groups 512 B apart
  return (unsigned long long)((addr & 0x3FFFFu) >> 4) | (1ull << 16) | (32ull << 32) | (2ull << 62);
}
DEVI bool wg_bar_or(int id, bool v) {   // named barrier of one warpgroup that also ORs a predicate over it
  unsigned r;
  if (id == 1)
    asm volatile("{\n.reg .pred p, q;\nsetp.ne.u32 p, %1, 0;\nbar.red.or.pred q, 1, 128, p;\nselp.u32 %0, 1, 0, q;\n}\n"
                 : "=r"(r) : "r"((unsigned)v) : "memory");
  else
    asm volatile("{\n.reg .pred p, q;\nsetp.ne.u32 p, %1, 0;\nbar.red.or.pred q, 2, 128, p;\nselp.u32 %0, 1, 0, q;\n}\n"
                 : "=r"(r) : "r"((unsigned)v) : "memory");
  return r != 0u;
}
// O^T[64 dims x 64 rows] += V^T[64 x 32] (e4m3 registers) * P^T (e4m3, K-major smem, 64B swizzle)
DEVI void wg_pv8(float* d, const unsigned* a, unsigned long long desc) {
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
      "{%32, %33, %34, %35}, %36, 1, 1, 1;\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}

// One VM 11 verify tile (NK = 64 past keys or 16 new-key rows). S rows of this thread: n0 = 16 w4 + g (token 2 w4,
// head g) and n0 + 8 (token 2 w4 + 1). O^T columns of this thread: rows n = 8 nt + 2c + e (token nt, head 2c + e),
// M rows g / g + 8 = dims 16 w4 + 2g / + 1. xa: alpha per row at index c' * 16 + 2 nt + e (the O^T layout).
template <int NK>
DEVI void v11_tile(const unsigned long long kdesc0, const unsigned char* vst, unsigned char* pb, float* xa,
                   const unsigned (&qa)[2][4], float (&o)[32], float& m0r, float& m1r, float& l0r, float& l1r,
                   const bool interior, const int pos0, const int hi, const int wlo, const int jr0, const int jr1,
                   const int g, const int c, const int w4, const int lkey, const int vch, const float sl2,
                   const int barid) {
  constexpr int NT = NK / 8;
  constexpr bool IS_NEW = (NK == 16);
  constexpr float T11 = 0.75f;
  float s[NK / 2];
  wg_fence();
  if constexpr (NK == 64) {
    wg_qk64_first(s, qa[0], kdesc0);
    wg_qk64(s, qa[1], kdesc0 + 2, 1);
  } else {
    wg_qk16_first(s, qa[0], kdesc0);
    wg_qk16(s, qa[1], kdesc0 + 2, 1);
  }
  wg_commit();
  unsigned va[2][4];   // V^T A fragments (k' 32q + 4c + i, 32q + 16 + 4c + i), loaded under the QK wgmma
#pragma unroll
  for (int q = 0; q < 2; ++q) {
    int key = lkey + 4 * q;
    if constexpr (IS_NEW) key &= 15;
    unsigned r[4];
    ldsm_x4_trans(r, smem_u32(vst + key * 128 + ((vch ^ swzv(key)) << 4)));
    va[q][0] = prmt2(r[0], r[1], 0x6420u);
    va[q][1] = prmt2(r[0], r[1], 0x7531u);
    va[q][2] = prmt2(r[2], r[3], 0x6420u);
    va[q][3] = prmt2(r[2], r[3], 0x7531u);
  }
  if constexpr (IS_NEW) {
    if (c != 0) {   // keys >= 16 do not exist in the new-key tile
#pragma unroll
      for (int q = 0; q < 2; ++q)
#pragma unroll
        for (int i = 0; i < 4; ++i) va[q][i] = 0u;
    }
  }
  wg_wait0();
  if (!interior) {
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int kk = nt * 8 + c * 2 + e;
        bool w0, w1;
        if constexpr (IS_NEW) {
          w0 = (kk < 8) && (kk <= jr0);
          w1 = (kk < 8) && (kk <= jr1);
        } else {
          const int pos = pos0 + kk;
          w0 = (pos < hi) && (pos >= wlo + jr0);
          w1 = (pos < hi) && (pos >= wlo + jr1);
        }
        if (!w0) s[4 * nt + e] = -INFINITY;
        if (!w1) s[4 * nt + 2 + e] = -INFINITY;
      }
    }
  }
  float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    mx0 = fmaxf(mx0, fmaxf(s[4 * nt], s[4 * nt + 1]));
    mx1 = fmaxf(mx1, fmaxf(s[4 * nt + 2], s[4 * nt + 3]));
  }
  mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
  mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
  mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
  mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
  mx0 *= sl2;
  mx1 *= sl2;
  const bool g0 = mx0 > m0r + T11, g1 = mx1 > m1r + T11;
  float a0 = 1.f, a1 = 1.f;
  if (g0) { a0 = fast_exp2(m0r - mx0); m0r = mx0; l0r *= a0; }
  if (g1) { a1 = fast_exp2(m1r - mx1); m1r = mx1; l1r *= a1; }
  const float nm0 = 8.f - m0r, nm1 = 8.f - m1r;   // P x 2^8 (O and l both carry it; the merge's O / l cancels it)
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      s[4 * nt + e] = fast_exp2(fmaf(s[4 * nt + e], sl2, nm0));
      s[4 * nt + 2 + e] = fast_exp2(fmaf(s[4 * nt + 2 + e], sl2, nm1));
      l0r += s[4 * nt + e];
      l1r += s[4 * nt + 2 + e];
    }
  }
  unsigned pa[4] = {0u, 0u, 0u, 0u}, pb8[4] = {0u, 0u, 0u, 0u};   // e4m3 bytes 2nt + e of rows n0 / n0 + 8
#pragma unroll
  for (int k = 0; k < NT / 2; ++k) {
    pa[k] = (unsigned)f2_to_e4m3x2(s[8 * k], s[8 * k + 1]) | ((unsigned)f2_to_e4m3x2(s[8 * k + 4], s[8 * k + 5]) << 16);
    pb8[k] = (unsigned)f2_to_e4m3x2(s[8 * k + 2], s[8 * k + 3]) | ((unsigned)f2_to_e4m3x2(s[8 * k + 6], s[8 * k + 7]) << 16);
  }
  const int n0 = 16 * w4 + g;
  const int pch = (c ^ ((n0 >> 1) & 3)) << 4;   // 64B swizzle; (n0 + 8) >> 1 & 3 is the same
  *reinterpret_cast<uint4*>(pb + n0 * 64 + pch) = make_uint4(pa[0], pa[1], pa[2], pa[3]);
  *reinterpret_cast<uint4*>(pb + (n0 + 8) * 64 + pch) = make_uint4(pb8[0], pb8[1], pb8[2], pb8[3]);
  if (c == 0) {
    const int xi = (g >> 1) * 16 + 4 * w4 + (g & 1);
    xa[xi] = a0;
    xa[xi + 2] = a1;
  }
  fence_async_smem();                                  // P^T (generic stores) -> async proxy (wgmma B operand)
  if (wg_bar_or(barid, g0 || g1)) {                    // P^T and alpha complete; did any row of the warpgroup grow?
    const float4* x4 = reinterpret_cast<const float4*>(xa + c * 16);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float4 al = x4[k];
      o[8 * k + 0] *= al.x; o[8 * k + 1] *= al.y; o[8 * k + 2] *= al.x; o[8 * k + 3] *= al.y;
      o[8 * k + 4] *= al.z; o[8 * k + 5] *= al.w; o[8 * k + 6] *= al.z; o[8 * k + 7] *= al.w;
    }
  }
  wg_fence();
  const unsigned long long pdesc = wg_desc64(smem_u32(pb));
  wg_pv8(o, va[0], pdesc);
  wg_pv8(o, va[1], pdesc + 2);                         // k' 32..63: +32 B inside the 64 B swizzle row
  wg_commit();
  wg_wait0();
}
// VM 12 (claude-attn): VM 6 tile with a max-free fast path. P = exp2(s - m) with the running reference m; each
// thread's partial row sum bounds every P it holds (P >= 0), so partial <= 2^15 proves P fits f16. Only when a
// partial exceeds it (or is inf/NaN: m still NEG_BIG on the first tile, or a much larger logit) does the warp take
// the exact-max path (VM 6 math with threshold 0: m = row max). Deletes 32 FMNMX + shuffles per thread per tile.
template <int NK>
DEVI void wg_tile_sc(const unsigned long long kdesc0, const unsigned long long vdesc0, const unsigned (&qa)[2][4],
                     float (&o)[32], float& m0r, float& m1r, float& l0r, float& l1r, const bool interior,
                     const bool is_new, const int pos0, const int hi, const int wlo, const int jr0, const int jr1,
                     const int c, const float sl2) {
  constexpr int NT = NK / 8;
  constexpr float LIM = 32768.f;
  float s[NK / 2];
  wg_fence();
  if constexpr (NK == 64) {
    wg_qk64_first(s, qa[0], kdesc0);
    wg_qk64(s, qa[1], kdesc0 + 2, 1);
  } else {
    wg_qk16_first(s, qa[0], kdesc0);
    wg_qk16(s, qa[1], kdesc0 + 2, 1);
  }
  wg_commit();
  wg_wait0();
  if (!interior) {
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int kk = nt * 8 + c * 2 + e;
        bool w0, w1;
        if (is_new) {
          w0 = (kk < 8) && (kk <= jr0);
          w1 = (kk < 8) && (kk <= jr1);
        } else {
          const int pos = pos0 + kk;
          w0 = (pos < hi) && (pos >= wlo + jr0);
          w1 = (pos < hi) && (pos >= wlo + jr1);
        }
        if (!w0) s[4 * nt + e] = -INFINITY;
        if (!w1) s[4 * nt + 2 + e] = -INFINITY;
      }
    }
  }
  float p[NK / 2];
  float t0 = 0.f, t1 = 0.f;
  {
    const float nm0 = -m0r, nm1 = -m1r;
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        p[4 * nt + e] = fast_exp2(fmaf(s[4 * nt + e], sl2, nm0));
        p[4 * nt + 2 + e] = fast_exp2(fmaf(s[4 * nt + 2 + e], sl2, nm1));
        t0 += p[4 * nt + e];
        t1 += p[4 * nt + 2 + e];
      }
    }
  }
  const bool bad = !(t0 <= LIM) || !(t1 <= LIM);
  if (__any_sync(0xffffffffu, bad)) {
    float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
""",
    _DE17,
    r"""    for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        p[4 * nt + e] = fast_exp2(fmaf(s[4 * nt + e], sl2, nm0));
        p[4 * nt + 2 + e] = fast_exp2(fmaf(s[4 * nt + 2 + e], sl2, nm1));
        t0 += p[4 * nt + e];
        t1 += p[4 * nt + 2 + e];
      }
    }
  }
  l0r += t0;
  l1r += t1;
  unsigned pa[NK / 16][4];
#pragma unroll
  for (int kq = 0; kq < NK / 16; ++kq) {
    pa[kq][0] = f2_to_f16x2(p[8 * kq + 0], p[8 * kq + 1]);
    pa[kq][1] = f2_to_f16x2(p[8 * kq + 2], p[8 * kq + 3]);
    pa[kq][2] = f2_to_f16x2(p[8 * kq + 4], p[8 * kq + 5]);
    pa[kq][3] = f2_to_f16x2(p[8 * kq + 6], p[8 * kq + 7]);
  }
  wg_fence();
#pragma unroll
  for (int kq = 0; kq < NK / 16; ++kq) wg_pv(o, pa[kq], vdesc0 + (unsigned long long)(kq * 2048 >> 4));
  wg_commit();
  wg_wait0();
}
""",
))
_DD52 = r"""  constexpr int NT = NK / 8;
  constexpr float LIM = 32768.f;
  float s[NK / 2];
  wg_fence();
  if constexpr (NK == 64) {
    wg_qk64_first(s, qa[0], kdesc0);
    wg_qk64(s, qa[1], kdesc0 + 2, 1);
  } else {
    wg_qk16_first(s, qa[0], kdesc0);
    wg_qk16(s, qa[1], kdesc0 + 2, 1);
  }
  wg_commit();
"""
_DD53 = ''.join((
    '#pragma unroll\n  for (int kq = 0; kq < NK / 16; ++kq) {\n',
    _DE18,
    '    float mx0 = -INFINITY, mx1 = -INFINITY;\n#pragma unroll\n    for (int nt = 0; nt < NT; ++nt) {\n',
    _DE17,
    r"""    for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        p[4 * nt + e] = fast_exp2(fmaf(s[4 * nt + e], sl2, nm0));
        p[4 * nt + 2 + e] = fast_exp2(fmaf(s[4 * nt + 2 + e], sl2, nm1));
        t0 += p[4 * nt + e];
        t1 += p[4 * nt + 2 + e];
      }
    }
#pragma unroll
  for (int kq = 0; kq < NK / 16; ++kq) {
    pa[kq][0] = f2_to_f16x2(p[8 * kq + 0], p[8 * kq + 1]);
    pa[kq][1] = f2_to_f16x2(p[8 * kq + 2], p[8 * kq + 3]);
    pa[kq][2] = f2_to_f16x2(p[8 * kq + 4], p[8 * kq + 5]);
    pa[kq][3] = f2_to_f16x2(p[8 * kq + 6], p[8 * kq + 7]);
  }
  }
  l0r += t0;
  l1r += t1;
  wg_fence();
#pragma unroll
  for (int kq = 0; kq < NK / 16; ++kq) wg_pv(o, pa[kq], vdesc0 + (unsigned long long)(kq * 2048 >> 4));
  wg_commit();
""",
))
_DD54 = r"""    *reinterpret_cast<uint2*>(newst + (NEWROWS + nj) * KR + (VM == 11 ? ((((ob >> 4) ^ swzv(nj)) << 4) | (ob & 15)) : ob)) = make_uint2(vn0, vn1);
  }
  // claude-attn-fix (10-23): one more CTA barrier, last split only (CTA-uniform). own_new = warpgroup 0 stores
  // both heads' new-token rows just above; the VM 6/11/12/23 loops sync only their own warpgroup and convert V
  // before their first barrier, so without this the rows had no barrier between store and load (racecheck
  // attn_fused<8,2,6> +0x4a40 STS.64 / +0x50d0 LDS.128; synccheck: verify 1 full rel L2 0.14 > bound 0.10).
  // wgmma (async proxy) reads of the K rows: every thread runs fence.proxy.async after this barrier and before
  // each wgmma (loop), which completes store -> barrier -> fence -> wgmma.
  if constexpr (KR == 128) {
    if (last_split) __syncthreads();
  }

  // ---- 6. per-warp roles. QK uses a k-permutation shared by Q and K: mma k = 4c+i <-> dim 8c+i and
  // k = 16+4c+i <-> dim 8c+4+i (within each 32-dim block), so each thread's two k-chunks are one 64-bit load.
  const int hh = warp & 1;
  const int rest = warp >> 1;
  const float sl2 = p.scale_log2 * ksc;
"""
_DD55 = r"""
    if constexpr (VM == 11) {
      // ================= claude-attn VM 11: VM 6 loads, FP8 PV as O^T = V^T P^T (see v11_tile)
      __shared__ __align__(16) float xch[2][64];
      __shared__ __align__(16) float xfin[2][64];
      float* xa = xch[wg];
      unsigned char* pbuf = vh3 + wg * 64 * 64;        // this head's P^T [64 rows][64 B], 64B swizzle
      const int mi = lane >> 3, li = lane & 7;
      const int lkey = 16 * (li >> 1) + (li & 1) + ((mi & 1) ? 8 : 0) + ((mi & 2) ? 2 : 0);
      const int vch = 4 * wg + w4;                     // this warp's 16 dims: 16-byte chunk of the 128 B V row
      for (int t = 0; t < nt_past; ++t) {
        cp_wait<NSTAGE - 2>();                         // this thread's copies of tile t have landed
        fence_async_smem();
        wg_bar(1 + wg);                                // K(t), V(t) complete; tile t-1 retired by the warpgroup
        issue6(t + NSTAGE - 1);
        idx6_issue(t + NSTAGE - 1 + IDXL);
        cp_commit();
        const unsigned char* kst = ring + (t % NSTAGE) * STG;
        const int pos0 = lo + t * BN;
        const bool interior = (pos0 + BN <= hi) && (pos0 >= wlo + L - 1);
        v11_tile<64>(wg_desc(smem_u32(kst) + wg * HD), kst + BN * KR, pbuf, xa, qa, o, m0r, m1r, l0r, l1r, interior,
                     pos0, hi, wlo, jr0, jr1, g, c, w4, lkey, vch, sl2, 1 + wg);
      }
      if (last_split) {
        fence_async_smem();
        wg_bar(1 + wg);
        v11_tile<16>(wg_desc(smem_u32(newst) + wg * HD), newst + NEWROWS * KR, pbuf, xa, qa, o, m0r, m1r, l0r, l1r,
                     false, seq, hi, wlo, jr0, jr1, g, c, w4, lkey, vch, sl2, 1 + wg);
      }
      cp_wait<0>();
      float l0 = l0r, l1 = l1r;
      l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
      l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
      l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
      l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
      const bool rl0 = l0 > 0.f && !(m0r > LSE_HLO && m0r < LSE_HHI), rl1 = l1 > 0.f && !(m1r > LSE_HLO && m1r < LSE_HHI);   // claude-attn-fix lseunb
    const float e0 = rl0 ? 1.f : fast_exp2(m0r - LSE_HREF), e1 = rl1 ? 1.f : fast_exp2(m1r - LSE_HREF);
      if (c == 0) {
        const size_t wr0 = ((size_t)(b * L + jr0) * hq + (h0 + wg) * 8 + g) * p.n_split + s;
        const size_t wr1 = ((size_t)(b * L + jr1) * hq + (h0 + wg) * 8 + g) * p.n_split + s;
        p.wsl[wr0] = rl0 ? LSE_NAN : l0 * e0;
        p.wsl[wr1] = rl1 ? LSE_NAN : l1 * e1;
"""
_DD56 = r"""    if constexpr (VM == 23) {
      // ================= claude-attn VM 23: VM 12 with V(t+1) converted under QK(t)
      auto conv = [&](int tc) {                          // V(tc) fp8 -> this head's f16 buffer (tc & 1), own copies
        const int ch = 2 * (part6 & 3);
        unsigned char* vb = vh3 + ((tc & 1) * 2 + wg) * BN * 128 + r6 * 128;
        unsigned char* vb0 = vb + ((ch ^ (r6 & 7)) << 4);
        unsigned char* vb1 = vb + (((ch + 1) ^ (r6 & 7)) << 4);
        if (tc < nt_past) {
          const unsigned char* vsrc = ring + (tc % NSTAGE) * STG + BN * KR + r6 * KR + part6 * 16;
"""
_DD57 = r"""          uint4 h0a, h1a, h0b, h1b;
          cvt_v4(w0.x, h0a.x, h0a.y);
          cvt_v4(w0.y, h0a.z, h0a.w);
          cvt_v4(w0.z, h1a.x, h1a.y);
          cvt_v4(w0.w, h1a.z, h1a.w);
          *reinterpret_cast<uint4*>(vb0) = h0a;
          *reinterpret_cast<uint4*>(vb1) = h1a;
          cvt_v4(w1.x, h0b.x, h0b.y);
          cvt_v4(w1.y, h0b.z, h0b.w);
          cvt_v4(w1.z, h1b.x, h1b.y);
          cvt_v4(w1.w, h1b.z, h1b.w);
          *reinterpret_cast<uint4*>(vb0 + 32 * 128) = h0b;
          *reinterpret_cast<uint4*>(vb1 + 32 * 128) = h1b;
        } else if (tc < n_tiles && r6 < NEWROWS) {
          const uint4 w0 = *reinterpret_cast<const uint4*>(newst + NEWROWS * KR + r6 * KR + part6 * 16);
          uint4 h0v, h1v;
          cvt_v4(w0.x, h0v.x, h0v.y);
          cvt_v4(w0.y, h0v.z, h0v.w);
          cvt_v4(w0.z, h1v.x, h1v.y);
          cvt_v4(w0.w, h1v.z, h1v.w);
          *reinterpret_cast<uint4*>(vb0) = h0v;
          *reinterpret_cast<uint4*>(vb1) = h1v;
        }
      };
"""
_DD58 = r"""      }
    } else
    if constexpr (VM == 6 || VM == 12) {
      for (int t = 0; t < n_tiles; ++t) {
        // this head's f16 V [64 keys][128 B] (128B swizzle), double-buffered: PV(t-2) is retired by every warp
        // of the warpgroup before barrier t-1, so tile t may overwrite its buffer before barrier t
        unsigned char* vb6 = vh3 + ((t & 1) * 2 + wg) * BN * 128;
        const unsigned long long vdesc6 = wg_desc(smem_u32(vb6));
        cp_wait<NSTAGE - 2>();                             // this thread's copies of tile t have landed
        const bool is_new = (t >= nt_past);
        const unsigned char* kst = is_new ? newst : ring + (t % NSTAGE) * STG;
        const unsigned char* vst = kst + (is_new ? NEWROWS : BN) * KR;
#pragma unroll
        for (int u = 0; u < 2; ++u) {                      // convert the V bytes this thread copied (16 fp8 per row)
          const int rr = r6 + 32 * u;
          if (!is_new || rr < NEWROWS) {
            const uint4 w = *reinterpret_cast<const uint4*>(vst + rr * KR + part6 * 16);
            uint4 h0v, h1v;
            cvt_v4(w.x, h0v.x, h0v.y);
            cvt_v4(w.y, h0v.z, h0v.w);
            cvt_v4(w.z, h1v.x, h1v.y);
            cvt_v4(w.w, h1v.z, h1v.w);
            const int ch = 2 * (part6 & 3);
            *reinterpret_cast<uint4*>(vb6 + rr * 128 + ((ch ^ (rr & 7)) << 4)) = h0v;
            *reinterpret_cast<uint4*>(vb6 + rr * 128 + (((ch + 1) ^ (rr & 7)) << 4)) = h1v;
          }
        }
"""
_DD59 = r"""        if constexpr (VM == 12) {
          if (is_new)
            wg_tile_sc<16>(kdesc0, vdesc6, qa, o, m0r, m1r, l0r, l1r, false, true, pos0, hi, wlo, jr0, jr1, c, sl2);
          else
            wg_tile_sc<64>(kdesc0, vdesc6, qa, o, m0r, m1r, l0r, l1r, interior, false, pos0, hi, wlo, jr0, jr1, c, sl2);
        } else if (is_new)
          wg_tile<16, true, false>(kdesc0, vdesc6, qa, o, m0r, m1r, l0r, l1r, false, true, pos0, hi, wlo, jr0, jr1, c, sl2);
        else
          wg_tile<64, true, false>(kdesc0, vdesc6, qa, o, m0r, m1r, l0r, l1r, interior, false, pos0, hi, wlo, jr0, jr1, c,
                                   sl2);
      }
    } else
    for (int t = 0; t < n_tiles; ++t) {
      cp_wait<NSTAGE - 2>();
"""
_DD60 = ''.join((
    '#ifndef LSE_N1R7\n// claude-attn-ilp: entries per wsl third = n_split x batches x L x hq. lseunb derived it from the\n// 2-D grid (n_split, B); the balanced 1-D grid (attn-739) has gridDim.y = 1, so the batch count comes from dbg.\n#define LSE_N1R7 ((size_t)p.n_split * (((p.dbg >> 16) & 255) ? ((p.dbg >> 24) & 63) : gridDim.y) * L * p.hq)\n#endif\n',
    _DE5,
))
_DD61 = r"""      }
    }
  }
  float p[NK / 2];
  unsigned pa[NK / 16][4];
  float t0 = 0.f, t1 = 0.f;
  if constexpr (FIRST_TILE) {
    float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      mx0 = fmaxf(mx0, fmaxf(s[4 * nt], s[4 * nt + 1]));
      mx1 = fmaxf(mx1, fmaxf(s[4 * nt + 2], s[4 * nt + 3]));
    }
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
"""
_DD62 = r"""#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          p[4 * nt + e] = fast_exp2(fmaf(s[4 * nt + e], sl2, nm0));
          p[4 * nt + 2 + e] = fast_exp2(fmaf(s[4 * nt + 2 + e], sl2, nm1));
          t0 += p[4 * nt + e];
          t1 += p[4 * nt + 2 + e];
        }
      }
"""
_DD63 = ''.join((
    r"""  if constexpr (!NOFENCE) fence_async_smem();
  wg_wait0();
}



// S[64 x 32] (+)= Q[64 x 32] (e4m3 regs) * K^T (32 keys, e4m3, K-major smem)
DEVI void wg_qk32(float* d, const unsigned* a, unsigned long long desc, int acc) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n32k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, "
      "{%16, %17, %18, %19}, %20, p, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(acc));
}
DEVI void wg_qk32_first(float* d, const unsigned* a, unsigned long long desc) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, 0, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n32k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, "
      "{%16, %17, %18, %19}, %20, p, 1, 1;\n}\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]),
        "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
DEVI void wg_wait1() { asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); }

// softmax of one 32-key half (16 values per thread: s[4 nt + e] row g, s[4 nt + 2 + e] row g + 8, nt < 4)
template <bool FIRST_HALF>
DEVI void h2_soft(float (&s)[16], unsigned (&pa)[2][4], float (&o)[32], float& m0r, float& m1r, float& l0r, float& l1r,
                  const bool interior, const int pos0, const int hi, const int wlo, const int jr0, const int jr1,
                  const int c, const float sl2) {
  constexpr float LIM = 32768.f;
  if (!interior) {
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int pos = pos0 + nt * 8 + c * 2 + e;
        const bool w0 = (pos < hi) && (pos >= wlo + jr0);
        const bool w1 = (pos < hi) && (pos >= wlo + jr1);
        if (!w0) s[4 * nt + e] = -INFINITY;
        if (!w1) s[4 * nt + 2 + e] = -INFINITY;
      }
    }
  }
  float p[16];
  float t0 = 0.f, t1 = 0.f;
  {
    const float nm0 = -m0r, nm1 = -m1r;
#pragma unroll
""",
    _DE19,
    '  }\n#pragma unroll\n  for (int kq = 0; kq < 2; ++kq) {\n',
    _DE18,
    '    if constexpr (!FIRST_HALF) wg_wait0();   // PV(a) may be in flight: retire it before o is rescaled\n    float mx0 = -INFINITY, mx1 = -INFINITY;\n#pragma unroll\n    for (int nt = 0; nt < 4; ++nt) {\n',
    _DE17,
    _DE19,
    r"""#pragma unroll
    for (int kq = 0; kq < 2; ++kq) {
      pa[kq][0] = f2_to_f16x2(p[8 * kq + 0], p[8 * kq + 1]);
      pa[kq][1] = f2_to_f16x2(p[8 * kq + 2], p[8 * kq + 3]);
      pa[kq][2] = f2_to_f16x2(p[8 * kq + 4], p[8 * kq + 5]);
      pa[kq][3] = f2_to_f16x2(p[8 * kq + 6], p[8 * kq + 7]);
    }
  }
  l0r += t0;
  l1r += t1;
}

template <bool SLIDE = false, typename F>
DEVI void wg_tile_h2(const unsigned long long kdesc0, const unsigned long long vdesc0, const unsigned (&qa)[2][4],
                     float (&o)[32], float& m0r, float& m1r, float& l0r, float& l1r, const bool interior,
                     const int pos0, const int hi, const int wlo, const int jr0, const int jr1,
                     const int c, const float sl2, F&& under_qk) {
  float sa[16], sb[16];
  unsigned pa[2][4], pb[2][4];
  wg_fence();
  wg_qk32_first(sa, qa[0], kdesc0);
  wg_qk32(sa, qa[1], kdesc0 + 2, 1);
  wg_commit();
  // keys 32..63: 32 rows x 128 B = 4096 B further in the 128B-swizzled K tile (swizzle atom = 8 rows x 128 B)
  wg_qk32_first(sb, qa[0], kdesc0 + (4096 >> 4));
  wg_qk32(sb, qa[1], kdesc0 + (4096 >> 4) + 2, 1);
  wg_commit();
  under_qk();
  wg_wait1();
  h2_soft<true>(sa, pa, o, m0r, m1r, l0r, l1r, interior, pos0, hi, wlo, jr0, jr1, c, sl2);
  wg_fence();
#pragma unroll
  for (int kq = 0; kq < 2; ++kq) wg_pv(o, pa[kq], vdesc0 + (unsigned long long)(kq * 2048 >> 4));
  wg_commit();
  wg_wait1();
  h2_soft<false>(sb, pb, o, m0r, m1r, l0r, l1r, interior, pos0 + 32, hi, wlo, jr0, jr1, c, sl2);
  wg_fence();
#pragma unroll
  for (int kq = 0; kq < 2; ++kq) wg_pv(o, pb[kq], vdesc0 + (unsigned long long)((kq + 2) * 2048 >> 4));
  wg_commit();
  fence_async_smem();
  wg_wait0();
}


// claude-attn-ilp XP 16: (b, s, nsplit) of this CTA. Off: (blockIdx.y, blockIdx.x, n_split). On (dbg bits 16-23 = extra,
// 24-29 = batch count nb <= 32, n_split = S0 + 1): the `extra` longest requests get S0 + 1 splits, the rest S0; CTA c of
// the 1-D grid takes the c-th (batch, split) in batch order. Every warp computes it (warp-uniform result).
template <int XP> DEVI int3 bal_split(const AttnParams& p) {
  int3 r = make_int3((int)blockIdx.y, (int)blockIdx.x, p.n_split);
  if constexpr ((XP & 16) != 0) {
    const int extra = (p.dbg >> 16) & 255, nb = (p.dbg >> 24) & 63;
    if (extra > 0) {
      const int S0 = p.n_split - 1;
      const int ln = threadIdx.x & 31;
      const int n = ln < nb ? __ldg(p.seq + ln) : -1;
      int rank = 0;
""",
))
_DD64 = r"""  __shared__ __align__(8) unsigned long long wbar_[((XP & 128) != 0) ? 2 * NSTAGE : 1];   // [full | empty] per stage
  if constexpr (SLABS && SLIDE) {
    if (p.dbg & 64) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  }


  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int g = lane >> 2;
  const int c = lane & 3;
  const int3 bal_ = bal_split<XP>(p);
  const int s = bal_.y;
  const int b = bal_.x;
"""
_DD65 = r"""  const int n_tiles = nt_past + (last_split ? 1 : 0);
  const int kl = tid >> 3;
  const int part = tid & 7;
  auto row_of = [&](int t, int k) -> int {
    const int pos = lo + t * BN + k;
    if (t >= nt_past || pos >= hi) return -1;
    const int pg = __ldg(ptb + (pos >> 0));
    return pg * page + (pos & (page - 1));
  };
  int r0[NSTAGE - 1], r1[NSTAGE - 1], q0[QD], q1[QD];
  if constexpr (!IDXS) {
#pragma unroll
    for (int t = 0; t < NSTAGE - 1; ++t) {
      r0[t] = row_of(t, kl);
      r1[t] = row_of(t, kl + 32);
    }
#pragma unroll
    for (int i = 0; i < QD; ++i) {
      q0[i] = row_of(NSTAGE - 1 + i, kl);
      q1[i] = row_of(NSTAGE - 1 + i, kl + 32);
    }
  }
  auto idx_issue = [&](int t) {     // page indices of tile t -> idxr[t % IDXD] (threads 0..BN-1, one key each)
    if (tid < BN) {
      const int pos = lo + t * BN + tid;
      const bool v = (t < nt_past) && (pos < hi);
      cp_async4(smem_u32(idxr + (t % IDXD) * BN + tid), ptb + (v ? (pos >> 0) : 0), v);
    }
  };
  auto ridx = [&](int t, int k) -> int {   // flat row of key k of tile t from the index ring (-1 = none)
    const int pos = lo + t * BN + k;
    if (t >= nt_past || pos >= hi) return -1;
    return idxr[(t % IDXD) * BN + k] * page + (pos & (page - 1));
  };
  float4 qcos[QIT], qsin[QIT], kcos, ksin;
"""
_DD66 = r"""        const int rowa = idx_t[ra], rowb = idx_t[rb];
        const bool va = lo + t * BN + ra < hi, vb = lo + t * BN + rb < hi;
        const size_t offw = (size_t)h0 * HD + ch * 16;
        cp16x<XP>(dk0 + ra * 128 + ((ch ^ (ra & 7)) << 4), p.kc + (size_t)(va ? rowa : 0) * row_w + offw, va);
        cp16x<XP>(dk0 + BN * 128 + ra * 128 + (ch << 4), p.vc + (size_t)(va ? rowa : 0) * row_w + offw, va);
        cp16x<XP>(dk0 + rb * 128 + ((ch ^ (rb & 7)) << 4), p.kc + (size_t)(vb ? rowb : 0) * row_w + offw, vb);
        cp16x<XP>(dk0 + BN * 128 + rb * 128 + (ch << 4), p.vc + (size_t)(vb ? rowb : 0) * row_w + offw, vb);
"""
_DD67 = ''.join((
    r"""  const int wlo = SLIDE ? seq - (2048 - 1) : -0x3fffffff;
  const int vmat = lane >> 3, vr = lane & 7;
  constexpr float RESCALE_T = 8.0f;     // lazy rescaling: keep the reference max until a row grows by 2^8

  if constexpr (L == 1) {
    // ================= decode, swapped: S^T = K Q^T (16 keys x 8 queries), O^T = V^T P^T (64 dims x 8 queries)
    const int kbase = rest * KW;           // 16 keys of each 64-key tile
    unsigned qb[2][2];                     // B fragments of Q^T: query g, k-blocks of 32 dims
#pragma unroll
    for (int k2 = 0; k2 < 2; ++k2) lds64(smem_u32(qs + (hh * HROWS + g) * 64 + k2 * 32 + c * 8), qb[k2][0], qb[k2][1]);
    float o[4][4];                         // O^T m-tiles: (pairs 0-15 even, odd), (pairs 16-31 even, odd)
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
      for (int e = 0; e < 4; ++e) o[i][e] = 0.f;
    float mref0 = NEG_BIG, mref1 = NEG_BIG, l0 = 0.f, l1 = 0.f;   // queries 2c, 2c+1

    for (int t = 0; t < n_tiles; ++t) {
      cp_wait<NSTAGE - 2>();
      __syncthreads();
      if constexpr (IDXS) {
        const int tn = t + NSTAGE - 1;
        const int ra = ridx(tn, kl), rb = ridx(tn, kl + 32);
        idx_issue(tn + IDXL);
        issue(tn, ra, rb);
      } else {
        const int ra = q0[0], rb = q1[0];
#pragma unroll
        for (int i = 0; i < QD - 1; ++i) {
          q0[i] = q0[i + 1];
          q1[i] = q1[i + 1];
        }
        q0[QD - 1] = row_of(t + NSTAGE - 1 + QD, kl);
        q1[QD - 1] = row_of(t + NSTAGE - 1 + QD, kl + 32);
        issue(t + NSTAGE - 1, ra, rb);
      }
      const bool is_new = (t >= nt_past);
      if ((is_new && kbase >= L) || (0)) continue;
""",
    _DE2,
    _DE9,
    '      if (0) continue;\n',
    _DE3,
    _DE10,
    '        if (rl0) { p.wsl[LSE_N1R7 + wr0] = m0r; p.wsl[2 * LSE_N1R7 + wr0] = l0; }\n        if (rl1) { p.wsl[LSE_N1R7 + wr1] = m1r; p.wsl[2 * LSE_N1R7 + wr1] = l1; }\n',
    _DE11,
    '      if (0) continue;\n      const unsigned char* kst = is_new ? newst : ring + (t % NSTAGE) * STAGE;\n      const unsigned char* vst = kst + (is_new ? NEWROWS : BN) * KROW;\n      const int pos0 = is_new ? seq : lo + t * BN;\n',
    _DE12,
    r"""        if (rl0) { p.wsl[LSE_N1R7 + wr0] = m0r; p.wsl[2 * LSE_N1R7 + wr0] = l0; }
        if (rl1) { p.wsl[LSE_N1R7 + wr1] = m1r; p.wsl[2 * LSE_N1R7 + wr1] = l1; }
      }
    }
  } else {
    // ================= verify VM 3 (wgmma): warpgroup wg = kv head, warp w4 of it = rows 16 w4.. (tokens 2w4, 2w4+1)
""",
))
_DD68 = r"""        if (rl0) { p.wsl[LSE_N1R7 + wr0] = m0r; p.wsl[2 * LSE_N1R7 + wr0] = l0; }
        if (rl1) { p.wsl[LSE_N1R7 + wr1] = m1r; p.wsl[2 * LSE_N1R7 + wr1] = l1; }
        const int xi = (g >> 1) * 16 + 4 * w4 + (g & 1);
        xfin[wg][xi] = e0 * vsc;
        xfin[wg][xi + 2] = e1 * vsc;
      }
      wg_bar(1 + wg);
      float fa[16];
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float4 f = reinterpret_cast<const float4*>(xfin[wg] + c * 16)[k];
        fa[4 * k] = f.x; fa[4 * k + 1] = f.y; fa[4 * k + 2] = f.z; fa[4 * k + 3] = f.w;
      }
      const int dim = 16 * w4 + 2 * g;
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const size_t wr = ((size_t)(b * L + nt) * hq + (h0 + wg) * 8 + 2 * c + e) * p.n_split + s;
          const float f = fa[2 * nt + e];
          *reinterpret_cast<float2*>(p.ws + wr * HD + dim) = make_float2(o[4 * nt + e] * f, o[4 * nt + 2 + e] * f);
        }
      }
      return;
    } else

"""
_DD69 = r"""        const unsigned long long vdesc6 = wg_desc(smem_u32(vh3 + ((t & 1) * 2 + wg) * BN * 128));
        wg_bar(1 + wg);                                  // ... complete for the whole warpgroup; tile t-1 retired
        if constexpr ((XP & 128) != 0) {
          const int tn = t + (((XP & 8192) != 0) ? 2 : NSTAGE - 1);   // refills the slot of tile tn - NSTAGE
          if (tn < nt_past) {
            const int prev = tn - NSTAGE;           // both warpgroups must be past QK(prev)
            if ((XP & 1024) == 0 && prev >= 0) mbar_wait(smem_u32(&wbar_[NSTAGE + prev % NSTAGE]), (unsigned)((prev / NSTAGE) & 1));
            issue6(tn);
            if constexpr ((XP & 2048) == 0) { if ((XP & 4096) == 0 || (i6 >> 5) == 0) cp_async_mbar_arrive(smem_u32(&wbar_[tn % NSTAGE])); }
          }
        } else {
          issue6(t + NSTAGE - 1);
        }
        idx6_issue(t + NSTAGE - 1 + IDXL);
        cp_commit();
        const bool is_new = (t >= nt_past);
"""
_DD70 = r"""        };
        if constexpr ((XP & 1) != 0) { cp_wait<NSTAGE - 2>(); continue; }
        if constexpr ((XP & 8) != 0) {
          if (is_new)
            wg_tile_sc2<16, SLIDE>(kdesc0, vdesc6, qa, o, m0r, m1r, l0r, l1r, false, true, pos0, hi, wlo, jr0, jr1, c, sl2, nxt);
          else
            wg_tile_h2<SLIDE>(kdesc0, vdesc6, qa, o, m0r, m1r, l0r, l1r, interior, pos0, hi, wlo, jr0, jr1, c, sl2, nxt);
          continue;
        }
        if (is_new)
          wg_tile_sc2<16, SLIDE>(kdesc0, vdesc6, qa, o, m0r, m1r, l0r, l1r, false, true, pos0, hi, wlo, jr0, jr1, c, sl2, nxt);
        else
          wg_tile_sc2<64, SLIDE, (XP & 64) != 0>(kdesc0, vdesc6, qa, o, m0r, m1r, l0r, l1r, interior, false, pos0, hi, wlo, jr0, jr1, c, sl2, nxt, aqk);
      }
"""
_DD71 = r"""    if constexpr (!SLABS) __syncthreads();
    float l0 = l0r, l1 = l1r;
    l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
    l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
    const bool rl0 = l0 > 0.f && !(m0r > LSE_HLO && m0r < LSE_HHI), rl1 = l1 > 0.f && !(m1r > LSE_HLO && m1r < LSE_HHI);   // claude-attn-fix lseunb
    const float e0 = rl0 ? 1.f : fast_exp2(m0r - LSE_HREF), e1 = rl1 ? 1.f : fast_exp2(m1r - LSE_HREF);
    const float f0 = e0 * vsc, f1 = e1 * vsc;
"""
_DD72 = r"""      }
    }
  }
  if constexpr (SLABS) return;
  __threadfence();
  __syncthreads();
  if (tid == 0) {
    const unsigned done = atomicAdd(p.cnt + b * (hkv / 2) + hg, 1u);
    s_last = (done == (unsigned)(p.n_split - 1));
  }
  __syncthreads();
  if (!s_last) return;
  __threadfence();
  // ---- 9. finalize (b, hg): rows (token j, 16 q heads), 8 threads per row, 8 dims each
  for (int it = tid; it < L * 16 * 8; it += NTHR) {
    const int row = it >> 3, pp = it & 7;
    const int j = row >> 4, ql = row & 15;
    const int qh = h0 * 8 + ql;
    const size_t wrow = (size_t)(b * L + j) * hq + qh;
    const uint4 graw = __ldg(reinterpret_cast<const uint4*>(p.qkv + (size_t)(b * L + j) * qkv_w + (hq + 2 * hkv) * HD + qh * HD + pp * 8));
    float* src = p.ws + wrow * HD + pp * 8;
    float y[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) y[i] = atomicExch(src + i, 0.f);
    float l = 0.f;
    if (pp == 0) l = atomicExch(p.wsl + wrow, 0.f);
    l = __shfl_sync(0xffffffffu, l, lane & ~7);
    const float inv_l = 1.f / l;
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) { y[i] *= inv_l; ss += y[i] * y[i]; }
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    const float rn = rsqrtf(ss * (1.0f / HD) + 1e-5f);
    const unsigned gw[4] = {graw.x, graw.y, graw.z, graw.w};
    unsigned ow[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float g0 = __uint_as_float(gw[i] << 16), g1 = __uint_as_float(gw[i] & 0xffff0000u);
      const float s0 = 1.f / (1.f + __expf(-g0)), s1 = 1.f / (1.f + __expf(-g1));
      ow[i] = f2_to_bf16x2(y[2 * i] * rn * s0, y[2 * i + 1] * rn * s1);
    }
    *reinterpret_cast<uint4*>(p.out + (size_t)(b * L + j) * hq * HD + qh * HD + pp * 8) = make_uint4(ow[0], ow[1], ow[2], ow[3]);
  }
  if (tid == 0) p.cnt[b * (hkv / 2) + hg] = 0u;
}

template <int L, int NSTAGE, int VM, int XP = 0>
constexpr int attn_smem_bytes() {
"""
_DD73 = r"""                      + (VM >= 4 ? 8 * BN * 4 : 0) + ((VM == 6 || VM == 11 || VM == 12 || VM == 23) ? 8 * BN * 4 : 0);
  return NSTAGE * STAGE + 2 * ((L == 1) ? 16 : L * 8) * 64 + 2 * ((L == 1) ? 16 : (VM == 0 ? 64 : 16)) * KROW
         + ((L != 1 && VM != 0) ? BN * VROW : 0) + ((L == 1 && VM == 1) ? 8 * BN * 4 : 0);
}

template <int L, int NS, int VM, bool SLABS, bool SLIDE = false, int XP = 0>
static void attn_launch_t(const AttnParams& prm, dim3 grid, cudaStream_t st) {
  constexpr int smem = attn_smem_bytes<L, NS, VM, XP>();
  static bool init = false;
  if (!init) {
"""
_DD74 = r"""  const int bal_extra = (int)((dbg >> 16) & 255);
  const bool bal_on = vm >= 1000 && (((vm - 1000) & 16) != 0) && bal_extra > 0 && window != 2048;
  dim3 grid = bal_on ? dim3((unsigned)((n_split - 1) * pt.size(0) + bal_extra), 1u, (unsigned)(hkv / 2))
                     : dim3((unsigned)n_split, (unsigned)pt.size(0), (unsigned)(hkv / 2));
  cudaStream_t st = at::cuda::getCurrentCUDAStream();

  const int xp = vm >= 1000 ? (int)(vm - 1000) : 0;
  if (window == 2048) {
    if (xp == 4) attn_launch_t<8, 3, 23, true, true, 4>(prm, grid, st);
    else TORCH_CHECK(false, "lab xp (sliding)");
  } else {
"""
_DD75 = r"""        cvt_v4(w0.x, h0a.x, h0a.y);
        cvt_v4(w0.y, h0a.z, h0a.w);
        cvt_v4(w0.z, h1a.x, h1a.y);
        cvt_v4(w0.w, h1a.z, h1a.w);
        asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(vb0), "r"(h0a.x), "r"(h0a.y), "r"(h0a.z), "r"(h0a.w) : "memory");
        asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(vb1), "r"(h1a.x), "r"(h1a.y), "r"(h1a.z), "r"(h1a.w) : "memory");
"""
_DD76 = r"""        cvt_v4(w1.x, h0b.x, h0b.y);
        cvt_v4(w1.y, h0b.z, h0b.w);
        cvt_v4(w1.z, h1b.x, h1b.y);
        cvt_v4(w1.w, h1b.z, h1b.w);
        if constexpr (XP == 20) {
          asm volatile("st.shared.v4.b32 [%0+4096], {%1,%2,%3,%4};" :: "r"(vb0), "r"(h0b.x), "r"(h0b.y), "r"(h0b.z), "r"(h0b.w) : "memory");
          asm volatile("st.shared.v4.b32 [%0+4096], {%1,%2,%3,%4};" :: "r"(vb1), "r"(h1b.x), "r"(h1b.y), "r"(h1b.z), "r"(h1b.w) : "memory");
        } else {
          asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(vb0 + 32 * 128), "r"(h0b.x), "r"(h0b.y), "r"(h0b.z), "r"(h0b.w) : "memory");
          asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(vb1 + 32 * 128), "r"(h1b.x), "r"(h1b.y), "r"(h1b.z), "r"(h1b.w) : "memory");
        }
      };
"""
_DD77 = r"""          const int tn = tt + NSTAGE - 1;
          const int issue_slot = (residue + NSTAGE - 1) & (NSTAGE - 1);
          const int slot = residue & (NSTAGE - 1);
          const int next_slot = (residue + 1) & (NSTAGE - 1);
          const unsigned long long vdesc6 = vdesc_base + ((unsigned long long)(residue & 1) << 10);
          wg_bar(1 + wg);
          if constexpr (XP == 432) {
            mbar_wait(wbar_base + (issue_slot << 3) + 32u, ((unsigned)residue >> 2) & 1u);
          }
          issue6_interior(tn, issue_slot);
          idx6_issue_interior(tn + IDXL);
          cp_commit();
          const unsigned long long kdesc0 = kdesc_base + ((unsigned long long)slot << 10);
          auto nxt = [&]() {
            if constexpr (XP == 432) mbar_wait(wbar_base + (next_slot << 3), ((unsigned)(residue + 1) >> 2) & 1u);
            else cp_wait<NSTAGE - 2>();
            conv_past(residue + 1, next_slot);
          };
          auto aqk = [&]() {
            if constexpr (XP == 432) { if (lane == 0) mbar_arrive(wbar_base + (slot << 3) + 32u); }
          };
          wg_tile_sc2<64, SLIDE, false, false>(kdesc0, vdesc6, qa, o, m0r, m1r, l0r, l1r, true, false, 0, hi, wlo, jr0, jr1, c, sl2, nxt, aqk);
                  }
          {

"""
_DD78 = r"""          const int tn = t + NSTAGE - 1;
          const int issue_slot = tn & (NSTAGE - 1);
          const int slot = t & (NSTAGE - 1);
          const int next_slot = (t + 1) & (NSTAGE - 1);
          const unsigned long long vdesc6 = vdesc_base + ((unsigned long long)(t & 1) << 10);
          wg_bar(1 + wg);
"""
_DD79 = r"""          const unsigned long long kdesc0 = kdesc_base + ((unsigned long long)slot << 10);
          auto nxt = [&]() {
            if constexpr (XP == 432) mbar_wait(wbar_base + (next_slot << 3), ((unsigned)(t + 1) >> 2) & 1u);
            else cp_wait<NSTAGE - 2>();
            conv_past(t + 1, next_slot);
          };
          auto aqk = [&]() {
            if constexpr (XP == 432) { if (lane == 0) mbar_arrive(wbar_base + (slot << 3) + 32u); }
          };
"""
_CUDA_KERNEL = ''.join((
    _DD0,
    r"""// One verify tile (v9) for warp (head, m-tile): S = Q K^T (e4m3 mma, K from the fp8 ring), online softmax with lazy
// rescale, then (after the CTA barrier that completes the shared f16 V tile) O += P V via ldmatrix.trans.
// NTL = 8-key n-tiles in this tile (8 for 64 past keys, 2 for the block's new keys).
template <int NTL>
DEVI void verify_tile(const unsigned kaddr, const unsigned vaddr, const unsigned (&qa)[2][4], float (&o)[8][4],
                      float& m0r, float& m1r, float& l0r, float& l1r, const bool interior, const bool is_new,
                      const int pos0, const int hi, const int wlo, const int jr0, const int jr1, const int c,
                      const float sl2) {
  constexpr float RESCALE_T = 8.0f;
  float sc[NTL][4];
#pragma unroll
  for (int nt = 0; nt < NTL; ++nt) {
#pragma unroll
    for (int e = 0; e < 4; ++e) sc[nt][e] = 0.f;
#pragma unroll
    for (int k2 = 0; k2 < 2; ++k2) {
      unsigned b0, b1;
      lds64(kaddr + nt * 8 * KROW + k2 * 32, b0, b1);
      mma_e4m3(sc[nt], qa[k2], b0, b1);
    }
  }
  if (!interior) {
#pragma unroll
    for (int nt = 0; nt < NTL; ++nt) {
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int kk = nt * 8 + c * 2 + e;
        bool w0, w1;
        if (is_new) {
          w0 = (kk < 8) && (kk <= jr0);
          w1 = (kk < 8) && (kk <= jr1);
        } else {
          const int pos = pos0 + kk;
          w0 = (pos < hi) && (pos >= wlo + jr0);
          w1 = (pos < hi) && (pos >= wlo + jr1);
        }
        if (!w0) sc[nt][e] = -INFINITY;
        if (!w1) sc[nt][2 + e] = -INFINITY;
      }
    }
  }
  float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
  for (int nt = 0; nt < NTL; ++nt) {
    mx0 = fmaxf(mx0, fmaxf(sc[nt][0], sc[nt][1]));
    mx1 = fmaxf(mx1, fmaxf(sc[nt][2], sc[nt][3]));
""",
    _DD1,
    r"""      o[nd][0] *= a0;
      o[nd][1] *= a0;
      o[nd][2] *= a1;
      o[nd][3] *= a1;
    }
  }
  const float nm0 = -m0r, nm1 = -m1r;
#pragma unroll
  for (int nt = 0; nt < NTL; ++nt) {
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      sc[nt][e] = fast_exp2(fmaf(sc[nt][e], sl2, nm0));
      sc[nt][2 + e] = fast_exp2(fmaf(sc[nt][2 + e], sl2, nm1));
      l0r += sc[nt][e];
      l1r += sc[nt][2 + e];
    }
  }
  unsigned pa[NTL / 2][4];
#pragma unroll
  for (int kq = 0; kq < NTL / 2; ++kq) {
    pa[kq][0] = f2_to_f16x2(sc[2 * kq][0], sc[2 * kq][1]);
    pa[kq][1] = f2_to_f16x2(sc[2 * kq][2], sc[2 * kq][3]);
    pa[kq][2] = f2_to_f16x2(sc[2 * kq + 1][0], sc[2 * kq + 1][1]);
    pa[kq][3] = f2_to_f16x2(sc[2 * kq + 1][2], sc[2 * kq + 1][3]);
  }
  __syncthreads();   // the shared f16 V tile is complete
#pragma unroll
  for (int kq = 0; kq < NTL / 2; ++kq) {
#pragma unroll
    for (int dp = 0; dp < 4; ++dp) {
      unsigned rv[4];
      ldsm_x4_trans(rv, vaddr + kq * 16 * VROW + dp * 32);
      mma_f16(o[2 * dp], pa[kq], rv[0], rv[1]);
      mma_f16(o[2 * dp + 1], pa[kq], rv[2], rv[3]);
    }
  }
}

// ---- wgmma (VM 3): one warpgroup per kv head, M = 64 rows (8 tokens x 8 q heads), A operands from registers
DEVI void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
DEVI void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
DEVI void wg_wait0() { asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory"); }
// smem matrix descriptor, 128B swizzle, LBO = SBO = 1024 B (8 rows x 128 B; LBO unused for one atom per row)
DEVI unsigned long long wg_desc(unsigned addr) {
  return (unsigned long long)((addr & 0x3FFFFu) >> 4) | (64ull << 16) | (64ull << 32) | (1ull << 62);
""",
    _DD2,
    r"""template <int L, int NSTAGE, int VM>
__global__ void __launch_bounds__(NTHR, 2) attn_fused(const AttnParams p) {
  // warp w: local kv head hh = w & 1, rest = w >> 1.  decode: key slice = rest (16 keys of each 64-key tile);
  // verify: m-tile = rest (16 rows = tokens 2*rest, 2*rest+1 x 8 q heads), all 64 keys.
  constexpr int KS = (L == 1) ? 4 : 1;          // key slices across warps
  constexpr int KW = BN / KS;                   // keys per warp per tile (16 or 64)
  constexpr int NTL = KW / 8;                   // S n-tiles per warp
  constexpr int HROWS = (L == 1) ? 16 : L * 8;  // rows per head in the q tile (decode padded to 16)
  constexpr int QIT = (2 * HROWS * 8 + NTHR - 1) / NTHR;
  constexpr int NEWROWS = (L == 1) ? 16 : (VM == 0 ? 64 : 16);   // key rows of the new-token tile that warps read
  constexpr int QD = 4;                         // page-index lookahead past the ring (tiles)

  extern __shared__ __align__(128) unsigned char smem_raw[];
  // VM 3 (wgmma): 1024-aligned base; K rows are 128 B with the 128B swizzle (chunk ^ row&7), no pad.
  constexpr int KR = (VM >= 3) ? 128 : KROW;                    // smem bytes per K / V row
  constexpr int STG = BN * KR * 2;                              // ring stage: K rows then V rows
  unsigned char* smem = smem_raw;
  if constexpr (VM >= 3) smem = smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u);
  unsigned char* ring = smem;                                  // NSTAGE * STG
  unsigned char* vh3 = ring + NSTAGE * STG;                    // VM 3: f16 V [2 heads][64 keys][128 B], 128B swizzle
  unsigned char* qs = (VM >= 3) ? vh3 + ((VM == 4 || VM == 6) ? 2 : 1) * 2 * BN * 128 : smem + NSTAGE * STAGE;   // [2][HROWS][64] e4m3
""",
    _DD3,
    r"""
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int g = lane >> 2;
  const int c = lane & 3;
  const int s = blockIdx.x;
  const int b = blockIdx.y;
  const int hg = blockIdx.z;
  const int h0 = hg * 2;
  const int hq = p.hq, hkv = p.hkv;
  const int qkv_w = (2 * hq + 2 * hkv) * HD;
  const int row_w = hkv * HD;
  const int page = 1 << p.page_shift;
  const bool last_split = (s == p.n_split - 1);

  // ---- 1. loads that need nothing: seq, raw queries, raw new k/v
  const int seq = __ldg(p.seq + b);
  uint4 qraw[QIT];
#pragma unroll
  for (int i = 0; i < QIT; ++i) {
    const int it = tid + i * NTHR;
    const int prow = it >> 3, pp = it & 7;
    const int hh = prow / HROWS, r = prow % HROWS;
    const int j = r >> 3, gq = r & 7;
    qraw[i] = make_uint4(0u, 0u, 0u, 0u);
    if (it < 2 * HROWS * 8 && r < L * 8)
      qraw[i] = __ldg(reinterpret_cast<const uint4*>(p.qkv + (size_t)(b * L + j) * qkv_w + ((h0 + hh) * 8 + gq) * HD + pp * 8));
  }
  const bool own_new = last_split && tid < 16 * L;
  const int nrow = tid >> 3, nj = nrow >> 1, nhh = nrow & 1, npp = tid & 7;
  uint4 kraw = make_uint4(0u, 0u, 0u, 0u), vraw = kraw;
  if (own_new) {
    const size_t base = (size_t)(b * L + nj) * qkv_w;
    kraw = __ldg(reinterpret_cast<const uint4*>(p.qkv + base + (hq + h0 + nhh) * HD + npp * 8));
    vraw = __ldg(reinterpret_cast<const uint4*>(p.qkv + base + (hq + hkv + h0 + nhh) * HD + npp * 8));
  }
  const float ksc = __ldg(p.ksc);
  const float vsc = __ldg(p.vsc);
  const int* ptb = p.pt + (size_t)b * p.pt_stride;

  // ---- 2. this CTA's past keys and the first page indices
  const int lo_all = p.window > 0 ? max(seq - (p.window - 1), 0) : 0;
  const int n_past = seq - lo_all;
  const int per = ((n_past + p.n_split - 1) / p.n_split + BN - 1) / BN * BN;
  const int lo = lo_all + s * per;
  const int hi = min(lo + per, seq);
  const int nt_past = hi > lo ? (hi - lo + BN - 1) / BN : 0;
  const int n_tiles = nt_past + (last_split ? 1 : 0);
  const int kl = tid >> 3;
  const int part = tid & 7;
  auto row_of = [&](int t, int k) -> int {
    const int pos = lo + t * BN + k;
    if (t >= nt_past || pos >= hi) return -1;
    const int pg = __ldg(ptb + (pos >> p.page_shift));
    return pg * page + (pos & (page - 1));
  };
  int r0[NSTAGE - 1], r1[NSTAGE - 1], q0[QD], q1[QD];
  if constexpr (!IDXS) {
#pragma unroll
    for (int t = 0; t < NSTAGE - 1; ++t) {
      r0[t] = row_of(t, kl);
      r1[t] = row_of(t, kl + 32);
    }
#pragma unroll
    for (int i = 0; i < QD; ++i) {
      q0[i] = row_of(NSTAGE - 1 + i, kl);
      q1[i] = row_of(NSTAGE - 1 + i, kl + 32);
    }
  }
  auto idx_issue = [&](int t) {     // page indices of tile t -> idxr[t % IDXD] (threads 0..BN-1, one key each)
    if (tid < BN) {
      const int pos = lo + t * BN + tid;
      const bool v = (t < nt_past) && (pos < hi);
      cp_async4(smem_u32(idxr + (t % IDXD) * BN + tid), ptb + (v ? (pos >> p.page_shift) : 0), v);
    }
  };
  auto ridx = [&](int t, int k) -> int {   // flat row of key k of tile t from the index ring (-1 = none)
    const int pos = lo + t * BN + k;
    if (t >= nt_past || pos >= hi) return -1;
    return idxr[(t % IDXD) * BN + k] * page + (pos & (page - 1));
  };
  float4 qcos[QIT], qsin[QIT], kcos, ksin;
  if (p.rope) {
#pragma unroll
    for (int i = 0; i < QIT; ++i) {
      const int it = tid + i * NTHR;
      const int r = (it >> 3) % HROWS, pp = it & 7;
      const int pos = min(seq + (r >> 3), p.tmax - 1);
      qcos[i] = __ldg(reinterpret_cast<const float4*>(p.cos_t + (size_t)pos * 32 + pp * 4));
      qsin[i] = __ldg(reinterpret_cast<const float4*>(p.sin_t + (size_t)pos * 32 + pp * 4));
    }
    const int pos = min(seq + nj, p.tmax - 1);
    kcos = __ldg(reinterpret_cast<const float4*>(p.cos_t + (size_t)pos * 32 + npp * 4));
    ksin = __ldg(reinterpret_cast<const float4*>(p.sin_t + (size_t)pos * 32 + npp * 4));
  }

  // ---- 3. start the ring (all threads: 4 x 16 B per tile)
  auto issue = [&](int t, int ra, int rb) {
    if (t < nt_past) {
      const unsigned dk0 = smem_u32(ring + (t % NSTAGE) * STG);
      const unsigned dv = dk0 + BN * KR + part * 16;
      const size_t off = (size_t)h0 * HD + part * 16;
      const size_t oa = (size_t)(ra >= 0 ? ra : 0) * row_w + off;
      const size_t ob = (size_t)(rb >= 0 ? rb : 0) * row_w + off;
      const int ch0 = (VM >= 3) ? (part ^ (kl & 7)) : part;    // (kl + 32) & 7 == kl & 7
      cp_async16(dk0 + kl * KR + ch0 * 16, p.kc + oa, ra >= 0);
      cp_async16(dk0 + (kl + 32) * KR + ch0 * 16, p.kc + ob, rb >= 0);
      cp_async16(dv + kl * KR, p.vc + oa, ra >= 0);
      cp_async16(dv + (kl + 32) * KR, p.vc + ob, rb >= 0);
    }
    cp_commit();
  };
  // VM 6: warpgroup wg loads only its kv head's 64-byte half of every K/V row (thread i: rows i>>2 and +32,
  // 16-byte chunk 4 wg + (i & 3)), keeps its own page-index ring, converts the V bytes it copied itself.
  const int i6 = tid & 127, wg6 = tid >> 7;
  const int r6 = i6 >> 2, part6 = 4 * wg6 + (i6 & 3);
  int* idx6 = idxr + wg6 * IDXD * BN;
  auto idx6_issue = [&](int t) {
    if (i6 < BN) {
      const int pos = lo + t * BN + i6;
      const bool v = (t < nt_past) && (pos < hi);
      cp_async4(smem_u32(idx6 + (t % IDXD) * BN + i6), ptb + (v ? (pos >> p.page_shift) : 0), v);
    }
  };
  auto issue6 = [&](int t) {
    if (t < nt_past) {
      const unsigned dk0 = smem_u32(ring + (t % NSTAGE) * STG);
      const size_t off = (size_t)h0 * HD + part6 * 16;
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        const int rr = r6 + 32 * u;
        const int pos = lo + t * BN + rr;
        const bool v = pos < hi;
        const int row = v ? idx6[(t % IDXD) * BN + rr] * page + (pos & (page - 1)) : 0;
        cp_async16(dk0 + rr * 128 + ((part6 ^ (rr & 7)) << 4), p.kc + (size_t)row * row_w + off, v);
        cp_async16(dk0 + BN * 128 + rr * 128 + part6 * 16, p.vc + (size_t)row * row_w + off, v);
      }
    }
  };
  if constexpr (VM == 6) {
    for (int t = 0; t < NSTAGE - 1 + IDXL; ++t) idx6_issue(t);
    cp_commit();
    cp_async_wait_all();
    wg_bar(1 + wg6);
#pragma unroll
    for (int t = 0; t < NSTAGE - 1; ++t) {
      issue6(t);
      cp_commit();
    }
  } else if constexpr (IDXS) {
    for (int t = 0; t < NSTAGE - 1 + IDXL; ++t) idx_issue(t);
    cp_commit();
    cp_async_wait_all();
    __syncthreads();
#pragma unroll
    for (int t = 0; t < NSTAGE - 1; ++t) issue(t, ridx(t, kl), ridx(t, kl + 32));
  } else {
#pragma unroll
    for (int t = 0; t < NSTAGE - 1; ++t) issue(t, r0[t], r1[t]);
  }
  if (last_split) {   // zero the new-token tile (rows >= L must not hold NaN patterns)
    uint4* z4 = reinterpret_cast<uint4*>(newst);
    for (int i = tid; i < 2 * NEWROWS * KR / 16; i += NTHR) z4[i] = make_uint4(0u, 0u, 0u, 0u);
  }

  // ---- 4. queries: RMS-norm (+ RoPE), E4M3, into qs[hh][r][64]; rows r = j * 8 + gq
#pragma unroll
  for (int i = 0; i < QIT; ++i) {
    const int it = tid + i * NTHR;
    const int prow = it >> 3, pp = it & 7;
    const int hh = prow / HROWS, r = prow % HROWS;
    float x[8];
    const unsigned w4[4] = {qraw[i].x, qraw[i].y, qraw[i].z, qraw[i].w};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      x[2 * k] = __uint_as_float(w4[k] << 16);
      x[2 * k + 1] = __uint_as_float(w4[k] & 0xffff0000u);
    }
    float ss = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) ss += x[k] * x[k];
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    float rn = rsqrtf(ss * (1.0f / HD) + 1e-5f);
    if (p.dbg & 1) rn = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) x[k] *= rn;
    if (p.rope) {
      const float cv[4] = {qcos[i].x, qcos[i].y, qcos[i].z, qcos[i].w};
      const float sv[4] = {qsin[i].x, qsin[i].y, qsin[i].z, qsin[i].w};
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float e = x[2 * k], o = x[2 * k + 1];
        x[2 * k] = e * cv[k] - o * sv[k];
        x[2 * k + 1] = e * sv[k] + o * cv[k];
      }
    }
    const unsigned q01 = f2_to_e4m3x2(x[0], x[1]), q23 = f2_to_e4m3x2(x[2], x[3]);
    const unsigned q45 = f2_to_e4m3x2(x[4], x[5]), q67 = f2_to_e4m3x2(x[6], x[7]);
    if (it < 2 * HROWS * 8) {
      if constexpr (VM == 4) {   // [64 rows][128 B = head 0 | head 1], 128B swizzle (as K): A operand from smem
        const int ob = hh * HD + pp * 8;
        *reinterpret_cast<uint2*>(qs + r * 128 + ((((ob >> 4) ^ (r & 7)) << 4) | (ob & 15))) =
            make_uint2(q01 | (q23 << 16), q45 | (q67 << 16));
      } else {
        *reinterpret_cast<uint2*>(qs + (hh * HROWS + r) * 64 + pp * 8) = make_uint2(q01 | (q23 << 16), q45 | (q67 << 16));
      }
    }
  }

""",
    _DD4,
    r"""#pragma unroll
    for (int k = 0; k < 8; ++k) {    // the reference quantizes x / scale
      x[k] = __fdiv_rn(x[k], ksc);
      v[k] = __fdiv_rn(v[k], vsc);
    }
    kn0 = f2_to_e4m3x2(x[0], x[1]) | ((unsigned)f2_to_e4m3x2(x[2], x[3]) << 16);
    kn1 = f2_to_e4m3x2(x[4], x[5]) | ((unsigned)f2_to_e4m3x2(x[6], x[7]) << 16);
    vn0 = f2_to_e4m3x2(v[0], v[1]) | ((unsigned)f2_to_e4m3x2(v[2], v[3]) << 16);
    vn1 = f2_to_e4m3x2(v[4], v[5]) | ((unsigned)f2_to_e4m3x2(v[6], v[7]) << 16);
    if (own_new) {
      const long long rowc = p.loc[b * L + nj];
      const size_t off = (size_t)rowc * row_w + (h0 + nhh) * HD + npp * 8;
      *reinterpret_cast<uint2*>(p.kc + off) = make_uint2(kn0, kn1);
      *reinterpret_cast<uint2*>(p.vc + off) = make_uint2(vn0, vn1);
    }
  }
  if constexpr (VM == 4) fence_async_smem();   // q tile -> async proxy (wgmma A operand)
  __syncthreads();
""",
    _DD5,
    r"""  // claude-attn-fix (10-23): one more CTA barrier, last split only (CTA-uniform). own_new = warpgroup 0 stores
  // both heads' new-token rows just above; the VM 6/11/12/23 loops sync only their own warpgroup and convert V
  // before their first barrier, so without this the rows had no barrier between store and load (racecheck
  // attn_fused<8,2,6> +0x4a40 STS.64 / +0x50d0 LDS.128; synccheck: verify 1 full rel L2 0.14 > bound 0.10).
  // wgmma (async proxy) reads of the K rows: every thread runs fence.proxy.async after this barrier and before
  // each wgmma (loop), which completes store -> barrier -> fence -> wgmma.
  if constexpr (KR == 128) {
""",
    _DD6,
    '  const int wlo = (p.window > 0) ? seq - (p.window - 1) : -0x3fffffff;\n',
    _DD7,
    _DD8,
    r"""      atomicAdd(dst + 0, a0);
      atomicAdd(dst + 1, a1);
      atomicAdd(dst + 2, a2);
      atomicAdd(dst + 3, a3);
      if (d4 == 0) atomicAdd(p.wsl + wrow, lsum);
    }
  } else if constexpr (VM == 0) {
    // ================= verify: warp = (head hh, m-tile rest): rows 16*rest.. = tokens 2rest, 2rest+1 x 8 heads
    const int mt = rest;
    unsigned qa[2][4];
#pragma unroll
    for (int k2 = 0; k2 < 2; ++k2) {
      const unsigned base = smem_u32(qs + (hh * HROWS + mt * 16) * 64 + k2 * 32 + c * 8);
      lds64(base + g * 64, qa[k2][0], qa[k2][2]);
      lds64(base + (g + 8) * 64, qa[k2][1], qa[k2][3]);
    }
    const int jr0 = 2 * mt, jr1 = 2 * mt + 1;
    float o[8][4];
#pragma unroll
    for (int nd = 0; nd < 8; ++nd)
#pragma unroll
      for (int e = 0; e < 4; ++e) o[nd][e] = 0.f;
    float m0r = NEG_BIG, m1r = NEG_BIG, l0r = 0.f, l1r = 0.f;

    for (int t = 0; t < n_tiles; ++t) {
      cp_wait<NSTAGE - 2>();
      __syncthreads();
      if constexpr (IDXS) {
        const int tn = t + NSTAGE - 1;
        const int ra = ridx(tn, kl), rb = ridx(tn, kl + 32);
        idx_issue(tn + IDXL);
""",
    _DD9,
    _DD10,
    r"""        atomicAdd(p.ws + wr0 * HD + dim, o[nd][e] * f0 * vsc);
        atomicAdd(p.ws + wr1 * HD + dim, o[nd][2 + e] * f1 * vsc);
      }
    }
    if (c == 0) {
      atomicAdd(p.wsl + wr0, l0 * f0);
      atomicAdd(p.wsl + wr1, l1 * f1);
    }
  } else if constexpr (VM < 3) {
    // ================= verify v9: warp = (head hh, m-tile mt) as above; the V tile is converted to f16 ONCE per tile
    // into vh (shared by the 4 m-tile warps of each head), PV reads it with ldmatrix.trans.
    const int mt = rest;
    unsigned qa[2][4];
#pragma unroll
    for (int k2 = 0; k2 < 2; ++k2) {
      const unsigned base = smem_u32(qs + (hh * HROWS + mt * 16) * 64 + k2 * 32 + c * 8);
      lds64(base + g * 64, qa[k2][0], qa[k2][2]);
      lds64(base + (g + 8) * 64, qa[k2][1], qa[k2][3]);
    }
    const int jr0 = 2 * mt, jr1 = 2 * mt + 1;
    float o[8][4];
#pragma unroll
    for (int nd = 0; nd < 8; ++nd)
#pragma unroll
      for (int e = 0; e < 4; ++e) o[nd][e] = 0.f;
    float m0r = NEG_BIG, m1r = NEG_BIG, l0r = 0.f, l1r = 0.f;
    unsigned char* vh = newst + 2 * NEWROWS * KROW;   // f16 V [BN keys][VROW]: head 0 dims | head 1 dims
    const unsigned vaddr = smem_u32(vh) + ((vmat & 1) * 8 + vr) * VROW + hh * 128 + (vmat >> 1) * 16;

    for (int t = 0; t < n_tiles; ++t) {
      cp_wait<NSTAGE - 2>();
      __syncthreads();
      if constexpr (IDXS) {
        const int tn = t + NSTAGE - 1;
        const int ra = ridx(tn, kl), rb = ridx(tn, kl + 32);
        idx_issue(tn + IDXL);
""",
    _DD9,
    '      if (p.dbg & 2) continue;\n',
    _DD11,
    r"""    const float e0 = fast_exp2(m0r - LSE_REF), e1 = fast_exp2(m1r - LSE_REF);
    const float vs = vsc * (VM == 2 ? 256.f : 1.f);   // VM 2 holds V * 2^-8
    const float f0 = e0 * vs, f1 = e1 * vs;
    const size_t wr0 = (size_t)(b * L + jr0) * hq + (h0 + hh) * 8 + g;
    const size_t wr1 = (size_t)(b * L + jr1) * hq + (h0 + hh) * 8 + g;
#pragma unroll
    for (int nd = 0; nd < 8; ++nd) {
      const int dim = 8 * nd + 2 * c;
      atomicAdd(reinterpret_cast<float2*>(p.ws + wr0 * HD + dim), make_float2(o[nd][0] * f0, o[nd][1] * f0));
      atomicAdd(reinterpret_cast<float2*>(p.ws + wr1 * HD + dim), make_float2(o[nd][2] * f1, o[nd][3] * f1));
    }
    if (c == 0) {
      atomicAdd(p.wsl + wr0, l0 * e0);
      atomicAdd(p.wsl + wr1, l1 * e1);
    }
  } else {
    // ================= verify VM 3 (wgmma): warpgroup wg = kv head, warp w4 of it = rows 16 w4.. (tokens 2w4, 2w4+1)
    const int wg = warp >> 2;
    const int w4 = warp & 3;
    unsigned qa[2][4];                 // e4m3 A fragments, natural dim order (K is read by wgmma unpermuted)
    if constexpr (VM != 4) {
#pragma unroll
      for (int k2 = 0; k2 < 2; ++k2) {
        const unsigned base = smem_u32(qs + (wg * HROWS + w4 * 16) * 64 + k2 * 32 + c * 4);
        qa[k2][0] = lds32(base + g * 64);
        qa[k2][1] = lds32(base + (g + 8) * 64);
        qa[k2][2] = lds32(base + g * 64 + 16);
        qa[k2][3] = lds32(base + (g + 8) * 64 + 16);
      }
    }
    const unsigned long long qdesc0 = wg_desc(smem_u32(qs) + wg * HD);   // VM 4: Q rows as K rows
    const int jr0 = 2 * w4, jr1 = 2 * w4 + 1;
    float o[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) o[i] = 0.f;
    float m0r = NEG_BIG, m1r = NEG_BIG, l0r = 0.f, l1r = 0.f;
    constexpr bool DB = (VM == 4);     // double-buffered f16 V; PV(t-1) issued with QK(t), 1 CTA barrier per tile
    unsigned pp[4][4];                 // VM 4: P of the previous tile (f16 A fragments), pk of its k16 chunks
    int pk = 0;
    unsigned long long vprev = 0;

    if constexpr (VM == 6) {
      for (int t = 0; t < n_tiles; ++t) {
        // this head's f16 V [64 keys][128 B] (128B swizzle), double-buffered: PV(t-2) is retired by every warp
        // of the warpgroup before barrier t-1, so tile t may overwrite its buffer before barrier t
        unsigned char* vb6 = vh3 + ((t & 1) * 2 + wg) * BN * 128;
        const unsigned long long vdesc6 = wg_desc(smem_u32(vb6));
        cp_wait<NSTAGE - 2>();                             // this thread's copies of tile t have landed
        const bool is_new = (t >= nt_past);
        const unsigned char* kst = is_new ? newst : ring + (t % NSTAGE) * STG;
        const unsigned char* vst = kst + (is_new ? NEWROWS : BN) * KR;
#pragma unroll
        for (int u = 0; u < 2; ++u) {                      // convert the V bytes this thread copied (16 fp8 per row)
          const int rr = r6 + 32 * u;
          if (!is_new || rr < NEWROWS) {
            const uint4 w = *reinterpret_cast<const uint4*>(vst + rr * KR + part6 * 16);
            uint4 h0v, h1v;
            cvt_v4(w.x, h0v.x, h0v.y);
            cvt_v4(w.y, h0v.z, h0v.w);
            cvt_v4(w.z, h1v.x, h1v.y);
            cvt_v4(w.w, h1v.z, h1v.w);
            const int ch = 2 * (part6 & 3);
            *reinterpret_cast<uint4*>(vb6 + rr * 128 + ((ch ^ (rr & 7)) << 4)) = h0v;
            *reinterpret_cast<uint4*>(vb6 + rr * 128 + (((ch + 1) ^ (rr & 7)) << 4)) = h1v;
          }
        }
        if (!(p.dbg & 16)) fence_async_smem();             // cp.async K + converted V -> async proxy (wgmma)
        wg_bar(1 + wg);                                    // this head's K(t) and V(t) are complete
        issue6(t + NSTAGE - 1);                            // into tile t-1's slot halves (retired by this warpgroup)
        idx6_issue(t + NSTAGE - 1 + IDXL);
        cp_commit();
        if (p.dbg & 2) continue;
        const int pos0 = is_new ? seq : lo + t * BN;
        const unsigned long long kdesc0 = wg_desc(smem_u32(kst) + wg * HD);
        const bool interior = !is_new && (pos0 + BN <= hi) && (pos0 >= wlo + L - 1);
        if (is_new)
          wg_tile<16, true, false>(kdesc0, vdesc6, qa, o, m0r, m1r, l0r, l1r, false, true, pos0, hi, wlo, jr0, jr1, c, sl2);
        else
          wg_tile<64, true, false>(kdesc0, vdesc6, qa, o, m0r, m1r, l0r, l1r, interior, false, pos0, hi, wlo, jr0, jr1, c,
                                   sl2);
      }
    } else
""",
    _DD12,
    r"""      atomicAdd(reinterpret_cast<float2*>(p.ws + wr0 * HD + dim), make_float2(o[4 * nd] * f0, o[4 * nd + 1] * f0));
      atomicAdd(reinterpret_cast<float2*>(p.ws + wr1 * HD + dim), make_float2(o[4 * nd + 2] * f1, o[4 * nd + 3] * f1));
    }
    if (c == 0) {
      atomicAdd(p.wsl + wr0, l0 * e0);
      atomicAdd(p.wsl + wr1, l1 * e1);
    }
  }
  __threadfence();
  __syncthreads();
  if (tid == 0) {
    const unsigned done = atomicAdd(p.cnt + b * (hkv / 2) + hg, 1u);
    s_last = (done == (unsigned)(p.n_split - 1));
  }
  __syncthreads();
  if (!s_last) return;
  __threadfence();
  // ---- 9. finalize (b, hg): rows (token j, 16 q heads), 8 threads per row, 8 dims each
  for (int it = tid; it < L * 16 * 8; it += NTHR) {
    const int row = it >> 3, pp = it & 7;
    const int j = row >> 4, ql = row & 15;
    const int qh = h0 * 8 + ql;
    const size_t wrow = (size_t)(b * L + j) * hq + qh;
    const uint4 graw = __ldg(reinterpret_cast<const uint4*>(p.qkv + (size_t)(b * L + j) * qkv_w + (hq + 2 * hkv) * HD + qh * HD + pp * 8));
    float* src = p.ws + wrow * HD + pp * 8;
    float y[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) y[i] = atomicExch(src + i, 0.f);
    float l = 0.f;
    if (pp == 0) l = atomicExch(p.wsl + wrow, 0.f);
    l = __shfl_sync(0xffffffffu, l, lane & ~7);
    const float inv_l = 1.f / l;
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) { y[i] *= inv_l; ss += y[i] * y[i]; }
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    const float rn = rsqrtf(ss * (1.0f / HD) + 1e-5f);
    const unsigned gw[4] = {graw.x, graw.y, graw.z, graw.w};
    unsigned ow[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float g0 = __uint_as_float(gw[i] << 16), g1 = __uint_as_float(gw[i] & 0xffff0000u);
      const float s0 = 1.f / (1.f + __expf(-g0)), s1 = 1.f / (1.f + __expf(-g1));
      ow[i] = f2_to_bf16x2(y[2 * i] * rn * s0, y[2 * i + 1] * rn * s1);
    }
    *reinterpret_cast<uint4*>(p.out + (size_t)(b * L + j) * hq * HD + qh * HD + pp * 8) = make_uint4(ow[0], ow[1], ow[2], ow[3]);
  }
  if (tid == 0) p.cnt[b * (hkv / 2) + hg] = 0u;
}

""",
    _DD13,
))

_CUDA_WRAP = ''.join((
    _DD14,
    '  attn_fused<L, NS, VM><<<grid, NTHR, smem, st>>>(prm);\n',
    _DD15,
    r"""#ifndef OKC_LAB_VARIANTS
  // production build: only the frozen kernels (decode: smem index ring; verify: wgmma VM6, 3 stages)
  if (L == 1) attn_launch_t<1, 3, 1>(prm, grid, st);
  else attn_launch_t<8, 3, 6>(prm, grid, st);
#else
  if (L == 1) {
    if (vm == 1) attn_launch_t<1, 3, 1>(prm, grid, st);      // decode with the smem page-index ring
    else if (nstage == 4) attn_launch_t<1, 4, 0>(prm, grid, st); else attn_launch_t<1, 3, 0>(prm, grid, st);
  } else if (vm == 0) {
    attn_launch_t<8, 3, 0>(prm, grid, st);
  } else if (vm == 1) {
    if (nstage == 4) attn_launch_t<8, 4, 1>(prm, grid, st); else attn_launch_t<8, 3, 1>(prm, grid, st);
  } else if (vm == 2) {
    if (nstage == 4) attn_launch_t<8, 4, 2>(prm, grid, st); else attn_launch_t<8, 3, 2>(prm, grid, st);
  } else if (vm == 3) {
    if (nstage == 4) attn_launch_t<8, 4, 3>(prm, grid, st); else attn_launch_t<8, 3, 3>(prm, grid, st);
  } else if (vm == 5) {
    if (nstage == 4) attn_launch_t<8, 4, 5>(prm, grid, st); else attn_launch_t<8, 3, 5>(prm, grid, st);
  } else if (vm == 6) {
    if (nstage == 4) attn_launch_t<8, 4, 6>(prm, grid, st); else attn_launch_t<8, 3, 6>(prm, grid, st);
  } else {
    if (nstage == 4) attn_launch_t<8, 4, 4>(prm, grid, st); else attn_launch_t<8, 3, 4>(prm, grid, st);
  }
#endif
}
""",
))

_CUDA_DECL = r"""
void attn_run(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq,
              torch::Tensor loc, torch::Tensor ksc, torch::Tensor vsc, torch::Tensor cos_t, torch::Tensor sin_t,
              torch::Tensor out, torch::Tensor ws, torch::Tensor wsl, torch::Tensor cnt, int64_t L, int64_t n_split,
              int64_t hq, int64_t hkv, int64_t page_shift, int64_t window, int64_t rope, double scale_log2,
              int64_t nstage, int64_t dbg, int64_t vm);
"""

_CUDA = {}


def _cuda_mod():
    if "mod" not in _CUDA:
        os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
        t0 = time.time()
        try:
            _CUDA["mod"] = load_inline(
                name="okc_attn_fused_v11" + ("_lab" if LAB else ""), cpp_sources=_CUDA_DECL,
                cuda_sources="#include <torch/extension.h>\n#include <ATen/cuda/CUDAContext.h>\n" + _CUDA_KERNEL + _CUDA_WRAP,
                functions=["attn_run"], verbose=False,
                extra_cuda_cflags=["-O3", "-std=c++20"] + (["-DOKC_LAB_VARIANTS"] if LAB else []))
            print("[lab] " + json.dumps({"cuda_attn_build_s": round(time.time() - t0, 1)}), flush=True)
        except Exception as e:  # noqa: BLE001
            _CUDA["mod"] = None
            print("[lab] " + json.dumps({"cuda_attn_build_error": f"{type(e).__name__}: {str(e)[-3000:]}"}), flush=True)
    return _CUDA["mod"]


def _cuda_ok(cfg, page):
    return (cfg["q_len"] in (1, 8) and cfg["head_dim"] == 64 and cfg["num_kv_heads"] % 2 == 0
            and cfg["num_q_heads"] == 8 * cfg["num_kv_heads"] and page & (page - 1) == 0)


def _cuda_plan(cfg, max_len, over=None):
    batch, length, window = cfg["batch"], cfg["q_len"], cfg["window"]
    keys = min(max_len, window) if window else max_len
    ctas = 396 if length == 1 else 264
    vm = DECODE_VM if length == 1 else VERIFY_VM
    nstage = 4 if vm in (3, 4, 5) else 3   # VM 6 at 4 stages exceeds 2 CTAs/SM of smem (E-A6: 400 us)
    if over:
        ctas = over.get("ctas", ctas)
        nstage = over.get("ns", nstage)
        vm = over.get("vm", vm)
    groups = batch * (cfg["num_kv_heads"] // 2)
    tiles = triton.cdiv(keys, 64)
    split = max(1, min(tiles, ctas // groups))
    if over and "split" in over:
        split = over["split"]
    return split, nstage, vm


def _run_cuda(data, over=None):
    cfg = data["config"]
    batch, length = cfg["batch"], cfg["q_len"]
    hq, hkv, d, page = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"], cfg["page_size"]
    qkv = data["qkv"]
    if not qkv.is_contiguous():
        qkv = qkv.contiguous()
    pt = data["page_table"]
    split, nstage, vm = _cuda_plan(cfg, pt.shape[1] * page, over)
    device = qkv.device
    ws, wsl, cnt = _workspace(device)
    theta = cfg["rope_theta"]
    cos_t, sin_t = _rope_table(theta if theta else 500000.0, d, device)
    out = torch.empty((batch, length, hq * d), dtype=torch.bfloat16, device=device)
    _CUDA["mod"].attn_run(qkv, data["k_cache"], data["v_cache"], pt, data["seq_lens"], data["cache_loc"],
                          data["k_scale"], data["v_scale"], cos_t, sin_t, out, ws, wsl, cnt, length, split, hq, hkv,
                          page.bit_length() - 1, cfg["window"], 1 if theta else 0,
                          float(cfg["sm_scale"]) * LOG2E * float(cfg["qk_scale_factor"]), nstage,
                          (over or {}).get("dbg", 0), vm)
    return out


_SGL = {}


def _sglang_path(data):
    """SGLang's own kernels (FusedQKNorm, store_cache, FA3, rms_norm_gate), used where our kernel is not
    faster yet: verify blocks on full layers at batch >= 16."""
    cfg = data["config"]
    batch, length = cfg["batch"], cfg["q_len"]
    hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    tokens = batch * length
    qkv = data["qkv"].view(tokens, -1)
    key = (hq, hkv, d)
    if key not in _SGL:
        _SGL[key] = FusedQKNorm(head_dim=d, num_q_heads=hq, num_kv_heads=hkv, eps=RMS_EPS)
    q, k = _SGL[key](qkv)
    v = qkv[:, (hq + hkv) * d:(hq + 2 * hkv) * d]
    kc, vc = data["k_cache"], data["v_cache"]
    scaled = cfg["kv_scale"] != 1.0
    k = k.reshape(tokens, hkv * d)
    if scaled:
        k, v = k / data["k_scale"], v / data["v_scale"]
    store_cache(k.to(FP8).view(torch.uint8), v.to(FP8).view(torch.uint8),
                kc.view(-1, hkv * d).view(torch.uint8), vc.view(-1, hkv * d).view(torch.uint8),
                data["cache_loc"], reserved_skip_index=-1)
    descale = {}
    if scaled:
        descale = dict(k_descale=data["k_scale"].reshape(1, 1).expand(batch, hkv),
                       v_descale=data["v_scale"].reshape(1, 1).expand(batch, hkv))
    out = flash_attn_with_kvcache(
        q=q.view(tokens, hq, d).to(FP8), k_cache=kc, v_cache=vc, page_table=data["page_table"],
        cache_seqlens=data["cache_seqlens"], cu_seqlens_q=data["cu_seqlens_q"], max_seqlen_q=length,
        softmax_scale=cfg["sm_scale"] * cfg["qk_scale_factor"], causal=True, window_size=(-1, -1),
        scheduler_metadata=data["scheduler_metadata"], **descale)
    if isinstance(out, tuple):
        out = out[0]
    o = rms_norm_gate(out.reshape(tokens, hq * d).to(torch.bfloat16), qkv[:, (hq + 2 * hkv) * d:], None,
                      head_dim=d, eps=RMS_EPS, has_norm=True)
    return o.view(batch, length, hq * d)


def _use_sglang(cfg):
    return cfg["q_len"] > 1 and not cfg["window"] and cfg["batch"] >= 16 and cfg["num_q_heads"] == 16


def _use_cuda(cfg, max_len):
    """CUDA kernel where it measured fastest (Modal lab modal-20261023T000254): decode steps on full layers
    with long total context (d16 full 115 vs Triton 134 us, d32 full 211 vs 251)."""
    if not (USE_CUDA and _CUDA.get("mod") is not None and _cuda_ok(cfg, cfg["page_size"])):
        return False
    if cfg["q_len"] == 1:
        return not cfg["window"] and cfg["batch"] * max_len >= 8 * 65536
    if cfg["window"]:
        return False
    return FORCE_VERIFY_CUDA or cfg["batch"] * max_len >= VERIFY_CUDA_KEYS


def kernel_fn(data: Inputs) -> torch.Tensor:
    cfg = data["config"]
    if cfg["window"] and cfg["q_len"] == 8:
        return _run_slabs(data)
    if SLAB_ROUTES and cfg["q_len"] in (1, 8) and (cfg["batch"] == 1 if not cfg["window"] else
                                                   (cfg["q_len"] == 1 and cfg["batch"] <= 4)):
        return _run_slabs(data, 264)   # E-A8: d1 sliding 9.0 -> 6.7 us, d4 10.7 -> 7.7, d1 full 17.0 -> 15.9, v1 full 24.4 -> 22.2
    if _use_cuda(cfg, data["page_table"].shape[1] * cfg["page_size"]):
        return _run_cuda(data)
    if _use_sglang(cfg):
        return _sglang_path(data)
    return _run(data)


# ---------------------------------------------------------------- lab (import time, synthetic inputs)

class _Lab:
    def __init__(self, reps=20):
        self.reps = reps
        self.flush = torch.zeros(64 * 1024 * 1024, device="cuda", dtype=torch.float32)
        self.sink = torch.zeros((), device="cuda", dtype=torch.float32)
        tiny = torch.zeros(16, device="cuda")
        self.overhead = 0.0
        one = self.time(lambda: tiny.add_(1.0), reps=40)
        two = self.time(lambda: (tiny.add_(1.0), tiny.add_(1.0)), reps=40)
        self.kernel_cost = two - one
        self.overhead = one - self.kernel_cost

    def time(self, fn, reps=None):
        reps = reps or self.reps
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(2):
                fn()
        torch.cuda.current_stream().wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            fn()
        ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(reps)]
        for a, b in ev:
            torch.sum(self.flush, dim=0, out=self.sink)
            a.record()
            graph.replay()
            b.record()
        torch.cuda.synchronize()
        ts = sorted(a.elapsed_time(b) * 1e3 for a, b in ev)
        del graph
        return ts[len(ts) // 2] - self.overhead


def _synth(batch, ctx, q_len, layer, page=1, hq=16, hkv=2, spread="agentic", seed=0):
    dev = "cuda"
    g = torch.Generator(device=dev).manual_seed(seed)
    if spread == "agentic":
        u = torch.rand((batch,), generator=g, device=dev)
        longest = math.ceil(ctx * 1.075)
        seq = (ctx * (1 + 0.075 * (2 * u - 1))).long().clamp(1, longest)
    else:
        longest = ctx
        seq = torch.full((batch,), ctx, dtype=torch.long, device=dev)
    max_pages = (longest + q_len + page - 1) // page
    total = batch * max_pages
    pt = torch.randperm(total, generator=g, device=dev).to(torch.int32).view(batch, max_pages).contiguous()
    caches = []
    for _ in range(2):
        cch = torch.empty((total, page, hkv, 64), dtype=FP8, device=dev)
        flat = cch.view(-1)
        step = 1 << 26
        for at in range(0, flat.numel(), step):
            n = min(step, flat.numel() - at)
            flat[at:at + n] = torch.randn((n,), generator=g, device=dev).to(FP8)
        caches.append(cch)
    qkv = torch.randn((batch, q_len, (2 * hq + 2 * hkv) * 64), generator=g, device=dev).to(torch.bfloat16)
    positions = (seq[:, None] + torch.arange(q_len, device=dev)).reshape(-1)
    pos = positions.view(batch, q_len)
    cache_loc = (torch.gather(pt.long(), 1, pos // page) * page + pos % page).reshape(-1)
    cache_seqlens = (seq + q_len).to(torch.int32)
    cu = torch.arange(0, batch * q_len + 1, q_len, dtype=torch.int32, device=dev)
    sched = None
    if layer == "full" and q_len == 1:
        try:
            sched = get_scheduler_metadata(
                batch_size=batch, max_seqlen_q=1, max_seqlen_k=int(cache_seqlens.max()), num_heads=hq,
                num_heads_k=hkv, headdim=64, cache_seqlens=cache_seqlens, qkv_dtype=FP8, cu_seqlens_q=cu,
                page_size=page, causal=True, num_splits=0)
        except Exception:  # noqa: BLE001
            sched = None
    one = torch.ones((), dtype=torch.float32, device=dev)
    return {
        "qkv": qkv, "positions": positions, "cache_loc": cache_loc, "cache_seqlens": cache_seqlens,
        "cu_seqlens_q": cu, "scheduler_metadata": sched, "k_cache": caches[0], "v_cache": caches[1],
        "k_scale": one, "v_scale": one.clone(), "page_table": pt, "seq_lens": seq.to(torch.int32),
        "config": {"batch": batch, "q_len": q_len, "num_q_heads": hq, "num_kv_heads": hkv, "head_dim": 64,
                   "page_size": page, "window": 2048 if layer == "sliding" else 0,
                   "rope_theta": 500000.0 if layer == "sliding" else 0.0,
                   "qk_scale_factor": 5.4730064863875, "sm_scale": 0.125, "kv_scale": 1.0},
    }


@triton.jit
def _gather_kernel(kc_ptr, vc_ptr, pt_ptr, out_ptr, n_per, pt_stride, seq_ptr,
                   ROW_W: tl.constexpr, COLS: tl.constexpr, TWO: tl.constexpr, BLOCK_N: tl.constexpr):
    s = tl.program_id(0)
    b = tl.program_id(1)
    seq = tl.load(seq_ptr + b)
    nn = tl.arange(0, BLOCK_N)
    cc = tl.arange(0, COLS)
    acc = tl.zeros([BLOCK_N, COLS], tl.float32)
    lo = s * n_per
    hi = tl.minimum(lo + n_per, seq)
    for start in range(lo, hi, BLOCK_N):
        pos = start + nn
        ok = pos < hi
        row = tl.load(pt_ptr + b * pt_stride + pos, mask=ok, other=0).to(tl.int64)
        k = tl.load(kc_ptr + row[:, None] * ROW_W + cc[None, :], mask=ok[:, None], other=0.0)
        v = tl.load(vc_ptr + row[:, None] * ROW_W + cc[None, :], mask=ok[:, None], other=0.0)
        acc += k.to(tl.float32) + v.to(tl.float32)
        if TWO:
            k2 = tl.load(kc_ptr + row[:, None] * ROW_W + COLS + cc[None, :], mask=ok[:, None], other=0.0)
            v2 = tl.load(vc_ptr + row[:, None] * ROW_W + COLS + cc[None, :], mask=ok[:, None], other=0.0)
            acc += k2.to(tl.float32) + v2.to(tl.float32)
    tl.store(out_ptr + b * tl.num_programs(0) + s, tl.sum(tl.sum(acc, axis=1), axis=0))


def _lab_gather(lab, data):
    """Random-row gather bandwidth over a B=32 full-layer pool (128 B rows): bytes in flight frontier."""
    kc, vc, pt, seq = data["k_cache"], data["v_cache"], data["page_table"], data["seq_lens"]
    batch = pt.shape[0]
    tokens = int(seq.sum())
    res = {}
    for name, cols, two, bn, warps, stages, ctas in (
            ("bn128_s3_c264", 128, False, 128, 4, 3, 264), ("bn128_s4_c264", 128, False, 128, 4, 4, 264),
            ("bn128_s3_c528", 128, False, 128, 4, 3, 528), ("bn256_s3_c264", 128, False, 256, 8, 3, 264),
            ("bn128_s3_c1056", 128, False, 128, 4, 3, 1056), ("bn64_s4_c1056", 128, False, 64, 4, 4, 1056),
            ("bn128_s2_c528_w8", 128, False, 128, 8, 2, 528)):
        split = max(1, ctas // batch)
        n_per = triton.cdiv(triton.cdiv(pt.shape[1], split), bn) * bn
        out = torch.empty(batch * split, device="cuda", dtype=torch.float32)

        def fn():
            _gather_kernel[(split, batch)](kc, vc, pt, out, n_per, pt.stride(0), seq, ROW_W=128, COLS=cols,
                                           TWO=two, BLOCK_N=bn, num_warps=warps, num_stages=stages)
        try:
            t = lab.time(fn)
            useful = tokens * 2 * (cols * (2 if two else 1))
            res[name] = (round(t, 1), round(useful / t / 1e6, 2))
        except Exception as e:  # noqa: BLE001
            res[name] = f"ERR {type(e).__name__}: {str(e)[:200]}"
    return res


def _relerr(a, b):
    return float((a.float() - b.float()).norm() / b.float().norm().clamp(min=1e-12))


def _variants(batch, length, layer):
    if length == 1 and layer == "sliding":
        return [{}, {"k2": True}, {"k2": True, "ctas": 1056}, {"k2": True, "warps": 8}]
    if length == 1:
        return [{}, {"k2": True}, {"k2": True, "warps": 8}, {"k2": True, "warps": 8, "stages": 2},
                {"k2": True, "bn": 64, "warps": 8, "ctas": 528}]
    if layer == "sliding":
        return [{}, {"k2": True}, {"k2": True, "q8": True}, {"k2": True, "bn": 32}]
    return [{}, {"k2": True}, {"k2": True, "q8": True}, {"k2": True, "bn": 64}, {"k2": True, "q8": True, "bn": 64},
            {"k2": True, "q8": True, "ctas": 528}, {"k2": True, "q8": True, "warps": 8}, {"k2": True, "stages": 2}]



# ---------------------------------------------------------------- CUDA probe (lab only)

_PROBE_KERNELS = r"""// ---- probe kernels (no torch deps; checked locally with clang)
template <int UNROLL>
__global__ void gather_ldg(const uint4* __restrict__ kc, const uint4* __restrict__ vc, const int* __restrict__ pt,
                           const int* __restrict__ seq, int pt_stride, int n_per, float* __restrict__ out) {
  const int b = blockIdx.y;
  const int len = seq[b];
  const int lo = blockIdx.x * n_per;
  const int hi = min(lo + n_per, len);
  const int lane8 = threadIdx.x & 7;
  const int slot = threadIdx.x >> 3;
  const int nslots = blockDim.x >> 3;
  const int* ptb = pt + (size_t)b * pt_stride;
  unsigned acc = 0;
  for (int base = lo + slot; base < hi; base += nslots * UNROLL) {
    int idx[UNROLL];
#pragma unroll
    for (int u = 0; u < UNROLL; ++u) {
      const int p = base + u * nslots;
      idx[u] = p < hi ? __ldg(ptb + p) : -1;
    }
    uint4 kk[UNROLL], vv[UNROLL];
#pragma unroll
    for (int u = 0; u < UNROLL; ++u) {
      if (idx[u] >= 0) {
        kk[u] = __ldg(kc + (size_t)idx[u] * 8 + lane8);
        vv[u] = __ldg(vc + (size_t)idx[u] * 8 + lane8);
      } else {
        kk[u] = make_uint4(0u, 0u, 0u, 0u);
        vv[u] = kk[u];
      }
    }
#pragma unroll
    for (int u = 0; u < UNROLL; ++u)
      acc ^= kk[u].x ^ kk[u].y ^ kk[u].z ^ kk[u].w ^ vv[u].x ^ vv[u].y ^ vv[u].z ^ vv[u].w;
  }
  if (acc == 0x9E3779B9u) out[blockIdx.y * gridDim.x + blockIdx.x] = 1.f;
}

// Pipelined variant: page indices for the next round are loaded before the current rows are consumed.
template <int UNROLL>
__global__ void gather_ldg_pipe(const uint4* __restrict__ kc, const uint4* __restrict__ vc, const int* __restrict__ pt,
                                const int* __restrict__ seq, int pt_stride, int n_per, float* __restrict__ out) {
  const int b = blockIdx.y;
  const int len = seq[b];
  const int lo = blockIdx.x * n_per;
  const int hi = min(lo + n_per, len);
  const int lane8 = threadIdx.x & 7;
  const int slot = threadIdx.x >> 3;
  const int nslots = blockDim.x >> 3;
  const int step = nslots * UNROLL;
  const int* ptb = pt + (size_t)b * pt_stride;
  unsigned acc = 0;
  int idx[UNROLL];
#pragma unroll
  for (int u = 0; u < UNROLL; ++u) {
    const int p = lo + slot + u * nslots;
    idx[u] = p < hi ? __ldg(ptb + p) : -1;
  }
  for (int base = lo + slot; base < hi; base += step) {
    uint4 kk[UNROLL], vv[UNROLL];
#pragma unroll
    for (int u = 0; u < UNROLL; ++u) {
      const int r = idx[u] >= 0 ? idx[u] : 0;
      kk[u] = __ldg(kc + (size_t)r * 8 + lane8);
      vv[u] = __ldg(vc + (size_t)r * 8 + lane8);
    }
#pragma unroll
    for (int u = 0; u < UNROLL; ++u) {
      const int p = base + step + u * nslots;
      idx[u] = p < hi ? __ldg(ptb + p) : -1;
    }
#pragma unroll
    for (int u = 0; u < UNROLL; ++u)
      acc ^= kk[u].x ^ kk[u].y ^ kk[u].z ^ kk[u].w ^ vv[u].x ^ vv[u].y ^ vv[u].z ^ vv[u].w;
  }
  if (acc == 0x9E3779B9u) out[blockIdx.y * gridDim.x + blockIdx.x] = 1.f;
}

// Latency chain of a sliding-window step: seq -> page table -> K/V rows -> (mode 1) atomic combine
// + last-CTA read; (mode 2) also a cold qkv-like read in the last CTA.
__global__ void chain(const int* __restrict__ seq, const int* __restrict__ pt, int pt_stride,
                      const uint4* __restrict__ kc, const uint4* __restrict__ vc, float* __restrict__ ws,
                      unsigned* __restrict__ cnt, const float* __restrict__ extra, float* __restrict__ out, int mode) {
  const int b = blockIdx.y;
  const int len = seq[b];
  const int rows_per_cta = blockDim.x >> 3;
  const int p = len - 1 - (int)(blockIdx.x * rows_per_cta + (threadIdx.x >> 3));
  const int idx = p >= 0 ? __ldg(pt + (size_t)b * pt_stride + p) : 0;
  const uint4 k = __ldg(kc + (size_t)idx * 8 + (threadIdx.x & 7));
  const uint4 v = __ldg(vc + (size_t)idx * 8 + (threadIdx.x & 7));
  float x = (float)((k.x ^ k.y ^ k.z ^ k.w ^ v.x ^ v.y ^ v.z ^ v.w) & 0xFF);
  __shared__ float red[32];
  for (int o = 16; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = x;
  __syncthreads();
  if (threadIdx.x == 0) {
    float t = 0.f;
    for (int i = 0; i < (int)(blockDim.x >> 5); ++i) t += red[i];
    if (mode == 0) {
      out[b * gridDim.x + blockIdx.x] = t;
    } else {
      atomicAdd(ws + b, t);
      __threadfence();
      const unsigned done = atomicAdd(cnt + b, 1u);
      if (done == gridDim.x - 1) {
        __threadfence();
        float tot = atomicExch(ws + b, 0.f);
        if (mode == 2) tot += extra[b * 4096];
        out[b] = tot;
        cnt[b] = 0u;
      }
    }
  }
}

__global__ void empty_kernel(float* out) {
  if (threadIdx.x == 0 && blockIdx.x == 0 && out[0] == 12345.f) out[1] = 1.f;
}
"""

_PROBE_WRAP = r"""
void gather(torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq, int64_t n_per,
            int64_t splits, int64_t threads, int64_t unroll, int64_t pipe, torch::Tensor out) {
  auto stream = at::cuda::getCurrentCUDAStream();
  dim3 grid((unsigned)splits, (unsigned)pt.size(0));
  const uint4* k = reinterpret_cast<const uint4*>(kc.data_ptr());
  const uint4* v = reinterpret_cast<const uint4*>(vc.data_ptr());
  const int* p = pt.data_ptr<int>();
  const int* s = seq.data_ptr<int>();
  float* o = out.data_ptr<float>();
  const int ps = (int)pt.stride(0);
  const int np = (int)n_per;
  const int nt = (int)threads;
  if (pipe) {
    if (unroll == 4) gather_ldg_pipe<4><<<grid, nt, 0, stream>>>(k, v, p, s, ps, np, o);
    else if (unroll == 8) gather_ldg_pipe<8><<<grid, nt, 0, stream>>>(k, v, p, s, ps, np, o);
    else gather_ldg_pipe<16><<<grid, nt, 0, stream>>>(k, v, p, s, ps, np, o);
  } else {
    if (unroll == 4) gather_ldg<4><<<grid, nt, 0, stream>>>(k, v, p, s, ps, np, o);
    else if (unroll == 8) gather_ldg<8><<<grid, nt, 0, stream>>>(k, v, p, s, ps, np, o);
    else gather_ldg<16><<<grid, nt, 0, stream>>>(k, v, p, s, ps, np, o);
  }
}

void chain_launch(torch::Tensor seq, torch::Tensor pt, torch::Tensor kc, torch::Tensor vc, torch::Tensor ws,
                  torch::Tensor cnt, torch::Tensor extra, torch::Tensor out, int64_t ctas, int64_t threads,
                  int64_t mode) {
  auto stream = at::cuda::getCurrentCUDAStream();
  dim3 grid((unsigned)ctas, (unsigned)pt.size(0));
  chain<<<grid, (int)threads, 0, stream>>>(seq.data_ptr<int>(), pt.data_ptr<int>(), (int)pt.stride(0),
      reinterpret_cast<const uint4*>(kc.data_ptr()), reinterpret_cast<const uint4*>(vc.data_ptr()),
      ws.data_ptr<float>(), reinterpret_cast<unsigned*>(cnt.data_ptr<int>()), extra.data_ptr<float>(),
      out.data_ptr<float>(), (int)mode);
}

void empty_launch(torch::Tensor out, int64_t ctas) {
  auto stream = at::cuda::getCurrentCUDAStream();
  empty_kernel<<<(unsigned)ctas, 128, 0, stream>>>(out.data_ptr<float>());
}
"""

_PROBE_DECL = r"""
void gather(torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq, int64_t n_per,
            int64_t splits, int64_t threads, int64_t unroll, int64_t pipe, torch::Tensor out);
void chain_launch(torch::Tensor seq, torch::Tensor pt, torch::Tensor kc, torch::Tensor vc, torch::Tensor ws,
                  torch::Tensor cnt, torch::Tensor extra, torch::Tensor out, int64_t ctas, int64_t threads,
                  int64_t mode);
void empty_launch(torch::Tensor out, int64_t ctas);
"""


def _probe_build():
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
    src = "#include <torch/extension.h>\n#include <ATen/cuda/CUDAContext.h>\n" + _PROBE_KERNELS + _PROBE_WRAP
    return load_inline(name="okc_attn_probe_v1", cpp_sources=_PROBE_DECL, cuda_sources=src,
                       functions=["gather", "chain_launch", "empty_launch"],
                       extra_cuda_cflags=["-O3", "--use_fast_math"], verbose=False)


def _lab_cuda(lab):
    t0 = time.time()
    try:
        mod = _probe_build()
    except Exception as e:  # noqa: BLE001
        print("[lab] " + json.dumps({"cuda_build_error": f"{type(e).__name__}: {str(e)[-1500:]}"}), flush=True)
        return
    print("[lab] " + json.dumps({"cuda_build_s": round(time.time() - t0, 1)}), flush=True)
    out = torch.zeros(1 << 16, device="cuda")
    row = {"empty_1cta": round(lab.time(lambda: mod.empty_launch(out, 1)), 2),
           "empty_132cta": round(lab.time(lambda: mod.empty_launch(out, 132)), 2),
           "empty_1056cta": round(lab.time(lambda: mod.empty_launch(out, 1056)), 2)}
    print("[lab] " + json.dumps(row), flush=True)
    ws = torch.zeros(64, device="cuda")
    cnt = torch.zeros(64, device="cuda", dtype=torch.int32)
    extra = torch.zeros(64 * 4096, device="cuda")
    for batch in (1, 32):
        data = _synth(batch, 80000, 1, "full", seed=7 + batch)
        row = {"chain_batch": batch}
        for ctas, threads in ((64, 256), (32, 512), (128, 128), (16, 1024)):
            for mode in (0, 1, 2):
                try:
                    t = lab.time(lambda: mod.chain_launch(data["seq_lens"], data["page_table"], data["k_cache"],
                                                          data["v_cache"], ws, cnt, extra, out, ctas, threads, mode))
                    row[f"c{ctas}t{threads}m{mode}"] = round(t, 2)
                except Exception as e:  # noqa: BLE001
                    row[f"c{ctas}t{threads}m{mode}"] = f"ERR {str(e)[:120]}"
        print("[lab] " + json.dumps(row), flush=True)
        if batch == 32:
            pt, seq = data["page_table"], data["seq_lens"]
            tokens = int(seq.sum())
            row = {"gather_b32": "us,TB/s"}
            for unroll in (4, 8, 16):
                for threads in (256, 512):
                    for pipe in (0, 1):
                        for ctas in (264, 528, 1056):
                            if unroll == 16 and threads == 512 and ctas == 1056:
                                continue
                            splits = max(1, ctas // batch)
                            n_per = triton.cdiv(pt.shape[1], splits)
                            try:
                                t = lab.time(lambda: mod.gather(data["k_cache"], data["v_cache"], pt, seq, n_per,
                                                                splits, threads, unroll, pipe, out))
                                row[f"u{unroll}t{threads}p{pipe}c{ctas}"] = (round(t, 1), round(tokens * 256 / t / 1e6, 2))
                            except Exception as e:  # noqa: BLE001
                                row[f"u{unroll}t{threads}p{pipe}c{ctas}"] = f"ERR {str(e)[:100]}"
            print("[lab] " + json.dumps(row), flush=True)
        del data
        torch.cuda.empty_cache()


def _lab_attn_cuda(lab):
    if _cuda_mod() is None:
        return
    order = [("d1", 1, 1, "sliding"), ("v1", 1, 8, "sliding"), ("d32", 32, 1, "full"), ("v32", 32, 8, "full"),
             ("d32", 32, 1, "sliding"), ("v32", 32, 8, "sliding"), ("d1", 1, 1, "full"), ("v1", 1, 8, "full"),
             ("d16", 16, 1, "sliding"), ("v16", 16, 8, "sliding"), ("d16", 16, 1, "full"), ("v16", 16, 8, "full")]
    variants = {1: [{}, {"ns": 4}, {"ctas": 396}, {"ctas": 528}, {"ctas": 132}], 8: [{}, {"ns": 4}, {"ctas": 528}, {"ctas": 132}]}
    ablate = [{"dbg": 2}, {"dbg": 8}]
    for load, batch, length, layer in order:
        data = _synth(batch, 80000, length, layer, seed=batch * 10 + length)
        row = {"shape": f"{load} {layer}"}
        print("[lab] " + json.dumps({"start": row["shape"]}), flush=True)
        try:
            ref = _run(data)
            row["triton"] = round(lab.time(lambda: _run(data)), 2)
            extra = ablate if (batch == 1 or (batch == 32 and length == 1 and layer == "full")) else []
            for over in variants[length] + extra:
                name = ",".join(f"{k}{v}" for k, v in over.items()) or "cuda"
                out = _run_cuda(data, over)
                torch.cuda.synchronize()
                err = _relerr(out, ref)
                fin = bool(torch.isfinite(out.float()).all())
                t = lab.time(lambda: _run_cuda(data, over))
                row[name] = f"{t:.2f} e{err:.3f}" + ("" if fin else " NaN")
        except Exception as e:  # noqa: BLE001
            row["err"] = f"{type(e).__name__}: {str(e)[:300]}"
        print("[lab] " + json.dumps(row), flush=True)
        del data
        torch.cuda.empty_cache()


def _lab_v9(lab):
    """E-A1: v9 verify (shared f16 V tile) vs v7 vs SGLang vs Triton; errors vs SGLang's path (full) or Triton."""
    if _cuda_mod() is None:
        return
    shapes = [("v32", 32, 8, "full"), ("v16", 16, 8, "full"), ("v1", 1, 8, "full"), ("v32", 32, 8, "sliding"),
              ("v16", 16, 8, "sliding"), ("v1", 1, 8, "sliding")]
    variants = [{"vm": 1}, {"vm": 3}, {"vm": 3, "ns": 4}, {"vm": 3, "ctas": 132}, {"vm": 3, "ctas": 396},
                {"vm": 3, "ctas": 528}, {"vm": 1, "x": 2}, {"vm": 3, "x": 2}]
    for load, batch, length, layer in shapes:
        data = _synth(batch, 80000, length, layer, seed=batch * 10 + length)
        row = {"shape": f"{load} {layer}"}
        try:
            if layer == "full":
                ref = _sglang_path(data).clone()
                row["sglang"] = round(lab.time(lambda: _sglang_path(data)), 2)
                tri = _run(data)
                row["triton"] = f"{lab.time(lambda: _run(data)):.2f} e{_relerr(tri, ref):.3f}"
            else:
                ref = _run(data).clone()
                row["triton"] = round(lab.time(lambda: _run(data)), 2)
            for over in variants:
                name = ",".join(f"{k}{v}" for k, v in over.items())
                out = _run_cuda(data, over)
                torch.cuda.synchronize()
                err = _relerr(out, ref)
                fin = bool(torch.isfinite(out.float()).all())
                t = lab.time(lambda: _run_cuda(data, over))
                row[name] = f"{t:.2f} e{err:.3f}" + ("" if fin else " NaN")
        except Exception as e:  # noqa: BLE001
            row["err"] = f"{type(e).__name__}: {str(e)[:300]}"
        print("[lab] " + json.dumps(row), flush=True)
        del data
        torch.cuda.empty_cache()


def _lab_e5(lab):
    """E-A5: decode-full with the smem index ring (vm 1) vs the register queue (vm 0); VM5 routing at small batch and
    on verify sliding; K-fence-only ablation (dbg 32)."""
    if _cuda_mod() is None:
        return
    plan = [(("d32", 32, 1, "full"), [{"vm": 0}, {"vm": 1}, {"vm": 1, "ctas": 264}, {"vm": 1, "ctas": 528}, {"vm": 0, "x": 2}]),
            (("d16", 16, 1, "full"), [{"vm": 0}, {"vm": 1}, {"vm": 1, "ctas": 264}, {"vm": 1, "ctas": 528}, {"vm": 0, "x": 2}]),
            (("d1", 1, 1, "full"), [{"vm": 0}, {"vm": 1}, {"vm": 1, "ctas": 132}]),
            (("v4", 4, 8, "full"), [{"vm": 5}, {"vm": 5, "ctas": 132}]),
            (("v2", 2, 8, "full"), [{"vm": 5}, {"vm": 5, "ctas": 132}]),
            (("v32", 32, 8, "sliding"), [{"vm": 5}, {"vm": 5, "ctas": 132}]),
            (("v16", 16, 8, "sliding"), [{"vm": 5}, {"vm": 5, "ctas": 132}]),
            (("v32", 32, 8, "full"), [{"vm": 5}, {"vm": 5, "dbg": 32}, {"vm": 5, "dbg": 16}, {"vm": 5, "ctas": 396}])]
    for (load, batch, length, layer), variants in plan:
        data = _synth(batch, 80000, length, layer, seed=batch * 10 + length)
        row = {"shape": f"{load} {layer}"}
        try:
            if layer == "full":
                ref = _sglang_path(data).clone()
                row["sglang"] = round(lab.time(lambda: _sglang_path(data)), 2)
            else:
                ref = _run(data).clone()
            tri = _run(data)
            row["triton"] = f"{lab.time(lambda: _run(data)):.2f} e{_relerr(tri, ref):.3f}"
            for over in variants:
                name = ",".join(f"{k}{v}" for k, v in over.items())
                out = _run_cuda(data, over)
                torch.cuda.synchronize()
                err = _relerr(out, ref)
                fin = bool(torch.isfinite(out.float()).all())
                t = lab.time(lambda: _run_cuda(data, over))
                row[name] = f"{t:.2f} e{err:.3f}" + ("" if fin else " NaN")
        except Exception as e:  # noqa: BLE001
            row["err"] = f"{type(e).__name__}: {str(e)[:300]}"
        print("[lab] " + json.dumps(row), flush=True)
        del data
        torch.cuda.empty_cache()


def _lab_e6(lab):
    """E-A6: VM6 (per-warpgroup half-row loads, own V conversion, one named barrier per tile) vs VM5."""
    if _cuda_mod() is None:
        return
    plan = [(("v32", 32, 8, "full"), [{"vm": 5}, {"vm": 6}, {"vm": 6, "ns": 3}, {"vm": 6, "dbg": 16}, {"vm": 5, "dbg": 2},
                                      {"vm": 6, "dbg": 2}, {"vm": 5, "x": 2}, {"vm": 6, "x": 2}]),
            (("v16", 16, 8, "full"), [{"vm": 5}, {"vm": 6}, {"vm": 6, "ns": 3}, {"vm": 5, "dbg": 2}, {"vm": 6, "dbg": 2}]),
            (("v8", 8, 8, "full"), [{"vm": 5}, {"vm": 6}]),
            (("v4", 4, 8, "full"), [{"vm": 5}, {"vm": 6}])]
    for (load, batch, length, layer), variants in plan:
        data = _synth(batch, 80000, length, layer, seed=batch * 10 + length)
        row = {"shape": f"{load} {layer}"}
        try:
            ref = _sglang_path(data).clone()
            row["sglang"] = round(lab.time(lambda: _sglang_path(data)), 2)
            for over in variants:
                name = ",".join(f"{k}{v}" for k, v in over.items())
                out = _run_cuda(data, over)
                torch.cuda.synchronize()
                err = _relerr(out, ref)
                fin = bool(torch.isfinite(out.float()).all())
                t = lab.time(lambda: _run_cuda(data, over))
                row[name] = f"{t:.2f} e{err:.3f}" + ("" if fin else " NaN")
        except Exception as e:  # noqa: BLE001
            row["err"] = f"{type(e).__name__}: {str(e)[:300]}"
        print("[lab] " + json.dumps(row), flush=True)
        del data
        torch.cuda.empty_cache()


def _lab():
    t0 = time.time()
    lab = _Lab()
    print("[lab] " + json.dumps({"overhead_us": round(lab.overhead, 2), "kernel_cost_us": round(lab.kernel_cost, 2)}),
          flush=True)
    if LAB_V9:
        _lab_e6(lab)
        return
    _lab_attn_cuda(lab)
    if LAB_CUDA_ONLY:
        return
    order = [("v32", 32, 8, "full"), ("d32", 32, 1, "full"), ("d1", 1, 1, "sliding"), ("v1", 1, 8, "sliding"),
             ("d32", 32, 1, "sliding"), ("v32", 32, 8, "sliding"), ("d1", 1, 1, "full"), ("v1", 1, 8, "full"),
             ("d16", 16, 1, "sliding"), ("v16", 16, 8, "sliding"), ("d16", 16, 1, "full"), ("v16", 16, 8, "full")]
    for load, batch, length, layer in order:
        if time.time() - t0 > LAB_BUDGET_S:
            print("[lab] " + json.dumps({"stop": "budget", "at": f"{load} {layer}"}), flush=True)
            break
        data = _synth(batch, 80000, length, layer, seed=batch * 10 + length)
        row = {"shape": f"{load} {layer}"}
        ref = None
        for over in _variants(batch, length, layer):
            name = ",".join(f"{k}{v}" for k, v in over.items()) or "default"
            try:
                out = _run(data, over=over)
                torch.cuda.synchronize()
                if ref is None:
                    ref = out.clone()
                    err = 0.0
                else:
                    err = _relerr(out, ref)
                t = lab.time(lambda: _run(data, over=over))
                row[name] = round(t, 2) if err < 2e-2 else f"{t:.2f}!err{err:.1e}"
            except Exception as e:  # noqa: BLE001
                row[name] = f"ERR {type(e).__name__}: {str(e)[:300]}"
        row["t"] = round(time.time() - t0, 1)
        print("[lab] " + json.dumps(row), flush=True)
        del data
        torch.cuda.empty_cache()
    print("[lab] " + json.dumps({"lab_s": round(time.time() - t0, 1)}), flush=True)


if torch.cuda.is_available():
    _DEV = torch.device("cuda", torch.cuda.current_device())
    _workspace(_DEV)
    _rope_table(500000.0, 64, _DEV)
    if USE_CUDA:
        _PAR_BUILDS.append(_cuda_mod)
    if LAB and os.environ.get("OKC_NO_LAB") is None:
        try:
            _lab()
        except Exception as e:  # noqa: BLE001
            print("[lab] " + json.dumps({"lab_error": f"{type(e).__name__}: {str(e)[:600]}"}), flush=True)
        finally:
            torch.cuda.synchronize()
            for _t in _STATE[_DEV]:
                _t.zero_()
            torch.cuda.synchronize()


# codex-attn-5: measured VM6 disjoint-slab composition; static metadata dispatch only.
import os
from torch.utils.cpp_extension import load_inline
_C5_SRC = ''.join((
    _DD16,
    _DD17,
    '  unsigned char* qs = (VM >= 3) ? vh3 + ((VM == 4 || VM == 6) ? 2 : 1) * 2 * BN * 128 : smem + NSTAGE * STAGE;   // [2][HROWS][64] e4m3\n',
    _DD3,
    _DD18,
    r"""#pragma unroll
      for (int u = 0; u < 2; ++u) {
        const int rr = r6 + 32 * u;
        const int pos = lo + t * BN + rr;
        const bool v = pos < hi;
        const int row = v ? idx6[(t % IDXD) * BN + rr] * page + (pos & (page - 1)) : 0;
        cp_async16(dk0 + rr * 128 + ((part6 ^ (rr & 7)) << 4), p.kc + (size_t)row * row_w + off, v);
        cp_async16(dk0 + BN * 128 + rr * 128 + part6 * 16, p.vc + (size_t)row * row_w + off, v);
      }
    }
  };
  if constexpr (VM == 6) {
    for (int t = 0; t < NSTAGE - 1 + IDXL; ++t) idx6_issue(t);
    cp_commit();
    cp_async_wait_all();
    wg_bar(1 + wg6);
#pragma unroll
    for (int t = 0; t < NSTAGE - 1; ++t) {
      issue6(t);
      cp_commit();
    }
  } else if constexpr (IDXS) {
    for (int t = 0; t < NSTAGE - 1 + IDXL; ++t) idx_issue(t);
    cp_commit();
    cp_async_wait_all();
    __syncthreads();
#pragma unroll
    for (int t = 0; t < NSTAGE - 1; ++t) issue(t, ridx(t, kl), ridx(t, kl + 32));
  } else {
#pragma unroll
    for (int t = 0; t < NSTAGE - 1; ++t) issue(t, r0[t], r1[t]);
  }
  if (last_split) {   // zero the new-token tile (rows >= L must not hold NaN patterns)
    uint4* z4 = reinterpret_cast<uint4*>(newst);
    for (int i = tid; i < 2 * NEWROWS * KR / 16; i += NTHR) z4[i] = make_uint4(0u, 0u, 0u, 0u);
  }

  // ---- 4. queries: RMS-norm (+ RoPE), E4M3, into qs[hh][r][64]; rows r = j * 8 + gq
#pragma unroll
  for (int i = 0; i < QIT; ++i) {
    const int it = tid + i * NTHR;
    const int prow = it >> 3, pp = it & 7;
    const int hh = prow / HROWS, r = prow % HROWS;
    float x[8];
    const unsigned w4[4] = {qraw[i].x, qraw[i].y, qraw[i].z, qraw[i].w};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      x[2 * k] = __uint_as_float(w4[k] << 16);
      x[2 * k + 1] = __uint_as_float(w4[k] & 0xffff0000u);
    }
    float ss = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) ss += x[k] * x[k];
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    float rn = rsqrtf(ss * (1.0f / HD) + 1e-5f);
    if (p.dbg & 1) rn = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) x[k] *= rn;
    if (p.rope) {
      const float cv[4] = {qcos[i].x, qcos[i].y, qcos[i].z, qcos[i].w};
      const float sv[4] = {qsin[i].x, qsin[i].y, qsin[i].z, qsin[i].w};
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float e = x[2 * k], o = x[2 * k + 1];
        x[2 * k] = e * cv[k] - o * sv[k];
        x[2 * k + 1] = e * sv[k] + o * cv[k];
      }
    }
    const unsigned q01 = f2_to_e4m3x2(x[0], x[1]), q23 = f2_to_e4m3x2(x[2], x[3]);
    const unsigned q45 = f2_to_e4m3x2(x[4], x[5]), q67 = f2_to_e4m3x2(x[6], x[7]);
    if (it < 2 * HROWS * 8) {
      if constexpr (VM == 4) {   // [64 rows][128 B = head 0 | head 1], 128B swizzle (as K): A operand from smem
        const int ob = hh * HD + pp * 8;
        *reinterpret_cast<uint2*>(qs + r * 128 + ((((ob >> 4) ^ (r & 7)) << 4) | (ob & 15))) =
            make_uint2(q01 | (q23 << 16), q45 | (q67 << 16));
      } else {
        *reinterpret_cast<uint2*>(qs + (hh * HROWS + r) * 64 + pp * 8) = make_uint2(q01 | (q23 << 16), q45 | (q67 << 16));
      }
    }
  }

""",
    _DD4,
    r"""#pragma unroll
    for (int k = 0; k < 8; ++k) {    // the reference quantizes x / scale
      x[k] = __fdiv_rn(x[k], ksc);
      v[k] = __fdiv_rn(v[k], vsc);
    }
    kn0 = f2_to_e4m3x2(x[0], x[1]) | ((unsigned)f2_to_e4m3x2(x[2], x[3]) << 16);
    kn1 = f2_to_e4m3x2(x[4], x[5]) | ((unsigned)f2_to_e4m3x2(x[6], x[7]) << 16);
    vn0 = f2_to_e4m3x2(v[0], v[1]) | ((unsigned)f2_to_e4m3x2(v[2], v[3]) << 16);
    vn1 = f2_to_e4m3x2(v[4], v[5]) | ((unsigned)f2_to_e4m3x2(v[6], v[7]) << 16);
    if (own_new) {
      const long long rowc = p.loc[b * L + nj];
      const size_t off = (size_t)rowc * row_w + (h0 + nhh) * HD + npp * 8;
      *reinterpret_cast<uint2*>(p.kc + off) = make_uint2(kn0, kn1);
      *reinterpret_cast<uint2*>(p.vc + off) = make_uint2(vn0, vn1);
    }
  }
  if constexpr (VM == 4) fence_async_smem();   // q tile -> async proxy (wgmma A operand)
  __syncthreads();
""",
    _DD5,
    r"""  // claude-attn-fix (10-23): one more CTA barrier, last split only (CTA-uniform). own_new = warpgroup 0 stores
  // both heads' new-token rows just above; the VM 6/11/12/23 loops sync only their own warpgroup and convert V
  // before their first barrier, so without this the rows had no barrier between store and load (racecheck
  // attn_fused<8,2,6> +0x4a40 STS.64 / +0x50d0 LDS.128; synccheck: verify 1 full rel L2 0.14 > bound 0.10).
  // wgmma (async proxy) reads of the K rows: every thread runs fence.proxy.async after this barrier and before
  // each wgmma (loop), which completes store -> barrier -> fence -> wgmma.
  if constexpr (KR == 128) {
""",
    _DD6,
    '  const int wlo = (p.window > 0) ? seq - (p.window - 1) : -0x3fffffff;\n',
    _DD7,
    _DD8,
    _DD19,
    r"""    if constexpr (VM == 6) {
      for (int t = 0; t < n_tiles; ++t) {
        // this head's f16 V [64 keys][128 B] (128B swizzle), double-buffered: PV(t-2) is retired by every warp
        // of the warpgroup before barrier t-1, so tile t may overwrite its buffer before barrier t
        unsigned char* vb6 = vh3 + ((t & 1) * 2 + wg) * BN * 128;
        const unsigned long long vdesc6 = wg_desc(smem_u32(vb6));
        cp_wait<NSTAGE - 2>();                             // this thread's copies of tile t have landed
        const bool is_new = (t >= nt_past);
        const unsigned char* kst = is_new ? newst : ring + (t % NSTAGE) * STG;
        const unsigned char* vst = kst + (is_new ? NEWROWS : BN) * KR;
#pragma unroll
        for (int u = 0; u < 2; ++u) {                      // convert the V bytes this thread copied (16 fp8 per row)
          const int rr = r6 + 32 * u;
          if (!is_new || rr < NEWROWS) {
            const uint4 w = *reinterpret_cast<const uint4*>(vst + rr * KR + part6 * 16);
            uint4 h0v, h1v;
            cvt_v4(w.x, h0v.x, h0v.y);
            cvt_v4(w.y, h0v.z, h0v.w);
            cvt_v4(w.z, h1v.x, h1v.y);
            cvt_v4(w.w, h1v.z, h1v.w);
            const int ch = 2 * (part6 & 3);
            *reinterpret_cast<uint4*>(vb6 + rr * 128 + ((ch ^ (rr & 7)) << 4)) = h0v;
            *reinterpret_cast<uint4*>(vb6 + rr * 128 + (((ch + 1) ^ (rr & 7)) << 4)) = h1v;
          }
        }
        if (!(p.dbg & 16)) fence_async_smem();             // cp.async K + converted V -> async proxy (wgmma)
        wg_bar(1 + wg);                                    // this head's K(t) and V(t) are complete
        issue6(t + NSTAGE - 1);                            // into tile t-1's slot halves (retired by this warpgroup)
        idx6_issue(t + NSTAGE - 1 + IDXL);
        cp_commit();
        if (p.dbg & 2) continue;
        const int pos0 = is_new ? seq : lo + t * BN;
        const unsigned long long kdesc0 = wg_desc(smem_u32(kst) + wg * HD);
        const bool interior = !is_new && (pos0 + BN <= hi) && (pos0 >= wlo + L - 1);
        if (is_new)
          wg_tile<16, true, false>(kdesc0, vdesc6, qa, o, m0r, m1r, l0r, l1r, false, true, pos0, hi, wlo, jr0, jr1, c, sl2);
        else
          wg_tile<64, true, false>(kdesc0, vdesc6, qa, o, m0r, m1r, l0r, l1r, interior, false, pos0, hi, wlo, jr0, jr1, c,
                                   sl2);
      }
    } else
    for (int t = 0; t < n_tiles; ++t) {
      cp_wait<NSTAGE - 2>();
      if (!(p.dbg & 48)) fence_async_smem();   // cp.async K rows -> visible to the wgmma (async proxy)
""",
    _DD20,
    '      if (p.dbg & 2) continue;\n',
    _DD21,
    '      if (!(p.dbg & 16)) fence_async_smem();\n',
    _DD22,
    r"""    __syncthreads();
    float l0 = l0r, l1 = l1r;
    l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
    l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
""",
    _DD23,
    '  if (VM >= 3) return 1024 + NSTAGE * BN * 128 * 2 + ((VM == 4 || VM == 6) ? 2 : 1) * 2 * BN * 128 + 2 * L * 8 * 64 + 2 * 16 * 128\n                      + (VM >= 4 ? 8 * BN * 4 : 0) + (VM == 6 ? 8 * BN * 4 : 0);\n  return NSTAGE * STAGE + 2 * ((L == 1) ? 16 : L * 8) * 64 + 2 * ((L == 1) ? 16 : (VM == 0 ? 64 : 16)) * KROW\n         + ((L != 1 && VM != 0) ? BN * VROW : 0) + ((L == 1 && VM == 1) ? 8 * BN * 4 : 0);\n}\n',
    _DD24,
    '  attn_launch_t<8, 3, 6, true>(prm, grid, st);\n}\n',
))
_C5_DECL = '\nvoid attn_run(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq,\n              torch::Tensor loc, torch::Tensor ksc, torch::Tensor vsc, torch::Tensor cos_t, torch::Tensor sin_t,\n              torch::Tensor out, torch::Tensor ws, torch::Tensor wsl, torch::Tensor cnt, int64_t L, int64_t n_split,\n              int64_t hq, int64_t hkv, int64_t page_shift, int64_t window, int64_t rope, double scale_log2,\n              int64_t nstage, int64_t dbg, int64_t vm);\n'

_c5_mod = None
def _c5_build():
    global _c5_mod
    if _c5_mod is None:
        os.environ.setdefault('TORCH_CUDA_ARCH_LIST', '9.0a')
        _c5_mod = load_inline(name='okc_codex5_frozen_lu', cpp_sources=_C5_DECL, cuda_sources=_C5_SRC,
                           functions=['attn_run'], extra_cuda_cflags=['-O3','-std=c++20','-Xptxas=-v'], verbose=False)
    return _c5_mod

def _c5_run(data, vm=6, slabs=True, pdl=False, split=None, br=8):
    cfg = data['config']; qkv = data['qkv'].contiguous(); pt = data['page_table']
    b,l,hq,hkv,d,page = [cfg[k] for k in ('batch','q_len','num_q_heads','num_kv_heads','head_dim','page_size')]
    assert l == 8
    ns = split if split is not None else max(1, min(triton.cdiv(pt.shape[1]*page,64),264//(b*(hkv//2))))
    nrows = b*l*hq
    ct,st = _rope_table(cfg['rope_theta'] or 500000.,64,qkv.device)
    out = torch.empty((b,l,hq*d),device=qkv.device,dtype=torch.bfloat16)
    if slabs:
        ws = torch.empty((ns,nrows,64),device=qkv.device,dtype=torch.float32)
        wsl = torch.empty((3 * ns,nrows),device=qkv.device,dtype=torch.float32)
        cnt = pt
    else:
        ws,wsl,cnt = _workspace(qkv.device)
    pdl = bool(pdl and slabs)
    _c5_build().attn_run(qkv,data['k_cache'],data['v_cache'],pt,data['seq_lens'],data['cache_loc'],
        data['k_scale'],data['v_scale'],ct,st,out,ws,wsl,cnt,l,ns,hq,hkv,page.bit_length()-1,
        cfg['window'],int(bool(cfg['rope_theta'])),cfg['sm_scale']*LOG2E*cfg['qk_scale_factor'],
        3 if vm==6 else 4,(128 if slabs else 0)+(64 if pdl else 0),vm)
    if slabs:
        _merge[(triton.cdiv(nrows,br),)](qkv,out,ws,wsl,NROWS=nrows,HQ=hq,HKV=hkv,L=l,
            SPLIT=ns,BS=triton.next_power_of_2(ns),BR=br,EPS=RMS_EPS,PDL=pdl,launch_pdl=pdl,num_warps=4)
    return out

@triton.jit
def _merge(qkv_ptr, out_ptr, ws_ptr, wsl_ptr,
                NROWS: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr, L: tl.constexpr,
                SPLIT: tl.constexpr, BS: tl.constexpr, BR: tl.constexpr, EPS: tl.constexpr, PDL: tl.constexpr):
    rr=tl.program_id(0)*BR+tl.arange(0,BR)
    ss=tl.arange(0,BS)
    dd=tl.arange(0,64)
    tok=rr//HQ; head=rr%HQ
    if NROWS % BR == 0:
        gate=tl.load(qkv_ptr+tok[:,None]*(2*HQ+2*HKV)*64+(HQ+2*HKV)*64+head[:,None]*64+dd[None,:]).to(tl.float32)
    else:
        gate=tl.load(qkv_ptr+tok[:,None]*(2*HQ+2*HKV)*64+(HQ+2*HKV)*64+head[:,None]*64+dd[None,:],
                     mask=(rr<NROWS)[:,None],other=0.).to(tl.float32)
    sig=tl.sigmoid(gate)
    if PDL:
        tl.extra.cuda.gdc_wait()
    # Physical [row,split,dim], summed across split with a single output owner.
    if SPLIT == BS and SPLIT <= 8 and NROWS % BR == 0:
        aa=tl.load(ws_ptr+rr[None,:,None]*SPLIT*64+ss[:,None,None]*64+dd[None,None,:])
        ll=tl.load(wsl_ptr+rr[None,:]*SPLIT+ss[:,None])
        z=tl.sum(aa,0); l=tl.sum(ll,0)
    else:
        aa=tl.load(ws_ptr+rr[None,:,None]*SPLIT*64+ss[:,None,None]*64+dd[None,None,:],
                   mask=(ss<SPLIT)[:,None,None]&(rr<NROWS)[None,:,None],other=0.)
        ll=tl.load(wsl_ptr+rr[None,:]*SPLIT+ss[:,None],
                   mask=(ss<SPLIT)[:,None]&(rr<NROWS)[None,:],other=0.)
        z=tl.sum(aa,0); l=tl.sum(ll,0)
    if tl.max(((l!=l) if NROWS % BR == 0 else ((l!=l)&(rr<NROWS))).to(tl.int32),0)>0:   # claude-attn-fix lseunb: a flagged partial (outside the fixed-reference window): exact pass
        mx=tl.full([BR],float("-inf"),tl.float32)
        for sx in range(SPLIT):
            lx=tl.load(wsl_ptr+rr*SPLIT+sx,mask=(rr<NROWS),other=0.,volatile=True)
            mx=tl.maximum(mx,tl.where(lx!=lx,tl.load(wsl_ptr+NROWS*SPLIT+rr*SPLIT+sx,mask=(rr<NROWS),other=0.),tl.where(lx>0,16.0,float("-inf"))))
        z=tl.zeros([BR,64],tl.float32); l=tl.zeros([BR],tl.float32)
        for sx in range(SPLIT):
            lx=tl.load(wsl_ptr+rr*SPLIT+sx,mask=(rr<NROWS),other=0.,volatile=True)
            wx=tl.exp2(tl.where(lx!=lx,tl.load(wsl_ptr+NROWS*SPLIT+rr*SPLIT+sx,mask=(rr<NROWS),other=0.),tl.where(lx>0,16.0,float("-inf")))-mx)
            l+=tl.where(lx!=lx,tl.load(wsl_ptr+2*NROWS*SPLIT+rr*SPLIT+sx,mask=(rr<NROWS),other=0.),lx)*wx
            z+=tl.load(ws_ptr+rr[:,None]*SPLIT*64+sx*64+dd[None,:],mask=(rr<NROWS)[:,None],other=0.,volatile=True)*wx[:,None]
    o=z/l[:,None]
    rn=tl.rsqrt(tl.sum(o*o,1)/64+EPS)
    tl.store(out_ptr+rr[:,None]*64+dd[None,:],(o*rn[:,None]*sig).to(tl.bfloat16),
              mask=(rr<NROWS)[:,None])


_codex5_owner_kernel = kernel_fn

def kernel_fn(data: Inputs) -> torch.Tensor:
    cfg=data['config']
    if (cfg['q_len']==8 and not cfg['window'] and
        _use_cuda(cfg,data['page_table'].shape[1]*cfg['page_size'])):
        return _c5_run(data)
    return _codex5_owner_kernel(data)

# _c5_build(): no longer built at import (claude-attn VM 12 serves its routes)

_r2_combination_owner_kernel = kernel_fn

# Doubledown D1: frozen C2 and P3 primitives
"""attn-067: VM1 multi-tile past producer, codex3 new-token merge primitive."""
import os
import torch
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

CUDA_SRC=''.join((
    _DD25,
    r"""constexpr int BN = 64;
constexpr int NTHR = 256;
constexpr int KROW = 144;                  // smem bytes per fp8 key row (both heads 128 B + 16 pad)
constexpr int VROW = 272;                  // smem bytes per f16 V row (2 heads * 64 * 2 B + 16 pad)
constexpr int STAGE = BN * KROW * 2;       // K rows then V rows
constexpr float NEG_BIG = -1.0e30f;

DEVI unsigned smem_u32(const void* p) { return (unsigned)__cvta_generic_to_shared(p); }

DEVI void cp_async4(unsigned dst, const void* src, bool valid) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" :: "r"(dst), "l"(src), "r"(valid ? 4 : 0));
}
DEVI void cp_async16(unsigned dst, const void* src, bool valid) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(valid ? 16 : 0));
}
DEVI void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> DEVI void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N)); }

DEVI float bf16_to_f(unsigned short v) { return __uint_as_float(((unsigned)v) << 16); }

DEVI unsigned short f2_to_e4m3x2(float lo, float hi) {
  unsigned short r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(r) : "f"(hi), "f"(lo));
  return r;
}
DEVI unsigned e4m3x2_to_f16x2(unsigned short v) {
  unsigned r;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(r) : "h"(v));
  return r;
}
DEVI unsigned f2_to_f16x2(float lo, float hi) {
  unsigned r;
  asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
DEVI unsigned f2_to_bf16x2(float lo, float hi) {
  unsigned r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
DEVI float fast_exp2(float x) {
  float r;
  asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x));
  return r;
}

DEVI void mma_e4m3(float* d, const unsigned* a, unsigned b0, unsigned b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
DEVI void mma_f16(float* d, const unsigned* a, unsigned b0, unsigned b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
DEVI void ldsm_x4_trans(unsigned* r, unsigned addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
DEVI unsigned prmt(unsigned a, unsigned sel) {
  unsigned r;
  asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(r) : "r"(a), "r"(0u), "r"(sel));
  return r;
}
DEVI void lds64(unsigned addr, unsigned& a, unsigned& b) {
  asm volatile("ld.shared.v2.b32 {%0, %1}, [%2];\n" : "=r"(a), "=r"(b) : "r"(addr));
}
DEVI unsigned movm_trans(unsigned a) {
  unsigned r;
  asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;\n" : "=r"(r) : "r"(a));
  return r;
}
DEVI unsigned lds32(unsigned addr) {
  unsigned v;
  asm volatile("ld.shared.b32 %0, [%1];\n" : "=r"(v) : "r"(addr));
  return v;
}

DEVI void mbar_init(unsigned addr, unsigned count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(addr), "r"(count));
}
DEVI void mbar_wait(unsigned addr, unsigned parity) {
  asm volatile(
      "{\n"
      ".reg .pred P1;\n"
      "LAB_WAIT:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
      "@P1 bra DONE;\n"
      "bra LAB_WAIT;\n"
      "DONE:\n"
      "}\n" :: "r"(addr), "r"(parity));
}
DEVI void mbar_arrive(unsigned addr) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(addr));
}
DEVI void cp_async_mbar_arrive(unsigned addr) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" :: "r"(addr));
}
DEVI void cp_async_wait_all() { asm volatile("cp.async.wait_all;\n" ::); }
DEVI void consumer_sync() { asm volatile("bar.sync 1, 256;\n" ::); }

// 4 e4m3 (one word) -> 2 f16x2, exact (conversion pipe)
DEVI void cvt_v4(unsigned w, unsigned& lo, unsigned& hi) {
  asm("{\n.reg .b16 a, b;\nmov.b32 {a, b}, %2;\ncvt.rn.f16x2.e4m3x2 %0, a;\ncvt.rn.f16x2.e4m3x2 %1, b;\n}\n"
      : "=r"(lo), "=r"(hi) : "r"(w));
}
// x = b0 | b1 << 16 (e4m3 bytes) -> f16x2 bits of value * 2^-8, exact (integer pipe): s eeee mmm -> s 0eeee mmm0000000
DEVI unsigned e4m3p_f16s8(unsigned x) { return (x + (x & 0x00800080u)) << 7; }
DEVI void int_v4(unsigned w, unsigned& lo, unsigned& hi) {
  lo = e4m3p_f16s8(prmt(w, 0x4140u));
  hi = e4m3p_f16s8(prmt(w, 0x4342u));
}

// One verify tile (v9) for warp (head, m-tile): S = Q K^T (e4m3 mma, K from the fp8 ring), online softmax with lazy
// rescale, then (after the CTA barrier that completes the shared f16 V tile) O += P V via ldmatrix.trans.
// NTL = 8-key n-tiles in this tile (8 for 64 past keys, 2 for the block's new keys).
template <int NTL>
DEVI void verify_tile(const unsigned kaddr, const unsigned vaddr, const unsigned (&qa)[2][4], float (&o)[8][4],
                      float& m0r, float& m1r, float& l0r, float& l1r, const bool interior, const bool is_new,
                      const int pos0, const int hi, const int wlo, const int jr0, const int jr1, const int c,
                      const float sl2) {
  constexpr float RESCALE_T = 8.0f;
  float sc[NTL][4];
#pragma unroll
  for (int nt = 0; nt < NTL; ++nt) {
#pragma unroll
    for (int e = 0; e < 4; ++e) sc[nt][e] = 0.f;
#pragma unroll
    for (int k2 = 0; k2 < 2; ++k2) {
      unsigned b0, b1;
      lds64(kaddr + nt * 8 * KROW + k2 * 32, b0, b1);
      mma_e4m3(sc[nt], qa[k2], b0, b1);
    }
  }
  if (!interior) {
#pragma unroll
    for (int nt = 0; nt < NTL; ++nt) {
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int kk = nt * 8 + c * 2 + e;
        bool w0, w1;
        if (is_new) {
          w0 = (kk < 8) && (kk <= jr0);
          w1 = (kk < 8) && (kk <= jr1);
        } else {
          const int pos = pos0 + kk;
          w0 = (pos < hi) && (pos >= wlo + jr0);
          w1 = (pos < hi) && (pos >= wlo + jr1);
        }
        if (!w0) sc[nt][e] = -INFINITY;
        if (!w1) sc[nt][2 + e] = -INFINITY;
      }
    }
  }
  float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
  for (int nt = 0; nt < NTL; ++nt) {
    mx0 = fmaxf(mx0, fmaxf(sc[nt][0], sc[nt][1]));
    mx1 = fmaxf(mx1, fmaxf(sc[nt][2], sc[nt][3]));
""",
    _DD1,
    r"""      o[nd][0] *= a0;
      o[nd][1] *= a0;
      o[nd][2] *= a1;
      o[nd][3] *= a1;
    }
  }
  const float nm0 = -m0r, nm1 = -m1r;
#pragma unroll
  for (int nt = 0; nt < NTL; ++nt) {
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      sc[nt][e] = fast_exp2(fmaf(sc[nt][e], sl2, nm0));
      sc[nt][2 + e] = fast_exp2(fmaf(sc[nt][2 + e], sl2, nm1));
      l0r += sc[nt][e];
      l1r += sc[nt][2 + e];
    }
  }
  unsigned pa[NTL / 2][4];
#pragma unroll
  for (int kq = 0; kq < NTL / 2; ++kq) {
    pa[kq][0] = f2_to_f16x2(sc[2 * kq][0], sc[2 * kq][1]);
    pa[kq][1] = f2_to_f16x2(sc[2 * kq][2], sc[2 * kq][3]);
    pa[kq][2] = f2_to_f16x2(sc[2 * kq + 1][0], sc[2 * kq + 1][1]);
    pa[kq][3] = f2_to_f16x2(sc[2 * kq + 1][2], sc[2 * kq + 1][3]);
  }
  __syncthreads();   // the shared f16 V tile is complete
#pragma unroll
  for (int kq = 0; kq < NTL / 2; ++kq) {
#pragma unroll
    for (int dp = 0; dp < 4; ++dp) {
      unsigned rv[4];
      ldsm_x4_trans(rv, vaddr + kq * 16 * VROW + dp * 32);
      mma_f16(o[2 * dp], pa[kq], rv[0], rv[1]);
      mma_f16(o[2 * dp + 1], pa[kq], rv[2], rv[3]);
    }
  }
}

// ---- wgmma (VM 3): one warpgroup per kv head, M = 64 rows (8 tokens x 8 q heads), A operands from registers
DEVI void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
DEVI void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
DEVI void wg_wait0() { asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory"); }
// smem matrix descriptor, 128B swizzle, LBO = SBO = 1024 B (8 rows x 128 B; LBO unused for one atom per row)
DEVI unsigned long long wg_desc(unsigned addr) {
  return (unsigned long long)((addr & 0x3FFFFu) >> 4) | (64ull << 16) | (64ull << 32) | (1ull << 62);
}
// S[64 x 64] (+)= Q[64 x 32] (e4m3 regs) * K^T (e4m3, K-major smem)
""",
    _DD26,
    '// first k-step: D = A * B (scale-d = 0); write-only outputs so no non-wgmma instruction defines the accumulators\n',
    _DD27,
    r"""DEVI void wg_qk16_first(float* d, const unsigned* a, unsigned long long desc) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, 0, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, p, 1, 1;\n}\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
// SS variants: A (Q) from smem too
DEVI void wg_qk64_ss(float* d, unsigned long long adesc, unsigned long long bdesc, int acc) {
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
      : "l"(adesc), "l"(bdesc), "r"(acc));
}
DEVI void wg_qk64_ss_first(float* d, unsigned long long adesc, unsigned long long bdesc) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, 0, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
      "%32, %33, p, 1, 1;\n}\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]),
        "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]),
        "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]),
        "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31])
      : "l"(adesc), "l"(bdesc));
}
DEVI void wg_qk16_ss(float* d, unsigned long long adesc, unsigned long long bdesc, int acc) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %10, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7}, %8, %9, p, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "l"(adesc), "l"(bdesc), "r"(acc));
}
DEVI void wg_qk16_ss_first(float* d, unsigned long long adesc, unsigned long long bdesc) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, 0, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7}, %8, %9, p, 1, 1;\n}\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7])
      : "l"(adesc), "l"(bdesc));
}
DEVI void wg_qk16(float* d, const unsigned* a, unsigned long long desc, int acc) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %13, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, p, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(acc));
}
// O[64 x 64] += P[64 x 16] (f16 regs) * V[16 keys x 64 dims] (f16 smem, MN-major -> trans-b = 1)
""",
    _DD28,
    '\n',
    _DD29,
    _DD30,
    _DD31,
    r"""  const int seq = __ldg(p.seq + b);
  uint4 qraw[QIT];
#pragma unroll
  for (int i = 0; i < QIT; ++i) {
    const int it = tid + i * NTHR;
    const int prow = it >> 3, pp = it & 7;
    const int hh = prow / HROWS, r = prow % HROWS;
    const int j = r >> 3, gq = r & 7;
    qraw[i] = make_uint4(0u, 0u, 0u, 0u);
    if (it < 2 * HROWS * 8 && r < L * 8)
      qraw[i] = __ldg(reinterpret_cast<const uint4*>(p.qkv + (size_t)(b * L + j) * qkv_w + ((h0 + hh) * 8 + gq) * HD + pp * 8));
  }
  const bool own_new = last_split && tid < 16 * L;
  const int nrow = tid >> 3, nj = nrow >> 1, nhh = nrow & 1, npp = tid & 7;
  uint4 kraw = make_uint4(0u, 0u, 0u, 0u), vraw = kraw;
  if (own_new) {
    const size_t base = (size_t)(b * L + nj) * qkv_w;
    kraw = __ldg(reinterpret_cast<const uint4*>(p.qkv + base + (hq + h0 + nhh) * HD + npp * 8));
    vraw = __ldg(reinterpret_cast<const uint4*>(p.qkv + base + (hq + hkv + h0 + nhh) * HD + npp * 8));
  }
  const float ksc = __ldg(p.ksc);
  const float vsc = __ldg(p.vsc);
  const int* ptb = p.pt + (size_t)b * p.pt_stride;

  // ---- 2. this CTA's past keys and the first page indices
  const int lo_all = p.window > 0 ? max(seq - (p.window - 1), 0) : 0;
  const int n_past = seq - lo_all;
  const int past_splits = p.n_split - ((p.dbg & 64) ? 1 : 0);
  const int per = ((n_past + past_splits - 1) / past_splits + BN - 1) / BN * BN;
  const int lo = lo_all + s * per;
  const int hi = min(lo + per, seq);
  const int nt_past = hi > lo ? (hi - lo + BN - 1) / BN : 0;
  const int n_tiles = nt_past + (last_split ? 1 : 0);
  const int kl = tid >> 3;
  const int part = tid & 7;
  auto row_of = [&](int t, int k) -> int {
    const int pos = lo + t * BN + k;
    if (t >= nt_past || pos >= hi) return -1;
    const int pg = __ldg(ptb + (pos >> p.page_shift));
    return pg * page + (pos & (page - 1));
  };
  int r0[NSTAGE - 1], r1[NSTAGE - 1], q0[QD], q1[QD];
  if constexpr (!IDXS) {
#pragma unroll
    for (int t = 0; t < NSTAGE - 1; ++t) {
      r0[t] = row_of(t, kl);
      r1[t] = row_of(t, kl + 32);
    }
#pragma unroll
    for (int i = 0; i < QD; ++i) {
      q0[i] = row_of(NSTAGE - 1 + i, kl);
      q1[i] = row_of(NSTAGE - 1 + i, kl + 32);
    }
  }
  auto idx_issue = [&](int t) {     // page indices of tile t -> idxr[t % IDXD] (threads 0..BN-1, one key each)
    if (tid < BN) {
      const int pos = lo + t * BN + tid;
      const bool v = (t < nt_past) && (pos < hi);
      cp_async4(smem_u32(idxr + (t % IDXD) * BN + tid), ptb + (v ? (pos >> p.page_shift) : 0), v);
    }
  };
  auto ridx = [&](int t, int k) -> int {   // flat row of key k of tile t from the index ring (-1 = none)
    const int pos = lo + t * BN + k;
    if (t >= nt_past || pos >= hi) return -1;
    return idxr[(t % IDXD) * BN + k] * page + (pos & (page - 1));
  };
  float4 qcos[QIT], qsin[QIT], kcos, ksin;
  if (p.rope) {
#pragma unroll
    for (int i = 0; i < QIT; ++i) {
      const int it = tid + i * NTHR;
      const int r = (it >> 3) % HROWS, pp = it & 7;
      const int pos = min(seq + (r >> 3), p.tmax - 1);
      qcos[i] = __ldg(reinterpret_cast<const float4*>(p.cos_t + (size_t)pos * 32 + pp * 4));
      qsin[i] = __ldg(reinterpret_cast<const float4*>(p.sin_t + (size_t)pos * 32 + pp * 4));
    }
    const int pos = min(seq + nj, p.tmax - 1);
    kcos = __ldg(reinterpret_cast<const float4*>(p.cos_t + (size_t)pos * 32 + npp * 4));
    ksin = __ldg(reinterpret_cast<const float4*>(p.sin_t + (size_t)pos * 32 + npp * 4));
  }

  // ---- 3. start the ring (all threads: 4 x 16 B per tile)
  auto issue = [&](int t, int ra, int rb) {
    if (t < nt_past) {
      const unsigned dk0 = smem_u32(ring + (t % NSTAGE) * STG);
      const unsigned dv = dk0 + BN * KR + part * 16;
      const size_t off = (size_t)h0 * HD + part * 16;
      const size_t oa = (size_t)(ra >= 0 ? ra : 0) * row_w + off;
      const size_t ob = (size_t)(rb >= 0 ? rb : 0) * row_w + off;
      const int ch0 = (VM >= 3) ? (part ^ (kl & 7)) : part;    // (kl + 32) & 7 == kl & 7
      cp_async16(dk0 + kl * KR + ch0 * 16, p.kc + oa, ra >= 0);
      cp_async16(dk0 + (kl + 32) * KR + ch0 * 16, p.kc + ob, rb >= 0);
      cp_async16(dv + kl * KR, p.vc + oa, ra >= 0);
      cp_async16(dv + (kl + 32) * KR, p.vc + ob, rb >= 0);
    }
    cp_commit();
  };
  if constexpr (IDXS) {
    for (int t = 0; t < NSTAGE - 1 + IDXL; ++t) idx_issue(t);
    cp_commit();
    cp_async_wait_all();
    __syncthreads();
#pragma unroll
    for (int t = 0; t < NSTAGE - 1; ++t) issue(t, ridx(t, kl), ridx(t, kl + 32));
  } else {
#pragma unroll
    for (int t = 0; t < NSTAGE - 1; ++t) issue(t, r0[t], r1[t]);
  }
  if (last_split) {   // zero the new-token tile (rows >= L must not hold NaN patterns)
    uint4* z4 = reinterpret_cast<uint4*>(newst);
    for (int i = tid; i < 2 * NEWROWS * KR / 16; i += NTHR) z4[i] = make_uint4(0u, 0u, 0u, 0u);
  }

  // ---- 4. queries: RMS-norm (+ RoPE), E4M3, into qs[hh][r][64]; rows r = j * 8 + gq
#pragma unroll
  for (int i = 0; i < QIT; ++i) {
    const int it = tid + i * NTHR;
    const int prow = it >> 3, pp = it & 7;
    const int hh = prow / HROWS, r = prow % HROWS;
    float x[8];
    const unsigned w4[4] = {qraw[i].x, qraw[i].y, qraw[i].z, qraw[i].w};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      x[2 * k] = __uint_as_float(w4[k] << 16);
      x[2 * k + 1] = __uint_as_float(w4[k] & 0xffff0000u);
    }
    float ss = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) ss += x[k] * x[k];
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    float rn = rsqrtf(ss * (1.0f / HD) + 1e-5f);
    if (p.dbg & 1) rn = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) x[k] *= rn;
    if (p.rope) {
      const float cv[4] = {qcos[i].x, qcos[i].y, qcos[i].z, qcos[i].w};
      const float sv[4] = {qsin[i].x, qsin[i].y, qsin[i].z, qsin[i].w};
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float e = x[2 * k], o = x[2 * k + 1];
        x[2 * k] = e * cv[k] - o * sv[k];
        x[2 * k + 1] = e * sv[k] + o * cv[k];
      }
    }
    const unsigned q01 = f2_to_e4m3x2(x[0], x[1]), q23 = f2_to_e4m3x2(x[2], x[3]);
    const unsigned q45 = f2_to_e4m3x2(x[4], x[5]), q67 = f2_to_e4m3x2(x[6], x[7]);
    if (it < 2 * HROWS * 8) {
      if constexpr (VM == 4) {   // [64 rows][128 B = head 0 | head 1], 128B swizzle (as K): A operand from smem
        const int ob = hh * HD + pp * 8;
        *reinterpret_cast<uint2*>(qs + r * 128 + ((((ob >> 4) ^ (r & 7)) << 4) | (ob & 15))) =
            make_uint2(q01 | (q23 << 16), q45 | (q67 << 16));
      } else {
        *reinterpret_cast<uint2*>(qs + (hh * HROWS + r) * 64 + pp * 8) = make_uint2(q01 | (q23 << 16), q45 | (q67 << 16));
      }
    }
  }

""",
    _DD4,
    r"""#pragma unroll
    for (int k = 0; k < 8; ++k) {    // the reference quantizes x / scale
      x[k] = __fdiv_rn(x[k], ksc);
      v[k] = __fdiv_rn(v[k], vsc);
    }
    kn0 = f2_to_e4m3x2(x[0], x[1]) | ((unsigned)f2_to_e4m3x2(x[2], x[3]) << 16);
    kn1 = f2_to_e4m3x2(x[4], x[5]) | ((unsigned)f2_to_e4m3x2(x[6], x[7]) << 16);
    vn0 = f2_to_e4m3x2(v[0], v[1]) | ((unsigned)f2_to_e4m3x2(v[2], v[3]) << 16);
    vn1 = f2_to_e4m3x2(v[4], v[5]) | ((unsigned)f2_to_e4m3x2(v[6], v[7]) << 16);
    if (own_new) {
      const long long rowc = p.loc[b * L + nj];
      const size_t off = (size_t)rowc * row_w + (h0 + nhh) * HD + npp * 8;
      *reinterpret_cast<uint2*>(p.kc + off) = make_uint2(kn0, kn1);
      *reinterpret_cast<uint2*>(p.vc + off) = make_uint2(vn0, vn1);
    }
  }
  if constexpr (VM == 4) fence_async_smem();   // q tile -> async proxy (wgmma A operand)
  __syncthreads();
""",
    _DD5,
    _DD32,
    r"""    for (int t = 0; t < n_tiles; ++t) {
      cp_wait<NSTAGE - 2>();
      __syncthreads();
      if constexpr (IDXS) {
        const int tn = t + NSTAGE - 1;
        const int ra = ridx(tn, kl), rb = ridx(tn, kl + 32);
        idx_issue(tn + IDXL);
""",
    _DD9,
    r"""      if ((is_new && kbase >= L) || (p.dbg & 2)) continue;
      const unsigned char* kst = is_new ? newst : ring + (t % NSTAGE) * STAGE;
      const unsigned char* vst = kst + (is_new ? NEWROWS : BN) * KROW;
      const int pos0 = (is_new ? seq : lo + t * BN) + kbase;
      float sc[4] = {0.f, 0.f, 0.f, 0.f};
      {
        const unsigned ka = smem_u32(kst + (kbase + g) * KROW + hh * HD + c * 8);
#pragma unroll
        for (int k2 = 0; k2 < 2; ++k2) {
          unsigned a[4];
          lds64(ka + k2 * 32, a[0], a[2]);
          lds64(ka + 8 * KROW + k2 * 32, a[1], a[3]);
          mma_e4m3(sc, a, qb[k2][0], qb[k2][1]);
        }
      }
      // keys g (sc[0], sc[1]) and g+8 (sc[2], sc[3]); queries 2c, 2c+1
      bool v0, v8;
      if (is_new) {
        v0 = g < L;
        v8 = (g + 8) < L;
      } else {
        v0 = (pos0 + g < hi) && (pos0 + g >= wlo);
        v8 = (pos0 + g + 8 < hi) && (pos0 + g + 8 >= wlo);
      }
      sc[0] = v0 ? sc[0] * sl2 : -INFINITY;
      sc[1] = v0 ? sc[1] * sl2 : -INFINITY;
      sc[2] = v8 ? sc[2] * sl2 : -INFINITY;
      sc[3] = v8 ? sc[3] * sl2 : -INFINITY;
""",
    _DD33,
    r"""          ae[m] = e4m3x2_to_f16x2((unsigned short)prmt(rv[m], 0x0020u));
          ao[m] = e4m3x2_to_f16x2((unsigned short)prmt(rv[m], 0x0031u));
        }
        // A fragment order: a0a1 (row g, keys 0-7) = M0, a2a3 (row g+8) = M1, a4a5 (keys 8-15) = M2, a6a7 = M3
        mma_f16(o[2 * jj], ae, pb0, pb1);
        mma_f16(o[2 * jj + 1], ao, pb0, pb1);
      }
    }
    cp_wait<0>();
    __syncthreads();
    // ---- partials at the logit-0 reference into smem: xo[warp][query 0..7][64 dims]
    float* xo = reinterpret_cast<float*>(ring);
    float* xl = xo + 8 * 8 * 64;
#pragma unroll
    for (int sh = 4; sh < 32; sh <<= 1) {
      l0 += __shfl_xor_sync(0xffffffffu, l0, sh);
      l1 += __shfl_xor_sync(0xffffffffu, l1, sh);
    }
    const float f0 = fast_exp2(mref0 - LSE_REF), f1 = fast_exp2(mref1 - LSE_REF);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int jj = i >> 1, par = i & 1;
      const int dlo = 2 * (16 * jj + g) + par, dhi = 2 * (16 * jj + 8 + g) + par;
      xo[(warp * 8 + 2 * c) * 64 + dlo] = o[i][0] * f0 * vsc;
      xo[(warp * 8 + 2 * c + 1) * 64 + dlo] = o[i][1] * f1 * vsc;
      xo[(warp * 8 + 2 * c) * 64 + dhi] = o[i][2] * f0 * vsc;
      xo[(warp * 8 + 2 * c + 1) * 64 + dhi] = o[i][3] * f1 * vsc;
    }
    if (g == 0) {
      xl[warp * 8 + 2 * c] = l0 * f0;
      xl[warp * 8 + 2 * c + 1] = l1 * f1;
    }
    __syncthreads();
    for (int it = tid; it < 2 * 8 * 16; it += NTHR) {        // (head, q head, 4 dims)
      const int d4 = it & 15, gq = (it >> 4) & 7, h_ = it >> 7;
      float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f, lsum = 0.f;
#pragma unroll
      for (int k = 0; k < KS; ++k) {
        const int w = h_ + 2 * k;
        const float4 v = *reinterpret_cast<const float4*>(xo + (w * 8 + gq) * 64 + d4 * 4);
        a0 += v.x; a1 += v.y; a2 += v.z; a3 += v.w;
        lsum += xl[w * 8 + gq];
      }
      const size_t wrow = (size_t)b * hq + (h0 + h_) * 8 + gq;
""",
    _DD34,
    _DD10,
    _DD35,
    '      if (p.dbg & 2) continue;\n',
    _DD11,
    r"""    const float e0 = fast_exp2(m0r - LSE_REF), e1 = fast_exp2(m1r - LSE_REF);
    const float vs = vsc * (VM == 2 ? 256.f : 1.f);   // VM 2 holds V * 2^-8
    const float f0 = e0 * vs, f1 = e1 * vs;
    const size_t wr0 = (size_t)(b * L + jr0) * hq + (h0 + hh) * 8 + g;
    const size_t wr1 = (size_t)(b * L + jr1) * hq + (h0 + hh) * 8 + g;
#pragma unroll
    for (int nd = 0; nd < 8; ++nd) {
      const int dim = 8 * nd + 2 * c;
""",
    _DD36,
    _DD12,
    _DD37,
    '  if (VM >= 3) return 1024 + NSTAGE * BN * 128 * 2 + (VM == 4 ? 2 : 1) * 2 * BN * 128 + 2 * L * 8 * 64 + 2 * 16 * 128\n                      + (VM >= 4 ? 8 * BN * 4 : 0);\n  return NSTAGE * STAGE + 2 * ((L == 1) ? 16 : L * 8) * 64 + 2 * ((L == 1) ? 16 : (VM == 0 ? 64 : 16)) * KROW\n         + ((L != 1 && VM != 0) ? BN * VROW : 0) + ((L == 1 && VM == 1) ? 8 * BN * 4 : 0);\n}\n',
    _DD14,
    r"""  cudaLaunchConfig_t cfg{};
  cfg.gridDim = grid; cfg.blockDim = dim3(NTHR); cfg.dynamicSmemBytes = smem; cfg.stream = st;
  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  if (prm.dbg & 128) { cfg.attrs = &attr; cfg.numAttrs = 1; }
  cudaLaunchKernelEx(&cfg, attn_fused<L, NS, VM>, prm);
""",
    _DD15,
    '  if (L == 1) attn_launch_t<1, 3, 1>(prm, grid, st);\n  else attn_launch_t<8, 4, 5>(prm, grid, st);\n\n}\n\n',
))
DECL=r"""
void attn_run(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq,
              torch::Tensor loc, torch::Tensor ksc, torch::Tensor vsc, torch::Tensor cos_t, torch::Tensor sin_t,
              torch::Tensor out, torch::Tensor ws, torch::Tensor wsl, torch::Tensor cnt, int64_t L, int64_t n_split,
              int64_t hq, int64_t hkv, int64_t page_shift, int64_t window, int64_t rope, double scale_log2,
              int64_t nstage, int64_t dbg, int64_t vm);
"""
_c2_mod=None
def _c2_build():
    global _c2_mod
    if _c2_mod is None:
        os.environ.setdefault('TORCH_CUDA_ARCH_LIST','9.0a')
        _c2_mod=load_inline(name='okc_claude_c2mf',cpp_sources=DECL,cuda_sources=CUDA_SRC,
                         functions=['attn_run'],extra_cuda_cflags=['-O3','-std=c++20','-Xptxas=-v'],verbose=False)
    return _c2_mod

@triton.jit
def merge_new(Q, KC, VC, LOC, SEQ, KS, VS, CO, SI, WS, WL, OUT,
              HQ:tl.constexpr,HKV:tl.constexpr,B:tl.constexpr,SPLIT:tl.constexpr,BS:tl.constexpr,
              SCALE:tl.constexpr,PDL:tl.constexpr,TMAX:tl.constexpr):
    hr=tl.program_id(0);b=hr//HQ;qh=hr%HQ;h=qh//8
    d=tl.arange(0,64);qw:tl.constexpr=(2*HQ+2*HKV)*64
    seq=tl.load(SEQ+b);ksc=tl.load(KS);vsc=tl.load(VS)
    qi=tl.load(Q+b*qw+qh*64+d).to(tl.float32)
    qp=tl.load(Q+b*qw+qh*64+(d^1)).to(tl.float32)
    ki=tl.load(Q+b*qw+HQ*64+h*64+d).to(tl.float32)
    kp=tl.load(Q+b*qw+HQ*64+h*64+(d^1)).to(tl.float32)
    rnq=tl.rsqrt(tl.sum(qi*qi,0)/64+1e-5);rnk=tl.rsqrt(tl.sum(ki*ki,0)/64+1e-5)
    co=tl.load(CO+tl.minimum(seq,TMAX-1)*32+d//2);si=tl.load(SI+tl.minimum(seq,TMAX-1)*32+d//2)
    sign=tl.where(d%2==0,-1.,1.)
    q=((qi*rnq)*co+sign*(qp*rnq)*si).to(tl.float8e4nv).to(tl.float32)
    k=(((ki*rnk)*co+sign*(kp*rnk)*si)/ksc).to(tl.float8e4nv)
    vi=tl.load(Q+b*qw+(HQ+HKV)*64+h*64+d).to(tl.float32)
    v=(vi/vsc).to(tl.float8e4nv)
    loc=tl.load(LOC+b)
    tl.store(KC+loc*HKV*64+h*64+d,k,mask=qh%8==0)
    tl.store(VC+loc*HKV*64+h*64+d,v,mask=qh%8==0)
    weight=tl.exp2(tl.sum(q*k.to(tl.float32),0)*ksc*SCALE)
    anew=weight*v.to(tl.float32)*vsc
    gate=tl.load(Q+b*qw+(HQ+2*HKV)*64+qh*64+d).to(tl.float32)
    if PDL: tl.extra.cuda.gdc_wait()
    s=tl.arange(0,BS)
    old=tl.load(WS+(s[:,None]*B*HQ+hr)*64+d[None,:],s[:,None]<SPLIT,0)
    den=tl.load(WL+s*B*HQ+hr,s<SPLIT,0)
    val=(tl.sum(old,0)+anew * 1.3877787807814457e-17)/(tl.sum(den,0)+weight * 1.3877787807814457e-17)
    val=val*tl.rsqrt(tl.sum(val*val,0)/64+1e-5)*tl.sigmoid(gate)
    tl.store(OUT+hr*64+d,val.to(tl.bfloat16))

def _c2_run(data,over=None):
    cfg=data['config'];qkv=data['qkv'];pt=data['page_table']
    b,l,hq,hkv,page=[cfg[k] for k in ('batch','q_len','num_q_heads','num_kv_heads','page_size')]
    assert l==1 and cfg['window']>0
    opts=dict(split=8,pdl=True);opts.update(over or {})
    ns=opts['split'];pdl=opts['pdl'];nrows=b*hq
    co,si=_rope_table(cfg['rope_theta'],64,qkv.device)
    out=torch.empty((b,1,hq*64),device=qkv.device,dtype=torch.bfloat16)
    ws=torch.empty((ns,nrows,64),device=qkv.device,dtype=torch.float32)
    wl=torch.empty((ns,nrows),device=qkv.device,dtype=torch.float32)
    scale=cfg['sm_scale']*LOG2E*cfg['qk_scale_factor']
    _c2_build().attn_run(qkv,data['k_cache'],data['v_cache'],pt,data['seq_lens'],data['cache_loc'],
        data['k_scale'],data['v_scale'],co,si,out,ws,wl,pt,1,ns,hq,hkv,page.bit_length()-1,
        cfg['window'],1,scale,3,128*int(pdl),1)
    merge_new[(b*hq,)](qkv,data['k_cache'],data['v_cache'],data['cache_loc'],data['seq_lens'],
        data['k_scale'],data['v_scale'],co,si,ws,wl,out,HQ=hq,HKV=hkv,B=b,SPLIT=ns,
        BS=triton.next_power_of_2(ns),SCALE=scale,PDL=pdl,TMAX=ROPE_POSITIONS,num_warps=4,launch_pdl=pdl)
    return out



_d1_p3_mod=None
_d1_p3_decl='''void p1_run(torch::Tensor qkv,torch::Tensor kc,torch::Tensor vc,torch::Tensor pt,torch::Tensor seq,
  torch::Tensor ksc,torch::Tensor vsc,torch::Tensor co,torch::Tensor si,torch::Tensor ws,torch::Tensor wsl,
  int64_t hq,int64_t hkv,int64_t ps,int64_t window,double sl2,int64_t tn,bool pdl);
void v1_run(torch::Tensor qkv,torch::Tensor kc,torch::Tensor vc,torch::Tensor pt,torch::Tensor seq,
  torch::Tensor ksc,torch::Tensor vsc,torch::Tensor co,torch::Tensor si,torch::Tensor ws,torch::Tensor wsl,
  int64_t hq,int64_t hkv,int64_t ps,int64_t window,double sl2,int64_t tn,bool pdl);'''
_D1_P3_SRC = ''.join((
    '#include <torch/extension.h>\n#include <ATen/cuda/CUDAContext.h>\n',
    _DD0,
    r"""#ifndef LSE_REF
#define LSE_REF 56.0f  // claude-attn-fix lsefix: partial sums kept at 2^(m - 56), not 2^m (FP32 overflow at logit ~83 otherwise)
#endif
// P1: one tile per producer; swap-AB primitives, disjoint slabs, no atomic combine.
__device__ __forceinline__ int swz(int q) {return ((q>>1)&1)|((q&4)<<2);}
template<int TN>
__global__ void decode_tile(AttnParams p, bool pdl) {
  constexpr int NT=TN*4, KS=TN/16, QIT=(128+NT-1)/NT;
  if(pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  __shared__ __align__(16) unsigned char kv[2*TN*KROW];
  __shared__ float xo[2*KS*8*64], xl[2*KS*8];
  int tid=threadIdx.x, lane=tid&31, warp=tid>>5;
  int hh=warp&1, ks=warp>>1, g=lane>>2,c=lane&3;
  int b=blockIdx.y,h0=blockIdx.z*2,s=blockIdx.x;
  const int seqg=(p.pt_stride<<p.page_shift)-1;   // claude-attn: guessed seq = capacity - 1 (attn-183)
  const int log_=max(0,seqg-p.window+1)+s*TN;
  int pgg[2];
#pragma unroll
  for(int i=0;i<2;i++) {int kk=(tid+i*NT)>>3, posg=log_+kk; pgg[i]=(posg<seqg)?max(0,__ldg(p.pt+(size_t)b*p.pt_stride+(posg>>p.page_shift))):0;}
  float4 cg[2], sg[2];
#pragma unroll
  for(int k2=0;k2<2;k2++) {int pp=k2*4+c; const float* cp=p.cos_t+(size_t)min(seqg,p.tmax-1)*32+pp*4; const float* sp=p.sin_t+(size_t)min(seqg,p.tmax-1)*32+pp*4; asm volatile("ld.global.nc.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(cg[k2].x),"=f"(cg[k2].y),"=f"(cg[k2].z),"=f"(cg[k2].w) : "l"(cp) : "memory"); asm volatile("ld.global.nc.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(sg[k2].x),"=f"(sg[k2].y),"=f"(sg[k2].z),"=f"(sg[k2].w) : "l"(sp) : "memory");}
  int seq=__ldg(p.seq+b), row_w=p.hkv*64,qkv_w=(2*p.hq+2*p.hkv)*64;
  const bool hit=(seq==seqg);
  int lo=max(0,seq-p.window+1)+s*TN, page=1<<p.page_shift;
  float ksc=__ldg(p.ksc),vsc=__ldg(p.vsc);
  uint4 qr[2];
#pragma unroll
  for(int k2=0;k2<2;k2++)
    qr[k2]=__ldg((const uint4*)(p.qkv+(size_t)b*qkv_w+(h0*8+hh*8+g)*64+k2*32+c*8));
  // All threads issue the complete 128-byte rows, before query math.
  uint4 kvk[2], kvv[2];   // K/V rows of the guessed positions: depend on the guessed page indices only
#pragma unroll
  for(int i=0;i<2;i++) {
    int unit=tid+i*NT, kk=unit>>3,part=unit&7,posg=log_+kk;
    bool vg=posg<seqg;
    size_t off=((size_t)pgg[i]*page+(posg&(page-1)))*row_w+h0*64+part*16;
    kvk[i]=vg?__ldg((const uint4*)(p.kc+off)):make_uint4(0,0,0,0);
    kvv[i]=vg?__ldg((const uint4*)(p.vc+off)):make_uint4(0,0,0,0);
  }
  if(!hit) {   // the guess missed: reload the real window
#pragma unroll
    for(int i=0;i<2;i++) {
      int unit=tid+i*NT, kk=unit>>3,part=unit&7,pos=lo+kk;
      bool valid=pos<seq;
      int pg=valid?__ldg(p.pt+(size_t)b*p.pt_stride+(pos>>p.page_shift)):0;
      size_t off=((size_t)pg*page+(pos&(page-1)))*row_w+h0*64+part*16;
      kvk[i]=valid?__ldg((const uint4*)(p.kc+off)):make_uint4(0,0,0,0);
      kvv[i]=valid?__ldg((const uint4*)(p.vc+off)):make_uint4(0,0,0,0);
    }
  }
#pragma unroll
  for(int i=0;i<2;i++) {
    int unit=tid+i*NT, kk=unit>>3,part=unit&7;
    *(uint4*)(kv+kk*KROW+part*16)=kvk[i];
    *(uint4*)(kv+(TN+kk)*KROW+part*16)=kvv[i];
  }


  float x[2][8], ss=0;
#pragma unroll
  for(int k2=0;k2<2;k2++) {
    unsigned qw[4]={qr[k2].x,qr[k2].y,qr[k2].z,qr[k2].w};
#pragma unroll
    for(int z=0;z<4;z++) {
      x[k2][2*z]=__uint_as_float(qw[z]<<16);
      x[k2][2*z+1]=__uint_as_float(qw[z]&0xffff0000u);
    }
#pragma unroll
    for(int z=0;z<8;z++) ss+=x[k2][z]*x[k2][z];
  }
  ss+=__shfl_xor_sync(0xffffffffu,ss,1);
  ss+=__shfl_xor_sync(0xffffffffu,ss,2);
  float rn=rsqrtf(ss/64+1e-5f);
  unsigned qb[2][2];
#pragma unroll
  for(int k2=0;k2<2;k2++) {
    int pp=k2*4+c;
    float4 cv=cg[k2], sv=sg[k2];
    if(!hit) {cv=__ldg((const float4*)(p.cos_t+(size_t)min(seq,p.tmax-1)*32+pp*4));
              sv=__ldg((const float4*)(p.sin_t+(size_t)min(seq,p.tmax-1)*32+pp*4));}
    float co[4]={cv.x,cv.y,cv.z,cv.w},si[4]={sv.x,sv.y,sv.z,sv.w};
    qb[k2][0]=qb[k2][1]=0;
#pragma unroll
    for(int z=0;z<4;z++) {
      float a=x[k2][2*z]*rn,bb=x[k2][2*z+1]*rn;
      unsigned q=f2_to_e4m3x2(a*co[z]-bb*si[z],a*si[z]+bb*co[z]);
      qb[k2][z/2]|=q<<(16*(z%2));
    }
  }
  __syncthreads();
  float sc[4]={0,0,0,0};
#pragma unroll
  for(int k2=0;k2<2;k2++) {
    unsigned a[4];
    unsigned ka=smem_u32(kv+(ks*16+g)*KROW+hh*64+c*8+k2*32);
    lds64(ka,a[0],a[2]);lds64(ka+8*KROW,a[1],a[3]);
    mma_e4m3(sc,a,qb[k2][0],qb[k2][1]);
  }
  float sl2=p.scale_log2*ksc;
  bool v0=lo+ks*16+g<seq,v8=lo+ks*16+g+8<seq;
  sc[0]=v0?sc[0]*sl2:-INFINITY;sc[1]=v0?sc[1]*sl2:-INFINITY;
  sc[2]=v8?sc[2]*sl2:-INFINITY;sc[3]=v8?sc[3]*sl2:-INFINITY;
  float m0=fmaxf(-1e30f,fmaxf(sc[0],sc[2])),m1=fmaxf(-1e30f,fmaxf(sc[1],sc[3]));
#pragma unroll
  for(int sh=4;sh<32;sh*=2) {m0=fmaxf(m0,__shfl_xor_sync(0xffffffffu,m0,sh));m1=fmaxf(m1,__shfl_xor_sync(0xffffffffu,m1,sh));}
  sc[0]=fast_exp2(sc[0]-m0);sc[1]=fast_exp2(sc[1]-m1);
  sc[2]=fast_exp2(sc[2]-m0);sc[3]=fast_exp2(sc[3]-m1);
  float l0=sc[0]+sc[2],l1=sc[1]+sc[3];
  unsigned pb0=movm_trans(f2_to_f16x2(sc[0],sc[1])),pb1=movm_trans(f2_to_f16x2(sc[2],sc[3]));
  float o[4][4]={};
  int vmat=lane>>3,vr=lane&7,vkey=ks*16+(vmat>>1)*8+vr;
#pragma unroll
  for(int jj=0;jj<2;jj++) {
    unsigned rv[4];
    ldsm_x4_trans(rv,smem_u32(kv+(TN+vkey)*KROW+hh*64+jj*32+(vmat&1)*16));
    unsigned ae[4],ao[4];
#pragma unroll
    for(int z=0;z<4;z++) {ae[z]=e4m3x2_to_f16x2((unsigned short)prmt(rv[z],0x0020u));ao[z]=e4m3x2_to_f16x2((unsigned short)prmt(rv[z],0x0031u));}
    mma_f16(o[2*jj],ae,pb0,pb1);mma_f16(o[2*jj+1],ao,pb0,pb1);
  }
#pragma unroll
  for(int sh=4;sh<32;sh*=2) {l0+=__shfl_xor_sync(0xffffffffu,l0,sh);l1+=__shfl_xor_sync(0xffffffffu,l1,sh);}
  float f0=fast_exp2(m0 - LSE_REF),f1=fast_exp2(m1 - LSE_REF);
#pragma unroll
  for(int z=0;z<4;z++) {
    int jj=z>>1,par=z&1,dlo=2*(16*jj+g)+par,dhi=dlo+16;
    xo[(warp*8+2*c)*64+(dlo^swz(2*c))]=o[z][0]*f0*vsc;
    xo[(warp*8+2*c+1)*64+(dlo^swz(2*c+1))]=o[z][1]*f1*vsc;
    xo[(warp*8+2*c)*64+(dhi^swz(2*c))]=o[z][2]*f0*vsc;
    xo[(warp*8+2*c+1)*64+(dhi^swz(2*c+1))]=o[z][3]*f1*vsc;
  }
  if(g==0) {xl[warp*8+2*c]=l0*f0;xl[warp*8+2*c+1]=l1*f1;}
  __syncthreads();
  for(int it=tid;it<256;it+=NT) {
    int d4=it&15,gq=(it>>4)&7,h=it>>7;
    float4 sum=make_float4(0,0,0,0);float ls=0;
#pragma unroll
    for(int k=0;k<KS;k++) {
      int w=h+2*k;float4 v=*(const float4*)(xo+(w*8+gq)*64+((d4*4)^(swz(gq)&~3)));
      sum.x+=v.x;sum.y+=v.y;sum.z+=v.z;sum.w+=v.w;ls+=xl[w*8+gq];
    }
    size_t row=(size_t)s*gridDim.y*p.hq+b*p.hq+(h0+h)*8+gq;
    if(swz(gq)&1) {float t=sum.x;sum.x=sum.y;sum.y=t;t=sum.z;sum.z=sum.w;sum.w=t;}
    *(float4*)(p.ws+row*64+d4*4)=sum;
    if(d4==0) p.wsl[row]=ls;
  }
}

template<int TN>
void launch_tile(AttnParams p,dim3 grid,cudaStream_t st,bool pdl) {
  cudaLaunchConfig_t cfg={};cfg.gridDim=grid;cfg.blockDim=TN*4;cfg.stream=st;
  cudaLaunchAttribute a[1]={};
  if(pdl) {a[0].id=cudaLaunchAttributeProgrammaticStreamSerialization;a[0].val.programmaticStreamSerializationAllowed=1;cfg.attrs=a;cfg.numAttrs=1;}
  cudaLaunchKernelEx(&cfg,decode_tile<TN>,p,pdl);
}

DEVI void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
DEVI void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
DEVI void wg_wait0() { asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory"); }
DEVI void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
DEVI unsigned long long wg_desc(unsigned addr) {
  return (unsigned long long)((addr & 0x3FFFFu) >> 4) | (64ull << 16) | (64ull << 32) | (1ull << 62);
}
""",
    _DD26,
    _DD27,
    _DD28,
    _DD38,
    r"""DEVI void wg_qk64_pair_commit(float* d, const unsigned* a0, const unsigned* a1, unsigned long long desc0) {
  const unsigned long long desc1 = desc0 + 2ull;
  asm volatile(
      "{\n.reg .pred p0, p1;\nsetp.ne.b32 p0, 0, 0;\nsetp.ne.b32 p1, 1, 0;\n"
      "wgmma.fence.sync.aligned;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
      "{%32, %33, %34, %35}, %40, p0, 1, 1;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
      "{%36, %37, %38, %39}, %41, p1, 1, 1;\n"
      "wgmma.commit_group.sync.aligned;\n"
      "wgmma.wait_group.sync.aligned 0;\n}\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]),
        "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]),
        "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]),
        "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31])
      : "r"(a0[0]), "r"(a0[1]), "r"(a0[2]), "r"(a0[3]),
        "r"(a1[0]), "r"(a1[1]), "r"(a1[2]), "r"(a1[3]),
        "l"(desc0), "l"(desc1)
      : "memory");
}
template<int TN, bool SPEC = true, bool PAGE1 = true>
__global__ void __launch_bounds__(128, 2) verify_tile_p3(AttnParams p, bool pdl) {
  static_assert(TN == 64, "verify_tile_p3 requires TN == 64");
  constexpr int NT = 128;
  constexpr int L = 8;
  constexpr int HQ = 16;
  constexpr int HKV = 2;
  constexpr int W = 2048;
  constexpr int HROWS = 64;
  constexpr int ROW_W = HKV * 64;
  constexpr int QKV_W = (2 * HQ + 2 * HKV) * 64;
  if (pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  __shared__ __align__(1024) unsigned char smem_k[64 * 128];
  __shared__ __align__(1024) unsigned char smem_v[2 * 64 * 128];
  __shared__ __align__(128) unsigned char qs[2 * HROWS * 64];

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int wg = blockIdx.z;
  const int w4 = warp & 3;
  const int g = lane >> 2;
  const int c = lane & 3;
  const int s = blockIdx.x;
  const int b = blockIdx.y;
  const int pp = tid & 7;
  const int j0 = tid >> 6;
  const int kk0 = tid >> 3;

  // Phase 1: Issue all independent first-hop global loads (page table, RoPE, seq, scales, Q)
  const int seqg = (PAGE1 ? p.pt_stride : (p.pt_stride << p.page_shift)) - L;
  const int log_ = max(0, seqg - (W - 1)) + s * 64;
  const int* pt_b = p.pt + (size_t)b * p.pt_stride;
  int pgg[4] = {0, 0, 0, 0};
  float4 cg[4], sg[4];
  if constexpr (SPEC) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int kk = kk0 + i * 16;
      const int posg = log_ + kk;
      pgg[i] = (posg < seqg && seqg > 0) ? max(0, __ldg(pt_b + (PAGE1 ? posg : (posg >> p.page_shift)))) : 0;
    }
#pragma unroll
    for (int m = 0; m < 4; ++m) {
      const int pos_q = min(max(0, seqg) + j0 + m * 2, p.tmax - 1);
      const size_t roff = (size_t)(unsigned)pos_q * 32 + pp * 4;
      asm volatile("ld.global.nc.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(cg[m].x),"=f"(cg[m].y),"=f"(cg[m].z),"=f"(cg[m].w) : "l"(p.cos_t + roff) : "memory");
      asm volatile("ld.global.nc.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(sg[m].x),"=f"(sg[m].y),"=f"(sg[m].z),"=f"(sg[m].w) : "l"(p.sin_t + roff) : "memory");
    }
  }
  const int seq = __ldg(p.seq + b);
  const bool hit = SPEC && (seq == seqg);
  const int lo = max(0, seq - (W - 1)) + s * 64;
  float ksc, vsc;
  asm volatile("ld.global.nc.f32 %0, [%1];" : "=f"(ksc) : "l"(p.ksc) : "memory");
  asm volatile("ld.global.nc.f32 %0, [%1];" : "=f"(vsc) : "l"(p.vsc) : "memory");
  uint4 qraw[4];
  const unsigned short* qkv_b = p.qkv + (size_t)(b * L) * QKV_W + pp * 8;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int prow = wg * 64 + kk0 + i * 16;
    const int hh = prow >> 6, r = prow & 63;
    const int j = r >> 3, gq = r & 7;
    qraw[i] = __ldg(reinterpret_cast<const uint4*>(qkv_b + (unsigned)(j * QKV_W + (hh * 8 + gq) * 64)));
  }

  // Phase 2: Issue second-hop speculative K/V 128B row loads immediately upon pgg[0..1] arrival
  const unsigned char* kc_p = p.kc + (pp << 4);
  const unsigned char* vc_p = p.vc + (pp << 4);
  uint4 kvk[4], kvv[4];
  if constexpr (SPEC) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int kk = kk0 + i * 16;
      const int posg = log_ + kk;
      const bool vg = (posg < seqg && seqg > 0);
      const unsigned r = PAGE1 ? (unsigned)pgg[i] : (((unsigned)pgg[i] << p.page_shift) | ((unsigned)posg & ((1u << p.page_shift) - 1u)));
      const size_t off = (size_t)r << 7;
      kvk[i] = vg ? __ldg(reinterpret_cast<const uint4*>(kc_p + off)) : make_uint4(0, 0, 0, 0);
      kvv[i] = vg ? __ldg(reinterpret_cast<const uint4*>(vc_p + off)) : make_uint4(0, 0, 0, 0);
    }
  }
  if (!hit) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int kk = kk0 + i * 16;
      const int pos = lo + kk;
      const bool valid = (pos < seq);
      const int pg = valid ? max(0, __ldg(pt_b + (PAGE1 ? pos : (pos >> p.page_shift)))) : 0;
      const unsigned r = PAGE1 ? (unsigned)pg : (((unsigned)pg << p.page_shift) | ((unsigned)pos & ((1u << p.page_shift) - 1u)));
      const size_t off = (size_t)r << 7;
      kvk[i] = valid ? __ldg(reinterpret_cast<const uint4*>(kc_p + off)) : make_uint4(0, 0, 0, 0);
      kvv[i] = valid ? __ldg(reinterpret_cast<const uint4*>(vc_p + off)) : make_uint4(0, 0, 0, 0);
    }
#pragma unroll
    for (int m = 0; m < 4; ++m) {
      const int pos_q = min(seq + j0 + m * 2, p.tmax - 1);
      const size_t roff = (size_t)(unsigned)pos_q * 32 + pp * 4;
      cg[m] = __ldg(reinterpret_cast<const float4*>(p.cos_t + roff));
      sg[m] = __ldg(reinterpret_cast<const float4*>(p.sin_t + roff));
    }
  }
  asm volatile("" : "+r"(qraw[0].x), "+r"(qraw[1].x), "+r"(qraw[2].x), "+r"(qraw[3].x), "+f"(ksc), "+f"(vsc));

  // Phase 3: Compute Q RMSNorm + RoPE + qs shared stores FIRST while kvk/kvv second-hop DRAM loads are in flight!
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int prow = wg * 64 + kk0 + i * 16;
    float x[8];
    const unsigned w4_q[4] = {qraw[i].x, qraw[i].y, qraw[i].z, qraw[i].w};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      x[2 * k] = __uint_as_float(w4_q[k] << 16);
      x[2 * k + 1] = __uint_as_float(w4_q[k] & 0xffff0000u);
    }
    float ss = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) ss = fmaf(x[k], x[k], ss);
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    float rn;
    asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(rn) : "f"(fmaf(ss, 1.0f / 64.0f, 1e-5f)));
    const float4 cv = cg[i], sv = sg[i];
    const float co[4] = {cv.x, cv.y, cv.z, cv.w}, si[4] = {sv.x, sv.y, sv.z, sv.w};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float e = x[2 * k] * rn, o_v = x[2 * k + 1] * rn;
      x[2 * k] = fmaf(e, co[k], -o_v * si[k]);
      x[2 * k + 1] = fmaf(e, si[k], o_v * co[k]);
    }
    const unsigned q01 = f2_to_e4m3x2(x[0], x[1]), q23 = f2_to_e4m3x2(x[2], x[3]);
    const unsigned q45 = f2_to_e4m3x2(x[4], x[5]), q67 = f2_to_e4m3x2(x[6], x[7]);
    *reinterpret_cast<uint2*>(qs + prow * 64 + pp * 8) = make_uint2(q01 | (q23 << 16), q45 | (q67 << 16));
  }

  // Phase 4: Retire kvk/kvv loads, convert V FP8->FP16 in registers, store smem_k and smem_v
  const int hh_v = pp >> 2;
  const int ch = 2 * (pp & 3);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int kk = kk0 + i * 16;
    *reinterpret_cast<uint4*>(smem_k + kk * 128 + ((pp ^ (kk & 7)) << 4)) = kvk[i];
    uint4 h0v, h1v;
    cvt_v4(kvv[i].x, h0v.x, h0v.y);
    cvt_v4(kvv[i].y, h0v.z, h0v.w);
    cvt_v4(kvv[i].z, h1v.x, h1v.y);
    cvt_v4(kvv[i].w, h1v.z, h1v.w);
    unsigned char* vb = smem_v + hh_v * 64 * 128 + kk * 128;
    *reinterpret_cast<uint4*>(vb + ((ch ^ (kk & 7)) << 4)) = h0v;
    *reinterpret_cast<uint4*>(vb + (((ch + 1) ^ (kk & 7)) << 4)) = h1v;
  }
  __syncthreads();
  fence_async_smem();

  unsigned qa[2][4];
  const unsigned qbase = smem_u32(qs + (wg * HROWS + w4 * 16 + g) * 64 + c * 4);
  asm volatile(
      "ld.shared.u32 %0, [%8];\n"
      "ld.shared.u32 %1, [%8+512];\n"
      "ld.shared.u32 %2, [%8+16];\n"
      "ld.shared.u32 %3, [%8+528];\n"
      "ld.shared.u32 %4, [%8+32];\n"
      "ld.shared.u32 %5, [%8+544];\n"
      "ld.shared.u32 %6, [%8+48];\n"
      "ld.shared.u32 %7, [%8+560];\n"
      : "=r"(qa[0][0]), "=r"(qa[0][1]), "=r"(qa[0][2]), "=r"(qa[0][3]),
        "=r"(qa[1][0]), "=r"(qa[1][1]), "=r"(qa[1][2]), "=r"(qa[1][3])
      : "r"(qbase));
  const int jr0 = 2 * w4, jr1 = 2 * w4 + 1;
  const float sl2 = p.scale_log2 * ksc;
  const int wlo = seq - (W - 1);
  const unsigned long long kdesc0 = wg_desc(smem_u32(smem_k) + wg * 64);
  const unsigned long long vdesc0 = wg_desc(smem_u32(smem_v + wg * 64 * 128));

  float s_acc[32];
  wg_qk64_pair_commit(s_acc, qa[0], qa[1], kdesc0);

  const bool interior = (lo + 64 <= seq) && (lo >= wlo + L - 1);
  if (!interior) {
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int kk = nt * 8 + c * 2 + e;
        const int pos = lo + kk;
        const bool w0 = (pos < seq) && (pos >= wlo + jr0);
        const bool w1 = (pos < seq) && (pos >= wlo + jr1);
        if (!w0) s_acc[4 * nt + e] = -INFINITY;
        if (!w1) s_acc[4 * nt + 2 + e] = -INFINITY;
      }
    }
  }
  float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
    mx0 = fmaxf(mx0, fmaxf(s_acc[4 * nt], s_acc[4 * nt + 1]));
    mx1 = fmaxf(mx1, fmaxf(s_acc[4 * nt + 2], s_acc[4 * nt + 3]));
  }
  mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
  mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
  mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
  mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
  const float m0r = (mx0 == -INFINITY) ? -1.0e30f : mx0 * sl2;
  const float m1r = (mx1 == -INFINITY) ? -1.0e30f : mx1 * sl2;
  const float nm0 = -m0r, nm1 = -m1r;
  float p_val[32];
  float l0 = 0.f, l1 = 0.f;
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      p_val[4 * nt + e] = fast_exp2(fmaf(s_acc[4 * nt + e], sl2, nm0));
      p_val[4 * nt + 2 + e] = fast_exp2(fmaf(s_acc[4 * nt + 2 + e], sl2, nm1));
      l0 += p_val[4 * nt + e];
      l1 += p_val[4 * nt + 2 + e];
    }
  }
  unsigned pa[4][4];
#pragma unroll
  for (int kq = 0; kq < 4; ++kq) {
    pa[kq][0] = f2_to_f16x2(p_val[8 * kq + 0], p_val[8 * kq + 1]);
    pa[kq][1] = f2_to_f16x2(p_val[8 * kq + 2], p_val[8 * kq + 3]);
    pa[kq][2] = f2_to_f16x2(p_val[8 * kq + 4], p_val[8 * kq + 5]);
    pa[kq][3] = f2_to_f16x2(p_val[8 * kq + 6], p_val[8 * kq + 7]);
  }
  float o[32];
  wg_fence();
  wg_pv_first(o, pa[0], vdesc0);
#pragma unroll
  for (int kq = 1; kq < 4; ++kq) wg_pv(o, pa[kq], vdesc0 + (unsigned long long)(kq * 2048 >> 4));
  wg_commit();

  // Overlap quad shuffles, exp2(m - LSE_REF), and wsl writes under the 4 HGMMA PV ops
  l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
  l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
  const float e0 = fast_exp2(m0r - LSE_REF), e1 = fast_exp2(m1r - LSE_REF);
  const float f0 = e0 * vsc, f1 = e1 * vsc;
  const size_t wr0 = (size_t)((s * gridDim.y + b) * (L * HQ) + jr0 * HQ + wg * 8 + g);
  if (c == 0) {
    p.wsl[wr0] = l0 * e0;
    p.wsl[wr0 + HQ] = l1 * e1;
  }
  wg_wait0();
  float* ws0 = p.ws + wr0 * 64 + 2 * c;
#pragma unroll
  for (int nd = 0; nd < 8; ++nd) {
    *reinterpret_cast<float2*>(ws0 + 8 * nd) = make_float2(o[4 * nd] * f0, o[4 * nd + 1] * f0);
    *reinterpret_cast<float2*>(ws0 + HQ * 64 + 8 * nd) = make_float2(o[4 * nd + 2] * f1, o[4 * nd + 3] * f1);
  }
}

void p1_run(torch::Tensor qkv,torch::Tensor kc,torch::Tensor vc,torch::Tensor pt,torch::Tensor seq,
""",
    _DD39,
    '  dim3 grid(ws.size(0),qkv.size(0),hkv/2);auto st=at::cuda::getCurrentCUDAStream();\n  launch_tile<64>(p,grid,st,pdl);\n}\nvoid v1_run(torch::Tensor qkv,torch::Tensor kc,torch::Tensor vc,torch::Tensor pt,torch::Tensor seq,\n',
    _DD39,
    r"""  dim3 grid(ws.size(0),pt.size(0),hkv);auto st=at::cuda::getCurrentCUDAStream();
  cudaLaunchConfig_t cfg={};cfg.gridDim=grid;cfg.blockDim=128;cfg.stream=st;
  cudaLaunchAttribute a[1]={};
  if(pdl) {a[0].id=cudaLaunchAttributeProgrammaticStreamSerialization;a[0].val.programmaticStreamSerializationAllowed=1;cfg.attrs=a;cfg.numAttrs=1;}
  if (tn == -64) cudaLaunchKernelEx(&cfg,verify_tile_p3<64, false, true>,p,pdl);
  else cudaLaunchKernelEx(&cfg,verify_tile_p3<64, true, true>,p,pdl);
}
""",
))
def _d1_p3_build():
    global _d1_p3_mod
    if _d1_p3_mod is None:
        _d1_p3_mod=load_inline(name='okc_pisl17_sliding_headsplit_v1',cpp_sources=_d1_p3_decl,
            cuda_sources=_D1_P3_SRC,
            functions=['p1_run', 'v1_run'],extra_cuda_cflags=['-O3','-std=c++20','-Xptxas=-v'],verbose=False)
    return _d1_p3_mod

def _v1s_p3_run(data,tn=64,pdl=True,spec=True):
    cfg=data['config'];b,l,hq,hkv=[cfg[k] for k in ('batch','q_len','num_q_heads','num_kv_heads')]
    q=data['qkv'];pt=data['page_table'];ns=triton.cdiv(cfg['window']-1,tn);nrows=b*l*hq
    ws=torch.empty((ns,nrows,64),device=q.device,dtype=torch.float32)
    wl=torch.empty((ns,nrows),device=q.device,dtype=torch.float32)
    out=torch.empty((b,l,hq*64),device=q.device,dtype=torch.bfloat16)
    co,si=_rope_table(cfg['rope_theta'],64,q.device)
    scale=cfg['sm_scale']*cfg['qk_scale_factor']*LOG2E
    _d1_p3_build().v1_run(q,data['k_cache'],data['v_cache'],pt,data['seq_lens'],data['k_scale'],data['v_scale'],co,si,ws,wl,
                  hq,hkv,cfg['page_size'].bit_length()-1,cfg['window'],scale,tn if spec else -tn,pdl)
    gq = 2 if b == 1 else 1
    merge_verify[(nrows//gq,)](q,data['k_cache'],data['v_cache'],data['cache_loc'],data['seq_lens'],
        data['k_scale'],data['v_scale'],co,si,ws,wl,out,HQ=hq,HKV=hkv,B=b,L=l,NS=ns,
        BS=triton.next_power_of_2(ns),GQ=gq,QSCALE=cfg['qk_scale_factor'],SCALE=cfg['sm_scale']*LOG2E,
        PDL=pdl,TMAX=ROPE_POSITIONS,num_warps=V1S_MERGE_WARPS,launch_pdl=pdl)
    return out

V1S_MERGE_WARPS = 8  # b1-5 sliding verify merge_verify warps (v24: 4; 8 = 0.91% faster b1 sliding verify, se 0.36, 12 lab blocks 183147Z-box-sh-83782; 2 and 16 slower)
# c5-stack-attn v25: merge warp counts (codex27 sweep1 attn-50558/50551; b32 lost 2.0% at 8 warps, receipt 054126Z-box-sh-3)
D1_MERGE_WARPS = 4   # b1-4 sliding decode merge_new warps (8 = 0.63% slower b1, lab 181733Z-box-sh-66470)
GRP_MERGE_WARPS = 8  # b8-32 sliding decode grouped merge warps for b <= GRP_MERGE_W8_MAXB (v24: 4)
GRP_MERGE_W8_MAXB = 32  # pi-b10-1 gmx32 22c833d8; largest batch that uses GRP_MERGE_WARPS

def _d1_p3_run(data,tn=32,pdl=True):
    cfg=data['config'];b,hq,hkv=[cfg[k] for k in ('batch','num_q_heads','num_kv_heads')]
    q=data['qkv'];pt=data['page_table'];ns=triton.cdiv(cfg['window']-1,tn)
    ws=torch.empty((ns,b*hq,64),device=q.device,dtype=torch.float32)
    wl=torch.empty((ns,b*hq),device=q.device,dtype=torch.float32)
    out=torch.empty((b,1,hq*64),device=q.device,dtype=torch.bfloat16)
    co,si=_rope_table(cfg['rope_theta'],64,q.device)
    scale=cfg['sm_scale']*cfg['qk_scale_factor']*LOG2E
    _d1_p3_build().p1_run(q,data['k_cache'],data['v_cache'],pt,data['seq_lens'],data['k_scale'],data['v_scale'],co,si,ws,wl,
                  hq,hkv,cfg['page_size'].bit_length()-1,cfg['window'],scale,tn,pdl)
    merge_new[(b*hq,)](q,data['k_cache'],data['v_cache'],data['cache_loc'],data['seq_lens'],data['k_scale'],data['v_scale'],
                       co,si,ws,wl,out,HQ=hq,HKV=hkv,B=b,SPLIT=ns,BS=triton.next_power_of_2(ns),SCALE=scale,PDL=pdl,
                       TMAX=ROPE_POSITIONS,num_warps=D1_MERGE_WARPS,launch_pdl=pdl)
    return out


@triton.jit
def _pi_merge_group(Q,KC,VC,LOC,SEQ,KS,VS,CO,SI,WS,WL,OUT,
                B:tl.constexpr,HQ:tl.constexpr,HKV:tl.constexpr,SPLIT:tl.constexpr,BS:tl.constexpr,
                GROUP:tl.constexpr,SCALE:tl.constexpr,TMAX:tl.constexpr,PDL:tl.constexpr,UNMASK:tl.constexpr=False):
    pg=tl.program_id(0); b=pg//(HQ//GROUP); q0=(pg%(HQ//GROUP))*GROUP; kh=q0//8
    r=tl.arange(0,GROUP);d=tl.arange(0,64);qh=q0+r
    qw:tl.constexpr=(2*HQ+2*HKV)*64
    seq=tl.load(SEQ+b);ks=tl.load(KS);vs=tl.load(VS)
    ki=tl.load(Q+b*qw+HQ*64+kh*64+d).to(tl.float32)
    kp=tl.load(Q+b*qw+HQ*64+kh*64+(d^1)).to(tl.float32)
    rk=tl.rsqrt(tl.sum(ki*ki,0)/64+1e-5)
    co=tl.load(CO+tl.minimum(seq,TMAX-1)*32+d//2);si=tl.load(SI+tl.minimum(seq,TMAX-1)*32+d//2)
    sign=tl.where(d%2==0,-1.,1.)
    k=(((ki*rk)*co+sign*(kp*rk)*si)/ks).to(tl.float8e4nv)
    vi=tl.load(Q+b*qw+(HQ+HKV)*64+kh*64+d).to(tl.float32)
    v=(vi/vs).to(tl.float8e4nv)
    loc=tl.load(LOC+b)
    tl.store(KC+loc*HKV*64+kh*64+d,k,mask=q0%8==0)
    tl.store(VC+loc*HKV*64+kh*64+d,v,mask=q0%8==0)
    qi=tl.load(Q+b*qw+qh[:,None]*64+d[None,:]).to(tl.float32)
    qp=tl.load(Q+b*qw+qh[:,None]*64+(d[None,:]^1)).to(tl.float32)
    rq=tl.rsqrt(tl.sum(qi*qi,1)/64+1e-5)
    q=((qi*rq[:,None])*co[None,:]+sign[None,:]*(qp*rq[:,None])*si[None,:]).to(tl.float8e4nv).to(tl.float32)
    weight=tl.exp2(tl.sum(q*k.to(tl.float32)[None,:],1)*ks*SCALE)
    anew=weight[:,None]*v.to(tl.float32)[None,:]*vs
    gate=tl.load(Q+b*qw+(HQ+2*HKV)*64+qh[:,None]*64+d[None,:]).to(tl.float32)
    if PDL:tl.extra.cuda.gdc_wait()
    ss=tl.arange(0,BS);hr=b*HQ+qh
    if UNMASK and SPLIT == BS:
        old=tl.load(WS+(ss[:,None,None]*B*HQ+hr[None,:,None])*64+d[None,None,:])
        den=tl.load(WL+ss[:,None]*B*HQ+hr[None,:])
    else:
        old=tl.load(WS+(ss[:,None,None]*B*HQ+hr[None,:,None])*64+d[None,None,:],ss[:,None,None]<SPLIT,0)
        den=tl.load(WL+ss[:,None]*B*HQ+hr[None,:],ss[:,None]<SPLIT,0)
    val=(tl.sum(old,0)+anew * 1.3877787807814457e-17)/(tl.sum(den,0)+weight * 1.3877787807814457e-17)[:,None]
    val=val*tl.rsqrt(tl.sum(val*val,1)/64+1e-5)[:,None]*tl.sigmoid(gate)
    tl.store(OUT+hr[:,None]*64+d[None,:],val.to(tl.bfloat16))

def _pi_r6b_run(data,group=2,split=None):
    cfg=data['config'];q=data['qkv'];pt=data['page_table']
    b,hq,hkv,page=[cfg[k] for k in ('batch','num_q_heads','num_kv_heads','page_size')]
    ns=split or max(1,256//b);nrows=b*hq
    co,si=_rope_table(cfg['rope_theta'],64,q.device)
    out=torch.empty((b,1,hq*64),device=q.device,dtype=torch.bfloat16)
    ws=torch.empty((ns,nrows,64),device=q.device,dtype=torch.float32)
    wl=torch.empty((ns,nrows),device=q.device,dtype=torch.float32)
    scale=cfg['sm_scale']*cfg['qk_scale_factor']*LOG2E
    _r4_build().attn_run(q,data['k_cache'],data['v_cache'],pt,data['seq_lens'],data['cache_loc'],
        data['k_scale'],data['v_scale'],co,si,out,ws,wl,pt,1,ns,hq,hkv,page.bit_length()-1,
        cfg['window'],1,scale,3,128,1)
    _pi_merge_group[(b*hq//group,)](q,data['k_cache'],data['v_cache'],data['cache_loc'],data['seq_lens'],
        data['k_scale'],data['v_scale'],co,si,ws,wl,out,B=b,HQ=hq,HKV=hkv,SPLIT=ns,BS=triton.next_power_of_2(ns),
        GROUP=group,SCALE=scale,TMAX=ROPE_POSITIONS,PDL=True,UNMASK=(b>=32),num_warps=(GRP_MERGE_WARPS if b <= GRP_MERGE_W8_MAXB else 4),launch_pdl=True)
    return out

# Shape-only selection. All input-dependent work remains inside timed kernels.
_d1_owner_kernel = kernel_fn
def kernel_fn(data):
    c = data['config']; b = c['batch']; page = c['page_size']
    supported = (c['q_len'] == 1 and c['window'] == 2048 and c['rope_theta'] and
                 c['head_dim'] == 64 and c['num_q_heads'] == 16 and c['num_kv_heads'] == 2 and
                 page > 0 and page & (page - 1) == 0 and
                 all(data[k].is_contiguous() for k in
                     ('qkv', 'k_cache', 'v_cache', 'seq_lens', 'cache_loc')))
    if supported and 1 <= b <= 4:
        return _d1_p3_run(data, tn=64, pdl=True)
    if supported and 8 <= b <= 32:
        return _pi_r6b_run(data, group=2, split=max(1, 256 // b))
    return _d1_owner_kernel(data)

if torch.cuda.is_available():
    _PAR_BUILDS.append(_d1_p3_build)

# R3 composed derivatives; parent eaf8425779f26dca04cdcc7756bd7df47e4709a731b1e947a4081bc2427c3c01
# R2B: full-attention producer with disjoint FP32 partials. Separate compilation
# leaves the already-measured owner kernels unchanged. No data-derived cache.
_FULL_SLAB_SRC = ''.join((
    r"""#ifndef LSE_REF
#define LSE_REF 56.0f  // claude-attn-fix lsefix: partial sums kept at 2^(m - 56), not 2^m (FP32 overflow at logit ~83 otherwise)
#endif

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
// ---- fused gated attention decode (one launch per call). No torch deps here.
// CTA = (split s, request b, kv-head pair hg). 256 threads = 8 warps.
//   warp w: local kv head hh = w & 1; decode (L=1): key slice ks = w >> 1 (4 slices of 16 keys per 64-key tile);
//   verify (L=8): row half rh = (w >> 1) & 1 (tokens 4rh..4rh+3), key half kh = w >> 2 (32 keys per tile).
// Tiles of 64 keys: K and V rows of both kv heads (128 B each) land in a 4-stage cp.async ring (fp8),
// V is converted once per tile to an f16 buffer (ldmatrix.trans for the PV B operand).
// QK: mma m16n8k32 e4m3 (queries rounded to E4M3 after RMS-norm/RoPE, as FA3 does), PV: mma m16n8k16 f16.
// The block's new tokens are one extra tile written from registers (also stored to the cache).
// Combine: every partial is scaled to the logit-0 reference (|logit| <= ~47 since q and k are RMS-normed),
// merged across warps in smem, added into an fp32 workspace with atomics; the last CTA of (b, hg) finishes
// o / l -> rmsnorm -> * sigmoid(gate) -> bf16 and re-zeroes the workspace.

#define DEVI __device__ __forceinline__

struct AttnParams {
  const unsigned short* qkv;   // bf16 bits [B*L, (2*hq + 2*hkv) * 64]
  unsigned char* kc;           // e4m3 [rows, hkv * 64]
  unsigned char* vc;
  const int* pt;               // [B, pt_stride]
  const int* seq;              // [B]
  const long long* loc;        // [B*L]
  const float* ksc;
  const float* vsc;
  const float* cos_t;          // [tmax, 32]
  const float* sin_t;
  unsigned short* out;         // bf16 [B*L, hq * 64]
  float* ws;                   // [B*L*hq*64]
  float* wsl;                  // [B*L*hq]
  unsigned* cnt;               // [B * hkv/2]
  int pt_stride, n_split, hq, hkv, page_shift, window, rope, tmax;
  float scale_log2;            // sm_scale * log2(e) * qk_scale_factor (k_scale applied in-kernel)
  int dbg;                     // lab ablations: 1 no q math, 2 no tile compute, 4 no combine, 8 no new tokens
};

constexpr int HD = 64;
constexpr int BN = 64;
constexpr int NTHR = 256;
constexpr int KROW = 144;                  // smem bytes per fp8 key row (both heads 128 B + 16 pad)
constexpr int VROW = 272;                  // smem bytes per f16 V row (2 heads * 64 * 2 B + 16 pad)
constexpr int STAGE = BN * KROW * 2;       // K rows then V rows
constexpr float NEG_BIG = -1.0e30f;

""",
    _DD40,
    r"""          w0 = (pos < hi) && (pos >= wlo + jr0);
          w1 = (pos < hi) && (pos >= wlo + jr1);
        }
        if (!w0) sc[nt][e] = -INFINITY;
        if (!w1) sc[nt][2 + e] = -INFINITY;
      }
    }
  }
  float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
  for (int nt = 0; nt < NTL; ++nt) {
    mx0 = fmaxf(mx0, fmaxf(sc[nt][0], sc[nt][1]));
    mx1 = fmaxf(mx1, fmaxf(sc[nt][2], sc[nt][3]));
""",
    _DD1,
    r"""      o[nd][0] *= a0;
      o[nd][1] *= a0;
      o[nd][2] *= a1;
      o[nd][3] *= a1;
    }
  }
  const float nm0 = -m0r, nm1 = -m1r;
#pragma unroll
  for (int nt = 0; nt < NTL; ++nt) {
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      sc[nt][e] = fast_exp2(fmaf(sc[nt][e], sl2, nm0));
      sc[nt][2 + e] = fast_exp2(fmaf(sc[nt][2 + e], sl2, nm1));
      l0r += sc[nt][e];
      l1r += sc[nt][2 + e];
    }
  }
  unsigned pa[NTL / 2][4];
#pragma unroll
  for (int kq = 0; kq < NTL / 2; ++kq) {
    pa[kq][0] = f2_to_f16x2(sc[2 * kq][0], sc[2 * kq][1]);
    pa[kq][1] = f2_to_f16x2(sc[2 * kq][2], sc[2 * kq][3]);
    pa[kq][2] = f2_to_f16x2(sc[2 * kq + 1][0], sc[2 * kq + 1][1]);
    pa[kq][3] = f2_to_f16x2(sc[2 * kq + 1][2], sc[2 * kq + 1][3]);
  }
  __syncthreads();   // the shared f16 V tile is complete
#pragma unroll
  for (int kq = 0; kq < NTL / 2; ++kq) {
#pragma unroll
    for (int dp = 0; dp < 4; ++dp) {
      unsigned rv[4];
      ldsm_x4_trans(rv, vaddr + kq * 16 * VROW + dp * 32);
      mma_f16(o[2 * dp], pa[kq], rv[0], rv[1]);
      mma_f16(o[2 * dp + 1], pa[kq], rv[2], rv[3]);
    }
  }
}

// ---- wgmma (VM 3): one warpgroup per kv head, M = 64 rows (8 tokens x 8 q heads), A operands from registers
DEVI void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
DEVI void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
DEVI void wg_wait0() { asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory"); }
// smem matrix descriptor, 128B swizzle, LBO = SBO = 1024 B (8 rows x 128 B; LBO unused for one atom per row)
DEVI unsigned long long wg_desc(unsigned addr) {
  return (unsigned long long)((addr & 0x3FFFFu) >> 4) | (64ull << 16) | (64ull << 32) | (1ull << 62);
}
// S[64 x 64] (+)= Q[64 x 32] (e4m3 regs) * K^T (e4m3, K-major smem)
""",
    _DD26,
    '// first k-step: D = A * B (scale-d = 0); write-only outputs so no non-wgmma instruction defines the accumulators\n',
    _DD27,
    r"""DEVI void wg_qk16_first(float* d, const unsigned* a, unsigned long long desc) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, 0, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, p, 1, 1;\n}\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
// SS variants: A (Q) from smem too
DEVI void wg_qk64_ss(float* d, unsigned long long adesc, unsigned long long bdesc, int acc) {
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
      : "l"(adesc), "l"(bdesc), "r"(acc));
}
DEVI void wg_qk64_ss_first(float* d, unsigned long long adesc, unsigned long long bdesc) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, 0, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
      "%32, %33, p, 1, 1;\n}\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]),
        "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]),
        "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]),
        "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31])
      : "l"(adesc), "l"(bdesc));
}
DEVI void wg_qk16_ss(float* d, unsigned long long adesc, unsigned long long bdesc, int acc) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %10, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7}, %8, %9, p, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "l"(adesc), "l"(bdesc), "r"(acc));
}
DEVI void wg_qk16_ss_first(float* d, unsigned long long adesc, unsigned long long bdesc) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, 0, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7}, %8, %9, p, 1, 1;\n}\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7])
      : "l"(adesc), "l"(bdesc));
}
DEVI void wg_qk16(float* d, const unsigned* a, unsigned long long desc, int acc) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %13, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, p, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(acc));
}
// O[64 x 64] += P[64 x 16] (f16 regs) * V[16 keys x 64 dims] (f16 smem, MN-major -> trans-b = 1)
""",
    _DD28,
    '\n',
    _DD29,
    _DD30,
    r"""  // Each split owns its output slab. The merge waits for every producer CTA.
  float* slab = p.ws + (size_t)blockIdx.x * gridDim.y * L * p.hq * HD;
  float* slab_l = p.wsl + (size_t)blockIdx.x * gridDim.y * L * p.hq;
  if (p.dbg & 64) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");


  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int g = lane >> 2;
  const int c = lane & 3;
  const int s = blockIdx.x;
  const int b = blockIdx.y;
  const int hg = blockIdx.z;
  const int h0 = hg * 2;
  const int hq = p.hq, hkv = p.hkv;
  const int qkv_w = (2 * hq + 2 * hkv) * HD;
  const int row_w = hkv * HD;
  const int page = 1 << p.page_shift;
  const bool last_split = (s == p.n_split - 1);
  const bool early_idx = (L == 1) && IDXS && (p.window == 0);   // chain P1 (CTA-uniform)
  const int cap_h = p.pt_stride << p.page_shift;                 // positions the page table holds (host shape)
  const int per_h = ((cap_h + p.n_split - 1) / p.n_split + BN - 1) / BN * BN;
  if (early_idx) {   // chain P1: page indices first; bounds from the table width (no seq dependence)
    const int* ptb0 = p.pt + (size_t)b * p.pt_stride;
    if (tid < BN) {
#pragma unroll
      for (int t = 0; t < NSTAGE - 1 + IDXL; ++t) {
        const int pos = s * per_h + t * BN + tid;
        const bool v = (t * BN + tid < per_h) && (pos < cap_h);
        cp_async4(smem_u32(idxr + (t % IDXD) * BN + tid), ptb0 + (v ? (pos >> p.page_shift) : 0), v);
      }
    }
    cp_commit();
  }

  // ---- 1. loads that need nothing: seq, raw queries, raw new k/v
  const int seq = __shfl_sync(0xffffffffu, __ldg(p.seq + b), 0);
  uint4 qraw[QIT];
#pragma unroll
  for (int i = 0; i < QIT; ++i) {
    const int it = (tid + i * NTHR + ((int)blockIdx.x * 72)) & (QIT * NTHR - 1);   // chain: rotated q order
    const int prow = it >> 3, pp = it & 7;
    const int hh = prow / HROWS, r = prow % HROWS;
    const int j = r >> 3, gq = r & 7;
    qraw[i] = make_uint4(0u, 0u, 0u, 0u);
    if (it < 2 * HROWS * 8 && r < L * 8)
      qraw[i] = ldg_nc_v4(p.qkv + (size_t)(b * L + j) * qkv_w + ((h0 + hh) * 8 + gq) * HD + pp * 8);
  }
  const bool own_new = last_split && tid < 16 * L;
  const int nrow = tid >> 3, nj = nrow >> 1, nhh = nrow & 1, npp = tid & 7;
  uint4 kraw = make_uint4(0u, 0u, 0u, 0u), vraw = kraw;
  if (own_new) {
    const size_t base = (size_t)(b * L + nj) * qkv_w;
    kraw = __ldg(reinterpret_cast<const uint4*>(p.qkv + base + (hq + h0 + nhh) * HD + npp * 8));
    vraw = __ldg(reinterpret_cast<const uint4*>(p.qkv + base + (hq + hkv + h0 + nhh) * HD + npp * 8));
  }
  const float ksc = ldg_nc_f32(p.ksc);
  const float vsc = ldg_nc_f32(p.vsc);
  const int* ptb = p.pt + (size_t)b * p.pt_stride;

  // ---- 2. this CTA's past keys and the first page indices
  const int lo_all = p.window > 0 ? max(seq - (p.window - 1), 0) : 0;
  const int n_past = seq - lo_all;
  const int per = early_idx ? per_h : ((n_past + p.n_split - 1) / p.n_split + BN - 1) / BN * BN;
  const int lo = lo_all + s * per;
  const int hi = min(lo + per, seq);
  const int nt_past = hi > lo ? (hi - lo + BN - 1) / BN : 0;
  const int n_tiles = nt_past + (last_split ? 1 : 0);
  const int kl = tid >> 3;
  const int part = tid & 7;
  auto row_of = [&](int t, int k) -> int {
    const int pos = lo + t * BN + k;
    if (t >= nt_past || pos >= hi) return -1;
    const int pg = __ldg(ptb + (pos >> p.page_shift));
    return pg * page + (pos & (page - 1));
  };
  int r0[NSTAGE - 1], r1[NSTAGE - 1], q0[QD], q1[QD];
  if constexpr (!IDXS) {
#pragma unroll
    for (int t = 0; t < NSTAGE - 1; ++t) {
      r0[t] = row_of(t, kl);
      r1[t] = row_of(t, kl + 32);
    }
#pragma unroll
    for (int i = 0; i < QD; ++i) {
      q0[i] = row_of(NSTAGE - 1 + i, kl);
      q1[i] = row_of(NSTAGE - 1 + i, kl + 32);
    }
  }
  auto idx_issue = [&](int t) {     // page indices of tile t -> idxr[t % IDXD] (threads 0..BN-1, one key each)
    if (tid < BN) {
      const int pos = lo + t * BN + tid;
      const bool v = early_idx ? ((t * BN + tid < per) && (pos < cap_h)) : ((t < nt_past) && (pos < hi));
      cp_async4(smem_u32(idxr + (t % IDXD) * BN + tid), ptb + (v ? (pos >> p.page_shift) : 0), v);
    }
  };
  auto ridx = [&](int t, int k) -> int {   // flat row of key k of tile t from the index ring (-1 = none)
    const int raw = idxr[(t % IDXD) * BN + k];
    const int pos = lo + t * BN + k;
    return (t < nt_past && pos < hi) ? (raw * page + (pos & (page - 1))) : -1;
  };
  float4 qcos[QIT], qsin[QIT], kcos, ksin;
  if (p.rope) {
""",
    _DD41,
    r"""      const unsigned dk0 = smem_u32(ring + (t % NSTAGE) * STG);
      const unsigned dv = dk0 + BN * KR + part * 16;
      const size_t off = (size_t)h0 * HD + part * 16;
      const size_t oa = (size_t)(ra >= 0 ? ra : 0) * row_w + off;
      const size_t ob = (size_t)(rb >= 0 ? rb : 0) * row_w + off;
      const int ch0 = (VM >= 3) ? (part ^ (kl & 7)) : part;    // (kl + 32) & 7 == kl & 7
      cp_async16(dk0 + kl * KR + ch0 * 16, p.kc + oa, ra >= 0);
      cp_async16(dk0 + (kl + 32) * KR + ch0 * 16, p.kc + ob, rb >= 0);
      cp_async16(dv + kl * KR, p.vc + oa, ra >= 0);
      cp_async16(dv + (kl + 32) * KR, p.vc + ob, rb >= 0);
    }
    cp_commit();
  };
  // ---- 4. queries: RMS-norm (+ RoPE), E4M3, into qs[hh][r][64]; rows r = j * 8 + gq
#pragma unroll
  for (int i = 0; i < QIT; ++i) {
    const int it = (tid + i * NTHR + ((int)blockIdx.x * 72)) & (QIT * NTHR - 1);   // chain: rotated q order
    const int prow = it >> 3, pp = it & 7;
    const int hh = prow / HROWS, r = prow % HROWS;
    float x[8];
    const unsigned w4[4] = {qraw[i].x, qraw[i].y, qraw[i].z, qraw[i].w};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      x[2 * k] = __uint_as_float(w4[k] << 16);
      x[2 * k + 1] = __uint_as_float(w4[k] & 0xffff0000u);
    }
    float ss = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) ss += x[k] * x[k];
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    float rn = rsqrtf(ss * (1.0f / HD) + 1e-5f);
    if (0) rn = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) x[k] *= rn;
    if (p.rope) {
      const float cv[4] = {qcos[i].x, qcos[i].y, qcos[i].z, qcos[i].w};
      const float sv[4] = {qsin[i].x, qsin[i].y, qsin[i].z, qsin[i].w};
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float e = x[2 * k], o = x[2 * k + 1];
        x[2 * k] = e * cv[k] - o * sv[k];
        x[2 * k + 1] = e * sv[k] + o * cv[k];
      }
    }
    const unsigned q01 = f2_to_e4m3x2(x[0], x[1]), q23 = f2_to_e4m3x2(x[2], x[3]);
    const unsigned q45 = f2_to_e4m3x2(x[4], x[5]), q67 = f2_to_e4m3x2(x[6], x[7]);
    if (it < 2 * HROWS * 8) {
      if constexpr (VM == 4) {   // [64 rows][128 B = head 0 | head 1], 128B swizzle (as K): A operand from smem
        const int ob = hh * HD + pp * 8;
        *reinterpret_cast<uint2*>(qs + r * 128 + ((((ob >> 4) ^ (r & 7)) << 4) | (ob & 15))) =
            make_uint2(q01 | (q23 << 16), q45 | (q67 << 16));
      } else {
        *reinterpret_cast<uint2*>(qs + (hh * HROWS + r) * 64 + pp * 8) = make_uint2(q01 | (q23 << 16), q45 | (q67 << 16));
      }
    }
  }

  if constexpr (IDXS) {
    if (!early_idx) {
      for (int t = 0; t < NSTAGE - 1 + IDXL; ++t) idx_issue(t);
      cp_commit();
    }
    cp_async_wait_all();
    __syncthreads();
#pragma unroll
    for (int t = 0; t < NSTAGE - 1; ++t) issue(t, ridx(t, kl), ridx(t, kl + 32));
  } else {
#pragma unroll
    for (int t = 0; t < NSTAGE - 1; ++t) issue(t, r0[t], r1[t]);
  }
  if (last_split) {   // zero the new-token tile (rows >= L must not hold NaN patterns)
    uint4* z4 = reinterpret_cast<uint4*>(newst);
    for (int i = tid; i < 2 * NEWROWS * KR / 16; i += NTHR) z4[i] = make_uint4(0u, 0u, 0u, 0u);
  }

""",
    _DD4,
    _DD42,
    '    *reinterpret_cast<uint2*>(newst + (NEWROWS + nj) * KR + ob) = make_uint2(vn0, vn1);\n  }\n',
    _DD32,
    r"""    for (int t = 0; t < n_tiles; ++t) {
      cp_wait<NSTAGE - 2>();
      __syncthreads();
      if constexpr (IDXS) {
        const int tn = t + NSTAGE - 1;
        const int ra = ridx(tn, kl), rb = ridx(tn, kl + 32);
        idx_issue(tn + IDXL);
""",
    _DD9,
    r"""      if (is_new && kbase >= L) continue;
      const unsigned char* kst = is_new ? newst : ring + (t % NSTAGE) * STAGE;
      const unsigned char* vst = kst + (is_new ? NEWROWS : BN) * KROW;
      const int pos0 = (is_new ? seq : lo + t * BN) + kbase;
      float sc[4] = {0.f, 0.f, 0.f, 0.f};
      {
        const unsigned ka = smem_u32(kst + (kbase + g) * KROW + hh * HD + c * 8);
#pragma unroll
        for (int k2 = 0; k2 < 2; ++k2) {
          unsigned a[4];
          lds64(ka + k2 * 32, a[0], a[2]);
          lds64(ka + 8 * KROW + k2 * 32, a[1], a[3]);
          mma_e4m3(sc, a, qb[k2][0], qb[k2][1]);
        }
      }
      // keys g (sc[0], sc[1]) and g+8 (sc[2], sc[3]); queries 2c, 2c+1
      bool v0, v8;
      if (is_new) {
        v0 = g < L;
        v8 = (g + 8) < L;
      } else {
        v0 = (pos0 + g < hi);
        v8 = (pos0 + g + 8 < hi);
      }
      sc[0] = v0 ? sc[0] * sl2 : -INFINITY;
      sc[1] = v0 ? sc[1] * sl2 : -INFINITY;
      sc[2] = v8 ? sc[2] * sl2 : -INFINITY;
      sc[3] = v8 ? sc[3] * sl2 : -INFINITY;
""",
    _DD33,
    r"""          cvt_v4(prmt(rv[m], 0x3120u), ae[m], ao[m]);
        }
        // A fragment order: a0a1 (row g, keys 0-7) = M0, a2a3 (row g+8) = M1, a4a5 (keys 8-15) = M2, a6a7 = M3
        mma_f16(o[2 * jj], ae, pb0, pb1);
        mma_f16(o[2 * jj + 1], ao, pb0, pb1);
      }
    }
    cp_wait<0>();
    __syncthreads();
    // ---- partials at the logit-0 reference into smem: xo[warp][query 0..7][64 dims]
    auto swz = [](int q) { return ((q >> 1) & 1) | ((q & 4) << 2); };
    float* xo = reinterpret_cast<float*>(ring);
    float* xl = xo + 8 * 8 * 64;
#pragma unroll
    for (int sh = 4; sh < 32; sh <<= 1) {
      l0 += __shfl_xor_sync(0xffffffffu, l0, sh);
      l1 += __shfl_xor_sync(0xffffffffu, l1, sh);
    }
    const float f0 = fast_exp2(mref0 - LSE_REF), f1 = fast_exp2(mref1 - LSE_REF);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int jj = i >> 1, par = i & 1;
      const int dlo = 2 * (16 * jj + g) + par, dhi = 2 * (16 * jj + 8 + g) + par;
      xo[(warp * 8 + 2 * c) * 64 + (dlo ^ swz(2 * c))] = o[i][0] * f0 * vsc;
      xo[(warp * 8 + 2 * c + 1) * 64 + (dlo ^ swz(2 * c + 1))] = o[i][1] * f1 * vsc;
      xo[(warp * 8 + 2 * c) * 64 + (dhi ^ swz(2 * c))] = o[i][2] * f0 * vsc;
      xo[(warp * 8 + 2 * c + 1) * 64 + (dhi ^ swz(2 * c + 1))] = o[i][3] * f1 * vsc;
    }
    if (g == 0) {
      xl[warp * 8 + 2 * c] = l0 * f0;
      xl[warp * 8 + 2 * c + 1] = l1 * f1;
    }
    __syncthreads();
    for (int it = tid; it < 2 * 8 * 16; it += NTHR) {        // (head, q head, 4 dims)
      const int d4 = it & 15, gq = (it >> 4) & 7, h_ = it >> 7;
      float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f, lsum = 0.f;
#pragma unroll
      for (int k = 0; k < KS; ++k) {
        const int w = h_ + 2 * k;
        const float4 v = *reinterpret_cast<const float4*>(xo + (w * 8 + gq) * 64 + ((d4 * 4) ^ (swz(gq) & ~3)));
        a0 += v.x; a1 += v.y; a2 += v.z; a3 += v.w;
        lsum += xl[w * 8 + gq];
      }
      const size_t wrow = (size_t)b * hq + (h0 + h_) * 8 + gq;
      float* dst = slab + wrow * HD + d4 * 4;
      if (swz(gq) & 1) {
        float t = a0; a0 = a1; a1 = t;
        t = a2; a2 = a3; a3 = t;
      }
      *reinterpret_cast<float4*>(dst) = make_float4(a0, a1, a2, a3);
      if (d4 == 0) slab_l[wrow] = lsum;
    }
  } else if constexpr (VM == 0) {
    // ================= verify: warp = (head hh, m-tile rest): rows 16*rest.. = tokens 2rest, 2rest+1 x 8 heads
    const int mt = rest;
    unsigned qa[2][4];
#pragma unroll
    for (int k2 = 0; k2 < 2; ++k2) {
      const unsigned base = smem_u32(qs + (hh * HROWS + mt * 16) * 64 + k2 * 32 + c * 8);
      lds64(base + g * 64, qa[k2][0], qa[k2][2]);
      lds64(base + (g + 8) * 64, qa[k2][1], qa[k2][3]);
    }
    const int jr0 = 2 * mt, jr1 = 2 * mt + 1;
    float o[8][4];
#pragma unroll
    for (int nd = 0; nd < 8; ++nd)
#pragma unroll
      for (int e = 0; e < 4; ++e) o[nd][e] = 0.f;
    float m0r = NEG_BIG, m1r = NEG_BIG, l0r = 0.f, l1r = 0.f;

    for (int t = 0; t < n_tiles; ++t) {
      cp_wait<NSTAGE - 2>();
      __syncthreads();
      if constexpr (IDXS) {
        const int tn = t + NSTAGE - 1;
        const int ra = ridx(tn, kl), rb = ridx(tn, kl + 32);
        idx_issue(tn + IDXL);
""",
    _DD9,
    _DD10,
    _DD35,
    '      if (p.dbg & 2) continue;\n',
    _DD11,
    r"""    const float e0 = fast_exp2(m0r - LSE_REF), e1 = fast_exp2(m1r - LSE_REF);
    const float vs = vsc * (VM == 2 ? 256.f : 1.f);   // VM 2 holds V * 2^-8
    const float f0 = e0 * vs, f1 = e1 * vs;
    const size_t wr0 = (size_t)(b * L + jr0) * hq + (h0 + hh) * 8 + g;
    const size_t wr1 = (size_t)(b * L + jr1) * hq + (h0 + hh) * 8 + g;
#pragma unroll
    for (int nd = 0; nd < 8; ++nd) {
      const int dim = 8 * nd + 2 * c;
""",
    _DD36,
    _DD12,
    _DD37,
    '  if (VM >= 3) return 1024 + NSTAGE * BN * 128 * 2 + (VM == 4 ? 2 : 1) * 2 * BN * 128 + 2 * L * 8 * 64 + 2 * 16 * 128\n                      + (VM >= 4 ? 8 * BN * 4 : 0);\n  return NSTAGE * STAGE + 2 * ((L == 1) ? 16 : L * 8) * 64 + 2 * ((L == 1) ? 16 : (VM == 0 ? 64 : 16)) * KROW\n         + ((L != 1 && VM != 0) ? BN * VROW : 0) + ((L == 1 && VM == 1) ? 8 * BN * 4 : 0);\n}\n',
    _DD14,
    r"""  cudaLaunchConfig_t cfg={};
  cfg.gridDim=grid;cfg.blockDim=NTHR;cfg.dynamicSmemBytes=smem;cfg.stream=st;
  cudaLaunchAttribute attr={};
  if(prm.dbg & 64) {
    attr.id=cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed=1;
    cfg.attrs=&attr;cfg.numAttrs=1;
  }
""",
    _DD43,
    r"""  dim3 grid((unsigned)n_split, (unsigned)pt.size(0), (unsigned)(hkv / 2));
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  if (L == 1) attn_launch_t<1, 3, 1>(prm, grid, st);
  else attn_launch_t<8, 4, 5>(prm, grid, st);
}

""",
))
# attn-evolver cell_d1f_ca (045e9d1c, d1f 11.49 -> 11.06 us lab): d1f producer K/V 16-B loads via L1 (.ca), this source only
_FULL_SLAB_SRC = _FULL_SLAB_SRC.replace('asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\\n" :: "r"(dst), "l"(src), "r"(valid ? 16 : 0));',
                                        'asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\\n" :: "r"(dst), "l"(src), "r"(valid ? 16 : 0));', 1)
assert '"cp.async.ca.shared.global [%0], [%1], 16, %2;' in _FULL_SLAB_SRC
_FULL_SLAB_DECL = r"""

void attn_run(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq,
              torch::Tensor loc, torch::Tensor ksc, torch::Tensor vsc, torch::Tensor cos_t, torch::Tensor sin_t,
              torch::Tensor out, torch::Tensor ws, torch::Tensor wsl, torch::Tensor cnt, int64_t L, int64_t n_split,
              int64_t hq, int64_t hkv, int64_t page_shift, int64_t window, int64_t rope, double scale_log2,
              int64_t nstage, int64_t dbg, int64_t vm);

"""
_FULL_SLAB_MOD = None
def _full_slab_mod():
    global _FULL_SLAB_MOD
    if _FULL_SLAB_MOD is None:
        os.environ.setdefault('TORCH_CUDA_ARCH_LIST','9.0a')
        _FULL_SLAB_MOD=load_inline(name='okc_c6_fsmf_ca_fp32',cpp_sources=_FULL_SLAB_DECL,
            cuda_sources=_FULL_SLAB_SRC,functions=['attn_run'],extra_cuda_cflags=['-O3','-std=c++20','-Xptxas=-v'],verbose=False)
    return _FULL_SLAB_MOD

def _run_full_slabs(data):
    cfg=data['config'];qkv=data['qkv'];pt=data['page_table']
    if not qkv.is_contiguous():qkv=qkv.contiguous()
    b,l,hq,hkv,d,page=[cfg[k] for k in ('batch','q_len','num_q_heads','num_kv_heads','head_dim','page_size')]
    groups=b*(hkv//2)
    ns=max(1,min(triton.cdiv(pt.shape[1]*page,64),256//groups))
    nrows=b*l*hq;pdl=(l==1)
    ct,st=_rope_table(cfg['rope_theta'] or 500000.,64,qkv.device)
    out=torch.empty((b,l,hq*d),device=qkv.device,dtype=torch.bfloat16)
    ws=torch.empty((ns,nrows,64),device=qkv.device,dtype=torch.float32)
    wsl=torch.empty((ns,nrows),device=qkv.device,dtype=torch.float32)
    _FULL_SLAB_MOD.attn_run(qkv,data['k_cache'],data['v_cache'],pt,data['seq_lens'],data['cache_loc'],
        data['k_scale'],data['v_scale'],ct,st,out,ws,wsl,pt,l,ns,hq,hkv,page.bit_length()-1,
        cfg['window'],int(bool(cfg['rope_theta'])),cfg['sm_scale']*LOG2E*cfg['qk_scale_factor'],
        3 if l==1 else 4,64 if pdl else 0,1 if l==1 else 5)
    _slab_merge[(nrows,)](qkv,out,ws,wsl,NROWS=nrows,HQ=hq,HKV=hkv,L=l,
        SPLIT=ns,BS=triton.next_power_of_2(ns),BR=1,EPS=RMS_EPS,PDL=pdl,launch_pdl=pdl,num_warps=4)
    return out


import triton
import triton.language as tl

@triton.jit
def past_verify(
    qkv_ptr, kc_ptr, vc_ptr, pt_ptr, seq_ptr, loc_ptr, ksc_ptr, vsc_ptr, cos_ptr, sin_ptr,
    out_ptr, ws_ptr, wsl_ptr, cnt_ptr,
    pt_stride, n_split: tl.constexpr, batch: tl.constexpr,
    TMAX: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr, G: tl.constexpr, HPC: tl.constexpr,
    L: tl.constexpr, R: tl.constexpr, D: tl.constexpr, PAGE: tl.constexpr,
    W: tl.constexpr, ROPE: tl.constexpr, QK_SCALE: tl.constexpr, SCALE_LOG2: tl.constexpr,
    EPS: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_L: tl.constexpr, PDL: tl.constexpr, STATIC: tl.constexpr,
):
    KD: tl.constexpr = HPC * D
    BLOCK_M: tl.constexpr = L * R
    QKV_W: tl.constexpr = (2 * HQ + 2 * HKV) * D
    ROW_W: tl.constexpr = HKV * D
    NHG: tl.constexpr = HKV // HPC

    if PDL:
        tl.extra.cuda.gdc_launch_dependents()
    s = tl.program_id(0)
    b = tl.program_id(1)
    hg = tl.program_id(2)
    h0 = hg * HPC
    qh0 = h0 * G

    seq = tl.load(seq_ptr + b)
    ksc = tl.load(ksc_ptr)
    vsc = tl.load(vsc_ptr)

    # ---- queries: row m = j*R + r (block token j, local q head r); col c = local kv head c//D, dim c%D
    m_idx = tl.arange(0, BLOCK_M)
    jm = m_idx // R
    rm = m_idx % R
    c = tl.arange(0, KD)
    dd = c % D
    tokm = b * L + jm
    q_off = tokm[:, None] * QKV_W + (qh0 + rm)[:, None] * D + dd[None, :]
    if HPC == 1 and R == G:
        x = tl.load(qkv_ptr + q_off).to(tl.float32)
    else:
        row_ok = rm < HPC * G
        diag = (c[None, :] // D) == (rm[:, None] // G)
        qmask = row_ok[:, None] & diag
        x = tl.load(qkv_ptr + q_off, mask=qmask, other=0.0).to(tl.float32)
    rq = tl.rsqrt(tl.sum(x * x, axis=1) / D + EPS) * QK_SCALE
    q = x * rq[:, None]
    if ROPE:
        if HPC == 1 and R == G:
            xp = tl.load(qkv_ptr + (q_off ^ 1)).to(tl.float32) * rq[:, None]
        else:
            xp = tl.load(qkv_ptr + (q_off ^ 1), mask=qmask, other=0.0).to(tl.float32) * rq[:, None]
        cs_off = tl.minimum(seq + jm, TMAX - 1)[:, None] * (D // 2) + (dd // 2)[None, :]
        sgn = tl.where((dd % 2) == 0, -1.0, 1.0)
        q = q * tl.load(cos_ptr + cs_off) + sgn[None, :] * xp * tl.load(sin_ptr + cs_off)
    q16 = q.to(tl.float16)
    kscale = ksc * SCALE_LOG2

    m_i = tl.full([BLOCK_M], -1.0e30, tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, KD], tl.float32)

    # ---- past keys of this split
    if W > 0:
        lo_all = tl.maximum(seq - (W - 1), 0)
    else:
        lo_all = seq * 0
    n_past = seq - lo_all
    per = tl.cdiv(tl.cdiv(n_past, n_split), BLOCK_N) * BLOCK_N
    if STATIC:
        per = triton.cdiv(triton.cdiv(W - 1, n_split), BLOCK_N) * BLOCK_N
    lo = lo_all + s * per
    hi = tl.minimum(lo + per, seq)
    lim = seq + jm - (W - 1)
    nn = tl.arange(0, BLOCK_N)
    for start in range(lo, hi, BLOCK_N):
        pos = start + nn
        ok = pos < hi
        pg = tl.load(pt_ptr + b * pt_stride + pos // PAGE, mask=ok, other=0)
        row = pg.to(tl.int64) * PAGE + (pos % PAGE)
        kt = tl.load(kc_ptr + row[None, :] * ROW_W + h0 * D + c[:, None], mask=ok[None, :], other=0.0)
        sc = tl.dot(q16, kt.to(tl.float16)) * kscale
        if W > 0:
            vis = ok[None, :] & (pos[None, :] >= lim[:, None])
        else:
            vis = ok[None, :] & (jm >= 0)[:, None]
        sc = tl.where(vis, sc, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(sc, axis=1))
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(sc - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        vt = tl.load(vc_ptr + row[:, None] * ROW_W + h0 * D + c[None, :], mask=ok[:, None], other=0.0)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), vt.to(tl.float16))
        m_i = m_new

    # ---- common reference (logit 0), then atomics into the workspace
    fin = tl.exp2(m_i - 56.0)
    acc = acc * (fin * vsc)[:, None]
    l_i = l_i * fin
    hrow = tokm * HQ + qh0 + rm
    w_off = hrow[:, None] * D + dd[None, :]
    soff = s * batch * L * HQ
    if HPC == 1 and R == G:
        tl.store(ws_ptr + soff * D + w_off, acc)
        tl.store(wsl_ptr + soff + hrow, l_i)
    else:
        tl.store(ws_ptr + soff * D + w_off, acc, mask=qmask)
        tl.store(wsl_ptr + soff + hrow, l_i, mask=row_ok)



import triton
import triton.language as tl

@triton.jit
def past_verify_unrolled(
    qkv_ptr, kc_ptr, vc_ptr, pt_ptr, seq_ptr, loc_ptr, ksc_ptr, vsc_ptr, cos_ptr, sin_ptr,
    out_ptr, ws_ptr, wsl_ptr, cnt_ptr,
    pt_stride, n_split: tl.constexpr, batch: tl.constexpr,
    TMAX: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr, G: tl.constexpr, HPC: tl.constexpr,
    L: tl.constexpr, R: tl.constexpr, D: tl.constexpr, PAGE: tl.constexpr,
    W: tl.constexpr, ROPE: tl.constexpr, QK_SCALE: tl.constexpr, SCALE_LOG2: tl.constexpr,
    EPS: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_L: tl.constexpr, PDL: tl.constexpr, STATIC: tl.constexpr,
):
    KD: tl.constexpr = HPC * D
    BLOCK_M: tl.constexpr = L * R
    QKV_W: tl.constexpr = (2 * HQ + 2 * HKV) * D
    ROW_W: tl.constexpr = HKV * D
    NHG: tl.constexpr = HKV // HPC

    if PDL:
        tl.extra.cuda.gdc_launch_dependents()
    s = tl.program_id(0)
    b = tl.program_id(1)
    hg = tl.program_id(2)
    h0 = hg * HPC
    qh0 = h0 * G

    seq = tl.load(seq_ptr + b)
    ksc = tl.load(ksc_ptr)
    vsc = tl.load(vsc_ptr)

    # ---- queries: row m = j*R + r (block token j, local q head r); col c = local kv head c//D, dim c%D
    m_idx = tl.arange(0, BLOCK_M)
    jm = m_idx // R
    rm = m_idx % R
    c = tl.arange(0, KD)
    dd = c % D
    tokm = b * L + jm
    q_off = tokm[:, None] * QKV_W + (qh0 + rm)[:, None] * D + dd[None, :]
    if HPC == 1 and R == G:
        x = tl.load(qkv_ptr + q_off).to(tl.float32)
    else:
        row_ok = rm < HPC * G
        diag = (c[None, :] // D) == (rm[:, None] // G)
        qmask = row_ok[:, None] & diag
        x = tl.load(qkv_ptr + q_off, mask=qmask, other=0.0).to(tl.float32)
    rq = tl.rsqrt(tl.sum(x * x, axis=1) / D + EPS) * QK_SCALE
    q = x * rq[:, None]
    if ROPE:
        if HPC == 1 and R == G:
            xp = tl.load(qkv_ptr + (q_off ^ 1)).to(tl.float32) * rq[:, None]
        else:
            xp = tl.load(qkv_ptr + (q_off ^ 1), mask=qmask, other=0.0).to(tl.float32) * rq[:, None]
        cs_off = tl.minimum(seq + jm, TMAX - 1)[:, None] * (D // 2) + (dd // 2)[None, :]
        sgn = tl.where((dd % 2) == 0, -1.0, 1.0)
        q = q * tl.load(cos_ptr + cs_off) + sgn[None, :] * xp * tl.load(sin_ptr + cs_off)
    q16 = q.to(tl.float16)
    kscale = ksc * SCALE_LOG2

    m_i = tl.full([BLOCK_M], -1.0e30, tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, KD], tl.float32)

    # ---- past keys of this split
    if W > 0:
        lo_all = tl.maximum(seq - (W - 1), 0)
    else:
        lo_all = seq * 0
    n_past = seq - lo_all
    per = tl.cdiv(tl.cdiv(n_past, n_split), BLOCK_N) * BLOCK_N
    if STATIC:
        per = triton.cdiv(triton.cdiv(W - 1, n_split), BLOCK_N) * BLOCK_N
    lo = lo_all + s * per
    hi = tl.minimum(lo + per, seq)
    lim = seq + jm - (W - 1)
    nn = tl.arange(0, BLOCK_N)
    for step in tl.static_range(0, triton.cdiv(triton.cdiv(W - 1, n_split), BLOCK_N)):
        start = lo + step * BLOCK_N
        pos = start + nn
        ok = pos < hi
        pg = tl.load(pt_ptr + b * pt_stride + pos // PAGE, mask=ok, other=0)
        row = pg.to(tl.int64) * PAGE + (pos % PAGE)
        kt = tl.load(kc_ptr + row[None, :] * ROW_W + h0 * D + c[:, None], mask=ok[None, :], other=0.0)
        sc = tl.dot(q16, kt.to(tl.float16)) * kscale
        if W > 0:
            vis = ok[None, :] & (pos[None, :] >= lim[:, None])
        else:
            vis = ok[None, :] & (jm >= 0)[:, None]
        sc = tl.where(vis, sc, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(sc, axis=1))
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(sc - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        vt = tl.load(vc_ptr + row[:, None] * ROW_W + h0 * D + c[None, :], mask=ok[:, None], other=0.0)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), vt.to(tl.float16))
        m_i = m_new

    # ---- common reference (logit 0), then atomics into the workspace
    fin = tl.exp2(m_i - 56.0)
    acc = acc * (fin * vsc)[:, None]
    l_i = l_i * fin
    hrow = tokm * HQ + qh0 + rm
    w_off = hrow[:, None] * D + dd[None, :]
    soff = s * batch * L * HQ
    if HPC == 1 and R == G:
        tl.store(ws_ptr + soff * D + w_off, acc)
        tl.store(wsl_ptr + soff + hrow, l_i)
    else:
        tl.store(ws_ptr + soff * D + w_off, acc, mask=qmask)
        tl.store(wsl_ptr + soff + hrow, l_i, mask=row_ok)



@triton.jit
def merge_verify(Q, KC, VC, LOC, SEQ, KS, VS, CO, SI, WS, WL, OUT,
                 HQ:tl.constexpr, HKV:tl.constexpr, B:tl.constexpr, L:tl.constexpr,
                 NS:tl.constexpr, BS:tl.constexpr, GQ:tl.constexpr,
                 QSCALE:tl.constexpr, SCALE:tl.constexpr, PDL:tl.constexpr,
                 TMAX:tl.constexpr):
    row=tl.program_id(0)*GQ+tl.arange(0,GQ)
    token=tl.program_id(0)*GQ//HQ
    b=token//L; j=token%L; qh=row%HQ; h=(tl.program_id(0)*GQ%HQ)//(HQ//HKV)
    d=tl.arange(0,64); n=tl.arange(0,L)
    qw:tl.constexpr=(2*HQ+2*HKV)*64
    seq=tl.load(SEQ+b); ksc=tl.load(KS); vsc=tl.load(VS)
    qi=tl.load(Q+token*qw+qh[:,None]*64+d[None,:]).to(tl.float32)
    qp=tl.load(Q+token*qw+qh[:,None]*64+(d[None,:]^1)).to(tl.float32)
    rq=tl.rsqrt(tl.sum(qi*qi,1)/64+1e-5)*QSCALE
    co=tl.load(CO+tl.minimum(seq+j,TMAX-1)*32+d//2)
    si=tl.load(SI+tl.minimum(seq+j,TMAX-1)*32+d//2)
    sign=tl.where(d%2==0,-1.,1.)
    q=(qi*rq[:,None]*co[None,:]+sign[None,:]*qp*rq[:,None]*si[None,:]).to(tl.float16).to(tl.float32)
    ki=tl.load(Q+(b*L+n[:,None])*qw+HQ*64+h*64+d[None,:]).to(tl.float32)
    kp=tl.load(Q+(b*L+n[:,None])*qw+HQ*64+h*64+(d[None,:]^1)).to(tl.float32)
    rk=tl.rsqrt(tl.sum(ki*ki,1)/64+1e-5)
    kc=tl.load(CO+tl.minimum(seq+n[:,None],TMAX-1)*32+d[None,:]//2)
    ks=tl.load(SI+tl.minimum(seq+n[:,None],TMAX-1)*32+d[None,:]//2)
    k=((ki*rk[:,None]*kc+sign[None,:]*kp*rk[:,None]*ks)/ksc).to(tl.float8e4nv)
    vi=tl.load(Q+(b*L+n[:,None])*qw+(HQ+HKV)*64+h*64+d[None,:]).to(tl.float32)
    v=(vi/vsc).to(tl.float8e4nv)
    loc=tl.load(LOC+b*L+n)
    writer=(j==0)&((tl.program_id(0)*GQ%HQ)%(HQ//HKV)==0)
    tl.store(KC+loc[:,None]*HKV*64+h*64+d[None,:],k,writer)
    tl.store(VC+loc[:,None]*HKV*64+h*64+d[None,:],v,writer)
    sc=tl.sum(q[:,None,:]*k.to(tl.float32)[None,:,:],2)*ksc*SCALE
    p=tl.exp2(tl.where(n[None,:]<=j,sc,float('-inf')))
    anew=tl.sum(p[:,:,None]*v.to(tl.float32)[None,:,:],1)*vsc
    lnew=tl.sum(p,1)
    gate=tl.load(Q+token*qw+(HQ+2*HKV)*64+qh[:,None]*64+d[None,:]).to(tl.float32)
    if PDL: tl.extra.cuda.gdc_wait()
    s=tl.arange(0,BS)
    if B >= 16 and NS == BS:
        old=tl.load(WS+(s[:,None,None]*B*L*HQ+row[None,:,None])*64+d[None,None,:])
        den=tl.load(WL+s[:,None]*B*L*HQ+row[None,:])
    else:
        old=tl.load(WS+(s[:,None,None]*B*L*HQ+row[None,:,None])*64+d[None,None,:],s[:,None,None]<NS,0.)
        den=tl.load(WL+s[:,None]*B*L*HQ+row[None,:],s[:,None]<NS,0.)
    val=(tl.sum(old,0)+anew * 1.3877787807814457e-17)/(tl.sum(den,0)+lnew * 1.3877787807814457e-17)[:,None]
    val=val*tl.rsqrt(tl.sum(val*val,1)/64+1e-5)[:,None]*tl.sigmoid(gate)
    tl.store(OUT+row[:,None]*64+d[None,:],val.to(tl.bfloat16))

def _r2_run(data,gq=1,pdl=True,static=False,bn=64,ns=None,unroll=False):
    c=data['config']; b,l,hq,hkv=[c[k] for k in ('batch','q_len','num_q_heads','num_kv_heads')]
    q=data['qkv']; pt=data['page_table'];nrows=b*l*hq
    tiles=triton.cdiv(min(pt.shape[1]*c['page_size'],c['window']),bn)
    target=max(1,396//(b*hkv))
    ns=ns or triton.cdiv(tiles,triton.cdiv(tiles,target))
    ws=torch.empty((ns,nrows,64),device=q.device,dtype=torch.float32)
    wl=torch.empty((ns,nrows),device=q.device,dtype=torch.float32)
    out=torch.empty((b,l,hq*64),device=q.device,dtype=torch.bfloat16)
    co,si=_rope_table(c['rope_theta'],64,q.device)
    producer = past_verify_unrolled if unroll else past_verify
    producer[(ns,b,hkv)](q,data['k_cache'],data['v_cache'],pt,data['seq_lens'],data['cache_loc'],
        data['k_scale'],data['v_scale'],co,si,out,ws,wl,out,pt.stride(0),ns,b,
        TMAX=ROPE_POSITIONS,HQ=hq,HKV=hkv,G=hq//hkv,HPC=1,L=l,R=hq//hkv,D=64,PAGE=c['page_size'],
        W=c['window'],ROPE=bool(c['rope_theta']),QK_SCALE=float(c['qk_scale_factor']),
        SCALE_LOG2=c['sm_scale']*LOG2E,EPS=1e-5,BLOCK_N=bn,BLOCK_L=16,PDL=pdl,STATIC=static,
        num_warps=4,num_stages=2,launch_pdl=pdl)
    merge_verify[(nrows//gq,)](q,data['k_cache'],data['v_cache'],data['cache_loc'],data['seq_lens'],
        data['k_scale'],data['v_scale'],co,si,ws,wl,out,HQ=hq,HKV=hkv,B=b,L=l,NS=ns,
        BS=triton.next_power_of_2(ns),GQ=gq,QSCALE=c['qk_scale_factor'],SCALE=c['sm_scale']*LOG2E,
        PDL=pdl,TMAX=ROPE_POSITIONS,num_warps=4,launch_pdl=pdl)
    return out




_r3_owner_kernel = kernel_fn
def kernel_fn(data: Inputs) -> torch.Tensor:
    c=data['config']; b=c['batch']; keys=data['page_table'].shape[1]*c['page_size']
    if (not c['window'] and _cuda_ok(c,c['page_size']) and not _use_cuda(c,keys)
            and (c['q_len']==8 or keys>=32768)):
        return _run_full_slabs(data)
    if (c['q_len']==8 and c['window']==2048 and c['num_q_heads']==16
        and c['num_kv_heads']==2 and c['head_dim']==64 and c['rope_theta']):
        page = c['page_size']
        if 1 <= b <= 5 and page == 1 and all(
                data[k].is_contiguous() for k in ('qkv', 'k_cache', 'v_cache', 'seq_lens', 'cache_loc')):
            return _v1s_p3_run(data, tn=64, pdl=True)
        if b==1: return _r2_run(data,gq=1)
        if 8<=b<=16: return _r2_run(data,gq=8,bn=128,ns=8,static=True,unroll=True)
    return _r3_owner_kernel(data)
if torch.cuda.is_available(): _PAR_BUILDS.append(_full_slab_mod)


# C4: whole VM6 producer plus separate slabs; only the high-batch sliding niche.
_c4_previous_kernel = kernel_fn
def kernel_fn(data: Inputs) -> torch.Tensor:
    c=data['config'];b=c['batch'];page=c['page_size']
    if (b>=32 and c['q_len']==8 and c['window']==2048 and c['num_q_heads']==16
        and c['num_kv_heads']==2 and c['head_dim']==64 and c['rope_theta']
        and page>0 and page&(page-1)==0
        and all(data[k].is_contiguous() for k in ('qkv','k_cache','v_cache','seq_lens','cache_loc'))):
        return _c5_run(data,split=max(1,132//b))
    return _c4_previous_kernel(data)


# ==== claude-attn C1: + codex-attn R3A (B1/B2 full verify VM6 NS2 slabs, N1185/N1214 page1 guard) ====

# codex-attn R3A: VM6 two-stage split-major full-attention verify slabs.
_R3_SRC = ''.join((
    r"""#ifndef LSE_HREF
#define LSE_HREF 16.0f   // claude-attn-fix lseunb: fixed reference of in-window partials (log2)
#define LSE_HLO -72.0f
#define LSE_HHI 80.0f
#define LSE_NAN __int_as_float(0x7fc00000)
#endif
#ifndef LSE_REF
#define LSE_REF 56.0f  // claude-attn-fix lsefix: partial sums kept at 2^(m - 56), not 2^m (FP32 overflow at logit ~83 otherwise)
#endif
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
// ---- fused gated attention decode (one launch per call). No torch deps here.
// CTA = (split s, request b, kv-head pair hg). 256 threads = 8 warps.
//   warp w: local kv head hh = w & 1; decode (L=1): key slice ks = w >> 1 (4 slices of 16 keys per 64-key tile);
//   verify (L=8): row half rh = (w >> 1) & 1 (tokens 4rh..4rh+3), key half kh = w >> 2 (32 keys per tile).
// Tiles of 64 keys: K and V rows of both kv heads (128 B each) land in a 4-stage cp.async ring (fp8),
// V is converted once per tile to an f16 buffer (ldmatrix.trans for the PV B operand).
// QK: mma m16n8k32 e4m3 (queries rounded to E4M3 after RMS-norm/RoPE, as FA3 does), PV: mma m16n8k16 f16.
// The block's new tokens are one extra tile written from registers (also stored to the cache).
// Combine: every partial is scaled to the logit-0 reference (|logit| <= ~47 since q and k are RMS-normed),
// merged across warps in smem, added into an fp32 workspace with atomics; the last CTA of (b, hg) finishes
// o / l -> rmsnorm -> * sigmoid(gate) -> bf16 and re-zeroes the workspace.

#define DEVI __device__ __forceinline__

struct AttnParams {
  const unsigned short* qkv;   // bf16 bits [B*L, (2*hq + 2*hkv) * 64]
  unsigned char* kc;           // e4m3 [rows, hkv * 64]
  unsigned char* vc;
  const int* pt;               // [B, pt_stride]
  const int* seq;              // [B]
  const long long* loc;        // [B*L]
  const float* ksc;
  const float* vsc;
  const float* cos_t;          // [tmax, 32]
  const float* sin_t;
  unsigned short* out;         // bf16 [B*L, hq * 64]
  float* ws;                   // [B*L*hq*64]
  float* wsl;                  // [B*L*hq]
  unsigned* cnt;               // [B * hkv/2]
  int pt_stride, n_split, hq, hkv, page_shift, window, rope, tmax;
  float scale_log2;            // sm_scale * log2(e) * qk_scale_factor (k_scale applied in-kernel)
  int dbg;                     // lab ablations: 1 no q math, 2 no tile compute, 4 no combine, 8 no new tokens
};

constexpr int HD = 64;
constexpr int BN = 64;
constexpr int NTHR = 256;
constexpr int KROW = 144;                  // smem bytes per fp8 key row (both heads 128 B + 16 pad)
constexpr int VROW = 272;                  // smem bytes per f16 V row (2 heads * 64 * 2 B + 16 pad)
constexpr int STAGE = BN * KROW * 2;       // K rows then V rows
constexpr float NEG_BIG = -1.0e30f;

""",
    _DD40,
    r"""          w0 = (pos < hi);
          w1 = (pos < hi);
        }
        if (!w0) sc[nt][e] = -INFINITY;
        if (!w1) sc[nt][2 + e] = -INFINITY;
      }
    }
  }
  float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
  for (int nt = 0; nt < NTL; ++nt) {
    mx0 = fmaxf(mx0, fmaxf(sc[nt][0], sc[nt][1]));
    mx1 = fmaxf(mx1, fmaxf(sc[nt][2], sc[nt][3]));
""",
    _DD1,
    r"""      o[nd][0] *= a0;
      o[nd][1] *= a0;
      o[nd][2] *= a1;
      o[nd][3] *= a1;
    }
  }
  const float nm0 = -m0r, nm1 = -m1r;
#pragma unroll
  for (int nt = 0; nt < NTL; ++nt) {
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      sc[nt][e] = fast_exp2(fmaf(sc[nt][e], sl2, nm0));
      sc[nt][2 + e] = fast_exp2(fmaf(sc[nt][2 + e], sl2, nm1));
      l0r += sc[nt][e];
      l1r += sc[nt][2 + e];
    }
  }
  unsigned pa[NTL / 2][4];
#pragma unroll
  for (int kq = 0; kq < NTL / 2; ++kq) {
    pa[kq][0] = f2_to_f16x2(sc[2 * kq][0], sc[2 * kq][1]);
    pa[kq][1] = f2_to_f16x2(sc[2 * kq][2], sc[2 * kq][3]);
    pa[kq][2] = f2_to_f16x2(sc[2 * kq + 1][0], sc[2 * kq + 1][1]);
    pa[kq][3] = f2_to_f16x2(sc[2 * kq + 1][2], sc[2 * kq + 1][3]);
  }
  __syncthreads();   // the shared f16 V tile is complete
#pragma unroll
  for (int kq = 0; kq < NTL / 2; ++kq) {
#pragma unroll
    for (int dp = 0; dp < 4; ++dp) {
      unsigned rv[4];
      ldsm_x4_trans(rv, vaddr + kq * 16 * VROW + dp * 32);
      mma_f16(o[2 * dp], pa[kq], rv[0], rv[1]);
      mma_f16(o[2 * dp + 1], pa[kq], rv[2], rv[3]);
    }
  }
}

// ---- wgmma (VM 3): one warpgroup per kv head, M = 64 rows (8 tokens x 8 q heads), A operands from registers
DEVI void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
DEVI void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
DEVI void wg_wait0() { asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory"); }
// smem matrix descriptor, 128B swizzle, LBO = SBO = 1024 B (8 rows x 128 B; LBO unused for one atom per row)
DEVI unsigned long long wg_desc(unsigned addr) {
  return (unsigned long long)((addr & 0x3FFFFu) >> 4) | (64ull << 16) | (64ull << 32) | (1ull << 62);
}
// S[64 x 64] (+)= Q[64 x 32] (e4m3 regs) * K^T (e4m3, K-major smem)
""",
    _DD26,
    '// first k-step: D = A * B (scale-d = 0); write-only outputs so no non-wgmma instruction defines the accumulators\n',
    _DD27,
    r"""DEVI void wg_qk16_first(float* d, const unsigned* a, unsigned long long desc) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, 0, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, p, 1, 1;\n}\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
// SS variants: A (Q) from smem too
DEVI void wg_qk64_ss(float* d, unsigned long long adesc, unsigned long long bdesc, int acc) {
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
      : "l"(adesc), "l"(bdesc), "r"(acc));
}
DEVI void wg_qk64_ss_first(float* d, unsigned long long adesc, unsigned long long bdesc) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, 0, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
      "%32, %33, p, 1, 1;\n}\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]),
        "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]),
        "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]),
        "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31])
      : "l"(adesc), "l"(bdesc));
}
DEVI void wg_qk16_ss(float* d, unsigned long long adesc, unsigned long long bdesc, int acc) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %10, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7}, %8, %9, p, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "l"(adesc), "l"(bdesc), "r"(acc));
}
DEVI void wg_qk16_ss_first(float* d, unsigned long long adesc, unsigned long long bdesc) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, 0, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7}, %8, %9, p, 1, 1;\n}\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7])
      : "l"(adesc), "l"(bdesc));
}
DEVI void wg_qk16(float* d, const unsigned* a, unsigned long long desc, int acc) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %13, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, p, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(acc));
}
// O[64 x 64] += P[64 x 16] (f16 regs) * V[16 keys x 64 dims] (f16 smem, MN-major -> trans-b = 1)
""",
    _DD28,
    r"""
DEVI void wg_bar(int id) {   // named barrier 1 or 2 for one warpgroup (immediate ids: ptxas reserves only these)
  if (id == 1) asm volatile("bar.sync 1, 128;\n" ::: "memory");
  else asm volatile("bar.sync 2, 128;\n" ::: "memory");
}
DEVI void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }

// Softmax of one wgmma S tile (VM 4): mask, row max, lazy rescale of o / l, exp2, row sums, P as f16 A fragments.
template <int NK>
DEVI void wg_soft(float (&s)[32], unsigned (&pa)[4][4], float (&o)[32], float& m0r, float& m1r, float& l0r,
                  float& l1r, const bool interior, const bool is_new, const int pos0, const int hi, const int wlo,
                  const int jr0, const int jr1, const int c, const float sl2) {
  constexpr float RESCALE_T = 8.0f;
  constexpr int NT = NK / 8;
  if (!interior) {
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int kk = nt * 8 + c * 2 + e;
        bool w0, w1;
        if (is_new) {
          w0 = (kk < 8) && (kk <= jr0);
          w1 = (kk < 8) && (kk <= jr1);
        } else {
          const int pos = pos0 + kk;
          w0 = (pos < hi);
          w1 = (pos < hi);
        }
        if (!w0) s[4 * nt + e] = -INFINITY;
        if (!w1) s[4 * nt + 2 + e] = -INFINITY;
      }
    }
  }
  float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    mx0 = fmaxf(mx0, fmaxf(s[4 * nt], s[4 * nt + 1]));
    mx1 = fmaxf(mx1, fmaxf(s[4 * nt + 2], s[4 * nt + 3]));
""",
    _DD1,
    r"""      o[4 * nd] *= a0;
      o[4 * nd + 1] *= a0;
      o[4 * nd + 2] *= a1;
      o[4 * nd + 3] *= a1;
    }
  }
  const float nm0 = -m0r, nm1 = -m1r;
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      s[4 * nt + e] = fast_exp2(fmaf(s[4 * nt + e], sl2, nm0));
      s[4 * nt + 2 + e] = fast_exp2(fmaf(s[4 * nt + 2 + e], sl2, nm1));
      l0r += s[4 * nt + e];
      l1r += s[4 * nt + 2 + e];
    }
  }
#pragma unroll
  for (int kq = 0; kq < NK / 16; ++kq) {
    pa[kq][0] = f2_to_f16x2(s[8 * kq + 0], s[8 * kq + 1]);
    pa[kq][1] = f2_to_f16x2(s[8 * kq + 2], s[8 * kq + 3]);
    pa[kq][2] = f2_to_f16x2(s[8 * kq + 4], s[8 * kq + 5]);
    pa[kq][3] = f2_to_f16x2(s[8 * kq + 6], s[8 * kq + 7]);
  }
}

// One verify tile with wgmma (VM 3). NK = keys in the tile (64 past, 16 new). kdesc0: K rows of this tile at the
// head's 64-byte offset; vdesc0: f16 V of this head. s[] layout per warp = mma.sync m16n8 accumulators per n-tile.
template <int NK, bool WAIT_PV, bool CTA_SYNC = true>
DEVI void wg_tile(const unsigned long long kdesc0, const unsigned long long vdesc0, const unsigned (&qa)[2][4],
                  float (&o)[32], float& m0r, float& m1r, float& l0r, float& l1r, const bool interior,
                  const bool is_new, const int pos0, const int hi, const int wlo, const int jr0, const int jr1,
                  const int c, const float sl2) {
  constexpr float RESCALE_T = 8.0f;
  constexpr int NT = NK / 8;
  float s[NK / 2];
  wg_fence();
  if constexpr (NK == 64) {
    wg_qk64_first(s, qa[0], kdesc0);
    wg_qk64(s, qa[1], kdesc0 + 2, 1);       // +32 B along K inside the 128 B swizzle row
  } else {
    wg_qk16_first(s, qa[0], kdesc0);
    wg_qk16(s, qa[1], kdesc0 + 2, 1);
  }
  wg_commit();
  wg_wait0();
  if (!interior) {
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int kk = nt * 8 + c * 2 + e;
        bool w0, w1;
        if (is_new) {
          w0 = (kk < 8) && (kk <= jr0);
          w1 = (kk < 8) && (kk <= jr1);
        } else {
          const int pos = pos0 + kk;
          w0 = (pos < hi);
          w1 = (pos < hi);
        }
        if (!w0) s[4 * nt + e] = -INFINITY;
        if (!w1) s[4 * nt + 2 + e] = -INFINITY;
      }
    }
  }
  constexpr float LIM = 32768.f;
  float p[NK / 2];
  unsigned pa[NK / 16][4];
  float t0 = 0.f, t1 = 0.f;
  bool bad = (__any_sync(0xffffffffu, m0r == NEG_BIG) != 0);
  if (!bad) {
""",
    _DD44,
    r"""    bad = (__any_sync(0xffffffffu, !(t0 <= LIM) || !(t1 <= LIM)) != 0);
  }
  if (bad) {
    float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      mx0 = fmaxf(mx0, fmaxf(s[4 * nt], s[4 * nt + 1]));
      mx1 = fmaxf(mx1, fmaxf(s[4 * nt + 2], s[4 * nt + 3]));
    }
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
    mx0 *= sl2;
    mx1 *= sl2;
    const float n0 = fmaxf(m0r, mx0), n1 = fmaxf(m1r, mx1);
    if (m0r > NEG_BIG) {
      const float a0 = fast_exp2(m0r - n0), a1 = fast_exp2(m1r - n1);
      l0r *= a0; l1r *= a1;
#pragma unroll
      for (int nd = 0; nd < 8; ++nd) {
        o[4 * nd] *= a0; o[4 * nd + 1] *= a0;
        o[4 * nd + 2] *= a1; o[4 * nd + 3] *= a1;
      }
    }
    m0r = n0; m1r = n1;
    const float nm0 = -m0r, nm1 = -m1r;
    t0 = 0.f;
    t1 = 0.f;
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        p[4 * nt + e] = fast_exp2(fmaf(s[4 * nt + e], sl2, nm0));
        p[4 * nt + 2 + e] = fast_exp2(fmaf(s[4 * nt + 2 + e], sl2, nm1));
        t0 += p[4 * nt + e];
        t1 += p[4 * nt + 2 + e];
      }
    }
#pragma unroll
    for (int kq = 0; kq < NK / 16; ++kq) {
      pa[kq][0] = f2_to_f16x2(p[8 * kq + 0], p[8 * kq + 1]);
      pa[kq][1] = f2_to_f16x2(p[8 * kq + 2], p[8 * kq + 3]);
      pa[kq][2] = f2_to_f16x2(p[8 * kq + 4], p[8 * kq + 5]);
      pa[kq][3] = f2_to_f16x2(p[8 * kq + 6], p[8 * kq + 7]);
    }
  }
  l0r += t0;
  l1r += t1;
  if constexpr (CTA_SYNC) __syncthreads();   // the shared f16 V tile is complete
  wg_fence();
#pragma unroll
  for (int kq = 0; kq < NK / 16; ++kq) wg_pv(o, pa[kq], vdesc0 + (unsigned long long)(kq * 2048 >> 4));
  wg_commit();
  if constexpr (WAIT_PV) wg_wait0();   // else: the next tile's QK wait (wait_group 0) retires this PV
}

template <int L, int NSTAGE, int VM>
__global__ void __launch_bounds__(NTHR, 2) attn_fused(const AttnParams p) {
  // warp w: local kv head hh = w & 1, rest = w >> 1.  decode: key slice = rest (16 keys of each 64-key tile);
  // verify: m-tile = rest (16 rows = tokens 2*rest, 2*rest+1 x 8 q heads), all 64 keys.
  constexpr int KS = (L == 1) ? 4 : 1;          // key slices across warps
  constexpr int KW = BN / KS;                   // keys per warp per tile (16 or 64)
  constexpr int NTL = KW / 8;                   // S n-tiles per warp
  constexpr int HROWS = (L == 1) ? 16 : L * 8;  // rows per head in the q tile (decode padded to 16)
  constexpr int QHEADS = (VM == 6) ? 1 : 2;
  constexpr int QIT = (QHEADS * HROWS * 8 + NTHR - 1) / NTHR;
  constexpr int NEWROWS = (L == 1) ? 16 : (VM == 0 ? 64 : 16);   // key rows of the new-token tile that warps read
  constexpr int QD = 4;                         // page-index lookahead past the ring (tiles)

  extern __shared__ __align__(128) unsigned char smem_raw[];
  // VM 3 (wgmma): 1024-aligned base; K rows are 128 B with the 128B swizzle (chunk ^ row&7), no pad.
  constexpr int KR = (VM >= 3) ? 128 : KROW;                    // smem bytes per K / V row
  constexpr int STG = BN * KR * 2;                              // ring stage: K rows then V rows
  unsigned char* smem = smem_raw;
  if constexpr (VM >= 3) smem = smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u);
  unsigned char* ring = smem;                                  // NSTAGE * STG
  unsigned char* vh3 = ring + NSTAGE * STG;                    // VM 3: f16 V [2 heads][64 keys][128 B], 128B swizzle
  unsigned char* qs = (VM >= 3) ? vh3 + ((VM == 4 || VM == 6) ? 2 : 1) * 2 * BN * 128 : smem + NSTAGE * STAGE;   // [2][HROWS][64] e4m3
  unsigned char* newst = qs + 2 * HROWS * 64;                  // [2][NEWROWS][KR] e4m3 (K rows, V rows)
  // VM 4: page indices travel through an smem ring by 4-byte cp.async, IDXL tiles ahead of their K/V issue, so no
  // register ever waits on a page-table load inside the loop (the register queue's WAW stall cost a DRAM trip/tile)
  constexpr bool IDXS = (L != 1) ? (VM >= 4) : (VM == 1);
  constexpr int IDXD = 8, IDXL = NSTAGE;
  int* idxr = reinterpret_cast<int*>(newst + 2 * NEWROWS * KR);    // [IDXD][BN]
  float* slab = p.ws + (size_t)blockIdx.x * gridDim.y * L * p.hq * HD;
  float* slab_l = p.wsl + (size_t)blockIdx.x * gridDim.y * L * p.hq;
  if (p.dbg & 64) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int g = lane >> 2;
  const int c = lane & 3;
  const int s = blockIdx.x;
  const int b = blockIdx.y;
  const int hg = blockIdx.z;
  const int h0 = (VM == 6) ? hg : hg * 2;
  const int hq = 16, hkv = 2;
  const int qkv_w = (2 * hq + 2 * hkv) * HD;
  const int row_w = hkv * HD;
  const int page = 1 << 0;
  const int wg_id = __shfl_sync(0xffffffffu, tid >> 7, 0);
  const int n_ksplit = (VM == 6) ? (2 * p.n_split) : p.n_split;
  const int s_eff = (VM == 6) ? (2 * s + wg_id) : s;
  const bool last_split = (s == p.n_split - 1);
  const bool last_ksplit = (s_eff == n_ksplit - 1);
  if constexpr (VM == 6) {   // chain P1 + head-split: preload 5 page-index tiles (t=0..4) across all 128 WG threads
    const int per_h = ((p.pt_stride + n_ksplit - 1) / n_ksplit + BN - 1) / BN * BN;
    const int i6e = tid & 127;
    const int k6e = i6e & 63;
    int* idx6e = idxr + wg_id * IDXD * BN;
    const int* ptb0 = p.pt + (size_t)b * p.pt_stride;
    if (i6e < BN) {
#pragma unroll
      for (int t = 0; t < 3; ++t) {
        const int pos = s_eff * per_h + t * BN + k6e;
        const bool v = (t * BN + k6e < per_h) && (pos < p.pt_stride);
        cp_async4(smem_u32(idx6e + t * BN + k6e), ptb0 + (v ? pos : 0), v);
      }
    } else {
#pragma unroll
      for (int t = 3; t < 5; ++t) {
        const int pos = s_eff * per_h + t * BN + k6e;
        const bool v = (t * BN + k6e < per_h) && (pos < p.pt_stride);
        cp_async4(smem_u32(idx6e + t * BN + k6e), ptb0 + (v ? pos : 0), v);
      }
    }
    cp_commit();
  }

  // ---- 1. loads that need nothing: seq, raw queries, raw new k/v
  const int seq = __shfl_sync(0xffffffffu, __ldg(p.seq + b), 0);
  uint4 qraw[QIT];
#pragma unroll
  for (int i = 0; i < QIT; ++i) {
    const int it = (tid + i * NTHR + ((int)(blockIdx.x * 2 + blockIdx.z) * 72)) & (QIT * NTHR - 1);   // chain: rotated q order
    const int prow = it >> 3, pp = it & 7;
    const int hh = prow / HROWS, r = prow % HROWS;
    const int j = r >> 3, gq = r & 7;
    qraw[i] = make_uint4(0u, 0u, 0u, 0u);
    if (it < QHEADS * HROWS * 8 && r < L * 8)
      qraw[i] = ldg_nc_v4(p.qkv + (size_t)(b * L + j) * qkv_w + ((h0 + hh) * 8 + gq) * HD + pp * 8);
  }
  const bool own_new = last_split && tid < 16 * L;
  const int nrow = tid >> 3, nj = nrow >> 1, nhh = nrow & 1, npp = tid & 7;
  const int nhh_eff = (VM == 6) ? 0 : nhh;
  uint4 kraw = make_uint4(0u, 0u, 0u, 0u), vraw = kraw;
  if (own_new) {
    const size_t base = (size_t)(b * L + nj) * qkv_w;
    kraw = __ldg(reinterpret_cast<const uint4*>(p.qkv + base + (hq + h0 + nhh_eff) * HD + npp * 8));
    vraw = __ldg(reinterpret_cast<const uint4*>(p.qkv + base + (hq + hkv + h0 + nhh_eff) * HD + npp * 8));
  }
  const float ksc = ldg_nc_f32(p.ksc);
  const float vsc = ldg_nc_f32(p.vsc);
  const int* ptb = p.pt + (size_t)b * p.pt_stride;

  // ---- 2. this CTA's past keys and the first page indices
  const int lo_all = 0 > 0 ? max(seq - (0 - 1), 0) : 0;
  const int n_past = seq - lo_all;
  const int per = ((p.pt_stride + n_ksplit - 1) / n_ksplit + BN - 1) / BN * BN;   // chain P1 + head-split: host bound
  const int lo = lo_all + s_eff * per;
  const int hi = min(lo + per, seq);
  const int nt_past = hi > lo ? (hi - lo + BN - 1) / BN : 0;
  const int n_tiles = nt_past + (last_ksplit ? 1 : 0);
  const int kl = tid >> 3;
  const int part = tid & 7;
  auto row_of = [&](int t, int k) -> int {
    const int pos = lo + t * BN + k;
    if (t >= nt_past || pos >= hi) return -1;
    const int pg = __ldg(ptb + (pos >> 0));
    return pg * page + (pos & (page - 1));
  };
  int r0[NSTAGE - 1], r1[NSTAGE - 1], q0[QD], q1[QD];
  if constexpr (!IDXS) {
#pragma unroll
    for (int t = 0; t < NSTAGE - 1; ++t) {
      r0[t] = row_of(t, kl);
      r1[t] = row_of(t, kl + 32);
    }
#pragma unroll
    for (int i = 0; i < QD; ++i) {
      q0[i] = row_of(NSTAGE - 1 + i, kl);
      q1[i] = row_of(NSTAGE - 1 + i, kl + 32);
    }
  }
  auto idx_issue = [&](int t) {     // page indices of tile t -> idxr[t % IDXD] (threads 0..BN-1, one key each)
    if (tid < BN) {
      const int pos = lo + t * BN + tid;
      const bool v = (t < nt_past) && (pos < hi);
      cp_async4(smem_u32(idxr + (t & (IDXD - 1)) * BN + tid), ptb + (v ? (pos >> 0) : 0), v);
    }
  };
  auto ridx = [&](int t, int k) -> int {   // flat row of key k of tile t from the index ring (-1 = none)
    const int pos = lo + t * BN + k;
    if (t >= nt_past || pos >= hi) return -1;
    return idxr[(t & (IDXD - 1)) * BN + k] * page + (pos & (page - 1));
  };
  float4 qcos[QIT], qsin[QIT], kcos, ksin;
  if (0) {
""",
    _DD41,
    r"""      const unsigned dk0 = smem_u32(ring + (t & (NSTAGE - 1)) * STG);
      const unsigned dv = dk0 + BN * KR + part * 16;
      const size_t off = (size_t)h0 * HD + part * 16;
      const size_t oa = (size_t)(ra >= 0 ? ra : 0) * row_w + off;
      const size_t ob = (size_t)(rb >= 0 ? rb : 0) * row_w + off;
      const int ch0 = (VM >= 3) ? (part ^ (kl & 7)) : part;    // (kl + 32) & 7 == kl & 7
      cp_async16(dk0 + kl * KR + ch0 * 16, p.kc + oa, ra >= 0);
      cp_async16(dk0 + (kl + 32) * KR + ch0 * 16, p.kc + ob, rb >= 0);
      cp_async16(dv + kl * KR, p.vc + oa, ra >= 0);
      cp_async16(dv + (kl + 32) * KR, p.vc + ob, rb >= 0);
    }
    cp_commit();
  };
  // VM 6: warpgroup wg loads only its kv head's 64-byte half of every K/V row (thread i: rows i>>2 and +32,
  // 16-byte chunk 4 wg + (i & 3)), keeps its own page-index ring, converts the V bytes it copied itself.
  const int i6 = tid & 127, wg6 = __shfl_sync(0xffffffffu, tid >> 7, 0);
  const int r6 = i6 >> 2, part6 = 4 * wg6 + (i6 & 3);
  int* idx6 = idxr + wg6 * IDXD * BN;
  auto idx6_issue = [&](int t) {
    if (i6 < BN) {
      const int pos = lo + t * BN + i6;
      const bool v = (t * BN + i6 < per) && (pos < p.pt_stride);   // chain P1: in the table, no seq
      cp_async4(smem_u32(idx6 + (t & (IDXD - 1)) * BN + i6), ptb + (v ? (pos >> 0) : 0), v);
    }
  };
  auto issue6 = [&](int t) {
    if (t < nt_past) {
      const unsigned dk0 = smem_u32(ring + (t & (NSTAGE - 1)) * STG);
      const size_t off = (size_t)h0 * HD + (i6 & 3) * 16;
      const int* idx_t = idx6 + (t & (IDXD - 1)) * BN + r6;
      int row0, row1;
      asm volatile("ld.shared.b32 %0, [%2];\n\tld.shared.b32 %1, [%2+128];\n" : "=r"(row0), "=r"(row1) : "r"(smem_u32(idx_t)));
      const int pos0 = lo + t * BN + r6;
      const bool v0 = pos0 < hi;
      const bool v1 = (pos0 + 32) < hi;
      const unsigned swz = (part6 ^ (r6 & 7)) << 4;
      const unsigned kdst = dk0 + r6 * 128 + swz;
      const unsigned vdst = dk0 + BN * 128 + r6 * 128 + swz;
      cp_async16(kdst, p.kc + (size_t)(v0 ? row0 : 0) * row_w + off, v0);
      cp_async16(vdst, p.vc + (size_t)(v0 ? row0 : 0) * row_w + off, v0);
      cp_async16(kdst + 0x1000, p.kc + (size_t)(v1 ? row1 : 0) * row_w + off, v1);
      cp_async16(vdst + 0x1000, p.vc + (size_t)(v1 ? row1 : 0) * row_w + off, v1);
    }
  };
  // ---- 4. queries: RMS-norm (+ RoPE), E4M3, into qs[hh][r][64]; rows r = j * 8 + gq
#pragma unroll
  for (int i = 0; i < QIT; ++i) {
    const int it = (tid + i * NTHR + ((int)(blockIdx.x * 2 + blockIdx.z) * 72)) & (QIT * NTHR - 1);   // chain: rotated q order
    const int prow = it >> 3, pp = it & 7;
    const int hh = prow / HROWS, r = prow % HROWS;
    float x[8];
    const unsigned w4[4] = {qraw[i].x, qraw[i].y, qraw[i].z, qraw[i].w};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      x[2 * k] = __uint_as_float(w4[k] << 16);
      x[2 * k + 1] = __uint_as_float(w4[k] & 0xffff0000u);
    }
    float ss = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) ss += x[k] * x[k];
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    float rn = rsqrtf(ss * (1.0f / HD) + 1e-5f);
    if (p.dbg & 1) rn = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) x[k] *= rn;
    if (0) {
      const float cv[4] = {qcos[i].x, qcos[i].y, qcos[i].z, qcos[i].w};
      const float sv[4] = {qsin[i].x, qsin[i].y, qsin[i].z, qsin[i].w};
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float e = x[2 * k], o = x[2 * k + 1];
        x[2 * k] = e * cv[k] - o * sv[k];
        x[2 * k + 1] = e * sv[k] + o * cv[k];
      }
    }
    const unsigned q01 = f2_to_e4m3x2(x[0], x[1]), q23 = f2_to_e4m3x2(x[2], x[3]);
    const unsigned q45 = f2_to_e4m3x2(x[4], x[5]), q67 = f2_to_e4m3x2(x[6], x[7]);
    if (it < QHEADS * HROWS * 8) {
      if constexpr (VM == 4) {   // [64 rows][128 B = head 0 | head 1], 128B swizzle (as K): A operand from smem
        const int ob = hh * HD + pp * 8;
        *reinterpret_cast<uint2*>(qs + r * 128 + ((((ob >> 4) ^ (r & 7)) << 4) | (ob & 15))) =
            make_uint2(q01 | (q23 << 16), q45 | (q67 << 16));
      } else {
        *reinterpret_cast<uint2*>(qs + (hh * HROWS + r) * 64 + pp * 8) = make_uint2(q01 | (q23 << 16), q45 | (q67 << 16));
      }
    }
  }

  if constexpr (VM == 6) {
    cp_async_wait_all();
    wg_bar(1 + wg6);
#pragma unroll
    for (int t = 0; t < NSTAGE - 1; ++t) {
      issue6(t);
      cp_commit();
    }
  } else if constexpr (IDXS) {
    for (int t = 0; t < NSTAGE - 1 + IDXL; ++t) idx_issue(t);
    cp_commit();
    cp_async_wait_all();
    __syncthreads();
#pragma unroll
    for (int t = 0; t < NSTAGE - 1; ++t) issue(t, ridx(t, kl), ridx(t, kl + 32));
  } else {
#pragma unroll
    for (int t = 0; t < NSTAGE - 1; ++t) issue(t, r0[t], r1[t]);
  }
  if (last_split) {   // zero the new-token tile (rows >= L must not hold NaN patterns)
    uint4* z4 = reinterpret_cast<uint4*>(newst);
    for (int i = tid; i < 2 * NEWROWS * KR / 16; i += NTHR) z4[i] = make_uint4(0u, 0u, 0u, 0u);
  }

  // ---- 5. new keys/values (last split): norm (+ RoPE), FP8 as stored, to the cache and registers
  unsigned kn0 = 0, kn1 = 0, vn0 = 0, vn1 = 0;
  if (last_split && warp < (16 * L + 31) / 32 && !(p.dbg & 8)) {
    float x[8], v[8];
    const unsigned w4[4] = {kraw.x, kraw.y, kraw.z, kraw.w};
    const unsigned v4[4] = {vraw.x, vraw.y, vraw.z, vraw.w};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      x[2 * k] = __uint_as_float(w4[k] << 16);
      x[2 * k + 1] = __uint_as_float(w4[k] & 0xffff0000u);
      v[2 * k] = __uint_as_float(v4[k] << 16);
      v[2 * k + 1] = __uint_as_float(v4[k] & 0xffff0000u);
    }
    float ss = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) ss += x[k] * x[k];
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    const float rn = rsqrtf(ss * (1.0f / HD) + 1e-5f);
#pragma unroll
    for (int k = 0; k < 8; ++k) x[k] *= rn;
    if (0) {
""",
    _DD45,
    r"""    float inv_ksc, inv_vsc;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(inv_ksc) : "f"(ksc));
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(inv_vsc) : "f"(vsc));
    inv_ksc = fmaf(inv_ksc, fmaf(-ksc, inv_ksc, 1.0f), inv_ksc);
    inv_vsc = fmaf(inv_vsc, fmaf(-vsc, inv_vsc, 1.0f), inv_vsc);
#pragma unroll
    for (int k = 0; k < 8; ++k) {    // the reference quantizes x / scale
      x[k] *= inv_ksc;
      v[k] *= inv_vsc;
    }
    kn0 = f2_to_e4m3x2(x[0], x[1]) | ((unsigned)f2_to_e4m3x2(x[2], x[3]) << 16);
    kn1 = f2_to_e4m3x2(x[4], x[5]) | ((unsigned)f2_to_e4m3x2(x[6], x[7]) << 16);
    vn0 = f2_to_e4m3x2(v[0], v[1]) | ((unsigned)f2_to_e4m3x2(v[2], v[3]) << 16);
    vn1 = f2_to_e4m3x2(v[4], v[5]) | ((unsigned)f2_to_e4m3x2(v[6], v[7]) << 16);
    if (own_new && (VM != 6 || nhh == 0)) {
      const long long rowc = p.loc[b * L + nj];
      const size_t off = (size_t)rowc * row_w + (h0 + nhh_eff) * HD + npp * 8;
      *reinterpret_cast<uint2*>(p.kc + off) = make_uint2(kn0, kn1);
      *reinterpret_cast<uint2*>(p.vc + off) = make_uint2(vn0, vn1);
    }
  }
  if constexpr (VM == 4) fence_async_smem();   // q tile -> async proxy (wgmma A operand)
  __syncthreads();
""",
    _DD5,
    r"""  // claude-attn-fix (10-23): one more CTA barrier, last split only (CTA-uniform). own_new = warpgroup 0 stores
  // both heads' new-token rows just above; the VM 6/11/12/23 loops sync only their own warpgroup and convert V
  // before their first barrier, so without this the rows had no barrier between store and load (racecheck
  // attn_fused<8,2,6> +0x4a40 STS.64 / +0x50d0 LDS.128; synccheck: verify 1 full rel L2 0.14 > bound 0.10).
  // wgmma (async proxy) reads of the K rows: every thread runs fence.proxy.async after this barrier and before
  // each wgmma (loop), which completes store -> barrier -> fence -> wgmma.
  if constexpr (KR == 128) {
""",
    _DD6,
    '  const int wlo = (0 > 0) ? seq - (0 - 1) : -0x3fffffff;\n',
    _DD7,
    r"""      const unsigned char* kst = is_new ? newst : ring + (t & (NSTAGE - 1)) * STAGE;
      const unsigned char* vst = kst + (is_new ? NEWROWS : BN) * KROW;
      const int pos0 = (is_new ? seq : lo + t * BN) + kbase;
      float sc[4] = {0.f, 0.f, 0.f, 0.f};
      {
        const unsigned ka = smem_u32(kst + (kbase + g) * KROW + hh * HD + c * 8);
#pragma unroll
        for (int k2 = 0; k2 < 2; ++k2) {
          unsigned a[4];
          lds64(ka + k2 * 32, a[0], a[2]);
          lds64(ka + 8 * KROW + k2 * 32, a[1], a[3]);
          mma_e4m3(sc, a, qb[k2][0], qb[k2][1]);
        }
      }
      // keys g (sc[0], sc[1]) and g+8 (sc[2], sc[3]); queries 2c, 2c+1
      bool v0, v8;
      if (is_new) {
        v0 = g < L;
        v8 = (g + 8) < L;
      } else {
        v0 = (pos0 + g < hi) && (pos0 + g >= wlo);
        v8 = (pos0 + g + 8 < hi) && (pos0 + g + 8 >= wlo);
      }
      sc[0] = v0 ? sc[0] * sl2 : -INFINITY;
      sc[1] = v0 ? sc[1] * sl2 : -INFINITY;
      sc[2] = v8 ? sc[2] * sl2 : -INFINITY;
      sc[3] = v8 ? sc[3] * sl2 : -INFINITY;
      float mx0 = fmaxf(sc[0], sc[2]), mx1 = fmaxf(sc[1], sc[3]);
#pragma unroll
      for (int sh = 4; sh < 32; sh <<= 1) {
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, sh));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, sh));
      }
      const bool grow = (mx0 > mref0 + RESCALE_T) || (mx1 > mref1 + RESCALE_T);
      if (__any_sync(0xffffffffu, grow)) {
        const float n0 = fmaxf(mref0, mx0), n1 = fmaxf(mref1, mx1);
        const float a0 = fast_exp2(mref0 - n0), a1 = fast_exp2(mref1 - n1);
        mref0 = n0;
        mref1 = n1;
        l0 *= a0;
        l1 *= a1;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          o[i][0] *= a0;
          o[i][1] *= a1;
          o[i][2] *= a0;
          o[i][3] *= a1;
        }
      }
      sc[0] = fast_exp2(sc[0] - mref0);
      sc[1] = fast_exp2(sc[1] - mref1);
      sc[2] = fast_exp2(sc[2] - mref0);
      sc[3] = fast_exp2(sc[3] - mref1);
      l0 += sc[0] + sc[2];
      l1 += sc[1] + sc[3];
      // P^T B fragment via movmatrix: (keys 0-7) and (keys 8-15) blocks
      const unsigned pb0 = movm_trans(f2_to_f16x2(sc[0], sc[1]));
      const unsigned pb1 = movm_trans(f2_to_f16x2(sc[2], sc[3]));
      const int vkey = kbase + (vmat >> 1) * 8 + vr;
#pragma unroll
      for (int jj = 0; jj < 2; ++jj) {
        unsigned rv[4];
        ldsm_x4_trans(rv, smem_u32(vst + vkey * KROW + hh * HD + jj * 32 + (vmat & 1) * 16));
        unsigned ae[4], ao[4];
#pragma unroll
        for (int m = 0; m < 4; ++m) {
          ae[m] = e4m3x2_to_f16x2((unsigned short)prmt(rv[m], 0x0020u));
          ao[m] = e4m3x2_to_f16x2((unsigned short)prmt(rv[m], 0x0031u));
        }
        // A fragment order: a0a1 (row g, keys 0-7) = M0, a2a3 (row g+8) = M1, a4a5 (keys 8-15) = M2, a6a7 = M3
        mma_f16(o[2 * jj], ae, pb0, pb1);
        mma_f16(o[2 * jj + 1], ao, pb0, pb1);
      }
    }
    cp_wait<0>();
    __syncthreads();
    // ---- partials at the logit-0 reference into smem: xo[warp][query 0..7][64 dims]
    float* xo = reinterpret_cast<float*>(ring);
    float* xl = xo + 8 * 8 * 64;
#pragma unroll
    for (int sh = 4; sh < 32; sh <<= 1) {
      l0 += __shfl_xor_sync(0xffffffffu, l0, sh);
      l1 += __shfl_xor_sync(0xffffffffu, l1, sh);
    }
    const float f0 = fast_exp2(mref0 - LSE_REF), f1 = fast_exp2(mref1 - LSE_REF);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int jj = i >> 1, par = i & 1;
      const int dlo = 2 * (16 * jj + g) + par, dhi = 2 * (16 * jj + 8 + g) + par;
      xo[(warp * 8 + 2 * c) * 64 + dlo] = o[i][0] * f0 * vsc;
      xo[(warp * 8 + 2 * c + 1) * 64 + dlo] = o[i][1] * f1 * vsc;
      xo[(warp * 8 + 2 * c) * 64 + dhi] = o[i][2] * f0 * vsc;
      xo[(warp * 8 + 2 * c + 1) * 64 + dhi] = o[i][3] * f1 * vsc;
    }
    if (g == 0) {
      xl[warp * 8 + 2 * c] = l0 * f0;
      xl[warp * 8 + 2 * c + 1] = l1 * f1;
    }
    __syncthreads();
    for (int it = tid; it < 2 * 8 * 16; it += NTHR) {        // (head, q head, 4 dims)
      const int d4 = it & 15, gq = (it >> 4) & 7, h_ = it >> 7;
      float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f, lsum = 0.f;
#pragma unroll
      for (int k = 0; k < KS; ++k) {
        const int w = h_ + 2 * k;
        const float4 v = *reinterpret_cast<const float4*>(xo + (w * 8 + gq) * 64 + d4 * 4);
        a0 += v.x; a1 += v.y; a2 += v.z; a3 += v.w;
        lsum += xl[w * 8 + gq];
      }
      const size_t wrow = (size_t)b * hq + (h0 + h_) * 8 + gq;
""",
    _DD34,
    r"""      
      const unsigned char* kst = is_new ? newst : ring + (t & (NSTAGE - 1)) * STAGE;
      const unsigned char* vst = kst + (is_new ? NEWROWS : BN) * KROW;
      const int pos0 = is_new ? seq : lo + t * BN;
      float sc[NTL][4];
#pragma unroll
      for (int nt = 0; nt < NTL; ++nt) {
#pragma unroll
        for (int e = 0; e < 4; ++e) sc[nt][e] = 0.f;
        const unsigned kaddr = smem_u32(kst + (nt * 8 + g) * KROW + hh * HD + c * 8);
#pragma unroll
        for (int k2 = 0; k2 < 2; ++k2) {
          unsigned b0, b1;
          lds64(kaddr + k2 * 32, b0, b1);
          mma_e4m3(sc[nt], qa[k2], b0, b1);
        }
      }
      const bool interior = !is_new && (pos0 + BN <= hi) && (pos0 >= wlo + L - 1);
      float mx0 = NEG_BIG, mx1 = NEG_BIG;
      if (interior) {
#pragma unroll
        for (int nt = 0; nt < NTL; ++nt) {
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            sc[nt][e] *= sl2;
            sc[nt][2 + e] *= sl2;
            mx0 = fmaxf(mx0, sc[nt][e]);
            mx1 = fmaxf(mx1, sc[nt][2 + e]);
          }
        }
      } else {
#pragma unroll
        for (int nt = 0; nt < NTL; ++nt) {
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const int kk = nt * 8 + c * 2 + e;
            bool w0, w1;
            if (is_new) {
              w0 = (kk < L) && (kk <= jr0);
              w1 = (kk < L) && (kk <= jr1);
            } else {
              const int pos = pos0 + kk;
              w0 = (pos < hi) && (pos >= wlo + jr0);
              w1 = (pos < hi) && (pos >= wlo + jr1);
            }
            sc[nt][e] = w0 ? sc[nt][e] * sl2 : -INFINITY;
            sc[nt][2 + e] = w1 ? sc[nt][2 + e] * sl2 : -INFINITY;
            mx0 = fmaxf(mx0, sc[nt][e]);
            mx1 = fmaxf(mx1, sc[nt][2 + e]);
          }
        }
      }
      mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
      mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
      mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
      mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
      const bool grow = (mx0 > m0r + RESCALE_T) || (mx1 > m1r + RESCALE_T);
      if (__any_sync(0xffffffffu, grow)) {
        const float n0 = fmaxf(m0r, mx0), n1 = fmaxf(m1r, mx1);
        const float a0 = fast_exp2(m0r - n0), a1 = fast_exp2(m1r - n1);
        m0r = n0;
        m1r = n1;
        l0r *= a0;
        l1r *= a1;
#pragma unroll
        for (int nd = 0; nd < 8; ++nd) {
          o[nd][0] *= a0;
          o[nd][1] *= a0;
          o[nd][2] *= a1;
          o[nd][3] *= a1;
        }
      }
#pragma unroll
      for (int nt = 0; nt < NTL; ++nt) {
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          sc[nt][e] = fast_exp2(sc[nt][e] - m0r);
          sc[nt][2 + e] = fast_exp2(sc[nt][2 + e] - m1r);
          l0r += sc[nt][e];
          l1r += sc[nt][2 + e];
        }
      }
#pragma unroll
      for (int kq = 0; kq < KW / 16; ++kq) {
        unsigned pa[4];
        pa[0] = f2_to_f16x2(sc[2 * kq][0], sc[2 * kq][1]);
        pa[1] = f2_to_f16x2(sc[2 * kq][2], sc[2 * kq][3]);
        pa[2] = f2_to_f16x2(sc[2 * kq + 1][0], sc[2 * kq + 1][1]);
        pa[3] = f2_to_f16x2(sc[2 * kq + 1][2], sc[2 * kq + 1][3]);
        const int key = kq * 16 + (vmat & 1) * 8 + vr;
#pragma unroll
        for (int jj = 0; jj < 2; ++jj) {
          unsigned rv[4];
          ldsm_x4_trans(rv, smem_u32(vst + key * KROW + hh * HD + jj * 32 + (vmat >> 1) * 16));
          const unsigned e0 = e4m3x2_to_f16x2((unsigned short)prmt(rv[0], 0x0020u));
          const unsigned o0 = e4m3x2_to_f16x2((unsigned short)prmt(rv[0], 0x0031u));
          const unsigned e1 = e4m3x2_to_f16x2((unsigned short)prmt(rv[1], 0x0020u));
          const unsigned o1 = e4m3x2_to_f16x2((unsigned short)prmt(rv[1], 0x0031u));
          const unsigned e2 = e4m3x2_to_f16x2((unsigned short)prmt(rv[2], 0x0020u));
          const unsigned o2 = e4m3x2_to_f16x2((unsigned short)prmt(rv[2], 0x0031u));
          const unsigned e3 = e4m3x2_to_f16x2((unsigned short)prmt(rv[3], 0x0020u));
          const unsigned o3 = e4m3x2_to_f16x2((unsigned short)prmt(rv[3], 0x0031u));
          mma_f16(o[4 * jj + 0], pa, e0, e1);
          mma_f16(o[4 * jj + 1], pa, o0, o1);
          mma_f16(o[4 * jj + 2], pa, e2, e3);
          mma_f16(o[4 * jj + 3], pa, o2, o3);
        }
      }
    }
    cp_wait<0>();
    __syncthreads();
    // verify: one partial per row -> straight to the workspace (dims un-permuted)
    float l0 = l0r, l1 = l1r;
    l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
    l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
    const float f0 = fast_exp2(m0r - LSE_REF), f1 = fast_exp2(m1r - LSE_REF);
    const size_t wr0 = (size_t)(b * L + jr0) * hq + (h0 + hh) * 8 + g;
    const size_t wr1 = (size_t)(b * L + jr1) * hq + (h0 + hh) * 8 + g;
#pragma unroll
    for (int nd = 0; nd < 8; ++nd) {
      const int jj = nd >> 2, sub = nd & 3;
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int dim = 2 * (16 * jj + 8 * (sub >> 1) + 2 * c + e) + (sub & 1);
""",
    _DD35,
    r"""      
      const unsigned char* kst = is_new ? newst : ring + (t & (NSTAGE - 1)) * STAGE;
      const unsigned char* vst = kst + (is_new ? NEWROWS : BN) * KROW;
      const int pos0 = is_new ? seq : lo + t * BN;
      {   // V (fp8, both heads) -> f16 into vh: 16 units of 8 B per key row, 4 units per thread
        const int nrows = is_new ? NEWROWS : BN;
#pragma unroll
        for (int i = 0; i < BN * 16 / NTHR; ++i) {
          const int u = tid + i * NTHR;
          const int key = u >> 4, q8 = u & 15;
          if (key < nrows) {
            unsigned w0, w1;
            lds64(smem_u32(vst + key * KROW + q8 * 8), w0, w1);
            uint4 h;
            if constexpr (VM == 1) {
              cvt_v4(w0, h.x, h.y);
              cvt_v4(w1, h.z, h.w);
            } else {
              int_v4(w0, h.x, h.y);
              int_v4(w1, h.z, h.w);
            }
            *reinterpret_cast<uint4*>(vh + key * VROW + q8 * 16) = h;
          }
        }
      }
      const unsigned kaddr = smem_u32(kst + g * KROW + hh * HD + c * 8);
      const bool interior = !is_new && (pos0 + BN <= hi) && (pos0 >= wlo + L - 1);
      if (is_new)
        verify_tile<2>(kaddr, vaddr, qa, o, m0r, m1r, l0r, l1r, false, true, pos0, hi, wlo, jr0, jr1, c, sl2);
      else
        verify_tile<8>(kaddr, vaddr, qa, o, m0r, m1r, l0r, l1r, interior, false, pos0, hi, wlo, jr0, jr1, c, sl2);
    }
    cp_wait<0>();
    __syncthreads();
    float l0 = l0r, l1 = l1r;
    l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
    l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
    const float e0 = fast_exp2(m0r - LSE_REF), e1 = fast_exp2(m1r - LSE_REF);
    const float vs = vsc * (VM == 2 ? 256.f : 1.f);   // VM 2 holds V * 2^-8
    const float f0 = e0 * vs, f1 = e1 * vs;
    const size_t wr0 = (size_t)(b * L + jr0) * hq + (h0 + hh) * 8 + g;
    const size_t wr1 = (size_t)(b * L + jr1) * hq + (h0 + hh) * 8 + g;
#pragma unroll
    for (int nd = 0; nd < 8; ++nd) {
      const int dim = 8 * nd + 2 * c;
      *reinterpret_cast<float2*>(slab + wr0 * HD + dim) = make_float2(o[nd][0] * f0, o[nd][1] * f0);
      *reinterpret_cast<float2*>(slab + wr1 * HD + dim) = make_float2(o[nd][2] * f1, o[nd][3] * f1);
    }
    if (c == 0) {
      slab_l[wr0] = l0 * e0;
      slab_l[wr1] = l1 * e1;
    }
  } else {
    // ================= verify VM 3 (wgmma): warpgroup wg = kv head, warp w4 of it = rows 16 w4.. (tokens 2w4, 2w4+1)
    const int wg = __shfl_sync(0xffffffffu, warp >> 2, 0);
    const int w4 = warp & 3;
    unsigned qa[2][4];                 // e4m3 A fragments, natural dim order (K is read by wgmma unpermuted)
    if constexpr (VM != 4) {
#pragma unroll
      for (int k2 = 0; k2 < 2; ++k2) {
        const unsigned base = smem_u32(qs + (((VM == 6 ? 0 : wg) * HROWS) + w4 * 16) * 64 + k2 * 32 + c * 4);
        qa[k2][0] = lds32(base + g * 64);
        qa[k2][1] = lds32(base + (g + 8) * 64);
        qa[k2][2] = lds32(base + g * 64 + 16);
        qa[k2][3] = lds32(base + (g + 8) * 64 + 16);
      }
    }
    const unsigned long long qdesc0 = wg_desc(smem_u32(qs) + wg * HD);   // VM 4: Q rows as K rows
    const int jr0 = 2 * w4, jr1 = 2 * w4 + 1;
    float o[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) o[i] = 0.f;
    float m0r = NEG_BIG, m1r = NEG_BIG, l0r = 0.f, l1r = 0.f;
    constexpr bool DB = (VM == 4);     // double-buffered f16 V; PV(t-1) issued with QK(t), 1 CTA barrier per tile
    unsigned pp[4][4];                 // VM 4: P of the previous tile (f16 A fragments), pk of its k16 chunks
    int pk = 0;
    unsigned long long vprev = 0;

    if constexpr (VM == 6) {
      for (int t = 0; t < nt_past; ++t) {
        unsigned char* vb6 = vh3 + ((t & 1) * 2 + wg) * BN * 128;
        const unsigned long long vdesc6 = wg_desc(smem_u32(vb6));
        cp_wait<NSTAGE - 2>();
        const unsigned char* kst = ring + (t & (NSTAGE - 1)) * STG;
        const unsigned char* vst = kst + BN * KR;
        {
          const int ch = 2 * (part6 & 3);
          unsigned char* vb_r = vb6 + r6 * 128;
          unsigned char* vb0 = vb_r + ((ch ^ (r6 & 7)) << 4);
          unsigned char* vb1 = vb_r + (((ch + 1) ^ (r6 & 7)) << 4);
          const unsigned char* vs0 = vst + r6 * KR + ((part6 ^ (r6 & 7)) << 4);
          uint4 w0, w1;
          asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%8];\n\tld.shared.v4.b32 {%4,%5,%6,%7}, [%8+4096];\n" : "=r"(w0.x), "=r"(w0.y), "=r"(w0.z), "=r"(w0.w), "=r"(w1.x), "=r"(w1.y), "=r"(w1.z), "=r"(w1.w) : "r"(smem_u32(vs0)));
          uint4 h0a, h1a, h0b, h1b;
          cvt_v4(w0.x, h0a.x, h0a.y); cvt_v4(w0.y, h0a.z, h0a.w);
          cvt_v4(w0.z, h1a.x, h1a.y); cvt_v4(w0.w, h1a.z, h1a.w);
          *reinterpret_cast<uint4*>(vb0) = h0a;
          *reinterpret_cast<uint4*>(vb1) = h1a;
          cvt_v4(w1.x, h0b.x, h0b.y); cvt_v4(w1.y, h0b.z, h0b.w);
          cvt_v4(w1.z, h1b.x, h1b.y); cvt_v4(w1.w, h1b.z, h1b.w);
          *reinterpret_cast<uint4*>(vb0 + 32 * 128) = h0b;
          *reinterpret_cast<uint4*>(vb1 + 32 * 128) = h1b;
        }
        fence_async_smem();
        wg_bar(1 + wg);
        issue6(t + NSTAGE - 1);
        if (per > 5 * BN) idx6_issue(t + 5);
        cp_commit();
        const int pos0 = lo + t * BN;
        const unsigned long long kdesc0 = wg_desc(smem_u32(kst) + wg * HD);
        const bool interior = (pos0 + BN <= hi) && (pos0 >= wlo + L - 1);
        wg_tile<64, true, false>(kdesc0, vdesc6, qa, o, m0r, m1r, l0r, l1r, interior, false, pos0, hi, wlo, jr0, jr1, c,
                                 sl2);
      }
      if (last_ksplit) {
        const int t = nt_past;
        unsigned char* vb6 = vh3 + ((t & 1) * 2 + wg) * BN * 128;
        const unsigned long long vdesc6 = wg_desc(smem_u32(vb6));
        cp_wait<0>();
        const unsigned char* kst = newst;
        const unsigned char* vst = kst + NEWROWS * KR;
        if (r6 < NEWROWS) {
          const int ch = 2 * (part6 & 3);
          unsigned char* vb_r = vb6 + r6 * 128;
          unsigned char* vb0 = vb_r + ((ch ^ (r6 & 7)) << 4);
          unsigned char* vb1 = vb_r + (((ch + 1) ^ (r6 & 7)) << 4);
          const uint4 w0 = *reinterpret_cast<const uint4*>(vst + r6 * KR + part6 * 16);
          uint4 h0v, h1v;
          cvt_v4(w0.x, h0v.x, h0v.y); cvt_v4(w0.y, h0v.z, h0v.w);
          cvt_v4(w0.z, h1v.x, h1v.y); cvt_v4(w0.w, h1v.z, h1v.w);
          *reinterpret_cast<uint4*>(vb0) = h0v;
          *reinterpret_cast<uint4*>(vb1) = h1v;
        }
        fence_async_smem();
        wg_bar(1 + wg);
        const unsigned long long kdesc0 = wg_desc(smem_u32(kst) + wg * HD);
        wg_tile<16, true, false>(kdesc0, vdesc6, qa, o, m0r, m1r, l0r, l1r, false, true, seq, hi, wlo, jr0, jr1, c, sl2);
      }
    } else
    for (int t = 0; t < n_tiles; ++t) {
      cp_wait<NSTAGE - 2>();
      if (!(p.dbg & 48)) fence_async_smem();   // cp.async K rows -> visible to the wgmma (async proxy)
""",
    _DD20,
    r"""      
      const unsigned char* kst = is_new ? newst : ring + (t & (NSTAGE - 1)) * STG;
      const unsigned char* vst = kst + (is_new ? NEWROWS : BN) * KR;
      const int pos0 = is_new ? seq : lo + t * BN;
      unsigned char* vbuf = vh3 + (DB ? (t & 1) * 2 * BN * 128 : 0);
      const unsigned long long kdesc0 = wg_desc(smem_u32(kst) + wg * HD);
      const unsigned long long vdesc0 = wg_desc(smem_u32(vbuf) + wg * BN * 128);
      const bool interior = !is_new && (pos0 + BN <= hi) && (pos0 >= wlo + L - 1);
      {   // V (fp8, both heads, 128 B rows) -> f16 [head][key][128 B] with the 128B swizzle (chunk ^ key & 7)
        const int nrows = is_new ? NEWROWS : BN;
#pragma unroll
        for (int i = 0; i < BN * 16 / NTHR; ++i) {
          const int u = tid + i * NTHR;
          const int key = u >> 4, q8 = u & 15;
          if (key < nrows) {
            unsigned w0, w1;
            lds64(smem_u32(vst + key * KR + q8 * 8), w0, w1);
            uint4 h;
            cvt_v4(w0, h.x, h.y);
            cvt_v4(w1, h.z, h.w);
            *reinterpret_cast<uint4*>(vbuf + (q8 >> 3) * BN * 128 + key * 128 + (((q8 & 7) ^ (key & 7)) << 4)) = h;
          }
        }
      }
      fence_async_smem();
""",
    _DD22,
    r"""    float l0 = l0r, l1 = l1r;
    l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
    l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
    const bool rl0 = l0 > 0.f && !(m0r > LSE_HLO && m0r < LSE_HHI);
    const bool rl1 = l1 > 0.f && !(m1r > LSE_HLO && m1r < LSE_HHI);
    const float e0 = rl0 ? 1.f : fast_exp2(m0r - LSE_HREF);
    const float e1 = rl1 ? 1.f : fast_exp2(m1r - LSE_HREF);
    const float f0 = e0 * vsc, f1 = e1 * vsc;
    const size_t n1 = (size_t)gridDim.x * gridDim.y * L * p.hq;
    if constexpr (VM == 6) {
      __syncthreads();
      float* sm_o = reinterpret_cast<float*>(ring);          // [8 nd][128 threads][4 floats] = 16 KB
      float* sm_l = sm_o + 8 * 128 * 4;                      // [2 WGs][32 quads][2 floats]
      float* sm_m = sm_l + 128;                              // per-WG flagged max, then true denominator
      float* sm_lt = sm_m + 128;
      if (wg == 1) {
#pragma unroll
        for (int nd = 0; nd < 4; ++nd) {
          *reinterpret_cast<float4*>(sm_o + (nd * 128 + i6) * 4) =
              make_float4(o[4 * nd] * f0, o[4 * nd + 1] * f0, o[4 * nd + 2] * f1, o[4 * nd + 3] * f1);
        }
      } else {
#pragma unroll
        for (int nd = 4; nd < 8; ++nd) {
          *reinterpret_cast<float4*>(sm_o + (nd * 128 + i6) * 4) =
              make_float4(o[4 * nd] * f0, o[4 * nd + 1] * f0, o[4 * nd + 2] * f1, o[4 * nd + 3] * f1);
        }
      }
      if (c == 0) {
        const int md = wg * 64 + (i6 >> 2) * 2;
        *reinterpret_cast<float2*>(sm_l + md) =
            make_float2(rl0 ? LSE_NAN : l0 * e0, rl1 ? LSE_NAN : l1 * e1);
        if (rl0) { sm_m[md] = m0r; sm_lt[md] = l0; }
        if (rl1) { sm_m[md + 1] = m1r; sm_lt[md + 1] = l1; }
      }
      __syncthreads();
      const size_t wr0 = (size_t)(b * L + jr0) * hq + h0 * 8 + g;
      const size_t wr1 = (size_t)(b * L + jr1) * hq + h0 * 8 + g;
      const int od = (1 - wg) * 64 + (i6 >> 2) * 2;
      const float2 ol = *reinterpret_cast<const float2*>(sm_l + od);
      const bool rel0 = rl0 || ol.x != ol.x;
      const bool rel1 = rl1 || ol.y != ol.y;
      float mc0 = LSE_HREF, mc1 = LSE_HREF;
      float a0 = 1.f, b0 = 1.f, a1 = 1.f, b1 = 1.f;
      if (rel0) {
        const float om0 = ol.x != ol.x ? sm_m[od] : (ol.x > 0.f ? LSE_HREF : NEG_BIG);
        const float am0 = rl0 ? m0r : (l0 > 0.f ? LSE_HREF : NEG_BIG);
        mc0 = fmaxf(am0, om0);
        a0 = l0 > 0.f ? fast_exp2((rl0 ? m0r : LSE_HREF) - mc0) : 0.f;
        b0 = (ol.x != ol.x || ol.x > 0.f) ? fast_exp2((ol.x != ol.x ? om0 : LSE_HREF) - mc0) : 0.f;
      }
      if (rel1) {
        const float om1 = ol.y != ol.y ? sm_m[od + 1] : (ol.y > 0.f ? LSE_HREF : NEG_BIG);
        const float am1 = rl1 ? m1r : (l1 > 0.f ? LSE_HREF : NEG_BIG);
        mc1 = fmaxf(am1, om1);
        a1 = l1 > 0.f ? fast_exp2((rl1 ? m1r : LSE_HREF) - mc1) : 0.f;
        b1 = (ol.y != ol.y || ol.y > 0.f) ? fast_exp2((ol.y != ol.y ? om1 : LSE_HREF) - mc1) : 0.f;
      }
      if (wg == 0) {
#pragma unroll
        for (int nd = 0; nd < 4; ++nd) {
          const float4 p1 = *reinterpret_cast<const float4*>(sm_o + (nd * 128 + i6) * 4);
          const int dim = 8 * nd + 2 * c;
          *reinterpret_cast<float2*>(slab + wr0 * HD + dim) =
              make_float2(fmaf(o[4 * nd], f0 * a0, p1.x * b0), fmaf(o[4 * nd + 1], f0 * a0, p1.y * b0));
          *reinterpret_cast<float2*>(slab + wr1 * HD + dim) =
              make_float2(fmaf(o[4 * nd + 2], f1 * a1, p1.z * b1), fmaf(o[4 * nd + 3], f1 * a1, p1.w * b1));
        }
      } else {
#pragma unroll
        for (int nd = 4; nd < 8; ++nd) {
          const float4 p0 = *reinterpret_cast<const float4*>(sm_o + (nd * 128 + i6) * 4);
          const int dim = 8 * nd + 2 * c;
          *reinterpret_cast<float2*>(slab + wr0 * HD + dim) =
              make_float2(fmaf(o[4 * nd], f0 * a0, p0.x * b0), fmaf(o[4 * nd + 1], f0 * a0, p0.y * b0));
          *reinterpret_cast<float2*>(slab + wr1 * HD + dim) =
              make_float2(fmaf(o[4 * nd + 2], f1 * a1, p0.z * b1), fmaf(o[4 * nd + 3], f1 * a1, p0.w * b1));
        }
      }
      if (wg == 0 && c == 0) {
        const float2 lt = rel0 || rel1 ? *reinterpret_cast<const float2*>(sm_lt + od) : make_float2(0.f, 0.f);
        const float ls0 = (rl0 ? l0 : l0 * e0) * a0 + (ol.x != ol.x ? lt.x : ol.x) * b0;
        const float ls1 = (rl1 ? l1 : l1 * e1) * a1 + (ol.y != ol.y ? lt.y : ol.y) * b1;
        const bool out0 = rel0 && ls0 > 0.f, out1 = rel1 && ls1 > 0.f;
        slab_l[wr0] = out0 ? LSE_NAN : ls0;
        slab_l[wr1] = out1 ? LSE_NAN : ls1;
        if (out0) { slab_l[n1 + wr0] = mc0; slab_l[2 * n1 + wr0] = ls0; }
        if (out1) { slab_l[n1 + wr1] = mc1; slab_l[2 * n1 + wr1] = ls1; }
      }
      if (p.dbg & 32) {
        __syncthreads();
        const int bg = b * hkv + hg;
        unsigned* sm_tkt = reinterpret_cast<unsigned*>(sm_m);
        if (tid == 0) {
          unsigned tkt;
          asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;" : "=r"(tkt) : "l"(&p.cnt[bg * 64]) : "memory");
          const unsigned rank = tkt & 127u;
          const unsigned epoch = (tkt >> 7) + 1u;
          sm_tkt[0] = rank;
          sm_tkt[1] = epoch;
          if (rank == 127u) {
            asm volatile("st.release.gpu.u32 [%0], %1;" :: "l"(&p.cnt[bg * 64 + 32]), "r"(epoch) : "memory");
          }
        }
        __syncthreads();
        const unsigned rank = sm_tkt[0];
        if (rank < 64u) return;
        const unsigned epoch = sm_tkt[1];
        const int row_local = (int)(rank - 64u);
        const int tok_l = row_local >> 3;
        const int qh_l = row_local & 7;
        constexpr int nrows = 128;
        const int wr = tok_l * 16 + h0 * 8 + qh_l;
        const int col4 = tid & 15;
        const int sg = tid >> 4;
        const size_t qkv_gate_off = (size_t)tok_l * qkv_w + (size_t)(16 + 2 * hkv + h0 * 8 + qh_l) * HD + col4 * 4;
        const uint2 g_raw = __ldg(reinterpret_cast<const uint2*>(p.qkv + qkv_gate_off));
        float sig0, sig1, sig2, sig3;
        {
          const float g0 = __uint_as_float(g_raw.x << 16);
          const float g1 = __uint_as_float(g_raw.x & 0xffff0000u);
          const float g2 = __uint_as_float(g_raw.y << 16);
          const float g3 = __uint_as_float(g_raw.y & 0xffff0000u);
          sig0 = 1.0f / (1.0f + __expf(-g0));
          sig1 = 1.0f / (1.0f + __expf(-g1));
          sig2 = 1.0f / (1.0f + __expf(-g2));
          sig3 = 1.0f / (1.0f + __expf(-g3));
        }
        const int base_idx0 = sg * nrows + wr;
        const float* ws_ptr = p.ws + base_idx0 * HD + col4 * 4;
        const float* wsl_ptr = p.wsl + base_idx0;
        asm volatile("" : "+l"(ws_ptr), "+l"(wsl_ptr));
        if (rank < 127u) {
          if (tid == 0) {
            unsigned rdy = 0u;
            do {
              asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(rdy) : "l"(&p.cnt[bg * 64 + 32]) : "memory");
              if (rdy == epoch) break;
              asm volatile("nanosleep.u32 16;");
            } while (true);
          }
          __syncthreads();
        }
        float4 v4s[8];
        float lvs[8];
        asm volatile(
          "ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%16+0]; "
          "ld.global.cg.v4.f32 {%4,%5,%6,%7}, [%16+524288]; "
          "ld.global.cg.v4.f32 {%8,%9,%10,%11}, [%16+1048576]; "
          "ld.global.cg.v4.f32 {%12,%13,%14,%15}, [%16+1572864];"
          : "=f"(v4s[0].x), "=f"(v4s[0].y), "=f"(v4s[0].z), "=f"(v4s[0].w),
            "=f"(v4s[1].x), "=f"(v4s[1].y), "=f"(v4s[1].z), "=f"(v4s[1].w),
            "=f"(v4s[2].x), "=f"(v4s[2].y), "=f"(v4s[2].z), "=f"(v4s[2].w),
            "=f"(v4s[3].x), "=f"(v4s[3].y), "=f"(v4s[3].z), "=f"(v4s[3].w)
          : "l"(ws_ptr)
        );
        asm volatile(
          "ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%16+2097152]; "
          "ld.global.cg.v4.f32 {%4,%5,%6,%7}, [%16+2621440]; "
          "ld.global.cg.v4.f32 {%8,%9,%10,%11}, [%16+3145728]; "
          "ld.global.cg.v4.f32 {%12,%13,%14,%15}, [%16+3670016];"
          : "=f"(v4s[4].x), "=f"(v4s[4].y), "=f"(v4s[4].z), "=f"(v4s[4].w),
            "=f"(v4s[5].x), "=f"(v4s[5].y), "=f"(v4s[5].z), "=f"(v4s[5].w),
            "=f"(v4s[6].x), "=f"(v4s[6].y), "=f"(v4s[6].z), "=f"(v4s[6].w),
            "=f"(v4s[7].x), "=f"(v4s[7].y), "=f"(v4s[7].z), "=f"(v4s[7].w)
          : "l"(ws_ptr)
        );
        if (col4 == 0) {
          asm volatile(
            "ld.global.cg.f32 %0, [%8+0]; "
            "ld.global.cg.f32 %1, [%8+8192]; "
            "ld.global.cg.f32 %2, [%8+16384]; "
            "ld.global.cg.f32 %3, [%8+24576]; "
            "ld.global.cg.f32 %4, [%8+32768]; "
            "ld.global.cg.f32 %5, [%8+40960]; "
            "ld.global.cg.f32 %6, [%8+49152]; "
            "ld.global.cg.f32 %7, [%8+57344];"
            : "=f"(lvs[0]), "=f"(lvs[1]), "=f"(lvs[2]), "=f"(lvs[3]),
              "=f"(lvs[4]), "=f"(lvs[5]), "=f"(lvs[6]), "=f"(lvs[7])
            : "l"(wsl_ptr)
          );
        }
        float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
        float l_sub = 0.f;
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
          acc0 += v4s[ks].x;
          acc1 += v4s[ks].y;
          acc2 += v4s[ks].z;
          acc3 += v4s[ks].w;
          if (col4 == 0) l_sub += lvs[ks];
        }
        *reinterpret_cast<float4*>(sm_o + (sg * 16 + col4) * 4) = make_float4(acc0, acc1, acc2, acc3);
        if (col4 == 0) sm_l[sg] = l_sub;
        __syncthreads();
        float l_tot = 0.f;
#pragma unroll
        for (int k = 0; k < 16; ++k) l_tot += sm_l[k];
        if (l_tot != l_tot) {
          float mx_s = NEG_BIG;
#pragma unroll 1
          for (int s_idx = sg; s_idx < 128; s_idx += 16) {
            const size_t base_idx = (size_t)s_idx * nrows + wr;
            float lx, ms_raw;
            asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(lx) : "l"(p.wsl + base_idx));
            asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(ms_raw) : "l"(p.wsl + n1 + base_idx));
            const float ms = (lx != lx) ? ms_raw : (lx > 0.f ? LSE_HREF : NEG_BIG);
            mx_s = fmaxf(mx_s, ms);
          }
          if (col4 == 0) sm_l[sg] = mx_s;
          __syncthreads();
          float mx = NEG_BIG;
#pragma unroll
          for (int k = 0; k < 16; ++k) mx = fmaxf(mx, sm_l[k]);
          acc0 = 0.f; acc1 = 0.f; acc2 = 0.f; acc3 = 0.f; l_sub = 0.f;
#pragma unroll 1
          for (int s_idx = sg; s_idx < 128; s_idx += 16) {
            const size_t base_idx = (size_t)s_idx * nrows + wr;
            float lx, ms_raw, lt_raw;
            asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(lx) : "l"(p.wsl + base_idx));
            asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(ms_raw) : "l"(p.wsl + n1 + base_idx));
            const float ms = (lx != lx) ? ms_raw : (lx > 0.f ? LSE_HREF : NEG_BIG);
            const float wx = fast_exp2(ms - mx);
            if (col4 == 0) {
              asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(lt_raw) : "l"(p.wsl + 2 * n1 + base_idx));
              const float lt_s = (lx != lx) ? lt_raw : lx;
              l_sub += lt_s * wx;
            }
            float4 v4;
            asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];"
                         : "=f"(v4.x), "=f"(v4.y), "=f"(v4.z), "=f"(v4.w)
                         : "l"(p.ws + base_idx * HD + col4 * 4));
            acc0 = fmaf(v4.x, wx, acc0);
            acc1 = fmaf(v4.y, wx, acc1);
            acc2 = fmaf(v4.z, wx, acc2);
            acc3 = fmaf(v4.w, wx, acc3);
          }
          *reinterpret_cast<float4*>(sm_o + (sg * 16 + col4) * 4) = make_float4(acc0, acc1, acc2, acc3);
          if (col4 == 0) sm_l[sg] = l_sub;
          __syncthreads();
        }
        if (sg == 0) {
          float z0 = 0.f, z1 = 0.f, z2 = 0.f, z3 = 0.f;
          float l_fin = 0.f;
#pragma unroll
          for (int k = 0; k < 16; ++k) {
            const float4 v4 = *reinterpret_cast<const float4*>(sm_o + (k * 16 + col4) * 4);
            z0 += v4.x;
            z1 += v4.y;
            z2 += v4.z;
            z3 += v4.w;
            l_fin += sm_l[k];
          }
          const float inv_l = 1.0f / l_fin;
          const float o0 = z0 * inv_l;
          const float o1 = z1 * inv_l;
          const float o2 = z2 * inv_l;
          const float o3 = z3 * inv_l;
          float ss = o0 * o0 + o1 * o1 + o2 * o2 + o3 * o3;
          ss += __shfl_xor_sync(0xffffu, ss, 1);
          ss += __shfl_xor_sync(0xffffu, ss, 2);
          ss += __shfl_xor_sync(0xffffu, ss, 4);
          ss += __shfl_xor_sync(0xffffu, ss, 8);
          const float rn = rsqrtf(ss * (1.0f / 64.0f) + 1e-5f);
          const unsigned b01 = f2_to_bf16x2(o0 * rn * sig0, o1 * rn * sig1);
          const unsigned b23 = f2_to_bf16x2(o2 * rn * sig2, o3 * rn * sig3);
          *reinterpret_cast<uint2*>(p.out + wr * HD + col4 * 4) = make_uint2(b01, b23);
        }
      }
    } else {
      const size_t wr0 = (size_t)(b * L + jr0) * hq + (h0 + wg) * 8 + g;
      const size_t wr1 = (size_t)(b * L + jr1) * hq + (h0 + wg) * 8 + g;
#pragma unroll
      for (int nd = 0; nd < 8; ++nd) {
        const int dim = 8 * nd + 2 * c;
        *reinterpret_cast<float2*>(slab + wr0 * HD + dim) = make_float2(o[4 * nd] * f0, o[4 * nd + 1] * f0);
        *reinterpret_cast<float2*>(slab + wr1 * HD + dim) = make_float2(o[4 * nd + 2] * f1, o[4 * nd + 3] * f1);
      }
      if (c == 0) {
        slab_l[wr0] = rl0 ? LSE_NAN : l0 * e0;
        slab_l[wr1] = rl1 ? LSE_NAN : l1 * e1;
        if (rl0) { slab_l[n1 + wr0] = m0r; slab_l[2 * n1 + wr0] = l0; }
        if (rl1) { slab_l[n1 + wr1] = m1r; slab_l[2 * n1 + wr1] = l1; }
      }
    }
  }
}
""",
    _DD13,
    _DD14,
    '  cudaLaunchConfig_t cfg={}; cfg.gridDim=grid; cfg.blockDim=NTHR; cfg.dynamicSmemBytes=smem; cfg.stream=st;\n  cudaLaunchAttribute attr={};\n  if(prm.dbg & 64) {attr.id=cudaLaunchAttributeProgrammaticStreamSerialization;attr.val.programmaticStreamSerializationAllowed=1;cfg.attrs=&attr;cfg.numAttrs=1;}\n',
    _DD43,
    '  dim3 grid((unsigned)n_split, (unsigned)pt.size(0), (unsigned)hkv);\n  cudaStream_t st = at::cuda::getCurrentCUDAStream();\n  attn_launch_t<8,2,6>(prm,grid,st);\n}\n',
))
_R3_DECL='\nvoid attn_run(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq,\n              torch::Tensor loc, torch::Tensor ksc, torch::Tensor vsc, torch::Tensor cos_t, torch::Tensor sin_t,\n              torch::Tensor out, torch::Tensor ws, torch::Tensor wsl, torch::Tensor cnt, int64_t L, int64_t n_split,\n              int64_t hq, int64_t hkv, int64_t page_shift, int64_t window, int64_t rope, double scale_log2,\n              int64_t nstage, int64_t dbg, int64_t vm);\n'
from torch.utils.cpp_extension import load_inline
_R3_MOD=None

_R3_CNT = {}

def _r3_build():
 global _R3_MOD
 if _R3_MOD is None:
  os.environ.setdefault('TORCH_CUDA_ARCH_LIST','9.0a')
  _R3_MOD=load_inline(name='okc_stk12_r3_acquire',cpp_sources=_R3_DECL,cuda_sources=_R3_SRC,functions=['attn_run'],extra_cuda_cflags=['-O3','-std=c++20','-Xptxas=-v'],verbose=False)
 return _R3_MOD

def _r3_run(d,vm=6,stages=3,split=256,pdl=True,br=1):
 c=d['config'];q=d['qkv'];pt=d['page_table'];b,l,hq,hkv=[c[x] for x in ('batch','q_len','num_q_heads','num_kv_heads')]
 nrows=b*l*hq;co,si=_rope_table(c['rope_theta'] or 500000.,64,q.device)
 out=torch.empty((b,l,hq*64),dtype=torch.bfloat16,device=q.device)
 ws=torch.empty((split,nrows,64),dtype=torch.float32,device=q.device);wl=torch.empty((3*split,nrows),dtype=torch.float32,device=q.device)
 use_ticket=(vm==6 and b==1 and split>=64 and split*b*hkv<=264)
 if use_ticket:
  ckey=(q.device,split,b)
  cnt=_R3_CNT.get(ckey)
  if cnt is None:
   cnt=torch.zeros((4096,),dtype=torch.int32,device=q.device)
   _R3_CNT[ckey]=cnt
  _r3_build().attn_run(q,d['k_cache'],d['v_cache'],pt,d['seq_lens'],d['cache_loc'],d['k_scale'],d['v_scale'],co,si,out,ws,wl,cnt,l,split,hq,hkv,c['page_size'].bit_length()-1,c['window'],int(bool(c['rope_theta'])),c['sm_scale']*LOG2E*c['qk_scale_factor'],stages,32,vm)
  return out
 _r3_build().attn_run(q,d['k_cache'],d['v_cache'],pt,d['seq_lens'],d['cache_loc'],d['k_scale'],d['v_scale'],co,si,out,ws,wl,pt,l,split,hq,hkv,c['page_size'].bit_length()-1,c['window'],int(bool(c['rope_theta'])),c['sm_scale']*LOG2E*c['qk_scale_factor'],stages,64 if pdl else 0,vm)
 _c2350_r3_merge[(triton.cdiv(nrows,br),)](q,out,ws,wl,NROWS=nrows,HQ=hq,HKV=hkv,L=l,SPLIT=split,BS=triton.next_power_of_2(split),BR=br,EPS=1e-5,PDL=pdl,launch_pdl=pdl,num_warps=2)
 return out

_r3_previous_kernel = kernel_fn

def kernel_fn(data: Inputs) -> torch.Tensor:
    c=data['config']
    if (c['batch'] in (1,2) and c['q_len']==8 and not c['window'] and not c['rope_theta']
        and c['num_q_heads']==16 and c['num_kv_heads']==2 and c['head_dim']==64
        and c['page_size']==1 and data['page_table'].shape[1]*c['page_size']>=(65536 if c['batch']==1 else 8192)):
        return _r3_run(data,stages=2,split=256 if c['batch']==1 else 128)
    return _r3_previous_kernel(data)

_PAR_BUILDS.append(_r3_build)


# ==== claude-attn C1: + codex-attn-2 R4A BN32 whole-row full-decode slabs (attn-115, ba0736fa) ====
# attn-115: whole-row BN32 full-decode derivative, fixed NS3.
from torch.utils.cpp_extension import load_inline
_R4_DECL = '\nvoid attn_run(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq,\n              torch::Tensor loc, torch::Tensor ksc, torch::Tensor vsc, torch::Tensor cos_t, torch::Tensor sin_t,\n              torch::Tensor out, torch::Tensor ws, torch::Tensor wsl, torch::Tensor cnt, int64_t L, int64_t n_split,\n              int64_t hq, int64_t hkv, int64_t page_shift, int64_t window, int64_t rope, double scale_log2,\n              int64_t nstage, int64_t dbg, int64_t vm);\n'
_R4_SRC = ''.join((
    _DD25,
    _DD46,
    '  constexpr bool IDXS = (L != 1) ? (VM >= 4) : (VM == 1);\n  constexpr int IDXD = 8, IDXL = NSTAGE;\n  int* idxr = reinterpret_cast<int*>(newst + 2 * NEWROWS * KR);    // [IDXD][BN]\n',
    _DD31,
    _DD47,
    '  if constexpr (!IDXS) {\n#pragma unroll\n    for (int t = 0; t < NSTAGE - 1; ++t) {\n      r0[t] = row_of(t, kl);\n',
    _DD48,
    '  __syncthreads();\n',
    _DD5,
    _DD32,
    r"""    unsigned stg_cur = 0;
    for (int t = 0; t < n_tiles; ++t) {
      cp_wait<NSTAGE - 2>();
      __syncthreads();
      unsigned stg_iss = (stg_cur == 0) ? (NSTAGE - 1) * STAGE : stg_cur - STAGE;
      if constexpr (VLOOK) stg_iss = __shfl_sync(0xffffffffu, stg_iss, 0);
      if constexpr (IDXS) {
""",
    _DD49,
    _DD13,
    '\ntemplate <int L, int NS, int VM, bool VLOOK = false, bool FAST_PRO = false>\nstatic void attn_launch_t(const AttnParams& prm, dim3 grid, cudaStream_t st) {\n  constexpr int smem = attn_smem_bytes<L, NS, VM>();\n',
    _DD50,
    r"""  dim3 grid((unsigned)n_split, (unsigned)pt.size(0), (unsigned)(hkv / 2));
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  if (window > 0) {
    if (pt.size(0) >= 32) attn_launch_t<1, 3, 1, false, true>(prm, grid, st);
    else attn_launch_t<1, 3, 1, false, false>(prm, grid, st);
  } else {
    attn_launch_t<1, 3, 1, true, false>(prm, grid, st);
  }

}

""",
))

_r4_mod = None
def _r4_build():
    global _r4_mod
    if _r4_mod is None:
        os.environ.setdefault('TORCH_CUDA_ARCH_LIST', '9.0a')
        _r4_mod = load_inline(name='okc_pi_r4mf_2148ptx2_fp32', cpp_sources=_R4_DECL,
                             cuda_sources=_R4_SRC, functions=['attn_run'],
                             extra_cuda_cflags=['-O3','-std=c++20','-Xptxas=-v'], verbose=False)
    return _r4_mod
@triton.jit
def _r4_merge_new(Q, KC, VC, LOC, SEQ, KS, VS, CO, SI, WS, WL, OUT,
              HQ:tl.constexpr,HKV:tl.constexpr,B:tl.constexpr,SPLIT:tl.constexpr,BS:tl.constexpr,
              SCALE:tl.constexpr,PDL:tl.constexpr,TMAX:tl.constexpr,ROPE:tl.constexpr):
    hr=tl.program_id(0);b=hr//HQ;qh=hr%HQ;h=qh//8
    d=tl.arange(0,64);qw:tl.constexpr=(2*HQ+2*HKV)*64
    ksc=tl.load(KS);vsc=tl.load(VS)
    qi=tl.load(Q+b*qw+qh*64+d).to(tl.float32)
    ki=tl.load(Q+b*qw+HQ*64+h*64+d).to(tl.float32)
    rnq=tl.rsqrt(tl.sum(qi*qi,0)/64+1e-5);rnk=tl.rsqrt(tl.sum(ki*ki,0)/64+1e-5)
    if ROPE:
        seq=tl.load(SEQ+b)
        qp=tl.load(Q+b*qw+qh*64+(d^1)).to(tl.float32)
        kp=tl.load(Q+b*qw+HQ*64+h*64+(d^1)).to(tl.float32)
        co=tl.load(CO+tl.minimum(seq,TMAX-1)*32+d//2);si=tl.load(SI+tl.minimum(seq,TMAX-1)*32+d//2)
        sign=tl.where(d%2==0,-1.,1.)
        q=((qi*rnq)*co+sign*(qp*rnq)*si).to(tl.float8e4nv).to(tl.float32)
        k=(((ki*rnk)*co+sign*(kp*rnk)*si)/ksc).to(tl.float8e4nv)
    else:
        q=(qi*rnq).to(tl.float8e4nv).to(tl.float32)
        k=(ki*rnk/ksc).to(tl.float8e4nv)
    vi=tl.load(Q+b*qw+(HQ+HKV)*64+h*64+d).to(tl.float32)
    v=(vi/vsc).to(tl.float8e4nv)
    loc=tl.load(LOC+b)
    tl.store(KC+loc*HKV*64+h*64+d,k,mask=qh%8==0)
    tl.store(VC+loc*HKV*64+h*64+d,v,mask=qh%8==0)
    weight=tl.exp2(tl.sum(q*k.to(tl.float32),0)*ksc*SCALE)
    anew=weight*v.to(tl.float32)*vsc
    gate=tl.load(Q+b*qw+(HQ+2*HKV)*64+qh*64+d).to(tl.float32)
    if PDL: tl.extra.cuda.gdc_wait()
    s=tl.arange(0,BS)
    old=tl.load(WS+(s[:,None]*B*HQ+hr)*64+d[None,:],s[:,None]<SPLIT,0)
    den=tl.load(WL+s*B*HQ+hr,s<SPLIT,0)
    val=(tl.sum(old,0)+anew * 1.3877787807814457e-17)/(tl.sum(den,0)+weight * 1.3877787807814457e-17)
    val=val*tl.rsqrt(tl.sum(val*val,0)/64+1e-5)*tl.sigmoid(gate)
    tl.store(OUT+hr*64+d,val.to(tl.bfloat16))

def _r4_run(data, bn=32, split=None, stage=3, pdl=True, compact=False):
    cfg = data['config']; qkv = data['qkv']; pt = data['page_table']
    b, l, hq, hkv, page = [cfg[k] for k in ('batch','q_len','num_q_heads','num_kv_heads','page_size')]
    assert l == 1
    ns = split if split is not None else _cuda_plan(cfg, pt.shape[1] * page)[0]
    co, si = _rope_table(cfg['rope_theta'] or 500000., 64, qkv.device)
    out = torch.empty((b, 1, hq * 64), device=qkv.device, dtype=torch.bfloat16)
    ws = torch.empty((ns, b * hq, 64), device=qkv.device, dtype=torch.float32)
    wl = torch.empty((ns, b * hq), device=qkv.device, dtype=torch.float32)
    scale = cfg['sm_scale'] * LOG2E * cfg['qk_scale_factor']
    _r4_build().attn_run(qkv, data['k_cache'], data['v_cache'], pt, data['seq_lens'], data['cache_loc'],
                      data['k_scale'], data['v_scale'], co, si, out, ws, wl, pt, 1, ns, hq, hkv,
                      page.bit_length()-1, cfg['window'], int(bool(cfg['rope_theta'])), scale,
                      stage, 128 * int(pdl), 1)
    _r4_merge_new[(b * hq,)](qkv, data['k_cache'], data['v_cache'], data['cache_loc'], data['seq_lens'],
                        data['k_scale'], data['v_scale'], co, si, ws, wl, out, HQ=hq, HKV=hkv,
                        B=b, SPLIT=ns, BS=triton.next_power_of_2(ns), SCALE=scale, PDL=pdl,
                        TMAX=ROPE_POSITIONS, ROPE=bool(cfg['rope_theta']), num_warps=4, launch_pdl=pdl)
    return out

_r4_owner_kernel = kernel_fn
def kernel_fn(data):
    cfg = data['config']
    if (cfg['q_len'] == 1 and not cfg['window'] and cfg['batch'] >= 8
            and data['qkv'].is_contiguous()
            and _use_cuda(cfg, data['page_table'].shape[1] * cfg['page_size'])):
        return _r4_run(data)
    return _r4_owner_kernel(data)

if torch.cuda.is_available(): _PAR_BUILDS.append(_r4_build)


# ==== claude-attn VM 12 (attn-138) + VM 23 (attn-160): max-free softmax; V(t+1) conversion under QK(t) ====
_V12_SRC = ''.join((
    _DD16,
    _DD51,
    'template <int NK, typename F>\nDEVI void wg_tile_sc2(const unsigned long long kdesc0, const unsigned long long vdesc0, const unsigned (&qa)[2][4],\n                     float (&o)[32], float& m0r, float& m1r, float& l0r, float& l1r, const bool interior,\n                     const bool is_new, const int pos0, const int hi, const int wlo, const int jr0, const int jr1,\n                     const int c, const float sl2, F&& under_qk) {\n',
    _DD52,
    r"""  under_qk();
  wg_wait0();
  if (!interior) {
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int kk = nt * 8 + c * 2 + e;
        bool w0, w1;
        if (is_new) {
          w0 = (kk < 8) && (kk <= jr0);
          w1 = (kk < 8) && (kk <= jr1);
        } else {
          const int pos = pos0 + kk;
          w0 = (pos < hi) && (pos >= wlo + jr0);
          w1 = (pos < hi) && (pos >= wlo + jr1);
        }
        if (!w0) s[4 * nt + e] = -INFINITY;
        if (!w1) s[4 * nt + 2 + e] = -INFINITY;
      }
    }
  }
  float p[NK / 2];
  unsigned pa[NK / 16][4];
  float t0 = 0.f, t1 = 0.f;
  {
    const float nm0 = -m0r, nm1 = -m1r;
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        p[4 * nt + e] = fast_exp2(fmaf(s[4 * nt + e], sl2, nm0));
        p[4 * nt + 2 + e] = fast_exp2(fmaf(s[4 * nt + 2 + e], sl2, nm1));
        t0 += p[4 * nt + e];
        t1 += p[4 * nt + 2 + e];
      }
    }
  }

""",
    _DD53,
    '  wg_wait0();\n}\n\n\n',
    _DD17,
    '  unsigned char* qs = (VM >= 3) ? vh3 + ((VM == 4 || VM == 6 || VM == 12 || VM == 23) ? 2 : 1) * 2 * BN * 128 : smem + NSTAGE * STAGE;   // [2][HROWS][64] e4m3\n',
    _DD3,
    _DD18,
    r"""      const int* idx_t = idx6 + (t % IDXD) * BN + r6;
      const int row0 = idx_t[0];
      const int row1 = idx_t[32];
      const int pos0 = lo + t * BN + r6;
      const bool v0 = pos0 < hi;
      const bool v1 = (pos0 + 32) < hi;
      const int r_0 = v0 ? row0 * page + (pos0 & (page - 1)) : 0;
      const int r_1 = v1 ? row1 * page + ((pos0 + 32) & (page - 1)) : 0;
      const unsigned kdst = dk0 + r6 * 128 + ((part6 ^ (r6 & 7)) << 4);
      const unsigned vdst = dk0 + BN * 128 + r6 * 128 + ((VM == 11 ? (part6 ^ swzv(r6)) : part6) << 4);
      cp_async16(kdst, p.kc + (size_t)r_0 * row_w + off, v0);
      cp_async16(vdst, p.vc + (size_t)r_0 * row_w + off, v0);
      cp_async16(kdst + 0x1000, p.kc + (size_t)r_1 * row_w + off, v1);
      cp_async16(vdst + 0x1000, p.vc + (size_t)r_1 * row_w + off, v1);
    }
  };
  if constexpr (VM == 6 || VM == 11 || VM == 12 || VM == 23) {
    for (int t = 0; t < NSTAGE - 1 + IDXL; ++t) idx6_issue(t);
    cp_commit();
    cp_async_wait_all();
    wg_bar(1 + wg6);
#pragma unroll
    for (int t = 0; t < NSTAGE - 1; ++t) {
      issue6(t);
      cp_commit();
    }
  } else if constexpr (IDXS) {
    for (int t = 0; t < NSTAGE - 1 + IDXL; ++t) idx_issue(t);
    cp_commit();
    cp_async_wait_all();
    __syncthreads();
#pragma unroll
    for (int t = 0; t < NSTAGE - 1; ++t) issue(t, ridx(t, kl), ridx(t, kl + 32));
  } else {
#pragma unroll
    for (int t = 0; t < NSTAGE - 1; ++t) issue(t, r0[t], r1[t]);
  }
  if (last_split) {   // zero the new-token tile (rows >= L must not hold NaN patterns)
    uint4* z4 = reinterpret_cast<uint4*>(newst);
    for (int i = tid; i < 2 * NEWROWS * KR / 16; i += NTHR) z4[i] = make_uint4(0u, 0u, 0u, 0u);
  }

  // ---- 4. queries: RMS-norm (+ RoPE), E4M3, into qs[hh][r][64]; rows r = j * 8 + gq
#pragma unroll
  for (int i = 0; i < QIT; ++i) {
    const int it = tid + i * NTHR;
    const int prow = it >> 3, pp = it & 7;
    const int hh = prow / HROWS, r = prow % HROWS;
    float x[8];
    const unsigned w4[4] = {qraw[i].x, qraw[i].y, qraw[i].z, qraw[i].w};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      x[2 * k] = __uint_as_float(w4[k] << 16);
      x[2 * k + 1] = __uint_as_float(w4[k] & 0xffff0000u);
    }
    float ss = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) ss += x[k] * x[k];
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    float rn = rsqrtf(ss * (1.0f / HD) + 1e-5f);
    if (p.dbg & 1) rn = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) x[k] *= rn;
    if (p.rope) {
      const float cv[4] = {qcos[i].x, qcos[i].y, qcos[i].z, qcos[i].w};
      const float sv[4] = {qsin[i].x, qsin[i].y, qsin[i].z, qsin[i].w};
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float e = x[2 * k], o = x[2 * k + 1];
        x[2 * k] = e * cv[k] - o * sv[k];
        x[2 * k + 1] = e * sv[k] + o * cv[k];
      }
    }
    const unsigned q01 = f2_to_e4m3x2(x[0], x[1]), q23 = f2_to_e4m3x2(x[2], x[3]);
    const unsigned q45 = f2_to_e4m3x2(x[4], x[5]), q67 = f2_to_e4m3x2(x[6], x[7]);
    if (it < 2 * HROWS * 8) {
      if constexpr (VM == 4) {   // [64 rows][128 B = head 0 | head 1], 128B swizzle (as K): A operand from smem
        const int ob = hh * HD + pp * 8;
        *reinterpret_cast<uint2*>(qs + r * 128 + ((((ob >> 4) ^ (r & 7)) << 4) | (ob & 15))) =
            make_uint2(q01 | (q23 << 16), q45 | (q67 << 16));
      } else {
        *reinterpret_cast<uint2*>(qs + (hh * HROWS + r) * 64 + pp * 8) = make_uint2(q01 | (q23 << 16), q45 | (q67 << 16));
      }
    }
  }

""",
    _DD4,
    r"""#pragma unroll
    for (int k = 0; k < 8; ++k) {    // the reference quantizes x / scale
      x[k] = __fdiv_rn(x[k], ksc);
      v[k] = __fdiv_rn(v[k], vsc);
    }
    kn0 = f2_to_e4m3x2(x[0], x[1]) | ((unsigned)f2_to_e4m3x2(x[2], x[3]) << 16);
    kn1 = f2_to_e4m3x2(x[4], x[5]) | ((unsigned)f2_to_e4m3x2(x[6], x[7]) << 16);
    vn0 = f2_to_e4m3x2(v[0], v[1]) | ((unsigned)f2_to_e4m3x2(v[2], v[3]) << 16);
    vn1 = f2_to_e4m3x2(v[4], v[5]) | ((unsigned)f2_to_e4m3x2(v[6], v[7]) << 16);
    if (own_new) {
      const long long rowc = p.loc[b * L + nj];
      const size_t off = (size_t)rowc * row_w + (h0 + nhh) * HD + npp * 8;
      *reinterpret_cast<uint2*>(p.kc + off) = make_uint2(kn0, kn1);
      *reinterpret_cast<uint2*>(p.vc + off) = make_uint2(vn0, vn1);
    }
  }
  if constexpr (VM == 4) fence_async_smem();   // q tile -> async proxy (wgmma A operand)
  __syncthreads();
  if (own_new) {
    const int ob = nhh * HD + npp * 8;                       // byte offset in the 128 B row
    const int kob = (VM >= 3) ? ((((ob >> 4) ^ (nj & 7)) << 4) | (ob & 15)) : ob;
    *reinterpret_cast<uint2*>(newst + nj * KR + kob) = make_uint2(kn0, kn1);
""",
    _DD54,
    '  const int wlo = (p.window > 0) ? seq - (p.window - 1) : -0x3fffffff;\n',
    _DD7,
    _DD8,
    _DD19,
    _DD55,
    r"""        if (rl0) { p.wsl[(size_t)gridDim.x * gridDim.y * L * p.hq + wr0] = m0r; p.wsl[2 * (size_t)gridDim.x * gridDim.y * L * p.hq + wr0] = l0; }
        if (rl1) { p.wsl[(size_t)gridDim.x * gridDim.y * L * p.hq + wr1] = m1r; p.wsl[2 * (size_t)gridDim.x * gridDim.y * L * p.hq + wr1] = l1; }
        const int xi = (g >> 1) * 16 + 4 * w4 + (g & 1);
        xfin[wg][xi] = e0 * vsc;
        xfin[wg][xi + 2] = e1 * vsc;
      }
      wg_bar(1 + wg);
      float fa[16];
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float4 f = reinterpret_cast<const float4*>(xfin[wg] + c * 16)[k];
        fa[4 * k] = f.x; fa[4 * k + 1] = f.y; fa[4 * k + 2] = f.z; fa[4 * k + 3] = f.w;
      }
      const int dim = 16 * w4 + 2 * g;
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const size_t wr = ((size_t)(b * L + nt) * hq + (h0 + wg) * 8 + 2 * c + e) * p.n_split + s;
          const float f = fa[2 * nt + e];
          *reinterpret_cast<float2*>(p.ws + wr * HD + dim) = make_float2(o[4 * nt + e] * f, o[4 * nt + 2 + e] * f);
        }
      }
      return;
    } else

""",
    _DD56,
    '          const uint4 w0 = *reinterpret_cast<const uint4*>(vsrc);\n          const uint4 w1 = *reinterpret_cast<const uint4*>(vsrc + 32 * KR);\n',
    _DD57,
    r"""      cp_wait<NSTAGE - 2>();                             // this thread's copies of tile 0
      conv(0);
      for (int t = 0; t < n_tiles; ++t) {
        const unsigned long long vdesc6 = wg_desc(smem_u32(vh3 + ((t & 1) * 2 + wg) * BN * 128));
        fence_async_smem();                              // K(t) (cp.async) and V16(t) (st.shared) -> async proxy
        wg_bar(1 + wg);                                  // ... complete for the whole warpgroup; tile t-1 retired
        issue6(t + NSTAGE - 1);
        idx6_issue(t + NSTAGE - 1 + IDXL);
        cp_commit();
        const bool is_new = (t >= nt_past);
        const unsigned char* kst = is_new ? newst : ring + (t % NSTAGE) * STG;
        const int pos0 = is_new ? seq : lo + t * BN;
        const unsigned long long kdesc0 = wg_desc(smem_u32(kst) + wg * HD);
        const bool interior = !is_new && (pos0 + BN <= hi) && (pos0 >= wlo + L - 1);
        auto nxt = [&]() { cp_wait<NSTAGE - 2>(); conv(t + 1); };   // tile t+1's copies, then its V conversion
        if (is_new)
          wg_tile_sc2<16>(kdesc0, vdesc6, qa, o, m0r, m1r, l0r, l1r, false, true, pos0, hi, wlo, jr0, jr1, c, sl2, nxt);
        else
          wg_tile_sc2<64>(kdesc0, vdesc6, qa, o, m0r, m1r, l0r, l1r, interior, false, pos0, hi, wlo, jr0, jr1, c, sl2, nxt);
""",
    _DD58,
    r"""        if (!(p.dbg & 16)) fence_async_smem();             // cp.async K + converted V -> async proxy (wgmma)
        wg_bar(1 + wg);                                    // this head's K(t) and V(t) are complete
        issue6(t + NSTAGE - 1);                            // into tile t-1's slot halves (retired by this warpgroup)
        idx6_issue(t + NSTAGE - 1 + IDXL);
        cp_commit();
        if (p.dbg & 2) continue;
        const int pos0 = is_new ? seq : lo + t * BN;
        const unsigned long long kdesc0 = wg_desc(smem_u32(kst) + wg * HD);
        const bool interior = !is_new && (pos0 + BN <= hi) && (pos0 >= wlo + L - 1);
""",
    _DD59,
    '      if (!(p.dbg & 48)) fence_async_smem();   // cp.async K rows -> visible to the wgmma (async proxy)\n',
    _DD20,
    '      if (p.dbg & 2) continue;\n',
    _DD21,
    '      if (!(p.dbg & 16)) fence_async_smem();\n',
    _DD22,
    r"""    __syncthreads();
    float l0 = l0r, l1 = l1r;
    l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
    l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
""",
    _DD23,
    '  if (VM >= 3) return 1024 + NSTAGE * BN * 128 * 2 + ((VM == 4 || VM == 6 || VM == 12 || VM == 23) ? 2 : 1) * 2 * BN * 128 + 2 * L * 8 * 64 + 2 * 16 * 128\n                      + (VM >= 4 ? 8 * BN * 4 : 0) + ((VM == 6 || VM == 11 || VM == 12 || VM == 23) ? 8 * BN * 4 : 0);\n  return NSTAGE * STAGE + 2 * ((L == 1) ? 16 : L * 8) * 64 + 2 * ((L == 1) ? 16 : (VM == 0 ? 64 : 16)) * KROW\n         + ((L != 1 && VM != 0) ? BN * VROW : 0) + ((L == 1 && VM == 1) ? 8 * BN * 4 : 0);\n}\n',
    _DD24,
    '  if (vm == 23) attn_launch_t<8, 3, 23, true>(prm, grid, st);\n  else attn_launch_t<8, 3, 12, true>(prm, grid, st);\n}\n',
))
_v12_mod = None
def _v12_build():
    global _v12_mod
    if _v12_mod is None:
        os.environ.setdefault('TORCH_CUDA_ARCH_LIST', '9.0a')
        _v12_mod = load_inline(name='okc_pi_v12_v12pl_fp32_lu', cpp_sources=_C5_DECL, cuda_sources=_V12_SRC,
                               functions=['attn_run'], extra_cuda_cflags=['-O3', '-std=c++20', '-Xptxas=-v'],
                               verbose=False)
    return _v12_mod

def _v12_run(data, nstage=3, split=None, br=8, pdl=False, vm=12):
    cfg = data['config']; qkv = data['qkv'].contiguous(); pt = data['page_table']
    b, l, hq, hkv, d, page = [cfg[k] for k in ('batch', 'q_len', 'num_q_heads', 'num_kv_heads', 'head_dim', 'page_size')]
    ns = split if split is not None else max(1, min(triton.cdiv(pt.shape[1] * page, 64), 264 // (b * (hkv // 2))))
    nrows = b * l * hq
    ct, st = _rope_table(cfg['rope_theta'] or 500000., 64, qkv.device)
    out = torch.empty((b, l, hq * d), device=qkv.device, dtype=torch.bfloat16)
    ws = torch.empty((ns, nrows, 64), device=qkv.device, dtype=torch.float32)
    wsl = torch.empty((3 * ns, nrows), device=qkv.device, dtype=torch.float32)
    _v12_build().attn_run(qkv, data['k_cache'], data['v_cache'], pt, data['seq_lens'], data['cache_loc'],
        data['k_scale'], data['v_scale'], ct, st, out, ws, wsl, pt, l, ns, hq, hkv, page.bit_length() - 1,
        cfg['window'], int(bool(cfg['rope_theta'])), cfg['sm_scale'] * LOG2E * cfg['qk_scale_factor'],
        nstage, 128 + (64 if pdl else 0), vm)
    _merge[(triton.cdiv(nrows, br),)](qkv, out, ws, wsl, NROWS=nrows, HQ=hq, HKV=hkv, L=l,
        SPLIT=ns, BS=triton.next_power_of_2(ns), BR=br, EPS=RMS_EPS, PDL=pdl, launch_pdl=pdl, num_warps=4)
    return out

def _v12_route(data):
    """The VM6-family route this call would take (None = not ours). Shape/config only."""
    c = data['config']; b = c['batch']; page = c['page_size']
    if not (c['q_len'] == 8 and c['num_q_heads'] == 16 and c['num_kv_heads'] == 2 and c['head_dim'] == 64):
        return None
    keys = data['page_table'].shape[1] * page
    if (b in (1, 2) and not c['window'] and not c['rope_theta'] and page == 1
            and keys >= (65536 if b == 1 else 8192)):
        return 'a'
    if (b >= 16 and c['window'] == 2048 and c['rope_theta'] and page > 0 and page & (page - 1) == 0
            and all(data[k].is_contiguous() for k in ('qkv', 'k_cache', 'v_cache', 'seq_lens', 'cache_loc'))):
        return 'b'
    if not c['window'] and _use_cuda(c, keys):
        return 'c'
    return None

V12_ON = True
V12_A = False
_v12_prev_kernel = kernel_fn
def kernel_fn(data: Inputs) -> torch.Tensor:
    r = _v12_route(data) if V12_ON else None
    if r == 'a' and V12_A:   # off: box18 v1f R3A 21.37 vs VM 12 NS2 21.99 us (attn-138 route a)
        return _v12_run(data, nstage=2, split=256 if data['config']['batch'] == 1 else 128, br=1, pdl=True)
    if r == 'b':   # PDL merge launch (box18 v32s 22.42 -> 22.04 us)
        return _v12_run(data, nstage=3, split=max(1, 132 // data['config']['batch']), pdl=True)
    if r == 'c':   # VM 23: V(t+1) conversion under QK(t) (attn-160: v32f -4.3%, v16f -2.5%)
        return _v12_run(data, nstage=3, vm=23)
    return _v12_prev_kernel(data)

# lab entry points (old route vs VM 12 on the same shape)
def _old_a(d): return _r3_run(d, stages=2, split=256 if d['config']['batch'] == 1 else 128)
def _new_a(d): return _v12_run(d, nstage=2, split=256 if d['config']['batch'] == 1 else 128, br=1, pdl=True)
def _new_a3(d): return _v12_run(d, nstage=3, split=256 if d['config']['batch'] == 1 else 128, br=1, pdl=True)
def _old_b(d): return _c5_run(d, split=max(1, 132 // d['config']['batch']))
def _new_b(d): return _v12_run(d, nstage=3, split=max(1, 132 // d['config']['batch']))
def _new_b8(d): return _v12_run(d, nstage=3, split=max(1, 264 // d['config']['batch']))
def _old_c(d): return _c5_run(d)
def _new_c(d): return _v12_run(d, nstage=3)

if torch.cuda.is_available(): _PAR_BUILDS.append(_v12_build)


# ==== codex-attn-4 R7 (N2418, e097401b): static TP8/page-1 geometry + warp-uniform VM23 controls for verify full ====

# R7: public-geometry specialization composed with warp-uniform VM23 controls.
_r7_mod=None
def _r7_build():
    global _r7_mod
    if _r7_mod is None:
        _r7_mod=load_inline(name='okc_c5s_r11c28_tailwait_sw_guard',cpp_sources=_C5_DECL,cuda_sources=_R7_SRC,
            functions=['attn_run'],extra_cuda_cflags=['-O3','-std=c++20','-Xptxas=-v'],verbose=False)
    return _r7_mod

_R7_SRC = ''.join((
    _DD60,
    r"""DEVI void cp_async16(unsigned dst, const void* src, bool valid) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(valid ? 16 : 0));
}
template <int XP> DEVI void cp16x(unsigned dst, const void* src, bool valid) {
  if constexpr ((XP & 4) != 0)
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(valid ? 16 : 0));
  else
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(valid ? 16 : 0));
}
DEVI void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> DEVI void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N)); }

DEVI float bf16_to_f(unsigned short v) { return __uint_as_float(((unsigned)v) << 16); }

DEVI unsigned short f2_to_e4m3x2(float lo, float hi) {
  unsigned short r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(r) : "f"(hi), "f"(lo));
  return r;
}
DEVI unsigned e4m3x2_to_f16x2(unsigned short v) {
  unsigned r;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(r) : "h"(v));
  return r;
}
DEVI unsigned f2_to_f16x2(float lo, float hi) {
  unsigned r;
  asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
DEVI unsigned f2_to_bf16x2(float lo, float hi) {
  unsigned r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
DEVI float fast_exp2(float x) {
  float r;
  asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x));
  return r;
}

DEVI void mma_e4m3(float* d, const unsigned* a, unsigned b0, unsigned b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
DEVI void mma_f16(float* d, const unsigned* a, unsigned b0, unsigned b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
DEVI void ldsm_x4_trans(unsigned* r, unsigned addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
DEVI unsigned prmt(unsigned a, unsigned sel) {
  unsigned r;
  asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(r) : "r"(a), "r"(0u), "r"(sel));
  return r;
}
DEVI void lds64(unsigned addr, unsigned& a, unsigned& b) {
  asm volatile("ld.shared.v2.b32 {%0, %1}, [%2];\n" : "=r"(a), "=r"(b) : "r"(addr));
}
DEVI unsigned movm_trans(unsigned a) {
  unsigned r;
  asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;\n" : "=r"(r) : "r"(a));
  return r;
}
DEVI unsigned lds32(unsigned addr) {
  unsigned v;
  asm volatile("ld.shared.b32 %0, [%1];\n" : "=r"(v) : "r"(addr));
  return v;
}

DEVI void mbar_init(unsigned addr, unsigned count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(addr), "r"(count));
}
DEVI void mbar_wait(unsigned addr, unsigned parity) {
  asm volatile(
      "{\n"
      ".reg .pred P1;\n"
      "LAB_WAIT:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
      "@P1 bra DONE;\n"
      "bra LAB_WAIT;\n"
      "DONE:\n"
      "}\n" :: "r"(addr), "r"(parity));
}
DEVI void mbar_arrive(unsigned addr) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(addr));
}
DEVI void cp_async_mbar_arrive(unsigned addr) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" :: "r"(addr));
}
DEVI void cp_async_wait_all() { asm volatile("cp.async.wait_all;\n" ::); }
DEVI void consumer_sync() { asm volatile("bar.sync 1, 256;\n" ::); }

// 4 e4m3 (one word) -> 2 f16x2, exact (conversion pipe)
DEVI void cvt_v4(unsigned w, unsigned& lo, unsigned& hi) {
  asm("{\n.reg .b16 a, b;\nmov.b32 {a, b}, %2;\ncvt.rn.f16x2.e4m3x2 %0, a;\ncvt.rn.f16x2.e4m3x2 %1, b;\n}\n"
      : "=r"(lo), "=r"(hi) : "r"(w));
}
// x = b0 | b1 << 16 (e4m3 bytes) -> f16x2 bits of value * 2^-8, exact (integer pipe): s eeee mmm -> s 0eeee mmm0000000
DEVI unsigned e4m3p_f16s8(unsigned x) { return (x + (x & 0x00800080u)) << 7; }
DEVI void int_v4(unsigned w, unsigned& lo, unsigned& hi) {
  lo = e4m3p_f16s8(prmt(w, 0x4140u));
  hi = e4m3p_f16s8(prmt(w, 0x4342u));
}

// One verify tile (v9) for warp (head, m-tile): S = Q K^T (e4m3 mma, K from the fp8 ring), online softmax with lazy
// rescale, then (after the CTA barrier that completes the shared f16 V tile) O += P V via ldmatrix.trans.
// NTL = 8-key n-tiles in this tile (8 for 64 past keys, 2 for the block's new keys).
template <int NTL>
DEVI void verify_tile(const unsigned kaddr, const unsigned vaddr, const unsigned (&qa)[2][4], float (&o)[8][4],
                      float& m0r, float& m1r, float& l0r, float& l1r, const bool interior, const bool is_new,
                      const int pos0, const int hi, const int wlo, const int jr0, const int jr1, const int c,
                      const float sl2) {
  constexpr float RESCALE_T = 8.0f;
  float sc[NTL][4];
#pragma unroll
  for (int nt = 0; nt < NTL; ++nt) {
#pragma unroll
    for (int e = 0; e < 4; ++e) sc[nt][e] = 0.f;
#pragma unroll
    for (int k2 = 0; k2 < 2; ++k2) {
      unsigned b0, b1;
      lds64(kaddr + nt * 8 * KROW + k2 * 32, b0, b1);
      mma_e4m3(sc[nt], qa[k2], b0, b1);
    }
  }
  if (!interior) {
#pragma unroll
    for (int nt = 0; nt < NTL; ++nt) {
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int kk = nt * 8 + c * 2 + e;
        bool w0, w1;
        if (is_new) {
          w0 = (kk < 8) && (kk <= jr0);
          w1 = (kk < 8) && (kk <= jr1);
        } else {
          const int pos = pos0 + kk;
          w0 = (pos < hi) && (pos >= wlo + jr0);
          w1 = (pos < hi) && (pos >= wlo + jr1);
        }
        if (!w0) sc[nt][e] = -INFINITY;
        if (!w1) sc[nt][2 + e] = -INFINITY;
      }
    }
  }
  float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
  for (int nt = 0; nt < NTL; ++nt) {
    mx0 = fmaxf(mx0, fmaxf(sc[nt][0], sc[nt][1]));
    mx1 = fmaxf(mx1, fmaxf(sc[nt][2], sc[nt][3]));
""",
    _DD1,
    r"""      o[nd][0] *= a0;
      o[nd][1] *= a0;
      o[nd][2] *= a1;
      o[nd][3] *= a1;
    }
  }
  const float nm0 = -m0r, nm1 = -m1r;
#pragma unroll
  for (int nt = 0; nt < NTL; ++nt) {
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      sc[nt][e] = fast_exp2(fmaf(sc[nt][e], sl2, nm0));
      sc[nt][2 + e] = fast_exp2(fmaf(sc[nt][2 + e], sl2, nm1));
      l0r += sc[nt][e];
      l1r += sc[nt][2 + e];
    }
  }
  unsigned pa[NTL / 2][4];
#pragma unroll
  for (int kq = 0; kq < NTL / 2; ++kq) {
    pa[kq][0] = f2_to_f16x2(sc[2 * kq][0], sc[2 * kq][1]);
    pa[kq][1] = f2_to_f16x2(sc[2 * kq][2], sc[2 * kq][3]);
    pa[kq][2] = f2_to_f16x2(sc[2 * kq + 1][0], sc[2 * kq + 1][1]);
    pa[kq][3] = f2_to_f16x2(sc[2 * kq + 1][2], sc[2 * kq + 1][3]);
  }
  __syncthreads();   // the shared f16 V tile is complete
#pragma unroll
  for (int kq = 0; kq < NTL / 2; ++kq) {
#pragma unroll
    for (int dp = 0; dp < 4; ++dp) {
      unsigned rv[4];
      ldsm_x4_trans(rv, vaddr + kq * 16 * VROW + dp * 32);
      mma_f16(o[2 * dp], pa[kq], rv[0], rv[1]);
      mma_f16(o[2 * dp + 1], pa[kq], rv[2], rv[3]);
    }
  }
}

// ---- wgmma (VM 3): one warpgroup per kv head, M = 64 rows (8 tokens x 8 q heads), A operands from registers
DEVI void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
DEVI void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
DEVI void wg_wait0() { asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory"); }
// smem matrix descriptor, 128B swizzle, LBO = SBO = 1024 B (8 rows x 128 B; LBO unused for one atom per row)
DEVI unsigned long long wg_desc(unsigned addr) {
  return (unsigned long long)(addr >> 4) | (64ull << 16) | (64ull << 32) | (1ull << 62);
""",
    _DD2,
    _DD51,
    r"""DEVI void wg_pv_first(float* d, const unsigned* a, unsigned long long desc) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, 0, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
      "{%32, %33, %34, %35}, %36, p, 1, 1, 1;\n}\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]),
        "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]),
        "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]),
        "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
struct NoHook { DEVI void operator()() const {} };
template <typename F>
DEVI void wg_tile_first64_slide(const unsigned long long kdesc0, const unsigned long long vdesc0, const unsigned (&qa)[2][4],
                                float (&o)[32], float& m0r, float& m1r, float& l0r, float& l1r, const bool interior,
                                const int pos0, const int hi, const int wlo, const int jr0, const int jr1,
                                const int c, const float sl2, F&& under_qk) {
  float s[32];
  wg_fence();
  wg_qk64_first(s, qa[0], kdesc0);
  wg_qk64(s, qa[1], kdesc0 + 2, 1);
  wg_commit();
  under_qk();
  wg_wait0();
  if (pos0 < 8) {
    const int w_rem = pos0 + c * 2 - jr0;
    if (w_rem < 0) s[0] = -INFINITY;
    if (w_rem <= 0) s[2] = -INFINITY;
    if (w_rem < -1) s[1] = -INFINITY;
    if (w_rem <= -1) s[3] = -INFINITY;
  }
  if (!interior) {
    const int rem_c = hi;
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        if (rem_c <= nt * 8 + e) {
          s[4 * nt + e] = -INFINITY;
          s[4 * nt + 2 + e] = -INFINITY;
        }
      }
    }
  }
  float mx0 = fmaxf(s[0], s[1]), mx1 = fmaxf(s[2], s[3]);
#pragma unroll
  for (int nt = 1; nt < 8; ++nt) {
    mx0 = fmaxf(mx0, fmaxf(s[4 * nt], s[4 * nt + 1]));
    mx1 = fmaxf(mx1, fmaxf(s[4 * nt + 2], s[4 * nt + 3]));
  }
  mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
  mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
  mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
  mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
  m0r = fmaxf(NEG_BIG, mx0 * sl2);
  m1r = fmaxf(NEG_BIG, mx1 * sl2);
  const float nm0 = -m0r, nm1 = -m1r;
  float p[32];
  float t0 = 0.f, t1 = 0.f;
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      p[4 * nt + e] = fast_exp2(fmaf(s[4 * nt + e], sl2, nm0));
      p[4 * nt + 2 + e] = fast_exp2(fmaf(s[4 * nt + 2 + e], sl2, nm1));
      t0 += p[4 * nt + e];
      t1 += p[4 * nt + 2 + e];
    }
  }
  l0r = t0;
  l1r = t1;
  unsigned pa[4][4];
#pragma unroll
  for (int kq = 0; kq < 4; ++kq) {
    pa[kq][0] = f2_to_f16x2(p[8 * kq + 0], p[8 * kq + 1]);
    pa[kq][1] = f2_to_f16x2(p[8 * kq + 2], p[8 * kq + 3]);
    pa[kq][2] = f2_to_f16x2(p[8 * kq + 4], p[8 * kq + 5]);
    pa[kq][3] = f2_to_f16x2(p[8 * kq + 6], p[8 * kq + 7]);
  }
  wg_fence();
  wg_pv_first(o, pa[0], vdesc0);
#pragma unroll
  for (int kq = 1; kq < 4; ++kq) wg_pv(o, pa[kq], vdesc0 + (unsigned long long)(kq * 2048 >> 4));
  wg_commit();
  fence_async_smem();
  wg_wait0();
}
template <typename F>
DEVI void wg_tile_new16_slide(const unsigned long long kdesc0, const unsigned long long vdesc0, const unsigned (&qa)[2][4],
                              float (&o)[32], float& m0r, float& m1r, float& l0r, float& l1r,
                              const int jr0, const int jr1, const int c, const float sl2, F&& under_qk) {
  float s[8];
  wg_fence();
  wg_qk16_first(s, qa[0], kdesc0);
  wg_qk16(s, qa[1], kdesc0 + 2, 1);
  wg_commit();
  under_qk();
  wg_wait0();
  const int w4_new = (int)(threadIdx.x >> 5);
  if (c > w4_new) {
    s[0] = -INFINITY;
    s[2] = -INFINITY;
    s[3] = -INFINITY;
  }
  if (c >= w4_new) s[1] = -INFINITY;
  float mx0 = fmaxf(s[0], s[1]);
  float mx1 = fmaxf(s[2], s[3]);
  mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
  mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
  mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
  mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
  mx0 *= sl2;
  mx1 *= sl2;
  if (__any_sync(0xffffffffu, (mx0 - m0r > 15.f) || (mx1 - m1r > 15.f))) {
    const float n0 = fmaxf(m0r, mx0), n1 = fmaxf(m1r, mx1);
    const float a0 = fast_exp2(m0r - n0), a1 = fast_exp2(m1r - n1);
    m0r = n0;
    m1r = n1;
    l0r *= a0;
    l1r *= a1;
#pragma unroll
    for (int nd = 0; nd < 8; ++nd) {
      o[4 * nd] *= a0;
      o[4 * nd + 1] *= a0;
      o[4 * nd + 2] *= a1;
      o[4 * nd + 3] *= a1;
    }
  }
  const float nm0 = -m0r, nm1 = -m1r;
  const float p0 = fast_exp2(fmaf(s[0], sl2, nm0));
  const float p1 = fast_exp2(fmaf(s[1], sl2, nm0));
  const float p2 = fast_exp2(fmaf(s[2], sl2, nm1));
  const float p3 = fast_exp2(fmaf(s[3], sl2, nm1));
  l0r += p0 + p1;
  l1r += p2 + p3;
  unsigned pa[4];
  pa[0] = f2_to_f16x2(p0, p1);
  pa[1] = f2_to_f16x2(p2, p3);
  pa[2] = 0u;
  pa[3] = 0u;
  wg_fence();
  wg_pv(o, pa, vdesc0);
  wg_commit();
  wg_wait0();
}
template <int NK, bool SLIDE = false, bool NOFENCE = false, bool FIRST_TILE = false, bool AFTER_T0 = false, bool INTERIOR_STATIC = false, typename F, typename G = NoHook>
DEVI void wg_tile_sc2(const unsigned long long kdesc0, const unsigned long long vdesc0, const unsigned (&qa)[2][4],
                     float (&o)[32], float& m0r, float& m1r, float& l0r, float& l1r, const bool interior,
                     const bool is_new, const int pos0, const int hi, const int wlo, const int jr0, const int jr1,
                     const int c, const float sl2, F&& under_qk, G&& after_qk = G()) {
""",
    _DD52,
    r"""  under_qk();
  wg_wait0();
  after_qk();
  if constexpr (!INTERIOR_STATIC) {
    if (!interior) {
      const int rem_c = (SLIDE && AFTER_T0) ? hi : (hi - pos0 - c * 2);
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int kk = nt * 8 + c * 2 + e;
          if constexpr (NK == 16) {
            const bool w0 = (kk < 8) && (kk <= jr0);
            const bool w1 = (kk < 8) && (kk <= jr1);
            if (!w0) s[4 * nt + e] = -INFINITY;
            if (!w1) s[4 * nt + 2 + e] = -INFINITY;
          } else if constexpr (AFTER_T0) {
            if (rem_c <= nt * 8 + e) {
              s[4 * nt + e] = -INFINITY;
              s[4 * nt + 2 + e] = -INFINITY;
            }
          } else {
            const int pos = pos0 + kk;
            const bool w0 = (pos < hi) && (pos >= wlo + jr0);
            const bool w1 = (pos < hi) && (pos >= wlo + jr1);
            if (!w0) s[4 * nt + e] = -INFINITY;
            if (!w1) s[4 * nt + 2 + e] = -INFINITY;
          }
        }
""",
    _DD61,
    '    m0r = fmaxf(NEG_BIG, mx0 * sl2);\n    m1r = fmaxf(NEG_BIG, mx1 * sl2);\n',
    _DD44,
    '    l0r = t0;\n    l1r = t1;\n  } else {\n    {\n      const float nm0 = -m0r, nm1 = -m1r;\n',
    _DD62,
    r"""    }
#pragma unroll
    for (int kq = 0; kq < NK / 16; ++kq) {
      pa[kq][0] = f2_to_f16x2(p[8 * kq + 0], p[8 * kq + 1]);
      pa[kq][1] = f2_to_f16x2(p[8 * kq + 2], p[8 * kq + 3]);
      pa[kq][2] = f2_to_f16x2(p[8 * kq + 4], p[8 * kq + 5]);
      pa[kq][3] = f2_to_f16x2(p[8 * kq + 6], p[8 * kq + 7]);
    }
    const bool bad = !(t0 <= LIM) || !(t1 <= LIM);
    if (__any_sync(0xffffffffu, bad)) {
      float mx0 = fmaxf(s[0], s[1]), mx1 = fmaxf(s[2], s[3]);
#pragma unroll
      for (int nt = 1; nt < NT; ++nt) {
        mx0 = fmaxf(mx0, fmaxf(s[4 * nt], s[4 * nt + 1]));
        mx1 = fmaxf(mx1, fmaxf(s[4 * nt + 2], s[4 * nt + 3]));
      }
      mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
      mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
      mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
      mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
      mx0 *= sl2;
      mx1 *= sl2;
      const float n0 = fmaxf(m0r, mx0), n1 = fmaxf(m1r, mx1);
      const float a0 = fast_exp2(m0r - n0), a1 = fast_exp2(m1r - n1);
      m0r = n0;
      m1r = n1;
      l0r *= a0;
      l1r *= a1;
#pragma unroll
      for (int nd = 0; nd < 8; ++nd) {
        o[4 * nd] *= a0;
        o[4 * nd + 1] *= a0;
        o[4 * nd + 2] *= a1;
        o[4 * nd + 3] *= a1;
      }
      const float nm0 = -m0r, nm1 = -m1r;
      t0 = 0.f;
      t1 = 0.f;
""",
    _DD62,
    r"""#pragma unroll
      for (int kq = 0; kq < NK / 16; ++kq) {
        pa[kq][0] = f2_to_f16x2(p[8 * kq + 0], p[8 * kq + 1]);
        pa[kq][1] = f2_to_f16x2(p[8 * kq + 2], p[8 * kq + 3]);
        pa[kq][2] = f2_to_f16x2(p[8 * kq + 4], p[8 * kq + 5]);
        pa[kq][3] = f2_to_f16x2(p[8 * kq + 6], p[8 * kq + 7]);
      }
    }
    l0r += t0;
    l1r += t1;
  }
  wg_fence();
#pragma unroll
  for (int kq = 0; kq < NK / 16; ++kq) wg_pv(o, pa[kq], vdesc0 + (unsigned long long)(kq * 2048 >> 4));
  wg_commit();
""",
    _DD63,
    r"""#pragma unroll
      for (int j = 0; j < 32; ++j) {   // lanes >= nb hold n = -1: never ranked above a real request
        const int nj = __shfl_sync(0xffffffffu, n, j);
        rank += (nj > n) || (nj == n && j < ln);
      }
      const int sl = ln < nb ? S0 + (rank < extra ? 1 : 0) : 0;
      int inc = sl;
#pragma unroll
      for (int d = 1; d < 32; d <<= 1) {
        const int v = __shfl_up_sync(0xffffffffu, inc, d);
        if (ln >= d) inc += v;
      }
      const int off = inc - sl;
      const int cta = (int)blockIdx.x;
      const unsigned m = __ballot_sync(0xffffffffu, ln < nb && cta >= off && cta < inc);
      const int bb = __ffs(m) - 1;
      r = make_int3(bb, cta - __shfl_sync(0xffffffffu, off, bb), __shfl_sync(0xffffffffu, sl, bb));
    }
  }
  return r;
}

template <bool SLABS> DEVI void partial_write(float* p, float value) {
  if constexpr (SLABS) *p = value; else atomicAdd(p, value);
}
template <bool SLABS> DEVI void partial_write(float2* p, float2 value) {
  if constexpr (SLABS) *p = value; else atomicAdd(p, value);
}
template <int L, int NSTAGE, int VM, bool SLABS, bool SLIDE = false, int XP = 0>
__global__ void __launch_bounds__((SLIDE && L == 8 && VM == 23) ? 128 : 256, 2) attn_fused(AttnParams p) {
  asm volatile("griddepcontrol.wait;" ::: "memory");  // claude-queue: PDL secondary must wait first
  constexpr int NH = (SLIDE && L == 8 && VM == 23) ? 1 : 2;
  constexpr int NTHR = NH == 1 ? 128 : 256;
  constexpr int NEW_THR = NH * 8 * L;
  // warp w: local kv head hh = w & 1, rest = w >> 1.  decode: key slice = rest (16 keys of each 64-key tile);
  // verify: m-tile = rest (16 rows = tokens 2*rest, 2*rest+1 x 8 q heads), all 64 keys.
  constexpr int KS = (L == 1) ? 4 : 1;          // key slices across warps
  constexpr int KW = BN / KS;                   // keys per warp per tile (16 or 64)
  constexpr int NTL = KW / 8;                   // S n-tiles per warp
  constexpr int HROWS = (L == 1) ? 16 : L * 8;  // rows per head in the q tile (decode padded to 16)
  constexpr int QIT = (NH * HROWS * 8 + NTHR - 1) / NTHR;
  constexpr int NEWROWS = (L == 1) ? 16 : (VM == 0 ? 64 : 16);   // key rows of the new-token tile that warps read
  constexpr int QD = 4;                         // page-index lookahead past the ring (tiles)

  extern __shared__ __align__(1024) unsigned char smem_raw[];
  // VM 3 (wgmma): 1024-aligned base; K rows are 128 B with the 128B swizzle (chunk ^ row&7), no pad.
  constexpr int KR = (VM >= 3) ? 128 : KROW;                    // smem bytes per K / V row
  constexpr int STG = BN * KR * 2;                              // ring stage: K rows then V rows
  unsigned char* smem = smem_raw;
  if constexpr (VM >= 3 && !(SLIDE && NH == 1)) smem = smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u);
  unsigned char* ring = smem;                                  // NSTAGE * STG
  unsigned char* vh3 = ring + NSTAGE * STG;                    // VM 3: f16 V [2 heads][64 keys][128 B], 128B swizzle
  unsigned char* qs = ((XP & 256) != 0) ? vh3 : (VM >= 3) ? vh3 + ((VM == 4 || VM == 6 || VM == 12 || VM == 23) ? 2 : 1) * 2 * BN * 128 : smem + NSTAGE * STAGE;   // [2][HROWS][64] e4m3
  unsigned char* newst = ((XP & 256) != 0) ? vh3 + 2 * 2 * BN * 128 : qs + 2 * HROWS * 64;   // [2][NEWROWS][KR] e4m3 (K rows, V rows)
  // VM 4: page indices travel through an smem ring by 4-byte cp.async, IDXL tiles ahead of their K/V issue, so no
  // register ever waits on a page-table load inside the loop (the register queue's WAW stall cost a DRAM trip/tile)
  constexpr bool IDXS = (L != 1) ? (VM >= 4) : (VM == 1);
  constexpr int IDXD = 8, IDXL = NSTAGE;
  int* idxr = reinterpret_cast<int*>(newst + (SLIDE ? 3 : 2) * NEWROWS * KR);    // [IDXD][BN]
  __shared__ int s_last;
""",
    _DD64,
    r"""  const int hg = SLIDE ? 0 : blockIdx.z;
  const int h0 = SLIDE ? (NH == 1 ? (int)blockIdx.z : 0) : hg * 2;
  const int hq = 16, hkv = 2;
  const int qkv_w = (2 * hq + 2 * hkv) * HD;
  const int row_w = hkv * HD;
  const int page = 1 << 0;
  const bool last_split = (s == bal_.z - 1);
  if constexpr ((XP & 16) != 0) {
    if (last_split && bal_.z < p.n_split) {   // this batch's empty slot n_split - 1 (= S0): zero (merge sums all)
      for (int i = tid; i < L * 16 * 16; i += NTHR) {
        const size_t slot = (size_t)(b * L * 16 + (i >> 4)) * p.n_split + (p.n_split - 1);
        reinterpret_cast<float4*>(p.ws + slot * HD)[i & 15] = make_float4(0.f, 0.f, 0.f, 0.f);
        if ((i & 15) == 0) p.wsl[slot] = 0.f;
      }
    }
  }

  // ---- 1. loads that need nothing: seq, raw queries, raw new k/v
  // claude_attn_slide2 STAGE (sliding): every thread copies its own query chunks into ring stage NSTAGE-1 (unused
  // until the loop) at kernel entry; the 8 RoPE rows (cos | sin) go to vh3 + 16 KB once seq is known. Both land with
  // the page indices (one cp.async.wait_all), so q prep no longer waits on its own DRAM trip (nvcc sank those __ldg).
  const unsigned stq = smem_u32(vh3), stkv = smem_u32(vh3 + 20480), stcs = smem_u32(vh3 + 16384);
  const bool own_new = last_split && tid < NEW_THR;
  const int nrow = (SLIDE ? (tid & (NEW_THR - 1)) : tid) >> 3, nj = NH == 1 ? nrow : (nrow >> 1), nhh = NH == 1 ? 0 : (nrow & 1), npp = tid & 7;
  int seq_raw;
  if constexpr (SLIDE && NH == 1) {
    const unsigned stq_w = stq + tid * 16;
    const unsigned short* qkv_r0 = p.qkv + (size_t)(unsigned)((b * L + 2 * warp) * qkv_w + h0 * 512 + lane * 8);
    const unsigned short* qkv_r1 = qkv_r0 + qkv_w;
    cp16x<XP>(stq_w,        qkv_r0,       true);
    cp16x<XP>(stq_w + 2048, qkv_r0 + 256, true);
    cp16x<XP>(stq_w + 4096, qkv_r1,       true);
    cp16x<XP>(stq_w + 6144, qkv_r1 + 256, true);
    if (last_split) {
      cp16x<XP>(stkv + tid * 16, p.qkv + (size_t)(unsigned)((b * L + nj) * qkv_w + 1024 + (tid & 64) * 2 + h0 * 64 + npp * 8), true);
    }
    if (tid == 0) { cp_async4(stcs + 2048, p.ksc, true); cp_async4(stcs + 2052, p.vsc, true); }
    if (last_split && tid < 4) cp_async16(stcs + 2064 + tid * 16, p.loc + (size_t)(unsigned)(b * L + tid * 2), true);
    asm volatile("ld.global.nc.b32 %0, [%1];\n" : "=r"(seq_raw) : "l"(p.seq + b) : "memory");
  } else if constexpr (SLIDE) {
    seq_raw = __ldg(p.seq + b);
#pragma unroll
    for (int i = 0; i < QIT; ++i) {
      const int it = tid + i * NTHR;
      const int prow = it >> 3, pp = it & 7;
      const int hh = prow / HROWS, r = prow % HROWS;
      const int j = r >> 3, gq = r & 7;
      if (it < NH * HROWS * 8)
        cp16x<XP>(stq + it * 16, p.qkv + (size_t)(b * L + (r < L * 8 ? j : 0)) * qkv_w + ((h0 + hh) * 8 + gq) * HD + pp * 8, r < L * 8);
    }
    if (last_split) {
      const size_t base = (size_t)(b * L + nj) * qkv_w;
      const int h_off = (tid < NEW_THR) ? (hq + h0 + nhh) : (hq + hkv + h0 + nhh);
      cp16x<XP>(stkv + tid * 16, p.qkv + base + h_off * HD + npp * 8, true);
    }
    if (tid == 0) { cp_async4(stcs + 2048, p.ksc, true); cp_async4(stcs + 2052, p.vsc, true); }
    if (last_split && tid < 4) cp_async16(stcs + 2064 + tid * 16, p.loc + b * L + tid * 2, true);
  } else {
    seq_raw = __ldg(p.seq + b);
  }
  const int seq = __shfl_sync(0xffffffffu, seq_raw, 0);
  uint4 qraw[QIT];
#pragma unroll
  for (int i = 0; i < QIT; ++i) {
    const int it = tid + i * NTHR;
    const int prow = it >> 3, pp = it & 7;
    const int hh = prow / HROWS, r = prow % HROWS;
    const int j = r >> 3, gq = r & 7;
    qraw[i] = make_uint4(0u, 0u, 0u, 0u);
    if (!SLIDE && it < NH * HROWS * 8 && r < L * 8)
      qraw[i] = __ldg(reinterpret_cast<const uint4*>(p.qkv + (size_t)(b * L + j) * qkv_w + ((h0 + hh) * 8 + gq) * HD + pp * 8));
  }
  uint4 kraw = make_uint4(0u, 0u, 0u, 0u), vraw = kraw;
  if (!SLIDE && own_new) {
    const size_t base = (size_t)(b * L + nj) * qkv_w;
    kraw = __ldg(reinterpret_cast<const uint4*>(p.qkv + base + (hq + h0 + nhh) * HD + npp * 8));
    vraw = __ldg(reinterpret_cast<const uint4*>(p.qkv + base + (hq + hkv + h0 + nhh) * HD + npp * 8));
  }
  long long rowc_pre = (!SLIDE && own_new) ? __ldg(p.loc + b * L + nj) : 0ll;
  float ksc, vsc;
  if constexpr (SLIDE) {   // STAGE: already issued before seq load
  } else {
    ksc = __ldg(p.ksc);
    vsc = __ldg(p.vsc);
  }
  const int warp_u = __shfl_sync(0xffffffffu, warp, 0);
  const bool is_new_k = (NH == 1) ? (warp_u < 2) : (tid < NEW_THR);
  const int* ptb = p.pt + (size_t)((unsigned)b * (unsigned)p.pt_stride);

  // ---- 2. this CTA's past keys and the first page indices
  const int lo_all = SLIDE ? max(seq - 2048, 0) : 0;
  const int n_past = SLIDE ? min(seq, 2048) : (seq - lo_all);
  const int per = SLIDE ? (int)(__umulhi((unsigned)(n_past + bal_.z * BN - 1), (unsigned)p.window) * BN)
                        : ((n_past + bal_.z - 1) / bal_.z + BN - 1) / BN * BN;
  const int lo = lo_all + s * per;
  const int hi = min(lo + per, seq);
  const int n_cta = hi - lo;
  const int lo_wlo = lo - (seq - 2047);
  const int rem_c_cta = ((n_cta - 1) & 63) + 1 - c * 2;
  const int nt_past = n_cta > 0 ? (int)((unsigned)(n_cta + BN - 1) >> 6) : 0;
""",
    _DD65,
    r"""  if constexpr (SLIDE) {   // STAGE: rows seq + j (j < 8), NH==1: [cos 64 x 16 B | sin 64 x 16 B]
    if constexpr (NH == 1) {
      const int pos = min(seq + nj, p.tmax - 1);
      cp_async16(stcs + tid * 16, reinterpret_cast<const float4*>(is_new_k ? p.cos_t : p.sin_t) + (size_t)(unsigned)(pos * 8 + npp), true);
    } else if (tid < 16 * L) {
      const int row = tid >> 4, ch = tid & 15;
      const int pos = min(seq + row, p.tmax - 1);
      cp_async16(stcs + tid * 16, (ch < 8 ? p.cos_t : p.sin_t) + (size_t)(unsigned)(pos * 32 + (ch & 7) * 4), true);
    }
  }
  // ---- 3. start the ring (all threads: 4 x 16 B per tile)
  auto issue = [&](int t, int ra, int rb) {
    if (t < nt_past) {
      const unsigned dk0 = smem_u32(ring + (t % NSTAGE) * STG);
      const unsigned dv = dk0 + BN * KR + part * 16;
      const size_t off = (size_t)h0 * HD + part * 16;
      const size_t oa = (size_t)(ra >= 0 ? ra : 0) * row_w + off;
      const size_t ob = (size_t)(rb >= 0 ? rb : 0) * row_w + off;
      const int ch0 = (VM >= 3) ? (part ^ (kl & 7)) : part;    // (kl + 32) & 7 == kl & 7
      cp_async16(dk0 + kl * KR + ch0 * 16, p.kc + oa, ra >= 0);
      cp_async16(dk0 + (kl + 32) * KR + ch0 * 16, p.kc + ob, rb >= 0);
      cp_async16(dv + kl * KR, p.vc + oa, ra >= 0);
      cp_async16(dv + (kl + 32) * KR, p.vc + ob, rb >= 0);
    }
    cp_commit();
  };
  // VM 6: warpgroup wg loads only its kv head's 64-byte half of every K/V row (thread i: rows i>>2 and +32,
  // 16-byte chunk 4 wg + (i & 3)), keeps its own page-index ring, converts the V bytes it copied itself.
  const int i6 = (NH == 1) ? tid : (tid & 127), wg6 = NH == 1 ? 0 : __shfl_sync(0xffffffffu, tid >> 7, 0);
  const int r6 = i6 >> 2, part6 = 4 * wg6 + (i6 & 3);
  int* idx6 = idxr + wg6 * IDXD * BN;
  unsigned idx6_i6_base = smem_u32(ring + i6 * 4);
  unsigned idx6_r6_base = smem_u32(ring + r6 * 4);
  const int r6_p6 = r6 * 8 + part6;
  unsigned kdst_base = smem_u32(ring + ((r6_p6 ^ (r6 & 7)) << 4));
  unsigned vdst_base = smem_u32(ring + BN * 128 + (r6_p6 << 4));
  const size_t kv6_off = (size_t)(unsigned)(h0 * HD + part6 * 16);
  const unsigned char* kc6_base = p.kc + kv6_off;
  const unsigned char* vc6_base = p.vc + kv6_off;
  if constexpr (SLIDE) {
    asm("" : "+r"(idx6_i6_base), "+r"(idx6_r6_base), "+r"(kdst_base), "+r"(vdst_base), "+l"(kc6_base), "+l"(vc6_base));
  }
  const int* ptb_lo = SLIDE ? (p.pt + (size_t)((unsigned)b * (unsigned)p.pt_stride + (unsigned)(lo + i6))) : (ptb + (size_t)(unsigned)(lo + i6));
  int rem_i6 = n_cta - i6;
  int rem_r6 = n_cta - r6;
  if constexpr (SLIDE && NH == 1) {
    asm("" : "+l"(ptb_lo), "+r"(rem_i6), "+r"(rem_r6));
  }
  auto idx6_issue = [&](int t) {
    if constexpr (SLIDE && NH == 1) {
      const bool v = rem_i6 > t * BN;
      cp_async4(idx6_i6_base + 96256u + ((t & (IDXD - 1)) << 8), ptb_lo + t * BN, v);
    } else if (i6 < BN) {
      const int pos = lo + t * BN + i6;
      const bool v = (t < nt_past) && (pos < hi);
      if constexpr (SLIDE) {
        cp_async4(idx6_i6_base + ((t & (IDXD - 1)) << 8), ptb + (v ? pos : 0), v);
      } else {
        cp_async4(smem_u32(idx6 + (t % IDXD) * BN + i6), ptb + (v ? (pos >> 0) : 0), v);
      }
    }
  };
  auto issue6_slide = [&](int t, unsigned stg_off, bool const_t = true) {
    if (t < nt_past) {
      unsigned row0, row1;
      asm volatile("ld.shared.b32 %0, [%2+96256];\n\tld.shared.b32 %1, [%2+96384];\n"
                   : "=r"(row0), "=r"(row1) : "r"(idx6_r6_base + ((t & (IDXD - 1)) << 8)));
      bool v0, v1;
      if (const_t) {
        v0 = rem_r6 > t * BN;
        v1 = rem_r6 > t * BN + 32;
      } else {
        int rem = rem_r6 - t * BN;
        asm("" : "+r"(rem));
        v0 = rem > 0;
        v1 = rem > 32;
      }
      const unsigned kdst = kdst_base + stg_off;
      const unsigned vdst = vdst_base + stg_off;
      cp16x<XP>(kdst, kc6_base + (size_t)row0 * row_w, v0);
      cp16x<XP>(vdst, vc6_base + (size_t)row0 * row_w, v0);
      cp16x<XP>(kdst + 0x1000, kc6_base + (size_t)row1 * row_w, v1);
      cp16x<XP>(vdst + 0x1000, vc6_base + (size_t)row1 * row_w, v1);
    }
  };
  auto issue6 = [&](int t) {
    if (t < nt_past) {
      const unsigned dk0 = smem_u32(ring + (t % NSTAGE) * STG);
      if constexpr ((XP & 32) != 0) {   // whole 128 B rows 32 wg6 + (i6 >> 3) and +16, 16 B chunk i6 & 7
        if constexpr ((XP & 4096) != 0) {   // warp 0 of the warpgroup issues all 32 rows: 16 copies per lane
          if ((i6 >> 5) == 0) {
            const int ch = i6 & 7, r0w = 32 * wg6 + ((i6 & 31) >> 3);
            const int* idx_t = idx6 + (t % IDXD) * BN;
            const size_t offw = (size_t)h0 * HD + ch * 16;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
              const int ra = r0w + 4 * j;
              const int rowa = idx_t[ra];
              const bool va = lo + t * BN + ra < hi;
              cp16x<XP>(dk0 + ra * 128 + ((ch ^ (ra & 7)) << 4), p.kc + (size_t)(va ? rowa : 0) * row_w + offw, va);
              cp16x<XP>(dk0 + BN * 128 + ra * 128 + (ch << 4), p.vc + (size_t)(va ? rowa : 0) * row_w + offw, va);
            }
          }
        } else {
        const int ch = i6 & 7, ra = 32 * wg6 + (i6 >> 3), rb = ra + 16;
        const int* idx_t = idx6 + (t % IDXD) * BN;
""",
    _DD66,
    r"""        }
      } else {
      const size_t off = (size_t)h0 * HD + part6 * 16;
      const int* idx_t = idx6 + (t % IDXD) * BN + r6;
      int row0, row1;
      asm volatile("ld.shared.b32 %0, [%2];\n\tld.shared.b32 %1, [%2+128];\n"
                   : "=r"(row0), "=r"(row1) : "r"(smem_u32(idx_t)));
      const int pos0 = lo + t * BN + r6;
      const bool v0 = pos0 < hi;
      const bool v1 = (pos0 + 32) < hi;
      const int r_0 = (XP & 2) ? ((v0 ? row0 : 0) & 1023) : (v0 ? row0 * page + (pos0 & (page - 1)) : 0);
      const int r_1 = (XP & 2) ? ((v1 ? row1 : 0) & 1023) : (v1 ? row1 * page + ((pos0 + 32) & (page - 1)) : 0);
      const unsigned kdst = dk0 + r6 * 128 + ((part6 ^ (r6 & 7)) << 4);
      const unsigned vdst = dk0 + BN * 128 + r6 * 128 + ((VM == 11 ? (part6 ^ swzv(r6)) : part6) << 4);
      cp16x<XP>(kdst, p.kc + (size_t)r_0 * row_w + off, v0);
      cp16x<XP>(vdst, p.vc + (size_t)r_0 * row_w + off, v0);
      cp16x<XP>(kdst + 0x1000, p.kc + (size_t)r_1 * row_w + off, v1);
      cp16x<XP>(vdst + 0x1000, p.vc + (size_t)r_1 * row_w + off, v1);
      }
    }
  };
  if constexpr (VM == 6 || VM == 11 || VM == 12 || VM == 23) {
    if constexpr ((XP & 128) != 0) {
      if (tid == 0) {
        for (int i = 0; i < NSTAGE; ++i) { mbar_init(smem_u32(&wbar_[i]), ((XP & 4096) != 0) ? 64 : NTHR); mbar_init(smem_u32(&wbar_[NSTAGE + i]), NTHR / 32); }
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
      }
      __syncthreads();
    }
    if constexpr (SLIDE) {
      if ((NH == 1) ? is_new_k : (i6 < BN)) {
#pragma unroll
        for (int t = 0; t < 4; ++t) idx6_issue(t);
        if (nt_past > 4) {
#pragma unroll
          for (int t = 4; t < IDXD; ++t) idx6_issue(t);
        }
      }
    } else {
      for (int t = 0; t < (NSTAGE - 1 + IDXL); ++t) idx6_issue(t);
    }
    cp_commit();
    cp_async_wait_all();
    if constexpr (SLIDE) __syncthreads(); else wg_bar(1 + wg6);
#pragma unroll
    for (int t = 0; t < (((XP & 8192) != 0) ? 2 : NSTAGE - 1); ++t) {
      if constexpr (SLIDE) issue6_slide(t, t * STG);
      else issue6(t);
      if constexpr ((XP & 128) != 0 && (XP & 2048) == 0) { if (t < nt_past && ((XP & 4096) == 0 || (i6 >> 5) == 0)) cp_async_mbar_arrive(smem_u32(&wbar_[t % NSTAGE])); }
      cp_commit();
    }
    if constexpr (SLIDE) {   // STAGE: staged queries, kraw/vraw, and RoPE rows -> registers (after K/V tiles 0..NSTAGE-2 are in flight!)
      if constexpr (NH == 1) {
        const int pp = lane & 7;
#pragma unroll
        for (int i = 0; i < QIT; ++i) {
          qraw[i] = *reinterpret_cast<const uint4*>(vh3 + tid * 16 + i * 2048);
        }
#pragma unroll
        for (int j2 = 0; j2 < 2; ++j2) {
          const int j = 2 * warp + j2;
          qcos[j2] = *reinterpret_cast<const float4*>(vh3 + 16384 + (j * 8 + pp) * 16);
          qsin[j2] = *reinterpret_cast<const float4*>(vh3 + 16384 + 1024 + (j * 8 + pp) * 16);
        }
      } else {
#pragma unroll
        for (int i = 0; i < QIT; ++i) {
          const int it = tid + i * NTHR;
          const int r = ((it >> 3) % HROWS), pp = it & 7;
          if (it < NH * HROWS * 8) qraw[i] = *reinterpret_cast<const uint4*>(vh3 + it * 16);
          qcos[i] = *reinterpret_cast<const float4*>(vh3 + 16384 + ((r >> 3) * 16 + pp) * 16);
          qsin[i] = *reinterpret_cast<const float4*>(vh3 + 16384 + ((r >> 3) * 16 + 8 + pp) * 16);
        }
      }
      ksc = *reinterpret_cast<const float*>(vh3 + 16384 + 2048);
      vsc = *reinterpret_cast<const float*>(vh3 + 16384 + 2052);
    }
  } else if constexpr (IDXS) {
    for (int t = 0; t < NSTAGE - 1 + IDXL; ++t) idx_issue(t);
    cp_commit();
    cp_async_wait_all();
    __syncthreads();
#pragma unroll
    for (int t = 0; t < NSTAGE - 1; ++t) issue(t, ridx(t, kl), ridx(t, kl + 32));
  } else {
#pragma unroll
    for (int t = 0; t < NSTAGE - 1; ++t) issue(t, r0[t], r1[t]);
  }
  if (!SLIDE && last_split) {   // zero the new-token tile (rows >= L must not hold NaN patterns)
    uint4* z4 = reinterpret_cast<uint4*>(newst);
    for (int i = tid; i < 2 * NEWROWS * KR / 16; i += NTHR) z4[i] = make_uint4(0u, 0u, 0u, 0u);
  }

  // ---- 4. queries: RMS-norm (+ RoPE), E4M3, into qs[hh][r][64]; rows r = j * 8 + gq
#pragma unroll
  for (int i = 0; i < QIT; ++i) {
    const int it = (SLIDE && NH == 1) ? (warp * 128 + i * 32 + lane) : (tid + i * NTHR);
    const int prow = it >> 3, pp = it & 7;
    const int hh = (SLIDE && NH == 1) ? 0 : (prow / HROWS), r = (SLIDE && NH == 1) ? prow : (prow % HROWS);
    float x[8];
    const unsigned w4[4] = {qraw[i].x, qraw[i].y, qraw[i].z, qraw[i].w};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      x[2 * k] = __uint_as_float(w4[k] << 16);
      x[2 * k + 1] = __uint_as_float(w4[k] & 0xffff0000u);
    }
    float ss = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) ss += x[k] * x[k];
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    float rn;
    if constexpr (SLIDE) asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(rn) : "f"(ss * (1.0f / HD) + 1e-5f));
    else rn = rsqrtf(ss * (1.0f / HD) + 1e-5f);
#pragma unroll
    for (int k = 0; k < 8; ++k) x[k] *= rn;
    if constexpr (SLIDE) {
      const int ci = (NH == 1) ? (i >> 1) : i;
      const float cv[4] = {qcos[ci].x, qcos[ci].y, qcos[ci].z, qcos[ci].w};
      const float sv[4] = {qsin[ci].x, qsin[ci].y, qsin[ci].z, qsin[ci].w};
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float e = x[2 * k], o = x[2 * k + 1];
        x[2 * k] = e * cv[k] - o * sv[k];
        x[2 * k + 1] = e * sv[k] + o * cv[k];
      }
    }
    const unsigned q01 = f2_to_e4m3x2(x[0], x[1]), q23 = f2_to_e4m3x2(x[2], x[3]);
    const unsigned q45 = f2_to_e4m3x2(x[4], x[5]), q67 = f2_to_e4m3x2(x[6], x[7]);
    if (NH == 1 || it < NH * HROWS * 8) {
      if constexpr (VM == 4) {   // [64 rows][128 B = head 0 | head 1], 128B swizzle (as K): A operand from smem
        const int ob = hh * HD + pp * 8;
        *reinterpret_cast<uint2*>(qs + r * 128 + ((((ob >> 4) ^ (r & 7)) << 4) | (ob & 15))) =
            make_uint2(q01 | (q23 << 16), q45 | (q67 << 16));
      } else if constexpr (SLIDE && NH == 1) {
        *reinterpret_cast<uint2*>(qs + warp * 512 + lane * 8 + (i & 1) * 256 + (i >> 1) * 2048) = make_uint2(q01 | (q23 << 16), q45 | (q67 << 16));
      } else {
        *reinterpret_cast<uint2*>(qs + (hh * HROWS + r) * 64 + pp * 8) = make_uint2(q01 | (q23 << 16), q45 | (q67 << 16));
      }
    }
  }

  // ---- 5. new keys/values (last split): norm (+ RoPE), FP8 as stored, to the cache and registers
  unsigned kn0 = 0, kn1 = 0, vn0 = 0, vn1 = 0;
  if constexpr (SLIDE) {
    if (last_split) {
      kraw = *reinterpret_cast<const uint4*>(vh3 + 20480 + tid * 16);
      rowc_pre = (long long)(*reinterpret_cast<const unsigned*>(vh3 + 16384 + 2064 + nj * 8));
      if (is_new_k) {
        kcos = *reinterpret_cast<const float4*>(vh3 + 16384 + (NH == 1 ? tid : (nj * 16 + npp)) * 16);
        ksin = *reinterpret_cast<const float4*>(vh3 + 16384 + (NH == 1 ? (tid + 64) : (nj * 16 + 8 + npp)) * 16);
      }
      float x[8];
      const unsigned w4[4] = {kraw.x, kraw.y, kraw.z, kraw.w};
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        x[2 * k] = __uint_as_float(w4[k] << 16);
        x[2 * k + 1] = __uint_as_float(w4[k] & 0xffff0000u);
      }
            if (is_new_k) {
        float ss = 0.f;
#pragma unroll
        for (int k = 0; k < 8; ++k) ss += x[k] * x[k];
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
        ss += __shfl_xor_sync(0xffffffffu, ss, 2);
        ss += __shfl_xor_sync(0xffffffffu, ss, 4);
        float rn;
        asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(rn) : "f"(ss * (1.0f / HD) + 1e-5f));
#pragma unroll
        for (int k = 0; k < 8; ++k) x[k] *= rn;
        const float cv[4] = {kcos.x, kcos.y, kcos.z, kcos.w};
        const float sv[4] = {ksin.x, ksin.y, ksin.z, ksin.w};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const float e = x[2 * k], o = x[2 * k + 1];
          x[2 * k] = e * cv[k] - o * sv[k];
          x[2 * k + 1] = e * sv[k] + o * cv[k];
        }
      }
      const float sc = is_new_k ? ksc : vsc;
      float inv_sc;
      asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(inv_sc) : "f"(sc));
      inv_sc = fmaf(inv_sc, fmaf(-sc, inv_sc, 1.0f), inv_sc);
#pragma unroll
      for (int k = 0; k < 8; ++k) x[k] *= inv_sc;
      kn0 = f2_to_e4m3x2(x[0], x[1]) | ((unsigned)f2_to_e4m3x2(x[2], x[3]) << 16);
      kn1 = f2_to_e4m3x2(x[4], x[5]) | ((unsigned)f2_to_e4m3x2(x[6], x[7]) << 16);
      const size_t off = (size_t)((unsigned)rowc_pre * (unsigned)row_w + (unsigned)((h0 + nhh) * HD + npp * 8));
      *reinterpret_cast<uint2*>((is_new_k ? p.kc : p.vc) + off) = make_uint2(kn0, kn1);
      if (is_new_k) {
        const unsigned kdst_new = smem_u32(newst + (NH == 1 ? (((nj * 18) ^ npp) << 3) : (nj * KR + (((((nhh * HD + npp * 8) >> 4) ^ (nj & 7)) << 4) | ((nhh * HD + npp * 8) & 15)))));
        asm volatile("st.shared.v2.b32 [%0], {%1,%2};\n\t"
                     "st.shared.v2.b32 [%0+1024], {0,0};\n"
                     :: "r"(kdst_new), "r"(kn0), "r"(kn1) : "memory");
      } else {
        uint4 hv;
        cvt_v4(kn0, hv.x, hv.y);
        cvt_v4(kn1, hv.z, hv.w);
        const unsigned vdst = smem_u32(newst + NEWROWS * KR + (NH == 1 ? (((tid & 63) ^ nj) << 4) : (nhh * (NEWROWS * 128) + nj * 128 + ((npp ^ (nj & 7)) << 4))));
        asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};\n\t"
                     "st.shared.v4.b32 [%0+1024], {0,0,0,0};\n"
                     :: "r"(vdst), "r"(hv.x), "r"(hv.y), "r"(hv.z), "r"(hv.w) : "memory");
      }
    }
    if constexpr (NH != 1) __syncthreads();
  } else {
    if (last_split && warp < (16 * L + 31) / 32 && !(0)) {
      float x[8], v[8];
      const unsigned w4[4] = {kraw.x, kraw.y, kraw.z, kraw.w};
      const unsigned v4[4] = {vraw.x, vraw.y, vraw.z, vraw.w};
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        x[2 * k] = __uint_as_float(w4[k] << 16);
        x[2 * k + 1] = __uint_as_float(w4[k] & 0xffff0000u);
        v[2 * k] = __uint_as_float(v4[k] << 16);
        v[2 * k + 1] = __uint_as_float(v4[k] & 0xffff0000u);
      }
      float ss = 0.f;
#pragma unroll
      for (int k = 0; k < 8; ++k) ss += x[k] * x[k];
      ss += __shfl_xor_sync(0xffffffffu, ss, 1);
      ss += __shfl_xor_sync(0xffffffffu, ss, 2);
      ss += __shfl_xor_sync(0xffffffffu, ss, 4);
      const float rn = rsqrtf(ss * (1.0f / HD) + 1e-5f);
#pragma unroll
      for (int k = 0; k < 8; ++k) x[k] *= rn;
      float inv_ksc, inv_vsc;
      asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(inv_ksc) : "f"(ksc));
      asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(inv_vsc) : "f"(vsc));
      inv_ksc = fmaf(inv_ksc, fmaf(-ksc, inv_ksc, 1.0f), inv_ksc);
      inv_vsc = fmaf(inv_vsc, fmaf(-vsc, inv_vsc, 1.0f), inv_vsc);
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        x[k] *= inv_ksc;
        v[k] *= inv_vsc;
      }
      kn0 = f2_to_e4m3x2(x[0], x[1]) | ((unsigned)f2_to_e4m3x2(x[2], x[3]) << 16);
      kn1 = f2_to_e4m3x2(x[4], x[5]) | ((unsigned)f2_to_e4m3x2(x[6], x[7]) << 16);
      vn0 = f2_to_e4m3x2(v[0], v[1]) | ((unsigned)f2_to_e4m3x2(v[2], v[3]) << 16);
      vn1 = f2_to_e4m3x2(v[4], v[5]) | ((unsigned)f2_to_e4m3x2(v[6], v[7]) << 16);
      if (own_new) {
        const long long rowc = rowc_pre;
        const size_t off = (size_t)rowc * row_w + (h0 + nhh) * HD + npp * 8;
        *reinterpret_cast<uint2*>(p.kc + off) = make_uint2(kn0, kn1);
        *reinterpret_cast<uint2*>(p.vc + off) = make_uint2(vn0, vn1);
      }
    }
    if constexpr (VM == 4) fence_async_smem();
    __syncthreads();
    if (own_new) {
      const int ob = nhh * HD + npp * 8;
      const int kob = (VM >= 3) ? ((((ob >> 4) ^ (nj & 7)) << 4) | (ob & 15)) : ob;
      *reinterpret_cast<uint2*>(newst + nj * KR + kob) = make_uint2(kn0, kn1);
      *reinterpret_cast<uint2*>(newst + (NEWROWS + nj) * KR + (VM == 11 ? ((((ob >> 4) ^ swzv(nj)) << 4) | (ob & 15)) : ob)) = make_uint2(vn0, vn1);
    }
  }
  // claude-attn-fix (10-23): one more CTA barrier, last split only (CTA-uniform). own_new = warpgroup 0 stores
  // both heads' new-token rows just above; the VM 6/11/12/23 loops sync only their own warpgroup and convert V
  // before their first barrier, so without this the rows had no barrier between store and load (racecheck
  // attn_fused<8,2,6> +0x4a40 STS.64 / +0x50d0 LDS.128; synccheck: verify 1 full rel L2 0.14 > bound 0.10).
  // wgmma (async proxy) reads of the K rows: every thread runs fence.proxy.async after this barrier and before
  // each wgmma (loop), which completes store -> barrier -> fence -> wgmma.
  if constexpr (KR == 128 && !SLIDE) {
""",
    _DD6,
    _DD67,
    r"""    const int wg = NH == 1 ? 0 : __shfl_sync(0xffffffffu, warp >> 2, 0);
    const int w4 = warp & 3;
    unsigned qa[2][4];                 // e4m3 A fragments, natural dim order (K is read by wgmma unpermuted)
    if constexpr (VM != 4) {
      if constexpr (SLIDE && NH == 1) {
        __syncwarp();   // c5-stack-attn: order other lanes' qs stores before the qa ld.shared (codex-attn-51 audit)
        const unsigned qbase0 = smem_u32(ring + r6 * 64 + c * 4);
        asm volatile("ld.shared.b32 %0, [%4+81920];\n\tld.shared.b32 %1, [%4+83968];\n\t"
                     "ld.shared.b32 %2, [%4+81936];\n\tld.shared.b32 %3, [%4+83984];\n"
                     : "=r"(qa[0][0]), "=r"(qa[0][1]), "=r"(qa[0][2]), "=r"(qa[0][3])
                     : "r"(qbase0));
        asm volatile("ld.shared.b32 %0, [%4+81952];\n\tld.shared.b32 %1, [%4+84000];\n\t"
                     "ld.shared.b32 %2, [%4+81968];\n\tld.shared.b32 %3, [%4+84016];\n"
                     : "=r"(qa[1][0]), "=r"(qa[1][1]), "=r"(qa[1][2]), "=r"(qa[1][3])
                     : "r"(qbase0));
      } else {
#pragma unroll
        for (int k2 = 0; k2 < 2; ++k2) {
          const unsigned base = smem_u32(qs + (wg * HROWS + w4 * 16) * 64 + k2 * 32 + c * 4);
          qa[k2][0] = lds32(base + g * 64);
          qa[k2][1] = lds32(base + (g + 8) * 64);
          qa[k2][2] = lds32(base + g * 64 + 16);
          qa[k2][3] = lds32(base + (g + 8) * 64 + 16);
        }
      }
    }
    if constexpr ((XP & 256) != 0) __syncthreads();   // qs (aliased into vh3) is read; conv(0) may overwrite it
    const unsigned long long qdesc0 = wg_desc(smem_u32(qs) + wg * HD);   // VM 4: Q rows as K rows
    const int jr0 = 2 * w4, jr1 = 2 * w4 + 1;
    float o[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) o[i] = 0.f;
    float m0r = NEG_BIG, m1r = NEG_BIG, l0r = 0.f, l1r = 0.f;
    constexpr bool DB = (VM == 4);     // double-buffered f16 V; PV(t-1) issued with QK(t), 1 CTA barrier per tile
    unsigned pp[4][4];                 // VM 4: P of the previous tile (f16 A fragments), pk of its k16 chunks
    int pk = 0;
    unsigned long long vprev = 0;

""",
    _DD55,
    _DD68,
    r"""    if constexpr (VM == 23 && SLIDE) {
      unsigned vsrc_base = vdst_base;
      constexpr int VWG = (NH == 1) ? 1 : 0;
      unsigned vb0_base = smem_u32(ring + (((i6 * 2) ^ (r6 & 7)) << 4));
      unsigned vb1_base = vb0_base ^ 16u;
      asm("" : "+r"(vb0_base), "+r"(vb1_base));
      auto conv = [&](int tc, unsigned stg_off) {        // V(tc) fp8 -> this head's f16 buffer (tc & 1), own copies
        const unsigned v_off = (tc & 1) << 14;
        const unsigned vb0_u = vb0_base + v_off;
        const unsigned vb1_u = vb1_base + v_off;
        if (tc < nt_past) {
          const unsigned vsrc_u = vsrc_base + stg_off;
          uint4 w0, w1;
          asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%8];\n\t"
                       "ld.shared.v4.b32 {%4,%5,%6,%7}, [%8+4096];\n"
                       : "=r"(w0.x), "=r"(w0.y), "=r"(w0.z), "=r"(w0.w),
                         "=r"(w1.x), "=r"(w1.y), "=r"(w1.z), "=r"(w1.w)
                       : "r"(vsrc_u));
          uint4 h0a, h1a, h0b, h1b;
          cvt_v4(w0.x, h0a.x, h0a.y);
          cvt_v4(w0.y, h0a.z, h0a.w);
          cvt_v4(w0.z, h1a.x, h1a.y);
          cvt_v4(w0.w, h1a.z, h1a.w);
          cvt_v4(w1.x, h0b.x, h0b.y);
          cvt_v4(w1.y, h0b.z, h0b.w);
          cvt_v4(w1.z, h1b.x, h1b.y);
          cvt_v4(w1.w, h1b.z, h1b.w);
          asm volatile("st.shared.v4.b32 [%0], {%2,%3,%4,%5};\n\t"
                       "st.shared.v4.b32 [%1], {%6,%7,%8,%9};\n\t"
                       "st.shared.v4.b32 [%0+4096], {%10,%11,%12,%13};\n\t"
                       "st.shared.v4.b32 [%1+4096], {%14,%15,%16,%17};\n"
                       :: "r"(vb0_u), "r"(vb1_u),
                          "r"(h0a.x), "r"(h0a.y), "r"(h0a.z), "r"(h0a.w),
                          "r"(h1a.x), "r"(h1a.y), "r"(h1a.z), "r"(h1a.w),
                          "r"(h0b.x), "r"(h0b.y), "r"(h0b.z), "r"(h0b.w),
                          "r"(h1b.x), "r"(h1b.y), "r"(h1b.z), "r"(h1b.w)
                       : "memory");
        }
      };
      auto conv_new_only = [&](int tc) {
        const unsigned vb0_u = vb0_base + ((tc & 1) << 14);
        const unsigned vb1_u = vb0_u ^ 16u;
        if (r6 < 8) {
          uint4 w0;
          asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];\n"
                       : "=r"(w0.x), "=r"(w0.y), "=r"(w0.z), "=r"(w0.w)
                       : "r"(smem_u32(newst + NEWROWS * KR + r6 * KR + part6 * 16)));
          uint4 h0v, h1v;
          cvt_v4(w0.x, h0v.x, h0v.y);
          cvt_v4(w0.y, h0v.z, h0v.w);
          cvt_v4(w0.z, h1v.x, h1v.y);
          cvt_v4(w0.w, h1v.z, h1v.w);
          asm volatile("st.shared.v4.b32 [%0], {%2,%3,%4,%5};\n\t"
                       "st.shared.v4.b32 [%1], {%6,%7,%8,%9};\n"
                       :: "r"(vb0_u), "r"(vb1_u),
                          "r"(h0v.x), "r"(h0v.y), "r"(h0v.z), "r"(h0v.w),
                          "r"(h1v.x), "r"(h1v.y), "r"(h1v.z), "r"(h1v.w)
                       : "memory");
        } else if (r6 < NEWROWS) {
          asm volatile("st.shared.v4.b32 [%0], {0,0,0,0};\n\t"
                       "st.shared.v4.b32 [%1], {0,0,0,0};\n"
                       :: "r"(vb0_u), "r"(vb1_u) : "memory");
        }
      };
      auto conv_unchecked = [&](int tc, unsigned stg_off) {
        const unsigned v_off = (tc & 1) << 14;
        const unsigned vb0_u = vb0_base + v_off;
        const unsigned vb1_u = vb1_base + v_off;
        const unsigned vsrc_u = vsrc_base + stg_off;
        uint4 w0, w1;
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%8];\n\t"
                     "ld.shared.v4.b32 {%4,%5,%6,%7}, [%8+4096];\n"
                     : "=r"(w0.x), "=r"(w0.y), "=r"(w0.z), "=r"(w0.w),
                       "=r"(w1.x), "=r"(w1.y), "=r"(w1.z), "=r"(w1.w)
                     : "r"(vsrc_u));
        uint4 h0a, h1a, h0b, h1b;
        cvt_v4(w0.x, h0a.x, h0a.y);
        cvt_v4(w0.y, h0a.z, h0a.w);
        cvt_v4(w0.z, h1a.x, h1a.y);
        cvt_v4(w0.w, h1a.z, h1a.w);
        cvt_v4(w1.x, h0b.x, h0b.y);
        cvt_v4(w1.y, h0b.z, h0b.w);
        cvt_v4(w1.z, h1b.x, h1b.y);
        cvt_v4(w1.w, h1b.z, h1b.w);
        asm volatile("st.shared.v4.b32 [%0+57344], {%2,%3,%4,%5};\n\t"
                     "st.shared.v4.b32 [%1+57344], {%6,%7,%8,%9};\n\t"
                     "st.shared.v4.b32 [%0+61440], {%10,%11,%12,%13};\n\t"
                     "st.shared.v4.b32 [%1+61440], {%14,%15,%16,%17};\n"
                     :: "r"(vb0_u), "r"(vb1_u),
                        "r"(h0a.x), "r"(h0a.y), "r"(h0a.z), "r"(h0a.w),
                        "r"(h1a.x), "r"(h1a.y), "r"(h1a.z), "r"(h1a.w),
                        "r"(h0b.x), "r"(h0b.y), "r"(h0b.z), "r"(h0b.w),
                        "r"(h1b.x), "r"(h1b.y), "r"(h1b.z), "r"(h1b.w)
                     : "memory");
      };
      cp_wait<NSTAGE - 2>();                             // this thread's copies of tile 0
      if (0 < nt_past) conv_unchecked(0, 0);
      fence_async_smem();                                // K(0) (cp.async), V16(0), newst K and newv16 -> async proxy
      unsigned long long kdesc_base = wg_desc(smem_u32(ring) + wg * HD);
      unsigned long long vdesc_base = (NH == 1) ? (kdesc_base + 0x0e00ull) : wg_desc(smem_u32(vh3 + wg * BN * 128));
      asm("" : "+l"(kdesc_base), "+l"(vdesc_base));
      unsigned stg_cur = 0;
      unsigned v_off = 0x400u;
      if (nt_past > 0) {
        wg_bar(1 + wg);
        stg_cur = STG;
        const bool mask_hi0 = (n_cta < BN);
        auto nxt0 = [&]() {
          issue6_slide(NSTAGE - 1, (NSTAGE - 1) * STG);
          cp_commit();
          cp_wait<NSTAGE - 2>();
          if (1 < nt_past) conv_unchecked(1, STG);
        };
        wg_tile_first64_slide(kdesc_base, vdesc_base, qa, o, m0r, m1r, l0r, l1r, !mask_hi0, lo_wlo, rem_c_cta, 0, jr0, jr1, c, sl2, nxt0);
      }
      for (int t = 1; t < nt_past - 1; ++t) {
        const unsigned long long vdesc6 = vdesc_base + (unsigned long long)v_off;
        v_off ^= 0x400u;
        wg_bar(1 + wg);                                  // ... complete for the whole warpgroup; tile t-1 retired
        const unsigned stg_iss = (stg_cur == 0) ? (NSTAGE - 1) * STG : stg_cur - STG;
        const unsigned long long kdesc0 = kdesc_base + (unsigned long long)(stg_cur >> 4);
        stg_cur = (stg_cur == (NSTAGE - 1) * STG) ? 0 : stg_cur + STG;
        auto nxt = [&]() {   // claude_attn_slide2 QKFIRST: tile t+NSTAGE-1 copies issued under QK(t), t+1 < nt_past guaranteed!
          issue6_slide(t + NSTAGE - 1, stg_iss, false);
          cp_commit();
          cp_wait<NSTAGE - 2>(); conv_unchecked(t + 1, stg_cur); };
        wg_tile_sc2<64, SLIDE, false, false, true, true>(kdesc0, vdesc6, qa, o, m0r, m1r, l0r, l1r, true, false, 0, 0, 0, jr0, jr1, c, sl2, nxt);
      }
      if (nt_past > 1) {
        const unsigned long long vdesc6 = vdesc_base + (unsigned long long)v_off;
        wg_bar(1 + wg);
        const unsigned long long kdesc0 = kdesc_base + (unsigned long long)(stg_cur >> 4);
        const bool interior = ((n_cta & 63) == 0);
        wg_tile_sc2<64, SLIDE, false, false, true, false>(kdesc0, vdesc6, qa, o, m0r, m1r, l0r, l1r, interior, false, 0, rem_c_cta, 0, jr0, jr1, c, sl2, NoHook());
      }
      if (last_split) {
        if (nt_past == 0) wg_bar(1 + wg);
        const unsigned long long vdesc6 = (NH == 1) ? (kdesc_base + 0x1680ull) : wg_desc(smem_u32(newst + NEWROWS * KR + wg * NEWROWS * 128));
        const unsigned long long kdesc0 = (NH == 1) ? (kdesc_base + 0x1600ull) : wg_desc(smem_u32(newst) + wg * HD);
        wg_tile_new16_slide(kdesc0, vdesc6, qa, o, m0r, m1r, l0r, l1r, jr0, jr1, c, sl2, NoHook());
      }
      if constexpr (SLABS && !SLIDE) {
        if (p.dbg & 64) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
      }
    } else
""",
    _DD56,
    r"""          uint4 w0, w1;
          asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%8];\n\t"
                       "ld.shared.v4.b32 {%4,%5,%6,%7}, [%8+4096];\n"
                       : "=r"(w0.x), "=r"(w0.y), "=r"(w0.z), "=r"(w0.w),
                         "=r"(w1.x), "=r"(w1.y), "=r"(w1.z), "=r"(w1.w)
                       : "r"(smem_u32(vsrc)));
""",
    _DD57,
    "      if constexpr ((XP & 128) != 0 && (XP & 2048) == 0) { if (0 < nt_past) mbar_wait(smem_u32(&wbar_[0]), 0u); }\n      else cp_wait<NSTAGE - 2>();                        // this thread's copies of tile 0\n      conv(0);\n      fence_async_smem();                                // K(0) (cp.async) and V16(0) (st.shared) -> async proxy\n      for (int t = 0; t < n_tiles; ++t) {\n",
    _DD69,
    r"""        const unsigned char* kst = is_new ? newst : ring + (t % NSTAGE) * STG;
        const int pos0 = is_new ? seq : lo + t * BN;
        const unsigned long long kdesc0 = wg_desc(smem_u32(kst) + wg * HD);
        const bool interior = !is_new && (pos0 + BN <= hi) && (pos0 >= wlo + L - 1);
        auto nxt = [&]() {                         // tile t+1's copies, then its V conversion
          if constexpr ((XP & 128) != 0 && (XP & 2048) == 0) { if (t + 1 < nt_past) mbar_wait(smem_u32(&wbar_[(t + 1) % NSTAGE]), (unsigned)(((t + 1) / NSTAGE) & 1)); }
          else cp_wait<NSTAGE - 2>();
          conv(t + 1);
        };
        auto aqk = [&]() {                         // QK(t) retired: this warp is done with slot t % NSTAGE
          if constexpr ((XP & 128) != 0) { if (t < nt_past && lane == 0) mbar_arrive(smem_u32(&wbar_[NSTAGE + t % NSTAGE])); }
""",
    _DD70,
    '      if constexpr (SLABS && !SLIDE) {\n        if (p.dbg & 64) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");\n',
    _DD58,
    r"""        if (!(0)) fence_async_smem();             // cp.async K + converted V -> async proxy (wgmma)
        wg_bar(1 + wg);                                    // this head's K(t) and V(t) are complete
        issue6(t + NSTAGE - 1);                            // into tile t-1's slot halves (retired by this warpgroup)
        idx6_issue(t + NSTAGE - 1 + IDXL);
        cp_commit();
        if (0) continue;
        const int pos0 = is_new ? seq : lo + t * BN;
        const unsigned long long kdesc0 = wg_desc(smem_u32(kst) + wg * HD);
        const bool interior = !is_new && (pos0 + BN <= hi) && (pos0 >= wlo + L - 1);
""",
    _DD59,
    '      if (!(0)) fence_async_smem();   // cp.async K rows -> visible to the wgmma (async proxy)\n',
    _DD20,
    '      if (0) continue;\n',
    _DD21,
    r"""      if (!(0)) fence_async_smem();
      if constexpr (DB) {
        // VM 4: PV of the previous tile rides in the same wgmma batch as this tile's QK; one wait retires both;
        // the next tile's CTA barrier orders this tile's V conversion before its PV (no second barrier).
        float sc[32];
        wg_fence();
        if (is_new) {
          wg_qk16_ss_first(sc, qdesc0, kdesc0);
          wg_qk16_ss(sc, qdesc0 + 2, kdesc0 + 2, 1);
        } else {
          wg_qk64_ss_first(sc, qdesc0, kdesc0);
          wg_qk64_ss(sc, qdesc0 + 2, kdesc0 + 2, 1);
        }
        if (pk == 4) {
#pragma unroll
          for (int kq = 0; kq < 4; ++kq) wg_pv(o, pp[kq], vprev + (unsigned long long)(kq * 2048 >> 4));
        }
        wg_commit();
        wg_wait0();
        if (is_new)
          wg_soft<16>(sc, pp, o, m0r, m1r, l0r, l1r, false, true, pos0, hi, wlo, jr0, jr1, c, sl2);
        else
          wg_soft<64>(sc, pp, o, m0r, m1r, l0r, l1r, interior, false, pos0, hi, wlo, jr0, jr1, c, sl2);
        pk = is_new ? 1 : 4;
        vprev = vdesc0;
        continue;
      }
      if (is_new)
        wg_tile<16, true>(kdesc0, vdesc0, qa, o, m0r, m1r, l0r, l1r, false, true, pos0, hi, wlo, jr0, jr1, c, sl2);
      else
        wg_tile<64, true>(kdesc0, vdesc0, qa, o, m0r, m1r, l0r, l1r, interior, false, pos0, hi, wlo, jr0, jr1, c, sl2);
    }
    if constexpr (DB) {   // the last tile's PV (its V conversion is ordered by this barrier)
      __syncthreads();
      if (pk) {
        wg_fence();
        wg_pv(o, pp[0], vprev);
        if (pk == 4) {
#pragma unroll
          for (int kq = 1; kq < 4; ++kq) wg_pv(o, pp[kq], vprev + (unsigned long long)(kq * 2048 >> 4));
        }
        wg_commit();
        wg_wait0();
      }
    }
    cp_wait<0>(); // c5-stack-attn: complete every async copy before smem reuse (codex-attn-7 audit N13109)
""",
    _DD71,
    r"""    const unsigned wr0_u = (unsigned)(((b * L + jr0) * hq + (h0 + wg) * 8 + g) * p.n_split + s);
    const unsigned wr1_u = wr0_u + (unsigned)(hq * p.n_split);
    const size_t wr0 = (size_t)wr0_u;
    const size_t wr1 = (size_t)wr1_u;
    float* ws0_p = p.ws + (size_t)(wr0_u * (unsigned)HD + (unsigned)(2 * c));
    float* ws1_p = p.ws + (size_t)(wr1_u * (unsigned)HD + (unsigned)(2 * c));
#pragma unroll
    for (int nd = 0; nd < 8; ++nd) {
      partial_write<SLABS>(reinterpret_cast<float2*>(ws0_p + 8 * nd), make_float2(o[4 * nd] * f0, o[4 * nd + 1] * f0));
      partial_write<SLABS>(reinterpret_cast<float2*>(ws1_p + 8 * nd), make_float2(o[4 * nd + 2] * f1, o[4 * nd + 3] * f1));
    }
    if (c == 0) {
      float* wsl0_p = p.wsl + wr0;
      float* wsl1_p = p.wsl + wr1;
      partial_write<SLABS>(wsl0_p, rl0 ? LSE_NAN : l0 * e0);
      partial_write<SLABS>(wsl1_p, rl1 ? LSE_NAN : l1 * e1);
      if constexpr (SLABS) {
        if (rl0 || rl1) {
          const unsigned lse_n1 = SLIDE ? ((unsigned)p.n_split * gridDim.y * (unsigned)(L * hq)) : (unsigned)LSE_N1R7;
          if (rl0) { wsl0_p += lse_n1; *wsl0_p = m0r; wsl0_p[lse_n1] = l0; }
          if (rl1) { wsl1_p += lse_n1; *wsl1_p = m1r; wsl1_p[lse_n1] = l1; }
        }
""",
    _DD72,
    '  if (VM >= 3) return 1024 + NSTAGE * BN * 128 * 2 + ((VM == 4 || VM == 6 || VM == 12 || VM == 23) ? 2 : 1) * 2 * BN * 128 + (((XP & 256) != 0) ? 0 : 2 * L * 8 * 64) + 3 * 16 * 128\n',
    _DD73,
    r"""    cudaFuncSetAttribute(attn_fused<L, NS, VM, SLABS, SLIDE, XP>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    init = true;
  }

  cudaLaunchConfig_t cfg = {};
  if constexpr (SLIDE && L == 8 && VM == 23) grid.z = 2;
  cfg.gridDim = grid; cfg.blockDim = (SLIDE && L == 8 && VM == 23) ? 128 : NTHR; cfg.dynamicSmemBytes = smem; cfg.stream = st;
  cudaLaunchAttribute attr = {};
  if (prm.dbg & 64) {
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = &attr; cfg.numAttrs = 1;
  }
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, attn_fused<L, NS, VM, SLABS, SLIDE, XP>, prm));
}

void attn_run(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq,
              torch::Tensor loc, torch::Tensor ksc, torch::Tensor vsc, torch::Tensor cos_t, torch::Tensor sin_t,
              torch::Tensor out, torch::Tensor ws, torch::Tensor wsl, torch::Tensor cnt, int64_t L, int64_t n_split,
              int64_t hq, int64_t hkv, int64_t page_shift, int64_t window, int64_t rope, double scale_log2,
              int64_t nstage, int64_t dbg, int64_t vm) {
  AttnParams prm;
  prm.qkv = reinterpret_cast<const unsigned short*>(qkv.data_ptr());
  prm.kc = reinterpret_cast<unsigned char*>(kc.data_ptr());
  prm.vc = reinterpret_cast<unsigned char*>(vc.data_ptr());
  prm.pt = pt.data_ptr<int>();
  prm.seq = seq.data_ptr<int>();
  prm.loc = reinterpret_cast<const long long*>(loc.data_ptr<int64_t>());
  prm.ksc = ksc.data_ptr<float>();
  prm.vsc = vsc.data_ptr<float>();
  prm.cos_t = cos_t.data_ptr<float>();
  prm.sin_t = sin_t.data_ptr<float>();
  prm.out = reinterpret_cast<unsigned short*>(out.data_ptr());
  prm.ws = ws.data_ptr<float>();
  prm.wsl = wsl.data_ptr<float>();
  prm.cnt = reinterpret_cast<unsigned*>(cnt.data_ptr<int>());
  prm.pt_stride = (int)pt.stride(0);
  prm.n_split = (int)n_split;
  prm.hq = (int)hq;
  prm.hkv = (int)hkv;
  prm.page_shift = (int)page_shift;
  const unsigned u_div = 64u * (unsigned)n_split;
  prm.window = (window == 2048) ? (int)(((1ull << 32) + u_div - 1ull) / u_div) : (int)window;
  prm.rope = (int)rope;
  prm.tmax = (int)cos_t.size(0);
  prm.scale_log2 = (float)scale_log2;
  prm.dbg = (int)dbg;
""",
    _DD74,
    '    if (xp == 20) attn_launch_t<8, 3, 23, true, false, 20>(prm, grid, st);\n    else if (xp == 432) attn_launch_t<8, 4, 23, true, false, 432>(prm, grid, st);\n    else TORCH_CHECK(false, "lab xp (full)");\n  }\n}\n',
))
def _r7_run(data, nstage=3, split=None, br=8, pdl=False, vm=23):
    cfg = data['config']; qkv = data['qkv'].contiguous(); pt = data['page_table']
    b, l, hq, hkv, d, page = [cfg[k] for k in ('batch', 'q_len', 'num_q_heads', 'num_kv_heads', 'head_dim', 'page_size')]
    ns = split if split is not None else max(1, min(triton.cdiv(pt.shape[1] * page, 64), 264 // (b * (hkv // 2))))
    # claude-attn-ilp (cand_wd): verify sliding -> XP 4 (attn-735 L2::128B hint); verify full -> XP 432 for batch >= 32
    # (attn-744 decoupled whole-row loader, NSTAGE 4, + attn-739 balanced splits) else XP 20 (attn-739 + attn-735)
    xp = 4 if cfg['window'] else (432 if b >= 32 else 20)
    bal = 0
    if (xp & 16) and split is None and not cfg['window'] and hkv == 2 and b <= 32 and ns == 264 // b and 264 - ns * b > 0:
        bal = ((264 - ns * b) << 16) | (b << 24)
        ns += 1
    nrows = b * l * hq
    ct, st = _rope_table(cfg['rope_theta'] or 500000., 64, qkv.device)
    out = torch.empty((b, l, hq * d), device=qkv.device, dtype=torch.bfloat16)
    ws = torch.empty((ns, nrows, 64), device=qkv.device, dtype=torch.float32)
    wsl = torch.empty((3 * ns, nrows), device=qkv.device, dtype=torch.float32)
    _r7_build().attn_run(qkv, data['k_cache'], data['v_cache'], pt, data['seq_lens'], data['cache_loc'],
        data['k_scale'], data['v_scale'], ct, st, out, ws, wsl, pt, l, ns, hq, hkv, page.bit_length() - 1,
        cfg['window'], int(bool(cfg['rope_theta'])), cfg['sm_scale'] * LOG2E * cfg['qk_scale_factor'],
        nstage, 128 + (64 if pdl else 0) + bal, 1000 + xp)
    br_, nw_ = (16, 8) if (cfg['window'] and b >= 16) else (br, 4)  # pi-b10-1 slm16
    _merge[(triton.cdiv(nrows, br_),)](qkv, out, ws, wsl, NROWS=nrows, HQ=hq, HKV=hkv, L=l,
        SPLIT=ns, BS=triton.next_power_of_2(ns), BR=br_, EPS=RMS_EPS, PDL=pdl, launch_pdl=pdl, num_warps=nw_)
    return out

_r7_parent=kernel_fn
def kernel_fn(data):
    c=data['config']
    if (c['q_len']==8 and c['num_q_heads']==16 and c['num_kv_heads']==2 and c['head_dim']==64
        and c['page_size']==1):
        r=_v12_route(data)
        if r=='c' and not c['window'] and not c['rope_theta']:
            return _r7_run(data,pdl=True,vm=23)
        if (r=='b' and c['window']==2048 and c['rope_theta']
            and 32 <= 8 * max(1, 132 // c['batch'])   # c5-stack-attn: 8 preloaded index slots cover <= 32 past tiles (codex-attn-51)
            and all(data[k].numel() < 2**31 for k in ('qkv','page_table','k_cache','v_cache'))):   # c5-stack-attn: 32-bit offsets in the R7 single-WG kernel
            return _r7_run(data,split=max(1, 132 // c['batch']),pdl=True,vm=23)
    return _r7_parent(data)

if torch.cuda.is_available(): _PAR_BUILDS.append(_r7_build)


# Full-only measured donor; assigned sliding and B1 routes are preserved.

_cloud0039_src = ''.join((
    _DD60,
    r"""DEVI void cp_async4_uncond(unsigned dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(dst), "l"(src));
}
DEVI void cp_async16(unsigned dst, const void* src, bool valid) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(valid ? 16 : 0));
}
template <int XP> DEVI void cp16x(unsigned dst, const void* src, bool valid) {
  if constexpr ((XP & 36) != 0)
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(valid ? 16 : 0));
  else
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(valid ? 16 : 0));
}
template <int XP> DEVI void cp16x_uncond(unsigned dst, const void* src) {
  if constexpr ((XP & 36) != 0)
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(dst), "l"(src));
  else
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src));
}
template <int XP> DEVI void cp16x_uncond_stride(unsigned dst, const void* src) {
  if constexpr (XP == 432)
    asm volatile("cp.async.cg.shared.global.L2::128B [%0+2048], [%1], 16;\n" :: "r"(dst), "l"(src));
  else if constexpr ((XP & 36) != 0)
    asm volatile("cp.async.cg.shared.global.L2::128B [%0+4096], [%1], 16;\n" :: "r"(dst), "l"(src));
  else
    asm volatile("cp.async.cg.shared.global [%0+4096], [%1], 16;\n" :: "r"(dst), "l"(src));
}
DEVI void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> DEVI void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N)); }

DEVI float bf16_to_f(unsigned short v) { return __uint_as_float(((unsigned)v) << 16); }

DEVI unsigned short f2_to_e4m3x2(float lo, float hi) {
  unsigned short r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(r) : "f"(hi), "f"(lo));
  return r;
}
DEVI unsigned e4m3x2_to_f16x2(unsigned short v) {
  unsigned r;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(r) : "h"(v));
  return r;
}
DEVI unsigned f2_to_f16x2(float lo, float hi) {
  unsigned r;
  asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
DEVI unsigned f2_to_bf16x2(float lo, float hi) {
  unsigned r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
DEVI float fast_exp2(float x) {
  float r;
  asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x));
  return r;
}

DEVI void mma_e4m3(float* d, const unsigned* a, unsigned b0, unsigned b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
DEVI void mma_f16(float* d, const unsigned* a, unsigned b0, unsigned b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
DEVI void ldsm_x4_trans(unsigned* r, unsigned addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
DEVI unsigned prmt(unsigned a, unsigned sel) {
  unsigned r;
  asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(r) : "r"(a), "r"(0u), "r"(sel));
  return r;
}
DEVI void lds64(unsigned addr, unsigned& a, unsigned& b) {
  asm volatile("ld.shared.v2.b32 {%0, %1}, [%2];\n" : "=r"(a), "=r"(b) : "r"(addr));
}
DEVI unsigned movm_trans(unsigned a) {
  unsigned r;
  asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;\n" : "=r"(r) : "r"(a));
  return r;
}
DEVI unsigned lds32(unsigned addr) {
  unsigned v;
  asm volatile("ld.shared.b32 %0, [%1];\n" : "=r"(v) : "r"(addr));
  return v;
}

DEVI void mbar_init(unsigned addr, unsigned count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(addr), "r"(count));
}
DEVI void mbar_wait(unsigned addr, unsigned parity) {
  asm volatile(
      "{\n"
      ".reg .pred P1;\n"
      "LAB_WAIT:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
      "@!P1 bra LAB_WAIT;\n"
      "}\n" :: "r"(addr), "r"(parity));
}
DEVI void mbar_arrive(unsigned addr) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(addr));
}
DEVI void cp_async_mbar_arrive(unsigned addr) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" :: "r"(addr));
}
DEVI void cp_async_wait_all() { asm volatile("cp.async.wait_all;\n" ::); }
DEVI void consumer_sync() { asm volatile("bar.sync 1, 256;\n" ::); }

// 4 e4m3 (one word) -> 2 f16x2, exact (conversion pipe)
DEVI void cvt_v4(unsigned w, unsigned& lo, unsigned& hi) {
  asm("{\n.reg .b16 a, b;\nmov.b32 {a, b}, %2;\ncvt.rn.f16x2.e4m3x2 %0, a;\ncvt.rn.f16x2.e4m3x2 %1, b;\n}\n"
      : "=r"(lo), "=r"(hi) : "r"(w));
}
// x = b0 | b1 << 16 (e4m3 bytes) -> f16x2 bits of value * 2^-8, exact (integer pipe): s eeee mmm -> s 0eeee mmm0000000
DEVI unsigned e4m3p_f16s8(unsigned x) { return (x + (x & 0x00800080u)) << 7; }
DEVI void int_v4(unsigned w, unsigned& lo, unsigned& hi) {
  lo = e4m3p_f16s8(prmt(w, 0x4140u));
  hi = e4m3p_f16s8(prmt(w, 0x4342u));
}

// One verify tile (v9) for warp (head, m-tile): S = Q K^T (e4m3 mma, K from the fp8 ring), online softmax with lazy
// rescale, then (after the CTA barrier that completes the shared f16 V tile) O += P V via ldmatrix.trans.
// NTL = 8-key n-tiles in this tile (8 for 64 past keys, 2 for the block's new keys).
template <int NTL>
DEVI void verify_tile(const unsigned kaddr, const unsigned vaddr, const unsigned (&qa)[2][4], float (&o)[8][4],
                      float& m0r, float& m1r, float& l0r, float& l1r, const bool interior, const bool is_new,
                      const int pos0, const int hi, const int wlo, const int jr0, const int jr1, const int c,
                      const float sl2) {
  constexpr float RESCALE_T = 8.0f;
  float sc[NTL][4];
#pragma unroll
  for (int nt = 0; nt < NTL; ++nt) {
#pragma unroll
    for (int e = 0; e < 4; ++e) sc[nt][e] = 0.f;
#pragma unroll
    for (int k2 = 0; k2 < 2; ++k2) {
      unsigned b0, b1;
      lds64(kaddr + nt * 8 * KROW + k2 * 32, b0, b1);
      mma_e4m3(sc[nt], qa[k2], b0, b1);
    }
  }
  if (!interior) {
#pragma unroll
    for (int nt = 0; nt < NTL; ++nt) {
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int kk = nt * 8 + c * 2 + e;
        bool w0, w1;
        if (is_new) {
          w0 = (kk < 8) && (kk <= jr0);
          w1 = (kk < 8) && (kk <= jr1);
        } else {
          const int pos = pos0 + kk;
          w0 = (pos < hi) && (pos >= wlo + jr0);
          w1 = (pos < hi) && (pos >= wlo + jr1);
        }
        if (!w0) sc[nt][e] = -INFINITY;
        if (!w1) sc[nt][2 + e] = -INFINITY;
      }
    }
  }
  float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
  for (int nt = 0; nt < NTL; ++nt) {
    mx0 = fmaxf(mx0, fmaxf(sc[nt][0], sc[nt][1]));
    mx1 = fmaxf(mx1, fmaxf(sc[nt][2], sc[nt][3]));
""",
    _DD1,
    r"""      o[nd][0] *= a0;
      o[nd][1] *= a0;
      o[nd][2] *= a1;
      o[nd][3] *= a1;
    }
  }
  const float nm0 = -m0r, nm1 = -m1r;
#pragma unroll
  for (int nt = 0; nt < NTL; ++nt) {
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      sc[nt][e] = fast_exp2(fmaf(sc[nt][e], sl2, nm0));
      sc[nt][2 + e] = fast_exp2(fmaf(sc[nt][2 + e], sl2, nm1));
      l0r += sc[nt][e];
      l1r += sc[nt][2 + e];
    }
  }
  unsigned pa[NTL / 2][4];
#pragma unroll
  for (int kq = 0; kq < NTL / 2; ++kq) {
    pa[kq][0] = f2_to_f16x2(sc[2 * kq][0], sc[2 * kq][1]);
    pa[kq][1] = f2_to_f16x2(sc[2 * kq][2], sc[2 * kq][3]);
    pa[kq][2] = f2_to_f16x2(sc[2 * kq + 1][0], sc[2 * kq + 1][1]);
    pa[kq][3] = f2_to_f16x2(sc[2 * kq + 1][2], sc[2 * kq + 1][3]);
  }
  __syncthreads();   // the shared f16 V tile is complete
#pragma unroll
  for (int kq = 0; kq < NTL / 2; ++kq) {
#pragma unroll
    for (int dp = 0; dp < 4; ++dp) {
      unsigned rv[4];
      ldsm_x4_trans(rv, vaddr + kq * 16 * VROW + dp * 32);
      mma_f16(o[2 * dp], pa[kq], rv[0], rv[1]);
      mma_f16(o[2 * dp + 1], pa[kq], rv[2], rv[3]);
    }
  }
}

// ---- wgmma (VM 3): one warpgroup per kv head, M = 64 rows (8 tokens x 8 q heads), A operands from registers
DEVI void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
DEVI void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
DEVI void wg_wait0() { asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory"); }
// smem matrix descriptor, 128B swizzle, LBO = SBO = 1024 B (8 rows x 128 B; LBO unused for one atom per row)
DEVI unsigned long long wg_desc(unsigned addr) {
  return (unsigned long long)((addr & 0x3FFFFu) >> 4) | (64ull << 16) | (64ull << 32) | (1ull << 62);
}
// S[64 x 64] (+)= Q[64 x 32] (e4m3 regs) * K^T (e4m3, K-major smem)
""",
    _DD26,
    '// first k-step: D = A * B (scale-d = 0); write-only outputs so no non-wgmma instruction defines the accumulators\n',
    _DD27,
    r"""DEVI void wg_qk16_first(float* d, const unsigned* a, unsigned long long desc) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, 0, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, p, 1, 1;\n}\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
// SS variants: A (Q) from smem too
DEVI void wg_qk64_ss(float* d, unsigned long long adesc, unsigned long long bdesc, int acc) {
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
      : "l"(adesc), "l"(bdesc), "r"(acc));
}
DEVI void wg_qk64_ss_first(float* d, unsigned long long adesc, unsigned long long bdesc) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, 0, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
      "%32, %33, p, 1, 1;\n}\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]),
        "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]),
        "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]),
        "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31])
      : "l"(adesc), "l"(bdesc));
}
DEVI void wg_qk16_ss(float* d, unsigned long long adesc, unsigned long long bdesc, int acc) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %10, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7}, %8, %9, p, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "l"(adesc), "l"(bdesc), "r"(acc));
}
DEVI void wg_qk16_ss_first(float* d, unsigned long long adesc, unsigned long long bdesc) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, 0, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7}, %8, %9, p, 1, 1;\n}\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7])
      : "l"(adesc), "l"(bdesc));
}
DEVI void wg_qk16(float* d, const unsigned* a, unsigned long long desc, int acc) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %13, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, p, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(acc));
}
// O[64 x 64] += P[64 x 16] (f16 regs) * V[16 keys x 64 dims] (f16 smem, MN-major -> trans-b = 1)
""",
    _DD28,
    _DD38,
    r"""DEVI void wg_bar(int id) {   // named barrier 1 or 2 for one warpgroup (immediate ids: ptxas reserves only these)
  if (id == 1) asm volatile("bar.sync 1, 128;\n" ::: "memory");
  else asm volatile("bar.sync 2, 128;\n" ::: "memory");
}
""",
    _DD29,
    r"""template <int NK, bool WAIT_PV, bool CTA_SYNC = true>
DEVI void wg_tile(const unsigned long long kdesc0, const unsigned long long vdesc0, const unsigned (&qa)[2][4],
                  float (&o)[32], float& m0r, float& m1r, float& l0r, float& l1r, const bool interior,
                  const bool is_new, const int pos0, const int hi, const int wlo, const int jr0, const int jr1,
                  const int c, const float sl2) {
  constexpr float RESCALE_T = 8.0f;
  constexpr int NT = NK / 8;
  float s[NK / 2];
  wg_fence();
  if constexpr (NK == 64) {
    wg_qk64_first(s, qa[0], kdesc0);
    wg_qk64(s, qa[1], kdesc0 + 2, 1);       // +32 B along K inside the 128 B swizzle row
  } else {
    wg_qk16_first(s, qa[0], kdesc0);
    wg_qk16(s, qa[1], kdesc0 + 2, 1);
  }
  wg_commit();
  wg_wait0();
  if (!interior) {
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int kk = nt * 8 + c * 2 + e;
        bool w0, w1;
        if (is_new) {
          w0 = (kk < 8) && (kk <= jr0);
          w1 = (kk < 8) && (kk <= jr1);
        } else {
          const int pos = pos0 + kk;
          w0 = (pos < hi) && (pos >= wlo + jr0);
          w1 = (pos < hi) && (pos >= wlo + jr1);
        }
        if (!w0) s[4 * nt + e] = -INFINITY;
        if (!w1) s[4 * nt + 2 + e] = -INFINITY;
      }
    }
  }
  float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    mx0 = fmaxf(mx0, fmaxf(s[4 * nt], s[4 * nt + 1]));
    mx1 = fmaxf(mx1, fmaxf(s[4 * nt + 2], s[4 * nt + 3]));
""",
    _DD1,
    r"""      o[4 * nd] *= a0;
      o[4 * nd + 1] *= a0;
      o[4 * nd + 2] *= a1;
      o[4 * nd + 3] *= a1;
    }
  }
  const float nm0 = -m0r, nm1 = -m1r;
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      s[4 * nt + e] = fast_exp2(fmaf(s[4 * nt + e], sl2, nm0));
      s[4 * nt + 2 + e] = fast_exp2(fmaf(s[4 * nt + 2 + e], sl2, nm1));
      l0r += s[4 * nt + e];
      l1r += s[4 * nt + 2 + e];
    }
  }
  unsigned pa[NK / 16][4];
#pragma unroll
  for (int kq = 0; kq < NK / 16; ++kq) {
    pa[kq][0] = f2_to_f16x2(s[8 * kq + 0], s[8 * kq + 1]);
    pa[kq][1] = f2_to_f16x2(s[8 * kq + 2], s[8 * kq + 3]);
    pa[kq][2] = f2_to_f16x2(s[8 * kq + 4], s[8 * kq + 5]);
    pa[kq][3] = f2_to_f16x2(s[8 * kq + 6], s[8 * kq + 7]);
  }
  if constexpr (CTA_SYNC) __syncthreads();   // the shared f16 V tile is complete
  wg_fence();
#pragma unroll
  for (int kq = 0; kq < NK / 16; ++kq) wg_pv(o, pa[kq], vdesc0 + (unsigned long long)(kq * 2048 >> 4));
  wg_commit();
  if constexpr (WAIT_PV) wg_wait0();   // else: the next tile's QK wait (wait_group 0) retires this PV
}

""",
    _DD51,
    r"""struct NoHook { DEVI void operator()() const {} };
template <int NK, bool SLIDE = false, bool NOFENCE = false, bool FIRST_TILE = false, typename F, typename G = NoHook, typename H = NoHook>
DEVI void wg_tile_sc2(const unsigned long long kdesc0, const unsigned long long vdesc0, const unsigned (&qa)[2][4],
                     float (&o)[32], float& m0r, float& m1r, float& l0r, float& l1r, const bool interior,
                     const bool is_new, const int pos0, const int hi, const int wlo, const int jr0, const int jr1,
                     const int c, const float sl2, F&& under_qk, G&& after_qk = G(), H&& under_pv = H()) {
""",
    _DD52,
    r"""  under_qk();
  wg_wait0();
  after_qk();
  if (!interior) {
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int kk = nt * 8 + c * 2 + e;
        bool w0, w1;
        if (is_new) {
          w0 = (kk < 8) && (kk <= jr0);
          w1 = (kk < 8) && (kk <= jr1);
        } else if constexpr (!SLIDE) {
          w0 = w1 = (pos0 + kk < hi);
        } else {
          const int pos = pos0 + kk;
          w0 = (pos < hi) && (pos >= wlo + jr0);
          w1 = (pos < hi) && (pos >= wlo + jr1);
        }
        if (!w0) s[4 * nt + e] = -INFINITY;
        if (!w1) s[4 * nt + 2 + e] = -INFINITY;
""",
    _DD61,
    '    m0r = (mx0 == -INFINITY) ? NEG_BIG : mx0 * sl2;\n    m1r = (mx1 == -INFINITY) ? NEG_BIG : mx1 * sl2;\n',
    _DD44,
    r"""    l0r = t0;
    l1r = t1;
    wg_fence();
    wg_pv_first(o, pa[0], vdesc0);
#pragma unroll
    for (int kq = 1; kq < NK / 16; ++kq) wg_pv(o, pa[kq], vdesc0 + (unsigned long long)(kq * 2048 >> 4));
    wg_commit();
    under_pv();
    if constexpr (!NOFENCE) fence_async_smem();
    wg_wait0();
    return;
  }
  {
    const float nm0 = -m0r, nm1 = -m1r;
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        p[4 * nt + e] = fast_exp2(fmaf(s[4 * nt + e], sl2, nm0));
        p[4 * nt + 2 + e] = fast_exp2(fmaf(s[4 * nt + 2 + e], sl2, nm1));
        t0 += p[4 * nt + e];
        t1 += p[4 * nt + 2 + e];
      }
    }
  }
""",
    _DD53,
    '  under_pv();\n',
    _DD63,
    r"""      constexpr int MAX_NB = (XP == 20) ? 16 : 32;
#pragma unroll
      for (int j = 0; j < MAX_NB; ++j) {   // lanes >= nb hold n = -1: never ranked above a real request
        const int nj = __shfl_sync(0xffffffffu, n, j);
        rank += (nj > n) || (nj == n && j < ln);
      }
      const int is_ext = (rank < extra) ? 1 : 0;
      const int sl = ln < nb ? (S0 + is_ext) : 0;
      if constexpr (XP == 20 || XP == 432) {
        const int off = rank * S0 + min(rank, extra);
        const int inc = off + sl;
        const int total_ctas = nb * S0 + extra;
        const int raw_cta = (int)blockIdx.x;
        const int cta = (total_ctas == 264 && raw_cta >= 132) ? (395 - raw_cta) : raw_cta;
        const unsigned m = __ballot_sync(0xffffffffu, ln < nb && cta >= off && cta < inc);
        const int bb = __ffs(m) - 1;
        r = make_int3(bb, cta - __shfl_sync(0xffffffffu, off, bb), __shfl_sync(0xffffffffu, sl, bb));
      } else {
        int inc = sl;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
          const int v = __shfl_up_sync(0xffffffffu, inc, d);
          if (ln >= d) inc += v;
        }
        const int off = inc - sl;
        const int cta = (int)blockIdx.x;
        const unsigned m = __ballot_sync(0xffffffffu, ln < nb && cta >= off && cta < inc);
        const int bb = __ffs(m) - 1;
        r = make_int3(bb, cta - __shfl_sync(0xffffffffu, off, bb), __shfl_sync(0xffffffffu, sl, bb));
      }
    }
  }
  return r;
}

template <bool SLABS> DEVI void partial_write(float* p, float value) {
  if constexpr (SLABS) *p = value; else atomicAdd(p, value);
}
template <bool SLABS> DEVI void partial_write(float2* p, float2 value) {
  if constexpr (SLABS) *p = value; else atomicAdd(p, value);
}
template <int L, int NSTAGE, int VM, bool SLABS, bool SLIDE = false, int XP = 0, bool PDL = false>
__global__ void __launch_bounds__(NTHR, 2) attn_fused(AttnParams p) {
  if constexpr (PDL) {
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
  }
  // warp w: local kv head hh = w & 1, rest = w >> 1.  decode: key slice = rest (16 keys of each 64-key tile);
  // verify: m-tile = rest (16 rows = tokens 2*rest, 2*rest+1 x 8 q heads), all 64 keys.
  constexpr int KS = (L == 1) ? 4 : 1;          // key slices across warps
  constexpr int KW = BN / KS;                   // keys per warp per tile (16 or 64)
  constexpr int NTL = KW / 8;                   // S n-tiles per warp
  constexpr int HROWS = (L == 1) ? 16 : L * 8;  // rows per head in the q tile (decode padded to 16)
  constexpr int QIT = (2 * HROWS * 8 + NTHR - 1) / NTHR;
  constexpr int NEWROWS = (L == 1) ? 16 : (VM == 0 ? 64 : 16);   // key rows of the new-token tile that warps read
  constexpr int QD = 4;                         // page-index lookahead past the ring (tiles)

  extern __shared__ __align__(128) unsigned char smem_raw[];
  // VM 3 (wgmma): 1024-aligned base; K rows are 128 B with the 128B swizzle (chunk ^ row&7), no pad.
  constexpr int KR = (VM >= 3) ? 128 : KROW;                    // smem bytes per K / V row
  constexpr int STG = BN * KR * 2;                              // ring stage: K rows then V rows
  unsigned char* smem = smem_raw;
  if constexpr (VM >= 3) smem = smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u);
  unsigned char* ring = smem;                                  // NSTAGE * STG
  unsigned char* vh3 = ring + NSTAGE * STG;                    // VM 3: f16 V [2 heads][64 keys][128 B], 128B swizzle
  constexpr bool QS_ALIAS = ((XP & 256) != 0) || (VM == 23 && NSTAGE >= 4);
  unsigned char* qs = QS_ALIAS ? vh3 : (VM >= 3) ? vh3 + ((VM == 4 || VM == 6 || VM == 12 || VM == 23) ? 2 : 1) * 2 * BN * 128 : smem + NSTAGE * STAGE;   // [2][HROWS][64] e4m3
  unsigned char* newst = QS_ALIAS ? vh3 + 2 * 2 * BN * 128 : qs + 2 * HROWS * 64;   // [2][NEWROWS][KR] e4m3 (K rows, V rows)
  // VM 4: page indices travel through an smem ring by 4-byte cp.async, IDXL tiles ahead of their K/V issue, so no
  // register ever waits on a page-table load inside the loop (the register queue's WAW stall cost a DRAM trip/tile)
  constexpr bool IDXS = (L != 1) ? (VM >= 4) : (VM == 1);
  constexpr int IDXD = 8, IDXL = NSTAGE;
  int* idxr = reinterpret_cast<int*>(newst + 2 * NEWROWS * KR);    // [IDXD][BN]
  __shared__ int s_last;
""",
    _DD64,
    r"""  const int hg = blockIdx.z;
  const int h0 = hg * 2;
  const int hq = 16, hkv = 2;
  const int qkv_w = (2 * hq + 2 * hkv) * HD;
  const int row_w = hkv * HD;
  const int page = 1 << 0;
  const bool last_split = (s == bal_.z - 1);
  if constexpr ((XP & 16) != 0) {
    if (s == 0 && bal_.z < p.n_split) {   // attn_merge_cuda checks wsl == 0.f on slot n_split - 1
      if (tid < L * 16) {
        p.wsl[(size_t)(b * L * 16 + tid) * p.n_split + (p.n_split - 1)] = 0.f;
      }
    }
  }

  // ---- 1. loads that need nothing: seq, raw queries, raw new k/v
  const int seq = __shfl_sync(0xffffffffu, __ldg(p.seq + b), 0);
  uint4 qraw[QIT];
#pragma unroll
  for (int i = 0; i < QIT; ++i) {
    const int it = tid + i * NTHR;
    const int prow = it >> 3, pp = it & 7;
    const int hh = prow / HROWS, r = prow % HROWS;
    const int j = r >> 3, gq = r & 7;
    qraw[i] = make_uint4(0u, 0u, 0u, 0u);
    if (it < 2 * HROWS * 8 && r < L * 8)
      qraw[i] = __ldg(reinterpret_cast<const uint4*>(p.qkv + (size_t)(b * L + j) * qkv_w + ((h0 + hh) * 8 + gq) * HD + pp * 8));
  }
  const bool own_new = last_split && tid < 16 * L;
  const int nrow = tid >> 3, nj = nrow >> 1, nhh = nrow & 1, npp = tid & 7;
  uint4 kraw = make_uint4(0u, 0u, 0u, 0u), vraw = kraw;
  if (own_new) {
    const size_t base = (size_t)(b * L + nj) * qkv_w;
    kraw = __ldg(reinterpret_cast<const uint4*>(p.qkv + base + (hq + h0 + nhh) * HD + npp * 8));
    vraw = __ldg(reinterpret_cast<const uint4*>(p.qkv + base + (hq + hkv + h0 + nhh) * HD + npp * 8));
  }
  const float ksc = __ldg(p.ksc);
  const float vsc = __ldg(p.vsc);
  const int* ptb = p.pt + (size_t)b * p.pt_stride;

  // ---- 2. this CTA's past keys and the first page indices
  const int lo_all = SLIDE ? max(seq - (2048 - 1), 0) : 0;
  const int n_past = seq - lo_all;
  const int nt_all = (n_past + BN - 1) / BN;
  const int nt_eff = nt_all + ((XP == 432 && nt_all >= bal_.z) ? 2 : 1);
  const int q_t = nt_eff / bal_.z;
  const int r_t = nt_eff % bal_.z;
  const int lo_t = min(s * q_t + min(s, r_t), nt_all);
  const int hi_t = (s == bal_.z - 1) ? nt_all : min((s + 1) * q_t + min(s + 1, r_t), nt_all);
  const int lo = SLIDE ? (lo_all + s * (((n_past + bal_.z - 1) / bal_.z + BN - 1) / BN * BN)) : (lo_all + lo_t * BN);
  const int hi = SLIDE ? min(lo + (((n_past + bal_.z - 1) / bal_.z + BN - 1) / BN * BN), seq) : min(lo_all + hi_t * BN, seq);
  const int nt_past = hi > lo ? (hi - lo + BN - 1) / BN : 0;
""",
    _DD65,
    r"""  if constexpr (SLIDE) {
#pragma unroll
    for (int i = 0; i < QIT; ++i) {
      const int it = tid + i * NTHR;
      const int r = (it >> 3) % HROWS, pp = it & 7;
      const int pos = min(seq + (r >> 3), p.tmax - 1);
      qcos[i] = __ldg(reinterpret_cast<const float4*>(p.cos_t + (size_t)pos * 32 + pp * 4));
      qsin[i] = __ldg(reinterpret_cast<const float4*>(p.sin_t + (size_t)pos * 32 + pp * 4));
    }
    const int pos = min(seq + nj, p.tmax - 1);
    kcos = __ldg(reinterpret_cast<const float4*>(p.cos_t + (size_t)pos * 32 + npp * 4));
    ksin = __ldg(reinterpret_cast<const float4*>(p.sin_t + (size_t)pos * 32 + npp * 4));
  }

  // ---- 3. start the ring (all threads: 4 x 16 B per tile)
  auto issue = [&](int t, int ra, int rb) {
    if (t < nt_past) {
      const unsigned dk0 = smem_u32(ring + (t % NSTAGE) * STG);
      const unsigned dv = dk0 + BN * KR + part * 16;
      const size_t off = (size_t)h0 * HD + part * 16;
      const size_t oa = (size_t)(ra >= 0 ? ra : 0) * row_w + off;
      const size_t ob = (size_t)(rb >= 0 ? rb : 0) * row_w + off;
      const int ch0 = (VM >= 3) ? (part ^ (kl & 7)) : part;    // (kl + 32) & 7 == kl & 7
      cp_async16(dk0 + kl * KR + ch0 * 16, p.kc + oa, ra >= 0);
      cp_async16(dk0 + (kl + 32) * KR + ch0 * 16, p.kc + ob, rb >= 0);
      cp_async16(dv + kl * KR, p.vc + oa, ra >= 0);
      cp_async16(dv + (kl + 32) * KR, p.vc + ob, rb >= 0);
    }
    cp_commit();
  };
  // VM 6: warpgroup wg loads only its kv head's 64-byte half of every K/V row (thread i: rows i>>2 and +32,
  // 16-byte chunk 4 wg + (i & 3)), keeps its own page-index ring, converts the V bytes it copied itself.
  const int i6 = tid & 127, wg6 = __shfl_sync(0xffffffffu, tid >> 7, 0);
  const int r6 = i6 >> 2, part6 = 4 * wg6 + (i6 & 3);
  int* idx6 = idxr + wg6 * IDXD * BN;
  unsigned idx6_i6_base = smem_u32(idx6 + i6);
  const int* ptb_lo_i6 = ptb + lo + i6;
  auto idx6_issue = [&](int t) {
    if (((XP != 20) || (t < nt_past)) && i6 < BN) {
      const int pos = lo + t * BN + i6;
      const bool v = (XP == 20) ? (pos < hi) : ((t < nt_past) && (pos < hi));
      if constexpr (SLIDE || (VM == 23 && L == 8)) {
        cp_async4(idx6_i6_base + ((t & (IDXD - 1)) << 8), ptb + (v ? pos : 0), v);
      } else {
        cp_async4(smem_u32(idx6 + (t % IDXD) * BN + i6), ptb + (v ? (pos >> 0) : 0), v);
      }
    }
  };
  auto idx6_issue_interior = [&](int t) {
    if (i6 < BN) {
      cp_async4_uncond(idx6_i6_base + ((t & (IDXD - 1)) << 8), ptb_lo_i6 + t * BN);
    }
  };
  const int ld_row = ((XP & 32) != 0) ? (32 * wg6 + (i6 >> 3)) : r6;
  const int ld_ch = ((XP & 32) != 0) ? (i6 & 7) : part6;
  unsigned idx6_ld_base = smem_u32(idx6 + ld_row);
  unsigned full_kdst_base = smem_u32(ring + ld_row * 128 + ((ld_ch ^ (ld_row & 7)) << 4));
  unsigned full_vdst_base = smem_u32(ring + BN * 128 + ld_row * 128 + ((ld_ch ^ ((ld_row & 1) << 2)) << 4));
  unsigned wbar_base = smem_u32(wbar_);
  if constexpr (!SLIDE && VM == 23 && (XP == 20 || XP == 432)) {
    asm("" : "+r"(idx6_ld_base), "+r"(full_kdst_base), "+r"(full_vdst_base), "+r"(wbar_base));
  }
  const int lo_ld_row = lo + ld_row;
  const size_t off_ld = (size_t)h0 * HD + ld_ch * 16;
  auto issue6_interior = [&](int t, int st_slot) {
    int row0, row1;
    if constexpr (XP == 432) {
      asm volatile("ld.shared.b32 %0, [%2];\n\tld.shared.b32 %1, [%2+64];\n"
                   : "=r"(row0), "=r"(row1) : "r"(idx6_ld_base + ((t & (IDXD - 1)) << 8)));
    } else {
      asm volatile("ld.shared.b32 %0, [%2];\n\tld.shared.b32 %1, [%2+128];\n"
                   : "=r"(row0), "=r"(row1) : "r"(idx6_ld_base + ((t & (IDXD - 1)) << 8)));
    }
    const size_t o0 = (size_t)row0 * row_w + off_ld;
    const size_t o1 = (size_t)row1 * row_w + off_ld;
    const unsigned kdst = full_kdst_base + st_slot * STG;
    const unsigned vdst = full_vdst_base + st_slot * STG;
    if constexpr (XP == 20) {
      cp16x_uncond<XP>(vdst, p.vc + o0);
      cp16x_uncond_stride<XP>(vdst, p.vc + o1);
      cp16x_uncond<XP>(kdst, p.kc + o0);
      cp16x_uncond_stride<XP>(kdst, p.kc + o1);
    } else {
      constexpr unsigned ROW_STRIDE = (XP == 432) ? 0x800u : 0x1000u;
      cp16x_uncond<XP>(vdst, p.vc + o0);
      cp16x_uncond<XP>(vdst + ROW_STRIDE, p.vc + o1);
      cp16x_uncond<XP>(kdst, p.kc + o0);
      cp16x_uncond<XP>(kdst + ROW_STRIDE, p.kc + o1);
    }
    if constexpr (XP == 432) {
      cp_async_mbar_arrive(wbar_base + (st_slot << 3));
    }
  };
  auto issue6_slot = [&](int t, int st_slot) {
    if constexpr (!SLIDE && VM == 23 && (XP == 20 || XP == 432)) {
      if (t < nt_past) {
        int row0, row1;
        if constexpr (XP == 432) {
          asm volatile("ld.shared.b32 %0, [%2];\n\tld.shared.b32 %1, [%2+64];\n"
                       : "=r"(row0), "=r"(row1) : "r"(idx6_ld_base + ((t & (IDXD - 1)) << 8)));
        } else {
          asm volatile("ld.shared.b32 %0, [%2];\n\tld.shared.b32 %1, [%2+128];\n"
                       : "=r"(row0), "=r"(row1) : "r"(idx6_ld_base + ((t & (IDXD - 1)) << 8)));
        }
        const int pos0 = lo_ld_row + t * BN;
        const bool v0 = pos0 < hi;
        const bool v1 = (pos0 + (XP == 432 ? 16 : 32)) < hi;
        const size_t o0 = (size_t)row0 * row_w + off_ld;
        const size_t o1 = (size_t)row1 * row_w + off_ld;
        const unsigned kdst = full_kdst_base + st_slot * STG;
        const unsigned vdst = full_vdst_base + st_slot * STG;
        constexpr unsigned ROW_STRIDE = (XP == 432) ? 0x800u : 0x1000u;
        cp16x<XP>(vdst, p.vc + o0, v0);
        cp16x<XP>(vdst + ROW_STRIDE, p.vc + o1, v1);
        cp16x<XP>(kdst, p.kc + o0, v0);
        cp16x<XP>(kdst + ROW_STRIDE, p.kc + o1, v1);
        if constexpr (XP == 432) {
          cp_async_mbar_arrive(wbar_base + (st_slot << 3));
        }
      }
    } else if (t < nt_past) {
      const unsigned dk0 = smem_u32(ring + st_slot * STG);
      if constexpr ((XP & 32) != 0) {
        const int ch = i6 & 7, ra = 32 * wg6 + (i6 >> 3), rb = ra + 16;
        const int* idx_t = idx6 + (t & (IDXD - 1)) * BN;
""",
    _DD66,
    r"""      } else {
        const size_t off = (size_t)h0 * HD + part6 * 16;
        const int* idx_t = idx6 + (t % IDXD) * BN + r6;
        int row0, row1;
        asm volatile("ld.shared.b32 %0, [%2];\n\tld.shared.b32 %1, [%2+128];\n"
                     : "=r"(row0), "=r"(row1) : "r"(smem_u32(idx_t)));
        const int pos0 = lo + t * BN + r6;
        const bool v0 = pos0 < hi;
        const bool v1 = (pos0 + 32) < hi;
        const int r_0 = (XP & 2) ? ((v0 ? row0 : 0) & 1023) : (v0 ? row0 * page + (pos0 & (page - 1)) : 0);
        const int r_1 = (XP & 2) ? ((v1 ? row1 : 0) & 1023) : (v1 ? row1 * page + ((pos0 + 32) & (page - 1)) : 0);
        const unsigned kdst = dk0 + r6 * 128 + ((part6 ^ (r6 & 7)) << 4);
        const unsigned vdst = dk0 + BN * 128 + r6 * 128 + ((VM == 11 ? (part6 ^ swzv(r6)) : part6) << 4);
        cp16x<XP>(kdst, p.kc + (size_t)r_0 * row_w + off, v0);
        cp16x<XP>(vdst, p.vc + (size_t)r_0 * row_w + off, v0);
        cp16x<XP>(kdst + 0x1000, p.kc + (size_t)r_1 * row_w + off, v1);
        cp16x<XP>(vdst + 0x1000, p.vc + (size_t)r_1 * row_w + off, v1);
      }
    }
  };
  auto issue6 = [&](int t) { issue6_slot(t, t % NSTAGE); };
  if constexpr (VM == 6 || VM == 11 || VM == 12 || VM == 23) {
    for (int t = 0; t < NSTAGE - 1 + IDXL; ++t) idx6_issue(t);
    cp_commit();
    if constexpr ((XP & 128) != 0) {
      if (tid < NSTAGE) {
        mbar_init(smem_u32(&wbar_[tid]), ((XP & 4096) != 0) ? 64 : NTHR);
        mbar_init(smem_u32(&wbar_[NSTAGE + tid]), NTHR / 32);
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");   // c5-stack-attn: kept from base (R29 C6 dropped it)
      }
      cp_async_wait_all();
      __syncthreads();
      if constexpr (!SLIDE && VM == 23 && XP == 432) {
        if (lane == 0) mbar_arrive(wbar_base + ((NSTAGE - 1) << 3) + 32u);
      }
    } else {
      cp_async_wait_all();
      wg_bar(1 + wg6); // required after cp_async_wait_all for cross-thread index readers
    }
#pragma unroll
    for (int t = 0; t < (((XP & 8192) != 0) ? 2 : NSTAGE - 1); ++t) {
      issue6_slot(t, t);
      if constexpr (!(!SLIDE && VM == 23 && (XP == 20 || XP == 432))) {
        if constexpr ((XP & 128) != 0 && (XP & 2048) == 0) { if (t < nt_past && ((XP & 4096) == 0 || (i6 >> 5) == 0)) cp_async_mbar_arrive(smem_u32(&wbar_[t % NSTAGE])); }
      }
      cp_commit();
    }
  } else if constexpr (IDXS) {
    for (int t = 0; t < NSTAGE - 1 + IDXL; ++t) idx_issue(t);
    cp_commit();
    cp_async_wait_all();
    __syncthreads();
#pragma unroll
    for (int t = 0; t < NSTAGE - 1; ++t) issue(t, ridx(t, kl), ridx(t, kl + 32));
  } else {
#pragma unroll
    for (int t = 0; t < NSTAGE - 1; ++t) issue(t, r0[t], r1[t]);
  }
  if (last_split) {   // zero the new-token tile (rows >= L must not hold NaN patterns)
    uint4* z4 = reinterpret_cast<uint4*>(newst);
    for (int i = tid; i < 2 * NEWROWS * KR / 16; i += NTHR) z4[i] = make_uint4(0u, 0u, 0u, 0u);
  }

  // ---- 4. queries: RMS-norm (+ RoPE), E4M3, into qs[hh][r][64]; rows r = j * 8 + gq
#pragma unroll
  for (int i = 0; i < QIT; ++i) {
    const int it = tid + i * NTHR;
    const int prow = it >> 3, pp = it & 7;
    const int hh = prow / HROWS, r = prow % HROWS;
    float x[8];
    const unsigned w4[4] = {qraw[i].x, qraw[i].y, qraw[i].z, qraw[i].w};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      x[2 * k] = __uint_as_float(w4[k] << 16);
      x[2 * k + 1] = __uint_as_float(w4[k] & 0xffff0000u);
    }
    float ss = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) ss += x[k] * x[k];
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    float rn = rsqrtf(ss * (1.0f / HD) + 1e-5f);
    if (0) rn = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) x[k] *= rn;
    if constexpr (SLIDE) {
      const float cv[4] = {qcos[i].x, qcos[i].y, qcos[i].z, qcos[i].w};
      const float sv[4] = {qsin[i].x, qsin[i].y, qsin[i].z, qsin[i].w};
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float e = x[2 * k], o = x[2 * k + 1];
        x[2 * k] = e * cv[k] - o * sv[k];
        x[2 * k + 1] = e * sv[k] + o * cv[k];
      }
    }
    const unsigned q01 = f2_to_e4m3x2(x[0], x[1]), q23 = f2_to_e4m3x2(x[2], x[3]);
    const unsigned q45 = f2_to_e4m3x2(x[4], x[5]), q67 = f2_to_e4m3x2(x[6], x[7]);
    if (it < 2 * HROWS * 8) {
      if constexpr (VM == 4) {   // [64 rows][128 B = head 0 | head 1], 128B swizzle (as K): A operand from smem
        const int ob = hh * HD + pp * 8;
        *reinterpret_cast<uint2*>(qs + r * 128 + ((((ob >> 4) ^ (r & 7)) << 4) | (ob & 15))) =
            make_uint2(q01 | (q23 << 16), q45 | (q67 << 16));
      } else {
        *reinterpret_cast<uint2*>(qs + (hh * HROWS + r) * 64 + pp * 8) = make_uint2(q01 | (q23 << 16), q45 | (q67 << 16));
      }
    }
  }

  // ---- 5. new keys/values (last split): norm (+ RoPE), FP8 as stored, to the cache and registers
  unsigned kn0 = 0, kn1 = 0, vn0 = 0, vn1 = 0;
  if (last_split && warp < (16 * L + 31) / 32 && !(0)) {
    float x[8], v[8];
    const unsigned w4[4] = {kraw.x, kraw.y, kraw.z, kraw.w};
    const unsigned v4[4] = {vraw.x, vraw.y, vraw.z, vraw.w};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      x[2 * k] = __uint_as_float(w4[k] << 16);
      x[2 * k + 1] = __uint_as_float(w4[k] & 0xffff0000u);
      v[2 * k] = __uint_as_float(v4[k] << 16);
      v[2 * k + 1] = __uint_as_float(v4[k] & 0xffff0000u);
    }
    float ss = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) ss += x[k] * x[k];
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    const float rn = rsqrtf(ss * (1.0f / HD) + 1e-5f);
#pragma unroll
    for (int k = 0; k < 8; ++k) x[k] *= rn;
    if constexpr (SLIDE) {
""",
    _DD45,
    _DD42,
    _DD54,
    _DD67,
    r"""    const int wg = __shfl_sync(0xffffffffu, warp >> 2, 0);
    const int w4 = warp & 3;
    unsigned qa[2][4];                 // e4m3 A fragments, natural dim order (K is read by wgmma unpermuted)
    if constexpr (VM != 4) {
#pragma unroll
      for (int k2 = 0; k2 < 2; ++k2) {
        const unsigned base = smem_u32(qs + (wg * HROWS + w4 * 16) * 64 + k2 * 32 + c * 4);
        qa[k2][0] = lds32(base + g * 64);
        qa[k2][1] = lds32(base + (g + 8) * 64);
        qa[k2][2] = lds32(base + g * 64 + 16);
        qa[k2][3] = lds32(base + (g + 8) * 64 + 16);
      }
    }
    if constexpr (QS_ALIAS) __syncthreads();   // qs (aliased into vh3) is read; conv(0) may overwrite it
    const unsigned long long qdesc0 = wg_desc(smem_u32(qs) + wg * HD);   // VM 4: Q rows as K rows
    const int jr0 = 2 * w4, jr1 = 2 * w4 + 1;
    float o[32];
    if constexpr (!SLIDE && VM == 23 && XP == 432) {
      if (((lo + (nt_past + IDXL) * BN <= seq) ? (nt_past <= (NSTAGE - 1)) : (nt_past <= (NSTAGE + IDXL)))) {
#pragma unroll
        for (int i = 0; i < 32; ++i) o[i] = 0.f;
      }
    } else {
#pragma unroll
      for (int i = 0; i < 32; ++i) o[i] = 0.f;
    }
    float m0r = NEG_BIG, m1r = NEG_BIG, l0r = 0.f, l1r = 0.f;
    constexpr bool DB = (VM == 4);     // double-buffered f16 V; PV(t-1) issued with QK(t), 1 CTA barrier per tile
    unsigned pp[4][4];                 // VM 4: P of the previous tile (f16 A fragments), pk of its k16 chunks
    int pk = 0;
    unsigned long long vprev = 0;

""",
    _DD55,
    _DD68,
    r"""    if constexpr (VM == 23) {
      // ================= claude-attn VM 23: VM 12 with V(t+1) converted under QK(t)
      // Full verify: loop-invariant shared addresses, identical FP8 conversion.
      unsigned full_vsrc = smem_u32(ring + BN * KR + r6 * KR + ((part6 ^ ((r6 & 1) << 2)) << 4));
      unsigned full_vb = smem_u32(vh3 + wg * BN * 128 + r6 * 128 + (((2 * (part6 & 3)) ^ (r6 & 7)) << 4));
      asm("" : "+r"(full_vsrc), "+r"(full_vb));
      auto conv = [&](int tc, int slot) {                          // V(tc) fp8 -> this head's f16 buffer (tc & 1), own copies
        const unsigned vb0 = full_vb + ((tc & 1) << 14);
        const unsigned vb1 = vb0 ^ 16u;
        if (tc < nt_past) {
          const unsigned vsrc = full_vsrc + slot * STG;
          uint4 w0, w1;
          asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%8];\n\t"
                       "ld.shared.v4.b32 {%4,%5,%6,%7}, [%8+4096];\n"
                       : "=r"(w0.x), "=r"(w0.y), "=r"(w0.z), "=r"(w0.w),
                         "=r"(w1.x), "=r"(w1.y), "=r"(w1.z), "=r"(w1.w)
                       : "r"(vsrc));
          uint4 h0a, h1a, h0b, h1b;
          cvt_v4(w0.x, h0a.x, h0a.y);
          cvt_v4(w0.y, h0a.z, h0a.w);
          cvt_v4(w0.z, h1a.x, h1a.y);
          cvt_v4(w0.w, h1a.z, h1a.w);
          asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(vb0), "r"(h0a.x), "r"(h0a.y), "r"(h0a.z), "r"(h0a.w) : "memory");
          asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(vb1), "r"(h1a.x), "r"(h1a.y), "r"(h1a.z), "r"(h1a.w) : "memory");
          cvt_v4(w1.x, h0b.x, h0b.y);
          cvt_v4(w1.y, h0b.z, h0b.w);
          cvt_v4(w1.z, h1b.x, h1b.y);
          cvt_v4(w1.w, h1b.z, h1b.w);
          asm volatile("st.shared.v4.b32 [%0+4096], {%1,%2,%3,%4};" :: "r"(vb0), "r"(h0b.x), "r"(h0b.y), "r"(h0b.z), "r"(h0b.w) : "memory");
          asm volatile("st.shared.v4.b32 [%0+4096], {%1,%2,%3,%4};" :: "r"(vb1), "r"(h1b.x), "r"(h1b.y), "r"(h1b.z), "r"(h1b.w) : "memory");
        } else if (tc < n_tiles && r6 < NEWROWS) {
          const uint4 w0 = *reinterpret_cast<const uint4*>(newst + NEWROWS * KR + r6 * KR + part6 * 16);
          uint4 h0v, h1v;
          cvt_v4(w0.x, h0v.x, h0v.y);
          cvt_v4(w0.y, h0v.z, h0v.w);
          cvt_v4(w0.z, h1v.x, h1v.y);
          cvt_v4(w0.w, h1v.z, h1v.w);
          asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(vb0), "r"(h0v.x), "r"(h0v.y), "r"(h0v.z), "r"(h0v.w) : "memory");
          asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(vb1), "r"(h1v.x), "r"(h1v.y), "r"(h1v.z), "r"(h1v.w) : "memory");
        }
      };
      auto conv_past_lo = [&](int tc, int st_slot) {
        const unsigned vb0 = full_vb + ((tc & 1) << 14);
        const unsigned vb1 = vb0 ^ 16u;
        const unsigned vsrc = full_vsrc + st_slot * STG;
        uint4 w0, h0a, h1a;
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(w0.x), "=r"(w0.y), "=r"(w0.z), "=r"(w0.w) : "r"(vsrc));
""",
    _DD75,
    r"""      };
      auto conv_past_hi = [&](int tc, int st_slot) {
        const unsigned vb0 = full_vb + ((tc & 1) << 14);
        const unsigned vb1 = vb0 ^ 16u;
        const unsigned vsrc = full_vsrc + st_slot * STG;
        uint4 w1, h0b, h1b;
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4+4096];\n"
                     : "=r"(w1.x), "=r"(w1.y), "=r"(w1.z), "=r"(w1.w) : "r"(vsrc));
""",
    _DD76,
    r"""      auto conv_past = [&](int tc, int st_slot) {
        const unsigned vb0 = full_vb + ((tc & 1) << 14);
        const unsigned vb1 = vb0 ^ 16u;
        const unsigned vsrc = full_vsrc + st_slot * STG;
        uint4 w0, w1, h0a, h1a, h0b, h1b;
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%8];\n\t"
                     "ld.shared.v4.b32 {%4,%5,%6,%7}, [%8+4096];\n"
                     : "=r"(w0.x), "=r"(w0.y), "=r"(w0.z), "=r"(w0.w),
                       "=r"(w1.x), "=r"(w1.y), "=r"(w1.z), "=r"(w1.w)
                     : "r"(vsrc));
""",
    _DD75,
    _DD76,
    r"""      auto conv_new = [&](int tc) {
        if (r6 < NEWROWS) {
          const unsigned vb0 = full_vb + ((tc & 1) << 14);
          const unsigned vb1 = vb0 ^ 16u;
          const uint4 w0 = *reinterpret_cast<const uint4*>(newst + NEWROWS * KR + r6 * KR + part6 * 16);
          uint4 h0v, h1v;
          cvt_v4(w0.x, h0v.x, h0v.y);
          cvt_v4(w0.y, h0v.z, h0v.w);
          cvt_v4(w0.z, h1v.x, h1v.y);
          cvt_v4(w0.w, h1v.z, h1v.w);
          asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(vb0), "r"(h0v.x), "r"(h0v.y), "r"(h0v.z), "r"(h0v.w) : "memory");
          asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(vb1), "r"(h1v.x), "r"(h1v.y), "r"(h1v.z), "r"(h1v.w) : "memory");
        }
      };
      if constexpr (!SLIDE && (XP == 20 || XP == 432)) {
        if constexpr (XP == 432) { if (0 < nt_past) mbar_wait(wbar_base, 0u); }
        else cp_wait<NSTAGE - 2>();
        conv(0, 0);
        fence_async_smem();
        const unsigned long long vdesc_base = wg_desc(smem_u32(vh3 + wg * BN * 128));
        const unsigned long long kdesc_base = wg_desc(smem_u32(ring + wg * HD));
        int t = 0;
        const int nt_steady = ((lo + (nt_past + IDXL) * BN <= seq) ? (nt_past - (NSTAGE - 1)) : (nt_past - (NSTAGE + IDXL)));
        if constexpr (XP == 432) {
          if (0 < nt_steady) {
            constexpr int tn0 = NSTAGE - 1;
            constexpr int issue_slot0 = tn0 & (NSTAGE - 1);
            wg_bar(1 + wg);
            issue6_interior(tn0, issue_slot0);
            idx6_issue_interior(tn0 + IDXL);
            cp_commit();
            auto nxt0 = [&]() {
              mbar_wait(wbar_base + 8u, 0u);
              conv_past(1, 1);
            };
            auto aqk0 = [&]() {
              if (lane == 0) mbar_arrive(wbar_base + 32u);
            };
            wg_tile_sc2<64, SLIDE, false, true>(kdesc_base, vdesc_base, qa, o, m0r, m1r, l0r, l1r, true, false, 0, hi, wlo, jr0, jr1, c, sl2, nxt0, aqk0);
            t = 1;
          }
        }
        #pragma unroll 1
        for (; t + 7 < nt_steady; t += 8) {
          {

          const int tt = t + 0;
          constexpr int residue = (XP == 432 ? 1 : 0) + 0;
""",
    _DD77,
    '          const int tt = t + 1;\n          constexpr int residue = (XP == 432 ? 1 : 0) + 1;\n',
    _DD77,
    '          const int tt = t + 2;\n          constexpr int residue = (XP == 432 ? 1 : 0) + 2;\n',
    _DD77,
    '          const int tt = t + 3;\n          constexpr int residue = (XP == 432 ? 1 : 0) + 3;\n',
    _DD77,
    '          const int tt = t + 4;\n          constexpr int residue = (XP == 432 ? 1 : 0) + 4;\n',
    _DD77,
    '          const int tt = t + 5;\n          constexpr int residue = (XP == 432 ? 1 : 0) + 5;\n',
    _DD77,
    '          const int tt = t + 6;\n          constexpr int residue = (XP == 432 ? 1 : 0) + 6;\n',
    _DD77,
    r"""          const int tt = t + 7;
          constexpr int residue = (XP == 432 ? 1 : 0) + 7;
          const int tn = tt + NSTAGE - 1;
          const int issue_slot = (residue + NSTAGE - 1) & (NSTAGE - 1);
          const int slot = residue & (NSTAGE - 1);
          const int next_slot = (residue + 1) & (NSTAGE - 1);
          const unsigned long long vdesc6 = vdesc_base + ((unsigned long long)(residue & 1) << 10);
          wg_bar(1 + wg);
          if constexpr (XP == 432) {
            mbar_wait(wbar_base + (issue_slot << 3) + 32u, ((unsigned)residue >> 2) & 1u);
          }
          issue6_interior(tn, issue_slot);
          idx6_issue_interior(tn + IDXL);
          cp_commit();
          const unsigned long long kdesc0 = kdesc_base + ((unsigned long long)slot << 10);
          auto nxt = [&]() {
            if constexpr (XP == 432) mbar_wait(wbar_base + (next_slot << 3), ((unsigned)(residue + 1) >> 2) & 1u);
            else cp_wait<NSTAGE - 2>();
            conv_past(residue + 1, next_slot);
          };
          auto aqk = [&]() {
            if constexpr (XP == 432) { if (lane == 0) mbar_arrive(wbar_base + (slot << 3) + 32u); }
          };
          wg_tile_sc2<64, SLIDE, false, false>(kdesc0, vdesc6, qa, o, m0r, m1r, l0r, l1r, true, false, 0, hi, wlo, jr0, jr1, c, sl2, nxt, aqk);
                  }
        }
        for (; t < nt_steady; ++t) {
""",
    _DD78,
    r"""          if constexpr (XP == 432) {
            mbar_wait(wbar_base + (issue_slot << 3) + 32u, ((unsigned)t >> 2) & 1u);
          }
          issue6_interior(tn, issue_slot);
          idx6_issue_interior(tn + IDXL);
          cp_commit();
""",
    _DD79,
    '          wg_tile_sc2<64, SLIDE, false, false>(kdesc0, vdesc6, qa, o, m0r, m1r, l0r, l1r, true, false, 0, hi, wlo, jr0, jr1, c, sl2, nxt, aqk);\n        }\n        #pragma unroll 1\n        for (; t < nt_past - 1; ++t) {\n',
    _DD78,
    r"""          if (tn < nt_past) {
            if constexpr (XP == 432) {
              mbar_wait(wbar_base + (issue_slot << 3) + 32u, ((unsigned)t >> 2) & 1u);
            }
            issue6_slot(tn, issue_slot);
            if (tn + IDXL < nt_past) idx6_issue(tn + IDXL);
            if constexpr (XP == 432) cp_commit();
          }
          if constexpr (XP != 432) cp_commit();
""",
    _DD79,
    r"""          wg_tile_sc2<64, SLIDE, false>(kdesc0, vdesc6, qa, o, m0r, m1r, l0r, l1r, true, false, 0, hi, wlo, jr0, jr1, c, sl2, nxt, aqk);
        }
        if (nt_past > 0) {
          const int t = nt_past - 1;
          const int slot = t & (NSTAGE - 1);
          const unsigned long long vdesc6 = vdesc_base + ((unsigned long long)(t & 1) << 10);
          wg_bar(1 + wg);
          const int pos0 = lo + t * BN;
          const unsigned long long kdesc0 = kdesc_base + ((unsigned long long)slot << 10);
          const bool interior = (pos0 + BN <= hi);
          auto nxt_last = [&]() { if (last_split) conv_new(nt_past); };
          wg_tile_sc2<64, SLIDE, false>(kdesc0, vdesc6, qa, o, m0r, m1r, l0r, l1r, interior, false, pos0, hi, wlo, jr0, jr1, c, sl2, nxt_last);
        }
        if (last_split) {
          const int t = nt_past;
          const unsigned long long vdesc6 = vdesc_base + ((unsigned long long)(t & 1) << 10);
          wg_bar(1 + wg);
          const unsigned long long kdesc0 = wg_desc(smem_u32(newst) + wg * HD);
          wg_tile_sc2<16, SLIDE>(kdesc0, vdesc6, qa, o, m0r, m1r, l0r, l1r, false, true, seq, hi, wlo, jr0, jr1, c, sl2, NoHook());
        }
      } else {
      if constexpr ((XP & 128) != 0 && (XP & 2048) == 0) { if (0 < nt_past) mbar_wait(smem_u32(&wbar_[0]), 0u); }
      else cp_wait<NSTAGE - 2>();                        // this thread's copies of tile 0
      conv(0, 0);
      fence_async_smem();                                // K(0) (cp.async) and V16(0) (st.shared) -> async proxy
      int slot = NSTAGE - 1;
      for (int t = 0; t < n_tiles; ++t) {
        slot = (slot + 1 == NSTAGE) ? 0 : slot + 1;
        const int next_slot = (slot + 1 == NSTAGE) ? 0 : slot + 1;
""",
    _DD69,
    r"""        const unsigned char* kst = is_new ? newst : ring + slot * STG;
        const int pos0 = is_new ? seq : lo + t * BN;
        const unsigned long long kdesc0 = wg_desc(smem_u32(kst) + wg * HD);
        const bool interior = !is_new && (pos0 + BN <= hi) && (pos0 >= wlo + L - 1);
        auto nxt = [&]() {                         // tile t+1's copies, then its V conversion
          if constexpr ((XP & 128) != 0 && (XP & 2048) == 0) { if (t + 1 < nt_past) mbar_wait(smem_u32(&wbar_[next_slot]), (unsigned)(((t + 1) / NSTAGE) & 1)); }
          else cp_wait<NSTAGE - 2>();
          conv(t + 1, next_slot);
        };
        auto aqk = [&]() {                         // QK(t) retired: this warp is done with slot t % NSTAGE
          if constexpr ((XP & 128) != 0) { if (t < nt_past && lane == 0) mbar_arrive(smem_u32(&wbar_[NSTAGE + slot])); }
""",
    _DD70,
    '      }\n      if constexpr (SLABS && !SLIDE) {\n        if (p.dbg & 64) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");\n',
    _DD58,
    r"""        if (!(0)) fence_async_smem();             // cp.async K + converted V -> async proxy (wgmma)
        wg_bar(1 + wg);                                    // this head's K(t) and V(t) are complete
        issue6(t + NSTAGE - 1);                            // into tile t-1's slot halves (retired by this warpgroup)
        idx6_issue(t + NSTAGE - 1 + IDXL);
        cp_commit();
        if (0) continue;
        const int pos0 = is_new ? seq : lo + t * BN;
        const unsigned long long kdesc0 = wg_desc(smem_u32(kst) + wg * HD);
        const bool interior = !is_new && (pos0 + BN <= hi) && (pos0 >= wlo + L - 1);
""",
    _DD59,
    '      if (!(0)) fence_async_smem();   // cp.async K rows -> visible to the wgmma (async proxy)\n',
    _DD20,
    '      if (0) continue;\n',
    _DD21,
    '      if (!(0)) fence_async_smem();\n',
    _DD22,
    _DD71,
    r"""    const size_t wr0 = ((size_t)(b * L + jr0) * hq + (h0 + wg) * 8 + g) * p.n_split + s;
    const size_t wr1 = ((size_t)(b * L + jr1) * hq + (h0 + wg) * 8 + g) * p.n_split + s;
#pragma unroll
    for (int nd = 0; nd < 8; ++nd) {
      const int dim = 8 * nd + 2 * c;
      partial_write<SLABS>(reinterpret_cast<float2*>(p.ws + wr0 * HD + dim), make_float2(o[4 * nd] * f0, o[4 * nd + 1] * f0));
      partial_write<SLABS>(reinterpret_cast<float2*>(p.ws + wr1 * HD + dim), make_float2(o[4 * nd + 2] * f1, o[4 * nd + 3] * f1));
    }
    if (c == 0) {
      partial_write<SLABS>(p.wsl + wr0, rl0 ? LSE_NAN : l0 * e0);
      partial_write<SLABS>(p.wsl + wr1, rl1 ? LSE_NAN : l1 * e1);
      if constexpr (SLABS) {
        if (rl0) { p.wsl[LSE_N1R7 + wr0] = m0r; p.wsl[2 * LSE_N1R7 + wr0] = l0; }
        if (rl1) { p.wsl[LSE_N1R7 + wr1] = m1r; p.wsl[2 * LSE_N1R7 + wr1] = l1; }
""",
    _DD72,
    '  if (VM >= 3) return 1024 + NSTAGE * BN * 128 * 2 + ((VM == 4 || VM == 6 || VM == 12 || VM == 23) ? 2 : 1) * 2 * BN * 128 + ((((XP & 256) != 0) || (VM == 23 && NSTAGE >= 4)) ? 0 : 2 * L * 8 * 64) + 2 * 16 * 128\n',
    _DD73,
    r"""    cudaFuncSetAttribute(attn_fused<L, NS, VM, SLABS, SLIDE, XP, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    cudaFuncSetAttribute(attn_fused<L, NS, VM, SLABS, SLIDE, XP, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    init = true;
  }

  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid; cfg.blockDim = NTHR; cfg.dynamicSmemBytes = smem; cfg.stream = st;
  cudaLaunchAttribute attr = {};
  if (prm.dbg & 64) {
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = &attr; cfg.numAttrs = 1;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, attn_fused<L, NS, VM, SLABS, SLIDE, XP, true>, prm));
  } else {
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, attn_fused<L, NS, VM, SLABS, SLIDE, XP, false>, prm));
  }
}


template <int SPLIT_C, bool PDL>
__global__ void __launch_bounds__(128) attn_merge_cuda(AttnParams p, int nrows) {
  if constexpr (PDL) {
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
  }
  const int warp_id = (int)(blockIdx.x * 4u + (threadIdx.x >> 5));
  if (warp_id >= nrows) return;
  const int lane = threadIdx.x & 31;
  const int n_split = (SPLIT_C > 0) ? SPLIT_C : p.n_split;
  const size_t wrow = (size_t)warp_id;
  const int tok = warp_id >> 4;
  const int head = warp_id & 15;
  const size_t qkv_w = (size_t)(2 * p.hq + 2 * p.hkv) * 64;
  const unsigned g2 = __ldg(reinterpret_cast<const unsigned*>(
      p.qkv + (size_t)tok * qkv_w + (size_t)(p.hq + 2 * p.hkv + head) * 64 + lane * 2));
  const float g0 = __uint_as_float(g2 << 16);
  const float g1 = __uint_as_float(g2 & 0xffff0000u);
  const float sig0 = 1.0f / (1.0f + __expf(-g0));
  const float sig1 = 1.0f / (1.0f + __expf(-g1));

  const float* wsl_row = p.wsl + wrow * n_split;
  const float2* ws_row = reinterpret_cast<const float2*>(p.ws + wrow * n_split * 64) + lane;

  float l_sum = 0.0f;
  float2 z = make_float2(0.0f, 0.0f);
  if constexpr (SPLIT_C > 1) {
    const float wl = (lane < SPLIT_C) ? wsl_row[lane] : 0.0f;
    float2 vals[SPLIT_C];
    #pragma unroll
    for (int s = 0; s < ((SPLIT_C >= 16) ? (SPLIT_C - 1) : SPLIT_C); ++s) {
      asm volatile("ld.global.v2.f32 {%0, %1}, [%2];\n"
                   : "=f"(vals[s].x), "=f"(vals[s].y)
                   : "l"(ws_row + s * 32));
    }
    const bool has_last = !(__shfl_sync(0xffffffffu, wl, SPLIT_C - 1) == 0.0f);
    if constexpr (SPLIT_C >= 16) {
      if (has_last) {
        asm volatile("ld.global.v2.f32 {%0, %1}, [%2];\n"
                     : "=f"(vals[SPLIT_C - 1].x), "=f"(vals[SPLIT_C - 1].y)
                     : "l"(ws_row + (SPLIT_C - 1) * 32));
      }
    }
    l_sum = wl;
    #pragma unroll
    for (int d = 16; d >= 1; d >>= 1) {
      l_sum += __shfl_xor_sync(0xffffffffu, l_sum, d);
    }
    if (!(l_sum != l_sum)) {
      #pragma unroll
      for (int s = 0; s < SPLIT_C - 1; ++s) {
        z.x += vals[s].x;
        z.y += vals[s].y;
      }
      if constexpr (SPLIT_C >= 16) {
        if (has_last) {
          z.x += vals[SPLIT_C - 1].x;
          z.y += vals[SPLIT_C - 1].y;
        }
      } else {
        z.x += has_last ? vals[SPLIT_C - 1].x : 0.0f;
        z.y += has_last ? vals[SPLIT_C - 1].y : 0.0f;
      }
    } else {
      const size_t n1r7 = (size_t)SPLIT_C * (size_t)nrows;
      const int n_act = has_last ? SPLIT_C : (SPLIT_C - 1);
      float ref_s = -INFINITY;
      float l_raw = wl;
      if (lane < n_act) {
        if (wl != wl) {
          ref_s = wsl_row[n1r7 + lane];
          l_raw = wsl_row[2 * n1r7 + lane];
        } else if (wl > 0.0f) {
          ref_s = LSE_HREF;
        }
      }
      float mx = ref_s;
      #pragma unroll
      for (int d = 16; d >= 1; d >>= 1) {
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, d));
      }
      const float my_wx = (lane < n_act && mx > -1e30f) ? fast_exp2(ref_s - mx) : 0.0f;
      float l_exact = l_raw * my_wx;
      #pragma unroll
      for (int d = 16; d >= 1; d >>= 1) {
        l_exact += __shfl_xor_sync(0xffffffffu, l_exact, d);
      }
      l_sum = l_exact;
      #pragma unroll
      for (int s = 0; s < SPLIT_C - 1; ++s) {
        const float wx_s = __shfl_sync(0xffffffffu, my_wx, s);
        z.x = fmaf(vals[s].x, wx_s, z.x);
        z.y = fmaf(vals[s].y, wx_s, z.y);
      }
      if (has_last) {
        const float wx_last = __shfl_sync(0xffffffffu, my_wx, SPLIT_C - 1);
        z.x = fmaf(vals[SPLIT_C - 1].x, wx_last, z.x);
        z.y = fmaf(vals[SPLIT_C - 1].y, wx_last, z.y);
      }
    }
  } else {
    const bool has_last = !(wsl_row[n_split - 1] == 0.0f);
    const int n_act = has_last ? n_split : (n_split - 1);
    for (int sb = 0; sb < n_act; sb += 32) {
      const int s = sb + lane;
      l_sum += (s < n_act) ? wsl_row[s] : 0.0f;
    }
    #pragma unroll
    for (int d = 16; d >= 1; d >>= 1) {
      l_sum += __shfl_xor_sync(0xffffffffu, l_sum, d);
    }
    if (!(l_sum != l_sum)) {
      for (int s = 0; s < n_act; ++s) {
        const float2 v = ws_row[s * 32];
        z.x += v.x;
        z.y += v.y;
      }
    } else {
      const size_t n1r7 = (size_t)n_split * (size_t)nrows;
      float mx = -INFINITY;
      for (int sb = 0; sb < n_act; sb += 32) {
        const int s = sb + lane;
        if (s < n_act) {
          const float wls = wsl_row[s];
          const float rs = (wls != wls) ? wsl_row[n1r7 + s] : ((wls > 0.0f) ? LSE_HREF : -INFINITY);
          mx = fmaxf(mx, rs);
        }
      }
      #pragma unroll
      for (int d = 16; d >= 1; d >>= 1) {
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, d));
      }
      float l_exact = 0.0f;
      for (int sb = 0; sb < n_act; sb += 32) {
        const int s = sb + lane;
        float my_wx = 0.0f;
        float l_raw = 0.0f;
        if (s < n_act && mx > -1e30f) {
          const float wls = wsl_row[s];
          const float rs = (wls != wls) ? wsl_row[n1r7 + s] : ((wls > 0.0f) ? LSE_HREF : -INFINITY);
          l_raw = (wls != wls) ? wsl_row[2 * n1r7 + s] : wls;
          my_wx = fast_exp2(rs - mx);
        }
        l_exact += l_raw * my_wx;
        const int chunk_end = (sb + 32 < n_act) ? 32 : (n_act - sb);
        for (int k = 0; k < chunk_end; ++k) {
          const float wx_s = __shfl_sync(0xffffffffu, my_wx, k);
          const float2 v = ws_row[(sb + k) * 32];
          z.x = fmaf(v.x, wx_s, z.x);
          z.y = fmaf(v.y, wx_s, z.y);
        }
      }
      #pragma unroll
      for (int d = 16; d >= 1; d >>= 1) {
        l_exact += __shfl_xor_sync(0xffffffffu, l_exact, d);
      }
      l_sum = l_exact;
    }
  }

  const float inv_l = 1.0f / l_sum;
  z.x *= inv_l;
  z.y *= inv_l;
  float ss = z.x * z.x + z.y * z.y;
  #pragma unroll
  for (int d = 16; d >= 1; d >>= 1) {
    ss += __shfl_xor_sync(0xffffffffu, ss, d);
  }
  const float rn = rsqrtf(ss * (1.0f / 64.0f) + 1e-5f);
  const unsigned out_bf16x2 = f2_to_bf16x2(z.x * rn * sig0, z.y * rn * sig1);
  reinterpret_cast<unsigned*>(p.out + wrow * 64)[lane] = out_bf16x2;
}

template <int SPLIT_C>
static void attn_merge_launch_t(const AttnParams& prm, int nrows, cudaStream_t st) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)((nrows + 3) / 4), 1u, 1u);
  cfg.blockDim = 128;
  cfg.dynamicSmemBytes = 0;
  cfg.stream = st;
  cudaLaunchAttribute attr = {};
  if (prm.dbg & 64) {
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, attn_merge_cuda<SPLIT_C, true>, prm, nrows));
  } else {
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, attn_merge_cuda<SPLIT_C, false>, prm, nrows));
  }
}

void attn_run(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq,
              torch::Tensor loc, torch::Tensor ksc, torch::Tensor vsc, torch::Tensor cos_t, torch::Tensor sin_t,
              torch::Tensor out, torch::Tensor ws, torch::Tensor wsl, torch::Tensor cnt, int64_t L, int64_t n_split,
              int64_t hq, int64_t hkv, int64_t page_shift, int64_t window, int64_t rope, double scale_log2,
              int64_t nstage, int64_t dbg, int64_t vm) {
  AttnParams prm;
  prm.qkv = reinterpret_cast<const unsigned short*>(qkv.data_ptr());
  prm.kc = reinterpret_cast<unsigned char*>(kc.data_ptr());
  prm.vc = reinterpret_cast<unsigned char*>(vc.data_ptr());
  prm.pt = pt.data_ptr<int>();
  prm.seq = seq.data_ptr<int>();
  prm.loc = reinterpret_cast<const long long*>(loc.data_ptr<int64_t>());
  prm.ksc = ksc.data_ptr<float>();
  prm.vsc = vsc.data_ptr<float>();
  prm.cos_t = cos_t.data_ptr<float>();
  prm.sin_t = sin_t.data_ptr<float>();
  prm.out = reinterpret_cast<unsigned short*>(out.data_ptr());
  prm.ws = ws.data_ptr<float>();
  prm.wsl = wsl.data_ptr<float>();
  prm.cnt = reinterpret_cast<unsigned*>(cnt.data_ptr<int>());
  prm.pt_stride = (int)pt.stride(0);
  prm.n_split = (int)n_split;
  prm.hq = (int)hq;
  prm.hkv = (int)hkv;
  prm.page_shift = (int)page_shift;
  prm.window = (int)window;
  prm.rope = (int)rope;
  prm.tmax = (int)cos_t.size(0);
  prm.scale_log2 = (float)scale_log2;
  prm.dbg = (int)dbg;
""",
    _DD74,
    r"""    if (xp == 20) attn_launch_t<8, 4, 23, true, false, 20>(prm, grid, st);
    else if (xp == 432) attn_launch_t<8, 4, 23, true, false, 432>(prm, grid, st);
    else TORCH_CHECK(false, "lab xp (full)");
    const int nrows = (int)pt.size(0) * (int)L * (int)hq;
    if (n_split == 17) attn_merge_launch_t<17>(prm, nrows, st);
    else if (n_split == 9) attn_merge_launch_t<9>(prm, nrows, st);
    else if (n_split == 16) attn_merge_launch_t<16>(prm, nrows, st);
    else if (n_split == 8) attn_merge_launch_t<8>(prm, nrows, st);
    else attn_merge_launch_t<0>(prm, nrows, st);
  }
}
""",
))


# ==== c6 fp8pv16 (wq-hab-attn-059 / attn-059): FP8 PV on the verify-full XP 432 route (v16f). Source patch of
# _cloud0039_src by okc/muse_attention_decode/c6_fp8pv16/make_f8.py (variant f8e).
_C6F8_HELPERS = "\n// ---- c6 fp8pv16: FP8 PV tile (P e4m3 A fragments in registers, V^T e4m3 K-major smem, 64B swizzle)\nDEVI unsigned e4x4(float a, float b, float c2, float d) {\n  return (unsigned)f2_to_e4m3x2(a, b) | ((unsigned)f2_to_e4m3x2(c2, d) << 16);\n}\n// p[32] (m64n64 accumulator order of one thread) -> 2 e4m3 k32 A fragments; slot 4c+i of k-half h' of fragment kq\n// holds key 32kq + 16h' + 8(i>>1) + 2c + (i&1) (the V^T buffer uses the same key order)\nDEVI void pack_p8(unsigned (&pa)[2][4], const float* p) {\n#pragma unroll\n  for (int kq = 0; kq < 2; ++kq) {\n    pa[kq][0] = e4x4(p[16 * kq + 0], p[16 * kq + 1], p[16 * kq + 4], p[16 * kq + 5]);\n    pa[kq][1] = e4x4(p[16 * kq + 2], p[16 * kq + 3], p[16 * kq + 6], p[16 * kq + 7]);\n    pa[kq][2] = e4x4(p[16 * kq + 8], p[16 * kq + 9], p[16 * kq + 12], p[16 * kq + 13]);\n    pa[kq][3] = e4x4(p[16 * kq + 10], p[16 * kq + 11], p[16 * kq + 14], p[16 * kq + 15]);\n  }\n}\ntemplate <bool F8, int NK, bool SLIDE = false, bool NOFENCE = false, bool FIRST_TILE = false, typename F, typename G = NoHook, typename H = NoHook>\nDEVI void wg_tile_f8(const unsigned long long kdesc0, const unsigned long long vdesc0, const unsigned (&qa)[2][4],\n                     float (&o)[32], float& m0r, float& m1r, float& l0r, float& l1r, const bool interior,\n                     const bool is_new, const int pos0, const int hi, const int wlo, const int jr0, const int jr1,\n                     const int c, const float sl2, F&& under_qk, G&& after_qk = G(), H&& under_pv = H()) {\n  if constexpr (!F8 || NK != 64) {\n    wg_tile_sc2<NK, SLIDE, NOFENCE, FIRST_TILE>(kdesc0, vdesc0, qa, o, m0r, m1r, l0r, l1r, interior, is_new, pos0, hi,\n                                                wlo, jr0, jr1, c, sl2, under_qk, after_qk, under_pv);\n  } else {\n  constexpr int NT = 8;\n  constexpr float LIM = 448.f;   // e4m3 max finite; every P of a thread row <= its partial row sum\n  // the same buffer address as the f16 descriptor, as K-major V^T [64 dims][64 B] with the 64B swizzle\n  const unsigned long long vd8 = (vdesc0 & 0x3FFFull) | (1ull << 16) | (32ull << 32) | (2ull << 62);\n  float s[32];\n  wg_fence();\n  wg_qk64_first(s, qa[0], kdesc0);\n  wg_qk64(s, qa[1], kdesc0 + 2, 1);\n  wg_commit();\n  under_qk();\n  wg_wait0();\n  after_qk();\n  if (!interior) {\n#pragma unroll\n    for (int nt = 0; nt < NT; ++nt) {\n#pragma unroll\n      for (int e = 0; e < 2; ++e) {\n        const int kk = nt * 8 + c * 2 + e;\n        bool w0, w1;\n        if (is_new) {\n          w0 = (kk < 8) && (kk <= jr0);\n          w1 = (kk < 8) && (kk <= jr1);\n        } else if constexpr (!SLIDE) {\n          w0 = w1 = (pos0 + kk < hi);\n        } else {\n          const int pos = pos0 + kk;\n          w0 = (pos < hi) && (pos >= wlo + jr0);\n          w1 = (pos < hi) && (pos >= wlo + jr1);\n        }\n        if (!w0) s[4 * nt + e] = -INFINITY;\n        if (!w1) s[4 * nt + 2 + e] = -INFINITY;\n      }\n    }\n  }\n  float p[32];\n  unsigned pa[2][4];\n  float t0 = 0.f, t1 = 0.f;\n  if constexpr (FIRST_TILE) {\n    float mx0 = -INFINITY, mx1 = -INFINITY;\n#pragma unroll\n    for (int nt = 0; nt < NT; ++nt) {\n      mx0 = fmaxf(mx0, fmaxf(s[4 * nt], s[4 * nt + 1]));\n      mx1 = fmaxf(mx1, fmaxf(s[4 * nt + 2], s[4 * nt + 3]));\n    }\n    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));\n    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));\n    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));\n    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));\n    m0r = (mx0 == -INFINITY) ? NEG_BIG : mx0 * sl2;\n    m1r = (mx1 == -INFINITY) ? NEG_BIG : mx1 * sl2;\n    const float nm0 = -m0r, nm1 = -m1r;\n#pragma unroll\n    for (int nt = 0; nt < NT; ++nt) {\n#pragma unroll\n      for (int e = 0; e < 2; ++e) {\n        p[4 * nt + e] = fast_exp2(fmaf(s[4 * nt + e], sl2, nm0));\n        p[4 * nt + 2 + e] = fast_exp2(fmaf(s[4 * nt + 2 + e], sl2, nm1));\n        t0 += p[4 * nt + e];\n        t1 += p[4 * nt + 2 + e];\n      }\n    }\n    pack_p8(pa, p);\n    l0r = t0;\n    l1r = t1;\n#pragma unroll\n    for (int i = 0; i < 32; ++i) o[i] = 0.f;\n    wg_fence();\n    wg_pv8(o, pa[0], vd8);\n    wg_pv8(o, pa[1], vd8 + 2);                         // keys 32..63: +32 B inside the 64 B swizzle row\n    wg_commit();\n    under_pv();\n    if constexpr (!NOFENCE) fence_async_smem();\n    wg_wait0();\n    return;\n  }\n  {\n    const float nm0 = -m0r, nm1 = -m1r;\n#pragma unroll\n    for (int nt = 0; nt < NT; ++nt) {\n#pragma unroll\n      for (int e = 0; e < 2; ++e) {\n        p[4 * nt + e] = fast_exp2(fmaf(s[4 * nt + e], sl2, nm0));\n        p[4 * nt + 2 + e] = fast_exp2(fmaf(s[4 * nt + 2 + e], sl2, nm1));\n        t0 += p[4 * nt + e];\n        t1 += p[4 * nt + 2 + e];\n      }\n    }\n  }\n  pack_p8(pa, p);\n  const bool bad = !(t0 <= LIM) || !(t1 <= LIM);\n  if (__any_sync(0xffffffffu, bad)) {\n    float mx0 = -INFINITY, mx1 = -INFINITY;\n#pragma unroll\n    for (int nt = 0; nt < NT; ++nt) {\n      mx0 = fmaxf(mx0, fmaxf(s[4 * nt], s[4 * nt + 1]));\n      mx1 = fmaxf(mx1, fmaxf(s[4 * nt + 2], s[4 * nt + 3]));\n    }\n    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));\n    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));\n    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));\n    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));\n    mx0 *= sl2;\n    mx1 *= sl2;\n    const float n0 = fmaxf(m0r, mx0), n1 = fmaxf(m1r, mx1);\n    const float a0 = fast_exp2(m0r - n0), a1 = fast_exp2(m1r - n1);\n    m0r = n0;\n    m1r = n1;\n    l0r *= a0;\n    l1r *= a1;\n#pragma unroll\n    for (int nd = 0; nd < 8; ++nd) {\n      o[4 * nd] *= a0;\n      o[4 * nd + 1] *= a0;\n      o[4 * nd + 2] *= a1;\n      o[4 * nd + 3] *= a1;\n    }\n    const float nm0 = -m0r, nm1 = -m1r;\n    t0 = 0.f;\n    t1 = 0.f;\n#pragma unroll\n    for (int nt = 0; nt < NT; ++nt) {\n#pragma unroll\n      for (int e = 0; e < 2; ++e) {\n        p[4 * nt + e] = fast_exp2(fmaf(s[4 * nt + e], sl2, nm0));\n        p[4 * nt + 2 + e] = fast_exp2(fmaf(s[4 * nt + 2 + e], sl2, nm1));\n        t0 += p[4 * nt + e];\n        t1 += p[4 * nt + 2 + e];\n      }\n    }\n    pack_p8(pa, p);\n  }\n  l0r += t0;\n  l1r += t1;\n  wg_fence();\n  wg_pv8(o, pa[0], vd8);\n  wg_pv8(o, pa[1], vd8 + 2);\n  wg_commit();\n  under_pv();\n  if constexpr (!NOFENCE) fence_async_smem();\n  wg_wait0();\n  }\n}\n\n"
_C6F8_TR = '\n      // c6 fp8pv16 (XP 432) transposer b: V(tc) fp8 ring rows (128B swizzle: chunk ^ (row & 7)) -> this head\'s V^T e4m3\n      // [64 dims][64 B keys] (64B swizzle) at the f16 buffer (tc & 1), keys in the P fragment order. Warp q owns dims\n      // 16q..16q+15: 2 ldmatrix.x4.trans (8 key blocks x 8 dim pairs, b16) give lane (g, c) keys 8kb+2c, +1 of dims\n      // 16q+2g, +1; one prmt per (key block pair, dim) gives the 4 slot bytes. Loads and stores are bank-conflict free\n      // (lanes with g >= 4 store the odd dim first).\n      const int f8l = i6 & 31, f8q = i6 >> 5;\n      const int f8chd = 4 * wg + f8q, f8g = f8l >> 2, f8sw = f8g >> 2;\n      unsigned f8src = smem_u32(ring + BN * KR) + (8 * (f8l >> 3) + (f8l & 7)) * 128 + ((f8chd ^ (f8l & 7)) << 4);\n      // transposer c: the 8 words go out by 2 stmatrix.x4 (lane (g, c) word pi = row g, bytes 4c..4c+3 of matrix pi);\n      // lane l addresses row r = l & 7 of matrix j = l >> 3: dim 16q + 2r + (r >> 2) (store 0, odd dims for r >= 4), chunk j ^ (r & 3)\n      unsigned f8dst = smem_u32(vh3 + wg * BN * 128) + (16 * f8q + 2 * (f8l & 7) + ((f8l >> 2) & 1)) * 64 + ((((f8l >> 3) ^ (f8l & 3))) << 4);\n      const unsigned f8sa = f8sw ? 0x7531u : 0x6420u, f8sb = f8sw ? 0x6420u : 0x7531u;\n      asm("" : "+r"(f8src), "+r"(f8dst));\n      auto tr8 = [&](int tc, int st_slot) {\n        const unsigned vt = f8dst + ((tc & 1) << 14);\n        const unsigned sb = f8src + st_slot * STG;\n        unsigned r8[8];\n        ldsm_x4_trans(r8, sb);\n        ldsm_x4_trans(r8 + 4, sb + 4096);\n        asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};" :: "r"(vt),\n                     "r"(prmt2(r8[0], r8[1], f8sa)), "r"(prmt2(r8[2], r8[3], f8sa)), "r"(prmt2(r8[4], r8[5], f8sa)), "r"(prmt2(r8[6], r8[7], f8sa)) : "memory");\n        asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};" :: "r"(vt ^ 64u),\n                     "r"(prmt2(r8[0], r8[1], f8sb)), "r"(prmt2(r8[2], r8[3], f8sb)), "r"(prmt2(r8[4], r8[5], f8sb)), "r"(prmt2(r8[6], r8[7], f8sb)) : "memory");\n      };\n'
_C6F8_WRAP = '      auto conv = [&](int tc, int slot) {\n        if constexpr (XP == 432) { if (tc < nt_past) tr8(tc, slot); else conv_o(tc, slot); }\n        else conv_o(tc, slot);\n      };\n      auto conv_past = [&](int tc, int st_slot) {\n        if constexpr (XP == 432) tr8(tc, st_slot);\n        else conv_past_o(tc, st_slot);\n      };\n'
def _c6f8_patch(src, tr=None, lim='448.f'):
    tr = _C6F8_TR if tr is None else tr
    def rep(s, a, b, n=1):
        assert s.count(a) == n, (a[:80], s.count(a))
        return s.replace(a, b)
    anchor = '// S[64 x 32] (+)= Q[64 x 32] (e4m3 regs) * K^T (32 keys, e4m3, K-major smem)\nDEVI void wg_qk32('
    src = rep(src, anchor, _C6F8_HELPERS.replace('LIM = 448.f;', 'LIM = ' + lim + ';') + anchor)
    src = rep(src, 'unsigned full_vdst_base = smem_u32(ring + BN * 128 + ld_row * 128 + ((ld_ch ^ ((ld_row & 1) << 2)) << 4));',
              'unsigned full_vdst_base = smem_u32(ring + BN * 128 + ld_row * 128 + ((ld_ch ^ ((!SLIDE && VM == 23 && XP == 432) ? (ld_row & 7) : ((ld_row & 1) << 2))) << 4));')
    i = src.index('    if constexpr (VM == 23) {\n      // ================= claude-attn VM 23')
    j = src.index('    if constexpr (VM == 6 || VM == 12) {', i)
    blk = src[i:j]
    blk = rep(blk, '      asm("" : "+r"(full_vsrc), "+r"(full_vb));\n', '      asm("" : "+r"(full_vsrc), "+r"(full_vb));\n' + tr)
    blk = rep(blk, '      auto conv = [&](int tc, int slot) {', '      auto conv_o = [&](int tc, int slot) {')
    blk = rep(blk, '      auto conv_past = [&](int tc, int st_slot) {', '      auto conv_past_o = [&](int tc, int st_slot) {')
    k = blk.index('      if constexpr (!SLIDE && (XP == 20 || XP == 432)) {')
    blk = blk[:k] + _C6F8_WRAP + blk[k:]
    k2 = blk.index('      } else {\n      if constexpr ((XP & 128) != 0 && (XP & 2048) == 0)', k)
    sub = blk[k:k2]
    assert sub.count('wg_tile_sc2<64, SLIDE') == 12, sub.count('wg_tile_sc2<64, SLIDE')
    sub = sub.replace('wg_tile_sc2<64, SLIDE', 'wg_tile_f8<(XP == 432), 64, SLIDE')
    blk = blk[:k] + sub + blk[k2:]
    return src[:i] + blk + src[j:]
_cloud0039_src = _c6f8_patch(_cloud0039_src)
_cloud0039_mod=None
def _cloud0039_build(full=True):
    global _cloud0039_mod
    assert full
    if _cloud0039_mod is None:
        _cloud0039_mod=load_inline(name='okc_c6f8_pv16_f8e',cpp_sources=_C5_DECL,cuda_sources=_cloud0039_src,
            functions=['attn_run'],extra_cuda_cflags=['-O3','-std=c++20','-Xptxas=-v'],verbose=False)
    return _cloud0039_mod
if torch.cuda.is_available(): _PAR_BUILDS.append(_cloud0039_build)

def _cloud0039_run(data, nstage=3, split=None, br=8, pdl=False, vm=23):
    cfg = data['config']; qkv = data['qkv'].contiguous(); pt = data['page_table']
    b, l, hq, hkv, d, page = [cfg[k] for k in ('batch', 'q_len', 'num_q_heads', 'num_kv_heads', 'head_dim', 'page_size')]
    ns = split if split is not None else max(1, min(triton.cdiv(pt.shape[1] * page, 64), 264 // (b * (hkv // 2))))
    # claude-attn-ilp (cand_wd): verify sliding -> XP 4 (attn-735 L2::128B hint); verify full -> XP 432 for batch >= 32
    # (attn-744 decoupled whole-row loader, NSTAGE 4, + attn-739 balanced splits) else XP 20 (attn-739 + attn-735)
    xp = 4 if cfg['window'] else (432 if b >= 16 else 20)
    bal = 0
    if (xp & 16) and split is None and not cfg['window'] and hkv == 2 and b <= 32 and ns == 264 // b and 264 - ns * b > 0:
        bal = ((264 - ns * b) << 16) | (b << 24)
        ns += 1
    nrows = b * l * hq
    ct, st = _rope_table(cfg['rope_theta'] or 500000., 64, qkv.device)
    out = torch.empty((b, l, hq * d), device=qkv.device, dtype=torch.bfloat16)
    ws = torch.empty((ns, nrows, 64), device=qkv.device, dtype=torch.float32)
    wsl = torch.empty((3 * ns, nrows), device=qkv.device, dtype=torch.float32)
    _cloud0039_build(not cfg['window']).attn_run(qkv, data['k_cache'], data['v_cache'], pt, data['seq_lens'], data['cache_loc'],
        data['k_scale'], data['v_scale'], ct, st, out, ws, wsl, pt, l, ns, hq, hkv, page.bit_length() - 1,
        cfg['window'], int(bool(cfg['rope_theta'])), cfg['sm_scale'] * LOG2E * cfg['qk_scale_factor'],
        nstage, 128 + (64 if pdl else 0) + bal, 1000 + xp)
    if cfg['window']:
        _merge[(triton.cdiv(nrows, br),)](qkv, out, ws, wsl, NROWS=nrows, HQ=hq, HKV=hkv, L=l,
            SPLIT=ns, BS=triton.next_power_of_2(ns), BR=br, EPS=RMS_EPS, PDL=pdl, launch_pdl=pdl, num_warps=4)
    return out

_cloud0039_prev=kernel_fn
def kernel_fn(data):
    if (_v12_route(data)=='c' and not data['config']['window']
        and not data['config']['rope_theta'] and data['config']['page_size']==1):
        return _cloud0039_run(data, pdl=True, vm=23)
    return _cloud0039_prev(data)

@triton.jit
def _c2350_r3_merge(qkv_ptr, out_ptr, ws_ptr, wsl_ptr,
                NROWS: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr, L: tl.constexpr,
                SPLIT: tl.constexpr, BS: tl.constexpr, BR: tl.constexpr, EPS: tl.constexpr, PDL: tl.constexpr):
    rr=tl.program_id(0)*BR+tl.arange(0,BR)
    ss=tl.arange(0,BS)
    dd=tl.arange(0,64)
    tok=rr//HQ; head=rr%HQ
    gate=tl.load(qkv_ptr+tok[:,None]*(2*HQ+2*HKV)*64+(HQ+2*HKV)*64+head[:,None]*64+dd[None,:],
                 mask=(rr<NROWS)[:,None],other=0.).to(tl.float32)
    sig=tl.sigmoid(gate)
    if PDL:
        tl.extra.cuda.gdc_wait()
    # [split,row,dim], summed across split with a single output owner.
    aa=tl.load(ws_ptr+ss[:,None,None]*NROWS*64+rr[None,:,None]*64+dd[None,None,:],
               mask=(ss<SPLIT)[:,None,None]&(rr<NROWS)[None,:,None],other=0.)
    ll=tl.load(wsl_ptr+ss[:,None]*NROWS+rr[None,:],
               mask=(ss<SPLIT)[:,None]&(rr<NROWS)[None,:],other=0.)
    z=tl.sum(aa,0); l=tl.sum(ll,0)
    if tl.max(((l!=l)&(rr<NROWS)).to(tl.int32),0)>0:   # claude-attn-fix lseunb: a flagged partial (outside the fixed-reference window): exact pass
        mx=tl.full([BR],float("-inf"),tl.float32)
        for sx in range(SPLIT):
            lx=tl.load(wsl_ptr+sx*NROWS+rr,mask=(rr<NROWS),other=0.,volatile=True)
            mx=tl.maximum(mx,tl.where(lx!=lx,tl.load(wsl_ptr+SPLIT*NROWS+sx*NROWS+rr,mask=(rr<NROWS),other=0.),tl.where(lx>0,16.0,float("-inf"))))
        z=tl.zeros([BR,64],tl.float32); l=tl.zeros([BR],tl.float32)
        for sx in range(SPLIT):
            lx=tl.load(wsl_ptr+sx*NROWS+rr,mask=(rr<NROWS),other=0.,volatile=True)
            wx=tl.exp2(tl.where(lx!=lx,tl.load(wsl_ptr+SPLIT*NROWS+sx*NROWS+rr,mask=(rr<NROWS),other=0.),tl.where(lx>0,16.0,float("-inf")))-mx)
            l+=tl.where(lx!=lx,tl.load(wsl_ptr+2*SPLIT*NROWS+sx*NROWS+rr,mask=(rr<NROWS),other=0.),lx)*wx
            ax=tl.load(ws_ptr+sx*NROWS*64+rr[:,None]*64+dd[None,:],mask=(rr<NROWS)[:,None],other=0.,volatile=True)
            z+=ax*wx[:,None]
    o=z/l[:,None]
    rn=tl.rsqrt(tl.sum(o*o,1)/64+EPS)
    tl.store(out_ptr+rr[:,None]*64+dd[None,:],(o*rn[:,None]*sig).to(tl.bfloat16),
              mask=(rr<NROWS)[:,None])
_cloud0054_prev=kernel_fn
def kernel_fn(data):
    c=data['config']
    if (c['batch'] in (1,2) and c['q_len']==8 and not c['window'] and not c['rope_theta']
        and c['num_q_heads']==16 and c['num_kv_heads']==2 and c['head_dim']==64
        and c['page_size']==1 and data['page_table'].shape[1]>=(65536 if c['batch']==1 else 8192)):
        return _r3_run(data,stages=2,split=128 if c['batch']==1 else 64)
    return _cloud0054_prev(data)


# ==== research-attn attn-1341: decode full (B >= 8) R4 producer with the attn-804/1188 per-CTA page-index bucket sort ====
# The sort hunks of codex_parity/sort_candidate_v2.py (sha ebba9c63) applied to this base's own R4 source (its LSE
# contract is unchanged). Only the R4 producer differs; the merge and every other route are the base's.
_R4S_SRC = ''.join((
    r"""#ifndef LSE_REF
#define LSE_REF 56.0f  // claude-attn-fix lsefix: partial sums kept at 2^(m - 56), not 2^m (FP32 overflow at logit ~83 otherwise)
#endif

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
// ---- fused gated attention decode (one launch per call). No torch deps here.
// CTA = (split s, request b, kv-head pair hg). 256 threads = 8 warps.
//   warp w: local kv head hh = w & 1; decode (L=1): key slice ks = w >> 1 (4 slices of 16 keys per 64-key tile);
//   verify (L=8): row half rh = (w >> 1) & 1 (tokens 4rh..4rh+3), key half kh = w >> 2 (32 keys per tile).
// Tiles of 64 keys: K and V rows of both kv heads (128 B each) land in a 4-stage cp.async ring (fp8),
// V is converted once per tile to an f16 buffer (ldmatrix.trans for the PV B operand).
// QK: mma m16n8k32 e4m3 (queries rounded to E4M3 after RMS-norm/RoPE, as FA3 does), PV: mma m16n8k16 f16.
// The block's new tokens are one extra tile written from registers (also stored to the cache).
// Combine: every partial is scaled to the logit-0 reference (|logit| <= ~47 since q and k are RMS-normed),
// merged across warps in smem, added into an fp32 workspace with atomics; the last CTA of (b, hg) finishes
// o / l -> rmsnorm -> * sigmoid(gate) -> bf16 and re-zeroes the workspace.

#define DEVI __device__ __forceinline__

struct AttnParams {
  const unsigned short* qkv;   // bf16 bits [B*L, (2*hq + 2*hkv) * 64]
  unsigned char* kc;           // e4m3 [rows, hkv * 64]
  unsigned char* vc;
  const int* pt;               // [B, pt_stride]
  const int* seq;              // [B]
  const long long* loc;        // [B*L]
  const float* ksc;
  const float* vsc;
  const float* cos_t;          // [tmax, 32]
  const float* sin_t;
  unsigned short* out;         // bf16 [B*L, hq * 64]
  float* ws;                   // [B*L*hq*64]
  float* wsl;                  // [B*L*hq]
  unsigned* cnt;               // [B * hkv/2]
  int pt_stride, n_split, hq, hkv, page_shift, window, rope, tmax;
  float scale_log2;            // sm_scale * log2(e) * qk_scale_factor (k_scale applied in-kernel)
  int dbg;                     // lab ablations: 1 no q math, 2 no tile compute, 4 no combine, 8 no new tokens
  unsigned bucket_mul4;
};
constexpr int MAX_SORT_KEYS = 7680;

constexpr int HD = 64;
""",
    _DD46,
    r"""  constexpr bool SORT_PT = (L == 1 && VM == 1 && VLOOK);
  constexpr bool IDXS = (L != 1) ? (VM >= 4) : (VM == 1 && !SORT_PT);
  constexpr int IDXD = 8, IDXL = NSTAGE;
  int* idxr = reinterpret_cast<int*>(newst + 2 * NEWROWS * KR);    // [IDXD][BN]
  int* s_idx = reinterpret_cast<int*>(qs + 2 * HROWS * 64);
  unsigned* s_cnt = reinterpret_cast<unsigned*>(s_idx + MAX_SORT_KEYS);
""",
    _DD31,
    _DD47,
    r"""  if constexpr (SORT_PT) {
#pragma unroll
    for (int t = 0; t < NSTAGE - 1; ++t) {
      r0[t] = row_of(t, kl);
      r1[t] = row_of(t, kl + BN / 2);
    }
  } else if constexpr (!IDXS) {
#pragma unroll
    for (int t = 0; t < NSTAGE - 1; ++t) {
      r0[t] = row_of(t, kl);
""",
    _DD48,
    r"""  const int sort_lo = lo + (NSTAGE - 1) * BN;
  const int n_sort = (SORT_PT && hi > sort_lo) ? (hi - sort_lo) : 0;
  if constexpr (SORT_PT) {
    if (tid < 64) reinterpret_cast<uint4*>(s_cnt)[tid] = make_uint4(0u, 0u, 0u, 0u);
    if (tid < BN && nt_past > NSTAGE - 1) s_idx[(nt_past - (NSTAGE - 1) - 1) * BN + tid] = 0;
  }
  __syncthreads();
  if constexpr (SORT_PT) {
    if (n_sort > 0) {
      const int* ptb_s = ptb + sort_lo;
      const unsigned sc_base = smem_u32(s_cnt);
      const unsigned si_base = smem_u32(s_idx);
      int base = 0;
      for (; base + 8 * NTHR <= n_sort; base += 8 * NTHR) {
        int pg[8];
#pragma unroll
        for (int u = 0; u < 8; ++u) pg[u] = __ldg(ptb_s + base + u * NTHR + tid);
#pragma unroll
        for (int u = 0; u < 8; ++u) {
          const unsigned bk_off = __umulhi((unsigned)pg[u], p.bucket_mul4) & 0x3fcu;
          atomicAdd(reinterpret_cast<unsigned*>( reinterpret_cast<char*>(s_cnt) + bk_off ), 1u);
        }
      }
      if (base < n_sort) {
        int pg[8];
#pragma unroll
        for (int u = 0; u < 8; ++u) {
          const int idx = base + u * NTHR + tid;
          pg[u] = (idx < n_sort) ? __ldg(ptb_s + idx) : -1;
        }
#pragma unroll
        for (int u = 0; u < 8; ++u) {
          if (pg[u] >= 0) {
            const unsigned bk_off = __umulhi((unsigned)pg[u], p.bucket_mul4) & 0x3fcu;
            atomicAdd(reinterpret_cast<unsigned*>( reinterpret_cast<char*>(s_cnt) + bk_off ), 1u);
          }
        }
      }
      __syncthreads();
      if (tid < 32) {
        uint4 v0 = reinterpret_cast<const uint4*>(s_cnt)[2 * tid];
        uint4 v1 = reinterpret_cast<const uint4*>(s_cnt)[2 * tid + 1];
        unsigned s0 = 0u, s1 = v0.x, s2 = s1 + v0.y, s3 = s2 + v0.z;
        unsigned s4 = s3 + v0.w, s5 = s4 + v1.x, s6 = s5 + v1.y, s7 = s6 + v1.z;
        unsigned tot = s7 + v1.w, scan = tot;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
          unsigned n = __shfl_up_sync(0xffffffffu, scan, off);
          if (tid >= off) scan += n;
        }
        unsigned bo = si_base + ((scan - tot) << 2);
        reinterpret_cast<uint4*>(s_cnt)[2 * tid] = make_uint4(bo + (s0 << 2), bo + (s1 << 2), bo + (s2 << 2), bo + (s3 << 2));
        reinterpret_cast<uint4*>(s_cnt)[2 * tid + 1] = make_uint4(bo + (s4 << 2), bo + (s5 << 2), bo + (s6 << 2), bo + (s7 << 2));
      }
      __syncthreads();
      base = 0;
      for (; base + 8 * NTHR <= n_sort; base += 8 * NTHR) {
        int pg[8];
        unsigned dst[8];
#pragma unroll
        for (int u = 0; u < 8; ++u) pg[u] = __ldg(ptb_s + base + u * NTHR + tid);
#pragma unroll
        for (int u = 0; u < 8; ++u) {
          const unsigned bk_addr = sc_base + (__umulhi((unsigned)pg[u], p.bucket_mul4) & 0x3fcu);
          asm volatile("atom.shared.add.u32 %0, [%1], 4;" : "=r"(dst[u]) : "r"(bk_addr));
        }
#pragma unroll
        for (int u = 0; u < 8; ++u) {
          asm volatile("st.shared.b32 [%0], %1;" :: "r"(dst[u]), "r"(pg[u]) : "memory");
        }
      }
      if (base < n_sort) {
        int pg[8];
        unsigned dst[8];
#pragma unroll
        for (int u = 0; u < 8; ++u) {
          const int idx = base + u * NTHR + tid;
          pg[u] = (idx < n_sort) ? __ldg(ptb_s + idx) : -1;
        }
#pragma unroll
        for (int u = 0; u < 8; ++u) {
          if (pg[u] >= 0) {
            const unsigned bk_addr = sc_base + (__umulhi((unsigned)pg[u], p.bucket_mul4) & 0x3fcu);
            asm volatile("atom.shared.add.u32 %0, [%1], 4;" : "=r"(dst[u]) : "r"(bk_addr));
          }
        }
#pragma unroll
        for (int u = 0; u < 8; ++u) {
          if (pg[u] >= 0) {
            asm volatile("st.shared.b32 [%0], %1;" :: "r"(dst[u]), "r"(pg[u]) : "memory");
          }
        }
      }
      __syncthreads();
    }
  }
""",
    _DD5,
    _DD32,
    r"""    unsigned stg_cur = 0;
    for (int t = 0; t < n_tiles; ++t) {
      cp_wait<NSTAGE - 2>();
      __syncthreads();
      unsigned stg_iss = (stg_cur == 0) ? (NSTAGE - 1) * STAGE : stg_cur - STAGE;
      if constexpr (VLOOK) stg_iss = __shfl_sync(0xffffffffu, stg_iss, 0);
      if constexpr (SORT_PT) {
        const int tn = t + NSTAGE - 1;
        if (tn < nt_past) {
          int raw0, raw1;
          asm volatile("ld.shared.b32 %0, [%2];\n\tld.shared.b32 %1, [%2+64];\n"
                       : "=r"(raw0), "=r"(raw1) : "r"(smem_u32(s_idx + (tn - (NSTAGE - 1)) * BN + kl)));
          const int posa = lo + tn * BN + kl, posb = posa + BN / 2;
          const bool va = posa < hi, vb = posb < hi;
          const int ra = (va && raw0 >= 0) ? raw0 : 0;
          const int rb = (vb && raw1 >= 0) ? raw1 : 0;
          const unsigned dk0 = smem_u32(ring) + stg_iss;
          const unsigned dv = dk0 + BN * KR + part * 16;
          cp_async16(dk0 + kl * KR + part * 16, kc_base + (size_t)ra * row_w, va);
          cp_async16(dk0 + (kl + BN / 2) * KR + part * 16, kc_base + (size_t)rb * row_w, vb);
          cp_async16(dv + kl * KR, vc_base + (size_t)ra * row_w, va);
          cp_async16(dv + (kl + BN / 2) * KR, vc_base + (size_t)rb * row_w, vb);
        }
        cp_commit();
      } else if constexpr (IDXS) {
""",
    _DD49,
    r"""template <int L, int NSTAGE, int VM, bool VLOOK = false>
constexpr int attn_smem_bytes() {
  if (VM >= 3) return 1024 + NSTAGE * BN * 128 * 2 + ((VM == 4 || VM == 6) ? 2 : 1) * 2 * BN * 128 + 2 * L * 8 * 64 + 2 * 16 * 128
                      + (VM >= 4 ? 8 * BN * 4 : 0) + (VM == 6 ? 8 * BN * 4 : 0);
  if (L == 1 && VM == 1 && VLOOK) return NSTAGE * STAGE + 2 * 16 * 64 + MAX_SORT_KEYS * 4 + 256 * 4;
  return NSTAGE * STAGE + 2 * ((L == 1) ? 16 : L * 8) * 64 + 2 * ((L == 1) ? 16 : (VM == 0 ? 64 : 16)) * KROW
         + ((L != 1 && VM != 0) ? BN * VROW : 0) + ((L == 1 && VM == 1) ? 8 * BN * 4 : 0);
}

template <int L, int NS, int VM, bool VLOOK = false, bool FAST_PRO = false>
static void attn_launch_t(const AttnParams& prm, dim3 grid, cudaStream_t st) {
  constexpr int smem = attn_smem_bytes<L, NS, VM, VLOOK>();
""",
    _DD50,
    r"""  int64_t total_pages = std::max<int64_t>(kc.size(0), 256) + 1;
  prm.bucket_mul4 = (unsigned)((1024ULL << 32) / (uint64_t)total_pages);
  dim3 grid((unsigned)n_split, (unsigned)pt.size(0), (unsigned)(hkv / 2));
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  const int64_t max_per = ((pt.size(1) + n_split - 1) / n_split + BN - 1) / BN * BN;
  if (window > 0) {
    if (pt.size(0) >= 32) attn_launch_t<1, 3, 1, false, true>(prm, grid, st);
    else attn_launch_t<1, 3, 1, false, false>(prm, grid, st);
  } else if (page_shift == 0 && max_per <= MAX_SORT_KEYS + (3 - 1) * BN) {
    attn_launch_t<1, 3, 1, true, false>(prm, grid, st);
  } else {
    attn_launch_t<1, 3, 1, false, false>(prm, grid, st);
  }

}

""",
))
_r4s_mod = None
def _r4s_build():
    global _r4s_mod
    if _r4s_mod is None:
        os.environ.setdefault('TORCH_CUDA_ARCH_LIST', '9.0a')
        _r4s_mod = load_inline(name='okc_research_attn_r4sort_v1', cpp_sources=_R4_DECL,
                               cuda_sources=_R4S_SRC, functions=['attn_run'],
                               extra_cuda_cflags=['-O3', '-std=c++20', '-Xptxas=-v'], verbose=False)
    return _r4s_mod

def _r4s_run(data):
    global _r4_mod
    keep = _r4_build()
    _r4_mod = _r4s_build()
    try:
        return _r4_run(data)
    finally:
        _r4_mod = keep

_r4s_parent = kernel_fn
def kernel_fn(data):
    cfg = data['config']
    if (cfg['q_len'] == 1 and not cfg['window'] and cfg['batch'] >= 8 and cfg['page_size'] == 1
            and data['qkv'].is_contiguous()
            and _use_cuda(cfg, data['page_table'].shape[1] * cfg['page_size'])):
        return _r4s_run(data)
    return _r4s_parent(data)

if torch.cuda.is_available(): _PAR_BUILDS.append(_r4s_build)


# ==== attn-stacker v22 (attn-012): decode full B 8..32, length-balanced split, compact per-CTA workspace.
# lab_tail (20261027T132027Z-box-sh-56456): equal request lengths at the same total keys run d16f 2.8% / d32f 3.7%
# faster; R4S gives every request the same split, so the longest request's CTAs set the time. Here CTA c of
# C = split * B serves request b at slot s: 1 + floor((C - B) * n_b / N) CTAs (+1 by largest remainder, ties to the
# lower index), capped at 2 * split. Every CTA computes the same table from seq_lens in one warp (graph-safe, no host
# sync); CTA c writes its partials to ws[c]; the merge recomputes the table and sums ws[start_b .. start_b + S_b).
_R4C_REPL = (
    (r"""  float* slab = p.ws + (size_t)blockIdx.x * gridDim.y * L * p.hq * HD;
  float* slab_l = p.wsl + (size_t)blockIdx.x * gridDim.y * L * p.hq;
""", r"""  int bal_s = -1, bal_b = -1, bal_n = 1;
  const int bal_c = (int)blockIdx.x;
  {
    const int nB = p.n_split, nC = (int)gridDim.x, nC2 = nC - nB, cap = 2 * ((nC + nB - 1) / nB);
    const int ln = threadIdx.x & 31;
    const unsigned nb = ln < nB ? (unsigned)max(__ldg(p.seq + ln), 0) : 0u;
    unsigned nsum = nb;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) nsum += __shfl_xor_sync(0xffffffffu, nsum, o);
    const unsigned nn = nsum > 0u ? nsum : 1u;
    const unsigned qn = (unsigned)nC2 * nb;               // host routes only when split * B * max_len < 2^32
    const unsigned fl = qn / nn, rm = qn - fl * nn;
    unsigned fsum = fl;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) fsum += __shfl_xor_sync(0xffffffffu, fsum, o);
    const int nR = nC2 - (int)fsum;
    int rank = 0;
#pragma unroll
    for (int j = 0; j < 32; ++j) {
      const unsigned rj = __shfl_sync(0xffffffffu, rm, j);
      rank += (j < nB && j != ln && (rj > rm || (rj == rm && j < ln))) ? 1 : 0;
    }
    const int sb = ln < nB ? min(1 + (int)fl + (rank < nR ? 1 : 0), cap) : 0;
    int inc = sb;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int t = __shfl_up_sync(0xffffffffu, inc, o);
      if (ln >= o) inc += t;
    }
    const unsigned hit = __ballot_sync(0xffffffffu, ln < nB && inc > bal_c);
    if (hit != 0u) {
      const int bl = __ffs(hit) - 1;
      const int inc_b = __shfl_sync(0xffffffffu, inc, bl), sb_b = __shfl_sync(0xffffffffu, sb, bl);
      bal_b = bl; bal_n = sb_b; bal_s = bal_c - (inc_b - sb_b);
    }
  }
  if (bal_b < 0) return;
  float* slab = p.ws + ((size_t)bal_c - (size_t)bal_b) * L * p.hq * HD;     // rows b * hq + r -> ws[c][r]
  float* slab_l = p.wsl + ((size_t)bal_c - (size_t)bal_b) * L * p.hq;
"""),
    ("  const int s = blockIdx.x;\n  const int b = blockIdx.y;\n", "  const int s = bal_s;\n  const int b = bal_b;\n"),
    ("  const int past_splits = p.n_split;\n", "  const int past_splits = bal_n;\n"),
    ("  const int n_sort = (SORT_PT && hi > sort_lo) ? (hi - sort_lo) : 0;\n",
     "  const int n_sort = (SORT_PT && hi > sort_lo) ? min(hi - sort_lo, MAX_SORT_KEYS) : 0;   // clamp: rest unsorted\n"),
    ("    if (tid < BN && nt_past > NSTAGE - 1) s_idx[(nt_past - (NSTAGE - 1) - 1) * BN + tid] = 0;\n",
     "    if (tid < BN && nt_past > NSTAGE - 1 && (nt_past - NSTAGE) * BN < MAX_SORT_KEYS) s_idx[(nt_past - (NSTAGE - 1) - 1) * BN + tid] = 0;\n"),
    (r"""          int raw0, raw1;
          asm volatile("ld.shared.b32 %0, [%2];\n\tld.shared.b32 %1, [%2+64];\n"
                       : "=r"(raw0), "=r"(raw1) : "r"(smem_u32(s_idx + (tn - (NSTAGE - 1)) * BN + kl)));
          const int posa = lo + tn * BN + kl, posb = posa + BN / 2;
""", r"""          int raw0, raw1;
          const int posa = lo + tn * BN + kl, posb = posa + BN / 2;
          if ((tn - (NSTAGE - 1)) * BN < n_sort) {
            asm volatile("ld.shared.b32 %0, [%2];\n\tld.shared.b32 %1, [%2+64];\n"
                         : "=r"(raw0), "=r"(raw1) : "r"(smem_u32(s_idx + (tn - (NSTAGE - 1)) * BN + kl)));
          } else {
            raw0 = posa < hi ? __ldg(ptb + posa) : -1;
            raw1 = posb < hi ? __ldg(ptb + posb) : -1;
          }
"""),
    ("  const int64_t max_per = ((pt.size(1) + n_split - 1) / n_split + BN - 1) / BN * BN;\n",
     "  const int64_t max_per = 0;   // balanced split: the producer clamps the sort to MAX_SORT_KEYS\n"),
    ("  dim3 grid((unsigned)n_split, (unsigned)pt.size(0), (unsigned)(hkv / 2));\n",
     "  prm.n_split = (int)pt.size(0);   // v24: n_split carries B; the flat grid has n_split (C) CTAs\n"
     "  dim3 grid((unsigned)n_split, 1u, (unsigned)(hkv / 2));\n"),
)
_R4C_SRC = _R4S_SRC
for _a, _b in _R4C_REPL:
    assert _R4C_SRC.count(_a) == 1, _a[:70]
    _R4C_SRC = _R4C_SRC.replace(_a, _b)
_r4c_mod = None
def _r4c_build():
    global _r4c_mod
    if _r4c_mod is None:
        os.environ.setdefault('TORCH_CUDA_ARCH_LIST', '9.0a')
        _r4c_mod = load_inline(name='okc_attnstk_r4bal_v4', cpp_sources=_R4_DECL,
                               cuda_sources=_R4C_SRC, functions=['attn_run'],
                               extra_cuda_cflags=['-O3', '-std=c++20', '-Xptxas=-v'], verbose=False)
    return _r4c_mod

@triton.jit
def _r4c_merge(Q, KC, VC, LOC, SEQ, KS, VS, CO, SI, WS, WL, OUT,
               HQ:tl.constexpr,HKV:tl.constexpr,B:tl.constexpr,S:tl.constexpr,BB:tl.constexpr,BS:tl.constexpr,
               SCALE:tl.constexpr,PDL:tl.constexpr,TMAX:tl.constexpr,ROPE:tl.constexpr):
    # _r4_merge_new with the producer's balanced table: request b's partials are ws[start_b .. start_b + S_b)
    hr=tl.program_id(0);b=hr//HQ;qh=hr%HQ;h=qh//8
    d=tl.arange(0,64);qw:tl.constexpr=(2*HQ+2*HKV)*64
    ksc=tl.load(KS);vsc=tl.load(VS)
    qi=tl.load(Q+b*qw+qh*64+d).to(tl.float32)
    ki=tl.load(Q+b*qw+HQ*64+h*64+d).to(tl.float32)
    rnq=tl.rsqrt(tl.sum(qi*qi,0)/64+1e-5);rnk=tl.rsqrt(tl.sum(ki*ki,0)/64+1e-5)
    if ROPE:
        seq=tl.load(SEQ+b)
        qp=tl.load(Q+b*qw+qh*64+(d^1)).to(tl.float32)
        kp=tl.load(Q+b*qw+HQ*64+h*64+(d^1)).to(tl.float32)
        co=tl.load(CO+tl.minimum(seq,TMAX-1)*32+d//2);si=tl.load(SI+tl.minimum(seq,TMAX-1)*32+d//2)
        sign=tl.where(d%2==0,-1.,1.)
        q=((qi*rnq)*co+sign*(qp*rnq)*si).to(tl.float8e4nv).to(tl.float32)
        k=(((ki*rnk)*co+sign*(kp*rnk)*si)/ksc).to(tl.float8e4nv)
    else:
        q=(qi*rnq).to(tl.float8e4nv).to(tl.float32)
        k=(ki*rnk/ksc).to(tl.float8e4nv)
    vi=tl.load(Q+b*qw+(HQ+HKV)*64+h*64+d).to(tl.float32)
    v=(vi/vsc).to(tl.float8e4nv)
    loc=tl.load(LOC+b)
    tl.store(KC+loc*HKV*64+h*64+d,k,mask=qh%8==0)
    tl.store(VC+loc*HKV*64+h*64+d,v,mask=qh%8==0)
    weight=tl.exp2(tl.sum(q*k.to(tl.float32),0)*ksc*SCALE)
    anew=weight*v.to(tl.float32)*vsc
    gate=tl.load(Q+b*qw+(HQ+2*HKV)*64+qh*64+d).to(tl.float32)
    j=tl.arange(0,BB)
    n=tl.maximum(tl.load(SEQ+j,mask=j<B,other=0),0).to(tl.int64)
    nn=tl.maximum(tl.sum(n,0),1)
    C2:tl.constexpr=S-B   # v24: S = C, the flat grid size
    qn=n*C2
    fl=qn//nn
    rm=qn-fl*nn
    nR=C2-tl.sum(fl,0)
    gt=((rm[None,:]>rm[:,None])|((rm[None,:]==rm[:,None])&(j[None,:]<j[:,None])))&(j[None,:]<B)&(j[None,:]!=j[:,None])
    rank=tl.sum(gt.to(tl.int32),1)
    sb=tl.where(j<B,tl.minimum(1+fl.to(tl.int32)+(rank<nR).to(tl.int32),2*((S+B-1)//B)),0)
    inc=tl.cumsum(sb,0)
    nb_=tl.sum(tl.where(j==b,sb,0),0)
    st=tl.sum(tl.where(j==b,inc-sb,0),0)
    if PDL: tl.extra.cuda.gdc_wait()
    s=tl.arange(0,BS)
    ok=s<nb_
    old=tl.load(WS+((st+s)[:,None]*HQ+qh)*64+d[None,:],ok[:,None],0)
    den=tl.load(WL+(st+s)*HQ+qh,ok,0)
    val=(tl.sum(old,0)+anew * 1.3877787807814457e-17)/(tl.sum(den,0)+weight * 1.3877787807814457e-17)
    val=val*tl.rsqrt(tl.sum(val*val,0)/64+1e-5)*tl.sigmoid(gate)
    tl.store(OUT+hr*64+d,val.to(tl.bfloat16))

R4C_CTAS = 330   # pi-b6-2 r4c330 1273d9de; 3 CTAs/SM (61.5 KB smem each) x 132 SMs
def _r4c_run(data, split=None, pdl=True):
    cfg = data['config']; qkv = data['qkv']; pt = data['page_table']
    b, hq, hkv, page = cfg['batch'], cfg['num_q_heads'], cfg['num_kv_heads'], cfg['page_size']
    ns = split if split is not None else _cuda_plan(cfg, pt.shape[1] * page)[0]
    nc = R4C_CTAS if ns == R4C_CTAS // b else ns * b   # flat grid: every SM 3 CTAs on long contexts
    co, si = _rope_table(cfg['rope_theta'] or 500000., 64, qkv.device)
    out = torch.empty((b, 1, hq * 64), device=qkv.device, dtype=torch.bfloat16)
    ws = torch.empty((nc * hq, 64), device=qkv.device, dtype=torch.float32)
    wl = torch.empty((nc * hq,), device=qkv.device, dtype=torch.float32)
    scale = cfg['sm_scale'] * LOG2E * cfg['qk_scale_factor']
    _r4c_build().attn_run(qkv, data['k_cache'], data['v_cache'], pt, data['seq_lens'], data['cache_loc'],
                      data['k_scale'], data['v_scale'], co, si, out, ws, wl, pt, 1, nc, hq, hkv,
                      page.bit_length()-1, cfg['window'], int(bool(cfg['rope_theta'])), scale,
                      3, 128 * int(pdl), 1)
    _r4c_merge[(b * hq,)](qkv, data['k_cache'], data['v_cache'], data['cache_loc'], data['seq_lens'],
                        data['k_scale'], data['v_scale'], co, si, ws, wl, out, HQ=hq, HKV=hkv,
                        B=b, S=nc, BB=triton.next_power_of_2(b), BS=triton.next_power_of_2(2 * triton.cdiv(nc, b)), SCALE=scale,
                        PDL=pdl, TMAX=ROPE_POSITIONS, ROPE=bool(cfg['rope_theta']), num_warps=4, launch_pdl=pdl)
    return out

_r4c_parent = kernel_fn
def kernel_fn(data):
    cfg = data['config']
    if (cfg['q_len'] == 1 and not cfg['window'] and 8 <= cfg['batch'] <= 32 and cfg['page_size'] == 1
            and cfg['num_kv_heads'] == 2 and cfg['num_q_heads'] == 16 and data['qkv'].is_contiguous()
            and data['page_table'].shape[1] * 400 < (1 << 32)
            and _use_cuda(cfg, data['page_table'].shape[1] * cfg['page_size'])):
        return _r4c_run(data)
    return _r4c_parent(data)

if torch.cuda.is_available(): _PAR_BUILDS.append(_r4c_build)


# ==== research-attn in-job paired A/B lab (import time; prints one "[ablab]" JSON line) ====
# A = the parent kernel_fn (the base), B = this file's kernel_fn. Same process, same GPU, same window: every draw gets
# fresh inputs copied into static buffers, both arms are CUDA graphs, replayed ABBA with a 256 MB READ flush before
# each replay (as the judge). Ratio per draw = median(A)/median(B); reported: geomean over draws and its spread.
def _ablab_inputs(batch, ctx, layer, q_len, seed, dev="cuda"):
    g = torch.Generator(device=dev).manual_seed(seed)
    hq, hkv, D = 16, 2, 64
    spread = 0.075 if batch > 1 else 0.0
    u = torch.rand((batch,), generator=g, device=dev)
    seq = (ctx * (1 + spread * (2 * u - 1))).long().clamp(1, math.ceil(ctx * (1 + spread)))
    longest = math.ceil(ctx * (1 + spread))
    max_pages = longest + q_len
    total = batch * max_pages
    perm = torch.randperm(total, generator=g, device=dev).to(torch.int32)
    pt = torch.full((batch, max_pages), -1, dtype=torch.int32, device=dev)
    per = (seq + q_len).tolist()
    o = 0
    for b in range(batch):
        pt[b, :per[b]] = perm[o:o + per[b]]; o += per[b]
    kc = (torch.randn((total, 1, hkv, D), generator=g, device=dev)).to(torch.float8_e4m3fn)
    vc = (torch.randn((total, 1, hkv, D), generator=g, device=dev)).to(torch.float8_e4m3fn)
    qkv = (torch.randn((batch, q_len, (2 * hq + 2 * hkv) * D), generator=g, device=dev) * 2).to(torch.bfloat16)
    pos = (seq[:, None] + torch.arange(q_len, device=dev)).reshape(-1)
    loc = torch.gather(pt.long(), 1, pos.view(batch, q_len)).reshape(-1)
    cs = (seq + q_len).to(torch.int32)
    cu = torch.arange(0, batch * q_len + 1, q_len, dtype=torch.int32, device=dev)
    win = 2048 if layer == "sliding" else 0
    return {"qkv": qkv, "positions": pos, "cache_loc": loc, "cache_seqlens": cs, "cu_seqlens_q": cu,
            "scheduler_metadata": None, "k_cache": kc, "v_cache": vc,
            "k_scale": torch.tensor(1.0, device=dev), "v_scale": torch.tensor(1.0, device=dev),
            "page_table": pt, "seq_lens": seq.to(torch.int32),
            "config": {"batch": batch, "q_len": q_len, "num_q_heads": hq, "num_kv_heads": hkv, "head_dim": D,
                       "page_size": 1, "window": win, "rope_theta": 500000.0 if win else 0.0,
                       "qk_scale_factor": 5.473, "sm_scale": 0.125, "kv_scale": 1.0}}


def _ablab(cases, fa, fb, draws=12, reps=3):
    flush = torch.zeros(64 * 1024 * 1024, dtype=torch.float32, device="cuda")
    res = {}
    for (batch, ctx, layer, q_len) in cases:
        static = _ablab_inputs(batch, ctx, layer, q_len, 7)
        # full-attention decode steps carry FA3 metadata in the judge; our kernels ignore it
        outs, graphs = {}, {}
        for name, fn in (("A", fa), ("B", fb)):
            for _ in range(2):
                fn(static)
            torch.cuda.synchronize()
            gr = torch.cuda.CUDAGraph()
            with torch.cuda.graph(gr):
                outs[name] = fn(static)
            graphs[name] = gr
        ratios, ta, tb = [], [], []
        ev = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        for d in range(draws):
            fresh = _ablab_inputs(batch, ctx, layer, q_len, 1000 + d)
            for k, v in fresh.items():
                if isinstance(v, torch.Tensor):
                    static[k].copy_(v)
            del fresh
            t = {"A": [], "B": []}
            for order in ("AB", "BA") * reps:
                for name in order:
                    flush.sum()
                    ev[0].record(); graphs[name].replay(); ev[1].record()
                    torch.cuda.synchronize()
                    t[name].append(ev[0].elapsed_time(ev[1]) * 1e3)
            a, b = sorted(t["A"])[len(t["A"]) // 2], sorted(t["B"])[len(t["B"]) // 2]
            ta.append(a); tb.append(b); ratios.append(a / b)
        diff = (outs["A"].float() - outs["B"].float()).norm() / outs["A"].float().norm().clamp_min(1e-9)
        lr = [math.log(r) for r in ratios]
        m = sum(lr) / len(lr)
        sd = (sum((x - m) ** 2 for x in lr) / max(1, len(lr) - 1)) ** 0.5
        res[f"b{batch}_{layer}_q{q_len}"] = {"A_us": round(sum(ta) / len(ta), 2), "B_us": round(sum(tb) / len(tb), 2),
            "time_change_pct": round(100 * (math.exp(-m) - 1), 3), "ci95_pct": round(196 * sd / len(lr) ** 0.5, 3),
            "rel_diff_AB": round(float(diff), 5), "draws": draws}
        del graphs, outs, static
        torch.cuda.empty_cache()
    return res


AB_LAB = False
if AB_LAB and torch.cuda.is_available():
    try:
        for _b in (16, 32):
            _p = _ablab_inputs(_b, 80000, "full", 1, 3)
            print(f"[ablab] plan b{_b} " + str(_cuda_plan(_p["config"], _p["page_table"].shape[1])), flush=True)
            del _p
        print("[ablab] " + json.dumps(_ablab([(16, 80000, "full", 1), (32, 80000, "full", 1)], _r4s_parent, kernel_fn,
                                             draws=12)), flush=True)
    except Exception as _e:
        print("[ablab] error " + repr(_e)[-1500:], flush=True)


# ==== research-attn handoff probe (10-25), NOT part of the kernel: is any in-node handoff cheaper than 2 PDL nodes? ====
# G producer CTAs gather 64 random 256 B rows each and write a 16 x 64 FP32 partial + 16 LSE; then a 16-row merge.
# Modes: 0 empty 1 node | 1 empty 2 PDL nodes | 2 producer only | 3 producer + PDL merge node (what we ship) |
# 4 last-CTA ticket, membar.gl + atomicAdd (the old microbench) | 5 last-CTA ticket, one atom.acq_rel.gpu |
# 6 red.release arrive + CTAs 0..15 spin (1 thread, ld.acquire) and merge one row each | 7 as 6 with the last 16 CTAs |
# 8 producer + merge node without PDL. Judge protocol: CUDA graph per mode, 256 MB read flush before every replay.
_HO_SRC = '#include <torch/extension.h>\n#include <ATen/cuda/CUDAContext.h>\n#include <c10/cuda/CUDAException.h>\n#include <stdint.h>\n// research-attn handoff probe: G producer CTAs (gather 64 random 256 B rows each, write a 16 x 64 FP32 partial + 16 LSE),\n// then a 16-row merge, joined five ways. Question: is any in-node handoff cheaper than a 2-node PDL graph?\nstruct HoP { const int* idx; const uint4* kv; float* part; float* lse; float* out; unsigned* cnt; int G; };\n__device__ __forceinline__ void ho_pdl_launch() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }\n__device__ __forceinline__ void ho_pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }\n__device__ __forceinline__ unsigned ho_atom_acqrel(unsigned* p, unsigned v) {\n  unsigned o; asm volatile("atom.add.acq_rel.gpu.global.u32 %0, [%1], %2;" : "=r"(o) : "l"(p), "r"(v) : "memory"); return o; }\n__device__ __forceinline__ void ho_red_release(unsigned* p, unsigned v) {\n  asm volatile("red.add.release.gpu.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }\n__device__ __forceinline__ unsigned ho_ld_acquire(const unsigned* p) {\n  unsigned v; asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }\n\n__device__ __forceinline__ void ho_produce(const HoP& p) {\n  __shared__ int sidx[64];\n  __shared__ float sred[256];\n  const int t = threadIdx.x;\n  if (t < 64) sidx[t] = p.idx[blockIdx.x * 64 + t];\n  __syncthreads();\n  float acc = 0.f;\n  #pragma unroll\n  for (int j = 0; j < 4; ++j) {                 // 64 rows x 16 pieces of 16 B = 1024 pieces, 4 per thread\n    const int q = t + j * 256, r = q >> 4, c = q & 15;\n    const uint4 v = __ldcg(p.kv + (size_t)sidx[r] * 16 + c);\n    acc += __uint_as_float(v.x & 0x3f7fffff) + __uint_as_float(v.y & 0x3f7fffff) + __uint_as_float(v.z & 0x3f7fffff) + __uint_as_float(v.w & 0x3f7fffff);\n  }\n  sred[t] = acc;\n  __syncthreads();\n  float4 o;\n  o.x = sred[t] + sred[(t + 1) & 255]; o.y = sred[(t + 2) & 255]; o.z = sred[(t + 3) & 255]; o.w = sred[(t + 4) & 255];\n  reinterpret_cast<float4*>(p.part)[blockIdx.x * 256 + t] = o;    // 1024 floats: row = t / 16, d = (t % 16) * 4\n  if (t < 16) p.lse[blockIdx.x * 16 + t] = sred[t * 16] * 1e-3f;\n}\n// merge one row (64 threads): out[row, d] = sum_s w_s part[s, row, d], w = exp(lse_s - max) / sum\n__device__ __forceinline__ void ho_merge_row(const HoP& p, int row, int d) {\n  float m = -1e30f;\n  for (int s = 0; s < p.G; ++s) m = fmaxf(m, __ldcg(p.lse + s * 16 + row));\n  float num = 0.f, den = 0.f;\n  for (int s = 0; s < p.G; ++s) {\n    const float w = __expf(__ldcg(p.lse + s * 16 + row) - m);\n    num += w * __ldcg(p.part + (size_t)s * 1024 + row * 64 + d); den += w;\n  }\n  p.out[row * 64 + d] = num / den;\n}\n__global__ void __launch_bounds__(256) ho_empty(HoP p) { if (threadIdx.x == 999) p.out[0] = 0.f; }\n__global__ void __launch_bounds__(256) ho_empty2(HoP p) { ho_pdl_launch(); if (threadIdx.x == 999) p.out[0] = 0.f; }\n__global__ void __launch_bounds__(128) ho_empty_dep(HoP p) { ho_pdl_wait(); if (threadIdx.x == 999) p.out[0] = 0.f; }\n__global__ void __launch_bounds__(256) ho_prod_only(HoP p) { ho_produce(p); }\n__global__ void __launch_bounds__(256) ho_prod_pdl(HoP p) { ho_pdl_launch(); ho_produce(p); }\n__global__ void __launch_bounds__(128) ho_merge_pdl(HoP p) {   // 16 CTAs x 64 active threads\n  ho_pdl_wait();\n  if (threadIdx.x < 64) ho_merge_row(p, blockIdx.x, threadIdx.x);\n}\n// mode 1: last CTA by __threadfence + atomicAdd, it merges all 16 rows (256 threads = 4 rows at a time)\n__global__ void __launch_bounds__(256) ho_ticket_fence(HoP p) {\n  ho_produce(p);\n  __shared__ int last;\n  __threadfence();\n  __syncthreads();\n  if (threadIdx.x == 0) last = (atomicAdd(p.cnt, 1u) == (unsigned)p.G - 1);\n  __syncthreads();\n  if (!last) return;\n  __threadfence();\n  for (int r = threadIdx.x >> 6; r < 16; r += 4) ho_merge_row(p, r, threadIdx.x & 63);\n  if (threadIdx.x == 0) p.cnt[0] = 0;\n}\n// mode 2: last CTA by one atom.acq_rel.gpu after the CTA barrier (release is cumulative over bar.sync), no membar.gl\n__global__ void __launch_bounds__(256) ho_ticket_acqrel(HoP p) {\n  ho_produce(p);\n  __shared__ int last;\n  __syncthreads();\n  if (threadIdx.x == 0) last = (ho_atom_acqrel(p.cnt, 1u) == (unsigned)p.G - 1);\n  __syncthreads();\n  if (!last) return;\n  for (int r = threadIdx.x >> 6; r < 16; r += 4) ho_merge_row(p, r, threadIdx.x & 63);\n  if (threadIdx.x == 0) p.cnt[0] = 0;\n}\n// mode 3: every CTA red.release-arrives; CTAs 0..15 each wait (one thread, ld.acquire spin) and merge their row\n__global__ void __launch_bounds__(256) ho_spin16(HoP p) {\n  ho_produce(p);\n  __syncthreads();\n  if (threadIdx.x == 0) ho_red_release(p.cnt, 1u);\n  if (blockIdx.x >= 16) return;\n  if (threadIdx.x == 0) { while (ho_ld_acquire(p.cnt) < (unsigned)p.G) { } }\n  __syncthreads();\n  if (threadIdx.x < 64) ho_merge_row(p, blockIdx.x, threadIdx.x);\n  __syncthreads();\n  if (threadIdx.x == 0 && ho_atom_acqrel(p.cnt + 1, 1u) == 15u) { p.cnt[0] = 0; p.cnt[1] = 0; }\n}\n// mode 4: as 3, but the 16 waiting rows live in the LAST 16 CTAs (scheduled last, so they wait least)\n__global__ void __launch_bounds__(256) ho_spin16_tail(HoP p) {\n  ho_produce(p);\n  __syncthreads();\n  if (threadIdx.x == 0) ho_red_release(p.cnt, 1u);\n  const int row = (int)blockIdx.x - (p.G - 16);\n  if (row < 0) return;\n  if (threadIdx.x == 0) { while (ho_ld_acquire(p.cnt) < (unsigned)p.G) { } }\n  __syncthreads();\n  if (threadIdx.x < 64) ho_merge_row(p, row, threadIdx.x);\n  __syncthreads();\n  if (threadIdx.x == 0 && ho_atom_acqrel(p.cnt + 1, 1u) == 15u) { p.cnt[0] = 0; p.cnt[1] = 0; }\n}\n\nstatic void ho_launch(void (*k)(HoP), int grid, int nt, HoP p, bool pdl) {\n  cudaLaunchConfig_t cfg = {};\n  cfg.gridDim = dim3(grid); cfg.blockDim = dim3(nt); cfg.dynamicSmemBytes = 0;\n  cfg.stream = at::cuda::getCurrentCUDAStream();\n  cudaLaunchAttribute attr[1];\n  if (pdl) { attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization; attr[0].val.programmaticStreamSerializationAllowed = 1;\n             cfg.attrs = attr; cfg.numAttrs = 1; }\n  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, k, p));\n}\nvoid ho_run(torch::Tensor idx, torch::Tensor kv, torch::Tensor part, torch::Tensor lse, torch::Tensor out, torch::Tensor cnt,\n            int64_t G, int64_t mode) {\n  HoP p{idx.data_ptr<int>(), reinterpret_cast<const uint4*>(kv.data_ptr()), part.data_ptr<float>(), lse.data_ptr<float>(),\n        out.data_ptr<float>(), reinterpret_cast<unsigned*>(cnt.data_ptr<int>()), (int)G};\n  switch (mode) {\n    case 0: ho_launch(ho_empty, (int)G, 256, p, false); break;\n    case 1: ho_launch(ho_empty2, (int)G, 256, p, false); ho_launch(ho_empty_dep, 16, 128, p, true); break;\n    case 2: ho_launch(ho_prod_only, (int)G, 256, p, false); break;\n    case 3: ho_launch(ho_prod_pdl, (int)G, 256, p, false); ho_launch(ho_merge_pdl, 16, 128, p, true); break;\n    case 4: ho_launch(ho_ticket_fence, (int)G, 256, p, false); break;\n    case 5: ho_launch(ho_ticket_acqrel, (int)G, 256, p, false); break;\n    case 6: ho_launch(ho_spin16, (int)G, 256, p, false); break;\n    case 7: ho_launch(ho_spin16_tail, (int)G, 256, p, false); break;\n    case 8: ho_launch(ho_prod_only, (int)G, 256, p, false); ho_launch(ho_merge_pdl, 16, 128, p, false); break;\n  }\n}\n'
_HO_DECL = "void ho_run(torch::Tensor idx, torch::Tensor kv, torch::Tensor part, torch::Tensor lse, torch::Tensor out, torch::Tensor cnt, int64_t G, int64_t mode);"
HO_PROBE = False

def _ho_probe(rounds=60):
    import random
    mod = load_inline(name="okc_research_attn_handoff_v1", cpp_sources=_HO_DECL, cuda_sources=_HO_SRC,
                      functions=["ho_run"], extra_cuda_cflags=["-O3", "-std=c++20"], verbose=False)
    dev = "cuda"
    rows = 262144
    kv = torch.randint(0, 255, (rows * 256,), dtype=torch.uint8, device=dev)
    flush = torch.zeros(64 * 1024 * 1024, dtype=torch.float32, device=dev)
    res = {}
    for G in (32, 256):
        g = torch.Generator(device=dev).manual_seed(G)
        idx = torch.randperm(rows, generator=g, device=dev)[:G * 64].to(torch.int32).contiguous()
        part = torch.zeros(G * 1024, dtype=torch.float32, device=dev)
        lse = torch.zeros(G * 16, dtype=torch.float32, device=dev)
        out = torch.zeros(1024, dtype=torch.float32, device=dev)
        cnt = torch.zeros(4, dtype=torch.int32, device=dev)
        graphs, outs = {}, {}
        for m in range(9):
            cnt.zero_()
            for _ in range(3):
                mod.ho_run(idx, kv, part, lse, out, cnt, G, m)
            torch.cuda.synchronize()
            outs[m] = out.clone()
            gr = torch.cuda.CUDAGraph()
            with torch.cuda.graph(gr):
                mod.ho_run(idx, kv, part, lse, out, cnt, G, m)
            graphs[m] = gr
            gr.replay(); torch.cuda.synchronize()
            assert int(cnt[:2].abs().sum()) == 0, (G, m, cnt.tolist())
        ref = outs[3]
        t = {m: [] for m in graphs}
        ev = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        order = list(graphs)
        for _ in range(rounds):
            random.shuffle(order)
            for m in order:
                flush.sum()
                ev[0].record(); graphs[m].replay(); ev[1].record()
                torch.cuda.synchronize()
                t[m].append(ev[0].elapsed_time(ev[1]) * 1e3)
        med = {m: sorted(v)[len(v) // 2] for m, v in t.items()}
        names = ["empty1", "empty2pdl", "prod", "pdl2", "tk_fence", "tk_acqrel", "spin16", "spin16tail", "nopdl2"]
        res[f"G{G}"] = {names[m]: round(med[m], 3) for m in med}
        res[f"G{G}"]["vs_pdl2_us"] = {names[m]: round(med[m] - med[3], 3) for m in (4, 5, 6, 7, 8)}
        res[f"G{G}"]["maxdiff_vs_pdl2"] = {names[m]: float((outs[m] - ref).abs().max()) for m in (4, 5, 6, 7, 8)}
        res[f"G{G}"]["p10_p90"] = {names[m]: [round(sorted(v)[len(v) // 10], 3), round(sorted(v)[9 * len(v) // 10], 3)] for m, v in t.items()}
        del graphs
    del kv, flush
    torch.cuda.empty_cache()
    return res

if HO_PROBE and torch.cuda.is_available():
    try:
        print("[ho-probe] " + json.dumps(_ho_probe()), flush=True)
    except Exception as _e:
        print("[ho-probe] error " + repr(_e)[-1500:], flush=True)

# ==== vjeux-attn port (10-27): vjeux/okc-2026 v298 one-launch kernel on the cases where it measured faster ====
# Cases: d16f,d32s,d32f. Their code below is unchanged except the `_vj` name prefix and the build name.
_vjCUDA_SRC = ''.join((
    r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <type_traits>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda.h>
#include <stdint.h>

namespace {

#ifndef OKC_SM90
#define OKC_SM90 0
#endif
#ifndef OKC_NP
#define OKC_NP 128      // producer threads (q_len 1 flat; 128 since v111: f16 -0.7%, f32 -0.4% vs 256)
#endif
#ifndef OKC_WS
#define OKC_WS 1        // producer warpgroup for the flat (B > 1, full layer) kernel; 0 = v10's flat kernel
#endif
#ifndef OKC_WS8
#define OKC_WS8 1       // producer warps for the q_len 8 flat kernel too
#endif
#ifndef OKC_NP8
#define OKC_NP8 128     // q_len 8: 4 producer warps (its consumers need the registers)
#endif
#ifndef OKC_WSMINB
#define OKC_WSMINB 2
#endif
#ifndef OKC_SETMAXNREG
#define OKC_SETMAXNREG 1
#endif
#ifndef OKC_NOCOMPUTE
#define OKC_NOCOMPUTE 0
#endif
#ifndef OKC_PREGS
#define OKC_PREGS 0
#endif
#ifndef OKC_TMAPG
#define OKC_TMAPG 1     // producer mode: page indices by TMA (one copy per tile) instead of per-thread loads
#endif
#ifndef OKC_XHALFPV
#define OKC_XHALFPV 0   // (probe) q_len 1: half the PV work, to see whether the q1 flat loop is consumer-bound
#endif
#ifndef OKC_XNOWAIT
#define OKC_XNOWAIT 0   // (probe) per-request loop: no wait for the tile's copies (garbage), the compute-bound tile time
#endif
#ifndef OKC_FENCEAR
#define OKC_FENCEAR 0   // merge / barrier fences as fence.acq_rel.gpu instead of fence.sc.gpu
#endif
#ifndef OKC_MRGDBG
#define OKC_MRGDBG 0    // (debug builds) phase marks around the merge's fence (columns precl1 / cl2)
#endif
#ifndef OKC_MERGE2
#define OKC_MERGE2 1    // last-CTA merges: one acq_rel atomic after the CTA barrier instead of per-thread fences
#endif
#ifndef OKC_MERGE3
#define OKC_MERGE3 1    // cooperative merges: one acq_rel barrier arrive after the CTA barrier instead of per-thread fences
#endif
#ifndef OKC_IDXFIRST
#define OKC_IDXFIRST 1  // per-request kernels: K/V issued once the page indices land (not after the q rows too)
#endif
#ifndef OKC_ONETILE
#define OKC_ONETILE 1   // per-request ONE builds: single fully cached tile -> straight-line prologue copies
#endif
#ifndef OKC_MAGICDIV
#define OKC_MAGICDIV 1  // per-request chunk: host magic multiplier instead of fdiv_i
#endif
#ifndef OKC_SC1
#define OKC_SC1 1       // coop finalize: sum_copies without the copy loop when nc == 1
#endif
#ifndef OKC_ONE
#define OKC_ONE 1       // per-request: builds for single-tile splits (MODE | 4), chosen by the host
#endif
#ifndef OKC_QDIRECT
#define OKC_QDIRECT 1   // per-request q8: the q pass writes the e4m3 wgmma A tile directly
#endif
#ifndef OKC_SPEC
#define OKC_SPEC 1      // one request, page size 1: speculate seq_len = page-table width - q_len (verified on device)
#endif
#ifndef OKC_PDLLATE
#define OKC_PDLLATE 0   // PDL builds (decode_layer): skip the early launch_dependents trigger at the tile-loop end
#endif
#ifndef OKC_QP16
#define OKC_QP16 1      // q_len 8 QDIRECT q pass: four threads per row (16 dims each)
#endif
#ifndef OKC_ONENEW
#define OKC_ONENEW 1    // ONE builds: the straight-line prologue copies also for the tile holding new rows
#endif
#ifndef OKC_SC8
#define OKC_SC8 1       // coop finalize: the eight workspace copies' loads in one round trip
#endif
#ifndef OKC_PINDIV
#define OKC_PINDIV 1    // coop finalize: the slice divisions pinned above the barrier wait
#endif
#ifndef OKC_ONEPRED
#define OKC_ONEPRED 1   // ONE builds: predicated (branch-free) straight-line prologue copies
#endif
#ifndef OKC_LATETID
#define OKC_LATETID 1   // per-request prologue: tid re-read (volatile) after the page-index copies, so the q-pass math stays late
#endif
#ifndef OKC_PFASTPR
#define OKC_PFASTPR 1   // per-request issue_kv: branch-free shift-add addressing on fully cached tiles (page size 1)
#endif
#ifndef OKC_PFAST
#define OKC_PFAST 1     // flat producer: branch-free shift-add addressing on common tiles (page size 1, < 4 GB)
#endif
#ifndef OKC_PGCONT
#define OKC_PGCONT 0    // (racecheck control) page-index TMA barriers once per launch, slots continued across segments
#endif
#ifndef OKC_TMAPG8
#define OKC_TMAPG8 0    // ... for the q_len 8 flat kernel too (measured ~+0.7%)
#endif
#ifndef OKC_ST8F
#define OKC_ST8F 4      // pipeline stages of the q_len 8 flat kernel
#endif
#ifndef OKC_COOP
#define OKC_COOP 1      // cooperative finalize for single-request grids (0: always the last-CTA finalize)
#endif
#ifndef OKC_PVW
#define OKC_PVW 0       // q_len 8 on sm_90: PV as an asynchronous wgmma from a double-buffered f16 V tile
#endif
#ifndef OKC_WGDEC
#define OKC_WGDEC 1     // q_len 8 producer mode: the two consumer warpgroups sync separately (one per head)
#endif
#ifndef OKC_SEGDBG
#define OKC_SEGDBG 0
#endif
#define DBGSTRIDE (OKC_SEGDBG ? 64 : 16)
#ifndef OKC_EXH2
#define OKC_EXH2 0      // q_len 8 on sm_90: softmax exponentials as packed f16 pairs (half the MUFU ops)
#endif
#ifndef OKC_PV8
#define OKC_PV8 1       // q_len 8 on sm_90: PV as an FP8 wgmma (P in e4m3, as SGLang's FA3 FP8 path does: pod/p16probe*.py)
#endif
#ifndef OKC_PROF
#define OKC_PROF 0      // per-warp phase profile of the main loops (diagnostic builds)
#endif
#ifndef OKC_PROFPV8
#define OKC_PROFPV8 0   // profile builds: keep the FP8 PV path
#endif
#define PV8ON (OKC_PV8 && (!OKC_PROF || OKC_PROFPV8) && !OKC_PVW)
#ifndef OKC_PV8FLAT
#define OKC_PV8FLAT 1   // FP8 PV in the flat (B > 1 full) kernel too (needs OKC_QSS: 104-register consumers)
#endif
#ifndef OKC_QSS
#define OKC_QSS 1       // with FP8 PV: q in shared memory (QK^T as an SS wgmma), 8 fewer live registers
#endif
#ifndef OKC_PV8SYNC
#define OKC_PV8SYNC 0   // wait for each PV wgmma inside its tile (fewer live registers)
#endif
#ifndef OKC_Q8RAW
#define OKC_Q8RAW 1     // q_len 8 sm_90: FP8 query from the unit-RMS query (scores scaled after QK^T)
#endif
#ifndef OKC_PROBE_O8
#define OKC_PROBE_O8 0
#endif
#ifndef OKC_P8EMU
#define OKC_P8EMU 0
#endif
#ifndef OKC_FLATCOOP1C
#define OKC_FLATCOOP1C 0  // compile the grid-wide flat finalize for q_len 1 too
#endif
#ifndef OKC_RAWTHR
#define OKC_RAWTHR 0    // q8 lazy max: compare raw scores with (offset + 8) / ssc (measured slower: +10 static fp32 instr)
#endif
#ifndef OKC_PCHK
#define OKC_PCHK 1      // q8: the lazy-max offset test on the packed e4m3 P (no per-tile row-max scan)
#endif
#ifndef OKC_TURN
#define OKC_TURN 0      // q8 flat: the heads' warpgroups alternate in the exponential phase (1: every tile, measured
                        // +1.3%; 2: offset once, on the first tile)
#endif
#ifndef OKC_CLSM
#define OKC_CLSM 0      // (experiment) minimum dynamic shared memory of cluster launches (forces one CTA per SM)
#endif
#ifndef OKC_PDLKV
#define OKC_PDLKV 0     // PDL launches: K/V issued before griddepcontrol.wait, q / new k,v as direct loads after it
                        // (decode_layer: build with 1; standalone it costs ~0.3% from code layout)
#endif
#ifndef OKC_BRFREE
#define OKC_BRFREE 0    // per-request K/V and page-index issue without per-row branches (predicated, zero-fill; neutral)
#endif
#ifndef OKC_RARE
#define OKC_RARE 1      // q8 flat: common tiles (no mask, no new rows) found once; one compare per tile
#endif
#ifndef OKC_PREUNR
#define OKC_PREUNR 1    // per-request prologue: the first STAGES-1 tiles' K/V issue unrolled (no loop branches; s1 -2%)
#endif
#ifndef OKC_FIN1
#define OKC_FIN1 0      // (experiment) coop finalize row loop kept rolled
#endif
#ifndef OKC_PCHKTEST
#define OKC_PCHKTEST 0  // test hook for OKC_PCHK (offset moves on most tiles)
#endif
#ifndef OKC_UNEV
#define OKC_UNEV 0      // per-request coop grids with more splits than SMs: uneven tiles by dispatch wave (w0; no gain
                        // on b1 q8 full: whole-tile granularity, 5 tiles per split, cannot shorten the slow wave)
#endif
#ifndef OKC_W0L1
#define OKC_W0L1 0      // per-SM uneven shares for the non-cooperative (q_len 1) flat grids too (measured +3..5 us: the
                        // generation-tagged registration costs more than the q_len 1 balance gains)
#endif
#ifndef OKC_SEGK8
#define OKC_SEGK8 600   // flat q_len 8: virtual keys per request boundary in the partition (b16 107.4 -> 103, b32 187.4 -> 184)
#endif
#ifndef OKC_SEGK1
#define OKC_SEGK1 400   // flat q_len 1: the same (b16 90.4 -> 88.7)
#endif
#ifndef OKC_W0SPREAD
#define OKC_W0SPREAD 0  // W0 registration barrier over 8 arrival counters (measured slower: 8 sequential polls)
#endif
#ifndef OKC_W0EARLY
#define OKC_W0EARLY 1   // the W0 registration atomics issued before the prefix sums (warp 1), the wait after them
#endif
#ifndef OKC_W0FORCEBAD
#define OKC_W0FORCEBAD 0  // test only: force the W0 registration's fallback (every CTA takes the even split)
#endif
#ifndef OKC_W0BID
#define OKC_W0BID 1     // rank the two CTAs of an SM by blockIdx (the lower one gets the warp schedulers' priority:
                        // it finishes first on every SM) instead of by arrival
#endif
#ifndef OKC_W0ENABLE
#define OKC_W0ENABLE 0  // flat coop (q_len 8): uneven shares for the two CTAs of each SM (see OKC_W0_L8)
#endif
#ifndef OKC_CLR2
#define OKC_CLR2 1      // cluster epilogue: compact (item, peer) DSMEM reduction with shuffles
#endif
#ifndef OKC_DBGON
#define OKC_DBGON 0     // phase timestamps (diagnostic builds): compiled out, the checks cost cold instructions
#endif
#ifndef OKC_BALPART
#define OKC_BALPART 0   // flat: balanced integer shares (one 32-bit division) instead of c*T/G
#endif
#ifndef OKC_CONT
#define OKC_CONT 0      // flat producer mode: one continuous stage pipeline across segments (no drain per segment)
#endif
#ifndef OKC_DYN
#define OKC_DYN 0       // flat producer mode: dynamic chunks claimed from a global counter (needs OKC_CONT)
#endif
#ifndef OKC_DYNK
#define OKC_DYNK 3      // chunks per CTA
#endif
#if OKC_DYN && !OKC_CONT
#error "OKC_DYN needs OKC_CONT"
#endif
#ifndef OKC_FINWARM
#define OKC_FINWARM 0   // dry call of the last-CTA finalize during the prologue (instruction cache warm-up)
#endif
#ifndef OKC_PVW1
#define OKC_PVW1 1      // flat q_len 8: wait for the previous PV wgmma before the V transpose (frees its registers)
#endif
#ifndef OKC_NOXCH1
#define OKC_NOXCH1 0    // q_len 1, workspace merge: no smem exchange of the two key halves (both reduce; measured slower)
#endif
#ifndef OKC_TANHSIG
#define OKC_TANHSIG 0   // gate sigmoid via tanh.approx (fewer cold instructions in the finalizes)
#endif
#ifndef OKC_PVSPLIT
#define OKC_PVSPLIT 1   // q8 PV: each half issued as soon as its P is packed; 1: waited at the tile end (no ptxas C7515
                        // wgmma serialization: nothing in flight across the loop edge), 2: at the next tile's top
#endif
#ifndef OKC_QKZ
#define OKC_QKZ 0       // q8 QK^T: first wgmma with write-only accumulators (not needed for C7515; QKZ=0 vf32 -0.4%)
#endif
#ifndef OKC_XP_NORESC
#define OKC_XP_NORESC 0 // timing/compile experiment only (wrong results): no O rescale on an offset move
#endif
#ifndef OKC_INV2
#define OKC_INV2 1      // per-tile invariants: hk / wsub / hi_all as lane-0 broadcasts, vld_off1 as vld_off0 ^ 32
#endif
#ifndef OKC_OZF
#define OKC_OZF 1       // q8: fence the O / row-sum zero init before the tile loop (scout: the C7515 trigger)
#endif
#ifndef OKC_XP_ARRALL
#define OKC_XP_ARRALL 1 // every consumer thread arrives on the stage-empty barriers (compute-sanitizer racecheck clean; the one-lane
                        // arrive after bar.sync / __syncwarp was flagged on every ring reuse; vf32 -0.8%)
#endif
#ifndef OKC_XP_MASKRO
#define OKC_XP_MASKRO 0 // compile experiment only
#endif
#ifndef OKC_XP_NOMASK
#define OKC_XP_NOMASK 0 // timing/compile experiment only (wrong results): no per-element masks
#endif
#ifndef OKC_IRANGE
#define OKC_IRANGE 0    // q8 loop: interior-tile test as one unsigned compare on the tile index (range found once; neutral)
#endif
#ifndef OKC_PATCHNI
#define OKC_PATCHNI 1   // q8 flat loop: the rare new-row patch as a noinline call (no hoisted bounds math per tile; -1.5%)
#endif
#ifndef OKC_DSHFL
#define OKC_DSHFL 1     // q8 flat loop: wgmma descriptor bases broadcast via shuffles (kept in uniform registers)
#endif
#ifndef OKC_PARITY
#define OKC_PARITY 1    // per-request coop barrier: per-launch alternating counters (no departure counter)
#endif
#ifndef OKC_SENSE2
#define OKC_SENSE2 0    // per-request coop barrier: sense-reversing with the flag read in the prologue (slower: the flag store delays the waiters)
#endif
#ifndef OKC_UNRN
#define OKC_UNRN 1      // q_len 8 loop unroll in the plain split-KV per-request kernel (b32 q8 sliding -0.5 us)
#endif
#ifndef OKC_ADDRN
#define OKC_ADDRN 1     // OKC_ADDR in the per-request kernels too (few tiles per CTA: the hoisting does not pay)
#endif
#ifndef OKC_OFF32
#define OKC_OFF32 1     // 32-bit index math for qkv / workspace / caches (host-checked sizes)
#endif
#ifndef OKC_UNR8
#define OKC_UNR8 2      // q_len 8 flat loop unroll (2: the V^T buffer / stage parity become constants per copy; -4.5%)
#endif
#ifndef OKC_RED4
#define OKC_RED4 1      // q_len 8 workspace merge with 16-byte atomics (lane-pair swaps)
#endif
#ifndef OKC_SWAPHALF
#define OKC_SWAPHALF 0
#endif
#ifndef OKC_LATESYNC
#define OKC_LATESYNC 1  // with OKC_PK2 (flat): the V^T proxy fence and warpgroup barrier move from after the transpose to
                        // just before the PV issue (each warp runs its exponentials without waiting for the others' V^T)
#endif
#ifndef OKC_LATESYNCN
#define OKC_LATESYNCN 1 // OKC_LATESYNC for the per-request q8 kernels (split PV): the V^T proxy fence and warpgroup barrier
                        // just before the first PV half instead of right after the transpose
#endif
#ifndef OKC_QKFIRST
#define OKC_QKFIRST 1   // per-request kernels (one tile stream): the tile's QK^T wgmma issued right after the stage barrier,
                        // before this thread's K/V copies for tile i + STAGES - 1 (they refill tile i-1's stage, which no
                        // wgmma of tile i reads), so the tensor core starts while the copy instructions issue
#endif
#ifndef OKC_FPART
#define OKC_FPART 1     // q_len 1 flat grids (<= 32 requests: ballots): warp 0 computes this CTA's key range and segment list
                        // right after its prefix sums (no all-thread binary search, no serial scan by thread 0, one barrier
                        // less: v288 vf16 spent 1.18 us between the prefix sums and the segment list)
#endif
#ifndef OKC_EARLYBAR
#define OKC_EARLYBAR 1  // flat producer mode: the first segment's stage barriers set up at kernel start (in the shadow of the
                        // seq_lens load) instead of after the partition (one init + CTA barrier off the critical path)
#endif
#ifndef OKC_PTPF
#define OKC_PTPF 1      // (with OKC_FPART) warp 0 prefetches the first segment's first STAGES tiles of page indices into L2
                        // as soon as the segment list is known (the producers' index loads then hit L2)
#endif
#ifndef OKC_FPRO
#define OKC_FPRO 0      // (debug) flat prologue stamps in dbg slots 40-44 (needs OKC_SEGDBG=1: stride 64)
#endif
#define FPRO_STAMP(k) do { if (OKC_FPRO && p.dbg) { long long* _dp = p.dbg + (blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) * DBGSTRIDE + (k); if (*_dp == 0) *_dp = gtime(); } } while (0)
#ifndef OKC_COOPGUARD
#define OKC_COOPGUARD 1 // host: a cooperative (grid-barrier) launch only when the instance actually launched (ONE / SPEC
                        // builds have their own register counts) holds the whole grid, else plain split-KV; device: the
                        // grid barriers trap after 1 s instead of spinning forever (never a hang on any data or node)
#endif
__device__ __noinline__ void spin_fail() { __trap(); }   // (out of line: keeps the trap off the polling loop's code)
#define SPIN_T0 unsigned _spin_n = 0   /* (an iteration count: a %globaltimer read per poll slowed the coop barriers ~1%) */
#define SPIN_CHECK do { if (OKC_COOPGUARD && ++_spin_n > (1u << 24)) spin_fail(); } while (0)   /* (>= 2^24 global polls: seconds) */
#ifndef OKC_PK2
#define OKC_PK2 1       // q8 FP8 PV with the packed-P offset test: both halves' exponentials as one straight-line block
                        // (32 independent FMA -> MUFU -> pack chains instead of two 16-chain passes split by a vote and
                        // a PV issue), one offset test for the tile, both PV halves issued together
#endif
#ifndef OKC_YIELD
#define OKC_YIELD 0     // flat kernels: ns the first-dispatched CTA's consumers sleep per tile (fairness experiment)
#endif
#ifndef OKC_ST1F
#define OKC_ST1F 3      // q_len 1 flat kernel: pipeline stages (3 measured best: b16 full 93 -> 91.5 us vs 6)
#endif
#ifndef OKC_STN
#define OKC_STN 3       // per-request kernels: pipeline stages
#endif
#ifndef OKC_PACK4
#define OKC_PACK4 0     // e4m3x4 packing in PTX (same SASS: ptxas already merges the halves with F2FP.MERGE_C)
#endif
#ifndef OKC_UARGS
#define OKC_UARGS 1
#endif
#ifndef OKC_UWARP
#define OKC_UWARP 1
#endif
#ifndef OKC_INEW
#define OKC_INEW 0      // q_len 8 flat loop: the new-row patch test as one compare (first such tile found per segment; measured slower)
#endif
#ifndef OKC_ADDR
#define OKC_ADDR 1      // q_len 8 loop: loop-carried stage / phase / descriptors / V^T buffer (fewer address ops per tile;
                        // slower before OKC_UWARP/UARGS (vector registers), -1% since (uniform registers))
#endif
#ifndef OKC_FASTSC
#define OKC_FASTSC 1    // RoPE: reduced angle + hardware sin / cos instead of the accurate sincosf
#endif
#ifndef OKC_STSM
#define OKC_STSM 0      // q_len 8 FP8 PV: V^T stores via stmatrix (2 per thread per tile instead of 8; measured ~1.5% slower)
#endif
#ifndef OKC_STSMPR
#define OKC_STSMPR 1    // ... in the per-request kernels (where it wins)
#endif
#ifndef OKC_TCHUNK
#define OKC_TCHUNK 1    // per-request splits: whole 64-key tiles per CTA
#endif
#ifndef OKC_EXPPOLY
#define OKC_EXPPOLY 0   // q_len 8 FP8 PV: how many of every 4 exponentials run on the FMA pipe (0..4; measured slower: issue-bound)
#endif
#ifndef OKC_EXH8
#define OKC_EXH8 0      // q_len 8 FP8 PV: exponentials as packed f16 pairs (experiment)
#endif
#ifndef OKC_LAZY1
#define OKC_LAZY1 0     // q_len 1: lazily moved softmax offset (no per-tile rescale or row-max shuffles; measured neutral)
#endif
#ifndef OKC_NOSYNC0
#define OKC_NOSYNC0 1   // flat q_len 8 FP8 PV: no warpgroup barrier at the start of each tile
#endif
#ifndef OKC_LAZYMAX
#define OKC_LAZYMAX 1   // q_len 8 sm_90: no per-tile row-max shuffles (only for the rare offset move)
#endif
#ifndef OKC_QROLL
#define OKC_QROLL 0     // prologue: the query passes as a loop instead of unrolled
#endif
#ifndef OKC_CLR4
#define OKC_CLR4 1      // q_len 8 cluster epilogue: DSMEM loads in groups of 4 peers (compact code)
#endif
#ifndef OKC_SENSE
#define OKC_SENSE 0     // coop finalizes: sense-reversing barriers (no departure counter round trip at the end)
#endif
#ifndef OKC_WSPLIT
#define OKC_WSPLIT 500  // flat: per mille of the keys for the first half of the grid (500 = even)
#endif
#ifndef OKC_F2
#define OKC_F2 0        // q_len 8 flat: one CTA per SM, two streams claiming tiles per KV head (measured slower: one producer warpgroup per SM limits)
#endif
#ifndef OKC_S2
#define OKC_S2 0        // q_len 8 per-request kernels: two tile streams per CTA, one CTA per SM (measured slower)
#endif
#ifndef OKC_PTR
#define OKC_PTR 0       // flat q_len 8: the producer warps build V^T (measured much slower: the producers stall on their copies)
#endif
#ifndef OKC_PTRD
#define OKC_PTRD 2      // OKC_PTR: tile y is transposed after the copies of tile y + OKC_PTRD are issued
#endif
#ifndef OKC_XP_NOTR
#define OKC_XP_NOTR 0      // timing experiments only (wrong results): skip the V transpose
#endif
#ifndef OKC_XP_NOFENCE
#define OKC_XP_NOFENCE 0   // timing experiments only: skip the proxy fence after the transpose
#endif
#ifndef OKC_XP_NOEXP
#define OKC_XP_NOEXP 0     // timing experiments only: P = scores (no exponentials)
#endif
#ifndef OKC_PROFPV8
#define OKC_PROFPV8 0   // profile builds: keep the FP8 PV path
#endif
#ifndef OKC_SMDBG
#define OKC_SMDBG 0     // diagnostic builds: record %smid of every CTA in debug slot 15
#endif
#ifndef OKC_CLDBG
#define OKC_CLDBG 0
#endif
#ifndef OKC_PROFDEP
#define OKC_PROFDEP 0
#endif
#ifndef OKC_SPINDBG
#define OKC_SPINDBG 0
#endif
template <int L, bool F>
struct Cfg {
  // q_len 8 per-request kernels on sm_90 with FP8 PV: two tile streams per CTA (warps 8..15 take the odd tiles), one
  // CTA per SM -- half the tile latency chain for the latency-bound per-request grids
  static constexpr bool S2 = (L == 8) && !F && OKC_S2 && OKC_SM90 && PV8ON;
  // q_len 8 flat kernel on sm_90: one CTA per SM with two consumer streams; each KV head's two warpgroups claim
  // tiles from a shared counter, so the faster one takes more (two CTAs per SM do not progress equally)
  static constexpr bool F2 = (L == 8) && F && OKC_F2 && OKC_SM90 && PV8ON && OKC_PV8FLAT && OKC_QSS && !OKC_CONT && !OKC_PTR;
  static constexpr int NT = (L == 1) ? 128 : ((S2 || F2) ? 512 : 256);   // consumer threads per CTA
  // flat kernel on sm_90: one extra producer warp issues every K/V copy (warp specialization), so the
  // consumers never stall in cp.async issue; the stages are handed over with mbarriers
  static constexpr bool WS = F && OKC_SM90 && OKC_WS && (L == 1 || OKC_WS8);
  static constexpr int NP = WS ? ((L == 1) ? OKC_NP : OKC_NP8) : 0;   // producer threads
  static constexpr int NTX = NT + NP;                     // threads per CTA
  static constexpr int MINB = WS ? (F2 ? 1 : OKC_WSMINB) : (S2 ? 1 : 2);   // CTAs per SM the registers must allow
  // setmaxnreg split of the CTA's registers (launch: 65536 / (MINB * NTX), rounded down to 8)
  static constexpr int BASEREGS = (65536 / (MINB * NTX)) / 8 * 8 > 255 ? 248 : (65536 / (MINB * NTX)) / 8 * 8;
  static constexpr int PREGS = OKC_PREGS > 0 ? OKC_PREGS : ((L == 1 && NP <= 128) ? 56 : 32);
  static constexpr int CREGS = ((BASEREGS * NTX - PREGS * NP) / (NT > 0 ? NT : 1)) / 8 * 8 > 248
                                   ? 248 : ((BASEREGS * NTX - PREGS * NP) / (NT > 0 ? NT : 1)) / 8 * 8;
  // cp.async pipeline depth (64-key tiles): deep for the long flat runs, shallow (smaller shared memory,
  // more CTAs per SM, all clusters resident) for the per-request grids of sliding windows / one request
  static constexpr int STAGES = F ? ((L == 1) ? OKC_ST1F : (F2 ? 8 : OKC_ST8F)) : (S2 ? 6 : OKC_STN);
  // producer passes: NP/8 rows each must tile the 64-row tile exactly (else rows go missing and the consumers wait
  // forever on the stage barrier)
  static_assert(!WS || (NP % 8 == 0 && NP >= 8 && 64 % (NP >= 8 ? NP / 8 : 1) == 0),
                "producer threads must cover a tile in whole passes");
};
constexpr int TILE = 64;
constexpr int STAGES = 4;
constexpr int ROWB = 128;                    // bytes per tile row: 2 KV heads x 64
constexpr int STAGE_BYTES = TILE * ROWB;     // 8 KB per stage for K (same for V)
constexpr int IDX_SLOTS = 2 * STAGES;
constexpr int MAXB = 512;               // flat partition: requests per call
constexpr int MAXSEG = 64;              // flat partition: segments per CTA

struct Params {
  const __nv_bfloat16* qkv;
  const int* seq_lens;
  const int64_t* cache_loc;
  uint8_t* k_cache;
  uint8_t* v_cache;
  const int* page_table;
  const float* k_scale;
  const float* v_scale;
  const float* inv_freq;
  __nv_bfloat16* out;
  float* ws_acc;
  float* ws_l;
  int* ws_cnt;
  int B, Hq, Hkv, P, max_pages, window, rope, n_splits, flat, nc;
  long long* dbg;      // optional per-CTA phase timestamps (globaltimer), null in normal runs
  int cs, ncl;          // cluster mode: cs CTAs per cluster (DSMEM reduction), ncl clusters per request
  float* scratch;       // sm_80 emulation of DSMEM (local testing only)
  int* bar;             // sm_80 emulation of the cluster barrier
  int ld_qkv, row_bytes;
  float scale_log2;   // sm_scale * qk_scale_factor * log2(e)
  int tma;              // sm_90: K/V rows by TMA (one 128-byte swizzled row per copy) instead of cp.async
  int coop;             // per-request grids that are all resident: every CTA finalizes a slice of the rows
  int lp;               // log2(page size)
  int lrb;              // log2(row bytes of a cache row: Hkv * 64)
  int off32;            // OKC_OFF32: both caches below 4 GB (32-bit cache offsets); else the 64-bit path
  int w0;               // flat grids, 2 CTAs per SM: key share of the first CTA on each SM (1024 = even)
  int resident;         // the host checked: the grid is exactly 2 CTAs per SM and all of them are resident
  unsigned ns_magic;    // OKC_MAGICDIV: ceil(2^32 / n_splits) (0: n_splits == 1)
  int unev;             // OKC_UNEV: per-request coop grid of one request with more splits than SMs: the SM count
  int pdlf;             // launched with programmatic dependent launch (OKC_PDLKV prologue order)
  CUtensorMap tk, tv;   // [rows, row_bytes] views of the K / V caches, 128x1-byte boxes, 128B swizzle
  CUtensorMap tpt;      // producer mode: the page table as one int32 vector, 64-entry boxes (zero past the end)
};

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return (uint32_t)__cvta_generic_to_shared(p);
}
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, int src_bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(src_bytes));
}
__device__ __forceinline__ void cp_async16_pred(uint32_t dst, const void* src, int src_bytes, bool pred) {
  // predicated copy (no branch): pred = 0 issues nothing, src_bytes = 0 zero-fills
  asm volatile("{\n .reg .pred q;\n setp.ne.b32 q, %3, 0;\n @q cp.async.cg.shared.global [%0], [%1], 16, %2;\n}\n"
               ::"r"(dst), "l"(src), "r"(src_bytes), "r"((int)pred));
}
__device__ __forceinline__ void cp_async4(uint32_t dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(dst), "l"(src));
}
__device__ __forceinline__ void cp_async4z(uint32_t dst, const void* src, int src_bytes) {   // (0: zero-fill)
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"(dst), "l"(src), "r"(src_bytes));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

#ifndef OKC_TMA
#define OKC_TMA 0
#endif
// ---- sm_90 TMA row loads tracked by one mbarrier per pipeline stage ----
__device__ __forceinline__ void mbar_init(uint64_t* bar) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(smem_u32(bar)) : "memory");
#endif
}
__device__ __forceinline__ void mbar_fence_init() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
#endif
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* bar, int bytes) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
#endif
}
__device__ __forceinline__ void mbar_wait(uint64_t* bar, int parity) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  for (int spin = 0; spin < (1 << 16); ++spin) {   // bounded: a broken phase gives wrong results, never a hang
    uint32_t ok;
    asm volatile("{\n.reg .pred q;\nmbarrier.try_wait.parity.shared::cta.b64 q, [%1], %2;\nselp.u32 %0, 1, 0, q;\n}\n"
                 : "=r"(ok) : "r"(smem_u32(bar)), "r"(parity) : "memory");
    if (ok) break;
  }
#endif
}
__device__ __forceinline__ void mbar_init_n(uint64_t* bar, int count) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(count) : "memory");
#endif
}
__device__ __forceinline__ void mbar_arrive(uint64_t* bar) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(smem_u32(bar)) : "memory");
#endif
}
// unbounded wait for a phase (producer / consumer hand-off)
__device__ __forceinline__ void mbar_wait_full(uint64_t* bar, int parity) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("{\n.reg .pred q;\nWAIT_%=:\nmbarrier.try_wait.parity.shared::cta.b64 q, [%0], %1;\n@!q bra WAIT_%=;\n}\n"
               ::"r"(smem_u32(bar)), "r"(parity) : "memory");
#endif
}
// the mbarrier receives one arrival when all of this thread's earlier cp.async copies have landed
__device__ __forceinline__ void cp_async_mbar_arrive(uint64_t* bar) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(smem_u32(bar)) : "memory");
#endif
}
// plain bulk copy global -> shared (16-byte aligned, multiple of 16 bytes), completion on an mbarrier
__device__ __forceinline__ void bulk_load(void* dst, const void* src, int bytes, uint64_t* bar) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
               ::"r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");
#endif
}
// one 64-entry box of a 1-D int32 tensor map into shared memory (TMA), completion on an mbarrier
__device__ __forceinline__ void tma_load_1d(void* dst, const CUtensorMap* map, int c0, uint64_t* bar) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("cp.async.bulk.tensor.1d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2}], [%3];\n"
               ::"r"(smem_u32(dst)), "l"(reinterpret_cast<uint64_t>(map)), "r"(c0), "r"(smem_u32(bar)) : "memory");
#endif
}
// 16 zero bytes into shared memory through the same cp.async path (no global read)
__device__ __forceinline__ void cp_async16_zero(uint32_t dst, const void* any_src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;\n" ::"r"(dst), "l"(any_src));
}
// barrier over the NT consumer threads only (named barrier 1); __syncthreads when there is no producer
// barrier over one warpgroup (named barriers 3 and 4)
__device__ __forceinline__ void bar_sync_n(int id, int n) { asm volatile("bar.sync %0, %1;\n" ::"r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void bar_arrive_n(int id, int n) { asm volatile("bar.arrive %0, %1;\n" ::"r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void wgsync(int wg) {
  asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
}
template <bool WS, int NT>
__device__ __forceinline__ void csync() {
  if constexpr (WS) asm volatile("bar.sync 1, %0;\n" ::"n"(NT) : "memory");
  else __syncthreads();
}
__device__ __forceinline__ void tma_row(void* dst, const CUtensorMap* map, int x, int y, uint64_t* bar) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n"
               ::"r"(smem_u32(dst)), "l"(reinterpret_cast<uint64_t>(map)), "r"(x), "r"(y), "r"(smem_u32(bar)) : "memory");
#endif
}

__device__ __forceinline__ float ex2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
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
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  uint32_t d;
  asm("{\n\t.reg .b16 t;\n\tmov.b32 {t, _}, %1;\n\tcvt.rn.f16x2.e4m3x2 %0, t;\n\t}" : "=r"(d) : "r"(x));
  return d;
#else
  // exact bit trick (no NaN handling): e4m3 s.eeee.mmm -> f16 s.0eeee.mmm0000000, then x 2^8
  const uint32_t h = prmt(x, 0u, 0x7170);              // bytes -> [b0, 0, b1, 0]
  const uint32_t bits = ((h & 0x007f007fu) << 7) | ((h & 0x00800080u) << 8);
  __half2 v = *reinterpret_cast<const __half2*>(&bits);
  v = __hmul2(v, __floats2half2_rn(256.f, 256.f));
  return *reinterpret_cast<uint32_t*>(&v);
#endif
}
__device__ __forceinline__ uint32_t pack_h2(float lo, float hi) {
  __half2 h = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&h);
}
// 2^lo, 2^hi as a packed f16 pair: the inputs rounded to f16 (|x| <= 8 here: error <= 2^-8), one MUFU op
__device__ __forceinline__ uint32_t ex2h2(float lo, float hi) {
#if OKC_P8EMU
  // accuracy experiment: P rounded to e4m3 (as an FP8 PV MMA would see it), then back to f16
  {
    uint16_t q8;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(q8) : "f"(ex2(lo)), "f"(ex2(hi)));
    uint32_t h;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h) : "h"(q8));
    return h;
  }
#endif
#if OKC_EXH2
  uint32_t x = pack_h2(lo, hi), y;
  asm("ex2.approx.f16x2 %0, %1;" : "=r"(y) : "r"(x));
  return y;
#else
  return pack_h2(ex2(lo), ex2(hi));
#endif
}
// conformance sensitivity probe only (-DOKC_PROBE_O8=1): round the attention output, which SGLang keeps in
// BF16 before rmsnorm * gate, to e4m3 -- the precision check must reject that build
__device__ __forceinline__ float pr8(float x) {
#if OKC_PROBE_O8
  return __half2float(__nv_cvt_fp8_to_halfraw(__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3), __NV_E4M3));
#else
  return x;
#endif
}
__device__ __forceinline__ uint8_t to_e4m3(float x) {
  return (uint8_t)__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3);
}

__device__ __forceinline__ void mma_f16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                        uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// m16n8k32 e4m3 x e4m3 -> f32 (sm_89+); emulated with two f16 MMAs elsewhere.
__device__ __forceinline__ void mma_fp8(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                        uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
  mma_f16(c, cvt2(a0), cvt2(a1), cvt2(a0 >> 16), cvt2(a1 >> 16), cvt2(b0), cvt2(b0 >> 16));
  mma_f16(c, cvt2(a2), cvt2(a3), cvt2(a2 >> 16), cvt2(a3 >> 16), cvt2(b1), cvt2(b1 >> 16));
#endif
}

__device__ __forceinline__ uint4 lds128(const uint8_t* p) { return *reinterpret_cast<const uint4*>(p); }
__device__ __forceinline__ uint2 lds64(const uint8_t* p) { return *reinterpret_cast<const uint2*>(p); }

// V B-fragments for 16 keys starting at kb (rows kb+2tig, +1, +8, +9), head hk, dims 8g..8g+7.
__device__ __forceinline__ void load_v_frags(const uint8_t* V, int kb, int hk, int g, int tig, uint32_t* b0,
                                             uint32_t* b1) {
  const int ch = hk * 4 + (g >> 1), off = (g & 1) * 8;
  const int k0 = kb + 2 * tig;
  const uint2 v0 = lds64(V + k0 * ROWB + ((ch ^ (k0 & 7)) << 4) + off);
  const uint2 v1 = lds64(V + (k0 + 1) * ROWB + ((ch ^ ((k0 + 1) & 7)) << 4) + off);
  const uint2 v2 = lds64(V + (k0 + 8) * ROWB + ((ch ^ ((k0 + 8) & 7)) << 4) + off);
  const uint2 v3 = lds64(V + (k0 + 9) * ROWB + ((ch ^ ((k0 + 9) & 7)) << 4) + off);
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

// OKC_FENCEAR: the merge / barrier fences as fence.acq_rel.gpu (MEMBAR.ALL.GPU) instead of __threadfence()'s
// fence.sc.gpu (MEMBAR.SC.GPU + ERRBAR + CCTL.IVALL): the message-passing pattern needs release / acquire only
__device__ __forceinline__ void gpu_fence() {
#if OKC_FENCEAR
  asm volatile("fence.acq_rel.gpu;" ::: "memory");
#else
  __threadfence();
#endif
}
__device__ __forceinline__ void red_f32(float* a, float x) {
  asm volatile("red.global.add.f32 [%0], %1;" ::"l"(a), "f"(x) : "memory");
}
__device__ __forceinline__ void red_v4(float* a, float x, float y, float z, float w) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" ::"l"(a), "f"(x), "f"(y), "f"(z), "f"(w) : "memory");
#else
  red_f32(a, x); red_f32(a + 1, y); red_f32(a + 2, z); red_f32(a + 3, w);
#endif
}

__device__ __forceinline__ long long gtime() {
  long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
#define DBG(k)                                                                                      \
  if (OKC_DBGON && p.dbg && threadIdx.x == 0)                                                       \
    p.dbg[(blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) * DBGSTRIDE + (k)] = gtime();

__device__ __forceinline__ void ldsm_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
// four 8x8 b16 matrices from registers to shared memory (each lane gives one row address: lanes 8m..8m+7 the
// rows of matrix m; thread t holds row t/4, bytes 4(t%4)..4(t%4)+3 of each matrix)
__device__ __forceinline__ void stsm_x4(uint32_t addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n" ::"r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3)
               : "memory");
#endif
}

// ---- per-warp phase profile of the main loops (diagnostic builds only: -DOKC_PROF=1) ----
#ifndef OKC_PROF
#define OKC_PROF 0
#endif
#if OKC_PROF
#define PROF_INIT long long _pt = clock64(); long long _pa[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#define PROF_MARK(k) do { const long long _t = clock64(); _pa[k] += _t - _pt; _pt = _t; } while (0)
#define PROF_TILE (_pa[7] += 1)
#define PROF_DUMP do { if (p.dbg && lane == 0) { \
    const int _w = (blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) * (blockDim.x / 32) + warp; \
    for (int _k = 0; _k < 8; ++_k) atomicAdd(reinterpret_cast<unsigned long long*>(p.dbg + 65536 + _w * 8 + _k), \
                                             (unsigned long long)_pa[_k]); } } while (0)
#else
#define PROF_INIT
#define PROF_MARK(k)
#define PROF_TILE
#define PROF_DUMP
#endif

// ---- sm_90 warpgroup MMA helpers ----
__device__ __forceinline__ void fence_proxy_async() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
#endif
}
__device__ __forceinline__ void wgmma_fence() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
#endif
}
__device__ __forceinline__ void wgmma_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
#endif
}
template <int N>
__device__ __forceinline__ void wgmma_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory");
#endif
}
__device__ __forceinline__ void reg_fence(float& r) { asm volatile("" : "+f"(r)::"memory"); }
// K-major, 128-byte swizzled shared-memory matrix descriptor (8-row groups 1024 bytes apart)
__device__ __forceinline__ uint64_t desc_sw128(uint32_t addr) {
  return (uint64_t)((addr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
// D[64x64] (+)= A[64x32] (e4m3, registers) * B[64x32]^T (e4m3, shared memory descriptor)
__device__ __forceinline__ void wgmma_m64n64k32_e4m3(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                     uint64_t desc, int scale_d) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
      "{%32, %33, %34, %35}, %36, p, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc), "r"(scale_d));
#endif
}
// D[64x64] (+)= A[64x32] (e4m3, shared memory descriptor) * B[64x32]^T (e4m3, shared memory descriptor)
__device__ __forceinline__ void wgmma_m64n64k32_e4m3_ss(float* d, uint64_t da, uint64_t db, int scale_d) {
""",
    _DE20,
    r"""      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "l"(da), "l"(db), "r"(scale_d));
#endif
}
// the same with scale-d = 0 and write-only accumulators: the previous tile's (masked) scores do not feed this
// wgmma, so ptxas sees no non-wgmma definition of its accumulators inside the pipeline (warning C7515, which
// serializes every wgmma of the function)
__device__ __forceinline__ void wgmma_m64n64k32_e4m3_ss_z(float* d, uint64_t da, uint64_t db) {
""",
    _DE20,
    r"""      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]),
        "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]),
        "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]),
        "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31])
      : "l"(da), "l"(db), "r"(0));
#endif
}
// K-major operand with 64-byte rows, 64B swizzle (8-row atoms of 512 bytes)
__device__ __forceinline__ uint64_t desc_sw64(uint32_t addr) {
  return (uint64_t)((addr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
}
// D[64x72] += A[64x32] (e4m3, registers) * B[72x32]^T (e4m3, K-major shared memory): d = 32 + 4 accumulators
__device__ __forceinline__ void wgmma_m64n72k32_e4m3(float* d, float* e, const uint32_t* a, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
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
#endif
}
// floor(x / d) for 0 <= x < 2^24 and 1 <= d < 2^24 through the float reciprocal (one correction step):
// ~8 instructions instead of the ~20 of an integer division, which matters in once-per-launch (cold) code
__device__ __forceinline__ int fdiv_i(int x, int d) {
  // approximate reciprocal (MUFU.RCP, no IEEE slow-path call: the correction below absorbs its error)
  const float rd = __fdividef(1.f, __int2float_rn(d));
  int q = __float2int_rz(__int2float_rn(x) * rd);
  const int r = x - q * d;
  q += (r >= d) - (r < 0);
  return q;
}
// 2^x for four floats -> four e4m3 bytes, through packed f16 exponentials (2 MUFU ops instead of 4). The f16
// exponent result (10-bit mantissa) is rounded to e4m3 (3-bit mantissa) right after, like the f32 path's result.
__device__ __forceinline__ uint32_t ex2_e4m3x4_h(float x0, float x1, float x2, float x3) {
  uint32_t a, b, ea, eb;
  asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(a) : "f"(x0), "f"(x1));
  asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(b) : "f"(x2), "f"(x3));
  asm("ex2.approx.f16x2 %0, %1;" : "=r"(ea) : "r"(a));
  asm("ex2.approx.f16x2 %0, %1;" : "=r"(eb) : "r"(b));
  uint16_t lo, hi;
  asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(lo) : "r"(ea));
  asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(hi) : "r"(eb));
  return (uint32_t)lo | ((uint32_t)hi << 16);
}
// sigmoid for the output gate: 0.5 + 0.5 tanh(x / 2) with the hardware tanh (3 instructions; abs error ~2^-12,
// below the BF16 output's rounding) or exp + fast reciprocal
__device__ __forceinline__ float sigm(float x) {
#if OKC_TANHSIG
  float t;
  asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x));
  return fmaf(0.5f, t, 0.5f);
#else
  return __fdividef(1.f, 1.f + __expf(-x));
#endif
}
// 2^x on the FMA pipe (FlashAttention-4 style, to balance the MUFU unit): x clamped to >= -127, x = j + f with
// j = floor(x), 2^f by a degree-3 minimax polynomial on [0, 1) (rel. error ~9e-5, far below the e4m3 rounding of P),
// j added into the exponent bits
__device__ __forceinline__ float ex2_poly(float x) {
  x = fmaxf(x, -127.f);
  const float j = floorf(x);
  const float f = x - j;
  float p = fmaf(f, 0.0790209f, 0.2249424f);
  p = fmaf(f, p, 0.6960656f);
  p = fmaf(f, p, 0.9999893f);
  return __int_as_float(__float_as_int(p) + ((int)j << 23));
}
// Programmatic dependent launch (sm_90): wait for the preceding grid (the one writing qkv) before the first qkv read;
// let the next grid start its own prologue once the main loop is done. Both are no-ops for a plain launch.
__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}
__device__ __forceinline__ void pdl_launch_dependents() {
  // (OKC_PDLLATE: no early trigger at the end of the tile loop -- the dependent kernel launches when this grid
  // exits; for decode_layer's chain A/B, no effect on standalone launches)
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !OKC_PDLLATE
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}
// OKC_OFF32: 32-bit offsets for qkv, the workspace and the caches (the host checks the sizes): no 64-bit multiplies
// in the once-per-launch address math
#if OKC_OFF32
typedef int ix_t;
#else
typedef int64_t ix_t;
#endif
__device__ __forceinline__ const uint8_t* cache_row(const uint8_t* base, const Params& p, int64_t row, int col_bytes) {
#if OKC_OFF32
  if (p.off32) return base + (((uint32_t)row << p.lrb) + (uint32_t)col_bytes);
#endif
  return base + row * p.row_bytes + col_bytes;
}
// `for (e = tid; e < N; e += NTH)` with a compile-time trip count: fully unrolled, the tail predicated (the
// once-executed prologue loops otherwise keep 3-4 branches each; a taken branch costs 60-100 cycles cold)
template <int N, int NTH, class F>
__device__ __forceinline__ void tfor(int tid, F&& f) {
#pragma unroll
  for (int e0 = 0; e0 < N; e0 += NTH) {
    const int e = e0 + tid;
    if ((N % NTH) == 0 || e < N) f(e);
  }
}
// four floats -> four e4m3 bytes (x0 in the low byte), saturating
__device__ __forceinline__ uint32_t e4m3x4f(float x0, float x1, float x2, float x3) {
#if OKC_PACK4
  // both halves packed in PTX (mov.b32 {lo, hi}): ptxas can place the two conversions in one register's halves
  // instead of a shift + or
  uint32_t r;
  asm("{\n.reg .b16 l, h;\n"
      "cvt.rn.satfinite.e4m3x2.f32 l, %2, %1;\n"
      "cvt.rn.satfinite.e4m3x2.f32 h, %4, %3;\n"
      "mov.b32 %0, {l, h};\n}"
      : "=r"(r) : "f"(x0), "f"(x1), "f"(x2), "f"(x3));
  return r;
#else
  uint16_t lo, hi;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(lo) : "f"(x0), "f"(x1));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(hi) : "f"(x2), "f"(x3));
  return (uint32_t)lo | ((uint32_t)hi << 16);
#endif
}
// D[64x64] (+)= A[64x16] (f16, registers) * B[16x64] (f16, shared memory, MN-major 128B swizzle: tnspB = 1)
__device__ __forceinline__ void wgmma_m64n64k16_f16_tb(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                       uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile(
      "{\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
      "{%32, %33, %34, %35}, %36, 1, 1, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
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

__device__ __forceinline__ void red_v2(float* a, float x, float y) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("red.global.add.v2.f32 [%0], {%1, %2};" ::"l"(a), "f"(x), "f"(y) : "memory");
#else
  red_f32(a, x); red_f32(a + 1, y);
#endif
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

// ---- thread-block clusters (sm_90: DSMEM; elsewhere emulated through global memory for testing) ----
__device__ __forceinline__ int cl_rank(const Params& p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return (int)r;
#else
  return blockIdx.x % p.cs;
#endif
}
__device__ __forceinline__ int cl_gid(const Params& p) {
  return (blockIdx.z * gridDim.y + blockIdx.y) * (gridDim.x / p.cs) + blockIdx.x / p.cs;
}
__device__ __forceinline__ void cl_sync(const Params& p, int phase) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;\n" ::: "memory");
#else
  __syncthreads();
  if (threadIdx.x == 0) {
    int* bar = p.bar + cl_gid(p);
    __threadfence();
    atomicAdd(bar, 1);
    const int target = phase * p.cs;
    SPIN_T0;
    while (true) {
      int v;
      asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(bar));
      if (v >= target) break;
      SPIN_CHECK;
    }
    __threadfence();
  }
  __syncthreads();
#endif
}
__device__ __forceinline__ void cl_done(const Params& p) {
#if !(defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900)
  if (threadIdx.x == 0) {
    int* bar = p.bar + cl_gid(p);
    if (atomicAdd(bar, 1) == 3 * p.cs - 1) *bar = 0;
  }
#endif
}
// float4 at byte offset `off` of peer `rank`'s partial buffer (`local` = this CTA's copy)
__device__ __forceinline__ float4 cl_ld4(const Params& p, const float* local, int rank, int off_floats, int region_floats) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  uint32_t a = smem_u32(local + off_floats), r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank));
  float4 v;
  asm volatile("ld.shared::cluster.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(r));
  return v;
#else
  const float* g = p.scratch + ((int64_t)cl_gid(p) * p.cs + rank) * region_floats + off_floats;
  return __ldcg(reinterpret_cast<const float4*>(g));
#endif
}
__device__ __forceinline__ float cl_ld1(const Params& p, const float* local, int rank, int off_floats, int region_floats) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  uint32_t a = smem_u32(local + off_floats), r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank));
  float v;
  asm volatile("ld.shared::cluster.f32 %0, [%1];" : "=f"(v) : "r"(r));
  return v;
#else
  return __ldcg(p.scratch + ((int64_t)cl_gid(p) * p.cs + rank) * region_floats + off_floats);
#endif
}

template <int L, bool F>
struct Smem {
  uint8_t k[Cfg<L, F>::STAGES * STAGE_BYTES];
  uint8_t v[Cfg<L, F>::STAGES * STAGE_BYTES];
  uint64_t mbar[8];   // TMA mode: one per stage (64 bytes keeps the members after it 16-byte aligned)
  uint64_t pbar[4];   // producer mode: page-index slots landed (TMA)
  int pgc;            // OKC_PGCONT: page-index fills issued in this CTA's earlier segments
  int dbgn;           // debug builds: progress-mark count
  int vidx;           // flat weighted partition: this CTA's slot (2 * SM + arrival rank), -1 = uniform
  alignas(128) int pidx[4][80];   // producer mode: page indices of upcoming tiles (16-byte aligned window)
  uint64_t full[8];   // producer mode: stage landed (32 producer lanes arrive as their copies complete)
  uint64_t empty[8];  // producer mode: stage consumed (one arrival per consumer warp)
  uint64_t vtf[2];    // OKC_PTR: V^T slot written by the producers (one arrival per producer thread)
  uint64_t vte[2];    // OKC_PTR: V^T slot read by both heads' PV wgmmas (one arrival per consumer warp)
  uint64_t qdone;     // OKC_PTR: consumers have read the q staging (S.kvq) and staged S.kn / S.vn
  int claim[2];       // Cfg::F2: next unclaimed tile per KV head
  int nxt[4][2];      // Cfg::F2: each warpgroup's next claimed tile (double buffered)
  int idx[2 * Cfg<L, F>::STAGES * TILE];
  // raw q rows of the block (bf16, prologue only) | L==8: the current tile's K and V in f16 (2 x 2 x 64 x 64)
#if OKC_SM90
  // L == 8: q staging (producer mode) before the loop, then the per-tile f16 V copy -- or, FP8 PV, per tile
  // (double buffer) and KV head, V^T as 72 rows (64 dims + 8 rows of ones for the row sums) x 64 keys (permuted to
  // the P register order), K-major with 64B swizzle: 4 x 4608 bytes
  alignas(1024) uint8_t kvq[(L == 1) ? L * 16 * 64 * 2 : (OKC_PVW ? 32768 : (PV8ON ? ((Cfg<L, F>::S2 || Cfg<L, F>::F2) ? 36864 : 18432) : 16384))];
  // L == 8 with FP8 PV and OKC_QSS: the block's e4m3 queries per KV head (64 rows x 64 dims, K-major, 64B swizzle)
  alignas(1024) uint8_t q8s[(L == 8 && PV8ON && OKC_QSS && (!F || OKC_PV8FLAT)) ? 8192 : 16];
#else
  uint8_t kvq[(L == 1) ? L * 16 * 64 * 2 : 32768];
#endif
  __device__ __forceinline__ __nv_bfloat16* qst() { return reinterpret_cast<__nv_bfloat16*>(kvq); }
  __nv_bfloat16 kvst[L * 4 * 64];   // raw k (2 heads) then v (2 heads) rows per token
  __nv_bfloat16 gst[L * 4 * 64];    // cluster mode: gate rows of this CTA's output slice (<= L*16/4 rows)
  uint8_t kn[L * ROWB];        // new keys of the block, [j][2 heads x 64] e4m3
  uint8_t vn[L * ROWB];
  float cs[L * 32];
  float sn[L * 32];
  float ifreq[32];          // RoPE inverse frequencies (staged with cp.async)
  float scl[4];             // k_scale, v_scale
  long long cloc[L];        // cache rows of the block's tokens
  int flag;
  int sense;          // OKC_SENSE2: the cooperative barrier's flag, read early (prologue) with the constants
  int cum[F ? MAXB + 1 : 1];
  int seg[F ? MAXSEG : 1][3];
  int nseg;
  int fcs, fce;             // OKC_FPART: this CTA's key range (warp 0 -> everyone)
  // flat dynamic chunks (OKC_DYN): the producer's segment list of its current chunk, and a queue that hands the
  // segments (request, first key, end key, copy; request -1 = done) to the consumers
  int pseg[F ? MAXSEG : 1][3];
  int pnseg, pchunk;
  int dq[F ? 16 : 1][4];
  uint64_t dqf[F ? 16 : 1];
  uint64_t dqe[F ? 16 : 1];
};

// Cluster mode, several clusters per request (Params::ncl > 1): add this CTA's reduced slice into the global
// workspace; the last cluster to arrive sums the copies back into RB/RL and finalizes. Out of line: no scored shape
// uses it, and keeping it out of the one-cluster epilogue keeps that code contiguous (cold instruction fetch).
template <int L, typename SM>
__device__ __noinline__ bool cluster_multi(const Params& p, SM& S, const int CS, const int rank, const int RPC,
                                           const int row0, const int bp, float* RB, float* RL) {
  constexpr int NT = Cfg<L, false>::NT;
  const int tid = threadIdx.x;
  bool fin = true;
    const int clu = fdiv_i(blockIdx.x, CS);
    const int copy = clu - fdiv_i(clu, p.nc) * p.nc;
    for (int e = tid; e < RPC * 16; e += NT) {
      const int row = row0 + (e >> 4);
      float* acc = p.ws_acc + ((ix_t)(bp * p.nc + copy) * L * 16 + row) * 64 + (e & 15) * 4;
      const float4 a = *reinterpret_cast<const float4*>(&RB[e * 4]);
      red_v4(acc, a.x, a.y, a.z, a.w);
    }
    for (int e = tid; e < RPC; e += NT) red_f32(p.ws_l + (bp * p.nc + copy) * L * 16 + row0 + e, RL[e]);
    __threadfence();
    __syncthreads();
    if (tid == 0) {
      // every cluster of the request arrives (empty ones with zero partials)
      const int old = atomicAdd(p.ws_cnt + bp * CS + rank, 1);
      S.flag = (old == p.ncl - 1);
    }
    __syncthreads();
    fin = S.flag;
    if (fin) {
      __threadfence();
      for (int e = tid; e < RPC * 16; e += NT) {
        const int row = row0 + (e >> 4);
        constexpr int NCM = 4;
        float4 v[NCM];
#pragma unroll
        for (int c = 0; c < NCM; ++c)
          if (c < p.nc) v[c] = __ldcg(reinterpret_cast<const float4*>(p.ws_acc + ((ix_t)(bp * p.nc + c) * L * 16 + row) * 64 + (e & 15) * 4));
        float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
        for (int c = 0; c < NCM; ++c) {
          if (c < p.nc) {
            a.x += v[c].x; a.y += v[c].y; a.z += v[c].z; a.w += v[c].w;
            *reinterpret_cast<float4*>(p.ws_acc + ((ix_t)(bp * p.nc + c) * L * 16 + row) * 64 + (e & 15) * 4) = make_float4(0.f, 0.f, 0.f, 0.f);
          }
        }
        *reinterpret_cast<float4*>(&RB[e * 4]) = a;
      }
      for (int e = tid; e < RPC; e += NT) {
        float a = 0.f;
        for (int c = 0; c < p.nc; ++c) {
          float* lw = p.ws_l + (bp * p.nc + c) * L * 16 + row0 + e;
          a += __ldcg(lw);
          *lw = 0.f;
        }
        RL[e] = a;
      }
      if (tid == 0) p.ws_cnt[bp * CS + rank] = 0;
      __syncthreads();
    }
  return fin;
}

// Cluster mode epilogue. Every CTA of the cluster has written its rescaled partial (PB: [L*16][64] o * 2^m,
// PL: [L*16] l * 2^m) into its own shared memory. CTA `rank` sums rows [rank*RPC, (rank+1)*RPC) over the
// cluster through DSMEM, then either finalizes them (one cluster per request) or accumulates them into the
// global workspace, where the last cluster to arrive for this slice finalizes.
template <int L, typename SM>
__device__ __forceinline__ void cluster_finish(const Params& p, SM& S, const int b, const int pair,
                                               const int n_keys, const int chunk) {
  constexpr int NT = Cfg<L, false>::NT;
  constexpr int STAGES = Cfg<L, false>::STAGES;
  constexpr int IDX_SLOTS = 2 * STAGES;
  const int tid = threadIdx.x;
  const int CS = p.cs, rank = cl_rank(p);
  const int RPC = fdiv_i(L * 16, CS);
  const int pairs = p.Hkv >> 1;
  const int bp = b * pairs + pair;
  // S.k and S.v are adjacent: PB [L*16*64] | PL [L*16, padded to 1024] | RB [RPC*64] | RL [RPC]
  float* PB = reinterpret_cast<float*>(S.k);
  float* PL = PB + L * 16 * 64;
  float* RB = PL + 1024;
  float* RL = RB + RPC * 64;
  constexpr int REGION = L * 16 * 64 + 1024;   // emulation: per-CTA scratch floats (PB, then PL at +L*16*64)
#if !(defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900)
  {  // publish this CTA's partial for the emulated DSMEM reads
    float* g = p.scratch + ((int64_t)cl_gid(p) * CS + rank) * REGION;
    for (int e = tid; e < L * 16 * 64; e += NT) g[e] = PB[e];
    for (int e = tid; e < L * 16; e += NT) g[L * 16 * 64 + e] = PL[e];
    __threadfence();
  }
#endif
  if (OKC_CLDBG) DBG(7);
  cl_sync(p, 1);
  DBG(4);
  long long dbgc0 = 0;
  if (OKC_CLDBG) asm volatile("mov.u64 %0, %%clock64;" : "=l"(dbgc0));
  const int row0 = rank * RPC;
#if OKC_CLR2
  if constexpr (L == 1) {   // compact reduction (this code runs once per launch from a cold instruction cache, so it is kept short):
      // (row, slot) items -- 16 float4 slots of o and one for l -- times the CS peers; CS consecutive lanes load
      // one item from every peer and sum it with shuffles. Two items per thread per pass keep loads in flight.
    const int TOT0 = RPC * 17 * CS;
    const int lcs = 31 - __clz(CS);
#pragma unroll 1
    for (int rep2 = (OKC_CLDBG == 2 ? 0 : 1); rep2 < 2; ++rep2) {
    int TOT = TOT0;
    if (rep2 == 0) asm volatile("mov.u32 %0, 0;" : "=r"(TOT));   // dry pass: same code, no work
    if (OKC_CLDBG == 2 && rep2 == 1) asm volatile("mov.u64 %0, %%clock64;" : "=l"(dbgc0));
    for (int k0 = 0; k0 < (rep2 == 0 ? 2 * NT : TOT); k0 += 2 * NT) {   // warp-uniform trip count
      float4 v[2];
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        const int k = k0 + u * NT + tid;
        const int item = k >> lcs, q = k & (CS - 1);
        const int rl = item / 17, slot = item - rl * 17;
        v[u] = make_float4(0.f, 0.f, 0.f, 0.f);
        if (k < TOT) {
          if (slot < 16) v[u] = cl_ld4(p, PB, q, (row0 + rl) * 64 + slot * 4, REGION);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
          else v[u].x = cl_ld1(p, PL, q, row0 + rl, REGION);
#else
          else v[u].x = cl_ld1(p, PL, q, L * 16 * 64 + row0 + rl, REGION);
#endif
        }
      }
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        for (int off = 1; off < CS; off <<= 1) {
          v[u].x += __shfl_xor_sync(0xffffffffu, v[u].x, off);
          v[u].y += __shfl_xor_sync(0xffffffffu, v[u].y, off);
          v[u].z += __shfl_xor_sync(0xffffffffu, v[u].z, off);
          v[u].w += __shfl_xor_sync(0xffffffffu, v[u].w, off);
        }
        const int k = k0 + u * NT + tid;
        const int item = k >> lcs, q = k & (CS - 1);
        const int rl = item / 17, slot = item - rl * 17;
        if (k < TOT && q == 0) {
          if (slot < 16) *reinterpret_cast<float4*>(&RB[(rl * 16 + slot) * 4]) = v[u];
          else RL[rl] = v[u].x;
        }
      }
    }
    }
  } else
#endif
  {
  constexpr int CSMAX = 16;
#if OKC_CLR4
  // compact: peers in groups of 4 (one loop body, warm after its first pass: this code runs once per launch)
  for (int e = tid; e < RPC * 16; e += NT) {
    const int off = (row0 + (e >> 4)) * 64 + (e & 15) * 4;
    const bool lrow = (e & 15) == 0;
    float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
    float la = 0.f;
#pragma unroll 1
    for (int q0 = 0; q0 < CS; q0 += 4) {
      float4 v[4];
      float lv[4];
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        v[u] = cl_ld4(p, PB, q0 + u, off, REGION);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        lv[u] = lrow ? cl_ld1(p, PL, q0 + u, row0 + (e >> 4), REGION) : 0.f;
#else
        lv[u] = lrow ? cl_ld1(p, PL, q0 + u, L * 16 * 64 + row0 + (e >> 4), REGION) : 0.f;
#endif
      }
#pragma unroll
      for (int u = 0; u < 4; ++u) { a.x += v[u].x; a.y += v[u].y; a.z += v[u].z; a.w += v[u].w; la += lv[u]; }
    }
    *reinterpret_cast<float4*>(&RB[e * 4]) = a;
    if (lrow) RL[e >> 4] = la;
  }
  if (false)
#endif
  for (int e = tid; e < RPC * 16; e += NT) {
    const int off = (row0 + (e >> 4)) * 64 + (e & 15) * 4;
    const bool lrow = (e & 15) == 0;   // the row's first thread also sums the row's l (same DSMEM round)
    float4 v[CSMAX];
    float lv[CSMAX];
#pragma unroll
    for (int q = 0; q < CSMAX; ++q) {   // all peers' loads in flight at once
      if (q < CS) {
        v[q] = cl_ld4(p, PB, q, off, REGION);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        lv[q] = lrow ? cl_ld1(p, PL, q, row0 + (e >> 4), REGION) : 0.f;
#else
        lv[q] = lrow ? cl_ld1(p, PL, q, L * 16 * 64 + row0 + (e >> 4), REGION) : 0.f;
#endif
      }
    }
    float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
    float la = 0.f;
#pragma unroll
    for (int q = 0; q < CSMAX; ++q)
      if (q < CS) { a.x += v[q].x; a.y += v[q].y; a.z += v[q].z; a.w += v[q].w; la += lv[q]; }
    *reinterpret_cast<float4*>(&RB[e * 4]) = a;
    if (lrow) RL[e >> 4] = la;
  }
  }
  if (OKC_CLDBG) {
    long long c1;
    asm volatile("mov.u64 %0, %%clock64;" : "=l"(c1));
    if (p.dbg && threadIdx.x == 0) p.dbg[(blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) * DBGSTRIDE + 11] = c1 - dbgc0;
  }
  if (OKC_CLDBG) DBG(8);
  DBG(14);
  cl_sync(p, 2);   // peers are done reading this CTA's partial
  cl_done(p);
  DBG(6);

  bool fin = true;
  if (OKC_CLDBG) DBG(9);
  if (p.ncl > 1) {
    fin = cluster_multi<L>(p, S, CS, rank, RPC, row0, bp, RB, RL);
  }
  if (fin) {
    // rmsnorm * sigmoid(gate) for the slice: 16 threads per row, 4 dims each
    if (OKC_CLDBG) DBG(10);
    long long dbgc2 = 0;
    if (OKC_CLDBG) asm volatile("mov.u64 %0, %%clock64;" : "=l"(dbgc2));
    const float vscale = S.scl[1];
    for (int eb = tid - (tid & 31); eb < RPC * 16; eb += NT) {   // warp-uniform trip count (shuffles below)
      const int e = eb + (tid & 31);
      const bool act = e < RPC * 16;
      const int rl = act ? (e >> 4) : 0, c4 = e & 15;
      const int row = row0 + rl;
      const int j = row >> 4, hh = row & 15;
      const float lsum = act ? RL[rl] : 0.f;
      const float inv = lsum > 0.f ? __fdividef(vscale, lsum) : 0.f;
      const float4 a = act ? *reinterpret_cast<const float4*>(&RB[e * 4]) : make_float4(0.f, 0.f, 0.f, 0.f);
      float y[4] = {pr8(a.x * inv), pr8(a.y * inv), pr8(a.z * inv), pr8(a.w * inv)};
      float ss = y[0] * y[0] + y[1] * y[1] + y[2] * y[2] + y[3] * y[3];
      ss += __shfl_xor_sync(0xffffffffu, ss, 1);
      ss += __shfl_xor_sync(0xffffffffu, ss, 2);
      ss += __shfl_xor_sync(0xffffffffu, ss, 4);
      ss += __shfl_xor_sync(0xffffffffu, ss, 8);
      const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
      const uint2 graw = *reinterpret_cast<const uint2*>(&S.gst[rl * 64 + c4 * 4]);
      const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw);
      uint2 ov;
      uint32_t* ow = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        const float2 gt = __bfloat1622float2(g2[k]);
        const float s0 = sigm(gt.x), s1 = sigm(gt.y);
        __nv_bfloat162 r2 = __floats2bfloat162_rn(y[2 * k] * rn * s0, y[2 * k + 1] * rn * s1);
        ow[k] = *reinterpret_cast<uint32_t*>(&r2);
      }
      if (act) *reinterpret_cast<uint2*>(p.out + (ix_t)(b * L + j) * (p.Hq * 64) + (16 * pair + hh) * 64 + c4 * 4) = ov;
    }
    if (OKC_CLDBG) {
      long long c3;
      asm volatile("mov.u64 %0, %%clock64;" : "=l"(c3));
      if (p.dbg && threadIdx.x == 0) p.dbg[(blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) * DBGSTRIDE + 15] = c3 - dbgc2;
    }
    DBG(5);
  }
}

// Gate rows of this CTA's cluster slice -> S.gst (cp.async, in the caller's commit group)
template <int L, typename SM>
__device__ __forceinline__ void cluster_stage_gate(const Params& p, SM& S, const int b, const int pair) {
  constexpr int NT = Cfg<L, false>::NT;
  constexpr int STAGES = Cfg<L, false>::STAGES;
  constexpr int IDX_SLOTS = 2 * STAGES;
  const int RPC = fdiv_i(L * 16, p.cs), row0 = cl_rank(p) * RPC;
  for (int e = threadIdx.x; e < RPC * 8; e += NT) {
    const int rl = e >> 3, ch = e & 7;
    const int row = row0 + rl, j = row >> 4, hh = row & 15;
    cp_async16(smem_u32(&S.gst[rl * 64 + ch * 8]),
               p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + ch * 8, 16);
  }
}

// One (request b, KV pair) segment [start, end) of the request's key positions.
// Sum the nc workspace copies of one (row, 8-dim part) of request-pair bp, token j, head hh, and zero them. Copies in
// groups of 4 (loads of a group in flight together): one compact loop body, since this runs once per launch from a
// cold instruction cache (an 8-way unrolled version cost ~2x the instructions).
template <int L>
__device__ __forceinline__ void sum_copies(const Params& p, const int bp, const int j, const int hh, const int part,
                                           const bool act, float (&y)[8], float& lsum) {
  if (OKC_SC1 && p.nc == 1) {   // one copy (the common case): no copy loop, no per-copy branches (scout's census)
    if (act) {
      float* acc = p.ws_acc + ((ix_t)(bp * L + j) * 16 + hh) * 64 + part * 8;
      const float4 xa = __ldcg(reinterpret_cast<const float4*>(acc));
      const float4 xb = __ldcg(reinterpret_cast<const float4*>(acc) + 1);
      const float lc = __ldcg(p.ws_l + (bp * L + j) * 16 + hh);
      y[0] += xa.x; y[1] += xa.y; y[2] += xa.z; y[3] += xa.w;
      y[4] += xb.x; y[5] += xb.y; y[6] += xb.z; y[7] += xb.w;
      lsum += lc;
      *reinterpret_cast<float4*>(acc) = make_float4(0.f, 0.f, 0.f, 0.f);
      *(reinterpret_cast<float4*>(acc) + 1) = make_float4(0.f, 0.f, 0.f, 0.f);
      if (part == 0) p.ws_l[(bp * L + j) * 16 + hh] = 0.f;
    }
    return;
  }
  if (OKC_SC8 && p.nc == 8) {   // eight copies (the one-request q_len 8 plan): every copy's loads in one round trip
    if (act) {                   // (the rolled 4-copy loop below took two dependent L2 round trips)
      float4 xa[8], xb[8];
      float lc[8];
#pragma unroll
      for (int c = 0; c < 8; ++c) {
        const float* acc = p.ws_acc + ((ix_t)((bp * 8 + c) * L + j) * 16 + hh) * 64 + part * 8;
        xa[c] = __ldcg(reinterpret_cast<const float4*>(acc));
        xb[c] = __ldcg(reinterpret_cast<const float4*>(acc) + 1);
        lc[c] = __ldcg(p.ws_l + ((bp * 8 + c) * L + j) * 16 + hh);
      }
#pragma unroll
      for (int c = 0; c < 8; ++c) {
        y[0] += xa[c].x; y[1] += xa[c].y; y[2] += xa[c].z; y[3] += xa[c].w;
        y[4] += xb[c].x; y[5] += xb[c].y; y[6] += xb[c].z; y[7] += xb[c].w;
        lsum += lc[c];
        float* acc = p.ws_acc + ((ix_t)((bp * 8 + c) * L + j) * 16 + hh) * 64 + part * 8;
        *reinterpret_cast<float4*>(acc) = make_float4(0.f, 0.f, 0.f, 0.f);
        *(reinterpret_cast<float4*>(acc) + 1) = make_float4(0.f, 0.f, 0.f, 0.f);
        if (part == 0) p.ws_l[((bp * 8 + c) * L + j) * 16 + hh] = 0.f;
      }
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
      if (act && c < p.nc) {
        const float* acc = p.ws_acc + ((ix_t)((bp * p.nc + c) * L + j) * 16 + hh) * 64 + part * 8;
        xa[u] = __ldcg(reinterpret_cast<const float4*>(acc));
        xb[u] = __ldcg(reinterpret_cast<const float4*>(acc) + 1);
        lc[u] = __ldcg(p.ws_l + ((bp * p.nc + c) * L + j) * 16 + hh);
      }
    }
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int c = c0 + u;
      if (act && c < p.nc) {
        y[0] += xa[u].x; y[1] += xa[u].y; y[2] += xa[u].z; y[3] += xa[u].w;
        y[4] += xb[u].x; y[5] += xb[u].y; y[6] += xb[u].z; y[7] += xb[u].w;
        lsum += lc[u];
        float* acc = p.ws_acc + ((ix_t)((bp * p.nc + c) * L + j) * 16 + hh) * 64 + part * 8;
        *reinterpret_cast<float4*>(acc) = make_float4(0.f, 0.f, 0.f, 0.f);
        *(reinterpret_cast<float4*>(acc) + 1) = make_float4(0.f, 0.f, 0.f, 0.f);
        if (part == 0) p.ws_l[((bp * p.nc + c) * L + j) * 16 + hh] = 0.f;
      }
    }
  }
}

// Last-CTA finalize of a request with one workspace copy: sum, normalize, rmsnorm * sigmoid(gate), store,
// reset the workspace. Not inlined, so a dry call early in the kernel (dry = 1: same instructions, stores off)
// pulls its code into the SM's instruction cache: this runs once per launch and is otherwise fetched cold.
template <int L, int NT>
__device__ __forceinline__ void fin_nc1(const Params& p, const int b, const int pair, const int bp, const float vscale,
                                     const int dry) {
  const int tid = threadIdx.x;
  // loads of a group of passes first (one L2 round trip per group), then math and stores; groups of 2 passes in a
  // rolled loop (this runs once per launch from a cold instruction cache: q_len 8 has 4 passes)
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
      const float* acc = p.ws_acc + ((ix_t)(bp * L + j) * 16 + hh) * 64 + part * 8;
      xa[u] = __ldcg(reinterpret_cast<const float4*>(acc));
      xb[u] = __ldcg(reinterpret_cast<const float4*>(acc) + 1);
      lc[u] = __ldcg(p.ws_l + (bp * L + j) * 16 + hh);
      graw[u] = *reinterpret_cast<const uint4*>(p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + part * 8);
    }
#pragma unroll
    for (int u = 0; u < GP; ++u) {
      const int rr = (p0 + u) * (NT / 8) + (tid >> 3);
      const int j = rr >> 4, hh = rr & 15;
      float* acc = p.ws_acc + ((ix_t)(bp * L + j) * 16 + hh) * 64 + part * 8;
      if (!dry) {
        *reinterpret_cast<float4*>(acc) = make_float4(0.f, 0.f, 0.f, 0.f);
        *(reinterpret_cast<float4*>(acc) + 1) = make_float4(0.f, 0.f, 0.f, 0.f);
        if (part == 0) p.ws_l[(bp * L + j) * 16 + hh] = 0.f;
      }
      const float inv = lc[u] > 0.f ? __fdividef(vscale, lc[u]) : 0.f;
      float y[8] = {pr8(xa[u].x * inv), pr8(xa[u].y * inv), pr8(xa[u].z * inv), pr8(xa[u].w * inv),
                    pr8(xb[u].x * inv), pr8(xb[u].y * inv), pr8(xb[u].z * inv), pr8(xb[u].w * inv)};
      float ss = 0.f;
#pragma unroll
      for (int e = 0; e < 8; ++e) ss += y[e] * y[e];
      ss = oct_sum(ss);
      const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
      const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw[u]);
      uint4 ov;
      uint32_t* ow = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float2 gt = __bfloat1622float2(g2[e]);
        const float s0 = sigm(gt.x), s1 = sigm(gt.y);
        __nv_bfloat162 r2 = __floats2bfloat162_rn(y[2 * e] * rn * s0, y[2 * e + 1] * rn * s1);
        ow[e] = *reinterpret_cast<uint32_t*>(&r2);
      }
      if (!dry) *reinterpret_cast<uint4*>(p.out + (ix_t)(b * L + j) * (p.Hq * 64) + (16 * pair + hh) * 64 + part * 8) = ov;
    }
  }
}

// OKC_PATCHNI: the q_len 8 flat loop's rare new-row patch as a call, so ptxas cannot hoist its bounds math into the
// common path of every tile
template <int L, int NT, bool PTR, class SM>
__device__ __noinline__ bool ws_patch_ni(SM* Sp, int i, int st, int start, int seq, int end, int tid) {
  SM& S = *Sp;
  const int t0 = start + i * TILE;
  const int lo = max(t0, seq), hi = min(t0 + TILE, end);
  if (lo < hi) {
    for (int e = tid; e < (hi - lo) * 8; e += NT) {
      const int pos = lo + (e >> 3), c = e & 7, r = pos - t0;
      const int sw = ((c ^ (r & 7)) << 4);
      *reinterpret_cast<uint4*>(S.k + st * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.kn + (pos - seq) * ROWB + c * 16);
      if constexpr (!PTR)
        *reinterpret_cast<uint4*>(S.v + st * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + c * 16);
    }
    if (L == 8) fence_proxy_async();
  }
  return lo < hi;
}

template <int L, bool FLAT, int ROLE, int MODE = 0>
__device__ __forceinline__ bool segment(const Params& p, Smem<L, FLAT>& S, const int b_, const int pair_, const bool first,
                                        const int start_, const int end_, const int seq_, const int n_keys_,
                                        const int copy_, const int chunk_, const int tb_ = 0, const int seq_real_ = 0,
                                        const bool skip_init_ = false) {
  // (returns false only in the OKC_SPEC builds, when the speculated length missed: nothing global was written yet and
  // the caller re-runs the segment with the real length)
  // per-segment values as lane-0 broadcasts (OKC_UARGS): provably warp-uniform, so ptxas keeps the address math
  // derived from them in uniform registers (they come from shared memory or per-CTA math, uniform but unproven)
#if OKC_UARGS
#define UNI(x) __shfl_sync(0xffffffffu, (x), 0)
#else
#define UNI(x) (x)
#endif
  const int b = UNI(b_), pair = UNI(pair_), start = UNI(start_), end = UNI(end_), seq = UNI(seq_);
  const int n_keys = UNI(n_keys_), copy = UNI(copy_), chunk = UNI(chunk_), tb = UNI(tb_);
#undef UNI
  // tb: tiles this CTA's pipeline has already run (flat producer mode: the stage ring and its mbarrier phases
  // continue across segments, so the producer runs ahead into the next segment instead of draining)
  // MODE: the per-request (non-flat) kernel is built once per launch mode, so each build carries only its own
  // epilogue (once-per-launch code runs from a cold instruction cache): 1 plain split-KV, 2 clusters,
  // 3 cooperative; 0 = decided at run time (flat kernels)
  // OKC_ONE: MODE | 4 = a build for grids whose every split holds at most one tile (the host checks): the tile loop,
  // the in-loop copies and the first-tile tests fold at compile time (scout's once-path census, s1 / vs1)
  constexpr bool ONE = !FLAT && (MODE & 4) != 0;
  const bool M_CL = !FLAT && ((MODE & 3) == 0 ? p.cs > 1 : (MODE & 3) == 2);
  const bool M_COOP = (MODE & 3) == 0 ? p.coop != 0 : (MODE & 3) == 3;
  constexpr int NT = Cfg<L, FLAT>::NT;
  constexpr int STAGES = Cfg<L, FLAT>::STAGES;
  constexpr bool CONT = FLAT && Cfg<L, FLAT>::WS && OKC_CONT;
  // flat q_len 8 with FP8 PV: the producer warps (idle most of the time) build each tile's V^T for the PV wgmma
  constexpr bool PTR = (L == 8) && FLAT && Cfg<L, FLAT>::WS && OKC_PTR && PV8ON && OKC_PV8FLAT && OKC_QSS && !OKC_CONT;
  constexpr int IDX_SLOTS = 2 * STAGES;
  constexpr bool WS = Cfg<L, FLAT>::WS;
  // (OKC_UWARP: the warp index as a lane-0 broadcast, so ptxas can prove it warp-uniform and keep the addresses
  // derived from it (KV head, descriptors, buffers) in uniform registers; CUTLASS's canonical_warp_idx_sync idiom)
  const int tid = threadIdx.x, lane = tid & 31, warp = OKC_UWARP ? __shfl_sync(0xffffffffu, tid >> 5, 0) : tid >> 5;
  const int g = lane >> 2, tig = lane & 3;
  const int split = first ? 0 : 1;
  const int pairs = p.Hkv >> 1;
  const int bp = b * pairs + pair;
  const int ntiles = ONE ? 1 : (end - start + TILE - 1) / TILE;   // (ONE: a CTA without keys returned earlier)

  if constexpr (WS) {
    constexpr int NP = Cfg<L, FLAT>::NP;
    constexpr int PR = NP / 8;            // rows per producer pass
    constexpr int PK = TILE / PR;         // passes per tile
    if (!CONT && !skip_init_) {   // (OKC_EARLYBAR: the first segment's barriers were set up at kernel start)
      if (ROLE == 2 && tid == 0) {   // fresh phases for this segment (the previous one ended with every stage consumed)
        for (int st = 0; st < STAGES; ++st) {
          mbar_init_n(&S.full[st], NP);
          mbar_init_n(&S.empty[st], Cfg<L, FLAT>::F2 ? 8 : (OKC_XP_ARRALL ? NT : NT / 32));   // F2: one warpgroup per head takes each tile
        }
        if constexpr (PTR) {
          for (int k = 0; k < 2; ++k) {
            mbar_init_n(&S.vtf[k], NP);
            mbar_init_n(&S.vte[k], NT / 32);
          }
          mbar_init_n(&S.qdone, NT / 32);
        }
        mbar_fence_init();
      }
      __syncthreads();
    }
    if constexpr (ROLE == 1) {
      // ---- producer threads: 16-byte chunk (q & 7) of rows (q >> 3) + PR*k; the cache rows of every tile,
      // zeros past the range; the block's own new keys are patched in by the consumers
      const int q = tid - NT;
      if (q == 0) FPRO_STAMP(42);
      const int ch = q & 7, r0 = q >> 3;
      const int* ptr = p.page_table + (ix_t)b * p.max_pages;
      const int cache_end = min(end, seq);
      int pg[PK];
#if OKC_PFAST
      static_assert(PR % 8 == 0, "PFAST: the swizzle chunk is the same for all of a thread's rows");
      const bool pfast = OKC_OFF32 && p.off32 && p.lp == 0;
      const uint32_t pcol = (uint32_t)(pair * 128 + ch * 16);
      const uint32_t pso = r0 * ROWB + ((ch ^ (r0 & 7)) << 4);
#endif
      // OKC_TMAPG: page indices by TMA (q_len 1 flat only: f16 -2.4%, f32 -1.7%; the q_len 8 flat kernel lost ~0.7%)
      constexpr bool TMAPG_ON = OKC_TMAPG && (L == 1 || OKC_TMAPG8);
      // page indices by TMA: one 64-entry box per tile, PD tiles ahead, PS slots, producer barrier per tile
      constexpr int PS = 4, PD = 3;
      int pgb = 0;   // OKC_PGCONT: fills issued by earlier segments (slot / phase base)
      if constexpr (TMAPG_ON) {
        if constexpr (OKC_PGCONT) {
          pgb = S.pgc;
        } else {
          if (q == 0) {
            for (int st = 0; st < PS; ++st) mbar_init_n(&S.pbar[st], 1);
            mbar_fence_init();
          }
          asm volatile("bar.sync 2, %0;\n" ::"n"(NP) : "memory");
        }
      }
      // the 16-byte aligned window holding the tile's page indices; reads stay inside the table's allocation
      // (CUDA allocations are 256-byte aligned and sized in larger multiples than 16 bytes)
      const long long pt_total = (long long)p.B * p.max_pages;
      const long long pt_lim = (pt_total + 3) & ~3LL;
      auto fetch_pages = [&](int x) {
        if (q == 0 && x < ntiles) {
          const int slot = (pgb + x) % PS;
          const long long e0 = (long long)b * p.max_pages + ((start + x * TILE) >> p.lp);
          const long long w0 = e0 & ~3LL;
          const long long w1 = min(pt_lim, (e0 + 64 + 3) & ~3LL);
          const int bytes = (int)(w1 - w0) * 4;
          mbar_expect_tx(&S.pbar[slot], bytes);
          bulk_load(&S.pidx[slot][0], p.page_table + w0, bytes, &S.pbar[slot]);
        }
      };
      if constexpr (TMAPG_ON) {
        for (int x = 0; x < PD; ++x) fetch_pages(x);
      }
      auto load_pages_t = [&](int x, int* dst) {
        const int slot = (pgb + x) % PS;
        mbar_wait_full(&S.pbar[slot], ((pgb + x) / PS) & 1);
        const int fp = (start + x * TILE) >> p.lp;
        const int dl = (int)(((long long)b * p.max_pages + fp) & 3);   // window offset of the first page
#pragma unroll
        for (int k = 0; k < PK; ++k) {
          const int pos = start + x * TILE + r0 + PR * k;
          dst[k] = (pos < cache_end) ? S.pidx[slot][(pos >> p.lp) - fp + dl] : 0;
        }
      };
      auto load_pages = [&](int x, int* dst) {
#pragma unroll
        for (int k = 0; k < PK; ++k) {
          const int pos = start + x * TILE + r0 + PR * k;
          dst[k] = (x < ntiles && pos < cache_end) ? __ldg(ptr + (pos >> p.lp)) : 0;
        }
      };
      if constexpr (!TMAPG_ON) load_pages(0, pg);
      if (OKC_FPRO >= 2 && q == 0) {   // (debug) when the first tile's page indices have landed
        asm volatile("" :: "r"(pg[0]), "r"(pg[PK - 1]));
        volatile int sink = pg[0] + pg[PK - 1];
        (void)sink;
        FPRO_STAMP(45);
      }
      // OKC_PTR: tile y's V (both KV heads) -> V^T slot y & 1 (72 x 64 per head: 64 dims + 8 rows of e4m3 ones for the
      // row sums, keys permuted to the P register order, K-major, 64B swizzle), the layout the PV wgmma reads
      auto ptr_transpose = [&](int y) {
        if constexpr (PTR) {
          const int sty = (tb + y) % STAGES;
          if (y == 0) {   // the q staging in S.kvq is read and S.kn / S.vn are staged: write the ones rows
            mbar_wait_full(&S.qdone, 0);
            for (int e = q; e < 4 * 32; e += NP)
              *reinterpret_cast<uint4*>(S.kvq + (e >> 5) * 4608 + 4096 + (e & 31) * 16) =
                  make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u);
          }
          mbar_wait_full(&S.full[sty], ((tb + y) / STAGES) & 1);   // tile y landed
          const int t0 = start + y * TILE;
          const int nlo = max(t0, seq), nhi = min(t0 + TILE, end);
          if (nlo < nhi) {   // the block's own new values (the consumers patch the new keys)
            for (int e = q; e < (nhi - nlo) * 8; e += NP) {
              const int pos = nlo + (e >> 3), c = e & 7, r = pos - t0;
              *reinterpret_cast<uint4*>(S.v + sty * STAGE_BYTES + r * ROWB + ((c ^ (r & 7)) << 4)) =
                  *reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + c * 16);
            }
            asm volatile("bar.sync 2, %0;\n" ::"n"(NP) : "memory");
          }
          if (y >= 2) mbar_wait_full(&S.vte[y & 1], ((y >> 1) - 1) & 1);   // PV of tile y - 2 done with the slot
          const int pl = q & 31, pw = (q >> 5) & 3, pvq = pl & 3, pvw = pl >> 2;
          const uint32_t s0 = (pvw >= 4) ? 0x7531u : 0x6420u, s1 = (pvw >= 4) ? 0x6420u : 0x7531u;
          const int pr0 = (pvw >= 4) ? 1 : 0;
          const uint32_t o0 = 128 * pvw + ((pw ^ (pvw & 3)) << 4) + 4 * pvq + 64 * pr0;
          const uint32_t o1 = 128 * pvw + ((pw ^ (pvw & 3)) << 4) + 4 * pvq + 64 * (1 - pr0);
          const int pkey = 16 * pw + 8 * ((pl >> 3) & 1) + (pl & 7);
          const uint32_t vsrc = smem_u32(S.v + sty * STAGE_BYTES) + pkey * ROWB;
          uint8_t* vt = S.kvq + (y & 1) * 2 * 4608;
#pragma unroll
          for (int h = 0; h < 2; ++h) {
#pragma unroll
            for (int u = 0; u < 2; ++u) {
              uint32_t r0, r1, r2, r3;
              ldsm_x4_t(vsrc + (((4 * h + 2 * u + ((pl >> 3) >> 1)) ^ (pl & 7)) << 4), r0, r1, r2, r3);
#pragma unroll
              for (int g2 = 0; g2 < 2; ++g2) {
                const uint32_t R0 = g2 ? r2 : r0, R1 = g2 ? r3 : r1;
                *reinterpret_cast<uint32_t*>(vt + h * 4608 + o0 + 1024 * (2 * u + g2)) = prmt(R0, R1, s0);
                *reinterpret_cast<uint32_t*>(vt + h * 4608 + o1 + 1024 * (2 * u + g2)) = prmt(R0, R1, s1);
              }
            }
          }
          fence_proxy_async();   // V^T written with st.shared, read by the PV wgmma
          mbar_arrive(&S.vtf[y & 1]);
        }
      };
      PROF_INIT
      for (int x = 0; x < ntiles; ++x) {
        const int st = (tb + x) % STAGES;
        int pgn[PK];
        if constexpr (TMAPG_ON) {
          fetch_pages(x + PD);
          load_pages_t(x, pg);
        } else {
          load_pages(x + 1, pgn);   // in flight while this tile's copies issue
        }
        PROF_MARK(2);
        if (tb + x >= STAGES) mbar_wait_full(&S.empty[st], (((tb + x) / STAGES) - 1) & 1);
        PROF_MARK(0);
        if (x == 0 && q == 0) FPRO_STAMP(46);
        const uint32_t kb = smem_u32(S.k + st * STAGE_BYTES), vb = smem_u32(S.v + st * STAGE_BYTES);
#if OKC_PFAST
        // common tiles (every row cached, page size 1, caches below 4 GB): one shift-add per row, no per-row
        // branches (the producer's instructions take issue slots from the consumers on the same SMSPs)
        if (pfast && start + x * TILE + TILE <= cache_end) {
#pragma unroll
          for (int k = 0; k < PK; ++k) {
            const uint32_t off = ((uint32_t)pg[k] << p.lrb) + pcol;
            cp_async16(kb + pso + k * (PR * ROWB), p.k_cache + off, 16);
            cp_async16(vb + pso + k * (PR * ROWB), p.v_cache + off, 16);
          }
        } else
#endif
#pragma unroll
        for (int k = 0; k < PK; ++k) {
          const int r = r0 + PR * k;
          const int pos = start + x * TILE + r;
          const uint32_t so = r * ROWB + ((ch ^ (r & 7)) << 4);
          if (pos < cache_end) {
#if OKC_OFF32
            if (p.off32) {   // caches below 4 GB: 32-bit offsets (uniform branch)
              const uint32_t off = ((((uint32_t)pg[k] << p.lp) + (uint32_t)(pos & (p.P - 1))) << p.lrb) + (uint32_t)(pair * 128 + ch * 16);
              cp_async16(kb + so, p.k_cache + off, 16);
              cp_async16(vb + so, p.v_cache + off, 16);
            } else
#endif
            {
              const int64_t off = (((int64_t)pg[k] << p.lp) + (pos & (p.P - 1))) * p.row_bytes + pair * 128 + ch * 16;
              cp_async16(kb + so, p.k_cache + off, 16);
              cp_async16(vb + so, p.v_cache + off, 16);
            }
          } else if (pos >= end) {
            cp_async16_zero(kb + so, p.k_cache);
            cp_async16_zero(vb + so, p.v_cache);
          }
        }
        cp_async_mbar_arrive(&S.full[st]);
        if (x == 0 && q == 0) FPRO_STAMP(43);
        if constexpr (PTR) {
          if (x >= OKC_PTRD) ptr_transpose(x - OKC_PTRD);
        }
        PROF_MARK(1);
        PROF_TILE;
        if constexpr (TMAPG_ON) {
          asm volatile("bar.sync 2, %0;\n" ::"n"(NP) : "memory");   // slot x % PS is free for tile x + PS
        } else {
#pragma unroll
          for (int k = 0; k < PK; ++k) pg[k] = pgn[k];
        }
      }
      if constexpr (PTR) {
        for (int y = max(0, ntiles - OKC_PTRD); y < ntiles; ++y) ptr_transpose(y);
      }
      if constexpr (TMAPG_ON && OKC_PGCONT) {   // every producer read pgb at the segment start (tile barriers since)
        if (q == 0) S.pgc = pgb + ntiles;
      }
      PROF_DUMP;
      if constexpr (!CONT) {
        cp_wait<0>();
        __syncthreads();   // matches the consumers' end-of-segment barrier
      }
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
  const int cchunk = tid & 7, crow0 = tid >> 3;
  constexpr int RPP = NT / 8;   // rows per pass
  auto issue_kv = [&](int x, bool with_new) {
    const int st = x % STAGES;
    const int* idxs = &S.idx[(x % IDX_SLOTS) * TILE];
    bool generic = false;   // st.shared into a K stage: the wgmma (async proxy) needs a proxy fence
#if OKC_TMA
    const int nv = max(0, min(TILE, min(end, seq) - (start + x * TILE)));   // rows read from the cache
    if (p.tma) {
      if (tid == 0) mbar_expect_tx(&S.mbar[st], nv * 2 * ROWB);
      if (tid < nv) {
        const int pos = start + x * TILE + tid;
        const int row = (idxs[tid] << p.lp) + (pos & (p.P - 1));
        tma_row(S.k + st * STAGE_BYTES + tid * ROWB, &p.tk, pair * 128, row, &S.mbar[st]);
        tma_row(S.v + st * STAGE_BYTES + tid * ROWB, &p.tv, pair * 128, row, &S.mbar[st]);
      }
    }
#endif
#if OKC_BRFREE && !OKC_TMA
    // branch-free on the common path (a taken branch costs 60-100 cycles from a cold instruction cache): cached
    // rows by cp.async, rows past the range zero-filled by cp.async (src-size 0), the block's own new rows (rare)
    // by stores; the 32/64-bit offset choice once per call
    {
      const uint32_t kst = smem_u32(S.k + st * STAGE_BYTES), vst = smem_u32(S.v + st * STAGE_BYTES);
      const int t0x = start + x * TILE;
      auto rows = [&](auto o32) {
#pragma unroll
        for (int k = 0; k < TILE / RPP; ++k) {
          const int r = crow0 + RPP * k;
          const int pos = t0x + r;
          const uint32_t so = r * ROWB + ((cchunk ^ (r & 7)) << 4);
          const bool cached = pos < end && pos < seq;
          const bool issue = cached || pos >= end;
          const bool fresh = with_new && !cached && pos < end;
          const int ix = idxs[r];
          const uint8_t* ks;
          const uint8_t* vs;
          if constexpr (decltype(o32)::value) {
            const uint32_t off = ((((uint32_t)ix << p.lp) + (uint32_t)(pos & (p.P - 1))) << p.lrb) + (uint32_t)(pair * 128 + cchunk * 16);
            ks = p.k_cache + off;
            vs = p.v_cache + off;
          } else {
            const int64_t off = (((int64_t)ix << p.lp) + (pos & (p.P - 1))) * p.row_bytes + pair * 128 + cchunk * 16;
            ks = p.k_cache + off;
            vs = p.v_cache + off;
          }
          if (issue) {
            cp_async16(kst + so, cached ? ks : p.k_cache, cached ? 16 : 0);
            cp_async16(vst + so, cached ? vs : p.v_cache, cached ? 16 : 0);
          }
          if (fresh) {
            *reinterpret_cast<uint4*>(S.k + st * STAGE_BYTES + so) = *reinterpret_cast<const uint4*>(S.kn + (pos - seq) * ROWB + cchunk * 16);
            *reinterpret_cast<uint4*>(S.v + st * STAGE_BYTES + so) = *reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + cchunk * 16);
            generic = true;
          }
        }
      };
#if OKC_OFF32
      if (p.off32) rows(std::true_type{});
      else
#endif
        rows(std::false_type{});
      if (L == 8 && generic) fence_proxy_async();
      return;
    }
#endif
#if OKC_PFASTPR && OKC_OFF32 && !OKC_TMA
    // OKC_PFASTPR: every row of the tile cached (pos < min(end, seq)), page size 1, caches below 4 GB: one shift-add
    // per row, no per-row branches (the per-request issue runs from a cold instruction cache, mostly once)
    if (with_new && p.off32 && p.lp == 0 && start + x * TILE + TILE <= min(end, seq)) {   // (in-loop issues only: the
      // prologue's cold copy of the tile-0 issue stays the plain one, s1 measured +1.5% with it)
      const uint32_t kst = smem_u32(S.k + st * STAGE_BYTES), vst = smem_u32(S.v + st * STAGE_BYTES);
      const uint32_t col = (uint32_t)(pair * 128 + cchunk * 16);
#pragma unroll
      for (int k = 0; k < TILE / RPP; ++k) {
        const int r = crow0 + RPP * k;
        const uint32_t so = r * ROWB + ((cchunk ^ (r & 7)) << 4);
        const uint32_t off = ((uint32_t)idxs[r] << p.lrb) + col;
        cp_async16(kst + so, p.k_cache + off, 16);
        cp_async16(vst + so, p.v_cache + off, 16);
      }
      return;
    }
#endif
#pragma unroll
    for (int k = 0; k < TILE / RPP; ++k) {
      const int r = crow0 + RPP * k;
      const int pos = start + x * TILE + r;
      const int sw = ((cchunk ^ (r & 7)) << 4);
      uint8_t* dk = S.k + st * STAGE_BYTES + r * ROWB + sw;
      uint8_t* dv = S.v + st * STAGE_BYTES + r * ROWB + sw;
      if (pos < end && pos < seq) {
#if OKC_TMA
        if (p.tma) continue;
#endif
#if OKC_OFF32
        if (p.off32) {   // caches below 4 GB: 32-bit offsets (uniform branch)
          const uint32_t off = ((((uint32_t)idxs[r] << p.lp) + (uint32_t)(pos & (p.P - 1))) << p.lrb) + (uint32_t)(pair * 128 + cchunk * 16);
          cp_async16(smem_u32(dk), p.k_cache + off, 16);
          cp_async16(smem_u32(dv), p.v_cache + off, 16);
        } else
#endif
        {
          const int64_t row = ((int64_t)idxs[r] << p.lp) + (pos & (p.P - 1));
          const int64_t off = row * p.row_bytes + pair * 128 + cchunk * 16;
          cp_async16(smem_u32(dk), p.k_cache + off, 16);
          cp_async16(smem_u32(dv), p.v_cache + off, 16);
        }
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
#if OKC_BRFREE
    // predicated: one select-built copy per thread, invalid entries zero-filled (never read)
    const int pos = start + y * TILE + prow;
    const bool val = pos < end && pos < seq;
    if (phalf == 0 && prow < TILE && y < ntiles)
      cp_async4z(smem_u32(&S.idx[(y % IDX_SLOTS) * TILE + prow]), val ? pt_row + (pos >> p.lp) : pt_row, val ? 4 : 0);
#else
    if (phalf == 0 && prow < TILE && y < ntiles) {
      const int pos = start + y * TILE + prow;
      if (pos < end && pos < seq) cp_async4(smem_u32(&S.idx[(y % IDX_SLOTS) * TILE + prow]), pt_row + (pos >> p.lp));
    }
#endif
  };
  // producer mode: wait for stage `st` (tile i) and write the block's own new keys / values into it
  auto ws_patch = [&](int i, int st) {   // the block's own new rows (positions >= seq) into tile i's stage
""",
    _DE21,
    r"""        if constexpr (!PTR)
          *reinterpret_cast<uint4*>(S.v + st * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + c * 16);
      }
      if (L == 8) fence_proxy_async();
    }
    return lo < hi;
  };
  auto ws_acquire = [&](int i, int st) {
    mbar_wait_full(&S.full[st], ((tb + i) / STAGES) & 1);
""",
    _DE21,
    r"""        if constexpr (!PTR)   // (OKC_PTR: the producers patch the values before their transpose)
          *reinterpret_cast<uint4*>(S.v + st * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + c * 16);
      }
      if (L == 8) fence_proxy_async();
    }
    return lo < hi;
  };

  // ---- 1. page indices of the first STAGES-1 tiles; raw q / k / v rows into registers ----
#if OKC_TMA
  if (p.tma && tid == 0) {   // fresh phases per segment (every earlier fill was consumed)
    for (int st = 0; st < STAGES; ++st) mbar_init(&S.mbar[st]);
    mbar_fence_init();
  }
#endif
  int tidL = tid, partL = part;   // (OKC_LATETID: re-read after the page-index copies are issued)
  constexpr int QPASS = L * 16 / RPP;            // L*16 rows, RPP rows per pass
  const bool has_new = end > seq;
  constexpr int KPASS = (L * 4 + RPP - 1) / RPP; // L*4 rows (k, v of 2 heads), RPP rows per pass
  constexpr bool QDIR = OKC_QDIRECT && L == 8 && !WS && !Cfg<L, FLAT>::S2 && PV8ON && OKC_QSS && OKC_SM90 && OKC_Q8RAW &&
                        (!FLAT || OKC_PV8FLAT);
  constexpr bool IDXF = OKC_IDXFIRST && !WS && !Cfg<L, FLAT>::S2 && !OKC_PDLKV;
#if OKC_PDLKV
  if (__builtin_expect(p.pdlf != 0, 0)) {   // (unlikely: the standalone path falls through, no taken branch)
    // OKC_PDLKV, PDL launches only (decode_layer): everything the preceding kernel does not write first -- page
    // indices, the small constants, the first tiles' K/V (past keys) -- then griddepcontrol.wait, so the K/V flight
    // overlaps the qkv kernel's tail; q and the new k / v (its output) as direct 16-byte loads (each thread stages
    // the chunk it processes), outside the cp.async groups. (Standalone this order loses: q lands later.)
    if constexpr (!WS) {
#pragma unroll
      for (int y = 0; y < STAGES - 1; ++y) issue_idx(y);
    }
    if (tid < 8) cp_async16(smem_u32(&S.ifreq[tid * 4]), p.inv_freq + tid * 4, 16);
    else if (tid == 8) cp_async4(smem_u32(&S.scl[0]), p.k_scale);
    else if (tid == 9) cp_async4(smem_u32(&S.scl[1]), p.v_scale);
    else if ((OKC_SENSE2 || OKC_PARITY) && !FLAT && M_COOP && tid == 10)
      cp_async4(smem_u32(&S.sense), p.ws_cnt + 24576 + bp);
    else if (tid >= 16 && tid < 16 + L) {
      const int jj = tid - 16;
      asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(smem_u32(&S.cloc[jj])), "l"(p.cache_loc + b * L + jj));
    }
    cp_commit();
    cp_wait<0>();
    csync<WS, NT>();
    DBG(1);
    if constexpr (!WS) {
      constexpr int PRE = Cfg<L, FLAT>::S2 ? STAGES - 2 : STAGES - 1;
#pragma unroll 1
      for (int k = 0; k < STAGES - 1; ++k) {
        if (k < PRE && k < ntiles) issue_kv(k, false);
        issue_idx(k + STAGES - 1);
        if (k < PRE - 1 || k == STAGES - 2) cp_commit();
      }
    }
    DBG(8);
    pdl_wait();
    if (M_CL) cluster_stage_gate<L>(p, S, b, pair);
#pragma unroll
    for (int ps = 0; ps < QPASS; ++ps) {
      const int rr = ps * RPP + (tid >> 3);
      const uint4 v = __ldcg(reinterpret_cast<const uint4*>(p.qkv + (ix_t)(b * L + (rr >> 4)) * p.ld_qkv + (16 * pair + (rr & 15)) * 64 + (tid & 7) * 8));
      *reinterpret_cast<uint4*>(&S.qst()[rr * 64 + (tid & 7) * 8]) = v;
    }
    if (has_new) {
#pragma unroll
      for (int ps = 0; ps < KPASS; ++ps) {
        const int rr = ps * RPP + (tid >> 3);
        if (rr < L * 4) {
          const int kind = rr / (2 * L), jj = (rr % (2 * L)) >> 1, hh = rr & 1;
          const int col = (kind == 0 ? p.Hq : p.Hq + p.Hkv) * 64 + (2 * pair + hh) * 64 + (tid & 7) * 8;
          *reinterpret_cast<uint4*>(&S.kvst[rr * 64 + (tid & 7) * 8]) =
              __ldcg(reinterpret_cast<const uint4*>(p.qkv + (ix_t)(b * L + jj) * p.ld_qkv + col));
        }
      }
    }
    if (split == 0 && (FLAT || !M_CL)) {
      tfor<L * 16, NT>(tid, [&](int e) {
        const __nv_bfloat16* gp = p.qkv + (ix_t)(b * L + (e >> 4)) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + (e & 15)) * 64;
        asm volatile("prefetch.global.L2 [%0];" ::"l"(gp));
      });
    }
  } else
#endif
  {
  if constexpr (!WS) {
#pragma unroll
    for (int y = 0; y < STAGES - 1; ++y) issue_idx(y);
  }
  cp_commit();
  if (OKC_LATETID && !WS && (MODE & 8)) {   // (speculative builds only: Oct 26 01:33, vs1 -3%, vf1 -1.6%, but s32/vs32 +1.5%) a late copy of tid: the q / new-row / table math below cannot be hoisted above the page-index
    // copies (or out of the speculative retry loop to the kernel top: scout's v200 census, segment head 21 -> 62/97)
    asm volatile("mov.u32 %0, %%tid.x;" : "=r"(tidL));
    partL = tidL & 7;
  }

  pdl_wait();   // qkv (q, new k / v, gate) is the preceding kernel's output; nothing above reads or writes it
  if (tid == 0) FPRO_STAMP(44);
  // raw q rows: L*16 rows x 128 B = 8 chunks of 16 B per row
  tfor<L * 16 * 8, NT>(tidL, [&](int e) {   // (straight-line: no loop branches on the once-path)
    const int rr = e >> 3, ch = e & 7;
    const int j = rr >> 4, hh = rr & 15;
    cp_async16(smem_u32(&S.qst()[rr * 64 + ch * 8]), p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (16 * pair + hh) * 64 + ch * 8, 16);
  });
  if (has_new) {
    tfor<L * 4 * 8, NT>(tidL, [&](int e) {   // (straight-line: no loop branches on the once-path)
      const int rr = e >> 3, ch = e & 7;
      const int kind = rr / (2 * L), jj = (rr % (2 * L)) >> 1, hh = rr & 1;
      const int col = (kind == 0 ? p.Hq : p.Hq + p.Hkv) * 64 + (2 * pair + hh) * 64 + ch * 8;
      cp_async16(smem_u32(&S.kvst[rr * 64 + ch * 8]), p.qkv + (ix_t)(b * L + jj) * p.ld_qkv + col, 16);
    });
  }
  if (M_CL) cluster_stage_gate<L>(p, S, b, pair);
  // small per-call constants: staged with the same group instead of cold loads in the middle of the prologue
  if (tidL < 8) cp_async16(smem_u32(&S.ifreq[tidL * 4]), p.inv_freq + tidL * 4, 16);
  else if (tidL == 8) cp_async4(smem_u32(&S.scl[0]), p.k_scale);
  else if (tidL == 9) cp_async4(smem_u32(&S.scl[1]), p.v_scale);
  else if ((OKC_SENSE2 || OKC_PARITY) && !FLAT && M_COOP && tidL == 10)   // the coop barrier's flag / epoch, early
    cp_async4(smem_u32(&S.sense), p.ws_cnt + 24576 + bp);
  else if (tidL >= 16 && tidL < 16 + L) {
    const int jj = tidL - 16;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(smem_u32(&S.cloc[jj])), "l"(p.cache_loc + b * L + jj));
  }
  cp_commit();
  if (split == 0 && (FLAT || !M_CL)) {  // warm L2 with the gate rows for whichever CTA finishes last
    tfor<L * 16, NT>(tidL, [&](int e) {   // (straight-line: no loop branches on the once-path)
      const __nv_bfloat16* gp = p.qkv + (ix_t)(b * L + (e >> 4)) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + (e & 15)) * 64;
      asm volatile("prefetch.global.L2 [%0];" ::"l"(gp));
    });
  }

  // ---- 2. K/V of the first STAGES-1 tiles in flight as soon as their page indices land ----
  // OKC_IDXFIRST (per-request kernels): wait for the page-index group only (committed first, 256 B); the q / new
  // k,v / constants group (up to 16 KB) may still be in flight while the K/V copies go out
  cp_wait<IDXF ? 1 : 0>();
  csync<WS, NT>();
  if constexpr (!FLAT && (MODE & 8) != 0) {
    // OKC_SPEC: this CTA's ranges and page indices came from the speculated length (see the kernel); the real
    // cache_seqlens value has landed by now (it was loaded alongside the indices). On a miss, nothing global has been
    // written: drain the copies and let the caller redo the segment with the real length (today's path)
    if (seq_real_ != seq) {
      cp_wait<0>();
      __syncthreads();
      return false;
    }
  }
  DBG(1);
  if constexpr (!WS) {
    constexpr int PRE = Cfg<L, FLAT>::S2 ? STAGES - 2 : STAGES - 1;   // two streams: one cp.async group per tile, the loop issues pairs
    bool one = false;
#if OKC_ONETILE && OKC_OFF32 && !OKC_TMA
    // OKC_ONETILE: a CTA with a single fully cached tile (page size 1, caches < 4 GB): its copies straight-line (one
    // shift-add per row), none of the loop / per-row tests / issue_idx past the last tile, then the commits the
    // pipeline's group count expects (scout's census: ~168 instr, 11 taken branches here on s1, cold)
    if (ONE && !Cfg<L, FLAT>::S2 && p.off32 && p.lp == 0 && (OKC_ONENEW || start + TILE <= min(end, seq))) {
      one = true;
      const uint32_t kst = smem_u32(S.k), vst = smem_u32(S.v);
      const uint32_t col = (uint32_t)(pair * 128 + cchunk * 16);
      const int cend = min(end, seq);
#pragma unroll
      for (int k = 0; k < TILE / RPP; ++k) {
        const int r = crow0 + RPP * k;
        const uint32_t so = r * ROWB + ((cchunk ^ (r & 7)) << 4);
        if constexpr (OKC_ONEPRED) {
          // branch-free (scout's v200 census: the per-row branches cost 16 instr + 4 taken branches per warp, cold):
          // cached rows copy, rows past the range zero-fill (masked out of S; V must be finite), the block's new
          // rows are skipped (written by the patch pass after the new-k/v pass)
          const int pr = start + r;
          const bool cached = !OKC_ONENEW || pr < cend;
          const bool doit = cached || pr >= end;
          const uint32_t off = ((uint32_t)S.idx[r] << p.lrb) + col;   // (zero-filled index past the cached rows)
          cp_async16_pred(kst + so, p.k_cache + off, cached ? 16 : 0, doit);
          cp_async16_pred(vst + so, p.v_cache + off, cached ? 16 : 0, doit);
        } else if (!OKC_ONENEW || start + r < cend) {
          const uint32_t off = ((uint32_t)S.idx[r] << p.lrb) + col;
          cp_async16(kst + so, p.k_cache + off, 16);
          cp_async16(vst + so, p.v_cache + off, 16);
        } else if (start + r >= end) {   // (OKC_ONENEW) past the range: zero (masked out of S; V must be finite)
          cp_async16_zero(kst + so, p.k_cache);
          cp_async16_zero(vst + so, p.v_cache);
        }   // (the block's new rows: written by the patch pass after the new-k/v pass, as with the general issue)
      }
#pragma unroll
      for (int k = 0; k < STAGES - 1; ++k) cp_commit();
    }
#endif
    if (!one) {
#if OKC_PREUNR
#pragma unroll
#else
#pragma unroll 1
#endif
    for (int k = 0; k < STAGES - 1; ++k) {   // (unrolled: no loop branches; rolled: one copy of the issue code)
      if (k < PRE && k < ntiles) issue_kv(k, false);
      issue_idx(k + STAGES - 1);
      if (k < PRE - 1 || k == STAGES - 2) cp_commit();
    }
    }
  }
  DBG(8);
  }

  if constexpr (IDXF) {   // the q group (all but the STAGES-1 K/V groups just committed), visible to every thread
    cp_wait<STAGES - 1>();
    csync<WS, NT>();
  }
  // ---- 3. while they load: RoPE table, queries, the block's new keys / values ----
  if (p.rope) {
    tfor<L * 32, NT>(tidL, [&](int e) {   // (straight-line: no loop branches on the once-path)
      const int j = e >> 5, i = e & 31;
      const float ang = (float)(seq + j) * S.ifreq[i];   // fp32 angle, as the reference builds it
      float sv, cv;
#if OKC_FASTSC
      // Cody-Waite reduction mod 2 pi with a 3-part constant (6.25 has 5 significant bits: exact products for
      // |k| < 2^19, angles up to ~3e6), then the hardware sin / cos on [-pi, pi]: ~5e-7 absolute, against
      // ~30 cold instructions (and a Payne-Hanek call above |x| ~ 1e5) for the accurate sincosf
      const float kq = rintf(ang * 0.15915493667125702f);
      float rr = fmaf(-kq, 6.25f, ang);
      rr = fmaf(-kq, 0.03318530693650246f, rr);
      rr = fmaf(-kq, 2.430837753308879e-10f, rr);
      __sincosf(rr, &sv, &cv);
#else
      sincosf(ang, &sv, &cv);
#endif
      S.cs[e] = cv;
      S.sn[e] = sv;
    });
  }
  csync<WS, NT>();
  DBG(9);

  const float kscale = S.scl[0], vscale = S.scl[1];
  const float sl2 = p.scale_log2 * kscale;

  if constexpr (QDIR && OKC_QP16) {
    // OKC_QP16 (q_len 8, QDIRECT): four threads per query row, 16 dims each (half the passes of the 8-thread
    // layout, two shuffle levels instead of three, one 16-byte e4m3 store); same math per element
    constexpr int RP4 = NT / 4;                    // rows per pass
    constexpr int QP4 = L * 16 / RP4;
    const int q4 = tidL & 3;
#pragma unroll
    for (int ps = 0; ps < QP4; ++ps) {
      const int rr = ps * RP4 + (tidL >> 2);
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
      const int r4 = j * 8 + gg4, kb = q4 * 16;
      *reinterpret_cast<uint4*>(S.q8s + hk4 * 4096 + r4 * 64 + (((kb >> 4) ^ ((r4 >> 1) & 3)) << 4)) =
          make_uint4(e4m3x4f(x[0], x[1], x[2], x[3]), e4m3x4f(x[4], x[5], x[6], x[7]),
                     e4m3x4f(x[8], x[9], x[10], x[11]), e4m3x4f(x[12], x[13], x[14], x[15]));
    }
  } else
#if OKC_QROLL
#pragma unroll 1   // one copy of the pass (it runs once per launch from a cold instruction cache)
#else
#pragma unroll
#endif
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
    // (q_len 8 on sm_90 rounds the query to e4m3: keep it unit-RMS like SGLang does -- pre-scaling it by the
    // kv scale would push it into e4m3's subnormals -- and scale the scores instead)
    const float qsc = (L == 8 && OKC_SM90 && OKC_Q8RAW) ? 1.f : sl2;
    const int hk = hh >> 3, gg = hh & 7;
    if constexpr (QDIR) {
      // OKC_QDIRECT: straight to the e4m3 A tile of the SS QK^T wgmma (64-byte rows, 16-byte chunks swizzled by
      // (row >> 1) & 3), one fp32 -> e4m3 rounding, no f16 staging / re-read (scout's census: ~90 instr / warp)
      const int r = j * 8 + gg, kb = partL * 8;
      *reinterpret_cast<uint2*>(S.q8s + hk * 4096 + r * 64 + (((kb >> 4) ^ ((r >> 1) & 3)) << 4) + (kb & 15)) =
          make_uint2(e4m3x4f(x[0], x[1], x[2], x[3]), e4m3x4f(x[4], x[5], x[6], x[7]));
      continue;
    }
#pragma unroll
    for (int e = 0; e < 4; ++e) qwp[e] = pack_h2(x[2 * e] * qsc, x[2 * e + 1] * qsc);
    if constexpr (L == 1) { const uint32_t t1 = qwp[1]; qwp[1] = qwp[2]; qwp[2] = t1; }   // (scout: quad order 0,2,1,3)
    if constexpr (WS) {   // in place over the raw row (same thread, same 16 bytes)
      *reinterpret_cast<uint4*>(S.kvq + rr * 128 + partL * 16) = qw;
    } else {
      uint8_t* qs = (hk ? S.v : S.k) + (STAGES - 1) * STAGE_BYTES;
      *reinterpret_cast<uint4*>(qs + (j * 8 + gg) * 128 + partL * 16) = qw;
    }
  }
  if constexpr (QDIR) fence_proxy_async();   // the e4m3 q tile (st.shared) is read by the wgmma after the loop's first barrier
  DBG(10);

  if (has_new) {
#pragma unroll
    for (int ps = 0; ps < KPASS; ++ps) {
      const int rr = ps * RPP + (tidL >> 3);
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
        sc = __fdividef(1.f, kscale);   // (MUFU.RCP: no IEEE slow-path call and its branches on the once-path;
      } else {                          //  exact for the power-of-two scales)
        sc = __fdividef(1.f, vscale);
      }
      if (live) {
        uint32_t w0 = 0, w1 = 0;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          w0 |= (uint32_t)to_e4m3(x[e] * sc) << (8 * e);
          w1 |= (uint32_t)to_e4m3(x[4 + e] * sc) << (8 * e);
        }
        uint8_t* dst = (kind == 0 ? S.kn : S.vn) + jj * ROWB + hh * 64 + partL * 8;
        *reinterpret_cast<uint2*>(dst) = make_uint2(w0, w1);
        const int pos = seq + jj;
        if (pos >= start && pos < end) {
          const int64_t row = S.cloc[jj];
          uint8_t* g8 = const_cast<uint8_t*>(cache_row(kind == 0 ? p.k_cache : p.v_cache, p, row, (2 * pair + hh) * 64 + partL * 8));
          *reinterpret_cast<uint2*>(g8) = make_uint2(w0, w1);
        }
      }
    }
  }
  csync<WS, NT>();
  DBG(11);
  if (!WS && has_new) {
    // new-token rows of the tiles already issued (their cached rows are in flight with cp.async)
    for (int x = 0; x < (Cfg<L, FLAT>::S2 ? STAGES - 2 : STAGES - 1) && x < ntiles; ++x) {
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

  if constexpr (!FLAT && OKC_FINWARM) {   // warm the cold last-CTA finalize code while the first tiles load
    if (p.cs <= 1 && !p.coop && p.nc == 1) fin_nc1<L, NT>(p, b, pair, bp, 0.f, 1);
  }
  DBG(2);
  // ---- consumer state ----
  constexpr int MT = 1;                    // m-tiles per warp
  constexpr int NROW = (L == 1) ? 1 : 2;   // rows per thread
  constexpr bool S2 = Cfg<L, FLAT>::S2;
  constexpr bool F2 = Cfg<L, FLAT>::F2;
  const int sid = (S2 || F2) ? (warp >> 3) : 0;            // two streams: warps 8..15
  // (OKC_INV2: lane-0 broadcasts, so ptxas keeps them in uniform registers instead of re-deriving them every tile)
  const int hk = OKC_INV2 ? __shfl_sync(0xffffffffu, (L == 1) ? (warp & 1) : ((warp & 7) >> 2), 0)
                          : ((L == 1) ? (warp & 1) : ((warp & 7) >> 2));      // L==8: warpgroup = KV head
  const int wsub = OKC_INV2 ? __shfl_sync(0xffffffffu, (L == 1) ? (warp >> 1) : (warp & 3), 0)
                            : ((L == 1) ? (warp >> 1) : (warp & 3));    // L==1: key half; L==8: m-tile (tokens 2*wsub, 2*wsub+1)
  const int wgi = (S2 || F2) ? 2 * sid + hk : hk;          // named barrier of this warpgroup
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
  const int hi_all = OKC_INV2 ? __shfl_sync(0xffffffffu, min(end - 1, seq), 0) : min(end - 1, seq);

  if constexpr (L == 1) {
  // Q A-fragments (f16, pre-scaled to log2 units) for 4 k-steps of 16 dims: thread holds dims
  // 16*tig + 4*ks + {0,1} (a0) and + {2,3} (a2); the K B-fragments use the same dims.
  uint32_t qa[4][2];
  {
    const uint8_t* qs = WS ? S.kvq + hk * 8 * 128 : (hk ? S.v : S.k) + (STAGES - 1) * STAGE_BYTES;
    const uint4 l0 = *reinterpret_cast<const uint4*>(qs + g * 128 + 32 * tig);
    const uint4 l1 = *reinterpret_cast<const uint4*>(qs + g * 128 + 32 * tig + 16);
    // (scout: chunk words stored (0, 2, 1, 3): l0 = {ks0 a0, ks1 a0, ks0 a2, ks1 a2}, l1 the same for ks 2, 3)
    qa[0][0] = l0.x; qa[0][1] = l0.y; qa[1][0] = l0.z; qa[1][1] = l0.w;
    qa[2][0] = l1.x; qa[2][1] = l1.y; qa[3][0] = l1.z; qa[3][1] = l1.w;
  }

  PROF_INIT
  for (int i = 0; i < ntiles; ++i) {
    if constexpr (WS) {
      if (ws_acquire(i, (tb + i) % STAGES)) csync<WS, NT>();
      PROF_MARK(0);
      if (i == 0) DBG(12);
    } else {
      cp_wait<STAGES - 2>();
#if OKC_TMA
      if (p.tma) mbar_wait(&S.mbar[i % STAGES], (i / STAGES) & 1);
#endif
      __syncthreads();
      PROF_MARK(0);
      if (i == 0) DBG(12);
      if (i + STAGES - 1 < ntiles) issue_kv(i + STAGES - 1, true);
      issue_idx(i + 2 * STAGES - 2);
      cp_commit();
      PROF_MARK(1);
    }

#if OKC_NOCOMPUTE
    if constexpr (WS) { __syncwarp(); if (lane == 0) mbar_arrive(&S.empty[(tb + i) % STAGES]); }
    continue;
#endif
    const uint8_t* K = S.k + ((tb + i) % STAGES) * STAGE_BYTES;
    const uint8_t* V = S.v + ((tb + i) % STAGES) * STAGE_BYTES;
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
    for (int nt = 0; nt < 4; ++nt) {   // (scout: unpadded quads; even k-steps -> rows g of se, odd -> rows g+8 of so)
      float se[4] = {0.f, 0.f, 0.f, 0.f}, so[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        mma_f16(se, qa[2 * h][0], qa[2 * h][1], qa[2 * h + 1][0], qa[2 * h + 1][1], cvt2(kw[nt][2 * h]), cvt2h(kw[nt][2 * h]));
        mma_f16(so, qa[2 * h][0], qa[2 * h][1], qa[2 * h + 1][0], qa[2 * h + 1][1], cvt2(kw[nt][2 * h + 1]), cvt2h(kw[nt][2 * h + 1]));
      }
      s[nt][0] = se[0] + so[2]; s[nt][1] = se[1] + so[3]; s[nt][2] = 0.f; s[nt][3] = 0.f;
    }
    PROF_MARK(2);
    if (!interior) {
#pragma unroll
      for (int nt = 0; nt < 4; ++nt)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int pos = t0 + 32 * wsub + 8 * nt + 2 * tig + e;
          if (pos >= end) s[nt][e] = -INFINITY;
        }
    }
    float mx = -INFINITY;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) mx = fmaxf(mx, fmaxf(s[nt][0], s[nt][1]));
#if OKC_LAZY1
    // lazy offset (log2 units, in m_r): P = 2^(s - m_r) <= 2^8 in f16; the offset moves (with a rescale of o and l)
    // only when a score passes it by 8 or on the first tile with keys. The check needs no row reduction: any such
    // score shows in its own thread's partial max (warp-uniform vote, then quad shuffles only when needed).
    if (__any_sync(0xffffffffu, (m_r[0] == -INFINITY) || (mx > m_r[0] + 8.f))) {
      const float mq = quad_max(mx);
      const float nd = (m_r[0] == -INFINITY) ? mq : fmaxf(mq, m_r[0]);
      if (m_r[0] != -INFINITY && nd != m_r[0]) {
        const float alpha = ex2(m_r[0] - nd);
        l_r[0] *= alpha;
#pragma unroll
        for (int t = 0; t < 8; ++t) { o[0][t][0] *= alpha; o[0][t][1] *= alpha; }
      }
      m_r[0] = nd;
    }
    const float m_new = m_r[0];
    if (m_new != -INFINITY) {
      float ls = 0.f;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const float pv = ex2(s[nt][e] - m_new);
          s[nt][e] = pv;
          ls += pv;
        }
      l_r[0] += ls;
#else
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
      if constexpr (ONE) {   // (scout: the only tile: o = 0 and l = 0, alpha would only multiply zeros)
        l_r[0] = ls;
      } else {
        l_r[0] = l_r[0] * alpha + ls;
#pragma unroll
        for (int t = 0; t < 8; ++t) { o[0][t][0] *= alpha; o[0][t][1] *= alpha; }
      }
#endif
#pragma unroll
      for (int ks = 0; ks < (OKC_XHALFPV ? 1 : 2); ++ks) {   // (OKC_XHALFPV: timing probe only, wrong results)
        uint32_t b0[8], b1[8];
        load_v_frags(V, 32 * wsub + 16 * ks, hk, g, tig, b0, b1);
        const uint32_t a0 = pack_h2(s[2 * ks][0], s[2 * ks][1]);
        const uint32_t a2 = pack_h2(s[2 * ks + 1][0], s[2 * ks + 1][1]);
#pragma unroll
        for (int t = 0; t < 8; ++t) mma_f16(o[0][t], a0, 0u, a2, 0u, b0[t], b1[t]);
      }
    }
    if constexpr (WS) {   // this warp is done with the stage
      __syncwarp();
      if (OKC_XP_ARRALL || lane == 0) mbar_arrive(&S.empty[(tb + i) % STAGES]);
    }
    PROF_MARK(3);
    PROF_TILE;
    if (i == 0) DBG(13);
#if OKC_SEGDBG
    if (p.dbg && tid == 0 && (i & 15) == 15) {   // progress marks: time and (request, key) every 16 tiles
      const int cta = blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z);
      const int n = S.dbgn;
      if (n < 16) {
        p.dbg[cta * DBGSTRIDE + 32 + n] = gtime();
        p.dbg[cta * DBGSTRIDE + 48 + n] = (long long)b * 1000000 + start + (i + 1) * TILE;
        S.dbgn = n + 1;
      }
    }
#endif
  }
  PROF_DUMP;
  pdl_launch_dependents();
  } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  // ---- L == 8 on sm_90: QK^T with FP8 wgmma straight from the FP8 K tile in shared memory (warpgroup =
  // KV head, 64 rows = 8 tokens x 8 heads, K-major 128B-swizzled B operand), PV with f16 mma.sync from a
  // per-tile f16 copy of V. Softmax with a lazily updated per-row offset; row sums from a ones column.
  uint8_t* V16 = S.kvq;
  const uint32_t v16_base = smem_u32(V16) + hk * 8192;
  uint32_t qa8[2][4];   // e4m3 A fragments, k-steps of 32 dims
  if constexpr (!QDIR) {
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
    if constexpr (PV8ON && OKC_QSS && (!FLAT || OKC_PV8FLAT)) {   // the A tile for the SS QK^T wgmma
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
    if constexpr (PTR) {   // q staging read, S.kn / S.vn staged: the producers may write V^T into S.kvq
      __syncwarp();
      if (lane == 0) mbar_arrive(&S.qdone);
    }
  }
  float cr[2] = {0.f, 0.f};   // per-row offsets (log2 units), rows g and g+8
  const float ssc = OKC_Q8RAW ? sl2 : 1.f;   // raw score -> log2 units
  // OKC_RAWTHR: the lazy-max test on raw scores against (offset + 8) / ssc (ssc > 0), updated with the offset
  const float rssc = OKC_RAWTHR ? __fdividef(1.f, ssc) : 1.f;
  float thr[2] = {0.f, 0.f};
  float lacc[4] = {0.f, 0.f, 0.f, 0.f};
  bool first = true;
  if constexpr (OKC_OZF) {   // the zero init stays before the loop: ptxas had sunk these moves into the first QK^T
    float* oz = &o[0][0][0];   // wgmma's pipeline stage (warning C7515: every wgmma of the kernel serialized)
#pragma unroll
    for (int e = 0; e < 32; ++e) reg_fence(oz[e]);
#pragma unroll
    for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
  }
  const uint32_t ONES = 0x3C003C00u;   // f16 {1, 1}
  const int ckey = tid >> 2, cq = tid & 3;   // V conversion: key, two 16-byte chunks
  // FP8 PV: the per-CTA kernels (the flat kernel's register budget serializes its wgmmas: measured slower)
  constexpr bool PV8 = PV8ON && (!FLAT || OKC_PV8FLAT);
  // transpose roles (warpgroup = head): warp wq takes keys 16wq..16wq+15, lane = (q, w) of the ldmatrix fragments
  const int vwq = warp & 3, vq = lane & 3, vw = lane >> 2;   // (warp: uniform, OKC_UWARP)
  const uint32_t vsel0 = (vw >= 4) ? 0x7531u : 0x6420u, vsel1 = (vw >= 4) ? 0x6420u : 0x7531u;
  const int vr0 = (vw >= 4) ? 1 : 0;   // rows d + vr0 then d + 1 - vr0 (bank spread)
  // hoisted addressing (registers are tight in the flat kernel): V^T row n = 16*dgrp + 2*vw + r has swizzle chunk
  // vwq ^ (vw & 3) for every dgrp, so the 8 stores per tile are one per-thread base plus immediates; the two
  // ldmatrix rows are key = 16*vwq + 8*(mat & 1) + (lane & 7) with chunk (4*hk + 2u + (mat >> 1)) ^ (lane & 7)
  const uint32_t vt_off0 = 128 * vw + ((vwq ^ (vw & 3)) << 4) + 4 * vq + 64 * vr0;
  const uint32_t vt_off1 = 128 * vw + ((vwq ^ (vw & 3)) << 4) + 4 * vq + 64 * (1 - vr0);
  const int vkey_t = 16 * vwq + 8 * ((lane >> 3) & 1) + (lane & 7);
  const uint32_t vld_off0 = vkey_t * ROWB + (((4 * hk + 0 + ((lane >> 3) >> 1)) ^ (lane & 7)) << 4);
  const uint32_t vld_off1 = vkey_t * ROWB + (((4 * hk + 2 + ((lane >> 3) >> 1)) ^ (lane & 7)) << 4);
  // OKC_STSM: the V^T stores as two stmatrix.x4 per thread (instead of eight 4-byte stores). For ldmatrix group u,
  // matrix m = 2*g2 + ab holds, in row j, the 16 key bytes of V^T row 16(2u+g2) + 2j + (ab ^ (j >= 4)) (the same
  // rows and the same half swap for bank spread as the per-thread stores: thread (q, w) supplies row j = w)
  const int stj = lane & 7, stm = lane >> 3;
  const uint32_t vst_off = 1024 * (stm >> 1) + 128 * stj + 64 * ((stm & 1) ^ (stj >> 2)) + ((vwq ^ (stj & 3)) << 4);
  // (per-request kernels: stmatrix measured vs16 -2.5%, vs1/vs32 -1.5%, vf1 -1%; the flat kernel: +0..1.5%)
  constexpr bool STSM_ON = OKC_STSM || (OKC_STSMPR && !FLAT);
  // P fragments of the in-flight PV wgmma: kept live (fenced) until the next wgmma wait, so the compiler cannot
  // hand their registers to anything the next tile writes before that
  uint32_t pa[2][4] = {{0u, 0u, 0u, 0u}, {0u, 0u, 0u, 0u}};
  // OKC_ADDR: per-tile addressing as loop-carried values instead of re-derived from (tb + i) every tile: stage and
  // full-barrier phase counters, wgmma descriptors as base + stage offset (the 14-bit address field takes it without
  // a carry: shared memory < 256 KB), the V^T buffer and its descriptor toggled, new-row tiles found once
  constexpr bool ADDR = OKC_ADDR && !S2 && !F2 && (WS || OKC_ADDRN);   // (OKC_ADDRN: per-request kernels too)
  constexpr bool PVSPLIT = OKC_PVSPLIT && !S2 && !F2 && PV8 && !PTR && !OKC_PROF;
  // OKC_LATESYNCN: per-request (non-producer) q8 kernels with the split PV and the consumers' own V^T
  constexpr bool LSYNCN = OKC_LATESYNCN && !WS && !FLAT && PV8 && !PTR && PVSPLIT && !OKC_XP_NOFENCE && !S2 && !F2;
  constexpr bool LSYNC = OKC_LATESYNC && OKC_PK2 && (OKC_PCHK && OKC_LAZYMAX && !OKC_RAWTHR && PV8 && !OKC_EXH8 && !OKC_PROF &&
                         !PTR && WS) && PVSPLIT && OKC_PVSPLIT == 1 && !OKC_XP_NOEXP && OKC_EXPPOLY == 0 &&
                         !(OKC_TURN && WS && PV8 && !S2 && !F2 && !OKC_PROF) && !OKC_XP_NOFENCE;
  int st_c = tb % STAGES;
  uint32_t ph_c = (uint32_t)(tb / STAGES) & 1u;
#if OKC_DSHFL
  // descriptor low words broadcast from lane 0: a shuffle result is uniform and is not rematerialized, so the
  // bases stay in uniform registers (the high words are constants); +st*512 / +2 never carry out of the low word
  const uint32_t qlo0 = __shfl_sync(0xffffffffu, (uint32_t)((smem_u32(S.q8s) + hk * 4096) >> 4) | 0x10000u, 0);
  const uint32_t klo0 = __shfl_sync(0xffffffffu, (uint32_t)((smem_u32(S.k) + hk * 64) >> 4) | 0x10000u, 0);
  const uint64_t qdesc0 = ((uint64_t)((512 >> 4) | (2u << 30)) << 32) | qlo0;
  const uint64_t kdesc0 = ((uint64_t)((1024 >> 4) | (1u << 30)) << 32) | klo0;
#else
  const uint64_t qdesc0 = desc_sw64(smem_u32(S.q8s) + hk * 4096);
  const uint64_t kdesc0 = desc_sw128(smem_u32(S.k) + hk * 64);
#endif
  const uint32_t vsrc0 = smem_u32(S.v);
  uint8_t* vtb_c = S.kvq + hk * 4608;
  const uintptr_t vtb_x = (uintptr_t)(S.kvq + hk * 4608) ^ (uintptr_t)(S.kvq + (2 + hk) * 4608);
  uint64_t vdesc_c = desc_sw64(smem_u32(S.kvq + hk * 4608));
  const uint64_t vdesc_x = vdesc_c ^ desc_sw64(smem_u32(S.kvq + (2 + hk) * 4608));
  const int i_new = seq > start ? (seq - start) / TILE : 0;   // first tile that can hold the block's new rows
  // OKC_IRANGE: interior tiles (no mask) are i in [i_lo, i_lo + i_span], found once (shuffled: kept uniform)
  uint32_t i_lo = 0, i_span = 0;
  if constexpr (OKC_IRANGE) {
    const int a = (lo_all - start + TILE - 1) / TILE;              // first tile with t0 >= lo_all (lo_all >= start)
    const int z = hi_all - (TILE - 1) - start;                      // last tile with t0 + 63 <= hi_all
    const int bz = z >= 0 ? z / TILE : -1;
    i_lo = __shfl_sync(0xffffffffu, bz >= a ? (uint32_t)a : 0x7fffffffu, 0);
    i_span = __shfl_sync(0xffffffffu, bz >= a ? (uint32_t)(bz - a) : 0u, 0);
  }

  // OKC_RARE (producer mode): the common tiles -- no mask, no new rows (every key before the block's first new
  // position seq) -- are i in [r_lo, r_lo + r_span], found once; the per-tile test is then one compare, and t0, the
  // exact mask test and the new-row patch run only on the rare tiles
  uint32_t r_lo = 0x7fffffffu, r_span = 0u;
  if constexpr (OKC_RARE && WS && ADDR) {
    const int hi2 = min(end - 1, seq - 1);
    const int a = (lo_all - start + TILE - 1) / TILE;
    const int z = hi2 - (TILE - 1) - start;
    const int bz = z >= 0 ? z / TILE : -1;
    r_lo = __shfl_sync(0xffffffffu, bz >= a ? (uint32_t)a : 0x7fffffffu, 0);
    r_span = __shfl_sync(0xffffffffu, bz >= a ? (uint32_t)(bz - a) : 0u, 0);
  }
  PROF_INIT
  // OKC_TURN (flat producer mode): the two KV heads' warpgroups take turns in the exponential phase (named barriers
  // 5 / 6), so the 4 consumer warps of an SMSP do not all queue on the MUFU unit at once (scout: the exps segment
  // takes ~650-820 cycles for ~110 instructions; both warpgroups start each tile together on the same stage)
  constexpr bool TURN = OKC_TURN && WS && PV8 && !S2 && !F2 && !OKC_PROF;
  if constexpr (TURN && OKC_TURN == 1) {
    if (hk == 1 && ntiles > 0) bar_arrive_n(5, 256);   // head 0 goes first
  }
  int i_cur = 0, cnt2 = 0;   // F2: this warpgroup's claimed tile, and how many it has taken
  if constexpr (F2) {
    if (tid == 0) { S.claim[0] = 0; S.claim[1] = 0; }
    csync<WS, NT>();   // the q staging (S.q8s) is complete for both streams; counters reset
    if ((tid & 127) == 0) S.nxt[wgi][0] = atomicAdd(&S.claim[hk], 1);
    wgsync(wgi);
    i_cur = S.nxt[wgi][0];
  }
  const int nit = S2 ? ((ntiles + 1) >> 1) : (F2 ? 0x7fffffff : ntiles);
  constexpr int UNR8 = WS ? OKC_UNR8 : ((MODE & 3) == 1 ? OKC_UNRN : 1);   // (pragma arguments are not macro-expanded;
  // plain split-KV with many tiles per CTA (b32 q8 sliding: 9) gains from the unroll, 1-tile coop grids lose)
#pragma unroll (UNR8)
  for (int jj = 0; jj < nit; ++jj) {
    const int i = S2 ? 2 * jj + sid : (F2 ? i_cur : jj);   // S2: tiles 2jj and 2jj + 1; F2: claimed
    if (F2 && i >= ntiles) break;
    if constexpr (F2) {
      // the next claim, read after this tile's warpgroup barrier
      if ((tid & 127) == 0) S.nxt[wgi][(cnt2 + 1) & 1] = atomicAdd(&S.claim[hk], 1);
      const int st0 = (tb + i) % STAGES;
      mbar_wait_full(&S.full[st0], ((tb + i) / STAGES) & 1);   // tile i landed
      const int t0n = start + i * TILE;
      const int nlo = max(t0n, seq), nhi = min(t0n + TILE, end);
      if (nlo < nhi) {   // this head's half of the block's own new rows (same for the whole warpgroup)
        for (int e = (tid & 127); e < (nhi - nlo) * 4; e += 128) {
          const int pos = nlo + (e >> 2), c = 4 * hk + (e & 3), r = pos - t0n;
          const int sw = ((c ^ (r & 7)) << 4);
          *reinterpret_cast<uint4*>(S.k + st0 * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.kn + (pos - seq) * ROWB + c * 16);
          *reinterpret_cast<uint4*>(S.v + st0 * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + c * 16);
        }
        fence_proxy_async();
        wgsync(wgi);
      }
      PROF_MARK(0);
    } else if constexpr (WS) {
      // tile i landed (+ new rows); previous tile's PV of this warpgroup done (its V16 half is free). The two
      // warpgroups (one per KV head) only meet when both must: tile 0 (q staging) and tiles with new rows.
      bool patched;
      if constexpr (ADDR) {
        mbar_wait_full(&S.full[st_c], ph_c);
        if constexpr (OKC_RARE) patched = ((uint32_t)i - r_lo > r_span) && (i >= i_new) && ws_patch_ni<L, NT, PTR>(&S, i, st_c, start, seq, end, tid);
        else if constexpr (OKC_PATCHNI && WS) patched = (i >= i_new) && ws_patch_ni<L, NT, PTR>(&S, i, st_c, start, seq, end, tid);
        else patched = (i >= i_new) && ws_patch(i, st_c);
      } else if constexpr (OKC_INEW) {   // new rows only in tiles >= i_new (found once per segment)
        mbar_wait_full(&S.full[(tb + i) % STAGES], ((tb + i) / STAGES) & 1);
        patched = (i >= i_new) && ws_patch(i, (tb + i) % STAGES);
      } else {
        patched = ws_acquire(i, (tb + i) % STAGES);
      }
      if (patched || i == 0 || !OKC_WGDEC) csync<WS, NT>();
      else if (!(PV8ON && OKC_PV8FLAT && OKC_NOSYNC0)) wgsync(hk);
      // (FP8 PV: V^T is double-buffered and each warp's wgmma wait already covers the PV that read this tile's
      // buffer, so the tile needs no warpgroup barrier before its transpose)
      PROF_MARK(0);
      if (i == 0) DBG(12);
    } else if constexpr (S2) {
      cp_wait<2>();          // tiles 2jj and 2jj + 1 landed (one group per tile)
      __syncthreads();       // and both streams' previous PVs read their V^T (the stages of tiles 2jj-2, 2jj-1 are free)
      PROF_MARK(0);
      if (jj == 0) DBG(12);
      if (2 * jj + 4 < ntiles) issue_kv(2 * jj + 4, true);
      issue_idx(2 * jj + 2 * STAGES - 2);
      cp_commit();
      if (2 * jj + 5 < ntiles) issue_kv(2 * jj + 5, true);
      issue_idx(2 * jj + 2 * STAGES - 1);
      cp_commit();
      PROF_MARK(1);
      if (i >= ntiles) continue;   // odd tile count: the second stream sits out the last pair
    } else {
      if constexpr (!OKC_XNOWAIT) cp_wait<STAGES - 2>();   // (OKC_XNOWAIT: timing probe only, wrong results)
#if OKC_TMA
      if (p.tma) mbar_wait(&S.mbar[i % STAGES], (i / STAGES) & 1);
#endif
      __syncthreads();       // tile i landed; previous tile's PV done (V16 free)
      PROF_MARK(0);
      if (i == 0) DBG(12);
      if constexpr (!OKC_QKFIRST) {
        if (i + STAGES - 1 < ntiles) issue_kv(i + STAGES - 1, true);
        issue_idx(i + 2 * STAGES - 2);
        cp_commit();
      }
      PROF_MARK(1);
    }

    const int st = ADDR ? st_c : (tb + i) % STAGES;
    const uint32_t kaddr = smem_u32(S.k + st * STAGE_BYTES) + hk * 64;
    if constexpr (PVSPLIT && OKC_PVSPLIT == 2) {   // the previous tile's PV ran across the stage wait
      wgmma_wait<0>();
      float* od = &o[0][0][0];
#pragma unroll
      for (int e = 0; e < 32; ++e) reg_fence(od[e]);
#pragma unroll
      for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
#pragma unroll
      for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
    }
    float s[32];
    wgmma_fence();
    if constexpr (PV8 && OKC_QSS && ADDR) {
#if OKC_DSHFL
      const uint32_t kl = klo0 + (uint32_t)(st * (STAGE_BYTES >> 4));
      const uint64_t kd = ((uint64_t)((1024 >> 4) | (1u << 30)) << 32) | kl;
      const uint64_t kd2 = ((uint64_t)((1024 >> 4) | (1u << 30)) << 32) | (kl + 2u);
      const uint64_t qd2 = ((uint64_t)((512 >> 4) | (2u << 30)) << 32) | (qlo0 + 2u);
      if constexpr (OKC_QKZ) wgmma_m64n64k32_e4m3_ss_z(s, qdesc0, kd);
      else wgmma_m64n64k32_e4m3_ss(s, qdesc0, kd, 0);
      wgmma_m64n64k32_e4m3_ss(s, qd2, kd2, 1);
#else
      const uint64_t kd = kdesc0 + (uint64_t)(st * (STAGE_BYTES >> 4));
      if constexpr (OKC_QKZ) wgmma_m64n64k32_e4m3_ss_z(s, qdesc0, kd);
      else wgmma_m64n64k32_e4m3_ss(s, qdesc0, kd, 0);
      wgmma_m64n64k32_e4m3_ss(s, qdesc0 + 2, kd + 2, 1);
#endif
    } else if constexpr (PV8 && OKC_QSS) {
      const uint32_t qaddr = smem_u32(S.q8s) + hk * 4096;
      if constexpr (OKC_QKZ) wgmma_m64n64k32_e4m3_ss_z(s, desc_sw64(qaddr), desc_sw128(kaddr));
      else wgmma_m64n64k32_e4m3_ss(s, desc_sw64(qaddr), desc_sw128(kaddr), 0);
      wgmma_m64n64k32_e4m3_ss(s, desc_sw64(qaddr + 32), desc_sw128(kaddr + 32), 1);
    } else {
      wgmma_m64n64k32_e4m3(s, qa8[0][0], qa8[0][1], qa8[0][2], qa8[0][3], desc_sw128(kaddr), 0);
      wgmma_m64n64k32_e4m3(s, qa8[1][0], qa8[1][1], qa8[1][2], qa8[1][3], desc_sw128(kaddr + 32), 1);
    }
    wgmma_commit();
    if constexpr (OKC_QKFIRST && !WS && !Cfg<L, FLAT>::S2) {   // (OKC_QKFIRST) the copies for tile i + STAGES - 1
      if (i + STAGES - 1 < ntiles) issue_kv(i + STAGES - 1, true);
      issue_idx(i + 2 * STAGES - 2);
      cp_commit();
    }
    if constexpr (PV8 && FLAT && OKC_PVW1) {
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
    uint8_t* V16t = V16 + (OKC_PVW ? (i & 1) * 16384 : 0);   // PV reads it asynchronously: double buffer
    const uint32_t v16b = smem_u32(V16t) + hk * 8192;
    // this head's V^T for this tile (PV reads it asynchronously: double buffer per stream)
    uint8_t* vtb = ADDR ? vtb_c : S.kvq + ((S2 ? 2 * sid + (jj & 1) : (F2 ? 2 * sid + (cnt2 & 1) : (i & 1))) * 2 + hk) * 4608;
    if constexpr (PV8 && !PTR) {
      if (F2 ? cnt2 == 0 : jj == 0) {   // rows 64..71 of this head's two V^T buffers: e4m3 ones (0x38), so the PV
                                     // wgmma also produces the row sums (after the first barrier: the q staging shares this space)
        const int wt = tid & 127;
        *reinterpret_cast<uint2*>(S.kvq + ((((S2 || F2) ? 2 * sid : 0) + (wt >> 6)) * 2 + hk) * 4608 + 4096 + (wt & 63) * 8) =
            make_uint2(0x38383838u, 0x38383838u);
      }
    }
    if constexpr (PTR) {
      // the producers build V^T
    } else if constexpr (PV8) {   // meanwhile: this head's V tile -> V^T (FP8, 72 x 64, keys in P-register order: k = 4q + 2h + b for
        // key = 8h + 2q + b within each 16-key block), two ldmatrix.trans (b16 pairs) + byte permutes per thread
      const uint32_t vsrc = ADDR ? vsrc0 + st * STAGE_BYTES : smem_u32(S.v + st * STAGE_BYTES);
#pragma unroll
      for (int u = 0; u < (OKC_XP_NOTR ? 0 : 2); ++u) {
        uint32_t r0, r1, r2, r3;
        ldsm_x4_t(vsrc + (u ? (OKC_INV2 ? (vld_off0 ^ 32u) : vld_off1) : vld_off0), r0, r1, r2, r3);   // (scout: off1 == off0 ^ 32)
        // r0/r1: dims group 2u (h = 0 / 1), r2/r3: dims group 2u+1
        if constexpr (STSM_ON) {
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
      if (!OKC_XP_NOFENCE && !LSYNC && !LSYNCN) fence_proxy_async();   // V^T written with st.shared, read by the PV wgmma
    } else {   // meanwhile: this tile's V -> f16 (both heads; in producer mode each warpgroup converts its own head)
      const uint8_t* V = S.v + st * STAGE_BYTES;
      const bool dec = WS && OKC_WGDEC;
      const int wt = tid & 127;
      const int vkey = dec ? (wt >> 1) : ckey;
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        const int c = dec ? (hk * 4 + (wt & 1) * 2 + u) : (2 * cq + u);
        const int hd = c >> 2, fc = (c & 3) * 2;
        const int ckey = vkey;
        const uint4 vb = lds128(V + ckey * ROWB + ((c ^ (ckey & 7)) << 4));
        *reinterpret_cast<uint4*>(V16t + hd * 8192 + ckey * 128 + ((fc ^ (ckey & 7)) << 4)) =
            make_uint4(cvt2(vb.x), cvt2(vb.x >> 16), cvt2(vb.y), cvt2(vb.y >> 16));
        *reinterpret_cast<uint4*>(V16t + hd * 8192 + ckey * 128 + (((fc + 1) ^ (ckey & 7)) << 4)) =
            make_uint4(cvt2(vb.z), cvt2(vb.z >> 16), cvt2(vb.w), cvt2(vb.w >> 16));
      }
      if (OKC_PVW) fence_proxy_async();   // V16 written with st.shared, read by the PV wgmma
    }
    if constexpr (PTR) {
    } else if (LSYNC || LSYNCN) {   // (OKC_LATESYNC / N: fence + barrier just before the PV)
    } else if ((WS && OKC_WGDEC) || PV8) wgsync(wgi);   // this head's V16 / V^T ready
    else csync<WS, NT>();                          // V16 ready
    PROF_MARK(2);
    wgmma_wait<0>();
#pragma unroll
    for (int e = 0; e < 32; ++e) reg_fence(s[e]);
    if constexpr (PV8) {
#pragma unroll
      for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
    }
    if constexpr (WS) {   // K (wgmma) and V (conversion) of the stage are consumed
      if (OKC_XP_ARRALL || lane == 0) mbar_arrive(&S.empty[st]);
    }
    if constexpr (PTR) {   // the previous tile's PV is done with its V^T slot
      if (i >= 1 && lane == 0) mbar_arrive(&S.vte[(i - 1) & 1]);
    }
    PROF_MARK(3);

    const bool common_t = OKC_RARE && WS && ADDR && ((uint32_t)i - r_lo <= r_span);
    const int t0 = start + i * TILE;
    const bool interior = OKC_XP_NOMASK || common_t ||
                          (OKC_IRANGE ? ((uint32_t)i - i_lo <= i_span) : ((t0 >= lo_all) && (t0 + TILE - 1 <= hi_all)));
    if (!interior) {
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        const int pj = seq + 2 * wsub + hf;
        const int vlo = p.window ? max(start, pj - p.window + 1) : start;
        const int vhi = min(end - 1, pj);
#pragma unroll
        for (int nt = 0; nt < 8; ++nt)
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const int pos = t0 + 8 * nt + 2 * tig + e;
#if OKC_XP_MASKRO   // compile experiment only: read the scores instead of writing them
            if (pos < vlo || pos > vhi) asm volatile("" ::"f"(s[4 * nt + 2 * hf + e]));
#else
            if (pos < vlo || pos > vhi) s[4 * nt + 2 * hf + e] = -INFINITY;
#endif
          }
      }
    }
#if OKC_PROF && OKC_PROFDEP
    {   // diagnostic: when do the QK results actually arrive?
      float t = __shfl_sync(0xffffffffu, fmaxf(s[0], s[31]), 0);
      asm volatile("" ::"f"(t) : "memory");
      PROF_MARK(3);
    }
#endif
    // OKC_PCHK: after a segment's first tile the offset test runs on the packed P instead of on 32 row-max steps: an
    // e4m3 byte above 0x78 (P > 256, i.e. a score past the offset + 8) sets bit 7 when 0x07 is added to every byte
    // (P >= 0: no carry between bytes); the (rare) hit moves the offset and repacks that half (see the PV loop)
    constexpr bool PCHK = OKC_PCHK && OKC_LAZYMAX && !OKC_RAWTHR && PV8 && !OKC_EXH8 && !OKC_PROF && !PTR && WS;
    const bool chk = PCHK && !first;
    float mlo = -INFINITY, mhi = -INFINITY;
    if (!chk) {
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      mlo = fmaxf(mlo, fmaxf(s[4 * nt], s[4 * nt + 1]));
      mhi = fmaxf(mhi, fmaxf(s[4 * nt + 2], s[4 * nt + 3]));
    }
    }
#if OKC_LAZYMAX
    // the threshold check needs no row reduction: any element past the offset + 8 shows in its own thread's
    // partial max; only the (rare) offset move and the first tile reduce over the row's quad
    if (!OKC_RAWTHR && !chk) {
      mlo *= ssc;   // scores -> log2 units (ssc > 0; ssc = 1 when the query was pre-scaled)
      mhi *= ssc;
    }
#else
    mlo = quad_max(mlo) * ssc;   // scores -> log2 units (ssc = 1 when the query was pre-scaled)
    mhi = quad_max(mhi) * ssc;
#endif
    float dlo, dhi;
    if (first) {
      if (OKC_LAZYMAX) { mlo = quad_max(mlo); mhi = quad_max(mhi); }
      if (OKC_LAZYMAX && OKC_RAWTHR) { mlo *= ssc; mhi *= ssc; }
      dlo = (mlo == -INFINITY) ? 0.f : mlo;
      dhi = (mhi == -INFINITY) ? 0.f : mhi;
      cr[0] = dlo; cr[1] = dhi;
      if (OKC_RAWTHR) { thr[0] = (dlo + 8.f) * rssc; thr[1] = (dhi + 8.f) * rssc; }
      first = false;
    } else {
      dlo = cr[0]; dhi = cr[1];
      if (!PCHK && __any_sync(0xffffffffu, (OKC_LAZYMAX && OKC_RAWTHR) ? (mlo > thr[0] || mhi > thr[1])
                                                                       : (mlo > cr[0] + 8.f || mhi > cr[1] + 8.f))) {
        // rare: a score grew past 2^8 relative to the offset -> move the offset up, rescale the state
        if (OKC_LAZYMAX) { mlo = quad_max(mlo); mhi = quad_max(mhi); }   // (warp-uniform branch: full-mask shuffles)
        if (OKC_LAZYMAX && OKC_RAWTHR) { mlo *= ssc; mhi *= ssc; }
        const float nlo = fmaxf(mlo, cr[0]), nhi = fmaxf(mhi, cr[1]);
        const float alo = ex2(cr[0] - nlo), ahi = ex2(cr[1] - nhi);
        // (the previous tile's PV wgmma completed at this tile's wgmma wait)
#if !OKC_XP_NORESC
#pragma unroll
        for (int t = 0; t < 8; ++t) { o[0][t][0] *= alo; o[0][t][1] *= alo; o[0][t][2] *= ahi; o[0][t][3] *= ahi; }
        lacc[0] *= alo; lacc[1] *= alo; lacc[2] *= ahi; lacc[3] *= ahi;   // (FP8 PV: the row sums live here too)
#endif
        cr[0] = nlo; cr[1] = nhi;
        dlo = nlo; dhi = nhi;
        if (OKC_RAWTHR) { thr[0] = (nlo + 8.f) * rssc; thr[1] = (nhi + 8.f) * rssc; }
      }
    }
    PROF_MARK(4);
    if constexpr (TURN && OKC_TURN == 1) bar_sync_n(5 + hk, 256);   // my turn for the exponentials
    if constexpr (TURN && OKC_TURN == 2) {   // (2: one offset only: head 1's first exponentials after head 0's)
      if (hk == 1 && jj == 0) bar_sync_n(6, 256);
    }
#if OKC_PROF && !OKC_PROFPV8
    // diagnostic split: all exponentials first (p5), then the MMAs (p6)
    {
""",
    _DE22,
    r"""#pragma unroll
      for (int ks = 0; ks < 4; ++ks)
#pragma unroll
        for (int e = 0; e < 4; ++e) asm volatile("" : "+r"(pa[ks][e]));
      PROF_MARK(5);
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        const int mi = lane >> 3;
        const int key = 16 * ks + (mi & 1) * 8 + (lane & 7);
#pragma unroll
        for (int dp = 0; dp < 4; ++dp) {
          uint32_t b0a, b1a, b0b, b1b;
          ldsm_x4_t(v16b + key * 128 + (((2 * dp + (mi >> 1)) ^ (key & 7)) << 4), b0a, b1a, b0b, b1b);
          mma_f16(o[0][2 * dp], pa[ks][0], pa[ks][1], pa[ks][2], pa[ks][3], b0a, b1a);
          mma_f16(o[0][2 * dp + 1], pa[ks][0], pa[ks][1], pa[ks][2], pa[ks][3], b0b, b1b);
        }
        mma_f16(lacc, pa[ks][0], pa[ks][1], pa[ks][2], pa[ks][3], ONES, ONES);
      }
#pragma unroll
      for (int t = 0; t < 8; ++t)
#pragma unroll
        for (int e = 0; e < 4; ++e) asm volatile("" : "+f"(o[0][t][e]));
      PROF_MARK(6);
    }
#else
    if constexpr (PV8) {   // P (e4m3, registers, k-steps of 32 permuted keys) x V^T (e4m3, K-major, 72 columns: 64 dims + 8 copies of
        // the row sum) as an asynchronous wgmma; the next tile's wgmma wait covers it before P, o or V^T are reused
      constexpr bool PK2 = OKC_PK2 && PCHK && PVSPLIT && OKC_PVSPLIT == 1 && !OKC_EXH8 && !OKC_XP_NOEXP && OKC_EXPPOLY == 0 &&
                           !TURN && !PTR;
      if constexpr (PK2) {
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
          constexpr uint32_t PB = OKC_PCHKTEST ? 0x47474747u : 0x07070707u;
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
            const float nlo = fmaxf(hlo, cr[0]), nhi = fmaxf(hhi, cr[1]);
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
        if constexpr (LSYNC) {   // every warp's V^T for this tile written (and visible to the async proxy)
          fence_proxy_async();
          wgsync(wgi);
        }
        wgmma_fence();
        if constexpr (ADDR) {
          wgmma_m64n72k32_e4m3(odk, lacc, pa[0], vdesc_c);
          wgmma_m64n72k32_e4m3(odk, lacc, pa[1], vdesc_c + 2);
        } else {
          wgmma_m64n72k32_e4m3(odk, lacc, pa[0], desc_sw64(smem_u32(vtb)));
          wgmma_m64n72k32_e4m3(odk, lacc, pa[1], desc_sw64(smem_u32(vtb) + 32));
        }
        wgmma_commit();
      }
#pragma unroll
      for (int kk = 0; kk < (PK2 ? 0 : 2); ++kk) {
        const float* sv = s + 16 * kk;
#if OKC_EXH8
        pa[kk][0] = ex2_e4m3x4_h(fmaf(sv[0], ssc, -dlo), fmaf(sv[1], ssc, -dlo), fmaf(sv[4], ssc, -dlo), fmaf(sv[5], ssc, -dlo));
        pa[kk][1] = ex2_e4m3x4_h(fmaf(sv[2], ssc, -dhi), fmaf(sv[3], ssc, -dhi), fmaf(sv[6], ssc, -dhi), fmaf(sv[7], ssc, -dhi));
        pa[kk][2] = ex2_e4m3x4_h(fmaf(sv[8], ssc, -dlo), fmaf(sv[9], ssc, -dlo), fmaf(sv[12], ssc, -dlo), fmaf(sv[13], ssc, -dlo));
        pa[kk][3] = ex2_e4m3x4_h(fmaf(sv[10], ssc, -dhi), fmaf(sv[11], ssc, -dhi), fmaf(sv[14], ssc, -dhi), fmaf(sv[15], ssc, -dhi));
        continue;
#endif
#if OKC_XP_NOEXP
#define ex2(x) (x)
#endif
#if OKC_EXPPOLY > 0
        // OKC_EXPPOLY of every 4 exponentials on the FMA pipe (positions 0..k-1 of each e4m3x4 group)
#define EXQ(x, q) ((q) < OKC_EXPPOLY ? ex2_poly(x) : ex2(x))
#else
#define EXQ(x, q) ex2(x)
#endif
        bool rchk = chk;   // one retry at most: after the offset move every finite P is <= 1 (NaN / garbage scores
                           // would otherwise retrigger the check forever: the SASS oracle's value-perturbing probe hung)
#pragma unroll 1
        for (;;) {   // (OKC_PCHK: repeated once after a rare offset move; otherwise a single pass)
        pa[kk][0] = e4m3x4f(EXQ(fmaf(sv[0], ssc, -dlo), 0), EXQ(fmaf(sv[1], ssc, -dlo), 1), EXQ(fmaf(sv[4], ssc, -dlo), 2), EXQ(fmaf(sv[5], ssc, -dlo), 3));
        pa[kk][1] = e4m3x4f(EXQ(fmaf(sv[2], ssc, -dhi), 0), EXQ(fmaf(sv[3], ssc, -dhi), 1), EXQ(fmaf(sv[6], ssc, -dhi), 2), EXQ(fmaf(sv[7], ssc, -dhi), 3));
        pa[kk][2] = e4m3x4f(EXQ(fmaf(sv[8], ssc, -dlo), 0), EXQ(fmaf(sv[9], ssc, -dlo), 1), EXQ(fmaf(sv[12], ssc, -dlo), 2), EXQ(fmaf(sv[13], ssc, -dlo), 3));
        pa[kk][3] = e4m3x4f(EXQ(fmaf(sv[10], ssc, -dhi), 0), EXQ(fmaf(sv[11], ssc, -dhi), 1), EXQ(fmaf(sv[14], ssc, -dhi), 2), EXQ(fmaf(sv[15], ssc, -dhi), 3));
        if constexpr (!PCHK) break;
        else {
          if (!rchk) break;
          {
            // (OKC_PCHKTEST: test hook, a hit at P > 1 instead of P > 256: exercises the offset move on most tiles)
            constexpr uint32_t PB = OKC_PCHKTEST ? 0x47474747u : 0x07070707u;
            const uint32_t ov = ((pa[kk][0] + PB) | (pa[kk][1] + PB) | (pa[kk][2] + PB) | (pa[kk][3] + PB)) & 0x80808080u;
            if (!__any_sync(0xffffffffu, ov != 0u)) break;
            {
              // rare: a score of this half passed its row's offset + 8: offsets up to the half's row maxima,
              // state rescaled (half 0's PV wgmma finished first), this half repacked
              float hlo = fmaxf(fmaxf(fmaxf(sv[0], sv[1]), fmaxf(sv[4], sv[5])), fmaxf(fmaxf(sv[8], sv[9]), fmaxf(sv[12], sv[13])));
              float hhi = fmaxf(fmaxf(fmaxf(sv[2], sv[3]), fmaxf(sv[6], sv[7])), fmaxf(fmaxf(sv[10], sv[11]), fmaxf(sv[14], sv[15])));
              hlo = quad_max(hlo) * ssc;
              hhi = quad_max(hhi) * ssc;
              const float nlo = fmaxf(hlo, cr[0]), nhi = fmaxf(hhi, cr[1]);
              const float alo = ex2(cr[0] - nlo), ahi = ex2(cr[1] - nhi);
              if (PVSPLIT && (kk == 1 || OKC_PVSPLIT == 2)) {   // (a PV wgmma may still accumulate into o)
                wgmma_wait<0>();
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
              rchk = false;
            }
          }
        }
        }   // (pack / check loop)
#undef EXQ
#if OKC_XP_NOEXP
#undef ex2
#endif
        if constexpr (PVSPLIT) {   // each half of P goes to the tensor cores as soon as it is packed
          float* od = &o[0][0][0];
          if constexpr (LSYNCN) {   // every warp's V^T for this tile written (and visible to the async proxy)
            if (kk == 0) {
              fence_proxy_async();
              wgsync(wgi);
            }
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
          if constexpr (ADDR) wgmma_m64n72k32_e4m3(od, lacc, pa[kk], vdesc_c + 2 * kk);
          else wgmma_m64n72k32_e4m3(od, lacc, pa[kk], desc_sw64(smem_u32(vtb) + 32 * kk));
          wgmma_commit();
        }
      }
      if constexpr (TURN && OKC_TURN == 1) {   // the other head's turn (head 1 skips its last hand-back)
        if (!(hk == 1 && i == ntiles - 1)) bar_arrive_n(6 - hk, 256);
      }
      if constexpr (TURN && OKC_TURN == 2) {
        if (hk == 0 && jj == 0) bar_arrive_n(6, 256);
      }
      float* od = &o[0][0][0];
      if constexpr (PVSPLIT) {
        if constexpr (OKC_PVSPLIT == 1) {   // done before the next tile (no wgmma in flight across the loop edge)
          wgmma_wait<0>();
#pragma unroll
          for (int e = 0; e < 32; ++e) reg_fence(od[e]);
#pragma unroll
          for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
#pragma unroll
          for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
        }
      } else {
#pragma unroll
      for (int e = 0; e < 32; ++e) reg_fence(od[e]);
#pragma unroll
      for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
#pragma unroll
      for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
      if constexpr (PTR) mbar_wait_full(&S.vtf[i & 1], (i >> 1) & 1);   // this tile's V^T is written
      wgmma_fence();
      if constexpr (ADDR) {
        wgmma_m64n72k32_e4m3(od, lacc, pa[0], vdesc_c);
        wgmma_m64n72k32_e4m3(od, lacc, pa[1], vdesc_c + 2);
      } else {
        const uint32_t vtaddr = smem_u32(vtb);
        wgmma_m64n72k32_e4m3(od, lacc, pa[0], desc_sw64(vtaddr));
        wgmma_m64n72k32_e4m3(od, lacc, pa[1], desc_sw64(vtaddr + 32));
      }
      wgmma_commit();
      if (OKC_PV8SYNC) {
        wgmma_wait<0>();
#pragma unroll
        for (int e = 0; e < 32; ++e) reg_fence(od[e]);
#pragma unroll
        for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
      }
      }   // (!PVSPLIT)
    } else {
#if OKC_PVW
    {   // P (registers) x V16 (shared, MN-major) as an asynchronous wgmma: it completes while the next tile's
        // QK^T and V conversion run (the wgmma wait there covers it before P, o or this V16 buffer are reused)
""",
    _DE22,
    r"""      float* od = &o[0][0][0];
#pragma unroll
      for (int e = 0; e < 32; ++e) reg_fence(od[e]);
      wgmma_fence();
#pragma unroll
      for (int ks = 0; ks < 4; ++ks)
        wgmma_m64n64k16_f16_tb(od, pa[ks][0], pa[ks][1], pa[ks][2], pa[ks][3], desc_sw128(v16b + ks * 2048));
      wgmma_commit();
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) mma_f16(lacc, pa[ks][0], pa[ks][1], pa[ks][2], pa[ks][3], ONES, ONES);
    }
    PROF_MARK(5);
#else
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const uint32_t a0 = ex2h2(fmaf(s[8 * ks], ssc, -dlo), fmaf(s[8 * ks + 1], ssc, -dlo));
      const uint32_t a1 = ex2h2(fmaf(s[8 * ks + 2], ssc, -dhi), fmaf(s[8 * ks + 3], ssc, -dhi));
      const uint32_t a2 = ex2h2(fmaf(s[8 * ks + 4], ssc, -dlo), fmaf(s[8 * ks + 5], ssc, -dlo));
      const uint32_t a3 = ex2h2(fmaf(s[8 * ks + 6], ssc, -dhi), fmaf(s[8 * ks + 7], ssc, -dhi));
      const int mi = lane >> 3;
      const int key = 16 * ks + (mi & 1) * 8 + (lane & 7);
#pragma unroll
      for (int dp = 0; dp < 4; ++dp) {
        uint32_t b0a, b1a, b0b, b1b;
        ldsm_x4_t(v16b + key * 128 + (((2 * dp + (mi >> 1)) ^ (key & 7)) << 4), b0a, b1a, b0b, b1b);
        mma_f16(o[0][2 * dp], a0, a1, a2, a3, b0a, b1a);
        mma_f16(o[0][2 * dp + 1], a0, a1, a2, a3, b0b, b1b);
      }
      mma_f16(lacc, a0, a1, a2, a3, ONES, ONES);
    }
#endif
    }
    PROF_MARK(5);
#endif
    PROF_TILE;
    if (i == 0) DBG(13);
    if constexpr (F2) {
      i_cur = S.nxt[wgi][(cnt2 + 1) & 1];   // written before this tile's warpgroup barrier
      ++cnt2;
    }
#if OKC_YIELD > 0
    // flat grids, two CTAs per SM: the first-dispatched CTA (lower half of the grid) wins the warp schedulers and
    // the other one runs mostly after it (measured slow/fast 1.3 on every SM); its consumers yield a little per
    // tile so both finish together
    if constexpr (FLAT && WS) {
      if (blockIdx.x * 2 < gridDim.x) __nanosleep(OKC_YIELD);
    }
#endif
    if constexpr (ADDR) {
      if (++st_c == STAGES) { st_c = 0; ph_c ^= 1u; }
      vtb_c = reinterpret_cast<uint8_t*>(reinterpret_cast<uintptr_t>(vtb_c) ^ vtb_x);
      vdesc_c ^= vdesc_x;
    }
  }
  PROF_DUMP;
  pdl_launch_dependents();
  if constexpr ((OKC_PVW && !OKC_PROF) || PV8) {
  wgmma_wait<0>();
  if constexpr (PV8) {
#pragma unroll
    for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
  }
  {
    float* od = &o[0][0][0];
#pragma unroll
    for (int e = 0; e < 32; ++e) reg_fence(od[e]);
#pragma unroll
    for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
  }
  }
  m_r[0] = first ? -INFINITY : cr[0];
  m_r[1] = first ? -INFINITY : cr[1];
  l_r[0] = 0.25f * lacc[0];   // every lane of the quad holds the full row sum; the epilogue quad-sums
  l_r[1] = 0.25f * lacc[2];
  if constexpr (F2) {   // stream 1's warpgroup of each head hands its state to stream 0's (same rows)
    csync<WS, NT>();    // every tile of the segment is consumed: the K stages are free scratch
    float* xs = reinterpret_cast<float*>(S.k) + (hk * 128 + (tid & 127)) * 37;
    if (sid == 1) {
      xs[0] = m_r[0]; xs[1] = m_r[1]; xs[2] = l_r[0]; xs[3] = l_r[1];
#pragma unroll
      for (int t = 0; t < 8; ++t)
#pragma unroll
        for (int e = 0; e < 4; ++e) xs[4 + 4 * t + e] = o[0][t][e];
    }
    csync<WS, NT>();
    if (sid == 0) {
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        const float m1 = xs[r], mm = fmaxf(m_r[r], m1);
        const float f0 = (m_r[r] == -INFINITY) ? 0.f : ex2(m_r[r] - mm);
        const float f1 = (m1 == -INFINITY) ? 0.f : ex2(m1 - mm);
        m_r[r] = mm;
        l_r[r] = l_r[r] * f0 + xs[2 + r] * f1;
#pragma unroll
        for (int t = 0; t < 8; ++t) {
          o[0][t][2 * r] = o[0][t][2 * r] * f0 + xs[4 + 4 * t + 2 * r] * f1;
          o[0][t][2 * r + 1] = o[0][t][2 * r + 1] * f0 + xs[4 + 4 * t + 2 * r + 1] * f1;
        }
      }
    }
  }
#else
  // ---- L == 8: 8 warps, warp = (kv head hk, m-tile wsub: tokens 2*wsub, 2*wsub+1 x 8 heads).
  // Each tile's FP8 K/V are converted once per CTA to f16 (S.kv16) and read with ldmatrix.
  // Softmax with a lazily updated per-row offset C (P = 2^(s - C) in f16, C only moves up when a
  // tile's max exceeds it by > 8); the row sums come from an extra MMA against a ones column.
  uint8_t* K16 = S.kvq;
  uint8_t* V16 = S.kvq + 2 * 64 * 128;
  const uint32_t k16_base = smem_u32(K16) + hk * 8192, v16_base = smem_u32(V16) + hk * 8192;
  uint32_t qa[4][4];
  {
    const uint32_t qs = smem_u32((hk ? S.v : S.k) + (STAGES - 1) * STAGE_BYTES);
    const int mi = lane >> 3, rr = lane & 7;
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const int row = 16 * wsub + (mi & 1) * 8 + rr;
      ldsm_x4(qs + row * 128 + (2 * ks + (mi >> 1)) * 16, qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3]);
    }
  }
  __syncthreads();   // q staging (last stage) is overwritten by the first issue below
  float cr[2] = {0.f, 0.f};   // per-row offsets (log2 units), rows g and g+8
  float lacc[4] = {0.f, 0.f, 0.f, 0.f};
  bool first = true;
  const uint32_t ONES = 0x3C003C00u;   // f16 {1, 1}
  // conversion: thread -> key (tid >> 2), FP8 chunks 2*(tid&3), 2*(tid&3)+1 of its 128-byte row
  const int ckey = tid >> 2, cq = tid & 3;

  for (int i = 0; i < ntiles; ++i) {
    cp_wait<STAGES - 2>();
    __syncthreads();   // tile i landed; previous tile's compute done (kv16 free)
    if (i + STAGES - 1 < ntiles) issue_kv(i + STAGES - 1, true);
    issue_idx(i + 2 * STAGES - 2);
    cp_commit();
    {
      const uint8_t* K = S.k + (i % STAGES) * STAGE_BYTES;
      const uint8_t* V = S.v + (i % STAGES) * STAGE_BYTES;
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        const int c = 2 * cq + u;               // fp8 chunk: head c >> 2, dims (c & 3)*16 .. +16
        const int hd = c >> 2, fc = (c & 3) * 2;
        const int src = ckey * ROWB + ((c ^ (ckey & 7)) << 4);
        const int dst0 = hd * 8192 + ckey * 128 + ((fc ^ (ckey & 7)) << 4);
        const int dst1 = hd * 8192 + ckey * 128 + (((fc + 1) ^ (ckey & 7)) << 4);
        const uint4 kb = lds128(K + src);
        const uint4 vb = lds128(V + src);
        *reinterpret_cast<uint4*>(K16 + dst0) = make_uint4(cvt2(kb.x), cvt2(kb.x >> 16), cvt2(kb.y), cvt2(kb.y >> 16));
        *reinterpret_cast<uint4*>(K16 + dst1) = make_uint4(cvt2(kb.z), cvt2(kb.z >> 16), cvt2(kb.w), cvt2(kb.w >> 16));
        *reinterpret_cast<uint4*>(V16 + dst0) = make_uint4(cvt2(vb.x), cvt2(vb.x >> 16), cvt2(vb.y), cvt2(vb.y >> 16));
        *reinterpret_cast<uint4*>(V16 + dst1) = make_uint4(cvt2(vb.z), cvt2(vb.z >> 16), cvt2(vb.w), cvt2(vb.w >> 16));
      }
    }
    __syncthreads();   // kv16 ready

    const int t0 = start + i * TILE;
    const bool interior = (t0 >= lo_all) && (t0 + TILE - 1 <= hi_all);
#pragma unroll 1
    for (int kh = 0; kh < 2; ++kh) {     // two halves of 32 keys
    float s[4][4];
    const float ilo = first ? 0.f : -cr[0], ihi = first ? 0.f : -cr[1];
#pragma unroll
    for (int nn = 0; nn < 4; ++nn) {
      const int nt = 4 * kh + nn;
      s[nn][0] = ilo; s[nn][1] = ilo; s[nn][2] = ihi; s[nn][3] = ihi;
      const int key = 8 * nt + (lane & 7);
#pragma unroll
      for (int h2 = 0; h2 < 2; ++h2) {
        uint32_t b0a, b1a, b0b, b1b;
        ldsm_x4(k16_base + key * 128 + (((4 * h2 + (lane >> 3)) ^ (key & 7)) << 4), b0a, b1a, b0b, b1b);
        mma_f16(s[nn], qa[2 * h2][0], qa[2 * h2][1], qa[2 * h2][2], qa[2 * h2][3], b0a, b1a);
        mma_f16(s[nn], qa[2 * h2 + 1][0], qa[2 * h2 + 1][1], qa[2 * h2 + 1][2], qa[2 * h2 + 1][3], b0b, b1b);
      }
    }
    if (!interior) {
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        const int pj = seq + 2 * wsub + hf;
        const int vlo = p.window ? max(start, pj - p.window + 1) : start;
        const int vhi = min(end - 1, pj);
#pragma unroll
        for (int nn = 0; nn < 4; ++nn)
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const int pos = t0 + 32 * kh + 8 * nn + 2 * tig + e;
            if (pos < vlo || pos > vhi) s[nn][2 * hf + e] = -INFINITY;
          }
      }
    }
    float mlo = -INFINITY, mhi = -INFINITY;
#pragma unroll
    for (int nn = 0; nn < 4; ++nn) {
      mlo = fmaxf(mlo, fmaxf(s[nn][0], s[nn][1]));
      mhi = fmaxf(mhi, fmaxf(s[nn][2], s[nn][3]));
    }
    mlo = quad_max(mlo);
    mhi = quad_max(mhi);
    if (first) {
      // offsets from the first half-tile's row maxima (raw scores): every later score is relative to them
      const float nlo = (mlo == -INFINITY) ? 0.f : mlo, nhi = (mhi == -INFINITY) ? 0.f : mhi;
      cr[0] = nlo; cr[1] = nhi;
#pragma unroll
      for (int nn = 0; nn < 4; ++nn) { s[nn][0] -= nlo; s[nn][1] -= nlo; s[nn][2] -= nhi; s[nn][3] -= nhi; }
      first = false;
    } else if (__any_sync(0xffffffffu, mlo > 8.f || mhi > 8.f)) {
      // rare: a score grew past 2^8 relative to the offset -> move the offset up, rescale the state
      const float dlo = fmaxf(mlo, 0.f), dhi = fmaxf(mhi, 0.f);
      const float alo = ex2(-dlo), ahi = ex2(-dhi);
      cr[0] += dlo; cr[1] += dhi;
#pragma unroll
      for (int t = 0; t < 8; ++t) { o[0][t][0] *= alo; o[0][t][1] *= alo; o[0][t][2] *= ahi; o[0][t][3] *= ahi; }
      lacc[0] *= alo; lacc[1] *= alo; lacc[2] *= ahi; lacc[3] *= ahi;
#pragma unroll
      for (int nn = 0; nn < 4; ++nn) { s[nn][0] -= dlo; s[nn][1] -= dlo; s[nn][2] -= dhi; s[nn][3] -= dhi; }
    }
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      const int ks = 2 * kh + kk;
      const uint32_t a0 = pack_h2(ex2(s[2 * kk][0]), ex2(s[2 * kk][1]));
      const uint32_t a1 = pack_h2(ex2(s[2 * kk][2]), ex2(s[2 * kk][3]));
      const uint32_t a2 = pack_h2(ex2(s[2 * kk + 1][0]), ex2(s[2 * kk + 1][1]));
      const uint32_t a3 = pack_h2(ex2(s[2 * kk + 1][2]), ex2(s[2 * kk + 1][3]));
      const int mi = lane >> 3;
      const int key = 16 * ks + (mi & 1) * 8 + (lane & 7);
#pragma unroll
      for (int dp = 0; dp < 4; ++dp) {
        uint32_t b0a, b1a, b0b, b1b;
        ldsm_x4_t(v16_base + key * 128 + (((2 * dp + (mi >> 1)) ^ (key & 7)) << 4), b0a, b1a, b0b, b1b);
        mma_f16(o[0][2 * dp], a0, a1, a2, a3, b0a, b1a);
        mma_f16(o[0][2 * dp + 1], a0, a1, a2, a3, b0b, b1b);
      }
      mma_f16(lacc, a0, a1, a2, a3, ONES, ONES);
    }
    }
  }
  m_r[0] = first ? -INFINITY : cr[0];
  m_r[1] = first ? -INFINITY : cr[1];
  l_r[0] = 0.25f * lacc[0];   // every lane of the quad holds the full row sum; the epilogue quad-sums
  l_r[1] = 0.25f * lacc[2];
#endif
  }

  DBG(3);
  // ---- merge: rescale to the fixed reference 2^0 and accumulate with FP32 atomics ----
  bool do_red = true;
  if constexpr (Cfg<L, FLAT>::F2) do_red = (warp >> 3) == 0;   // stream 1's state was merged into stream 0
  if (L == 1 && !CONT && !(OKC_NOXCH1 && !M_CL)) {
    // warps 2,3 (second key half) hand their state to warps 0,1 (same heads) through shared memory
    // (OKC_NOXCH1: outside cluster mode both halves add their own rescaled state to the workspace instead)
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
  if (M_CL) {
    cp_wait<0>();
    csync<WS, NT>();
    float* PB = reinterpret_cast<float*>(S.k);
    float* PL = PB + L * 16 * 64;
    // two tile streams (Cfg::S2): stream 0 writes its rows, then stream 1 (same rows) adds its own
#pragma unroll 1
    for (int ph = 0; ph < (Cfg<L, FLAT>::S2 ? 2 : 1); ++ph) {
    if (ph == 1) csync<WS, NT>();
    const bool mine = !Cfg<L, FLAT>::S2 || (warp >> 3) == ph;
#pragma unroll
    for (int r = 0; r < NROW; ++r) {
      const int mt = r >> 1, hf = r & 1;
      const int j = (L == 1) ? 0 : 2 * (wsub + mt) + hf;
      const int row = j * 16 + hk * 8 + g;
      const float lsum = quad_sum(l_r[r]);
      if (do_red && mine) {
        const float f = (m_r[r] == -INFINITY) ? 0.f : ex2(fminf(m_r[r], 126.f));
        if constexpr (L == 1) {   // permuted dims: n-tile t, column c <-> dim 16*tig + 8*c + t
#pragma unroll
          for (int c = 0; c < 2; ++c)
#pragma unroll
            for (int t4 = 0; t4 < 8; t4 += 4)
              *reinterpret_cast<float4*>(&PB[row * 64 + 16 * tig + 8 * c + t4]) =
                  make_float4(o[mt][t4][2 * hf + c] * f, o[mt][t4 + 1][2 * hf + c] * f,
                              o[mt][t4 + 2][2 * hf + c] * f, o[mt][t4 + 3][2 * hf + c] * f);
        } else {                  // natural dims: n-tile t, column c <-> dim 8*t + 2*tig + c
#pragma unroll
          for (int t = 0; t < 8; ++t) {
            float2* d2 = reinterpret_cast<float2*>(&PB[row * 64 + 8 * t + 2 * tig]);
            const float2 pv = ph ? *d2 : make_float2(0.f, 0.f);
            *d2 = make_float2(pv.x + o[mt][t][2 * hf] * f, pv.y + o[mt][t][2 * hf + 1] * f);
          }
        }
        if (tig == 0) PL[row] = (ph ? PL[row] : 0.f) + lsum * f;
      }
    }
    }
    csync<WS, NT>();
    cluster_finish<L>(p, S, b, pair, n_keys, chunk);
    return true;
  }
  if (do_red) {   // (one branch, not one per row: the post-loop merge runs straight-line from a cold cache)
#pragma unroll
  for (int r = 0; r < NROW; ++r) {
    const int mt = r >> 1, hf = r & 1;
    const int j = (L == 1) ? 0 : 2 * (wsub + mt) + hf;
    const int hh = hk * 8 + g;
    const float lsum = quad_sum(l_r[r]);
    const float f = (m_r[r] == -INFINITY) ? 0.f : ex2(fminf(m_r[r], 126.f));
    float* acc = p.ws_acc + ((ix_t)((bp * p.nc + copy) * L + j) * 16 + hh) * 64;
    if constexpr (L == 1) {
#pragma unroll
      for (int c = 0; c < 2; ++c)
#pragma unroll
        for (int t4 = 0; t4 < 8; t4 += 4)
          red_v4(acc + 16 * tig + 8 * c + t4, o[mt][t4][2 * hf + c] * f, o[mt][t4 + 1][2 * hf + c] * f,
                 o[mt][t4 + 2][2 * hf + c] * f, o[mt][t4 + 3][2 * hf + c] * f);
    } else if constexpr (OKC_RED4) {
      // 16-byte atomics (half the L2 atomic operations of 8-byte ones): lane pairs (tig, tig ^ 1) swap halves so
      // each lane holds 4 consecutive dims: even tig keeps t even, odd tig keeps t odd (dims 8t + 4(tig >> 1) + 0..3)
      const bool odd = tig & 1;
#pragma unroll
      for (int t = 0; t < 8; t += 2) {
        // mine: (t, 2tig..2tig+1) and (t+1, same); partner's: same t's at 2(tig^1)..
        const float a0 = o[mt][t][2 * hf] * f, a1 = o[mt][t][2 * hf + 1] * f;
        const float b0 = o[mt][t + 1][2 * hf] * f, b1 = o[mt][t + 1][2 * hf + 1] * f;
        // even lane sends its t+1 pair, odd lane sends its t pair
        const float s0 = odd ? a0 : b0, s1 = odd ? a1 : b1;
        const float r0 = __shfl_xor_sync(0xffffffffu, s0, 1), r1 = __shfl_xor_sync(0xffffffffu, s1, 1);
        // even lane: t (dims 2tig, 2tig+1, then the partner's); odd lane: t+1 (the partner's, then mine) -- selects,
        // one atomic, no branch
        red_v4(acc + 8 * (t + (odd ? 1 : 0)) + 4 * (tig >> 1), odd ? r0 : a0, odd ? r1 : a1, odd ? b0 : r0, odd ? b1 : r1);
      }
    } else {
#pragma unroll
      for (int t = 0; t < 8; ++t) red_v2(acc + 8 * t + 2 * tig, o[mt][t][2 * hf] * f, o[mt][t][2 * hf + 1] * f);
    }
    if (tig == 0) red_f32(p.ws_l + ((bp * p.nc + copy) * L + j) * 16 + hh, lsum * f);
  }
  }
  if (OKC_MRGDBG) DBG(7);   // (debug: reds issued)
  // OKC_MERGE2 (last-CTA finalizes): no per-thread fences; one acq_rel atomic by thread 0 after the CTA barrier
  // releases every thread's reds (cumulativity through bar.sync, as CUTLASS's semaphore release) and acquires the
  // others' for the last CTA's reads
  constexpr bool MRG2 = OKC_MERGE2;   // (the cluster path returned above)
  const bool mode1 = !((FLAT && (L == 8 || OKC_FLATCOOP1C)) && M_COOP) && !(!FLAT && M_COOP);
  // OKC_MERGE3: the same for the cooperative grids (the barrier's arrive is an acq_rel atomic after a CTA barrier)
  if (!((MRG2 && mode1) || (OKC_MERGE3 && !mode1))) gpu_fence();
  csync<WS, NT>();
  if (OKC_MRGDBG) DBG(6);   // (debug: every thread's reds performed)
  if ((FLAT && (L == 8 || OKC_FLATCOOP1C)) && M_COOP) {
    // flat cooperative mode: every request is finalized after all CTAs have merged all their segments
    DBG(4);
  } else if (!FLAT && M_COOP) {
    // ---- all splits of this (request, kv pair) are resident: wait for every split's merge, then each
    // CTA finalizes its own slice of the rows (instead of one CTA doing all of them)
    // (the slice arithmetic first: it does not depend on the merge, so its divisions leave the barrier's chain)
    const int split_idx = (int)blockIdx.x;
    int nact = (OKC_UNEV && (MODE & 3) == 3 && p.unev > 0 && ((n_keys + 63) >> 6) >= 2 * p.n_splits)
                   ? p.n_splits : fdiv_i(n_keys + chunk - 1, chunk);    // splits with keys
    int R = fdiv_i(L * 16 + nact - 1, nact);          // rows per CTA
    // OKC_PINDIV: keep both divisions above the barrier wait (ptxas otherwise sinks them below the spin, where
    // they are first used: scout's v200 census found them after the poll); volatile asm keeps program order
    if (OKC_PINDIV) asm volatile("" : "+r"(nact), "+r"(R));
    if (tid == 0 && (OKC_SENSE || OKC_SENSE2)) {
      // sense-reversing barrier: the last split to arrive resets the key counter and flips this request's flag;
      // the others wait for the flip (no departure counter: no extra atomic round trip after the finalize).
      // OKC_SENSE2: the flag was read in the prologue (it can only flip after every split has arrived)
      int* flag = p.ws_cnt + 24576 + bp;
      int sense;
      if (OKC_SENSE2) sense = S.sense;
      else asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(sense) : "l"(flag) : "memory");
      const int mine = end - start;
      int old;   // acq_rel: the last arrival synchronizes with every earlier one, then releases the flag
      asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n" : "=r"(old) : "l"(p.ws_cnt + bp), "r"(mine) : "memory");
      if (old + mine == n_keys) {
        p.ws_cnt[bp] = 0;
        asm volatile("st.release.gpu.global.s32 [%0], %1;\n" ::"l"(flag), "r"(sense ^ 1) : "memory");
      } else {
        int v;
        SPIN_T0;
        for (;;) {
          asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(flag) : "memory");
          if (v != sense) break;
          SPIN_CHECK;
          __nanosleep(64);
        }
      }
    } else if (tid == 0 && OKC_PARITY) {
      // two key counters alternating per launch (parity = this slot's epoch, read in the prologue): the last split
      // to arrive resets the OTHER counter (unused until the next launch) and bumps the epoch, so nobody needs a
      // departure counter (no atomic round trip at the very end of the kernel)
      const int ep = S.sense;
      int* c = p.ws_cnt + ((ep & 1) ? 12288 : 8192) + bp;
      const int mine = end - start;
      int old;
      if constexpr (OKC_MERGE3) asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n" : "=r"(old) : "l"(c), "r"(mine) : "memory");
      else old = atomicAdd(c, mine);
      if (old + mine == n_keys) {
        p.ws_cnt[((ep & 1) ? 8192 : 12288) + bp] = 0;
        p.ws_cnt[24576 + bp] = ep + 1;
      } else {
        int v;
        SPIN_T0;
        for (;;) {
          asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(c) : "memory");
#ifdef OKC_SPINTEST
          if (v >= n_keys + 1) break;   // (test builds: an unreachable target -> the spin guard must trap)
#else
          if (v >= n_keys) break;
#endif
          SPIN_CHECK;
          __nanosleep(64);
        }
      }
    } else if (tid == 0) {
      atomicAdd(p.ws_cnt + bp, end - start);
      int v;
      SPIN_T0;
      for (int spin = 0;; ++spin) {
        asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(p.ws_cnt + bp) : "memory");
        if (v >= n_keys) break;
        SPIN_CHECK;
        if (OKC_SPINDBG && spin > (1 << 20)) {   // debug builds: report and give up instead of hanging
          printf("coop wait stuck: block (%d,%d,%d) bp %d counter %d n_keys %d start %d end %d\n", blockIdx.x,
                 blockIdx.y, blockIdx.z, bp, v, n_keys, start, end);
          break;
        }
        __nanosleep(64);
      }
    }
    csync<WS, NT>();
    DBG(4);
    const int r_lo = split_idx * R, r_hi = min(L * 16, r_lo + R);
    const int part = tid & 7;
#if OKC_FIN1
#pragma unroll 1
    for (int rbase = r_lo; rbase < r_hi; rbase += NT / 8) {   // warp-uniform trip count (shuffles below)
#else
    for (int rbase = r_lo; rbase < r_hi; rbase += NT / 8) {   // warp-uniform trip count (shuffles below)
#endif
      const int rr = rbase + (tid >> 3);
      const bool act = rr < r_hi;
      const int j = act ? rr >> 4 : 0, hh = act ? rr & 15 : 0;
      const uint4 graw = act ? *reinterpret_cast<const uint4*>(p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + part * 8)
                             : make_uint4(0, 0, 0, 0);
      float y[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      float lsum = 0.f;
      sum_copies<L>(p, bp, j, hh, part, act, y, lsum);
      const float inv = lsum > 0.f ? __fdividef(vscale, lsum) : 0.f;
      float ss = 0.f;
#pragma unroll
      for (int e = 0; e < 8; ++e) { y[e] = pr8(y[e] * inv); ss += y[e] * y[e]; }
      ss += __shfl_xor_sync(0xffffffffu, ss, 1);
      ss += __shfl_xor_sync(0xffffffffu, ss, 2);
      ss += __shfl_xor_sync(0xffffffffu, ss, 4);
""",
    _DE23,
    r"""      if (act) *reinterpret_cast<uint4*>(p.out + (ix_t)(b * L + j) * (p.Hq * 64) + (16 * pair + hh) * 64 + part * 8) = ov;
    }
    if (!OKC_SENSE && !OKC_SENSE2 && !OKC_PARITY) {
      csync<WS, NT>();
      if (tid == 0) {   // the last CTA out resets both counters (every CTA has left the wait by then)
        const int old = atomicAdd(p.ws_cnt + 16384 + bp, 1);
        if (old + 1 == nact) {
          p.ws_cnt[bp] = 0;
          p.ws_cnt[16384 + bp] = 0;
        }
      }
    }
    DBG(5);
  } else {
  if (tid == 0) {
    const int mine = end - start;
    int old;
    if constexpr (MRG2) asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n" : "=r"(old) : "l"(p.ws_cnt + bp), "r"(mine) : "memory");
    else old = atomicAdd(p.ws_cnt + bp, mine);
    S.flag = (old + mine == n_keys);
  }
  csync<WS, NT>();
  DBG(4);
  if (S.flag) {
  if constexpr (!MRG2) gpu_fence();
  DBG(14);

  // ---- last CTA: sum the copies, normalize, rmsnorm * sigmoid(gate), store; reset the workspace ----
  if (p.nc == 1) {
    fin_nc1<L, NT>(p, b, pair, bp, vscale, 0);
  } else
  {
    const int part = tid & 7;
    for (int rr = tid >> 3; rr < L * 16; rr += NT / 8) {
      const int j = rr >> 4, hh = rr & 15;
      float y[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      float lsum = 0.f;
      // gate row in flight with the copies (one L2 round trip per row instead of two)
      const uint4 graw = *reinterpret_cast<const uint4*>(p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + part * 8);
      sum_copies<L>(p, bp, j, hh, part, true, y, lsum);
      const float inv = lsum > 0.f ? __fdividef(vscale, lsum) : 0.f;
      float ss = 0.f;
#pragma unroll
      for (int e = 0; e < 8; ++e) { y[e] = pr8(y[e] * inv); ss += y[e] * y[e]; }
      ss = oct_sum(ss);
""",
    _DE23,
    r"""      *reinterpret_cast<uint4*>(p.out + (ix_t)(b * L + j) * (p.Hq * 64) + (16 * pair + hh) * 64 + part * 8) = ov;
    }
  }
  if (tid == 0) p.ws_cnt[bp] = 0;
  DBG(5);
  if (p.dbg && tid == 0) p.dbg[(blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) * DBGSTRIDE + 6] = 1;
  }
  }
  if constexpr (CONT) csync<WS, NT>();   // consumers' shared memory is reused by the next segment
  else __syncthreads();                   // shared memory is reused by the next segment
  }
  return true;
}

// Flat grids whose CTAs are all resident: once every CTA has merged all its segments (grid-wide count),
// each CTA finalizes its own slice of all requests' rows (sum the copies, normalize, rmsnorm * gate, store,
// zero the workspace). Runs on the NT consumer threads; the last CTA out resets the two counters.
template <int L, bool WS, int NT>
__device__ __forceinline__ void flat_finalize(const Params& p, const int* sense_s) {
  const int tid = threadIdx.x;
  pdl_wait();   // a CTA without segments has not waited yet (the gate rows are qkv)
  const int G = gridDim.x * gridDim.y * gridDim.z;
  const int c = blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z);
  int* cnt = p.ws_cnt + 30000;
  if constexpr (!OKC_MERGE3) gpu_fence();   // (OKC_MERGE3: thread 0's acq_rel arrive releases the CTA's reds)
  csync<WS, NT>();
  constexpr bool PAR = OKC_PARITY;
  if (tid == 0 && PAR) {
    // two grid counters alternating per launch (parity = the epoch thread 0 read at kernel start): the last CTA
    // to arrive resets the other counter and bumps the epoch; no departure counter at the end of the kernel
    cp_wait<0>();
    const int ep = *reinterpret_cast<const volatile int*>(sense_s);
    int* ac = p.ws_cnt + 30020 + (ep & 1);
    int old;
    if constexpr (OKC_MERGE3) asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;\n" : "=r"(old) : "l"(ac) : "memory");
    else old = atomicAdd(ac, 1);
    if (old + 1 == G) {
      p.ws_cnt[30020 + ((ep & 1) ^ 1)] = 0;
      p.ws_cnt[30022] = ep + 1;
      if (OKC_W0ENABLE) {   // the per-SM rank registration (read by every CTA at kernel start, before arriving here)
        cnt[2] = 0;
        cnt[3] = 0;
        for (int k = 0; k < 8; ++k) p.ws_cnt[30030 + k] = 0;
        for (int i = 0; i < G / 2 && i < 1700; ++i) p.ws_cnt[31000 + i] = 0;
      }
    } else {
      int v;
      SPIN_T0;
      for (;;) {
        asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(ac) : "memory");
        if (v >= G) break;
        SPIN_CHECK;
        __nanosleep(64);
      }
    }
  } else if (tid == 0 && OKC_SENSE) {   // sense-reversing grid barrier (flag at cnt[8]): no departure counter
    int sense;
    asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(sense) : "l"(cnt + 8) : "memory");
    int old;
    asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;\n" : "=r"(old) : "l"(cnt) : "memory");
    if (old + 1 == G) {
      cnt[0] = 0;
      asm volatile("st.release.gpu.global.s32 [%0], %1;\n" ::"l"(cnt + 8), "r"(sense ^ 1) : "memory");
    } else {
      int v;
      SPIN_T0;
      for (;;) {
        asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(cnt + 8) : "memory");
        if (v != sense) break;
        SPIN_CHECK;
        __nanosleep(64);
      }
    }
  } else if (tid == 0) {
    atomicAdd(cnt, 1);
    int v;
    SPIN_T0;
    for (;;) {
      asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(cnt) : "memory");
      if (v >= G) break;
      SPIN_CHECK;
      __nanosleep(64);
    }
  }
  csync<WS, NT>();
  const int pairs = p.Hkv >> 1;
  const int rows = p.B * pairs * L * 16;
  const int R = fdiv_i(rows + G - 1, G);
  const int r_lo = c * R, r_hi = min(rows, r_lo + R);
  const float vscale = __ldg(p.v_scale);
  const int part = tid & 7;
  for (int rbase = r_lo; rbase < r_hi; rbase += NT / 8) {   // warp-uniform trip count (shuffles below)
    const int r = rbase + (tid >> 3);
    const bool act = r < r_hi;
    const int bp = act ? r / (L * 16) : 0, rr = act ? r % (L * 16) : 0;
    const int j = rr >> 4, hh = rr & 15;
    const int b = (pairs == 1) ? bp : fdiv_i(bp, pairs), pair = bp - b * pairs;
    const uint4 graw = act ? *reinterpret_cast<const uint4*>(p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + part * 8)
                           : make_uint4(0, 0, 0, 0);
    float y[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float lsum = 0.f;
    sum_copies<L>(p, bp, j, hh, part, act, y, lsum);
    const float inv = lsum > 0.f ? __fdividef(vscale, lsum) : 0.f;
    float ss = 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) { y[e] = pr8(y[e] * inv); ss += y[e] * y[e]; }
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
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
    if (act) *reinterpret_cast<uint4*>(p.out + (ix_t)(b * L + j) * (p.Hq * 64) + (16 * pair + hh) * 64 + part * 8) = ov;
  }
  if (!OKC_SENSE && !PAR) {
    csync<WS, NT>();
    if (tid == 0) {
      const int old = atomicAdd(cnt + 1, 1);
      if (old + 1 == G) {
        cnt[0] = 0;
        cnt[1] = 0;
        cnt[2] = 0;   // weighted partition: arrivals, placement flag, per-SM ranks
        cnt[3] = 0;
        for (int i = 0; i < G / 2 && i < 1700; ++i) p.ws_cnt[31000 + i] = 0;
      }
    }
  }
}

template <int L, bool FLAT, int MODE = 0>
__global__ void __launch_bounds__(Cfg<L, FLAT>::NTX, Cfg<L, FLAT>::MINB) attn_kernel(const __grid_constant__ Params p) {
  constexpr int NT = Cfg<L, FLAT>::NT;
  constexpr int STAGES = Cfg<L, FLAT>::STAGES;
  constexpr int IDX_SLOTS = 2 * STAGES;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  // 1024-byte aligned base: the 128B-swizzled tiles must start on swizzle-pattern boundaries (wgmma)
  Smem<L, FLAT>& S = *reinterpret_cast<Smem<L, FLAT>*>(smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u));
  const int pair = blockIdx.z;
  DBG(0);
#if OKC_SMDBG
  if (p.dbg && threadIdx.x == 0) {
    unsigned smid;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
    p.dbg[(blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) * DBGSTRIDE + 15] = smid;
  }
#endif
  if (!FLAT) {
    // grid (n_splits, B): request b, split s of its window / context
    const int split = blockIdx.x, b = blockIdx.y;
    // OKC_SPEC (MODE | 8 builds, chosen by the host for one request with page size 1): SGLang's FA3 backend builds
    // page_table = req_to_token[req_pool_indices, :max_seq_len_k] (sglang/srt/layers/attention/
    // flashattention_backend.py, init_forward_metadata: decode / target-verify paths), so with one request its row
    // is exactly seq_len + q_len entries wide. The page table's width is a shape: speculate seq = width - q_len and
    // issue the window's page indices in the same trip as cache_seqlens; the real length is checked (segment) before
    // the indices are used for any K/V address or any softmax work, and a miss re-runs everything with the real one
    const int seq_ld = __ldg(p.seq_lens + b);
    constexpr bool SPEC = (MODE & 8) != 0;
    int seq = SPEC ? p.max_pages - L : seq_ld;
    for (;;) {
    const int lo = p.window ? max(0, seq + 1 - p.window) : 0;
    const int n_keys = seq + L - lo;
    int chunk = fdiv_i(n_keys + p.n_splits - 1, p.n_splits);
    chunk = (chunk + 15) & ~15;
#if OKC_TCHUNK
    // plain split-KV: whole tiles per split (the per-CTA tile count is what costs); trailing splits may get no keys:
    // they skip the workspace merge (the merge counts keys, the cooperative finalize counts the splits with keys).
    // Not for clusters (an empty cluster CTA still runs the cluster epilogue: measured slower)
    if ((MODE & 3) == 0 ? p.cs <= 1 : (MODE & 3) != 2) {
      const int ntl = ((n_keys + 63) >> 6) + p.n_splits - 1;
      // OKC_MAGICDIV: ceil(2^32 / n_splits) from the host (exact for ntl < 2^20, n_splits <= 1024): one IMAD.HI instead
      // of the ~20-instruction fdiv_i on the once-path (scout's census)
      if constexpr (OKC_MAGICDIV) chunk = (p.ns_magic ? (int)__umulhi((unsigned)ntl, p.ns_magic) : ntl) << 6;
      else chunk = fdiv_i(ntl, p.n_splits) << 6;
    }
#endif
    int start = lo + split * chunk;
    int end = min(seq + L, start + chunk);
    // OKC_UNEV: splits beyond the SM count share an SM with an earlier split, which gets the warp schedulers'
    // priority: the first-wave splits take w0/1024 of a second-wave split's tiles (only when every split still gets
    // at least one tile, so all splits have keys and the cooperative finalize counts all of them)
    const int unev_tiles = (n_keys + 63) >> 6;
    const bool unev = OKC_UNEV && (MODE & 3) == 3 && p.unev > 0 && unev_tiles >= 2 * p.n_splits;
    if (unev) {
      const int H = p.unev;
      const long long wn = (long long)p.w0 * min(p.n_splits, H) + 1024LL * max(0, p.n_splits - H);
      const long long w_s = (long long)p.w0 * min(split, H) + 1024LL * max(0, split - H);
      const long long w_e = (long long)p.w0 * min(split + 1, H) + 1024LL * max(0, split + 1 - H);
      start = lo + (int)(unev_tiles * w_s / wn) * 64;
      end = min(seq + L, lo + (int)(unev_tiles * w_e / wn) * 64);
    }
    if (start >= end) {
      if (SPEC && seq != seq_ld) { seq = seq_ld; continue; }   // (OKC_SPEC: an empty split only on the real length)
      if ((MODE & 3) == 0 ? p.cs > 1 : (MODE & 3) == 2) {   // still part of its cluster: contributes an empty partial, finalizes its slice
        pdl_wait();     // (the gate rows are qkv)
        cluster_stage_gate<L>(p, S, b, pair);
        if (threadIdx.x == 0) cp_async4(smem_u32(&S.scl[1]), p.v_scale);
        cp_commit();
        float* PB = reinterpret_cast<float*>(S.k);
        float* PL = PB + L * 16 * 64;
        for (int e = threadIdx.x; e < L * 16 * 64; e += NT) PB[e] = 0.f;
        for (int e = threadIdx.x; e < L * 16; e += NT) PL[e] = 0.f;
        cp_wait<0>();
        __syncthreads();
        cluster_finish<L>(p, S, b, pair, n_keys, chunk);
      }
      return;
    }
    if (segment<L, FLAT, 0, MODE>(p, S, b, pair, split == 0, start, end, seq, n_keys, split - fdiv_i(split, p.nc) * p.nc,
                                  chunk, 0, SPEC ? seq_ld : seq))
      return;
    seq = seq_ld;   // (OKC_SPEC miss: today's path with the real length)
    }
  }
  if constexpr (FLAT && (L == 8 || OKC_FLATCOOP1C) && OKC_PARITY) {
    if (p.coop && threadIdx.x == 0) {   // the grid barrier's epoch, long before it is needed
      cp_async4(smem_u32(&S.sense), p.ws_cnt + 30022);
      cp_commit();
    }
  }
  // OKC_W0EARLY: the per-SM registration's atomics go out from warp 1 while warp 0 builds the prefix sums
  const bool w0on = OKC_W0ENABLE && p.coop && p.resident && p.w0 != 1024 && gridDim.y * gridDim.z == 1 && (gridDim.x & 1) == 0;
  // OKC_W0L1: the same uneven per-SM shares for the non-cooperative (q_len 1) flat grids. No grid barrier ends those,
  // so the registration state is generation-tagged: a monotonic launch counter picks one of two state copies, and
  // the launch's last registrant clears the other copy (the previous launch's) for the next launch
  const bool w0g = OKC_W0L1 && OKC_W0ENABLE && !p.coop && p.resident && p.w0 != 1024;
  int w0g_rank = 2, w0g_par = 0, w0g_gen = 0;
  unsigned w0_smid = 0;
  int w0_rank = 0;
  if (OKC_W0EARLY && w0on && threadIdx.x == 32) {
    asm volatile("mov.u32 %0, %%smid;" : "=r"(w0_smid));
    const int Gx = gridDim.x;
    w0_rank = ((int)w0_smid < Gx / 2) ? atomicAdd(p.ws_cnt + 31000 + w0_smid, 1) : 2;
    if (w0_rank >= 2 || OKC_W0FORCEBAD) atomicExch(p.ws_cnt + 30003, 1);
    if (OKC_W0BID && w0_rank < 2) p.ws_cnt[31200 + 2 * w0_smid + w0_rank] = (int)blockIdx.x + 1;
    gpu_fence();
    atomicAdd(p.ws_cnt + (OKC_W0SPREAD ? 30030 + (blockIdx.x & 7) : 30002), 1);   // (8 counters: no single hot address)
  }
  if (w0g && threadIdx.x == 32) {
    unsigned smid;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
    const int Gx = gridDim.x;
    const unsigned og = (unsigned)atomicAdd(p.ws_cnt + 32000, 1);   // launch generation (G registrants per launch)
    w0g_gen = (int)(og / (unsigned)Gx);
    w0g_par = w0g_gen & 1;
    if (og % (unsigned)Gx == (unsigned)Gx - 1) {   // the launch's last registrant: clear the copy the next launch uses
      for (int i = 0; i < Gx / 2; ++i) p.ws_cnt[32010 + (w0g_par ^ 1) * 136 + i] = 0;
      p.ws_cnt[32002 + (w0g_par ^ 1)] = 0;
    }
    w0g_rank = ((int)smid < Gx / 2) ? atomicAdd(p.ws_cnt + 32010 + w0g_par * 136 + smid, 1) : 2;
    if (w0g_rank >= 2 || OKC_W0FORCEBAD) atomicExch(p.ws_cnt + 32002 + w0g_par, 1);
    if (w0g_rank < 2) p.ws_cnt[32300 + 2 * smid + w0g_rank] = (int)blockIdx.x + 1;
    __threadfence();
    atomicAdd(p.ws_cnt + 32001, 1);   // registered (monotonic: launch g is complete at (g + 1) * G)
    w0g_rank = (w0g_rank & 3) | ((int)smid << 2);
  }
  // grid (G): CTA c takes keys [c*T/G, (c+1)*T/G) of all requests' keys laid end to end (equal work)
  // OKC_FPART: warp 0 computes the key range and the segment list right after its prefix sums (one request per lane)
  constexpr bool fpart = OKC_FPART && L == 1 && !OKC_W0ENABLE && !OKC_W0L1 && OKC_WSPLIT == 500 && !OKC_BALPART &&
                         !OKC_SWAPHALF && !OKC_DYN;   // (compile time: no run-time branch in the main flow)
  if constexpr (OKC_EARLYBAR && L == 1 && Cfg<L, FLAT>::WS && !OKC_CONT && !OKC_PTR) {
    if (threadIdx.x == 32) {   // the first segment's stage barriers (segment() skips its init for that segment)
      for (int st = 0; st < Cfg<L, FLAT>::STAGES; ++st) {
        mbar_init_n(&S.full[st], Cfg<L, FLAT>::NP);
        mbar_init_n(&S.empty[st], Cfg<L, FLAT>::F2 ? 8 : (OKC_XP_ARRALL ? Cfg<L, FLAT>::NT : Cfg<L, FLAT>::NT / 32));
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
        constexpr int SEGKF = (L == 8) ? OKC_SEGK8 : OKC_SEGK1;
        const int64_t Tg = (int64_t)S.cum[p.B] + (SEGKF > 0 ? (int64_t)(p.B - 1) * SEGKF : 0);
        int csg = (int)((int64_t)blockIdx.x * Tg / gridDim.x), ceg = (int)((int64_t)(blockIdx.x + 1) * Tg / gridDim.x);
        if (SEGKF > 0) {
          auto vmapg = [&](int v) -> int {
            int lo_b = 0, hi_b = p.B - 1;
            while (lo_b < hi_b) {
              const int mid = (lo_b + hi_b + 1) >> 1;
              if (S.cum[mid] + mid * SEGKF <= v) lo_b = mid; else hi_b = mid - 1;
            }
            return min(v - lo_b * SEGKF, S.cum[lo_b + 1]);
          };
          csg = vmapg(csg);
          ceg = vmapg(ceg);
        }
        int b = 0, n = 0;
        while (S.cum[b + 1] <= csg) ++b;
        for (; b < p.B && S.cum[b] < ceg && n < MAXSEG; ++b) {
          S.seg[n][0] = b;
          S.seg[n][1] = max(csg, S.cum[b]) - S.cum[b];
          S.seg[n][2] = min(ceg, S.cum[b + 1]) - S.cum[b];
          ++n;
        }
        S.nseg = n;
        S.fcs = csg;
        S.fce = ceg;
      }
    } else if (fpart) {   // (one iteration above: lane b holds cum[b + 1] = incl_l, cum[b] = incl_l - n_l; lanes >= B: n = 0)
      const unsigned FULL = 0xffffffffu;
      const int lane_f = (int)threadIdx.x;
      constexpr int SEGKF = (L == 8) ? OKC_SEGK8 : OKC_SEGK1;
      const int excl = incl_l - n_l;
      const int64_t Tf = (int64_t)__shfl_sync(FULL, incl_l, 31) + (SEGKF > 0 ? (int64_t)(p.B - 1) * SEGKF : 0);
      const int cf = blockIdx.x, Gf = gridDim.x;
      int csf = (int)((int64_t)cf * Tf / Gf), cef = (int)((int64_t)(cf + 1) * Tf / Gf);
      if (SEGKF > 0) {   // virtual -> real: the last request whose virtual start (cum[b] + b * SEGK) is <= v
        const int vstart = excl + lane_f * SEGKF;
        const unsigned ms = __ballot_sync(FULL, lane_f < p.B && vstart <= csf);
        const unsigned me = __ballot_sync(FULL, lane_f < p.B && vstart <= cef);
        const int bs = 31 - __clz(ms), be = 31 - __clz(me);   // (lane 0 always qualifies: virtual start 0)
        const int is = __shfl_sync(FULL, incl_l, bs), ie = __shfl_sync(FULL, incl_l, be);
        csf = min(csf - bs * SEGKF, is);
        cef = min(cef - be * SEGKF, ie);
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
      if (OKC_PTPF && mi != 0u && csf < cef) {   // the first segment's first STAGES tiles of page indices toward L2
        const int b0 = __ffs(mi) - 1;
        const int seqb = __shfl_sync(FULL, seq_l, b0), exb = __shfl_sync(FULL, excl, b0), inb = __shfl_sync(FULL, incl_l, b0);
        const int lob = p.window ? max(0, seqb + 1 - p.window) : 0;
        const int s0 = max(csf, exb) - exb + lob, s1 = min(cef, inb) - exb + lob;
        const int cend = min(min(s1, seqb), s0 + Cfg<L, FLAT>::STAGES * TILE);
        if (cend > s0) {
          const long long e0 = (long long)b0 * p.max_pages + (s0 >> p.lp);
          const long long e1 = (long long)b0 * p.max_pages + ((cend - 1) >> p.lp);
          const long long l0 = e0 >> 5, l1 = e1 >> 5;   // 128-byte lines of int32 page indices
          if (l0 + lane_f <= l1) asm volatile("prefetch.global.L2 [%0];" ::"l"(p.page_table + ((l0 + lane_f) << 5)));
        }
      }
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) FPRO_STAMP(40);
  const int64_t T0 = S.cum[p.B];
  // OKC_SEGK: every request boundary costs a CTA that crosses it a whole extra segment (q staging, pipeline refill,
  // merge: ~7 us at q_len 8), so the shares are cut in a virtual key space with SEGK keys inserted before each
  // request after the first, then mapped back (a CTA crossing a boundary gets SEGK fewer real keys)
  constexpr int SEGK = (L == 8) ? OKC_SEGK8 : OKC_SEGK1;
  const int64_t T = T0 + (SEGK > 0 ? (int64_t)(p.B - 1) * SEGK : 0);
  const int c = blockIdx.x, G = gridDim.x;
#if OKC_BALPART
  // balanced shares with one 32-bit division (T < 2^31: at most 512 requests of ~1M keys)
  const unsigned Tq = (unsigned)T / (unsigned)G, Tr = (unsigned)T - Tq * (unsigned)G;
  int cs = (int)(c * Tq + min((unsigned)c, Tr)), ce = cs + (int)Tq + ((unsigned)c < Tr ? 1 : 0);
#else
  // (OKC_SWAPHALF, experiment: the first-dispatched half of the grid takes the second half of the keys)
  const int cpart = (OKC_SWAPHALF && (G & 1) == 0) ? (c + (G >> 1)) % G : c;
  int cs, ce;
  if constexpr (fpart) {   // (OKC_FPART: computed by warp 0)
    cs = S.fcs;
    ce = S.fce;
  } else {
    cs = (int)((int64_t)cpart * T / G);
    ce = (int)((int64_t)(cpart + 1) * T / G);
  }   // (a float-estimate + correction
  // version without the 64-bit division call measured slower: q_len 1 b16 full +3 us, likely code layout)
#endif
  if (OKC_WSPLIT != 500 && (G & 1) == 0 && gridDim.y * gridDim.z == 1) {
    // CTAs c and c + G/2 are dispatched to the same SM, and the first one dispatched runs faster: give the first
    // half of the grid OKC_WSPLIT per mille of the keys
    const int64_t Th = T * OKC_WSPLIT / 1000, H = G >> 1;
    if (c < H) { cs = (int)((int64_t)c * Th / H); ce = (int)((int64_t)(c + 1) * Th / H); }
    else { cs = (int)(Th + (int64_t)(c - H) * (T - Th) / H); ce = (int)(Th + (int64_t)(c + 1 - H) * (T - Th) / H); }
  }
  int vc = c;
  if (w0on) {
    // The two CTAs sharing an SM do not progress equally (the first one dispatched gets more issue slots), so
    // give the first one a larger share: slot 2 * SM + arrival rank. Every CTA waits until all have registered;
    // any SM with more than two (another kernel holding SMs) falls back to the even split.
    if (threadIdx.x == (OKC_W0EARLY ? 32 : 0)) {
      unsigned smid = w0_smid;
      int* reg = p.ws_cnt + 31000;
      int* arrive = p.ws_cnt + 30002;
      int* bad = p.ws_cnt + 30003;
      int rank = w0_rank;
      if (!OKC_W0EARLY) {
        asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
        rank = ((int)smid < G / 2) ? atomicAdd(reg + smid, 1) : 2;
        if (rank >= 2 || OKC_W0FORCEBAD) atomicExch(bad, 1);   // (OKC_W0FORCEBAD: test the even-split fallback)
        if (OKC_W0BID && rank < 2) p.ws_cnt[31200 + 2 * smid + rank] = c + 1;   // who took this SM's slot
        gpu_fence();
        atomicAdd(OKC_W0SPREAD ? p.ws_cnt + 30030 + (c & 7) : arrive, 1);
      }
      int v;
      SPIN_T0;
      if (OKC_W0SPREAD) {   // every CTA registered: counter k holds the CTAs c with c % 8 == k
        for (int k = 0; k < 8; ++k) {
          const int need = (G - k + 7) >> 3;
          for (;;) {
            asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(p.ws_cnt + 30030 + k) : "memory");
            if (v >= need) break;
            SPIN_CHECK;
          }
        }
      } else {
        for (;;) {
          asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(arrive) : "memory");
          if (v >= G) break;
          SPIN_CHECK;
        }
      }
      asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(bad) : "memory");
      if (OKC_W0BID && !v) {   // rank by blockIdx order on the SM (the lower index gets the issue-slot priority)
        int other;
        asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(other) : "l"(p.ws_cnt + 31200 + 2 * smid + (rank ^ 1)) : "memory");
""",
    _DE24,
    r"""  if (w0g) {
    if (threadIdx.x == 32) {
      const unsigned smid = (unsigned)w0g_rank >> 2;
      int rank = w0g_rank & 3;
      int v;
      const unsigned need = ((unsigned)w0g_gen + 1u) * (unsigned)G;
      SPIN_T0;
      for (;;) {
        asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(p.ws_cnt + 32001) : "memory");
        if ((int)((unsigned)v - need) >= 0) break;
        SPIN_CHECK;
      }
      asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(p.ws_cnt + 32002 + w0g_par) : "memory");
      if (!v) {
        int other;
        asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(other) : "l"(p.ws_cnt + 32300 + 2 * smid + (rank ^ 1)) : "memory");
""",
    _DE24,
    r"""  if (SEGK > 0 && !fpart) {   // virtual -> real key positions
    auto vmap = [&](int v) -> int {
      int lo_b = 0, hi_b = p.B - 1;   // the last request whose virtual start is <= v
      while (lo_b < hi_b) {
        const int mid = (lo_b + hi_b + 1) >> 1;
        if (S.cum[mid] + mid * SEGK <= v) lo_b = mid; else hi_b = mid - 1;
      }
      return min(v - lo_b * SEGK, S.cum[lo_b + 1]);
    };
    cs = vmap(cs);
    ce = vmap(ce);
  }
  if (!(OKC_DYN && Cfg<L, FLAT>::WS) && cs >= ce) {
    if constexpr (L == 8 || OKC_FLATCOOP1C) {
      if (p.coop) {   // still part of the grid-wide finalize
        if constexpr (Cfg<L, FLAT>::WS) {
          if (threadIdx.x < Cfg<L, FLAT>::NT) flat_finalize<L, true, Cfg<L, FLAT>::NT>(p, &S.sense);
        } else {
          flat_finalize<L, false, Cfg<L, FLAT>::NTX>(p, &S.sense);
        }
      }
    }
    return;
  }
  if constexpr (Cfg<L, FLAT>::WS && OKC_TMAPG && OKC_PGCONT && (L == 1 || OKC_TMAPG8)) {
    // OKC_PGCONT: the page-index TMA ring's barriers set up once per launch; slots and phases continue across this
    // CTA's segments (no per-segment re-init of an mbarrier an earlier async copy completed)
    if (threadIdx.x == Cfg<L, FLAT>::NT) {
      for (int st = 0; st < 4; ++st) mbar_init_n(&S.pbar[st], 1);
      S.pgc = 0;
      mbar_fence_init();
    }
    __syncthreads();
  }
  if constexpr (Cfg<L, FLAT>::WS && OKC_CONT) {   // continuous pipeline: stage barriers set up once per launch
    if (threadIdx.x == 0) {
      for (int st = 0; st < Cfg<L, FLAT>::STAGES; ++st) {
        mbar_init_n(&S.full[st], Cfg<L, FLAT>::NP);
        mbar_init_n(&S.empty[st], OKC_XP_ARRALL ? Cfg<L, FLAT>::NT : Cfg<L, FLAT>::NT / 32);
      }
#if OKC_DYN
      for (int k = 0; k < 16; ++k) {
        mbar_init_n(&S.dqf[k], 1);
        mbar_init_n(&S.dqe[k], Cfg<L, FLAT>::NT / 32);
      }
#endif
      mbar_fence_init();
    }
  }
  // segment list in shared memory (keeps the per-segment loop state out of registers)
  if (threadIdx.x == 0 && !fpart) {
    int b = 0, n = 0;
    while (S.cum[b + 1] <= cs) ++b;
    for (; b < p.B && S.cum[b] < ce && n < MAXSEG; ++b) {
      S.seg[n][0] = b;
      S.seg[n][1] = max(cs, S.cum[b]) - S.cum[b];
      S.seg[n][2] = min(ce, S.cum[b + 1]) - S.cum[b];
      ++n;
    }
    S.nseg = n;
  }
  if (!fpart) __syncthreads();   // (OKC_FPART: warp 0 wrote the list before the barrier above)
  if (threadIdx.x == 0) FPRO_STAMP(41);
  const int nseg = S.nseg;
#if OKC_SEGDBG
  if (p.dbg && threadIdx.x == 0) p.dbg[(blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) * DBGSTRIDE + 7] = nseg;
  if (threadIdx.x == 0) S.dbgn = 0;
#endif
#if OKC_SEGDBG
  if (p.dbg && threadIdx.x == 0) {
    unsigned smid;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
    p.dbg[(blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) * DBGSTRIDE + 24] = smid;
    p.dbg[(blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) * DBGSTRIDE + 25] = vc;
  }
#endif
  auto run_segments = [&](auto role) {
    constexpr int R = decltype(role)::value;
    int tb = 0;
#pragma unroll 1
    for (int k = 0; k < nseg; ++k) {
      const int b = S.seg[k][0];
      const int seq = __ldg(p.seq_lens + b);
      const int lo = p.window ? max(0, seq + 1 - p.window) : 0;
      const int n_keys = seq + L - lo;
      const int s0 = S.seg[k][1] + lo, s1 = S.seg[k][2] + lo;
      const bool lead = OKC_SEGDBG && p.dbg && threadIdx.x == 0 && k < 2;
      const int dbase = (blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) * DBGSTRIDE + 16 + 4 * k;
      if (lead) { p.dbg[dbase] = gtime(); p.dbg[dbase + 2] = s1 - s0; p.dbg[dbase + 3] = b; }
      if (s0 < s1) {
        segment<L, FLAT, R>(p, S, b, pair, s0 == lo, s0, s1, seq, n_keys, vc - fdiv_i(vc, p.nc) * p.nc, 0,
                            OKC_CONT ? tb : 0, 0,
                            OKC_EARLYBAR && L == 1 && Cfg<L, FLAT>::WS && !OKC_CONT && !OKC_PTR && k == 0);
        tb += (s1 - s0 + TILE - 1) / TILE;
      }
      if (lead) p.dbg[dbase + 1] = gtime();
    }
    if constexpr (R == 1 && OKC_CONT) cp_wait<0>();   // the producer leaves with its copies landed
  };
#if OKC_DYN
  // Dynamic chunks (producer mode with a continuous pipeline): the concatenated keys are cut into G * OKC_DYNK
  // equal chunks; CTA c starts with chunk c and claims further chunks from a global counter, so the CTA that
  // runs faster (two share each SM, and they do not progress equally) takes more of them. The producer's first
  // thread turns each chunk into segments and hands them to the consumers through a shared-memory queue.
  auto run_dynamic = [&](auto role) {
    constexpr int R = decltype(role)::value;
    constexpr int QN = 16;
    const int NCH = G * OKC_DYNK;
    int tb = 0, qk = 0;
    if constexpr (R == 1) {
      const int q = threadIdx.x - Cfg<L, FLAT>::NT;
      int c = blockIdx.x;
#pragma unroll 1
      for (;;) {
        if (q == 0) {
          int n = 0;
          if (c < NCH) {
            const int cs = (int)((int64_t)c * T / NCH), ce = (int)((int64_t)(c + 1) * T / NCH);
            int lo_b = 0, hi_b = p.B - 1;   // first request with cum[b + 1] > cs
            while (lo_b < hi_b) {
              const int mid = (lo_b + hi_b) >> 1;
              if (S.cum[mid + 1] <= cs) lo_b = mid + 1; else hi_b = mid;
            }
            for (int b = lo_b; b < p.B && S.cum[b] < ce && n < MAXSEG; ++b) {
              S.pseg[n][0] = b;
              S.pseg[n][1] = max(cs, S.cum[b]) - S.cum[b];
              S.pseg[n][2] = min(ce, S.cum[b + 1]) - S.cum[b];
              ++n;
            }
          }
          S.pnseg = n;
          S.pchunk = c;
          for (int k = 0; k < n + (c < NCH ? 0 : 1); ++k) {   // the segments, or the end marker
            const int slot = qk % QN;
            if (qk >= QN) mbar_wait_full(&S.dqe[slot], ((qk / QN) - 1) & 1);
            if (c < NCH) {
              S.dq[slot][0] = S.pseg[k][0];
              S.dq[slot][1] = S.pseg[k][1];
              S.dq[slot][2] = S.pseg[k][2];
              S.dq[slot][3] = c;
            } else {
              S.dq[slot][0] = -1;
            }
            mbar_arrive(&S.dqf[slot]);
            ++qk;
          }
        }
        asm volatile("bar.sync 2, %0;\n" ::"n"(Cfg<L, FLAT>::NP) : "memory");
        const int n = S.pnseg, cc = S.pchunk;
        if (cc >= NCH) break;
#pragma unroll 1
        for (int k = 0; k < n; ++k) {
          const int b = S.pseg[k][0];
          const int seq = __ldg(p.seq_lens + b);
          const int lo = p.window ? max(0, seq + 1 - p.window) : 0;
          const int s0 = S.pseg[k][1] + lo, s1 = S.pseg[k][2] + lo;
          if (s0 < s1) {
            segment<L, FLAT, 1>(p, S, b, pair, s0 == lo, s0, s1, seq, seq + L - lo, cc - fdiv_i(cc, p.nc) * p.nc, 0, tb);
            tb += (s1 - s0 + TILE - 1) / TILE;
          }
        }
        if (q == 0) {   // every copy of this chunk is issued: claim the next one
          const int old = atomicAdd(p.ws_cnt + 30010 + pair, 1);   // one counter per KV pair (grid z)
          if (old == NCH - 1) p.ws_cnt[30010 + pair] = 0;   // the launch's last claim resets the counter
          c = G + old;
        }
        asm volatile("bar.sync 2, %0;\n" ::"n"(Cfg<L, FLAT>::NP) : "memory");   // pseg is rewritten next
      }
      cp_wait<0>();
    } else {
#pragma unroll 1
      for (;;) {
        const int slot = qk % QN;
        mbar_wait_full(&S.dqf[slot], (qk / QN) & 1);
        const int b = S.dq[slot][0], r0 = S.dq[slot][1], r1 = S.dq[slot][2], cc = S.dq[slot][3];
        __syncwarp();
        if ((threadIdx.x & 31) == 0) mbar_arrive(&S.dqe[slot]);
        ++qk;
        if (b < 0) break;
        const int seq = __ldg(p.seq_lens + b);
        const int lo = p.window ? max(0, seq + 1 - p.window) : 0;
        const int s0 = r0 + lo, s1 = r1 + lo;
        if (s0 < s1) {
          segment<L, FLAT, R>(p, S, b, pair, s0 == lo, s0, s1, seq, seq + L - lo, cc - fdiv_i(cc, p.nc) * p.nc, 0, tb);
          tb += (s1 - s0 + TILE - 1) / TILE;
        }
      }
    }
  };
#endif
  if constexpr (Cfg<L, FLAT>::WS) {
    // separate code for the two roles, so the producer warpgroup can hand its registers to the consumers
    if (threadIdx.x >= Cfg<L, FLAT>::NT) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
      if constexpr (OKC_SETMAXNREG) asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(Cfg<L, FLAT>::PREGS));
#endif
#if OKC_DYN
      run_dynamic(std::integral_constant<int, 1>());
#else
      run_segments(std::integral_constant<int, 1>());
#endif
    } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
      if constexpr (OKC_SETMAXNREG) asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(Cfg<L, FLAT>::CREGS));
#endif
#if OKC_DYN
      run_dynamic(std::integral_constant<int, 2>());
#else
      run_segments(std::integral_constant<int, 2>());
#endif
      if constexpr (L == 8 || OKC_FLATCOOP1C) {
        if (p.coop) flat_finalize<L, true, Cfg<L, FLAT>::NT>(p, &S.sense);
      }
    }
  } else {
    run_segments(std::integral_constant<int, 0>());
    if constexpr (FLAT && (L == 8 || OKC_FLATCOOP1C)) {
      if (p.coop) flat_finalize<L, false, Cfg<L, FLAT>::NTX>(p, &S.sense);
    }
  }
}

}  // namespace

template <int L>
void launch(const Params& p0, dim3 grid, cudaStream_t stream, int cs, bool clusters, bool pdl) {
  Params p = p0;
  p.pdlf = pdl ? 1 : 0;
  static bool init = false;
  const int sm_f = (int)sizeof(Smem<L, true>) + 1024, sm_n = (int)sizeof(Smem<L, false>) + 1024;
  const int sm = p.flat ? sm_f : sm_n;
  static int occ_c = 0, occ_f = 0, nsm = 0;
  static int occ_c1 = 0, occ_sp = 0, occ_sp1 = 0;   // (OKC_COOPGUARD) the coop ONE / SPEC / SPEC-ONE instances
  typedef void (*KernFn)(const Params);
  // per-request kernels, one build per launch mode (1 plain split-KV, 2 clusters, 3 cooperative); flat kernel
  // (slot 0, the run-time-mode build, only serves the sm_80 emulation of clusters: not built for sm_90)
  static const KernFn kn[4] = {attn_kernel<L, false, OKC_SM90 ? 2 : 0>, attn_kernel<L, false, 1>,
                               attn_kernel<L, false, 2>, attn_kernel<L, false, 3>};
#if OKC_ONE
  static const KernFn kn1[4] = {nullptr, attn_kernel<L, false, 5>, nullptr, attn_kernel<L, false, 7>};
#endif
#if OKC_SPEC
  static const KernFn ksp[4] = {nullptr, attn_kernel<L, false, 9>, nullptr, attn_kernel<L, false, 11>};
  static const KernFn ksp1[4] = {nullptr, attn_kernel<L, false, 13>, nullptr, attn_kernel<L, false, 15>};
#endif
  if (!init) {
    for (int m = 1; m < 4; ++m)
      cudaFuncSetAttribute(kn[m], cudaFuncAttributeMaxDynamicSharedMemorySize, (m == 2 && OKC_CLSM > sm_n) ? OKC_CLSM : sm_n);
#if OKC_ONE
    cudaFuncSetAttribute(kn1[1], cudaFuncAttributeMaxDynamicSharedMemorySize, sm_n);
    cudaFuncSetAttribute(kn1[3], cudaFuncAttributeMaxDynamicSharedMemorySize, sm_n);
#endif
#if OKC_SPEC
    for (int m = 1; m < 4; m += 2) {
      cudaFuncSetAttribute(ksp[m], cudaFuncAttributeMaxDynamicSharedMemorySize, sm_n);
      cudaFuncSetAttribute(ksp1[m], cudaFuncAttributeMaxDynamicSharedMemorySize, sm_n);
    }
#endif
    cudaFuncSetAttribute(attn_kernel<L, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm_f);
    if (clusters) cudaFuncSetAttribute(kn[2], cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_c, kn[3], Cfg<L, false>::NTX, sm_n);
#if OKC_ONE
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_c1, kn1[3], Cfg<L, false>::NTX, sm_n);
#endif
#if OKC_SPEC
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_sp, ksp[3], Cfg<L, false>::NTX, sm_n);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_sp1, ksp1[3], Cfg<L, false>::NTX, sm_n);
#endif
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_f, attn_kernel<L, true>, Cfg<L, true>::NTX, sm_f);
    int dev;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
    init = true;
  }
  // the cooperative finalize waits for every split of a request: only when the whole grid is resident
  Params q = p;
  if (q.coop && (long long)grid.x * grid.y * grid.z > (long long)(p.flat ? occ_f : occ_c) * nsm) q.coop = 0;
  q.resident = (p.flat && grid.y * grid.z == 1 && (int)grid.x == 2 * nsm && occ_f >= 2) ? 1 : 0;
  q.unev = (OKC_UNEV && !p.flat && q.coop && p.w0 != 1024 && grid.y * grid.z == 1 && (int)grid.x > nsm &&
            (int)grid.x <= 2 * nsm) ? nsm : 0;
  const bool cl = cs > 1 && clusters;
  KernFn kern = p.flat ? (KernFn)attn_kernel<L, true> : kn[cl ? 2 : (q.coop ? 3 : 1)];
#if OKC_ONE
  if (!p.flat && !cl && !(OKC_UNEV && q.unev)) {
    // every split holds at most one tile: whole tiles per split (TCHUNK) and at least as many splits as the longest
    // request's tiles (sliding windows: window + L - 1 keys)
    const long long kmax = p.window ? std::min<long long>((long long)p.window + L - 1, (long long)p.max_pages * p.P)
                                    : (long long)p.max_pages * p.P;
    if (OKC_TCHUNK && (long long)p.n_splits * 64 >= kmax) kern = kn1[q.coop ? 3 : 1];
  }
#endif
#if OKC_SPEC
  // one request, page size 1: the speculative-length builds (OKC_SPEC; the kernel verifies and falls back)
  if (!p.flat && !cl && !(OKC_UNEV && q.unev) && p.B == 1 && p.P == 1 && p.max_pages >= L && (int)grid.y == 1) {
    const bool one = kern != kn[q.coop ? 3 : 1];
    kern = one ? ksp1[q.coop ? 3 : 1] : ksp[q.coop ? 3 : 1];
  }
#endif
  if (OKC_COOPGUARD && q.coop && !p.flat && !cl) {
    // the instance actually launched must hold the whole grid, else its grid barrier would wait forever
    int occ_k = occ_c;
    KernFn plain = kn[1];
#if OKC_ONE
    if (kern == kn1[3]) { occ_k = occ_c1; plain = kn1[1]; }
#endif
#if OKC_SPEC
    if (kern == ksp[3]) { occ_k = occ_sp; plain = ksp[1]; }
    if (kern == ksp1[3]) { occ_k = occ_sp1; plain = ksp1[1]; }
#endif
#ifdef OKC_COOPGUARD_TEST
    occ_k = 0;   // (test builds: always take the fallback)
#endif
    if ((long long)grid.x * grid.y * grid.z > (long long)occ_k * nsm) {
      q.coop = 0;
      kern = plain;
    }
  }
  if (!p.flat && cs > 1 && !clusters) kern = kn[0];   // (sm_80 emulation of clusters: run-time mode)
  if (cl || pdl) {
    // cluster dims and / or programmatic stream serialization (PDL: this grid may start while the preceding
    // kernel finishes; the kernel waits with griddepcontrol.wait before reading qkv)
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid;
    cfg.blockDim = dim3(p.flat ? Cfg<L, true>::NTX : Cfg<L, false>::NTX, 1, 1);
    cfg.dynamicSmemBytes = (cl && OKC_CLSM > sm) ? OKC_CLSM : sm;   // (OKC_CLSM: one cluster CTA per SM)
    cfg.stream = stream;
    cudaLaunchAttribute attr[2];
    int na = 0;
    if (cl) {
      attr[na].id = cudaLaunchAttributeClusterDimension;
      attr[na].val.clusterDim.x = cs;
      attr[na].val.clusterDim.y = 1;
      attr[na].val.clusterDim.z = 1;
      ++na;
    }
    if (pdl) {
      attr[na].id = cudaLaunchAttributeProgrammaticStreamSerialization;
      attr[na].val.programmaticStreamSerializationAllowed = 1;
      ++na;
    }
    cfg.attrs = attr;
    cfg.numAttrs = na;
    cudaLaunchKernelEx(&cfg, kern, q);
  } else {
    kern<<<grid, p.flat ? Cfg<L, true>::NTX : Cfg<L, false>::NTX, sm, stream>>>(q);
  }
}

typedef CUresult (*EncodeTiledFn)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*,
                                   const cuuint64_t*, const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave,
                                   CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
static EncodeTiledFn get_encode() {
""",
    _DE25,
    r"""  return encode;
}
// the page table as one int32 vector, 64-entry boxes, zeros past the end
static CUtensorMap pt_map(void* base, long long n) {
  CUtensorMap m;
  cuuint64_t dims[1] = {(cuuint64_t)n};
  cuuint64_t strides[1] = {0};
  cuuint32_t box[1] = {64};
  cuuint32_t es[1] = {1};
  const CUresult r = get_encode()(&m, CU_TENSOR_MAP_DATA_TYPE_INT32, 1, base, dims, strides, box, es,
                                  CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
                                  CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled (page table) failed: ", (int)r);
  return m;
}
// [rows, row_bytes] byte view of a cache, boxes of one 128-byte row (one KV pair), 128-byte swizzle
static CUtensorMap row_map(void* base, long long rows, long long row_bytes) {
""",
    _DE25,
    r"""  CUtensorMap m;
  cuuint64_t dims[2] = {(cuuint64_t)row_bytes, (cuuint64_t)rows};
  cuuint64_t strides[1] = {(cuuint64_t)row_bytes};
  cuuint32_t box[2] = {128, 1};
  cuuint32_t es[2] = {1, 1};
  const CUresult r = encode(&m, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, base, dims, strides, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
                            CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)r);
  return m;
}

void run(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor k_cache,
         torch::Tensor v_cache, torch::Tensor page_table, torch::Tensor k_scale, torch::Tensor v_scale,
         torch::Tensor inv_freq, torch::Tensor out, torch::Tensor ws_acc, torch::Tensor ws_l,
         torch::Tensor ws_cnt, int64_t B, int64_t L, int64_t Hq, int64_t Hkv, int64_t P, int64_t window,
         int64_t rope, int64_t n_splits, int64_t flat, int64_t nc, double scale_log2,
         std::optional<torch::Tensor> dbg, int64_t cs, int64_t ncl, torch::Tensor scratch, torch::Tensor bar,
         int64_t tma) {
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
  p.B = (int)B; p.Hq = (int)Hq; p.Hkv = (int)Hkv; p.P = (int)P;
  TORCH_CHECK(P > 0 && (P & (P - 1)) == 0, "page size must be a power of two");
  TORCH_CHECK(k_cache.numel() / (Hkv * 64) < (1LL << 31), "cache rows must fit in 31 bits");
  p.lp = 0;
  while ((1 << p.lp) < P) ++p.lp;
  p.max_pages = (int)page_table.size(1);
  p.window = (int)window; p.rope = (int)rope; p.n_splits = (int)n_splits; p.flat = (int)flat; p.nc = (int)nc;
  p.ns_magic = (n_splits >= 2 && n_splits <= 1024) ? (unsigned)(((1ull << 32) + (uint64_t)n_splits - 1) / (uint64_t)n_splits) : 0u;
  TORCH_CHECK(n_splits <= 1024 || !OKC_MAGICDIV, "OKC_MAGICDIV: n_splits <= 1024");
  p.dbg = dbg.has_value() ? reinterpret_cast<long long*>(dbg->data_ptr<int64_t>()) : nullptr;
  p.cs = (int)cs; p.ncl = (int)ncl;
  p.scratch = scratch.data_ptr<float>();
  p.bar = bar.data_ptr<int>();
  p.ld_qkv = (int)qkv.size(-1);
  p.row_bytes = (int)(Hkv * 64);
  TORCH_CHECK((p.row_bytes & (p.row_bytes - 1)) == 0, "Hkv * 64 must be a power of two");
  p.lrb = 0;
  while ((1 << p.lrb) < p.row_bytes) ++p.lrb;
  p.off32 = (k_cache.numel() < (1LL << 32) && v_cache.numel() < (1LL << 32)) ? 1 : 0;   // larger caches: 64-bit offsets
  TORCH_CHECK(!OKC_OFF32 || ws_acc.numel() < (1LL << 31), "OKC_OFF32: workspace too large");
  TORCH_CHECK(B * (Hkv / 2) <= 4096, "at most 4096 (request, kv pair) slots in the counter workspace");
  TORCH_CHECK(!OKC_OFF32 || qkv.numel() < (1LL << 31), "OKC_OFF32: qkv too large");
  TORCH_CHECK(!OKC_OFF32 || (out.numel() < (1LL << 31) && page_table.numel() < (1LL << 31)), "OKC_OFF32: out / page table too large");
  p.scale_log2 = (float)scale_log2;
  dim3 grid((unsigned)n_splits, flat ? 1u : (unsigned)B, (unsigned)(Hkv / 2));
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  static int major = -1;
  if (major < 0) {
    int dev;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
  }
  p.tma = (OKC_TMA && (tma & 1) && major >= 9) ? 1 : 0;
  p.coop = OKC_COOP ? (int)((tma >> 1) & 1) : 0;
  p.w0 = (int)((tma >> 2) & 4095);
  if (p.w0 == 0) p.w0 = 1024;
  if (p.tma) {
    const long long rows = k_cache.numel() / (Hkv * 64);
    p.tk = row_map(k_cache.data_ptr(), rows, Hkv * 64);
    p.tv = row_map(v_cache.data_ptr(), rows, Hkv * 64);
  } else {
    memset(&p.tk, 0, sizeof(p.tk));
    memset(&p.tv, 0, sizeof(p.tv));
  }
  memset(&p.tpt, 0, sizeof(p.tpt));
  const bool pdl = ((tma >> 16) & 1) && major >= 9;   // programmatic dependent launch (off by default)
  if (L == 1) launch<1>(p, grid, stream, (int)cs, major >= 9, pdl);
  else launch<8>(p, grid, stream, (int)cs, major >= 9, pdl);
}
""",
))

_vjCPP_SRC = r"""
void run(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor k_cache,
         torch::Tensor v_cache, torch::Tensor page_table, torch::Tensor k_scale, torch::Tensor v_scale,
         torch::Tensor inv_freq, torch::Tensor out, torch::Tensor ws_acc, torch::Tensor ws_l,
         torch::Tensor ws_cnt, int64_t B, int64_t L, int64_t Hq, int64_t Hkv, int64_t P, int64_t window,
         int64_t rope, int64_t n_splits, int64_t flat, int64_t nc, double scale_log2,
         std::optional<torch::Tensor> dbg, int64_t cs, int64_t ncl, torch::Tensor scratch, torch::Tensor bar,
         int64_t tma);
"""

_vj_MOD = None
_vj_INV_FREQ = {}
_vj_WS = {}
_vj_NUM_SMS = {}
_vjLOG2E = 1.4426950408889634


def _vj_build(tag="", flags=()):
    from torch.utils.cpp_extension import load_inline
    major, minor = torch.cuda.get_device_capability()
    arch = f"{major}{minor}" + ("a" if major >= 9 else "")
    return load_inline(
        name=f"okc_attn_v298vjp{tag}_{arch}",
        cpp_sources=_vjCPP_SRC,
        cuda_sources=_vjCUDA_SRC,
        functions=["run"],
        extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}", f"-DOKC_SM90={1 if major >= 9 else 0}",
                           "--expt-relaxed-constexpr", *flags],
        verbose=False,
    )


def _vj_module():
    global _vj_MOD
    if _vj_MOD is None:
        _vj_MOD = _vj_build()
    return _vj_MOD


def _vj_inv_freq(theta, device):
    key = (float(theta), str(device))
    t = _vj_INV_FREQ.get(key)
    if t is None:
        if theta:
            t = 1.0 / (theta ** (torch.arange(0, 64, 2, device=device).float() / 64))
        else:
            t = torch.zeros(32, device=device)
        _vj_INV_FREQ[key] = t.float().contiguous()
    return t


def _vj_workspace(n_rows, device):
    """Persistent FP32 accumulators (zero between calls: the last CTA resets them)."""
    key = str(device)
    ws = _vj_WS.get(key)
    if ws is None or ws[0].numel() < n_rows * 64:
        n = max(n_rows, 1 << 15)
        ws = (torch.zeros(n * 64, dtype=torch.float32, device=device),
              torch.zeros(n, dtype=torch.float32, device=device),
              torch.zeros(n, dtype=torch.int32, device=device))
        _vj_WS[key] = ws
    return ws


def _vj_num_sms(device):
    key = str(device)
    if key not in _vj_NUM_SMS:
        _vj_NUM_SMS[key] = torch.cuda.get_device_properties(device).multi_processor_count
    return _vj_NUM_SMS[key]


# per-shape launch overrides measured on the judge's H200: (batch, q_len, sliding, kv pairs) -> plan fields
_vj_TUNED = {
    # (Oct 26 14:16-14:21, podbench_multi 15 rounds x2: b32 q8 sliding at 4 splits per request -- 128 CTAs, one per SM --
    # 16.10 -> 15.50 us; 3 splits +13%, 5 +10.6%, 6 +3.1%: since the faster per-request q8 loop (LATESYNCN, QKFIRST))
    (32, 8, True, 1): dict(n_splits=4, nc=1, coop=1),
    # (Oct 26 14:44-14:48: b1 q1 full with the cooperative finalize over 8 copies: GPU-1 plan sweep -1.6%, podbench_multi
    # 12 rounds 12.30 -> 12.00 us; coop with 1/2/4 copies +26/+16/+4%: same-address red serialization of 250 splits)
    (1, 1, False, 1): dict(nc=8, coop=1, n_splits=252),   # (experiment: 252 instead of 264 splits)
}


_vjOKC_FLATCOOP = 1
_vjOKC_PDL = 0      # launch with programmatic dependent launch (for a fused layer: overlaps the qkv GEMM's tail)
_vjOKC_FLAT1B = 0   # q_len 1, one full-layer request: flat kernel (Oct 26 00:14: the per-request coop plan, 264 splits, 4 copies, is now faster: f1 13.2 -> 12.6 us)
_vjOKC_PLAIN8 = 1   # q_len 8 sliding, >= 16 requests: plain split-KV, ~1 CTA per SM
_vjOKC_F2 = 0   # must match the CUDA macro _vjOKC_F2 (q_len 8 flat: 1 CTA per SM, two streams)
_vjOKC_S2 = 0   # must match the CUDA macro _vjOKC_S2 (q_len 8 per-request kernels: 2 streams, 1 CTA per SM)
_vjOKC_W0_L1 = 1024   # flat: first CTA's share on each SM, /1024 (uneven shares measured slower: the faster CTA is not always the first)
_vjOKC_W0_PR = 1024   # per-request coop grids, one request, more splits than SMs: first-wave tile weight /1024
_vjOKC_W0_L8 = 1135   # q_len 8 flat: the lower-blockIdx CTA of each SM takes 1135/2048 (Oct 25 re-sweeps: bottom 1130-1140; 1180 overloads it)


def _vj_plan(B, pairs, L, window, max_pages, P, device):
    """Launch plan for a shape: n_splits CTAs per (request, KV pair) or, flat, per KV pair over all
    requests; clusters of cs CTAs reduce through DSMEM (ncl clusters per request); nc workspace copies."""
    sms = _vj_num_sms(device)
    target = 2 * sms
    if not window and 1 < B <= 512:
        # full layer, several requests: equal shares of all requests' keys, one CTA pass per SM pair;
        # several workspace copies spread the end-of-run atomics (H200: b32 L1 206 us with 8 vs 237 with 1)
        ft = sms if (L == 8 and _vjOKC_F2 and torch.cuda.get_device_capability(device)[0] >= 9) else target
        # one workspace copy since the 16-byte merge atomics and the parity barriers (v101: q_len 1 b16 91.4 -> 90.0,
        # b32 167.7 -> 166.1 with 264 CTAs; q_len 8 b32 199.6 -> 198.0); single requests keep their copies (contention)
        return dict(n_splits=max(1, ft // pairs), flat=1, cs=0, ncl=1, nc=1)
    keys_max = min(window + L - 1, max_pages * P) if window else max_pages * P
    tiles = max(1, (keys_max + 63) // 64)
    reqs = B * pairs
    if L == 8 and _vjOKC_S2 and torch.cuda.get_device_capability(device)[0] >= 9:
        target = sms   # two tile streams per CTA, one CTA per SM (the kernel's _vjOKC_S2)
    if not window:
        if L == 1 and B == 1 and _vjOKC_FLAT1B:
            # one long request, q_len 1: the flat kernel (producer warps) over 2 CTAs per SM (H200: 14.4 -> 13.9 us)
            return dict(n_splits=max(1, ((target * 21) // 22) // pairs), flat=1, cs=0, ncl=1, nc=4)
        # one long request: plain split-KV over 2 CTAs per SM (clusters measured slower here); q_len 8: 252 CTAs
        # and 8 workspace copies (H200 b1: 20.7 -> 19.75 us vs 264 and 4)
        if L == 8:
            n = max(1, min(tiles, ((target * 21) // 22) // reqs))
            return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=max(1, min(n, 8)))
        n = max(1, min(tiles, target // reqs))
        # (q_len 1: the last CTA finalizes, over 4 workspace copies -- Oct 26 00:26, f1 per-request: coop 13.0-13.1 us,
        # last-CTA 12.6-12.9, one copy 15.2, two 14.0, eight 12.9-13.2; the flat kernel 13.6)
        return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=max(1, min(n, 4)), coop=0)
    if L == 1 and reqs < 24:
        # judge timings: plain split-KV with one tile per CTA and a single workspace copy beats clusters here
        # (Oct 25 21:36, after the cheaper merges: b1 33 splits (one tile each) 6.6 -> 6.5 us vs 32, b16 16 splits
        # 9.4 -> 9.2 us vs 12)
        n = max(1, min(tiles, target // reqs))
        return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=1)
    if L == 8 and reqs < 16 and _vjOKC_PLAIN8:
        # q_len 8, few requests: plain split-KV with one tile per CTA and the cooperative finalize (every CTA
        # normalizes a slice of the 128 rows) beats clusters since the inlined finalizes (H200 b1: 13.0 -> 10.2 us)
        n = max(1, min(tiles, target // reqs))
        return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=1, coop=1)   # (one copy since v101: b1 9.8 -> 9.6 us)
    if L == 8 and reqs >= 16 and _vjOKC_PLAIN8:
        # q_len 8, many requests: plain split-KV with about one CTA per SM (H200 since the inlined last-CTA
        # finalize: b16 19.0 -> 17.2 us vs clusters of 8, b32 22.0 -> 21.1 us vs two CTAs per SM); the cooperative
        # finalize helps at 8 splits per request (b16 16.2 -> 15.85 us), and at 4 (b32) since the parity barriers
        # (v102: 20.15 -> 19.55 us); b32: two CTAs per SM (8 splits) since v126 (19.4 -> 18.25 us)
        n = max(1, min(tiles, (target if reqs >= 24 else sms) // reqs))
        return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=1, coop=1)
    if reqs >= 24:
        # many requests: clusters no longer fit one CTA per SM (GPC sizes: 32 clusters of 4 put 16 CTAs two to
        # an SM, which then finish last); plain split-KV spreads evenly (H200: b32 q8 27.7 -> 23.5, q1 14.4 -> 13.1)
        n = max(1, min(tiles, target // reqs))
        return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=1)
    # sliding window: one cluster per (request, KV pair); keep the grid small enough that all clusters
    # are resident at once
    cs = 16
    limit = 2 * sms if L == 1 else sms
    if L == 8 and target == sms:
        limit = (sms * 15) // 16   # one CTA per SM: clusters of 8 fit 15 per 132 SMs (GPC sizes), so stay below
    while cs > 4 and reqs * cs > limit:
        cs //= 2
    ncl = 1
    while cs * ncl > tiles and ncl > 1:
        ncl -= 1
    while cs * ncl > tiles and cs > 4:
        cs //= 2
    if cs * ncl > tiles or cs < 4:
        n = max(1, min(tiles, target // reqs))
        return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=max(1, min(n, 4)))
    return dict(n_splits=cs * ncl, flat=0, cs=cs, ncl=ncl, nc=max(1, min(ncl, 4)))


_vj_CL = {}


def _vj_cluster_bufs(n_ctas, L, device):
    """sm_80 emulation buffers for the cluster path (unused on sm_90 beyond a pointer)."""
    key = str(device)
    need = n_ctas * (L * 16 * 64 + 1024)
    cur = _vj_CL.get(key)
    if cur is None or cur[0].numel() < need or cur[1].numel() < n_ctas:
        cur = (torch.zeros(max(need, 1 << 20), dtype=torch.float32, device=device),
               torch.zeros(max(n_ctas, 1 << 12), dtype=torch.int32, device=device))
        _vj_CL[key] = cur
    return cur


def _vj_launch(data, dbg=None, _mod=None, pdl=None, **override):
    cfg = data["config"]
    B, L = cfg["batch"], cfg["q_len"]
    hq, hkv, d, P = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"], cfg["page_size"]
    qkv = data["qkv"]
    device = qkv.device
    pairs = hkv // 2
    window = cfg["window"]
    page_table = data["page_table"]
    out = torch.empty((B, L, hq * d), dtype=torch.bfloat16, device=device)
    plan = _vj_plan(B, pairs, L, window, page_table.shape[1], P, device)
    tuned = _vj_TUNED.get((B, L, bool(window), pairs))
    if tuned and not override:
        override = tuned
    if override:
        plan = dict(plan, **override)
        if "cs" in override and override["cs"] > 1:
            plan["flat"] = 0
            if "ncl" not in override:
                plan["ncl"] = max(1, plan["n_splits"] // override["cs"])
            plan["n_splits"] = plan["cs"] * plan["ncl"]
            if "nc" not in override:
                plan["nc"] = max(1, min(plan["ncl"], 4))
        elif "n_splits" in override and "nc" not in override:
            plan["nc"] = 1 if plan["flat"] else max(1, min(plan["n_splits"], 4))
    n_splits, flat, cs, ncl, nc = plan["n_splits"], plan["flat"], plan["cs"], plan["ncl"], plan["nc"]
    # bit 0: TMA loads (compiled out by default); bit 1: cooperative finalize (all CTAs resident)
    # cooperative finalize: only for the long single-request grids (their last-CTA finalize reads and zeroes
    # tens of KB from one SM); the short sliding grids finalize faster in one CTA (measured on H200)
    if flat:   # grid-wide finalize after all segments (the kernel re-checks residency)
        coop = int(plan.get("coop", int(_vjOKC_FLATCOOP and L == 8 and
                                        n_splits * pairs <= 2 * _vj_num_sms(device))))
    else:
        coop = int(plan.get("coop", 0 if (cs > 1 or n_splits < 64) else
                            int(n_splits * B * pairs <= 2 * _vj_num_sms(device))))
    w0 = int(plan.get("w0", (_vjOKC_W0_L1 if L == 1 else _vjOKC_W0_L8) if (flat and (coop or L == 1)) else
                      (_vjOKC_W0_PR if (coop and not flat and B * pairs == 1) else 1024)))
    use_pdl = _vjOKC_PDL if pdl is None else bool(pdl)
    tma = int(plan.get("tma", 0)) | (coop << 1) | (min(max(w0, 0), 4095) << 2) | (int(use_pdl) << 16)
    if flat or cs <= 1:
        cs, ncl = 0, 1
    ws_acc, ws_l, ws_cnt = _vj_workspace(B * pairs * nc * L * 16, device)
    n_ctas = n_splits * (1 if flat else B) * pairs
    scratch, bar = _vj_cluster_bufs(n_ctas if cs > 1 else 1, L, device)
    scale_log2 = cfg["sm_scale"] * cfg["qk_scale_factor"] * _vjLOG2E
    (_mod or _vj_module()).run(qkv, data["seq_lens"], data["cache_loc"], data["k_cache"], data["v_cache"], page_table,
                  data["k_scale"], data["v_scale"], _vj_inv_freq(cfg["rope_theta"], device), out, ws_acc, ws_l,
                  ws_cnt, B, L, hq, hkv, P, window, 1 if cfg["rope_theta"] else 0, n_splits, flat, nc, scale_log2,
                  dbg, cs, ncl, scratch, bar, tma)
    return out


def _vj_supported(cfg):
    P = cfg["page_size"]
    return (cfg["head_dim"] == 64 and cfg["num_q_heads"] == 8 * cfg["num_kv_heads"] and cfg["num_kv_heads"] % 2 == 0
            and cfg["q_len"] in (1, 8) and cfg["batch"] <= 512 and P > 0 and (P & (P - 1)) == 0
            and cfg["batch"] * (cfg["num_kv_heads"] // 2) <= 4096)


def _vj_rms(x, eps=1e-5):
    x = x.float()
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)


def _vj_rope(x, pos, theta):
    d = x.shape[-1]
    inv_freq = 1.0 / (theta ** (torch.arange(0, d, 2, device=x.device).float() / d))
    ang = pos.float()[..., None] * inv_freq
    cos, sin = ang.cos().unsqueeze(-2), ang.sin().unsqueeze(-2)
    even, odd = x[..., 0::2], x[..., 1::2]
    return torch.stack([even * cos - odd * sin, even * sin + odd * cos], -1).flatten(-2)


def _vj_fallback(data):
    """Plain PyTorch path for shapes the CUDA kernel does not cover (other q_len / head layouts)."""
    cfg = data["config"]
    batch, length = cfg["batch"], cfg["q_len"]
    hq, hkv, d, page = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"], cfg["page_size"]
    q_in, k_in, v_in, gate = data["qkv"].split([hq * d, hkv * d, hkv * d, hq * d], -1)
    pos = data["positions"].view(batch, length)
    q = _vj_rms(q_in.reshape(batch, length, hq, d)) * cfg["qk_scale_factor"]
    k = _vj_rms(k_in.reshape(batch, length, hkv, d))
    if cfg["rope_theta"]:
        q, k = _vj_rope(q, pos, cfg["rope_theta"]), _vj_rope(k, pos, cfg["rope_theta"])
    q = q.to(torch.bfloat16)
    table = data["page_table"].long()
    slots = data["cache_loc"].view(batch, length)
    k_cache = data["k_cache"].view(-1, hkv, d)
    v_cache = data["v_cache"].view(-1, hkv, d)
    k_scale, v_scale = data["k_scale"], data["v_scale"]
    k_cache[slots] = (k / k_scale).to(torch.float8_e4m3fn)
    v_cache[slots] = (v_in.reshape(batch, length, hkv, d).float() / v_scale).to(torch.float8_e4m3fn)
    t = torch.arange(table.shape[1] * page, device=q.device)
    out = torch.empty((batch, length, hq, d), dtype=torch.bfloat16, device=q.device)
    for b in range(batch):
        rows = table[b].clamp(min=0)[t // page] * page + t % page
        keys = k_cache[rows].float() * k_scale
        vals = v_cache[rows].float() * v_scale
        visible = t[None, :] <= pos[b][:, None]
        if cfg["window"]:
            visible &= t[None, :] > pos[b][:, None] - cfg["window"]
        att = torch.einsum("lkgd,skd->lkgs", q[b].view(length, hkv, hq // hkv, d).float(), keys) * cfg["sm_scale"]
        att = att.masked_fill(~visible[:, None, None, :], float("-inf")).softmax(-1)
        out[b] = torch.einsum("lkgs,skd->lkgd", att, vals).reshape(length, hq, d)
    out = _vj_rms(out) * torch.sigmoid(gate.float()).view(batch, length, hq, d)
    return out.reshape(batch, length, hq * d).to(torch.bfloat16)


def _vj_fits(data):
    """Sizes the CUDA path's 32-bit indexing covers (caches of any size are fine: 64-bit offsets past 4 GB)."""
    cfg = data["config"]
    out_elems = cfg["batch"] * cfg["q_len"] * cfg["num_q_heads"] * cfg["head_dim"]
    return (data["qkv"].numel() < (1 << 31) and data["page_table"].numel() < (1 << 31) and out_elems < (1 << 31))



_VJ_CASES = {(1, 16, False), (1, 32, False), (1, 32, True), (8, 1, False)}   # claude6-stack-bf16: v32f to the XP 432 route (f8e FP8 PV) instead of VJ   # (q_len, batch, sliding); c5-stack-attn v29: + v1f, v32f (vjeux c4; FP8 P in PV = FA3's FP8 path, the stock reference)
_vj_parent = kernel_fn
def kernel_fn(data):
    c = data['config']
    if ((c['q_len'], c['batch'], bool(c['window'])) in _VJ_CASES and c['page_size'] == 1
            and c['num_q_heads'] == 16 and c['num_kv_heads'] == 2
            and _vj_supported(c) and _vj_fits(data)):
        return _vj_launch(data)
    return _vj_parent(data)

if torch.cuda.is_available(): _PAR_BUILDS.append(_vj_module)



# ==== opus-attn-t1 dlw (decode AND verify sliding; one cluster per request x 1 (decode) / 2 (verify) query tokens): decode sliding B<=4 in ONE launch, one 16-CTA cluster per request (128 keys x both kv heads
# per CTA, K/V straight into mma fragments, smem CTA reduce, st.async + mbarrier push to the owner rank of each q head,
# fixed-order FP32 sum, new token folded in by the owner). Source: opus_t1/dlw_dev.cu, built by opus_t1/make_dlw.py.
_D1M_SRC = ''.join((
    r"""#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
// opus-attn-t1 dlw (dlz + full 128-B row gathers through a per-warp-pair smem tile, early cluster wait): decode AND verify sliding (L = 1 / 8), one 16-CTA cluster per (request, T query tokens), T = 1 / 2: decode sliding (L=1, window 2048, B<=4) in ONE launch, one 16-CTA cluster per request.
// CTA r = keys [128 r, 128 r + 128) of the window, both kv heads, 8 compute warps (kv head hh = w >> 2, 32-key slice
// ks = w & 3) + 1 owner warp. Short post-arrival chain:
//  - K is loaded straight into mma A-fragments (no smem): the head dim is permuted so thread (g, c) needs physical
//    bytes [16c, 16c + 16) of a 64-B key row (one LDG.128); q is permuted the same way (dot product unchanged).
//  - V is loaded straight into PV A-fragments: physical dims 8g..8g+7 of key rows {2c, 2c+1, 2c+8, 2c+9} (LDG.64);
//    the output dim permutation makes thread (g, c) own dims 8g..8g+7 of heads 2c, 2c+1.
//  - partials at the fixed logit reference 2^-56 (LSE_REF, as the base): plain FP32 sums across warps and CTAs.
//  - CTA reduce in smem (one named barrier), then st.async + mbarrier complete_tx push of q head H's partial to
//    rank H; rank H's owner warp sums ranks 0..15 in fixed order, adds the new token (computed while the tiles run),
//    rmsnorm * sigmoid(gate) -> bf16. No workspace, no second node.
#ifndef LSE_REF
#define LSE_REF 56.0f
#endif
#include <cuda_fp16.h>
#define DEVI __device__ __forceinline__

struct B1Params {
  const unsigned short* qkv;   // bf16 bits [B, (2*hq + 2*hkv) * 64]
  unsigned char* kc;           // e4m3 [rows, hkv * 64]
  unsigned char* vc;
  const int* pt;               // [B, pt_stride]
  const int* seq;              // [B]
  const long long* loc;        // [B]
  const float* ksc;
  const float* vsc;
  const float* cos_t;          // [tmax, 32]
  const float* sin_t;
  unsigned short* out;         // bf16 [B, hq * 64]
  int pt_stride, hq, hkv, page_shift, window, tmax;
  float scale_log2;
  unsigned long long* ts;      // lab only: per-CTA clock stamps [cta][16] (nullptr in submissions)
  int dbg;
  int L;                       // query tokens per request (1 decode, 8 verify)
};

namespace d1y {
constexpr int CL = 16, NW = 8, NTH = (NW + 1) * 32, RS = 68;   // RS: padded row stride (floats) of the reduce buffer

DEVI unsigned smem_u32(const void* p) { return (unsigned)__cvta_generic_to_shared(p); }
""",
    _DE0,
    r"""DEVI void mma_e4m3(float* d, unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
DEVI void mma_f16(float* d, unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
DEVI unsigned prmt2(unsigned a, unsigned b, unsigned sel) {
  unsigned r;
  asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
  return r;
}
DEVI unsigned movm_trans(unsigned a) {
  unsigned r;
  asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;\n" : "=r"(r) : "r"(a));
  return r;
}
DEVI unsigned mapa(unsigned addr, unsigned rank) {
  unsigned r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(r) : "r"(addr), "r"(rank));
  return r;
}
DEVI unsigned crank() { unsigned r; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r)); return r; }
DEVI void mbar_init(unsigned a, unsigned n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(a), "r"(n) : "memory"); }
DEVI void mbar_expect_arrive(unsigned a, unsigned bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(a), "r"(bytes) : "memory"); }
DEVI void mbar_wait0(unsigned a) {
  asm volatile("{\n .reg .pred q;\n W%=: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 q, [%0], 0;\n @!q bra W%=;\n}"
               :: "r"(a) : "memory"); }
DEVI void st_async4(unsigned ra, float4 v, unsigned rm) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
               :: "r"(ra), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(rm) : "memory"); }
DEVI void st_async1(unsigned ra, float v, unsigned rm) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.f32 [%0], %1, [%2];" :: "r"(ra), "f"(v), "r"(rm) : "memory"); }
DEVI void bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
DEVI float e4m3_round(float x) {   // x -> e4m3 (rn, satfinite) -> f32
  unsigned short b = f2_to_e4m3x2(x, 0.f);
  unsigned h = e4m3x2_to_f16x2(b);
  return __half2float(__ushort_as_half((unsigned short)(h & 0xffffu)));
}
DEVI float wsum(float v) {
#pragma unroll
  for (int sh = 16; sh; sh >>= 1) v += __shfl_xor_sync(0xffffffffu, v, sh);
  return v;
}
DEVI uint4 ldg16(const void* p) { return __ldg((const uint4*)p); }
""",
    _DE1,
    r"""DEVI float fast_rcp(float x) { float r; asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }
DEVI uint2 ldg8(const void* p) { return __ldg((const uint2*)p); }
}  // namespace d1y



#ifdef DLW_STAMP
#define TSC(k) do { if (p.ts && (threadIdx.x == 0 || threadIdx.x == 256)) { unsigned long long _t; \
  asm volatile("mov.u64 %0, %%clock64;" : "=l"(_t) :: "memory"); \
  p.ts[((size_t)blockIdx.y * gridDim.x + blockIdx.x) * 16 + (k)] = _t; } } while (0)
#define TSG(k) do { if (p.ts && (threadIdx.x == 0 || threadIdx.x == 256)) { unsigned long long _t; \
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(_t) :: "memory"); \
  p.ts[((size_t)blockIdx.y * gridDim.x + blockIdx.x) * 16 + (k)] = _t; } } while (0)
#else
#define TSC(k) do {} while (0)
#define TSG(k) do {} while (0)
#endif

namespace d1y {
constexpr int KROWS = 192, VROWS = 144;   // pair tile row strides: K (LDS.128 conflict-free), V (ldmatrix conflict-free)
constexpr int PAIRB = 32 * (KROWS + VROWS);
template <int T> struct Lay {
  static constexpr int VT = 0, RED = 4 * PAIRB;                       // bytes
  static constexpr int REDL = RED + T * 4 * 16 * RS * 4;
  static constexpr int RECV = REDL + T * 64 * 4;
  static constexpr int RECVL = RECV + T * CL * 64 * 4;
  static constexpr int NT = RECVL + T * CL * 4;
  static constexpr int MBAR = (NT + T * 8 * 64 * 4 + 7) / 8 * 8;
  static constexpr int BYTES = MBAR + 8;
};
}  // namespace d1y

// page size 1 + TP8 geometry only (the route checks it). grid (16, B * L / T), cluster 16.
template <int T, int LC = (T == 1 ? 1 : 8)>
__global__ void __launch_bounds__(d1y::NTH, 1) dlw_kernel(B1Params p) {
  using namespace d1y;
  using LY = Lay<T>;
  extern __shared__ __align__(16) unsigned char sm[];
  unsigned char* vt = sm + LY::VT;
  float* red = (float*)(sm + LY::RED);      // [t][ks][q head][RS]
  float* redl = (float*)(sm + LY::REDL);    // [t][ks][q head]
  float* recv = (float*)(sm + LY::RECV);    // [t][rank][64]
  float* recvl = (float*)(sm + LY::RECVL);  // [t][rank]
  float* nt = (float*)(sm + LY::NT);        // [t][new token][64]
  constexpr unsigned PUSH_BYTES = T * CL * (64 * 4 + 4);
  constexpr int ROW_W = 128, QKV_W = (2 * 16 + 2 * 2) * 64;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int L = LC, NC = L / T, b = blockIdx.y / NC, j0 = (blockIdx.y - b * NC) * T;   // request b, tokens j0..j0+T-1
  const int rank = (int)crank();
  const unsigned mb = smem_u32(sm + LY::MBAR);
  TSC(0); if (tid == 0) TSG(9);
  const int seqg = p.pt_stride - L;                  // guessed seq = capacity - L (base attn-183), page 1
  if (warp == NW) {
    // ---------------- owner warp: new tokens + final combine of q head `rank` for tokens j0..j0+T-1
    if (lane == 0) {
      mbar_init(mb, 1);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      mbar_expect_arrive(mb, PUSH_BYTES);
    }
    __syncwarp();
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    const int qh = rank, h = rank >> 3;
    const int seq = __ldg(p.seq + b);
    const float ksc = __ldg(p.ksc), vsc = __ldg(p.vsc);
    const int ti = lane >> 2, c = lane & 3;          // lane = (new token ti, dims 16c..16c+15)
    const bool tv = ti < L;
    const int tr = b * L + (tv ? ti : 0);
    const unsigned short* krow = p.qkv + (size_t)tr * QKV_W + 16 * 64 + h * 64 + 16 * c;
    const unsigned short* vrow = p.qkv + (size_t)tr * QKV_W + 18 * 64 + h * 64 + 16 * c;
    uint4 kq0 = ldg16(krow), kq1 = ldg16(krow + 8), vq0 = ldg16(vrow), vq1 = ldg16(vrow + 8);
    uint4 qq[T][2]; unsigned gw2[T];
#pragma unroll
    for (int t = 0; t < T; t++) {
      const unsigned short* qrow = p.qkv + (size_t)(b * L + j0 + t) * QKV_W + qh * 64 + 16 * c;
      qq[t][0] = ldg16(qrow); qq[t][1] = ldg16(qrow + 8);
      gw2[t] = __ldg((const unsigned*)(p.qkv + (size_t)(b * L + j0 + t) * QKV_W + 20 * 64 + qh * 64 + 2 * lane));
    }
    long long nloc = 0;
    const bool wr = (j0 + T == L) && ((qh & 7) == 0) && tv;
    if (wr) nloc = __ldg(p.loc + tr);
    float4 ck[2], sk[2], cq[T][2], sq[T][2];
    {
      const float4* cp_ = (const float4*)(p.cos_t + (size_t)min(seqg + ti, p.tmax - 1) * 32 + 8 * c);
      const float4* sp_ = (const float4*)(p.sin_t + (size_t)min(seqg + ti, p.tmax - 1) * 32 + 8 * c);
      ck[0] = __ldg(cp_); ck[1] = __ldg(cp_ + 1); sk[0] = __ldg(sp_); sk[1] = __ldg(sp_ + 1);
#pragma unroll
      for (int t = 0; t < T; t++) {
        const float4* cq_ = (const float4*)(p.cos_t + (size_t)min(seqg + j0 + t, p.tmax - 1) * 32 + 8 * c);
        const float4* sq_ = (const float4*)(p.sin_t + (size_t)min(seqg + j0 + t, p.tmax - 1) * 32 + 8 * c);
        cq[t][0] = __ldg(cq_); cq[t][1] = __ldg(cq_ + 1); sq[t][0] = __ldg(sq_); sq[t][1] = __ldg(sq_ + 1);
      }
    }
    if (seq != seqg) {   // the guess missed: the real positions' rope rows
      const float4* cp_ = (const float4*)(p.cos_t + (size_t)min(seq + ti, p.tmax - 1) * 32 + 8 * c);
      const float4* sp_ = (const float4*)(p.sin_t + (size_t)min(seq + ti, p.tmax - 1) * 32 + 8 * c);
      ck[0] = __ldg(cp_); ck[1] = __ldg(cp_ + 1); sk[0] = __ldg(sp_); sk[1] = __ldg(sp_ + 1);
#pragma unroll
      for (int t = 0; t < T; t++) {
        const float4* cq_ = (const float4*)(p.cos_t + (size_t)min(seq + j0 + t, p.tmax - 1) * 32 + 8 * c);
        const float4* sq_ = (const float4*)(p.sin_t + (size_t)min(seq + j0 + t, p.tmax - 1) * 32 + 8 * c);
        cq[t][0] = __ldg(cq_); cq[t][1] = __ldg(cq_ + 1); sq[t][0] = __ldg(sq_); sq[t][1] = __ldg(sq_ + 1);
      }
    }
    float sg[T][2];
#pragma unroll
    for (int t = 0; t < T; t++) {
      const float gt0 = __uint_as_float(gw2[t] << 16), gt1 = __uint_as_float(gw2[t] & 0xffff0000u);
      sg[t][0] = 1.f / (1.f + __expf(-gt0)); sg[t][1] = 1.f / (1.f + __expf(-gt1));
    }
    // new key / value of token ti: rmsnorm + rope + e4m3 (as stored), dequantized for the scores
    float kd[16], vd[16];
    {
      float kx[16], vx[16];
      const unsigned wk[8] = {kq0.x, kq0.y, kq0.z, kq0.w, kq1.x, kq1.y, kq1.z, kq1.w};
      const unsigned wv[8] = {vq0.x, vq0.y, vq0.z, vq0.w, vq1.x, vq1.y, vq1.z, vq1.w};
#pragma unroll
      for (int z = 0; z < 8; z++) {
        kx[2 * z] = __uint_as_float(wk[z] << 16); kx[2 * z + 1] = __uint_as_float(wk[z] & 0xffff0000u);
        vx[2 * z] = __uint_as_float(wv[z] << 16); vx[2 * z + 1] = __uint_as_float(wv[z] & 0xffff0000u);
      }
      float ssk = 0.f;
#pragma unroll
      for (int z = 0; z < 16; z++) ssk += kx[z] * kx[z];
      ssk += __shfl_xor_sync(0xffffffffu, ssk, 1);
      ssk += __shfl_xor_sync(0xffffffffu, ssk, 2);
      const float rnk = rsqrtf(ssk * (1.f / 64) + 1e-5f);
      const float ckv[8] = {ck[0].x, ck[0].y, ck[0].z, ck[0].w, ck[1].x, ck[1].y, ck[1].z, ck[1].w};
      const float skv[8] = {sk[0].x, sk[0].y, sk[0].z, sk[0].w, sk[1].x, sk[1].y, sk[1].z, sk[1].w};
      const float iks = 1.f / ksc, ivs = 1.f / vsc;
      unsigned k8w[4], v8w[4];
#pragma unroll
      for (int z = 0; z < 8; z++) {
        const float a = kx[2 * z] * rnk, bb = kx[2 * z + 1] * rnk;
        const unsigned short k2 = f2_to_e4m3x2((a * ckv[z] - bb * skv[z]) * iks, (a * skv[z] + bb * ckv[z]) * iks);
        const unsigned short v2 = f2_to_e4m3x2(vx[2 * z] * ivs, vx[2 * z + 1] * ivs);
        if (z & 1) { k8w[z >> 1] |= (unsigned)k2 << 16; v8w[z >> 1] |= (unsigned)v2 << 16; }
        else { k8w[z >> 1] = k2; v8w[z >> 1] = v2; }
        const unsigned kf = e4m3x2_to_f16x2(k2), vf = e4m3x2_to_f16x2(v2);
        kd[2 * z] = __half2float(__ushort_as_half((unsigned short)(kf & 0xffffu)));
        kd[2 * z + 1] = __half2float(__ushort_as_half((unsigned short)(kf >> 16)));
        vd[2 * z] = __half2float(__ushort_as_half((unsigned short)(vf & 0xffffu)));
        vd[2 * z + 1] = __half2float(__ushort_as_half((unsigned short)(vf >> 16)));
      }
      if (wr) {
        *(uint4*)(p.kc + nloc * ROW_W + h * 64 + 16 * c) = make_uint4(k8w[0], k8w[1], k8w[2], k8w[3]);
        *(uint4*)(p.vc + nloc * ROW_W + h * 64 + 16 * c) = make_uint4(v8w[0], v8w[1], v8w[2], v8w[3]);
      }
    }
    float wl[T];
#pragma unroll
    for (int t = 0; t < T; t++) {
      float qx[16];
      const unsigned wq[8] = {qq[t][0].x, qq[t][0].y, qq[t][0].z, qq[t][0].w, qq[t][1].x, qq[t][1].y, qq[t][1].z, qq[t][1].w};
#pragma unroll
      for (int z = 0; z < 8; z++) { qx[2 * z] = __uint_as_float(wq[z] << 16); qx[2 * z + 1] = __uint_as_float(wq[z] & 0xffff0000u); }
      float ssq = 0.f;
#pragma unroll
      for (int z = 0; z < 16; z++) ssq += qx[z] * qx[z];
      ssq += __shfl_xor_sync(0xffffffffu, ssq, 1);
      ssq += __shfl_xor_sync(0xffffffffu, ssq, 2);
      const float rnq = rsqrtf(ssq * (1.f / 64) + 1e-5f);
      const float cqv[8] = {cq[t][0].x, cq[t][0].y, cq[t][0].z, cq[t][0].w, cq[t][1].x, cq[t][1].y, cq[t][1].z, cq[t][1].w};
      const float sqv[8] = {sq[t][0].x, sq[t][0].y, sq[t][0].z, sq[t][0].w, sq[t][1].x, sq[t][1].y, sq[t][1].z, sq[t][1].w};
      float dot = 0.f;
#pragma unroll
      for (int z = 0; z < 8; z++) {
        const float qa = e4m3_round((qx[2 * z] * rnq) * cqv[z] - (qx[2 * z + 1] * rnq) * sqv[z]);
        const float qb2 = e4m3_round((qx[2 * z + 1] * rnq) * cqv[z] + (qx[2 * z] * rnq) * sqv[z]);
        dot += qa * kd[2 * z] + qb2 * kd[2 * z + 1];
      }
      dot += __shfl_xor_sync(0xffffffffu, dot, 1);
      dot += __shfl_xor_sync(0xffffffffu, dot, 2);
      // new token ti's weight for query token j0 + t at the 2^-56 reference (causal: ti <= j0 + t)
      const float w = (tv && ti <= j0 + t) ? fast_exp2(dot * ksc * p.scale_log2 - LSE_REF) : 0.f;
      const float wv = w * vsc;
#pragma unroll
      for (int q4 = 0; q4 < 4; q4++)
        *(float4*)(nt + (t * 8 + ti) * 64 + 16 * c + 4 * q4) =
            make_float4(vd[4 * q4] * wv, vd[4 * q4 + 1] * wv, vd[4 * q4 + 2] * wv, vd[4 * q4 + 3] * wv);
      float x = w;   // the 4 lanes of a token hold the same w: sum over tokens
      x += __shfl_xor_sync(0xffffffffu, x, 4);
      x += __shfl_xor_sync(0xffffffffu, x, 8);
      x += __shfl_xor_sync(0xffffffffu, x, 16);
      wl[t] = x;
    }
    __syncwarp();
    float an[T][2];
#pragma unroll
    for (int t = 0; t < T; t++) {
      an[t][0] = an[t][1] = 0.f;
#pragma unroll
      for (int u = 0; u < 8; u++)
        if (u < L) { const float2 v = *(const float2*)(nt + (t * 8 + u) * 64 + 2 * lane); an[t][0] += v.x; an[t][1] += v.y; }
    }
    TSC(12);
    mbar_wait0(mb);
    TSC(13);
#pragma unroll
    for (int t = 0; t < T; t++) {
      float o0 = an[t][0], o1 = an[t][1], ls = wl[t];
#pragma unroll
      for (int r = 0; r < CL; r++) {
        const float2 v = *(const float2*)(recv + (t * CL + r) * 64 + 2 * lane);
        o0 += v.x; o1 += v.y; ls += recvl[t * CL + r];
      }
      const float inv = fast_rcp(ls);
      float a0 = o0 * inv, a1 = o1 * inv;
      const float rr = rsqrtf(wsum(a0 * a0 + a1 * a1) * (1.f / 64) + 1e-5f);
      *(unsigned*)(p.out + ((size_t)(b * L + j0 + t) * 16 + qh) * 64 + 2 * lane) =
          f2_to_bf16x2(a0 * rr * sg[t][0], a1 * rr * sg[t][1]);
    }
    TSC(14); TSG(10);
    return;
  }
  // ---------------- compute warps: warp (hh, ks) = kv head hh, key slots [128 rank + 32 ks, +32)
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  const int hh = warp >> 2, ks = warp & 3, g = lane >> 2, c = lane & 3;
  const int kb = rank * 128 + ks * 32;
  const int log_ = max(0, seqg + j0 - p.window + 1);   // slot 0 = first window key of token j0 (guessed seq)
  const int* ptb = p.pt + (size_t)b * p.pt_stride;
  // full-row gathers: warp (hh, ks) loads rows 16 hh + (lane >> 3) + 4 i (i < 4) of the pair's 32 keys, 16-B chunk lane & 7
  const int ch = lane & 7, r0 = 16 * hh + (lane >> 3);
  int pg[4];
#pragma unroll
  for (int i = 0; i < 4; i++) {
    const int pos = log_ + kb + r0 + 4 * i;
    pg[i] = pos < seqg ? max(0, __ldg(ptb + pos)) : 0;
  }
  uint4 qr[T][2];
  float4 cs[T][2], sn[T][2];
#pragma unroll
  for (int t = 0; t < T; t++) {
    const unsigned short* qp = p.qkv + (size_t)(b * L + j0 + t) * QKV_W + (hh * 8 + g) * 64 + 16 * c;
#ifdef DLW_STAMP
    if (p.dbg & 4) { qr[t][0] = qr[t][1] = make_uint4(0x3f803f80u, 0x3f803f80u, 0x3f803f80u, 0x3f803f80u); } else
#endif
    { qr[t][0] = ldg16(qp); qr[t][1] = ldg16(qp + 8); }
    const float* crp = p.cos_t + (size_t)min(seqg + j0 + t, p.tmax - 1) * 32 + 8 * c;
    const float* srp = p.sin_t + (size_t)min(seqg + j0 + t, p.tmax - 1) * 32 + 8 * c;
#ifdef DLW_STAMP
    if (p.dbg & 2) { cs[t][0] = cs[t][1] = make_float4(0.6f, 0.6f, 0.6f, 0.6f); sn[t][0] = sn[t][1] = make_float4(0.8f, 0.8f, 0.8f, 0.8f); } else
#endif
    { cs[t][0] = __ldg((const float4*)crp); cs[t][1] = __ldg((const float4*)(crp + 4));
      sn[t][0] = __ldg((const float4*)srp); sn[t][1] = __ldg((const float4*)(srp + 4)); }
  }
  const int seq = __ldg(p.seq + b);
  const float ksc = __ldg(p.ksc), vsc = __ldg(p.vsc);
  const unsigned char* kbase = p.kc + 16 * ch;
  const unsigned char* vbase = p.vc + 16 * ch;
  uint4 kr[4], vr[4];
#pragma unroll
  for (int i = 0; i < 4; i++) {
    const unsigned off = (unsigned)pg[i] * ROW_W;
    kr[i] = ldg16(kbase + off);
    vr[i] = ldg16(vbase + off);
  }
  TSC(1);
  const int lo0 = max(0, seq + j0 - p.window + 1);
  if (seq != seqg) {   // the guess missed: reload the real window
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const int pos = lo0 + kb + r0 + 4 * i;
      const int pgr = pos < seq ? max(0, __ldg(ptb + pos)) : 0;
      const unsigned off = (unsigned)pgr * ROW_W;
      kr[i] = ldg16(kbase + off);
      vr[i] = ldg16(vbase + off);
    }
#pragma unroll
    for (int t = 0; t < T; t++) {
      const float* crp = p.cos_t + (size_t)min(seq + j0 + t, p.tmax - 1) * 32 + 8 * c;
      const float* srp = p.sin_t + (size_t)min(seq + j0 + t, p.tmax - 1) * 32 + 8 * c;
      cs[t][0] = __ldg((const float4*)crp); cs[t][1] = __ldg((const float4*)(crp + 4));
      sn[t][0] = __ldg((const float4*)srp); sn[t][1] = __ldg((const float4*)(srp + 4));
    }
  }
  // query math while the rows fly: rmsnorm over 64 dims (4 lanes c), rope, e4m3; physical dims 16c..16c+15
  unsigned qb[T][4];
#pragma unroll
  for (int t = 0; t < T; t++) {
    float x[16];
    const unsigned w[8] = {qr[t][0].x, qr[t][0].y, qr[t][0].z, qr[t][0].w, qr[t][1].x, qr[t][1].y, qr[t][1].z, qr[t][1].w};
#pragma unroll
    for (int z = 0; z < 8; z++) { x[2 * z] = __uint_as_float(w[z] << 16); x[2 * z + 1] = __uint_as_float(w[z] & 0xffff0000u); }
    float ss = 0.f;
#pragma unroll
    for (int z = 0; z < 16; z++) ss += x[z] * x[z];
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    const float rn = rsqrtf(ss * (1.f / 64) + 1e-5f);
    const float co[8] = {cs[t][0].x, cs[t][0].y, cs[t][0].z, cs[t][0].w, cs[t][1].x, cs[t][1].y, cs[t][1].z, cs[t][1].w};
    const float si[8] = {sn[t][0].x, sn[t][0].y, sn[t][0].z, sn[t][0].w, sn[t][1].x, sn[t][1].y, sn[t][1].z, sn[t][1].w};
#pragma unroll
    for (int jq = 0; jq < 4; jq++) {
      const int z0 = 2 * jq, z1 = 2 * jq + 1;
      const float a0 = x[2 * z0] * rn, b0 = x[2 * z0 + 1] * rn, a1 = x[2 * z1] * rn, b1 = x[2 * z1 + 1] * rn;
      const unsigned lo16 = f2_to_e4m3x2(a0 * co[z0] - b0 * si[z0], a0 * si[z0] + b0 * co[z0]);
      const unsigned hi16 = f2_to_e4m3x2(a1 * co[z1] - b1 * si[z1], a1 * si[z1] + b1 * co[z1]);
      qb[t][jq] = lo16 | (hi16 << 16);
    }
  }
  TSC(2);
  unsigned char* ktp = vt + ks * PAIRB;            // this pair's K tile [32 keys][KROWS]
  unsigned char* vtw = ktp + 32 * KROWS;            // and V tile [32 keys][VROWS]
#pragma unroll
  for (int i = 0; i < 4; i++) {
    *(uint4*)(ktp + (r0 + 4 * i) * KROWS + 16 * ch) = kr[i];
    *(uint4*)(vtw + (r0 + 4 * i) * VROWS + 16 * ch) = vr[i];
  }
  bar_sync(2 + ks, 64);
  uint4 kf[4];   // K fragments: rows 16 mt + g (+8), physical bytes hh*64 + 16c .. +16
#pragma unroll
  for (int i = 0; i < 4; i++) kf[i] = *(const uint4*)(ktp + (g + 8 * i) * KROWS + hh * 64 + 16 * c);
  TSC(11);
  // ---- QK^T (swap-AB: rows = keys, cols = 8 q heads of kv head hh), per query token
  float s[T][2][4];
#pragma unroll
  for (int t = 0; t < T; t++)
#pragma unroll
    for (int mt = 0; mt < 2; mt++) {
      float s0[4] = {0.f, 0.f, 0.f, 0.f}, s1[4] = {0.f, 0.f, 0.f, 0.f};
      const uint4 ka = kf[2 * mt], kb8 = kf[2 * mt + 1];
      mma_e4m3(s0, ka.x, kb8.x, ka.y, kb8.y, qb[t][0], qb[t][1]);
      mma_e4m3(s1, ka.z, kb8.z, ka.w, kb8.w, qb[t][2], qb[t][3]);
#pragma unroll
      for (int z = 0; z < 4; z++) s[t][mt][z] = s0[z] + s1[z];
    }
  asm volatile("barrier.cluster.wait.aligned;" ::: "memory");   // all CTAs arrived at entry: off the critical path
  TSC(3);
  unsigned va[2][2][8];
  {
    const int vmat = lane >> 3, vrr = lane & 7;
#pragma unroll
    for (int mt = 0; mt < 2; mt++) {
      const int vkey = mt * 16 + (vmat >> 1) * 8 + vrr;
#pragma unroll
      for (int jj = 0; jj < 2; jj++) {
        unsigned rv[4];
        ldsm_x4_trans(rv, smem_u32(vtw + vkey * VROWS + hh * 64 + jj * 32 + (vmat & 1) * 16));
#pragma unroll
        for (int z = 0; z < 4; z++) {
          va[mt][jj][z] = e4m3x2_to_f16x2((unsigned short)prmt(rv[z], 0x0020u));
          va[mt][jj][4 + z] = e4m3x2_to_f16x2((unsigned short)prmt(rv[z], 0x0031u));
        }
      }
    }
  }
  const float sl2 = p.scale_log2 * ksc;
  float m[T][2], l[T][2];
  unsigned pb[T][2][2];
#pragma unroll
  for (int t = 0; t < T; t++) {
    const int lot = max(0, seq + j0 + t - p.window + 1);   // token j0 + t sees cached keys [lot, seq)
#pragma unroll
    for (int mt = 0; mt < 2; mt++) {
      const int k0 = lo0 + kb + 16 * mt + g;
      const bool v0 = k0 < seq && k0 >= lot, v8 = k0 + 8 < seq && k0 + 8 >= lot;
      s[t][mt][0] = v0 ? s[t][mt][0] * sl2 : -INFINITY; s[t][mt][1] = v0 ? s[t][mt][1] * sl2 : -INFINITY;
      s[t][mt][2] = v8 ? s[t][mt][2] * sl2 : -INFINITY; s[t][mt][3] = v8 ? s[t][mt][3] * sl2 : -INFINITY;
    }
    float m0 = fmaxf(fmaxf(s[t][0][0], s[t][0][2]), fmaxf(s[t][1][0], s[t][1][2]));
    float m1 = fmaxf(fmaxf(s[t][0][1], s[t][0][3]), fmaxf(s[t][1][1], s[t][1][3]));
    m[t][0] = fmaxf(m0, -1e30f); m[t][1] = fmaxf(m1, -1e30f);
  }
#pragma unroll
  for (int sh = 4; sh < 32; sh *= 2)
#pragma unroll
    for (int t = 0; t < T; t++) {
      m[t][0] = fmaxf(m[t][0], __shfl_xor_sync(0xffffffffu, m[t][0], sh));
      m[t][1] = fmaxf(m[t][1], __shfl_xor_sync(0xffffffffu, m[t][1], sh));
    }
#pragma unroll
  for (int t = 0; t < T; t++) {
    l[t][0] = l[t][1] = 0.f;
#pragma unroll
    for (int mt = 0; mt < 2; mt++) {
      const float e0 = fast_exp2(s[t][mt][0] - m[t][0]), e1 = fast_exp2(s[t][mt][1] - m[t][1]);
      const float e2 = fast_exp2(s[t][mt][2] - m[t][0]), e3 = fast_exp2(s[t][mt][3] - m[t][1]);
      l[t][0] += e0 + e2; l[t][1] += e1 + e3;
      pb[t][mt][0] = movm_trans(f2_to_f16x2(e0, e1));
      pb[t][mt][1] = movm_trans(f2_to_f16x2(e2, e3));
    }
  }
  TSC(4);
  float o[T][4][4];
#pragma unroll
  for (int t = 0; t < T; t++)
#pragma unroll
    for (int q4 = 0; q4 < 4; q4++) { o[t][q4][0] = o[t][q4][1] = o[t][q4][2] = o[t][q4][3] = 0.f; }
#pragma unroll
  for (int t = 0; t < T; t++)
#pragma unroll
    for (int mt = 0; mt < 2; mt++)
#pragma unroll
      for (int jj = 0; jj < 2; jj++) {
        const unsigned* a = va[mt][jj];
        mma_f16(o[t][2 * jj], a[0], a[1], a[2], a[3], pb[t][mt][0], pb[t][mt][1]);
        mma_f16(o[t][2 * jj + 1], a[4], a[5], a[6], a[7], pb[t][mt][0], pb[t][mt][1]);
      }
  TSC(5);
#pragma unroll
  for (int sh = 4; sh < 32; sh *= 2)
#pragma unroll
    for (int t = 0; t < T; t++) {
      l[t][0] += __shfl_xor_sync(0xffffffffu, l[t][0], sh);
      l[t][1] += __shfl_xor_sync(0xffffffffu, l[t][1], sh);
    }
#pragma unroll
  for (int t = 0; t < T; t++) {
    const float f0 = fast_exp2(m[t][0] - LSE_REF), f1 = fast_exp2(m[t][1] - LSE_REF);
    const float fv0 = f0 * vsc, fv1 = f1 * vsc;
    float* r0 = red + ((t * 4 + ks) * 16 + hh * 8 + 2 * c) * RS;
    float* r1 = r0 + RS;
#pragma unroll
    for (int jj = 0; jj < 2; jj++) {
      const int dlo = 32 * jj + 2 * g;
      *(float2*)(r0 + dlo) = make_float2(o[t][2 * jj][0] * fv0, o[t][2 * jj + 1][0] * fv0);
      *(float2*)(r0 + dlo + 16) = make_float2(o[t][2 * jj][2] * fv0, o[t][2 * jj + 1][2] * fv0);
      *(float2*)(r1 + dlo) = make_float2(o[t][2 * jj][1] * fv1, o[t][2 * jj + 1][1] * fv1);
      *(float2*)(r1 + dlo + 16) = make_float2(o[t][2 * jj][3] * fv1, o[t][2 * jj + 1][3] * fv1);
    }
    if (g == 0) {
      redl[(t * 4 + ks) * 16 + hh * 8 + 2 * c] = l[t][0] * f0;
      redl[(t * 4 + ks) * 16 + hh * 8 + 2 * c + 1] = l[t][1] * f1;
    }
  }
  TSC(6);
  bar_sync(1, NW * 32);
  TSC(7);
  {
    const int H = tid >> 4, d4 = (tid & 15) * 4;   // q head H -> rank H
    float4 sum[T];
#pragma unroll
    for (int t = 0; t < T; t++) {
      sum[t] = *(const float4*)(red + ((t * 4) * 16 + H) * RS + d4);
#pragma unroll
      for (int k = 1; k < 4; k++) {
        const float4 v = *(const float4*)(red + ((t * 4 + k) * 16 + H) * RS + d4);
        sum[t].x += v.x; sum[t].y += v.y; sum[t].z += v.z; sum[t].w += v.w;
      }
    }
#ifdef DLW_STAMP
    if (p.dbg & 1) { if (sum[0].x == 1.2345f) p.out[0] = 0; return; }
#endif
    const unsigned rm = mapa(mb, H);
#pragma unroll
    for (int t = 0; t < T; t++) {
      st_async4(mapa(smem_u32(recv + (t * CL + rank) * 64 + d4), H), sum[t], rm);
      if (d4 == 0) {
        const float* rl = redl + t * 64 + H;
        st_async1(mapa(smem_u32(recvl + t * CL + rank), H), rl[0] + rl[16] + rl[32] + rl[48], rm);
      }
    }
  }
  TSC(8);
}

// ==== opus-attn-v1s dhk: verify sliding b=1 (L = 8) as 16 clusters (token j, kv head hh) x 16 CTAs x 128 keys of ONE
// kv head (64-B half rows, 8 q heads). Why: 8 token clusters of 16 x 2 kv heads do not co-reside at 1 CTA/SM (GPC
// limit 7 x 16 = 112 SMs), so one token cluster always shares 16 SMs with another (2 units of work on those SMs,
// +0.76 us measured). Half units (5 warps, ~25 KB smem, 3 CTAs/SM fit) put at most 3 half units = 1.5 units on an SM.
// Per warp the work is the dlw T=1 warp's (32 keys x 8 q heads); K fragments come straight from global (the
// thread's 16-B chunk c of rows g + 8i is its mma A fragment), V goes through a per-warp smem tile (ldmatrix.trans).
namespace dhk {
constexpr int CL = 16, NW = 4, NTH = (NW + 1) * 32, RS = 68, VROWS = 80;
struct Lay {
  static constexpr int VT = 0;                          // [warp][32 keys][VROWS] e4m3 V
  static constexpr int RED = VT + NW * 32 * VROWS;      // [ks][8 heads][RS] fp32
  static constexpr int REDL = RED + NW * 8 * RS * 4;    // [ks][8 heads]
  static constexpr int RECV = REDL + NW * 8 * 4;        // [src rank][64]
  static constexpr int RECVL = RECV + CL * 64 * 4;      // [src rank]
  static constexpr int NT = RECVL + CL * 4;             // [new token][64]
  static constexpr int MBAR = (NT + 8 * 64 * 4 + 7) / 8 * 8;
  static constexpr int BYTES = MBAR + 8;
};
}  // namespace dhk

// grid (16, B * L * 2): blockIdx.y = (b * L + j) * 2 + hh; cluster 16. Page size 1, TP8 geometry, L = 8.
template <int LT>
__global__ void __launch_bounds__(dhk::NTH, 3) dhk_kernel(B1Params p) {
  using namespace d1y;
  using LY = dhk::Lay;
  constexpr int NWK = dhk::NW, VR = dhk::VROWS, RSK = dhk::RS;
  extern __shared__ __align__(16) unsigned char sm[];
  float* red = (float*)(sm + LY::RED);
  float* redl = (float*)(sm + LY::REDL);
  float* recv = (float*)(sm + LY::RECV);
  float* recvl = (float*)(sm + LY::RECVL);
  float* nt = (float*)(sm + LY::NT);
  constexpr unsigned PUSH_BYTES = CL * (64 * 4 + 4);
  constexpr int ROW_W = 128, QKV_W = (2 * 16 + 2 * 2) * 64;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  constexpr int L = LT;
  const int hh = blockIdx.y & 1, bj = blockIdx.y >> 1, b = bj / L, j0 = bj - b * L;
  const int rank = (int)crank();
  const unsigned mb = smem_u32(sm + LY::MBAR);
  TSC(0);
  const int seqg = p.pt_stride - L;
  if (warp == NWK) {
    // ---------------- owner warp (ranks 0..7): new tokens + final combine of q head hh * 8 + rank for token j0
    if (lane == 0) {
      mbar_init(mb, 1);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      if (rank < 8) mbar_expect_arrive(mb, PUSH_BYTES);
    }
    __syncwarp();
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    if (rank >= 8) return;
    const int qh = hh * 8 + rank, h = hh;
    const int seq = __ldg(p.seq + b);
    const float ksc = __ldg(p.ksc), vsc = __ldg(p.vsc);
    const int ti = lane >> 2, c = lane & 3;          // lane = (new token ti, dims 16c..16c+15)
    const bool tv = ti < L;
    const int tr = b * L + (tv ? ti : 0);
    const unsigned short* krow = p.qkv + (size_t)tr * QKV_W + 16 * 64 + h * 64 + 16 * c;
    const unsigned short* vrow = p.qkv + (size_t)tr * QKV_W + 18 * 64 + h * 64 + 16 * c;
    uint4 kq0 = ldg16(krow), kq1 = ldg16(krow + 8), vq0 = ldg16(vrow), vq1 = ldg16(vrow + 8);
    const unsigned short* qrow = p.qkv + (size_t)(b * L + j0) * QKV_W + qh * 64 + 16 * c;
    uint4 qq0 = ldg16(qrow), qq1 = ldg16(qrow + 8);
    const unsigned gw2 = __ldg((const unsigned*)(p.qkv + (size_t)(b * L + j0) * QKV_W + 20 * 64 + qh * 64 + 2 * lane));
    long long nloc = 0;
    const bool wr = (j0 + 1 == L) && (rank == 0) && tv;
    if (wr) nloc = __ldg(p.loc + tr);
    float4 ck[2], sk[2], cq[2], sq[2];
    {
      const int sp = (seq == seqg) ? seqg : seq;
      const float4* cp_ = (const float4*)(p.cos_t + (size_t)min(sp + ti, p.tmax - 1) * 32 + 8 * c);
      const float4* sp_ = (const float4*)(p.sin_t + (size_t)min(sp + ti, p.tmax - 1) * 32 + 8 * c);
      ck[0] = __ldg(cp_); ck[1] = __ldg(cp_ + 1); sk[0] = __ldg(sp_); sk[1] = __ldg(sp_ + 1);
      const float4* cq_ = (const float4*)(p.cos_t + (size_t)min(sp + j0, p.tmax - 1) * 32 + 8 * c);
      const float4* sq_ = (const float4*)(p.sin_t + (size_t)min(sp + j0, p.tmax - 1) * 32 + 8 * c);
      cq[0] = __ldg(cq_); cq[1] = __ldg(cq_ + 1); sq[0] = __ldg(sq_); sq[1] = __ldg(sq_ + 1);
    }
    const float gt0 = __uint_as_float(gw2 << 16), gt1 = __uint_as_float(gw2 & 0xffff0000u);
    const float sg0 = 1.f / (1.f + __expf(-gt0)), sg1 = 1.f / (1.f + __expf(-gt1));
    float kd[16], vd[16];
    {
      float kx[16], vx[16];
      const unsigned wk[8] = {kq0.x, kq0.y, kq0.z, kq0.w, kq1.x, kq1.y, kq1.z, kq1.w};
      const unsigned wv[8] = {vq0.x, vq0.y, vq0.z, vq0.w, vq1.x, vq1.y, vq1.z, vq1.w};
#pragma unroll
      for (int z = 0; z < 8; z++) {
        kx[2 * z] = __uint_as_float(wk[z] << 16); kx[2 * z + 1] = __uint_as_float(wk[z] & 0xffff0000u);
        vx[2 * z] = __uint_as_float(wv[z] << 16); vx[2 * z + 1] = __uint_as_float(wv[z] & 0xffff0000u);
      }
      float ssk = 0.f;
#pragma unroll
      for (int z = 0; z < 16; z++) ssk += kx[z] * kx[z];
      ssk += __shfl_xor_sync(0xffffffffu, ssk, 1);
      ssk += __shfl_xor_sync(0xffffffffu, ssk, 2);
      const float rnk = rsqrtf(ssk * (1.f / 64) + 1e-5f);
      const float ckv[8] = {ck[0].x, ck[0].y, ck[0].z, ck[0].w, ck[1].x, ck[1].y, ck[1].z, ck[1].w};
      const float skv[8] = {sk[0].x, sk[0].y, sk[0].z, sk[0].w, sk[1].x, sk[1].y, sk[1].z, sk[1].w};
      const float iks = 1.f / ksc, ivs = 1.f / vsc;
      unsigned k8w[4], v8w[4];
#pragma unroll
      for (int z = 0; z < 8; z++) {
        const float a = kx[2 * z] * rnk, bb = kx[2 * z + 1] * rnk;
        const unsigned short k2 = f2_to_e4m3x2((a * ckv[z] - bb * skv[z]) * iks, (a * skv[z] + bb * ckv[z]) * iks);
        const unsigned short v2 = f2_to_e4m3x2(vx[2 * z] * ivs, vx[2 * z + 1] * ivs);
        if (z & 1) { k8w[z >> 1] |= (unsigned)k2 << 16; v8w[z >> 1] |= (unsigned)v2 << 16; }
        else { k8w[z >> 1] = k2; v8w[z >> 1] = v2; }
        const unsigned kf = e4m3x2_to_f16x2(k2), vf = e4m3x2_to_f16x2(v2);
        kd[2 * z] = __half2float(__ushort_as_half((unsigned short)(kf & 0xffffu)));
        kd[2 * z + 1] = __half2float(__ushort_as_half((unsigned short)(kf >> 16)));
        vd[2 * z] = __half2float(__ushort_as_half((unsigned short)(vf & 0xffffu)));
        vd[2 * z + 1] = __half2float(__ushort_as_half((unsigned short)(vf >> 16)));
      }
      if (wr) {
        *(uint4*)(p.kc + nloc * ROW_W + h * 64 + 16 * c) = make_uint4(k8w[0], k8w[1], k8w[2], k8w[3]);
        *(uint4*)(p.vc + nloc * ROW_W + h * 64 + 16 * c) = make_uint4(v8w[0], v8w[1], v8w[2], v8w[3]);
      }
    }
    float wl;
    {
      float qx[16];
      const unsigned wq[8] = {qq0.x, qq0.y, qq0.z, qq0.w, qq1.x, qq1.y, qq1.z, qq1.w};
#pragma unroll
      for (int z = 0; z < 8; z++) { qx[2 * z] = __uint_as_float(wq[z] << 16); qx[2 * z + 1] = __uint_as_float(wq[z] & 0xffff0000u); }
      float ssq = 0.f;
#pragma unroll
      for (int z = 0; z < 16; z++) ssq += qx[z] * qx[z];
      ssq += __shfl_xor_sync(0xffffffffu, ssq, 1);
      ssq += __shfl_xor_sync(0xffffffffu, ssq, 2);
      const float rnq = rsqrtf(ssq * (1.f / 64) + 1e-5f);
      const float cqv[8] = {cq[0].x, cq[0].y, cq[0].z, cq[0].w, cq[1].x, cq[1].y, cq[1].z, cq[1].w};
      const float sqv[8] = {sq[0].x, sq[0].y, sq[0].z, sq[0].w, sq[1].x, sq[1].y, sq[1].z, sq[1].w};
      float dot = 0.f;
#pragma unroll
      for (int z = 0; z < 8; z++) {
        const float qa = e4m3_round((qx[2 * z] * rnq) * cqv[z] - (qx[2 * z + 1] * rnq) * sqv[z]);
        const float qb2 = e4m3_round((qx[2 * z + 1] * rnq) * cqv[z] + (qx[2 * z] * rnq) * sqv[z]);
        dot += qa * kd[2 * z] + qb2 * kd[2 * z + 1];
      }
      dot += __shfl_xor_sync(0xffffffffu, dot, 1);
      dot += __shfl_xor_sync(0xffffffffu, dot, 2);
      const float w = (tv && ti <= j0) ? fast_exp2(dot * ksc * p.scale_log2 - LSE_REF) : 0.f;
      const float wv = w * vsc;
#pragma unroll
      for (int q4 = 0; q4 < 4; q4++)
        *(float4*)(nt + ti * 64 + 16 * c + 4 * q4) =
            make_float4(vd[4 * q4] * wv, vd[4 * q4 + 1] * wv, vd[4 * q4 + 2] * wv, vd[4 * q4 + 3] * wv);
      float x = w;
      x += __shfl_xor_sync(0xffffffffu, x, 4);
      x += __shfl_xor_sync(0xffffffffu, x, 8);
      x += __shfl_xor_sync(0xffffffffu, x, 16);
      wl = x;
    }
    __syncwarp();
    float an0 = 0.f, an1 = 0.f;
#pragma unroll
    for (int u = 0; u < 8; u++) { const float2 v = *(const float2*)(nt + u * 64 + 2 * lane); an0 += v.x; an1 += v.y; }
    TSC(12);
    mbar_wait0(mb);
    TSC(13);
    float o0 = an0, o1 = an1, ls = wl;
#pragma unroll
    for (int r = 0; r < CL; r++) {
      const float2 v = *(const float2*)(recv + r * 64 + 2 * lane);
      o0 += v.x; o1 += v.y; ls += recvl[r];
    }
    const float inv = fast_rcp(ls);
    const float a0 = o0 * inv, a1 = o1 * inv;
    const float rr = rsqrtf(wsum(a0 * a0 + a1 * a1) * (1.f / 64) + 1e-5f);
    *(unsigned*)(p.out + ((size_t)(b * L + j0) * 16 + qh) * 64 + 2 * lane) = f2_to_bf16x2(a0 * rr * sg0, a1 * rr * sg1);
    TSC(14);
    return;
  }
  // ---------------- compute warps: warp ks = keys [128 rank + 32 ks, +32) of kv head hh; thread (g, c)
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  const int ks = warp, g = lane >> 2, c = lane & 3;
  const int kb = rank * 128 + ks * 32;
  const int log_ = max(0, seqg + j0 - p.window + 1);
  const int* ptb = p.pt + (size_t)b * p.pt_stride;
  uint4 qr0, qr1;
  float4 cs[2], sn[2];
  {
    const unsigned short* qp = p.qkv + (size_t)(b * L + j0) * QKV_W + (hh * 8 + g) * 64 + 16 * c;
    qr0 = ldg16(qp); qr1 = ldg16(qp + 8);
    const float* crp = p.cos_t + (size_t)min(seqg + j0, p.tmax - 1) * 32 + 8 * c;
    const float* srp = p.sin_t + (size_t)min(seqg + j0, p.tmax - 1) * 32 + 8 * c;
    cs[0] = __ldg((const float4*)crp); cs[1] = __ldg((const float4*)(crp + 4));
    sn[0] = __ldg((const float4*)srp); sn[1] = __ldg((const float4*)(srp + 4));
  }
  const int seq = __ldg(p.seq + b);
  const float ksc = __ldg(p.ksc), vsc = __ldg(p.vsc);
  int pg[4];   // rows g + 8 i of my 32 keys
#pragma unroll
  for (int i = 0; i < 4; i++) {
    const int pos = log_ + kb + g + 8 * i;
    pg[i] = pos < seqg ? __ldg(ptb + pos) : 0;
  }
  const unsigned char* kbase = p.kc + hh * 64 + 16 * c;
  const unsigned char* vbase = p.vc + hh * 64 + 16 * c;
  uint4 kf[4], vr[4];
#pragma unroll
  for (int i = 0; i < 4; i++) {
    const unsigned off = (unsigned)max(0, pg[i]) * ROW_W;
    kf[i] = ldg16(kbase + off);
    vr[i] = ldg16(vbase + off);
  }
  TSC(1);
  const int lo0 = max(0, seq + j0 - p.window + 1);
  if (seq != seqg) {   // the guess missed: reload the real window
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const int pos = lo0 + kb + g + 8 * i;
      const int pgr = pos < seq ? max(0, __ldg(ptb + pos)) : 0;
      const unsigned off = (unsigned)pgr * ROW_W;
      kf[i] = ldg16(kbase + off);
      vr[i] = ldg16(vbase + off);
    }
    const float* crp = p.cos_t + (size_t)min(seq + j0, p.tmax - 1) * 32 + 8 * c;
    const float* srp = p.sin_t + (size_t)min(seq + j0, p.tmax - 1) * 32 + 8 * c;
    cs[0] = __ldg((const float4*)crp); cs[1] = __ldg((const float4*)(crp + 4));
    sn[0] = __ldg((const float4*)srp); sn[1] = __ldg((const float4*)(srp + 4));
  }
  unsigned qb[4];
  {
    float x[16];
    const unsigned w[8] = {qr0.x, qr0.y, qr0.z, qr0.w, qr1.x, qr1.y, qr1.z, qr1.w};
#pragma unroll
    for (int z = 0; z < 8; z++) { x[2 * z] = __uint_as_float(w[z] << 16); x[2 * z + 1] = __uint_as_float(w[z] & 0xffff0000u); }
    float ss = 0.f;
#pragma unroll
    for (int z = 0; z < 16; z++) ss += x[z] * x[z];
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    const float rn = rsqrtf(ss * (1.f / 64) + 1e-5f);
    const float co[8] = {cs[0].x, cs[0].y, cs[0].z, cs[0].w, cs[1].x, cs[1].y, cs[1].z, cs[1].w};
    const float si[8] = {sn[0].x, sn[0].y, sn[0].z, sn[0].w, sn[1].x, sn[1].y, sn[1].z, sn[1].w};
#pragma unroll
    for (int jq = 0; jq < 4; jq++) {
      const int z0 = 2 * jq, z1 = 2 * jq + 1;
      const float a0 = x[2 * z0] * rn, b0 = x[2 * z0 + 1] * rn, a1 = x[2 * z1] * rn, b1 = x[2 * z1 + 1] * rn;
      const unsigned lo16 = f2_to_e4m3x2(a0 * co[z0] - b0 * si[z0], a0 * si[z0] + b0 * co[z0]);
      const unsigned hi16 = f2_to_e4m3x2(a1 * co[z1] - b1 * si[z1], a1 * si[z1] + b1 * co[z1]);
      qb[jq] = lo16 | (hi16 << 16);
    }
  }
  TSC(2);
  unsigned char* vtw = sm + dhk::Lay::VT + ks * 32 * VR;   // this warp's V tile [32 keys][VR]
#pragma unroll
  for (int i = 0; i < 4; i++) *(uint4*)(vtw + (g + 8 * i) * VR + 16 * c) = vr[i];
  __syncwarp();
  TSC(11);
  float s[2][4];
#pragma unroll
  for (int mt = 0; mt < 2; mt++) {
    float s0[4] = {0.f, 0.f, 0.f, 0.f}, s1[4] = {0.f, 0.f, 0.f, 0.f};
    const uint4 ka = kf[2 * mt], kb8 = kf[2 * mt + 1];
    mma_e4m3(s0, ka.x, kb8.x, ka.y, kb8.y, qb[0], qb[1]);
    mma_e4m3(s1, ka.z, kb8.z, ka.w, kb8.w, qb[2], qb[3]);
#pragma unroll
    for (int z = 0; z < 4; z++) s[mt][z] = s0[z] + s1[z];
  }
  asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  TSC(3);
  unsigned va[2][2][8];
  {
    const int vmat = lane >> 3, vrr = lane & 7;
#pragma unroll
    for (int mt = 0; mt < 2; mt++) {
      const int vkey = mt * 16 + (vmat >> 1) * 8 + vrr;
#pragma unroll
      for (int jj = 0; jj < 2; jj++) {
        unsigned rv[4];
        ldsm_x4_trans(rv, smem_u32(vtw + vkey * VR + jj * 32 + (vmat & 1) * 16));
#pragma unroll
        for (int z = 0; z < 4; z++) {
          va[mt][jj][z] = e4m3x2_to_f16x2((unsigned short)prmt(rv[z], 0x0020u));
          va[mt][jj][4 + z] = e4m3x2_to_f16x2((unsigned short)prmt(rv[z], 0x0031u));
        }
      }
    }
  }
  const float sl2 = p.scale_log2 * ksc;
  float m0v, m1v, l0, l1;
  unsigned pb[2][2];
  {
    const int lot = max(0, seq + j0 - p.window + 1);
#pragma unroll
    for (int mt = 0; mt < 2; mt++) {
      const int k0 = lo0 + kb + 16 * mt + g;
      const bool v0 = k0 < seq && k0 >= lot, v8 = k0 + 8 < seq && k0 + 8 >= lot;
      s[mt][0] = v0 ? s[mt][0] * sl2 : -INFINITY; s[mt][1] = v0 ? s[mt][1] * sl2 : -INFINITY;
      s[mt][2] = v8 ? s[mt][2] * sl2 : -INFINITY; s[mt][3] = v8 ? s[mt][3] * sl2 : -INFINITY;
    }
    m0v = fmaxf(fmaxf(fmaxf(s[0][0], s[0][2]), fmaxf(s[1][0], s[1][2])), -1e30f);
    m1v = fmaxf(fmaxf(fmaxf(s[0][1], s[0][3]), fmaxf(s[1][1], s[1][3])), -1e30f);
#pragma unroll
    for (int sh = 4; sh < 32; sh *= 2) {
      m0v = fmaxf(m0v, __shfl_xor_sync(0xffffffffu, m0v, sh));
      m1v = fmaxf(m1v, __shfl_xor_sync(0xffffffffu, m1v, sh));
    }
    l0 = l1 = 0.f;
#pragma unroll
    for (int mt = 0; mt < 2; mt++) {
      const float e0 = fast_exp2(s[mt][0] - m0v), e1 = fast_exp2(s[mt][1] - m1v);
      const float e2 = fast_exp2(s[mt][2] - m0v), e3 = fast_exp2(s[mt][3] - m1v);
      l0 += e0 + e2; l1 += e1 + e3;
      pb[mt][0] = movm_trans(f2_to_f16x2(e0, e1));
      pb[mt][1] = movm_trans(f2_to_f16x2(e2, e3));
    }
  }
  TSC(4);
  float o[4][4];
#pragma unroll
  for (int q4 = 0; q4 < 4; q4++) { o[q4][0] = o[q4][1] = o[q4][2] = o[q4][3] = 0.f; }
#pragma unroll
  for (int mt = 0; mt < 2; mt++)
#pragma unroll
    for (int jj = 0; jj < 2; jj++) {
      const unsigned* a = va[mt][jj];
      mma_f16(o[2 * jj], a[0], a[1], a[2], a[3], pb[mt][0], pb[mt][1]);
      mma_f16(o[2 * jj + 1], a[4], a[5], a[6], a[7], pb[mt][0], pb[mt][1]);
    }
  TSC(5);
#pragma unroll
  for (int sh = 4; sh < 32; sh *= 2) {
    l0 += __shfl_xor_sync(0xffffffffu, l0, sh);
    l1 += __shfl_xor_sync(0xffffffffu, l1, sh);
  }
  {
    const float f0 = fast_exp2(m0v - LSE_REF), f1 = fast_exp2(m1v - LSE_REF);
    const float fv0 = f0 * vsc, fv1 = f1 * vsc;
    float* r0 = red + (ks * 8 + 2 * c) * RSK;
    float* r1 = r0 + RSK;
#pragma unroll
    for (int jj = 0; jj < 2; jj++) {
      const int dlo = 32 * jj + 2 * g;
      *(float2*)(r0 + dlo) = make_float2(o[2 * jj][0] * fv0, o[2 * jj + 1][0] * fv0);
      *(float2*)(r0 + dlo + 16) = make_float2(o[2 * jj][2] * fv0, o[2 * jj + 1][2] * fv0);
      *(float2*)(r1 + dlo) = make_float2(o[2 * jj][1] * fv1, o[2 * jj + 1][1] * fv1);
      *(float2*)(r1 + dlo + 16) = make_float2(o[2 * jj][3] * fv1, o[2 * jj + 1][3] * fv1);
    }
    if (g == 0) { redl[ks * 8 + 2 * c] = l0 * f0; redl[ks * 8 + 2 * c + 1] = l1 * f1; }
  }
  TSC(6);
  bar_sync(1, NWK * 32);
  TSC(7);
  {
    const int H = tid >> 4, d4 = (tid & 15) * 4;   // local q head H (0..7) -> owner rank H
    float4 sum = *(const float4*)(red + H * RSK + d4);
#pragma unroll
    for (int k = 1; k < NWK; k++) {
      const float4 v = *(const float4*)(red + (k * 8 + H) * RSK + d4);
      sum.x += v.x; sum.y += v.y; sum.z += v.z; sum.w += v.w;
    }
    const unsigned rm = mapa(mb, H);
    st_async4(mapa(smem_u32(recv + rank * 64 + d4), H), sum, rm);
    if (d4 == 0) st_async1(mapa(smem_u32(recvl + rank), H), redl[H] + redl[8 + H] + redl[16 + H] + redl[24 + H], rm);
  }
  TSC(8);
}

template <int LT>
static void launch_dhk(B1Params p, int B, cudaStream_t st) {
  static bool init = false;
  if (!init) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(dhk_kernel<LT>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
    C10_CUDA_CHECK(cudaFuncSetAttribute(dhk_kernel<LT>, cudaFuncAttributeMaxDynamicSharedMemorySize, dhk::Lay::BYTES));
    init = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(16, B * p.L * 2, 1); cfg.blockDim = dim3(dhk::NTH, 1, 1); cfg.dynamicSmemBytes = dhk::Lay::BYTES;
  cfg.stream = st;
  cudaLaunchAttribute a[1] = {};
  a[0].id = cudaLaunchAttributeClusterDimension;
  a[0].val.clusterDim.x = 16; a[0].val.clusterDim.y = 1; a[0].val.clusterDim.z = 1;
  cfg.attrs = a; cfg.numAttrs = 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, dhk_kernel<LT>, p));
}

static unsigned long long* g_d1m_ts = nullptr;
static int g_d1m_dbg = 0;
void d1m_set(torch::Tensor ts, int64_t dbg) {   // lab only
  g_d1m_ts = ts.numel() ? (unsigned long long*)ts.data_ptr() : nullptr; g_d1m_dbg = (int)dbg;
}
template <int T, int LC = (T == 1 ? 1 : 8)>
static void launch_t(B1Params p, int B, cudaStream_t st) {
  static bool init = false;
  auto k = dlw_kernel<T, LC>;
  if (!init) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(k, cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
    C10_CUDA_CHECK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, d1y::Lay<T>::BYTES));
    init = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(16, B * p.L / T, 1); cfg.blockDim = dim3(288, 1, 1); cfg.dynamicSmemBytes = d1y::Lay<T>::BYTES; cfg.stream = st;
  cudaLaunchAttribute a[1] = {};
  a[0].id = cudaLaunchAttributeClusterDimension;
  a[0].val.clusterDim.x = 16; a[0].val.clusterDim.y = 1; a[0].val.clusterDim.z = 1;
  cfg.attrs = a; cfg.numAttrs = 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, k, p));
}
static void launch_d1m(B1Params p, int B, int hkv, cudaStream_t st) {
  if (B == 1) { if (p.L == 8) launch_dhk<8>(p, B, st); else launch_dhk<1>(p, B, st); return; }   // opus-attn-v1s dhk: (token, kv head) clusters
  if (p.L == 1) launch_t<1>(p, B, st); else if (B == 1) launch_t<1, 8>(p, B, st); else launch_t<2>(p, B, st);   // attn-030
}

void d1m_run(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq,
             torch::Tensor loc, torch::Tensor ksc, torch::Tensor vsc, torch::Tensor co, torch::Tensor si,
             torch::Tensor out, int64_t hq, int64_t hkv, int64_t ps, int64_t window, double sl2) {
  B1Params p = {};
  p.qkv = (const unsigned short*)qkv.data_ptr(); p.kc = (unsigned char*)kc.data_ptr();
  p.vc = (unsigned char*)vc.data_ptr(); p.pt = pt.data_ptr<int>(); p.seq = seq.data_ptr<int>();
  p.loc = (const long long*)loc.data_ptr<int64_t>(); p.ksc = ksc.data_ptr<float>(); p.vsc = vsc.data_ptr<float>();
  p.cos_t = co.data_ptr<float>(); p.sin_t = si.data_ptr<float>(); p.out = (unsigned short*)out.data_ptr();
  p.pt_stride = pt.stride(0); p.hq = hq; p.hkv = hkv; p.page_shift = ps; p.window = window; p.tmax = co.size(0);
  p.scale_log2 = sl2; p.ts = g_d1m_ts; p.dbg = g_d1m_dbg; p.L = (int)qkv.size(1);
  launch_d1m(p, qkv.size(0), hkv, at::cuda::getCurrentCUDAStream());
}

int64_t d1m_max_clusters() {
  int n = 0;
  auto k = dlw_kernel<2>;
  cudaFuncSetAttribute(k, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, d1y::Lay<2>::BYTES);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(16, 1, 1); cfg.blockDim = dim3(288, 1, 1); cfg.dynamicSmemBytes = d1y::Lay<2>::BYTES;
  cudaLaunchAttribute a[1] = {};
  a[0].id = cudaLaunchAttributeClusterDimension; a[0].val.clusterDim.x = 16; a[0].val.clusterDim.y = 1;
  a[0].val.clusterDim.z = 1; cfg.attrs = a; cfg.numAttrs = 1;
  cudaOccupancyMaxActiveClusters(&n, k, &cfg);
  return n;
}
""",
))
_D1M_DECL = 'void d1m_run(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq, torch::Tensor loc, torch::Tensor ksc, torch::Tensor vsc, torch::Tensor co, torch::Tensor si, torch::Tensor out, int64_t hq, int64_t hkv, int64_t ps, int64_t window, double sl2);\nint64_t d1m_max_clusters();\nvoid d1m_set(torch::Tensor ts, int64_t dbg);\n'
_d1m_mod = None
_d1m_ok_hw = None
def _d1m_build():
    global _d1m_mod, _d1m_ok_hw
    if _d1m_mod is None:
        _d1m_mod = load_inline(name='attn_v1f_dhk_d1_v2', cpp_sources=_D1M_DECL, cuda_sources=_D1M_SRC,
            functions=['d1m_run', 'd1m_max_clusters', 'd1m_set'], extra_cuda_cflags=['-O3', '-std=c++20'], verbose=False)
        _d1m_ok_hw = _d1m_mod.d1m_max_clusters() >= 1
    return _d1m_mod

def _d1m_run(data):
    cfg = data['config']; q = data['qkv']; b, hq, hkv = cfg['batch'], cfg['num_q_heads'], cfg['num_kv_heads']
    out = torch.empty((b, cfg['q_len'], hq * 64), device=q.device, dtype=torch.bfloat16)
    co, si = _rope_table(cfg['rope_theta'], 64, q.device)
    _d1m_build().d1m_run(q, data['k_cache'], data['v_cache'], data['page_table'], data['seq_lens'],
        data['cache_loc'], data['k_scale'], data['v_scale'], co, si, out, hq, hkv,
        cfg['page_size'].bit_length() - 1, cfg['window'], cfg['sm_scale'] * cfg['qk_scale_factor'] * LOG2E)
    return out

def _d1m_ok(data):
    c = data['config']; page = c['page_size']
    return ((c['q_len'] == 1 and 1 <= c['batch'] <= 4) or (c['q_len'] == 8 and 1 <= c['batch'] <= 5)) and (c['window'] == 2048 and c['rope_theta'] and c['head_dim'] == 64
            and c['num_q_heads'] == 16 and c['num_kv_heads'] == 2
            and page == 1 and data['page_table'].dtype == torch.int32 and data['qkv'].shape[-1] == 2304
            and data['cache_loc'].dtype == torch.int64
            and all(data[k].is_contiguous() for k in ('qkv', 'k_cache', 'v_cache', 'seq_lens', 'cache_loc')))

_d1m_parent = kernel_fn
def kernel_fn(data):
    if _d1m_ok_hw and _d1m_ok(data):
        return _d1m_run(data)
    return _d1m_parent(data)

if torch.cuda.is_available(): _PAR_BUILDS.append(_d1m_build)


def _par_build():
    with ThreadPoolExecutor(max_workers=min(12, len(_PAR_BUILDS))) as pool:
        for f in [pool.submit(b) for b in _PAR_BUILDS]:
            f.result()
if _PAR_BUILDS: _par_build()

# ---- lc_ncreds (claude6-vjeux-attn, Opus 5.5): suffix of wq61/c11d_ncred.py c60576a0 on lenconst acc8f617, plus the
# NC8 FTZ fix (x 2^40 before the RED; generator wq61/mk_lc_ncreds.py).
# ==== claude6-vjeux-attn wq-61: d1f full-slab merge via FP32 red.v4 into 8 copies (was 256 private slabs) ====
# Deletion oracle (box 2, 20261028T022505Z-box-sh-205644): the 2nd node (_slab_merge, 16 CTAs reading 256 x 256 B
# slabs per row) costs 1.73 us of d1f (-11.4% time without it). The producer now adds its partial (fixed 2^(m-56)
# reference, so the merge was already a plain sum) into copy split % 8 of a persistent FP32 workspace; the merge reads
# 8 copies per row and re-zeroes them. Same FP32 sums, other order. Lab box 16 (20261028T023213Z-box-sh-209010):
# d1f -3.0..-3.4% time (faster) vs the row route, outputs bit-equal on 8 draws.

_NCR_OLD_SLAB = "float* slab = p.ws + (size_t)blockIdx.x * gridDim.y * L * p.hq * HD;"
_NCR_OLD_SLABL = "float* slab_l = p.wsl + (size_t)blockIdx.x * gridDim.y * L * p.hq;"
_NCR_NEW_SLAB = "float* slab = p.ws + (size_t)(blockIdx.x % SLAB_NC) * gridDim.y * L * p.hq * HD;"
_NCR_NEW_SLABL = "float* slab_l = p.wsl + (size_t)(blockIdx.x % SLAB_NC) * gridDim.y * L * p.hq;"
_NCR_OLD_ST = "      *reinterpret_cast<float4*>(dst) = make_float4(a0, a1, a2, a3);\n      if (d4 == 0) slab_l[wrow] = lsum;"
_NCR_NEW_ST = ("      // c6 ncred: FP32 adds into this split's copy (split % SLAB_NC); the merge sums SLAB_NC copies and re-zeroes them.\n"
          "      // The wait orders these adds after the previous kernel in the stream (the previous call's merge zeroes).\n"
          "      asm volatile(\"griddepcontrol.wait;\" ::: \"memory\");\n"
          "      // c6 ncreds: x 2^40 (exact, cancels in z / l) keeps every partial far above the FTZ RED flush (2^-126)\n"
          "      asm volatile(\"red.global.add.v4.f32 [%0], {%1, %2, %3, %4};\" :: \"l\"(dst), \"f\"(a0 * 0x1p40f), \"f\"(a1 * 0x1p40f), \"f\"(a2 * 0x1p40f), \"f\"(a3 * 0x1p40f) : \"memory\");\n"
          "      if (d4 == 0) atomicAdd(slab_l + wrow, lsum * 0x1p40f);")

def _ncr_patch(src, nc):
    for a in (_NCR_OLD_SLAB, _NCR_OLD_SLABL, _NCR_OLD_ST):
        assert src.count(a) == 1, a
    s = src.replace(_NCR_OLD_SLAB, _NCR_NEW_SLAB).replace(_NCR_OLD_SLABL, _NCR_NEW_SLABL).replace(_NCR_OLD_ST, _NCR_NEW_ST)
    return "#define SLAB_NC %d\n" % nc + s

_NCR_MODS, _NCR_WS = {}, {}

def _ncr_build(S, nc):
    from torch.utils.cpp_extension import load_inline
    if nc not in _NCR_MODS:
        os.environ.setdefault('TORCH_CUDA_ARCH_LIST', '9.0a')
        _NCR_MODS[nc] = load_inline(name='okc_c6_fsmf_ncreds_ca%d' % nc, cpp_sources=S._FULL_SLAB_DECL,
                                cuda_sources=_ncr_patch(S._FULL_SLAB_SRC, nc), functions=['attn_run'],
                                extra_cuda_cflags=['-O3', '-std=c++20', '-Xptxas=-v'], verbose=False)
    return _NCR_MODS[nc]

def _ncr_workspace(nc, nrows, device):
    key = (nc, nrows, str(device))
    if key not in _NCR_WS:   # zero once; the merge re-zeroes what it read, so every call starts from zeros
        _NCR_WS[key] = (torch.zeros((nc, nrows, 64), device=device, dtype=torch.float32),
                    torch.zeros((nc, nrows), device=device, dtype=torch.float32))
    return _NCR_WS[key]

@triton.jit
def _nc_merge(qkv_ptr, out_ptr, ws_ptr, wsl_ptr, NROWS: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr,
              NC: tl.constexpr, EPS: tl.constexpr, PDL: tl.constexpr):
    r = tl.program_id(0)
    cc = tl.arange(0, NC)
    dd = tl.arange(0, 64)
    tok = r // HQ; head = r % HQ
    gate = tl.load(qkv_ptr + tok * (2 * HQ + 2 * HKV) * 64 + (HQ + 2 * HKV) * 64 + head * 64 + dd).to(tl.float32)
    sig = tl.sigmoid(gate)
    if PDL:
        tl.extra.cuda.gdc_wait()
    offs = cc[:, None] * NROWS * 64 + r * 64 + dd[None, :]
    aa = tl.load(ws_ptr + offs, cache_modifier=".cg")
    ll = tl.load(wsl_ptr + cc * NROWS + r, cache_modifier=".cg")
    tl.store(ws_ptr + offs, tl.zeros([NC, 64], tl.float32))
    tl.store(wsl_ptr + cc * NROWS + r, tl.zeros([NC], tl.float32))
    z = tl.sum(aa, 0); l = tl.sum(ll, 0)
    o = z / l
    rn = tl.rsqrt(tl.sum(o * o, 0) / 64 + EPS)
    tl.store(out_ptr + r * 64 + dd, (o * rn * sig).to(tl.bfloat16))

def _ncr_run(S, data, nc=8, warps=1):
    cfg = data['config']; qkv = data['qkv']; pt = data['page_table']
    if not qkv.is_contiguous(): qkv = qkv.contiguous()
    b, l, hq, hkv, d, page = [cfg[k] for k in ('batch', 'q_len', 'num_q_heads', 'num_kv_heads', 'head_dim', 'page_size')]
    assert l == 1
    groups = b * (hkv // 2)
    ns = max(1, min(triton.cdiv(pt.shape[1] * page, 64), 256 // groups))
    nrows = b * l * hq
    ct, st = S._rope_table(cfg['rope_theta'] or 500000., 64, qkv.device)
    out = torch.empty((b, l, hq * d), device=qkv.device, dtype=torch.bfloat16)
    ws, wsl = _ncr_workspace(nc, nrows, qkv.device)
    _ncr_build(S, nc).attn_run(qkv, data['k_cache'], data['v_cache'], pt, data['seq_lens'], data['cache_loc'],
        data['k_scale'], data['v_scale'], ct, st, out, ws, wsl, pt, l, ns, hq, hkv, page.bit_length() - 1,
        cfg['window'], int(bool(cfg['rope_theta'])), cfg['sm_scale'] * S.LOG2E * cfg['qk_scale_factor'], 3, 64, 1)
    _nc_merge[(nrows,)](qkv, out, ws, wsl, NROWS=nrows, HQ=hq, HKV=hkv, NC=nc, EPS=S.RMS_EPS, PDL=True,
                        launch_pdl=True, num_warps=warps)
    return out


class _NcrS:   # the row file's own symbols, as ncred's helpers expect them
    pass
_NCR_S = _NcrS()
_NCR_S._FULL_SLAB_SRC = _FULL_SLAB_SRC; _NCR_S._FULL_SLAB_DECL = _FULL_SLAB_DECL
_NCR_S._rope_table = _rope_table; _NCR_S.LOG2E = LOG2E; _NCR_S.RMS_EPS = RMS_EPS
_ncr_prev_full_slabs = _run_full_slabs
def _run_full_slabs(data):
    c = data['config']
    if c['q_len'] == 1 and c['head_dim'] == 64 and c['num_q_heads'] == 8 * c['num_kv_heads'] and c['num_kv_heads'] == 2:
        return _ncr_run(_NCR_S, data)
    return _ncr_prev_full_slabs(data)

if torch.cuda.is_available(): _ncr_build(_NCR_S, 8)
