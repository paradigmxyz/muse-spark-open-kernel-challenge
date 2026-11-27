# okc: problem=muse_attention_decode
# v207: v192 + wide_c2t one-FFMA MUFU-free exponent (the softmax scale on the 2^-10 grid folded into the denormal FFMA, its residual into the queries before FP8) and EMASK 0x5a52 for it (dev/svf/mk_fold.py)
# v192: v190 + wide_c2t skips a segment's padding tile (its V zeroing / V^T and exponentials; P = 0) in the segment's last pair, for page tables of < 32K tokens (two straight-line softmax paths; dev/svf/mk_skipb.py lite)
# v190: v186 + verify full at batch <= 2 with > 4 KV-pair units (dp layouts) on the general plan (cuwc -> wide_c2p / wide_c2t / wide_c2f) instead of the 1-2-unit cuwide2 path; wide_c2t share slots over requests for dp (NHP head pairs per slot, merge P64 = 6) and new-token share weight NEWW 512, both for page tables of >= 32K tokens (dev/svf/mk_p64h.py, mk_p64dp.py, mk_route_dp.py)
# v186: v184 + wide_c2t (page-64 verify full, > 8 units): one partial per (unit, CTA) - the two teams' shared unit combined in the CTA (team 1 parks it as f16 + lse) - with merge mode P64 = 5; no ping-pong between a team's warpgroups (NOPP) and f16x2-packed row maxima with an exact f32 fallback (H1) (dev/svf/mk_p64c.py + NOPP / H1)
# v184: v183 + page-1 (and other non-64k pages) verify full with > 8 KV-pair units on wide_c2f = wide_c2 folded into one 512-thread CTA of two teams per SM (no 2-CTA scheduler imbalance; dev/svf/mk_fold1.py)
# v183: v182 + wide_c2t (page-64 verify full, > 8 units) stages every page entry and TMA descriptor of a team's stream in the prologue (no per-pair staging on warpgroup 0's softmax path) and uses pair-granular full / empty barriers; teams whose static pair bound exceeds WCT_NPMAX = 512 stay on wide_c2p (dev/svf/mk_p64g.py)
# v182: v181 + wide_i4 / wide_s4 (verify full <= 4 KV-pair units) stage page entries asynchronously at pages that are multiples of 64 too (cp.async of the token's page entry; the issue adds the row in the page): was a synchronous load per token; other page sizes unchanged
# v181: v179 + page-64 verify full (page % 64 == 0, full layers, 8-token blocks; page 1 unchanged): wide_c2p (whole-page 2-D TMA tiles, L2 promotion 128B, 4-tile ring, issue from staged descriptors, 2 CTAs / SM) for 5-8 KV-pair units and wide_c2t (the same folded into one 512-thread CTA of two teams per SM: no 2-CTA scheduler imbalance) above 8 units; dev/svf/mk_p64*.py, NOTES.md 'Page-64 verify-full path', PORT_NOTE_attn_verify.md
# v179: v178 + verify sliding B3-B8 on wide_vgrid at 8 slices per unit (was the older wide_ws2 path at 16 / 32 slices)
# v178: v177 + lazy O rescale (wide_c2 / wide_i4 / wide_s4 rescale only when a row max grows by > 2^2, P scale 2^6; dev/lazy) + wide_vgrid RTH_X10=10 (running max moves only when a row grows by > 2^1, PSH 7)
# v177: v176 + narrow_wg for decode sliding B >= 3 (R1: dev/sl/sl_dbig/cand2.py block appended; one-shot FP8 wgmma 64-token tiles, staggered gathers, L2 reduction + PDL epilogue)
"""Fused gated attention decode for Muse Spark Open (paged FP8 E4M3 KV cache), in Triton.

Each call is one attention kernel plus a small merge kernel (chained with programmatic dependent
launch), or a single kernel whose last CTA per unit merges (atomic counter):
  - work is split into units that share their query rows: "narrow" units are (request, block
    token, KV-head pair) with the pair's 16 query rows as a block-diagonal [16, 128] query
    against both KV heads' contiguous 128-byte K/V rows (decode and small-batch verify);
    "wide" units are (request, KV-head pair) or (request, KV head) with all 8 tokens x 8 query
    heads per KV head (large-batch verify);
  - each unit's attended cache range (the 2,048-token window, or the whole context) is split over
    CTAs, statically (latency-bound sliding layers) or in balanced contiguous slices of the
    concatenated ranges (bandwidth-bound full layers); every CTA RMS-normalizes (and RoPEs) its
    queries, gathers FP8 K/V rows through the page table with pipelined async copies and runs an
    online softmax with tensor-core dots (FP16 queries, or E4M3 queries as FA3 uses on the verify
    path; FP8 E4M3 -> FP16 is exact for the cache);
  - one CTA per unit also builds the block's new keys/values (norm, RoPE, E4M3), stores them to
    the cache rows in cache_loc and attends them causally;
  - partials (normalized output, log2-sum-exp per row) are merged, then rmsnorm(attention) *
    sigmoid(gate) is written as bfloat16.
"""

import ctypes
from typing import TypedDict

import torch
import triton
import triton.language as tl
from cuda.bindings import driver as _cu, nvrtc as _nvrtc
from triton.language.extra.cuda import libdevice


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
    qkv: torch.Tensor          # bfloat16 [B, L, (2*Hq + 2*Hkv)*64], 2304 under tp8: per token q (Hq*64),
                               # then the block's keys before norm and RoPE (Hkv*64), values
                               # (Hkv*64) and the output gate's logits (Hq*64)
    positions: torch.Tensor    # int64 [B*L], each new token's position (seq_lens[b] + i)
    cache_loc: torch.Tensor    # int64 [B*L], each new token's flat cache row (page * page_size + offset)
    cache_seqlens: torch.Tensor  # int32 [B], seq_lens + L: what each request attends over
    cu_seqlens_q: torch.Tensor   # int32 [B+1], 0, L, 2L, ...: the block's query offsets
    scheduler_metadata: torch.Tensor | None  # int32, FA3's tile schedule (get_scheduler_metadata) on
                                             # full-attention decode steps, else None
    k_cache: torch.Tensor     # float8_e4m3fn [pages, page_size, Hkv, 64], written in place
    v_cache: torch.Tensor     # float8_e4m3fn [pages, page_size, Hkv, 64], written in place
    k_scale: torch.Tensor     # float32 [], key = e4m3 * k_scale
    v_scale: torch.Tensor     # float32 [], value = e4m3 * v_scale
    page_table: torch.Tensor  # int32 [B, max_pages], physical page of each logical page (-1 unused)
    seq_lens: torch.Tensor    # int32 [B], cached tokens per request; the block starts at this position
    config: Config


LOG2E = 1.4426950408889634


@triton.jit
def _cos_sin(ang):
    """cos and sin of fp32 angles up to ~2^21 rad: Cody-Waite reduction by 2*pi, then the
    hardware approximations (abs error ~1e-6)."""
    k = libdevice.rint(ang * 0.15915494309189535)
    r = tl.fma(k, -6.28125, ang)
    r = tl.fma(k, -0.0019353071693331003, r)
    r = tl.fma(k, -1.0253131677018246e-11, r)
    return libdevice.fast_cosf(r), libdevice.fast_sinf(r)


@triton.jit
def _merge_rows(po_ptr, plse_ptr, slot0, nslot, rows, MP: tl.constexpr, D: tl.constexpr, SB: tl.constexpr):
    """Single-pass merge of partial slots [slot0, slot0 + nslot) for `rows` (row stride MP per
    slot): each chunk of SB slots is one round of loads. Returns the merged attention output."""
    MR: tl.constexpr = rows.shape[0]
    d = tl.arange(0, D)
    sidx = tl.arange(0, SB)
    mx = tl.full([MR], float("-inf"), tl.float32)
    den = tl.zeros([MR], tl.float32)
    acc = tl.zeros([MR, D], tl.float32)
    for s0 in range(0, nslot, SB):
        sl = slot0 + s0 + sidx
        sm = (s0 + sidx) < nslot
        lse = tl.load(plse_ptr + sl[:, None] * MP + rows[None, :], mask=sm[:, None], other=float("-inf"),
                      cache_modifier=".cg")
        o = tl.load(po_ptr + (sl[:, None, None] * MP + rows[None, :, None]) * D + d[None, None, :],
                    mask=sm[:, None, None], other=0.0, cache_modifier=".cg")
        new = tl.maximum(mx, tl.max(lse, 0))
        new_use = tl.where(new == float("-inf"), 0.0, new)
        scale = tl.exp2(mx - new_use)
        w = tl.exp2(lse - new_use[None, :])
        acc = acc * scale[:, None] + tl.sum(w[:, :, None] * o, 0)
        den = den * scale + tl.sum(w, 0)
        mx = new
    return acc / tl.where(den == 0.0, 1.0, den)[:, None]


@triton.jit
def _wide_gate(qkv_ptr, b, hp, rows, L: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr,
               M: tl.constexpr):
    """The gate rows of a wide merge (input data: loaded before the wait on the attention kernel)."""
    G: tl.constexpr = HQ // HKV
    QKVW: tl.constexpr = (2 * HQ + 2 * HKV) * D
    r_kvl = rows // M
    r_in = rows % M
    r_valid = r_in < G * L
    d = tl.arange(0, D)
    r_head = (hp * 2 + r_kvl) * G + r_in % G
    tok = b * L + r_in // G
    return tl.load(qkv_ptr + tok[:, None] * QKVW + ((HQ + 2 * HKV) * D) + r_head[:, None] * D + d[None, :],
                   mask=r_valid[:, None], other=0.0).to(tl.float32)


@triton.jit
def _merge_rows_s(po_ptr, plse_ptr, slot0, nslot, ss: tl.constexpr, soff, rows, MP: tl.constexpr, D: tl.constexpr,
                  SB: tl.constexpr):
    """_merge_rows over the strided partial slots (slot0 + k) ss + soff, k < nslot."""
    MR: tl.constexpr = rows.shape[0]
    d = tl.arange(0, D)
    sidx = tl.arange(0, SB)
    mx = tl.full([MR], float("-inf"), tl.float32)
    den = tl.zeros([MR], tl.float32)
    acc = tl.zeros([MR, D], tl.float32)
    for s0 in range(0, nslot, SB):
        sl = (slot0 + s0 + sidx) * ss + soff
        sm = (s0 + sidx) < nslot
        lse = tl.load(plse_ptr + sl[:, None] * MP + rows[None, :], mask=sm[:, None], other=float("-inf"),
                      cache_modifier=".cg")
        o = tl.load(po_ptr + (sl[:, None, None] * MP + rows[None, :, None]) * D + d[None, None, :],
                    mask=sm[:, None, None], other=0.0, cache_modifier=".cg")
        new = tl.maximum(mx, tl.max(lse, 0))
        new_use = tl.where(new == float("-inf"), 0.0, new)
        scale = tl.exp2(mx - new_use)
        w = tl.exp2(lse - new_use[None, :])
        acc = acc * scale[:, None] + tl.sum(w[:, :, None] * o, 0)
        den = den * scale + tl.sum(w, 0)
        mx = new
    return acc / tl.where(den == 0.0, 1.0, den)[:, None]


@triton.jit
def _merge_and_gate_s(po_ptr, plse_ptr, qkv_ptr, out_ptr, slot0, nslot, ss: tl.constexpr, soff, b, hp, rows, gate,
                      L: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr,
                      M: tl.constexpr, SB: tl.constexpr):
    """_merge_and_gate over strided partial slots (P64 = 6)."""
    G: tl.constexpr = HQ // HKV
    r_kvl = rows // M
    r_in = rows % M
    r_valid = r_in < G * L
    d = tl.arange(0, D)
    o = _merge_rows_s(po_ptr, plse_ptr, slot0, nslot, ss, soff, rows, 2 * M, D, SB)
    o = o * tl.rsqrt(tl.sum(o * o, 1) / D + 1e-5)[:, None]
    r_head = (hp * 2 + r_kvl) * G + r_in % G
    tok = b * L + r_in // G
    o = o * tl.sigmoid(gate)
    tl.store(out_ptr + tok[:, None] * (HQ * D) + r_head[:, None] * D + d[None, :], o.to(tl.bfloat16),
             mask=r_valid[:, None])


@triton.jit
def _merge_and_gate(po_ptr, plse_ptr, qkv_ptr, out_ptr, slot0, nslot, b, hp, rows, gate,
                    L: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr,
                    M: tl.constexpr, SB: tl.constexpr):
    """Merge partial slots [slot0, slot0 + nslot) for rows `rows` (of 2*M, KV-head-major) of
    (request b, KV-head pair hp), then rmsnorm(o) * sigmoid(gate) -> out."""
    G: tl.constexpr = HQ // HKV
    QKVW: tl.constexpr = (2 * HQ + 2 * HKV) * D
    r_kvl = rows // M
    r_in = rows % M
    r_valid = r_in < G * L
    d = tl.arange(0, D)
    o = _merge_rows(po_ptr, plse_ptr, slot0, nslot, rows, 2 * M, D, SB)
    o = o * tl.rsqrt(tl.sum(o * o, 1) / D + 1e-5)[:, None]
    r_head = (hp * 2 + r_kvl) * G + r_in % G
    tok = b * L + r_in // G
    o = o * tl.sigmoid(gate)
    tl.store(out_ptr + tok[:, None] * (HQ * D) + r_head[:, None] * D + d[None, :], o.to(tl.bfloat16),
             mask=r_valid[:, None])


@triton.jit
def _new_kv(qkv_ptr, cache_loc_ptr, kc_ptr, vc_ptr, invf_ptr, b, seq, kvh, k_scale, v_scale,
            L: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr, NB: tl.constexpr,
            HAS_ROPE: tl.constexpr):
    """The block's new keys/values of KV head kvh: normalized, RoPE'd, E4M3, stored to the cache."""
    QKVW: tl.constexpr = (2 * HQ + 2 * HKV) * D
    i = tl.arange(0, NB)
    d = tl.arange(0, D)
    imask = i < L
    off = (b * L + i)[:, None] * QKVW + (HQ + kvh) * D + d[None, :]
    k = tl.load(qkv_ptr + off, mask=imask[:, None], other=0.0).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(k * k, 1) / D + 1e-5)
    k = k * rstd[:, None]
    if HAS_ROPE:
        kp = tl.load(qkv_ptr + (off ^ 1), mask=imask[:, None], other=0.0).to(tl.float32) * rstd[:, None]
        ang = (seq + i).to(tl.float32)[:, None] * tl.load(invf_ptr + d // 2)[None, :]
        cs, sn = _cos_sin(ang)
        k = tl.where((d % 2 == 0)[None, :], k * cs - kp * sn, kp * sn + k * cs)
    k8 = (k / k_scale).to(tl.float8e4nv)
    v = tl.load(qkv_ptr + off + HKV * D, mask=imask[:, None], other=0.0).to(tl.float32)
    v8 = (v / v_scale).to(tl.float8e4nv)
    crow = tl.load(cache_loc_ptr + b * L + i, mask=imask, other=0)
    dst = crow[:, None] * (HKV * D) + kvh * D + d[None, :]
    tl.store(kc_ptr + dst, k8, mask=imask[:, None])
    tl.store(vc_ptr + dst, v8, mask=imask[:, None])
    return k8, v8


@triton.jit
def _store_partial(po_ptr, plse_ptr, slot, kvl, m_i, l_i, acc, v_scale, M: tl.constexpr, D: tl.constexpr):
    rows = tl.arange(0, M)
    d = tl.arange(0, D)
    l_safe = tl.where(l_i == 0.0, 1.0, l_i)
    tl.store(po_ptr + ((slot * 2 + kvl) * M + rows[:, None]) * D + d[None, :], acc * (v_scale / l_safe)[:, None])
    tl.store(plse_ptr + (slot * 2 + kvl) * M + rows, m_i + tl.log2(l_safe))


@triton.jit
def _units(seq_lens_ptr, U: tl.constexpr, UB: tl.constexpr, NHP: tl.constexpr, WINDOW: tl.constexpr, P: tl.constexpr,
           NEWW: tl.constexpr = 1, P64: tl.constexpr = 0):
    """Work units are (request, KV-head pair); unit u covers its attended cached tokens plus one
    slot for the block's new tokens. Returns per-unit token counts, exclusive starts, and the
    tokens per CTA when the concatenation is split evenly over P CTAs."""
    uidx = tl.arange(0, UB)
    umask = uidx < U
    seqv = tl.load(seq_lens_ptr + uidx // NHP, mask=umask, other=0)
    if WINDOW > 0:
        lov = tl.maximum(seqv - WINDOW + 1, 0)
    else:
        lov = seqv * 0
    if P64:   # (wide_c2p: shares in whole 64-token tiles from the page-aligned window start)
        nv = tl.where(umask, (seqv - (lov // 64) * 64 + 63) // 64 * 64 + NEWW, 0)
    else:
        nv = tl.where(umask, seqv - lov + NEWW, 0)
    cum = tl.cumsum(nv, 0)
    total = tl.sum(nv, 0)
    per = tl.cdiv(total, P)
    if P64:
        per = (per + 63) // 64 * 64
    return uidx, seqv, lov, nv, cum - nv, per, total


@triton.jit
def _ex2h(x):
    """2^x of fp16 values, returned as fp16 for the P V dot (on sm_90 this is still one MUFU op per element)."""
    return tl.inline_asm_elementwise("ex2.approx.f16x2 $0, $1;", "=r,r", [x], dtype=tl.float16, is_pure=True, pack=2)


@triton.jit
def _softmax_tile(s, ks, m_i, l_i, MASKED: tl.constexpr, EX2H: tl.constexpr):
    """Online-softmax step on log2-domain scores s (still to be multiplied by ks): returns
    (p as fp16, new max, alpha, new sum)."""
    if MASKED:
        m_new = tl.maximum(m_i, tl.max(s, 1) * ks)
        m_use = tl.where(m_new == float("-inf"), 0.0, m_new)
    else:
        m_new = tl.maximum(m_i, tl.max(s, 1) * ks)
        m_use = m_new
    alpha = tl.exp2(m_i - m_use)
    x = s * ks - m_use[:, None]
    if EX2H:
        p = _ex2h(x.to(tl.float16))
        # Row sums in fp16 (a per-row scale error cancels in the output RMSNorm; partial
        # weights use acc and l together).
        l_new = l_i * alpha + tl.sum(p, 1).to(tl.float32)
    else:
        pf = tl.exp2(x)
        l_new = l_i * alpha + tl.sum(pf, 1)
        p = pf.to(tl.float16)
    return p, m_new, alpha, l_new


@triton.jit
def _nunits(seq_lens_ptr, U: tl.constexpr, UB: tl.constexpr, L: tl.constexpr, NHP: tl.constexpr,
            WINDOW: tl.constexpr, P: tl.constexpr, NEWW: tl.constexpr = 1):
    """Narrow units are (request, block token, KV-head pair); unit u covers the cached tokens its
    query token attends, plus one slot for the block's new tokens. Returns per-unit token counts,
    exclusive starts, and tokens per CTA when the concatenation is split evenly over P CTAs."""
    uidx = tl.arange(0, UB)
    umask = uidx < U
    seqv = tl.load(seq_lens_ptr + uidx // (L * NHP), mask=umask, other=0)
    jv = (uidx // NHP) % L
    if WINDOW > 0:
        lov = tl.maximum(seqv + jv - WINDOW + 1, 0)
    else:
        lov = seqv * 0
    nv = tl.where(umask, seqv - lov + NEWW, 0)
    cum = tl.cumsum(nv, 0)
    total = tl.sum(nv, 0)
    per = tl.cdiv(total, P)
    return uidx, seqv, lov, nv, cum - nv, per, total


@triton.jit
def _narrow_gate(qkv_ptr, b, j, hp, rows, L: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr):
    """The gate rows of a narrow merge (input data: loaded before the wait on the attention kernel)."""
    G: tl.constexpr = HQ // HKV
    M: tl.constexpr = 2 * G
    QKVW: tl.constexpr = (2 * HQ + 2 * HKV) * D
    d = tl.arange(0, D)
    head = hp * M + rows
    tok = b * L + j
    return tl.load(qkv_ptr + tok * QKVW + (HQ + 2 * HKV) * D + head[:, None] * D + d[None, :]).to(tl.float32)


@triton.jit
def _merge_narrow(po_ptr, plse_ptr, qkv_ptr, out_ptr, slot0, nslot, b, j, hp, rows, gate,
                  L: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr, SB: tl.constexpr):
    """Merge partial slots [slot0, slot0 + nslot) of rows `rows` (of 2G: KV head, q head) of one
    narrow unit, then rmsnorm(o) * sigmoid(gate) -> out."""
    G: tl.constexpr = HQ // HKV
    M: tl.constexpr = 2 * G
    QKVW: tl.constexpr = (2 * HQ + 2 * HKV) * D
    d = tl.arange(0, D)
    o = _merge_rows(po_ptr, plse_ptr, slot0, nslot, rows, M, D, SB)
    o = o * tl.rsqrt(tl.sum(o * o, 1) / D + 1e-5)[:, None]
    head = hp * M + rows
    tok = b * L + j
    o = o * tl.sigmoid(gate)
    tl.store(out_ptr + tok * (HQ * D) + head[:, None] * D + d[None, :], o.to(tl.bfloat16))


@triton.jit
def _merge_narrow_kernel(po_ptr, plse_ptr, qkv_ptr, seq_lens_ptr, out_ptr,
                         L: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr,
                         WINDOW: tl.constexpr, U: tl.constexpr, UB: tl.constexpr, P: tl.constexpr,
                         MR: tl.constexpr, SB: tl.constexpr, PDL: tl.constexpr, NEWW: tl.constexpr = 1):
    NHP: tl.constexpr = HKV // 2
    u = tl.program_id(0)
    uidx, seqv, lov, nv, startv, per, total = _nunits(seq_lens_ptr, U, UB, L, NHP, WINDOW, P, NEWW)
    u_start = tl.sum(tl.where(uidx == u, startv, 0), 0)
    u_n = tl.sum(tl.where(uidx == u, nv, 0), 0)
    first = u_start // per
    nslot = (u_start + u_n - 1) // per - first + 1
    rows = tl.program_id(1) * MR + tl.arange(0, MR)
    gate = _narrow_gate(qkv_ptr, u // (L * NHP), (u // NHP) % L, u % NHP, rows, L, HQ, HKV, D)
    if PDL:
        tl.extra.cuda.gdc_wait()
    _merge_narrow(po_ptr, plse_ptr, qkv_ptr, out_ptr, u + first, nslot, u // (L * NHP), (u // NHP) % L, u % NHP,
                  rows, gate, L, HQ, HKV, D, SB)


@triton.jit
def _wide_q(qkv_ptr, invf_ptr, b, seq, head0, qscale,
            L: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr, M: tl.constexpr,
            HAS_ROPE: tl.constexpr, QFP8: tl.constexpr):
    """Normalized (RoPE'd) queries of one KV head's group: row r = (block token r // G, head head0 + r % G).
    FP16 with the softmax scale folded in, or (QFP8) E4M3 of the normalized query, as FA3 does."""
    G: tl.constexpr = HQ // HKV
    QKVW: tl.constexpr = (2 * HQ + 2 * HKV) * D
    rows = tl.arange(0, M)
    d = tl.arange(0, D)
    off = (b * L + rows // G)[:, None] * QKVW + (head0 + rows % G)[:, None] * D + d[None, :]
    q = tl.load(qkv_ptr + off).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(q * q, 1) / D + 1e-5)
    q = q * rstd[:, None]
    if HAS_ROPE:
        qp = tl.load(qkv_ptr + (off ^ 1)).to(tl.float32) * rstd[:, None]
        cs, sn = _cos_sin((seq + rows // G).to(tl.float32)[:, None] * tl.load(invf_ptr + d // 2)[None, :])
        q = tl.where((d % 2 == 0)[None, :], q * cs - qp * sn, qp * sn + q * cs)
    if QFP8:
        return q.to(tl.float8e4nv)
    else:
        return (q * qscale).to(tl.float16)


@triton.jit
def _wide_tile(q, k, v, m_i, l_i, acc, f, valid, MASKED: tl.constexpr, QFP8: tl.constexpr, EX2H: tl.constexpr):
    if QFP8:
        s = tl.dot(q, tl.trans(k))
    else:
        s = tl.dot(q, tl.trans(k.to(tl.float16)))
    if MASKED:
        s = tl.where(valid, s, float("-inf"))
    p, m_new, alpha, l_i = _softmax_tile(s, f, m_i, l_i, MASKED, EX2H)
    acc = acc * alpha[:, None] + tl.dot(p, v.to(tl.float16))
    return m_new, l_i, acc


@triton.jit
def _wide_tile2(q0, q1, k0, k1, v0, v1, m0, l0, a0, m1, l1, a1, f, valid,
                MASKED: tl.constexpr, QFP8: tl.constexpr, EX2H: tl.constexpr):
    """Both KV heads of a tile, interleaved: both QK dots, then both softmaxes, then both PV dots."""
    if QFP8:
        s0 = tl.dot(q0, tl.trans(k0))
        s1 = tl.dot(q1, tl.trans(k1))
    else:
        s0 = tl.dot(q0, tl.trans(k0.to(tl.float16)))
        s1 = tl.dot(q1, tl.trans(k1.to(tl.float16)))
    if MASKED:
        s0 = tl.where(valid, s0, float("-inf"))
        s1 = tl.where(valid, s1, float("-inf"))
    p0, m0n, al0, l0 = _softmax_tile(s0, f, m0, l0, MASKED, EX2H)
    p1, m1n, al1, l1 = _softmax_tile(s1, f, m1, l1, MASKED, EX2H)
    a0 = a0 * al0[:, None] + tl.dot(p0, v0.to(tl.float16))
    a1 = a1 * al1[:, None] + tl.dot(p1, v1.to(tl.float16))
    return m0n, l0, a0, m1n, l1, a1


@triton.jit
def _wide_kv(kc_ptr, vc_ptr, pt_ptr, b, pt_stride, t, tmask, col0,
             HKV: tl.constexpr, D: tl.constexpr, PAGE: tl.constexpr, MASKED: tl.constexpr):
    if MASKED:
        if PAGE == 1:
            kv_row = tl.load(pt_ptr + b * pt_stride + t, mask=tmask, other=0).to(tl.int64)
        else:
            kv_row = tl.load(pt_ptr + b * pt_stride + t // PAGE, mask=tmask, other=0).to(tl.int64) * PAGE + t % PAGE
        off = kv_row[:, None] * (HKV * D) + col0[None, :]
        k0 = tl.load(kc_ptr + off, mask=tmask[:, None], other=0.0)
        k1 = tl.load(kc_ptr + off + D, mask=tmask[:, None], other=0.0)
        v0 = tl.load(vc_ptr + off, mask=tmask[:, None], other=0.0)
        v1 = tl.load(vc_ptr + off + D, mask=tmask[:, None], other=0.0)
    else:
        if PAGE == 1:
            kv_row = tl.load(pt_ptr + b * pt_stride + t).to(tl.int64)
        else:
            kv_row = tl.load(pt_ptr + b * pt_stride + t // PAGE).to(tl.int64) * PAGE + t % PAGE
        off = kv_row[:, None] * (HKV * D) + col0[None, :]
        k0 = tl.load(kc_ptr + off)
        k1 = tl.load(kc_ptr + off + D)
        v0 = tl.load(vc_ptr + off)
        v1 = tl.load(vc_ptr + off + D)
    return k0, k1, v0, v1


@triton.jit
def _wide_kernel(qkv_ptr, seq_lens_ptr, cache_loc_ptr, pt_ptr, kc_ptr, vc_ptr, ks_ptr, vs_ptr, invf_ptr,
                 po_ptr, plse_ptr, cnt_ptr, out_ptr,
                 pt_stride, qscale,
                 L: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr,
                 PAGE: tl.constexpr, WINDOW: tl.constexpr, HAS_ROPE: tl.constexpr,
                 U: tl.constexpr, UB: tl.constexpr, P: tl.constexpr,
                 BN: tl.constexpr, NB_NEW: tl.constexpr,
                 FUSE_MERGE: tl.constexpr, SB: tl.constexpr, MR: tl.constexpr, QFP8: tl.constexpr,
                 EX2H: tl.constexpr, PDL: tl.constexpr, IL: tl.constexpr):
    """Units are (request, KV-head pair) with all G * L query rows of each KV head (M = G * L)."""
    G: tl.constexpr = HQ // HKV
    M: tl.constexpr = G * L
    NHP: tl.constexpr = HKV // 2
    if PDL:
        tl.extra.cuda.gdc_launch_dependents()
    c = tl.program_id(0)
    uidx, seqv, lov, nv, startv, per, total = _units(seq_lens_ptr, U, UB, NHP, WINDOW, P)
    g0 = c * per
    g1 = tl.minimum(g0 + per, total)
    u = tl.sum((startv + nv <= g0).to(tl.int32), 0)
    ks = tl.load(ks_ptr)
    vs = tl.load(vs_ptr)
    if QFP8:
        f = ks * qscale
    else:
        f = ks
    rows = tl.arange(0, M)
    r_j = rows // G
    d = tl.arange(0, D)
    while g0 < g1:
        u_start = tl.sum(tl.where(uidx == u, startv, 0), 0)
        u_n = tl.sum(tl.where(uidx == u, nv, 0), 0)
        seq = tl.sum(tl.where(uidx == u, seqv, 0), 0)
        lo = tl.sum(tl.where(uidx == u, lov, 0), 0)
        b = u // NHP
        hp = u % NHP
        seg_end = tl.minimum(g1, u_start + u_n)
        start = lo + (g0 - u_start)
        end = tl.minimum(lo + (seg_end - u_start), seq)   # cached tokens only
        q0 = _wide_q(qkv_ptr, invf_ptr, b, seq, hp * 2 * G, qscale, L, HQ, HKV, D, M, HAS_ROPE, QFP8)
        q1 = _wide_q(qkv_ptr, invf_ptr, b, seq, (hp * 2 + 1) * G, qscale, L, HQ, HKV, D, M, HAS_ROPE, QFP8)
        m0 = tl.full([M], float("-inf"), tl.float32)
        l0 = tl.zeros([M], tl.float32)
        a0 = tl.zeros([M, D], tl.float32)
        m1 = tl.full([M], float("-inf"), tl.float32)
        l1 = tl.zeros([M], tl.float32)
        a1 = tl.zeros([M, D], tl.float32)
        col0 = hp * 2 * D + d
        # Window edge: rows of later block tokens start later; only the segment's first tile can
        # hold keys some rows must not see.
        if WINDOW > 0:
            head_tile = (start - lo < L - 1) & (start < end)
        else:
            head_tile = start < 0
        if head_tile:
            t = start + tl.arange(0, BN)
            tmask = t < end
            k0, k1, v0, v1 = _wide_kv(kc_ptr, vc_ptr, pt_ptr, b, pt_stride, t, tmask, col0, HKV, D, PAGE, True)
            valid = tmask[None, :] & (t[None, :] >= (seq + r_j - WINDOW + 1)[:, None])
            m0, l0, a0 = _wide_tile(q0, k0, v0, m0, l0, a0, f, valid, True, QFP8, EX2H)
            m1, l1, a1 = _wide_tile(q1, k1, v1, m1, l1, a1, f, valid, True, QFP8, EX2H)
            start = tl.minimum(start + BN, end)
        n_full = (end - start) // BN
        for it in range(n_full):
            t = start + it * BN + tl.arange(0, BN)
            k0, k1, v0, v1 = _wide_kv(kc_ptr, vc_ptr, pt_ptr, b, pt_stride, t, t < end, col0, HKV, D, PAGE, False)
            if IL:
                m0, l0, a0, m1, l1, a1 = _wide_tile2(q0, q1, k0, k1, v0, v1, m0, l0, a0, m1, l1, a1, f, None,
                                                     False, QFP8, EX2H)
            else:
                m0, l0, a0 = _wide_tile(q0, k0, v0, m0, l0, a0, f, None, False, QFP8, EX2H)
                m1, l1, a1 = _wide_tile(q1, k1, v1, m1, l1, a1, f, None, False, QFP8, EX2H)
        t0 = start + n_full * BN
        if t0 < end:
            t = t0 + tl.arange(0, BN)
            tmask = t < end
            k0, k1, v0, v1 = _wide_kv(kc_ptr, vc_ptr, pt_ptr, b, pt_stride, t, tmask, col0, HKV, D, PAGE, True)
            valid = tmask[None, :]
            m0, l0, a0 = _wide_tile(q0, k0, v0, m0, l0, a0, f, valid, True, QFP8, EX2H)
            m1, l1, a1 = _wide_tile(q1, k1, v1, m1, l1, a1, f, valid, True, QFP8, EX2H)

        if seg_end == u_start + u_n:
            i = tl.arange(0, NB_NEW)
            valid = (i[None, :] < L) & (i[None, :] <= r_j[:, None])
            k8, v8 = _new_kv(qkv_ptr, cache_loc_ptr, kc_ptr, vc_ptr, invf_ptr, b, seq, hp * 2, ks, vs,
                             L, HQ, HKV, D, NB_NEW, HAS_ROPE)
            m0, l0, a0 = _wide_tile(q0, k8, v8, m0, l0, a0, f, valid, True, QFP8, EX2H)
            k8, v8 = _new_kv(qkv_ptr, cache_loc_ptr, kc_ptr, vc_ptr, invf_ptr, b, seq, hp * 2 + 1, ks, vs,
                             L, HQ, HKV, D, NB_NEW, HAS_ROPE)
            m1, l1, a1 = _wide_tile(q1, k8, v8, m1, l1, a1, f, valid, True, QFP8, EX2H)

        slot = u + c
        _store_partial(po_ptr, plse_ptr, slot, 0, m0, l0, a0, vs, M, D)
        _store_partial(po_ptr, plse_ptr, slot, 1, m1, l1, a1, vs, M, D)
        if FUSE_MERGE:
            first = u_start // per
            nslot = (u_start + u_n - 1) // per - first + 1
            tl.debug_barrier()
            done = tl.atomic_add(cnt_ptr + u, 1, sem="acq_rel", scope="gpu")
            if done == nslot - 1:
                tl.store(cnt_ptr + u, 0)
                for r0 in tl.static_range(0, 2 * M, MR):
                    _merge_and_gate(po_ptr, plse_ptr, qkv_ptr, out_ptr, u + first, nslot, b, hp,
                                    r0 + tl.arange(0, MR),
                                    _wide_gate(qkv_ptr, b, hp, r0 + tl.arange(0, MR), L, HQ, HKV, D, M),
                                    L, HQ, HKV, D, M, SB)
        g0 = seg_end
        u += 1


@triton.jit
def _merge_wide_kernel(po_ptr, plse_ptr, qkv_ptr, seq_lens_ptr, out_ptr,
                       L: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr,
                       WINDOW: tl.constexpr, U: tl.constexpr, UB: tl.constexpr, P: tl.constexpr,
                       MR: tl.constexpr, SB: tl.constexpr, PDL: tl.constexpr, NEWW: tl.constexpr = 1,
                       P64: tl.constexpr = 0):
    NHP: tl.constexpr = HKV // 2
    M: tl.constexpr = (HQ // HKV) * L
    u = tl.program_id(0)
    if P64 == 6:   # (wide_c2t, share slots over requests: virtual CTA = slot x NHP + head pair; strided partials)
        uidx, seqv, lov, nv, startv, per, total = _units(seq_lens_ptr, U // NHP, UB, 1, WINDOW, P // NHP, NEWW, P64)
        u_start = tl.sum(tl.where(uidx == u // NHP, startv, 0), 0)
        u_n = tl.sum(tl.where(uidx == u // NHP, nv, 0), 0)
    else:
        uidx, seqv, lov, nv, startv, per, total = _units(seq_lens_ptr, U, UB, NHP, WINDOW, P, NEWW, P64)
        u_start = tl.sum(tl.where(uidx == u, startv, 0), 0)
        u_n = tl.sum(tl.where(uidx == u, nv, 0), 0)
    if P64 == 6:
        first = u_start // per
        nslot = (u_start + u_n - 1) // per - first + 1
    elif P64 == 5:   # (wide_c2t, one partial per (unit, CTA): CTA shares of 2 per)
        first = u_start // (2 * per)
        nslot = (u_start + u_n - 1) // (2 * per) - first + 1
    else:
        first = u_start // per
        nslot = (u_start + u_n - 1) // per - first + 1
    rows = tl.program_id(1) * MR + tl.arange(0, MR)
    gate = _wide_gate(qkv_ptr, u // NHP, u % NHP, rows, L, HQ, HKV, D, M)
    if PDL:
        tl.extra.cuda.gdc_wait()
    if P64 == 6:
        _merge_and_gate_s(po_ptr, plse_ptr, qkv_ptr, out_ptr, u // NHP + first, nslot, NHP, u % NHP, u // NHP, u % NHP,
                          rows, gate, L, HQ, HKV, D, M, SB)
    else:
        _merge_and_gate(po_ptr, plse_ptr, qkv_ptr, out_ptr, u + first, nslot, u // NHP, u % NHP, rows, gate,
                        L, HQ, HKV, D, M, SB)


@triton.jit
def _kv_tile(pt_ptr, kc_ptr, vc_ptr, b, pt_stride, t, tmask, col0, HKV: tl.constexpr, D: tl.constexpr,
             PAGE: tl.constexpr, MASKED: tl.constexpr):
    """K and V rows [len(t), 2D] (one KV-head pair) of request b's cache positions t."""
    if MASKED:
        if PAGE == 1:
            kv_row = tl.load(pt_ptr + b * pt_stride + t, mask=tmask, other=0).to(tl.int64)
        else:
            kv_row = tl.load(pt_ptr + b * pt_stride + t // PAGE, mask=tmask, other=0).to(tl.int64) * PAGE + t % PAGE
        off = kv_row[:, None] * (HKV * D) + col0[None, :]
        k = tl.load(kc_ptr + off, mask=tmask[:, None], other=0.0)
        v = tl.load(vc_ptr + off, mask=tmask[:, None], other=0.0)
    else:
        if PAGE == 1:
            kv_row = tl.load(pt_ptr + b * pt_stride + t).to(tl.int64)
        else:
            kv_row = tl.load(pt_ptr + b * pt_stride + t // PAGE).to(tl.int64) * PAGE + t % PAGE
        off = kv_row[:, None] * (HKV * D) + col0[None, :]
        k = tl.load(kc_ptr + off)
        v = tl.load(vc_ptr + off)
    return k, v


@triton.jit
def _static_kernel(qkv_ptr, seq_lens_ptr, cache_loc_ptr, pt_ptr, kc_ptr, vc_ptr, ks_ptr, vs_ptr, invf_ptr,
                   po_ptr, plse_ptr, cnt_ptr, out_ptr,
                   pt_stride, qscale,
                   L: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr,
                   PAGE: tl.constexpr, WINDOW: tl.constexpr, HAS_ROPE: tl.constexpr,
                   S: tl.constexpr, BN: tl.constexpr, ONESHOT: tl.constexpr, NB_NEW: tl.constexpr, NEWFIRST: tl.constexpr,
                   SEPNEW: tl.constexpr,
                   FUSE_MERGE: tl.constexpr, SB: tl.constexpr, EX2H: tl.constexpr, PDL: tl.constexpr):
    """Narrow units (request, block token, KV-head pair), each split into S equal slices of its
    attended cached range; CTA c takes slice c % S of unit c // S, and slice 0 also attends the
    block's new tokens (and the unit of block token 0 stores them to the cache). ONESHOT: a slice
    fits in one BN-token tile, loaded in one round."""
    G: tl.constexpr = HQ // HKV
    M: tl.constexpr = 2 * G
    C: tl.constexpr = 2 * D
    NHP: tl.constexpr = HKV // 2
    QKVW: tl.constexpr = (2 * HQ + 2 * HKV) * D
    if PDL:
        tl.extra.cuda.gdc_launch_dependents()
    c = tl.program_id(0)
    SN: tl.constexpr = S + SEPNEW          # CTAs per unit (SEPNEW: one more, for the new block only)
    u = c // SN
    sl = c % SN
    b = u // (L * NHP)
    j = (u // NHP) % L
    hp = u % NHP
    rows = tl.arange(0, M)
    cols = tl.arange(0, C)
    r_kv = rows // G
    c_kv = cols // D
    c_d = cols % D
    col0 = hp * C + cols
    # Everything that does not depend on the request's length is loaded first.
    seq = tl.load(seq_lens_ptr + b)
    qmask = r_kv[:, None] == c_kv[None, :]
    q_off = (b * L + j) * QKVW + (hp * M + rows)[:, None] * D + c_d[None, :]
    qf = tl.load(qkv_ptr + q_off, mask=qmask, other=0.0).to(tl.float32)
    if HAS_ROPE:
        invf2 = tl.load(invf_ptr + tl.arange(0, D // 2))         # one frequency per (even, odd) dim pair
    i = tl.arange(0, NB_NEW)
    imask = (i < L) & (sl == 0)
    n_off = (b * L + i)[:, None] * QKVW + (HQ * D + hp * C) + cols[None, :]
    kn = tl.load(qkv_ptr + n_off, mask=imask[:, None], other=0.0)
    vn = tl.load(qkv_ptr + n_off + HKV * D, mask=imask[:, None], other=0.0)
    crow = tl.load(cache_loc_ptr + b * L + i, mask=imask & (j == 0), other=0)
    ks = tl.load(ks_ptr)
    vs = tl.load(vs_ptr)
    if WINDOW > 0:
        lo = tl.maximum(seq + j - WINDOW + 1, 0)
    else:
        lo = seq * 0
    n_u = seq - lo
    per = tl.maximum(tl.cdiv(n_u, S), 1)
    if SEPNEW:
        start = lo + (sl - 1) * per
        end = tl.where(sl == 0, start, tl.minimum(start + per, seq))
    else:
        start = lo + sl * per
        end = tl.minimum(start + per, seq)
    if (start < end) | (sl == 0):
        if ONESHOT:
            t = start + tl.arange(0, BN)
            tmask = t < end
            k, v = _kv_tile(pt_ptr, kc_ptr, vc_ptr, b, pt_stride, t, tmask, col0, HKV, D, PAGE, True)
        rstd = tl.rsqrt(tl.sum(qf * qf, 1) / D + 1e-5)
        qf = qf * rstd[:, None]
        if HAS_ROPE:
            # rotate (even, odd) dim pairs; one angle per pair frequency (all rows share the position)
            cs, sn = _cos_sin((seq + j).to(tl.float32) * invf2)
            qe, qo = tl.split(tl.reshape(qf, [M, 2, D // 2, 2]))
            qf = tl.reshape(tl.join(qe * cs[None, None, :] - qo * sn[None, None, :],
                                    qe * sn[None, None, :] + qo * cs[None, None, :]), [M, C])
        q = (qf * qscale).to(tl.float16)
        m_i = tl.full([M], float("-inf"), tl.float32)
        l_i = tl.zeros([M], tl.float32)
        acc = tl.zeros([M, C], tl.float32)
        if NEWFIRST:
            if sl == 0:
                # The block's own tokens 0..j (both KV heads of the pair).
                kn3 = tl.reshape(kn.to(tl.float32), [NB_NEW, 2, D])
                krs = tl.rsqrt(tl.sum(kn3 * kn3, 2) / D + 1e-5)
                knf = tl.reshape(kn3 * krs[:, :, None], [NB_NEW, C])
                if HAS_ROPE:
                    csn, snn = _cos_sin((seq + i).to(tl.float32)[:, None] * invf2[None, :])   # [NB_NEW, D / 2]
                    ke, ko = tl.split(tl.reshape(knf, [NB_NEW, 2, D // 2, 2]))
                    knf = tl.reshape(tl.join(ke * csn[:, None, :] - ko * snn[:, None, :],
                                             ke * snn[:, None, :] + ko * csn[:, None, :]), [NB_NEW, C])
                k8 = (knf / ks).to(tl.float8e4nv)
                v8 = (vn.to(tl.float32) / vs).to(tl.float8e4nv)
                if j == 0:
                    dst = crow[:, None] * (HKV * D) + col0[None, :]
                    tl.store(kc_ptr + dst, k8, mask=imask[:, None])
                    tl.store(vc_ptr + dst, v8, mask=imask[:, None])
                s_n = tl.dot(q, tl.trans(k8.to(tl.float16)))
                s_n = tl.where((i <= j)[None, :], s_n, float("-inf"))
                p_n, m_new, alpha, l_i = _softmax_tile(s_n, ks, m_i, l_i, True, EX2H)
                acc = acc * alpha[:, None] + tl.dot(p_n, v8.to(tl.float16))
                m_i = m_new

        if ONESHOT:
            s = tl.dot(q, tl.trans(k.to(tl.float16)))
            s = tl.where(tmask[None, :], s, float("-inf"))
            p, m_i, alpha, l_i = _softmax_tile(s, ks, m_i, l_i, True, EX2H)
            acc = acc * alpha[:, None] + tl.dot(p, v.to(tl.float16))
        else:
            n_full = (end - start) // BN
            for it in range(n_full):
                t = start + it * BN + tl.arange(0, BN)
                k_l, v_l = _kv_tile(pt_ptr, kc_ptr, vc_ptr, b, pt_stride, t, t < end, col0, HKV, D, PAGE, False)
                s_l = tl.dot(q, tl.trans(k_l.to(tl.float16)))
                p_l, m_new, alpha, l_i = _softmax_tile(s_l, ks, m_i, l_i, False, EX2H)
                acc = acc * alpha[:, None] + tl.dot(p_l, v_l.to(tl.float16))
                m_i = m_new
            t0 = start + n_full * BN
            if t0 < end:
                t = t0 + tl.arange(0, BN)
                tmask = t < end
                k_t, v_t = _kv_tile(pt_ptr, kc_ptr, vc_ptr, b, pt_stride, t, tmask, col0, HKV, D, PAGE, True)
                s_t = tl.dot(q, tl.trans(k_t.to(tl.float16)))
                s_t = tl.where(tmask[None, :], s_t, float("-inf"))
                p_t, m_new, alpha, l_i = _softmax_tile(s_t, ks, m_i, l_i, True, EX2H)
                acc = acc * alpha[:, None] + tl.dot(p_t, v_t.to(tl.float16))
                m_i = m_new

        if not NEWFIRST:
            if sl == 0:
                # The block's own tokens 0..j (both KV heads of the pair).
                kn3 = tl.reshape(kn.to(tl.float32), [NB_NEW, 2, D])
                krs = tl.rsqrt(tl.sum(kn3 * kn3, 2) / D + 1e-5)
                knf = tl.reshape(kn3 * krs[:, :, None], [NB_NEW, C])
                if HAS_ROPE:
                    csn, snn = _cos_sin((seq + i).to(tl.float32)[:, None] * invf2[None, :])   # [NB_NEW, D / 2]
                    ke, ko = tl.split(tl.reshape(knf, [NB_NEW, 2, D // 2, 2]))
                    knf = tl.reshape(tl.join(ke * csn[:, None, :] - ko * snn[:, None, :],
                                             ke * snn[:, None, :] + ko * csn[:, None, :]), [NB_NEW, C])
                k8 = (knf / ks).to(tl.float8e4nv)
                v8 = (vn.to(tl.float32) / vs).to(tl.float8e4nv)
                if j == 0:
                    dst = crow[:, None] * (HKV * D) + col0[None, :]
                    tl.store(kc_ptr + dst, k8, mask=imask[:, None])
                    tl.store(vc_ptr + dst, v8, mask=imask[:, None])
                s_n = tl.dot(q, tl.trans(k8.to(tl.float16)))
                s_n = tl.where((i <= j)[None, :], s_n, float("-inf"))
                p_n, m_new, alpha, l_i = _softmax_tile(s_n, ks, m_i, l_i, True, EX2H)
                acc = acc * alpha[:, None] + tl.dot(p_n, v8.to(tl.float16))
                m_i = m_new

        l_safe = tl.where(l_i == 0.0, 1.0, l_i)
        o3 = tl.reshape(acc * (vs / l_safe)[:, None], [M, 2, D])
        o = tl.sum(tl.where((tl.arange(0, 2)[None, :] == r_kv[:, None])[:, :, None], o3, 0.0), 1)
        d = tl.arange(0, D)
        tl.store(po_ptr + (c * M + rows[:, None]) * D + d[None, :], o)
        tl.store(plse_ptr + c * M + rows, m_i + tl.log2(l_safe))
        if FUSE_MERGE:
            nslot = tl.maximum(tl.cdiv(n_u, per) + SEPNEW, 1)
            tl.debug_barrier()
            done = tl.atomic_add(cnt_ptr + u, 1, sem="acq_rel", scope="gpu")
            if done == nslot - 1:
                tl.store(cnt_ptr + u, 0)
                _merge_narrow(po_ptr, plse_ptr, qkv_ptr, out_ptr, u * SN, nslot, b, j, hp, rows,
                              _narrow_gate(qkv_ptr, b, j, hp, rows, L, HQ, HKV, D), L, HQ, HKV, D, SB)


@triton.jit
def _merge_static_kernel(po_ptr, plse_ptr, qkv_ptr, seq_lens_ptr, out_ptr,
                         L: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr,
                         WINDOW: tl.constexpr, S: tl.constexpr, SEPNEW: tl.constexpr, MR: tl.constexpr, SB: tl.constexpr,
                         PDL: tl.constexpr, UPC: tl.constexpr = 1, ILV: tl.constexpr = 0):
    G: tl.constexpr = HQ // HKV
    M: tl.constexpr = 2 * G
    NHP: tl.constexpr = HKV // 2
    QKVW: tl.constexpr = (2 * HQ + 2 * HKV) * D
    u = tl.program_id(0)
    b = u // (L * NHP)
    j = (u // NHP) % L
    hp = u % NHP
    rows = tl.program_id(1) * MR + tl.arange(0, MR)
    d = tl.arange(0, D)
    head = hp * M + rows
    tok = b * L + j
    gate = tl.load(qkv_ptr + tok * QKVW + (HQ + 2 * HKV) * D + head[:, None] * D + d[None, :]).to(tl.float32)
    seq = tl.load(seq_lens_ptr + b)
    if WINDOW > 0:
        # the slices follow the window of the first unit of the unit's group of UPC (narrow_os)
        lo = tl.maximum(seq + (j // UPC) * UPC - WINDOW + 1, 0)
    else:
        lo = seq * 0
    n_u = seq - lo
    if ILV:
        nslot = tl.maximum(tl.minimum(tl.cdiv(n_u, 64), S) + SEPNEW, 1)
    else:
        nslot = tl.maximum(tl.cdiv(n_u, tl.maximum(tl.cdiv(n_u, S), 1)) + SEPNEW, 1)
    if PDL:
        tl.extra.cuda.gdc_wait()
    o = _merge_rows(po_ptr, plse_ptr, u * (S + SEPNEW), nslot, rows, M, D, SB)
    o = o * tl.rsqrt(tl.sum(o * o, 1) / D + 1e-5)[:, None]
    o = o * tl.sigmoid(gate)
    tl.store(out_ptr + tok * (HQ * D) + head[:, None] * D + d[None, :], o.to(tl.bfloat16))


CUDA_WS2_SRC = r'''
// Wide verify attention: one CTA = (request b, KV-head pair hp) x one slice of its cached range.
// Two warpgroups: warpgroup w handles KV head 2*hp + w with its 64 query rows (8 block tokens x 8 q heads),
// row r = token (r / 8), q head (r % 8). QK^T on FP8 wgmma (queries in registers), P V on FP16 wgmma with
// P in registers and V converted to a swizzled FP16 tile in shared memory.
#define INFINITY __int_as_float(0x7f800000)
typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;

#ifndef NST
#define NST 4            // cp.async stages
#endif
#define BN 64            // tokens per tile
#define NPW 4            // producer warps
#ifndef NCW
#define NCW 2            // consumer warpgroups: 2 (one per KV head) or 4 (two per head, alternate tiles)
#endif
#define VDB 1            // converted-V buffers per warpgroup
#ifndef FP8PV
#define FP8PV (NCW == 2)  // P V on FP8 wgmma (E4M3 P, V^T by ldmatrix.trans; row sums from ones rows of V^T)
#endif
#define NACC (FP8PV ? 36 : 32)   // accumulator registers per thread (FP8 P V: + the row-sum columns)
#if FP8PV
#define PSH 8.f          // P scale 2^PSH: a row's running max maps to 256 (E4M3 P in [0, 256], as FA3's FP8 path)
#else
#define PSH 0.f
#endif
#ifndef HOIST
#define HOIST 0          // consumers issue the query / new-token loads before waiting on seq_lens
#endif
#ifndef CREG
#define CREG 104         // consumer registers after setmaxnreg (NPW == 4)
#endif
#ifndef PREG
#define PREG 32
#endif
#define D 64

struct Params {
    const u16* qkv;          // bf16 [B, L, QKVW]
    const int* seq_lens;     // [B]
    const long long* cache_loc;  // [B*L]
    const int* page_table;   // [B, pt_stride]
    unsigned char* k_cache;  // fp8 rows of HKV*64
    unsigned char* v_cache;
    const float* k_scale;
    const float* v_scale;
    const float* inv_freq;   // [32]
    float* po;               // [slots, 2*M, 64]
    float* plse;             // [slots, 2*M]
    int pt_stride;
    float qscale;            // qk_scale * sm_scale * log2(e)
    int L, HQ, HKV, page, window, has_rope, S;
};

__device__ __forceinline__ u32 smem_u32(const void* p) {
    return (u32)__cvta_generic_to_shared(p);
}
__device__ __forceinline__ void cp_async16(u32 dst, const void* src, bool pred) {
    int sz = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(sz));
}
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N)); }
__device__ __forceinline__ void wg_bar(int id) { asm volatile("bar.sync %0, 128;\n" :: "r"(id)); }
// ping-pong of the two warpgroups of a tile parity over the tensor core (as in wide_bal): warpgroup (head w,
// parity p) runs its GEMM phase between bar.sync 8 + 2p + w and bar.arrive 8 + 2p + (1 - w)
#ifndef WPP
#define WPP (NCW == 2)
#endif
__device__ __forceinline__ void wpp_sync(int par, int wg) { if (WPP) asm volatile("bar.sync %0, 256;\n" :: "r"(8 + 2 * par + wg) : "memory"); }
__device__ __forceinline__ void wpp_arrive(int par, int wg) { if (WPP) asm volatile("bar.arrive %0, 256;\n" :: "r"(9 + 2 * par - wg) : "memory"); }

__device__ __forceinline__ float bf16_to_f(u16 x) { return __uint_as_float(((u32)x) << 16); }
__device__ __forceinline__ u16 f2e4m3x2(float lo, float hi) {
    u16 r; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(r) : "f"(hi), "f"(lo)); return r;
}
__device__ __forceinline__ u32 e4m3x2_to_f16x2(u16 x) {
    u32 r; asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(r) : "h"(x)); return r;
}
__device__ __forceinline__ void e4m3x4_to_f16x4(u32 w, u32& lo, u32& hi) {
    asm("{\n.reg .b16 l, h;\nmov.b32 {l, h}, %2;\ncvt.rn.f16x2.e4m3x2 %0, l;\ncvt.rn.f16x2.e4m3x2 %1, h;\n}\n"
        : "=r"(lo), "=r"(hi) : "r"(w));
}
__device__ __forceinline__ u32 hadd2(u32 a, u32 b) { u32 r; asm("add.rn.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(b)); return r; }
__device__ __forceinline__ float h2f_lo(u32 x) {
    float r; asm("{\n.reg .b16 l, h;\nmov.b32 {l, h}, %1;\ncvt.f32.f16 %0, l;\n}\n" : "=f"(r) : "r"(x)); return r;
}
__device__ __forceinline__ float h2f_hi(u32 x) {
    float r; asm("{\n.reg .b16 l, h;\nmov.b32 {l, h}, %1;\ncvt.f32.f16 %0, h;\n}\n" : "=f"(r) : "r"(x)); return r;
}
__device__ __forceinline__ u32 f2_to_f16x2(float lo, float hi) {
    u32 r; asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo)); return r;
}
__device__ __forceinline__ float ex2(float x) { float r; asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x)); return r; }
__device__ __forceinline__ float fast_cos(float x) { float r; asm("cos.approx.f32 %0, %1;\n" : "=f"(r) : "f"(x)); return r; }
__device__ __forceinline__ float fast_sin(float x) { float r; asm("sin.approx.f32 %0, %1;\n" : "=f"(r) : "f"(x)); return r; }
__device__ __forceinline__ void cos_sin(float ang, float& c, float& s) {
    float k = rintf(ang * 0.15915494309189535f);
    float r = fmaf(k, -6.28125f, ang);
    r = fmaf(k, -0.0019353071693331003f, r);
    r = fmaf(k, -1.0253131677018246e-11f, r);
    c = fast_cos(r); s = fast_sin(r);
}

// wgmma descriptors
__device__ __forceinline__ u64 desc_encode(u32 x) { return (u64)((x & 0x3FFFF) >> 4); }
// MN-major 128B swizzle: rows of 128 B, 8-row atoms of 1024 B (SBO), LBO unused for a single atom.
__device__ __forceinline__ u64 make_desc_sw128(u32 addr) {
    return desc_encode(addr) | (desc_encode(16) << 16) | (desc_encode(1024) << 32) | (1ull << 62);
}

__device__ __forceinline__ void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void wgmma_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory"); }

// S[64 x 64] (+)= A[64 x 32] (e4m3, registers) * B[64 tokens x 32] (e4m3, smem K-major)
__device__ __forceinline__ void wgmma_qk(float (&d)[32], const u32 (&a)[4], u64 desc, int scale_d) {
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
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
}
// S16[64 x 16] = A[64 x 32] (e4m3, registers) * B[16 tokens x 32]
__device__ __forceinline__ void wgmma_qk16(float (&d)[8], const u32 (&a)[4], u64 desc, int scale_d) {
    asm volatile(
    "{\n.reg .pred p;\nsetp.ne.b32 p, %13, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 "
    "{%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, p, 1, 1;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
}
// O[64 x 64] += P[64 x 16] (f16, registers) * V[16 tokens x 64] (f16, smem MN-major SW128)
__device__ __forceinline__ void wgmma_pv(float (&d)[NACC], const u32 (&a)[4], u64 desc) {
    asm volatile(
    "{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
    "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
    "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
    "{%32, %33, %34, %35}, %36, p, 1, 1, 1;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
      "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
      "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
      "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}

// S[64 x 64] (+)= Q[64 x 32] (e4m3, smem K-major 64B swizzle) * B[64 tokens x 32] (e4m3, smem K-major)
__device__ __forceinline__ void wgmma_qk_ss(float (&d)[32], u64 adesc, u64 bdesc, int scale_d) {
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
    : "l"(adesc), "l"(bdesc), "r"(scale_d));
}
__device__ __forceinline__ void wgmma_qk16_ss(float (&d)[8], u64 adesc, u64 bdesc, int scale_d) {
    asm volatile(
    "{\n.reg .pred p;\nsetp.ne.b32 p, %10, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 "
    "{%0, %1, %2, %3, %4, %5, %6, %7}, %8, %9, p, 1, 1;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
    : "l"(adesc), "l"(bdesc), "r"(scale_d));
}
// O[64 x 72] += P[64 x 32] (e4m3, registers) * V^T[72 x 32] (e4m3, smem K-major 64B swizzle); rows 64..71 of
// V^T are ones, so accumulator columns 64..71 (d[32..35]) carry the row sums of the E4M3 P.
__device__ __forceinline__ void wgmma_pv72(float (&d)[36], const u32 (&a)[4], u64 desc) {
    asm volatile(
    "{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 "
    "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
    "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35}, "
    "{%36, %37, %38, %39}, %40, p, 1, 1;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
      "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
      "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
      "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
      "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}

// K tiles: K-major with the 64-byte swizzle (each token's 64 B contiguous, 16-byte chunks permuted by
// (row / 2) % 4), 4 KB per head; head 1's rows are token-pair swapped (row = tok ^ 1) so that a producer
// instruction's 8-lane phase (one token, 8 chunks over both heads) hits distinct banks. Columns of head 1's
// scores are then tokens col ^ 1, and its converted V rows are swapped the same way. V raw rows: [tok][64] per
// head, heads VH apart (64 B apart mod 128).
#define KH 4096
#define VH (BN * 64 + 64)
// Shared memory per warpgroup: converted V, double-buffered; before the loop buffer 1 holds the new tokens'
// values (f16 swizzled, 16 rows) and keys (K-major core layout, 16 rows).
#if FP8PV
#define VTB (72 * 64)    // V^T buffer: 64 dim rows + 8 rows of ones (E4M3 1.0)
struct WGSmem {
    alignas(1024) unsigned char q[64 * 64];  // the warpgroup's 64 query rows (E4M3, K-major 64B swizzle)
    alignas(1024) unsigned char vt[VTB];     // V^T (E4M3, K-major 64B swizzle); before the loop the new tokens'
                                             // values (f16 swizzled, 16 rows) and keys (K-major, 16 rows)
};
#else
struct WGSmem {
    alignas(1024) u16 v16[VDB][BN * 64]; // f16 [tok][64] in 128B-swizzle layout
};
#endif


__device__ __forceinline__ u32 ksw_off(int r, int chunk) { return r * 64 + ((chunk ^ ((r >> 1) & 3)) << 4); }
// K-major 64B swizzle: 8-row groups of 512 B (SBO); LBO unused
__device__ __forceinline__ u64 make_desc_sw64(u32 addr) {
    return desc_encode(addr) | (desc_encode(16) << 16) | (desc_encode(512) << 32) | (2ull << 62);
}
__device__ __forceinline__ u32 v16_off(int tok, int chunk) { return tok * 128 + ((chunk ^ (tok & 7)) << 4); }

// One warpgroup's online softmax state for its 64 rows: each thread owns rows (warp*16 + lane/4) and +8.
struct Soft { float m[2]; float l[2]; };

__device__ __forceinline__ void softmax_tile(float (&s)[32], Soft& st, float (&o)[NACC], float f, u32 (&pa)[4][4]) {
    // s: accumulator layout, s[j*4 + 0..1] row0 cols 8j+2c+{0,1}; s[j*4+2..3] row1.
    float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        mx0 = fmaxf(mx0, fmaxf(s[j * 4 + 0], s[j * 4 + 1]));
        mx1 = fmaxf(mx1, fmaxf(s[j * 4 + 2], s[j * 4 + 3]));
    }
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 1));
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 2));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 1));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 2));
    float mn0 = fmaxf(st.m[0], mx0 * f), mn1 = fmaxf(st.m[1], mx1 * f);
    float mu0 = (mn0 == -INFINITY) ? 0.f : mn0, mu1 = (mn1 == -INFINITY) ? 0.f : mn1;
    float a0 = ex2(st.m[0] - mu0), a1 = ex2(st.m[1] - mu1);
    st.m[0] = mn0; st.m[1] = mn1;
    mu0 -= PSH; mu1 -= PSH;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        float p0 = ex2(fmaf(s[j * 4 + 0], f, -mu0));
        float p1 = ex2(fmaf(s[j * 4 + 1], f, -mu0));
        float p2 = ex2(fmaf(s[j * 4 + 2], f, -mu1));
        float p3 = ex2(fmaf(s[j * 4 + 3], f, -mu1));
        // A fragment for k16 chunk kk = j/2: j even -> regs 0 (row0), 1 (row1); j odd -> regs 2, 3.
        pa[j >> 1][(j & 1) * 2 + 0] = f2_to_f16x2(p0, p1);
        pa[j >> 1][(j & 1) * 2 + 1] = f2_to_f16x2(p2, p3);
    }
    // row sums of the f16 probabilities (the values P V uses)
    u32 h0 = hadd2(hadd2(hadd2(pa[0][0], pa[0][2]), hadd2(pa[1][0], pa[1][2])), hadd2(hadd2(pa[2][0], pa[2][2]), hadd2(pa[3][0], pa[3][2])));
    u32 h1 = hadd2(hadd2(hadd2(pa[0][1], pa[0][3]), hadd2(pa[1][1], pa[1][3])), hadd2(hadd2(pa[2][1], pa[2][3]), hadd2(pa[3][1], pa[3][3])));
    st.l[0] = st.l[0] * a0 + (h2f_lo(h0) + h2f_hi(h0));
    st.l[1] = st.l[1] * a1 + (h2f_lo(h1) + h2f_hi(h1));
    if (!__all_sync(0xffffffff, (a0 == 1.f) & (a1 == 1.f))) {
#pragma unroll
        for (int j = 0; j < NACC / 4; ++j) {
            o[j * 4 + 0] *= a0; o[j * 4 + 1] *= a0;
            o[j * 4 + 2] *= a1; o[j * 4 + 3] *= a1;
        }
    }
}

#if FP8PV
// Exact online softmax of a cached tile with E4M3 P against the running max (P in [0, 2^PSH]); the row sums come
// out of P V (the ones rows of V^T), so only the max is reduced here. O (with its row-sum columns) and the new
// tokens' partial sums st.l are rescaled when some row's max grew.
__device__ __forceinline__ void softmax_tile8(float (&s)[32], Soft& st, float (&o)[36], float f, u32 (&p8)[2][4]) {
    float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        mx0 = fmaxf(mx0, fmaxf(s[j * 4 + 0], s[j * 4 + 1]));
        mx1 = fmaxf(mx1, fmaxf(s[j * 4 + 2], s[j * 4 + 3]));
    }
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 1));
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 2));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 1));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 2));
    const float mn0 = fmaxf(st.m[0], mx0 * f), mn1 = fmaxf(st.m[1], mx1 * f);
    float mu0 = (mn0 == -INFINITY) ? 0.f : mn0, mu1 = (mn1 == -INFINITY) ? 0.f : mn1;
    const float a0 = ex2(st.m[0] - mu0), a1 = ex2(st.m[1] - mu1);
    st.m[0] = mn0; st.m[1] = mn1;
    if (!__all_sync(0xffffffff, (a0 == 1.f) & (a1 == 1.f))) {
#pragma unroll
        for (int j = 0; j < 9; ++j) {
            o[j * 4 + 0] *= a0; o[j * 4 + 1] *= a0;
            o[j * 4 + 2] *= a1; o[j * 4 + 3] *= a1;
        }
        st.l[0] *= a0; st.l[1] *= a1;
    }
    mu0 -= PSH; mu1 -= PSH;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        s[j * 4 + 0] = ex2(fmaf(s[j * 4 + 0], f, -mu0));
        s[j * 4 + 1] = ex2(fmaf(s[j * 4 + 1], f, -mu0));
        s[j * 4 + 2] = ex2(fmaf(s[j * 4 + 2], f, -mu1));
        s[j * 4 + 3] = ex2(fmaf(s[j * 4 + 3], f, -mu1));
    }
    // register r of k32 step k: row r0 (r even) / r1 (r odd), score column blocks j = 4k + 2 (r / 2) and j + 1
#pragma unroll
    for (int k = 0; k < 2; ++k)
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int j = 4 * k + 2 * (r >> 1), e = (r & 1) * 2;
            p8[k][r] = (u32)f2e4m3x2(s[j * 4 + e], s[j * 4 + e + 1]) | ((u32)f2e4m3x2(s[(j + 1) * 4 + e], s[(j + 1) * 4 + e + 1]) << 16);
        }
}
#endif
__device__ __forceinline__ u32 prmt(u32 a, u32 b, u32 sel) {
    u32 d; asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(b), "r"(sel)); return d;
}
__device__ __forceinline__ void ldsm_x4_t(u32& r0, u32& r1, u32& r2, u32& r3, u32 addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr) : "memory");
}
__device__ __forceinline__ void stsm_x4(u32 addr, u32 r0, u32 r1, u32 r2, u32 r3) {
    asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};\n"
                 :: "r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}

__device__ __forceinline__ void mbar_init(u64* b, int cnt) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(smem_u32(b)), "r"(cnt));
}
__device__ __forceinline__ void mbar_arrive(u64* b) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(smem_u32(b)) : "memory");
}
__device__ __forceinline__ void mbar_wait(u64* b, u32 parity) {
    asm volatile("{\n.reg .pred p;\nWAIT_%=: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra WAIT_%=;\n}\n"
                 :: "r"(smem_u32(b)), "r"(parity) : "memory");
}
__device__ __forceinline__ void cp_arrive_noinc(u64* b) {
    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" :: "r"(smem_u32(b)) : "memory");
}

struct WSSmem {
    u64 full[NST];
    u64 empty[NST];
    alignas(1024) unsigned char k[NST][2 * KH];
    alignas(128) unsigned char v[NST][2 * VH];
    alignas(1024) WGSmem wg[NCW];
};

// Warp-specialized: warps 0-3 = KV head 0 of the pair, warps 4-7 = head 1 (consumers, one warpgroup each),
// warp 8 = producer issuing the cp.async gathers of full 128-byte K/V rows into a NST-stage ring.
extern "C" __global__ void __launch_bounds__(128 * NCW + 32 * NPW, MINB) wide_ws2(Params P) {
    extern __shared__ __align__(1024) unsigned char smem_raw[];
    unsigned char* base = smem_raw + ((1024 - (smem_u32(smem_raw) & 1023)) & 1023);
    WSSmem& sm = *reinterpret_cast<WSSmem*>(base);
    asm volatile("griddepcontrol.launch_dependents;\n" ::);
    const int tid = threadIdx.x;
    const int G = P.HQ / P.HKV;
    const int L = P.L;
    const int NHP = P.HKV / 2;
    const int QKVW = (2 * P.HQ + 2 * P.HKV) * D;
    const int c = blockIdx.x;
    const int u = c / P.S, sl = c % P.S;
    const int b = u / NHP, hp = u % NHP;
#if HOIST
    // consumers issue their query loads (slice 0: also the new tokens' keys / values / cache rows) and the RoPE
    // frequencies before anything waits on seq_lens
    uint2 q_raw[2][2][2];                          // [row r0 / r1][k32 step][half]
    uint4 nk_raw = make_uint4(0, 0, 0, 0), nv_raw = make_uint4(0, 0, 0, 0);
    long long n_row = 0;
    float ifq[2][2][2], ifn[4];                    // inverse frequencies of the query / new-key dim pairs
    if (tid < 128 * NCW) {
        const int t_ = tid & 127, kvh_ = hp * 2 + ((tid >> 7) & 1);
        const int r0_ = (t_ >> 5) * 16 + ((t_ & 31) >> 2), cq_ = (t_ & 3) * 4;
#pragma unroll
        for (int rr = 0; rr < 2; ++rr) {
            const int r = r0_ + 8 * rr;
            const u16* src = P.qkv + (size_t)(b * L + r / G) * QKVW + (size_t)(kvh_ * G + r % G) * D;
#pragma unroll
            for (int ksx = 0; ksx < 2; ++ksx)
#pragma unroll
                for (int h = 0; h < 2; ++h) q_raw[rr][ksx][h] = *reinterpret_cast<const uint2*>(src + ksx * 32 + h * 16 + cq_);
        }
#pragma unroll
        for (int ksx = 0; ksx < 2; ++ksx)
#pragma unroll
            for (int h = 0; h < 2; ++h)
#pragma unroll
                for (int e2 = 0; e2 < 2; ++e2) ifq[ksx][h][e2] = P.has_rope ? P.inv_freq[(ksx * 32 + h * 16 + cq_ + 2 * e2) >> 1] : 0.f;
        if (sl == 0 && (tid >> 8) == 0 && t_ < 8 * L) {
            const int i_ = t_ >> 3, d0_ = (t_ & 7) * 8;
            const u16* srcn = P.qkv + (size_t)(b * L + i_) * QKVW + (size_t)(P.HQ + kvh_) * D;
            nk_raw = *reinterpret_cast<const uint4*>(srcn + d0_);
            nv_raw = *reinterpret_cast<const uint4*>(srcn + P.HKV * D + d0_);
            n_row = P.cache_loc[b * L + i_];
#pragma unroll
            for (int e2 = 0; e2 < 4; ++e2) ifn[e2] = P.has_rope ? P.inv_freq[(d0_ + 2 * e2) >> 1] : 0.f;
        }
    }
#define Q_RAW(rr, ksx, h, src, cq) q_raw[rr][ksx][h]
#define IFQ(ksx, h, e, dim) ifq[ksx][h][(e) >> 1]
#define NK_RAW(src, d0) nk_raw
#define NV_RAW(src, d0) nv_raw
#define N_ROW(i) n_row
#define IFN(e, d0) ifn[(e) >> 1]
#else
#define Q_RAW(rr, ksx, h, src, cq) (*reinterpret_cast<const uint2*>((src) + (ksx) * 32 + (h) * 16 + (cq)))
#define IFQ(ksx, h, e, dim) P.inv_freq[(dim) >> 1]
#define NK_RAW(src, d0) (*reinterpret_cast<const uint4*>((src) + (d0)))
#define NV_RAW(src, d0) (*reinterpret_cast<const uint4*>((src) + P.HKV * D + (d0)))
#define N_ROW(i) P.cache_loc[b * L + (i)]
#define IFN(e, d0) P.inv_freq[((d0) + (e)) >> 1]
#endif
    const int seq = P.seq_lens[b];
    int lo = 0;
    if (P.window > 0) lo = max(seq - P.window + 1, 0);
    const int n_u = seq - lo;
    const int per = max((n_u + P.S - 1) / P.S, 1);
    int start = lo + sl * per;
    const int end = min(start + per, seq);
    if (!(start < end || sl == 0)) return;
    const int ntiles = (end > start) ? (end - start + BN - 1) / BN : 0;
    if (tid == 0) {
        for (int i = 0; i < NST; ++i) { mbar_init(&sm.full[i], 32 * NPW); mbar_init(&sm.empty[i], 256); }
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    __syncthreads();

    if (tid >= 128 * NCW) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(PREG));
        // ---------------- producer: warp pw gathers rows RW*pw .. RW*pw + RW-1 of each tile, 8 lanes per
        // 128-byte row (chunk l % 8), 4 rows per instruction; page-table entries 2 tiles ahead in registers
        constexpr int RW = 64 / NPW, EPL = (RW + 31) / 32;
        const int pw = (tid - 128 * NCW) >> 5, l = tid & 31;
        const int* pt_row = P.page_table + (size_t)b * P.pt_stride;
        auto pt_load = [&](int tok) -> int {
            int v = 0;
            if (tok < end) asm volatile("ld.global.nc.b32 %0, [%1];\n" : "=r"(v) : "l"(pt_row + tok / P.page));
            return v;
        };
        int q0[EPL], q1[EPL];
#pragma unroll
        for (int e = 0; e < EPL; ++e) {
            const int r = RW * pw + 32 * e + (l % RW);
            q0[e] = pt_load(start + r); q1[e] = pt_load(start + BN + r);
        }
        const int rsub = l >> 3, ch = l & 7;
        for (int it = 0; it < ntiles; ++it) {
            const int stg = it % NST;
            if (it >= NST) mbar_wait(&sm.empty[stg], ((it / NST) - 1) & 1);
            int pcur[EPL];
#pragma unroll
            for (int e = 0; e < EPL; ++e) {
                pcur[e] = q0[e]; q0[e] = q1[e];
                q1[e] = pt_load(start + (it + 2) * BN + RW * pw + 32 * e + (l % RW));
            }
            const u32 kdst = smem_u32(sm.k[stg]) + (ch >> 2) * KH, vdst = smem_u32(sm.v[stg]) + (ch >> 2) * VH;
            const int hsw = ch >> 2;
#pragma unroll
            for (int i = 0; i < RW / 4; ++i) {
                const int tl_ = 4 * i + rsub;
                const int tk = RW * pw + tl_;
                const int pg = __shfl_sync(0xffffffff, pcur[(4 * i) >> 5], tl_ & 31);
                const int tok = start + it * BN + tk;
                const bool ok = tok < end;
                const long long row = (long long)pg * P.page + tok % P.page;
                const size_t off = row * (P.HKV * D) + hp * 2 * D + ch * 16;
                cp_async16(kdst + ksw_off(tk ^ hsw, ch & 3), P.k_cache + off, ok);
#if FP8PV
                cp_async16(vdst + tk * 64 + (((ch & 3) ^ ((tk >> 1) & 3)) << 4), P.v_cache + off, ok);
#else
                cp_async16(vdst + tk * 64 + (ch & 3) * 16, P.v_cache + off, ok);
#endif

            }
            cp_arrive_noinc(&sm.full[stg]);
        }
        cp_wait<0>();
        return;
    }
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(CREG));

    // ---------------- consumers
    const int wgi = tid >> 7, wg = wgi & 1, par = wgi >> 1;   // warpgroup, its KV head, its tile parity
    if (wg == 1) wpp_arrive(par, 1);   // head 0's warpgroup goes first
    const int t = tid & 127;
    const int warp = t >> 5, lane = t & 31;
    WGSmem& W = sm.wg[wgi];
    const int kvh = hp * 2 + wg;
    const float ks = *P.k_scale, vs = *P.v_scale;
    const float f = ks * P.qscale;
    // ---- queries: this thread's rows r0 = warp*16 + lane/4, r1 = r0 + 8; k columns per A fragment.
    // m16n8k32 A layout (8-bit): a0: row r0, k = 4*(lane%4)+0..3; a1: row r1; a2: row r0, k+16; a3: row r1, k+16.
    const int r0 = warp * 16 + (lane >> 2), r1 = r0 + 8;
    const int cq = (lane & 3) * 4;
#if FP8PV
    {
        u32 qa[2][4];   // two k32 steps
#else
    u32 qa[2][4];   // two k32 steps
    {
#endif

        float qv[2][16];   // [row][k32 step*8 + half*4 + e]
#pragma unroll
        for (int rr = 0; rr < 2; ++rr) {
            int r = rr ? r1 : r0;
            int j = r / G, g = r % G;
            const u16* src = P.qkv + (size_t)(b * L + j) * QKVW + (size_t)(kvh * G + g) * D;
#pragma unroll
            for (int ksx = 0; ksx < 2; ++ksx)
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    uint2 raw = Q_RAW(rr, ksx, h, src, cq);
                    qv[rr][ksx * 8 + h * 4 + 0] = bf16_to_f(raw.x & 0xffff);
                    qv[rr][ksx * 8 + h * 4 + 1] = bf16_to_f(raw.x >> 16);
                    qv[rr][ksx * 8 + h * 4 + 2] = bf16_to_f(raw.y & 0xffff);
                    qv[rr][ksx * 8 + h * 4 + 3] = bf16_to_f(raw.y >> 16);
                }
        }
#pragma unroll
        for (int rr = 0; rr < 2; ++rr) {
            float ss = 0.f;
#pragma unroll
            for (int e = 0; e < 16; ++e) ss += qv[rr][e] * qv[rr][e];
            ss += __shfl_xor_sync(0xffffffff, ss, 1);
            ss += __shfl_xor_sync(0xffffffff, ss, 2);
            float rs = rsqrtf(ss / D + 1e-5f);
            int r = rr ? r1 : r0;
            float pos = (float)(seq + r / G);
#pragma unroll
            for (int ksx = 0; ksx < 2; ++ksx)
#pragma unroll
                for (int h = 0; h < 2; ++h)
#pragma unroll
                    for (int e = 0; e < 4; e += 2) {
                        float x0 = qv[rr][ksx * 8 + h * 4 + e] * rs, x1 = qv[rr][ksx * 8 + h * 4 + e + 1] * rs;
                        if (P.has_rope) {
                            int dim = ksx * 32 + h * 16 + cq + e;
                            float cs, sn; cos_sin(pos * IFQ(ksx, h, e, dim), cs, sn);
                            float y0 = x0 * cs - x1 * sn, y1 = x0 * sn + x1 * cs;
                            x0 = y0; x1 = y1;
                        }
                        qv[rr][ksx * 8 + h * 4 + e] = x0; qv[rr][ksx * 8 + h * 4 + e + 1] = x1;
                    }
        }
#pragma unroll
        for (int ksx = 0; ksx < 2; ++ksx) {
#pragma unroll
            for (int h = 0; h < 2; ++h)
#pragma unroll
                for (int rr = 0; rr < 2; ++rr) {
                    float* v = &qv[rr][ksx * 8 + h * 4];
                    u32 lo16 = f2e4m3x2(v[0], v[1]), hi16 = f2e4m3x2(v[2], v[3]);
                    qa[ksx][h * 2 + rr] = lo16 | (hi16 << 16);
                }
        }
#if FP8PV
        // to shared memory: the A operand of the QK GEMMs (+ the ones rows of V^T)
#pragma unroll
        for (int ksx = 0; ksx < 2; ++ksx)
#pragma unroll
            for (int h = 0; h < 2; ++h)
#pragma unroll
                for (int rr = 0; rr < 2; ++rr) {
                    const int kb = ksx * 32 + h * 16 + cq;
                    asm volatile("st.shared.b32 [%0], %1;\n" :: "r"(smem_u32(W.q) + ksw_off(rr ? r1 : r0, kb >> 4) + (kb & 15)), "r"(qa[ksx][h * 2 + rr]) : "memory");
                }
        if (t < 32) *reinterpret_cast<uint4*>(W.vt + 64 * 64 + t * 16) = make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u);
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        wg_bar(1 + wgi);   // every row stored before the first GEMM reads them
#endif
    }
#if FP8PV
    const u64 qd = ((u64)((512u >> 4) | (2u << 30)) << 32) | ((smem_u32(W.q) & 0x3FFFF) >> 4 | (1u << 16));
#endif

    float o[NACC];   // O (FP8 P V: and in columns 64..71 the cached tiles' row sums)
#pragma unroll
    for (int i = 0; i < NACC; ++i) o[i] = 0.f;
    Soft st; st.m[0] = st.m[1] = -INFINITY; st.l[0] = st.l[1] = 0.f;
    const int j0 = r0 / G, j1 = r1 / G;    // block tokens of this thread's rows
    const int cc = (lane & 3) * 2;         // accumulator column offset

    // ---- the block's new tokens (slice 0): built, stored to the cache, attended first.
    if (sl == 0 && par == 0) {
#if FP8PV
        unsigned char* vn16 = W.vt;                                          // 16 rows f16 swizzled (2 KB)
#else
        unsigned char* vn16 = reinterpret_cast<unsigned char*>(W.v16[VDB - 1]);   // 16 rows f16 swizzled (2 KB)
#endif

        unsigned char* kn = vn16 + 2048;                                     // 16 rows K-major SW64 (1 KB)
        // thread t < 64: token i = t / 8, 8 dims each (dims (t%8)*8 .. +7)
        if (t < 8 * L) {
            int i = t >> 3, d0 = (t & 7) * 8;
            const u16* src = P.qkv + (size_t)(b * L + i) * QKVW + (size_t)(P.HQ + kvh) * D;
            float kx[8], vx[8];
            uint4 kr = NK_RAW(src, d0);
            uint4 vr = NV_RAW(src, d0);
            u32 kw[4] = {kr.x, kr.y, kr.z, kr.w}, vw[4] = {vr.x, vr.y, vr.z, vr.w};
            float ss = 0.f;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                kx[2 * e] = bf16_to_f(kw[e] & 0xffff); kx[2 * e + 1] = bf16_to_f(kw[e] >> 16);
                vx[2 * e] = bf16_to_f(vw[e] & 0xffff); vx[2 * e + 1] = bf16_to_f(vw[e] >> 16);
                ss += kx[2 * e] * kx[2 * e] + kx[2 * e + 1] * kx[2 * e + 1];
            }
            ss += __shfl_xor_sync(0xffffffff, ss, 1);
            ss += __shfl_xor_sync(0xffffffff, ss, 2);
            ss += __shfl_xor_sync(0xffffffff, ss, 4);
            float rs = rsqrtf(ss / D + 1e-5f);
            float pos = (float)(seq + i);
#pragma unroll
            for (int e = 0; e < 8; e += 2) {
                float x0 = kx[e] * rs, x1 = kx[e + 1] * rs;
                if (P.has_rope) {
                    float cs, sn; cos_sin(pos * IFN(e, d0), cs, sn);
                    float y0 = x0 * cs - x1 * sn, y1 = x0 * sn + x1 * cs; x0 = y0; x1 = y1;
                }
                kx[e] = x0 / ks; kx[e + 1] = x1 / ks;
            }
            u32 k8[2], v8[2];
            k8[0] = (u32)f2e4m3x2(kx[0], kx[1]) | ((u32)f2e4m3x2(kx[2], kx[3]) << 16);
            k8[1] = (u32)f2e4m3x2(kx[4], kx[5]) | ((u32)f2e4m3x2(kx[6], kx[7]) << 16);
            v8[0] = (u32)f2e4m3x2(vx[0] / vs, vx[1] / vs) | ((u32)f2e4m3x2(vx[2] / vs, vx[3] / vs) << 16);
            v8[1] = (u32)f2e4m3x2(vx[4] / vs, vx[5] / vs) | ((u32)f2e4m3x2(vx[6] / vs, vx[7] / vs) << 16);
            long long row = N_ROW(i);
            *reinterpret_cast<uint2*>(P.k_cache + row * (P.HKV * D) + kvh * D + d0) = make_uint2(k8[0], k8[1]);
            *reinterpret_cast<uint2*>(P.v_cache + row * (P.HKV * D) + kvh * D + d0) = make_uint2(v8[0], v8[1]);
            // smem copies: keys in K-major core layout (chunk = d0/16, half = (d0%16)/8), values as f16 swizzled
            *reinterpret_cast<uint2*>(kn + ksw_off(i, d0 >> 4) + (d0 & 8)) = make_uint2(k8[0], k8[1]);
            uint4 vh;
            vh.x = e4m3x2_to_f16x2(v8[0] & 0xffff); vh.y = e4m3x2_to_f16x2(v8[0] >> 16);
            vh.z = e4m3x2_to_f16x2(v8[1] & 0xffff); vh.w = e4m3x2_to_f16x2(v8[1] >> 16);
            *reinterpret_cast<uint4*>(vn16 + v16_off(i, d0 >> 3)) = vh;
        }
        // zero rows L..15 of kn / vn16
        for (int idx = t; idx < (16 - L) * 8; idx += 128) {
            int i = L + idx / 8, d0 = (idx % 8) * 8;
            *reinterpret_cast<uint2*>(kn + ksw_off(i, d0 >> 4) + (d0 & 8)) = make_uint2(0, 0);
            *reinterpret_cast<uint4*>(vn16 + v16_off(i, d0 >> 3)) = make_uint4(0, 0, 0, 0);
        }
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        wg_bar(1 + wgi);
        float s16[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) s16[i] = 0.f;
        u32 kb = smem_u32(kn);
        wgmma_fence();
#if FP8PV
        wgmma_qk16_ss(s16, qd, make_desc_sw64(kb), 0);
        wgmma_qk16_ss(s16, qd + 2, make_desc_sw64(kb + 32), 1);
#else
        wgmma_qk16(s16, qa[0], make_desc_sw64(kb), 0);
        wgmma_qk16(s16, qa[1], make_desc_sw64(kb + 32), 1);
#endif

        wgmma_commit();
        wgmma_wait<0>();
        // mask: token i (col) visible to row iff i <= j(row) and i < L
        float s[32];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            int col = 8 * j + cc;
            if (j < 2) {
                s[j * 4 + 0] = (col <= j0) ? s16[j * 4 + 0] : -INFINITY;
                s[j * 4 + 1] = (col + 1 <= j0) ? s16[j * 4 + 1] : -INFINITY;
                s[j * 4 + 2] = (col <= j1) ? s16[j * 4 + 2] : -INFINITY;
                s[j * 4 + 3] = (col + 1 <= j1) ? s16[j * 4 + 3] : -INFINITY;
            } else {
                s[j * 4 + 0] = s[j * 4 + 1] = s[j * 4 + 2] = s[j * 4 + 3] = -INFINITY;
            }
        }
        u32 pa[4][4];
        softmax_tile(s, st, o, f, pa);
        wgmma_fence();
        wgmma_pv(o, pa[0], make_desc_sw128(smem_u32(vn16)));
        wgmma_commit();
        wgmma_wait<0>();
        wg_bar(1 + wgi);   // the new tokens' buffer is the loop's converted-V buffer
    }

    // wgmma descriptors: low words (start address | LBO) per stage / buffer, constant high words (SBO | layout)
    const u32 kd_lo0 = ((smem_u32(sm.k[0]) + wg * KH) & 0x3FFFF) >> 4 | (1u << 16);
    const u32 kd_hi = (512u >> 4) | (2u << 30);
#if FP8PV
    const u64 vtd = ((u64)kd_hi << 32) | ((smem_u32(W.vt) & 0x3FFFF) >> 4 | (1u << 16));
    // V transpose (as wide_bal): warp w takes dims 16 w .. 16 w + 15 of all 64 tokens (ldmatrix.trans, prmt,
    // stmatrix into V^T); score column order inside each 16-column block = the P register order
    const int lm = lane >> 3, lr = lane & 7;
    const int vrow = (8 * lm + lr) ^ wg;
    const u32 vt_src0 = smem_u32(sm.v[0]) + wg * VH + vrow * 64 + ((warp ^ ((vrow >> 1) & 3)) << 4);
    const int vtdim = 16 * warp + 2 * lr + ((lm & 1) ? (lr < 4) : (lr >= 4));
    const u32 vt_dst0 = smem_u32(W.vt) + vtdim * 64 + (((lm >> 1) ^ ((vtdim >> 1) & 3)) << 4);
    const u32 selA = (lane >> 2) < 4 ? 0x6420u : 0x7531u, selB = selA ^ 0x1111u;
#else
    const u32 vd_lo0 = (smem_u32(W.v16[0]) & 0x3FFFF) >> 4 | (1u << 16);
    const u32 vd_hi = (1024u >> 4) | (1u << 30);
    // V conversion: thread t takes tokens t/4 and t/4 + 32, 16-byte chunk t%4 (an 8-lane phase reads 128
    // contiguous bytes); destination rows swapped in pairs for head 1 (as its K rows)
    const u32 vsrc0 = smem_u32(sm.v[0]) + wg * VH + (t >> 2) * 64 + (t & 3) * 16;
    const u32 vdst0 = smem_u32(W.v16[0]);
    const u32 voff0 = v16_off((t >> 2) ^ wg, (t & 3) * 2), voff1 = v16_off((t >> 2) ^ wg, (t & 3) * 2 + 1);
#endif

    if (par < ntiles) wpp_sync(par, wg);
    for (int it = par; it < ntiles; it += NCW / 2) {
        const int stg = it % NST;
        mbar_wait(&sm.full[stg], (it / NST) & 1);
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        float s[32];
        const u64 kd = ((u64)kd_hi << 32) | (kd_lo0 + stg * ((2 * KH) >> 4));
        wgmma_fence();
#if FP8PV
        wgmma_qk_ss(s, qd, kd, 0);
        wgmma_qk_ss(s, qd + 2, kd + 2, 1);
        wgmma_commit();
        {
            // V(it) -> V^T (P V of tile it - 1 is complete)
            const u32 vsrc = vt_src0 + stg * (2 * VH);
            u32 x0, x1, x2, x3, x4, x5, x6, x7;
            ldsm_x4_t(x0, x1, x2, x3, vsrc);
            ldsm_x4_t(x4, x5, x6, x7, vsrc + 32 * 64);
            stsm_x4(vt_dst0, prmt(x0, x1, selA), prmt(x0, x1, selB), prmt(x2, x3, selA), prmt(x2, x3, selB));
            stsm_x4(vt_dst0 ^ 32, prmt(x4, x5, selA), prmt(x4, x5, selB), prmt(x6, x7, selA), prmt(x6, x7, selB));
        }
#else
        wgmma_qk(s, qa[0], kd, 0);
        wgmma_qk(s, qa[1], kd + 2, 1);
        wgmma_commit();
        {
            // V(it) -> f16 buffer it & 1 (P V of tile it - 1 may still read the other buffer)
            const u32 vsrc = vsrc0 + stg * (2 * VH), vdst = vdst0 + (it % VDB) * (BN * 64 * 2);
#pragma unroll
            for (int q = 0; q < 2; ++q) {
                uint4 raw;
                asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];\n"
                             : "=r"(raw.x), "=r"(raw.y), "=r"(raw.z), "=r"(raw.w) : "r"(vsrc + q * 32 * 64));
                uint4 h0, h1;
                e4m3x4_to_f16x4(raw.x, h0.x, h0.y); e4m3x4_to_f16x4(raw.y, h0.z, h0.w);
                e4m3x4_to_f16x4(raw.z, h1.x, h1.y); e4m3x4_to_f16x4(raw.w, h1.z, h1.w);
                // rows +32 keep the same swizzle phase (32 % 8 == 0)
                asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};\n"
                             :: "r"(vdst + q * 32 * 128 + voff0), "r"(h0.x), "r"(h0.y), "r"(h0.z), "r"(h0.w) : "memory");
                asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};\n"
                             :: "r"(vdst + q * 32 * 128 + voff1), "r"(h1.x), "r"(h1.y), "r"(h1.z), "r"(h1.w) : "memory");
            }
        }
#endif

        wgmma_wait<0>();                 // QK(it) and P V(it - 1)
        wpp_arrive(par, wg);
        mbar_arrive(&sm.empty[stg]);
        const int tbase = start + it * BN;
        const bool tail = tbase + BN > end;
        const bool winmask = (P.window > 0) && (tbase < lo + L);
        if (tail || winmask) {
            int w0 = seq + j0 - P.window + 1, w1 = seq + j1 - P.window + 1;
#pragma unroll
            for (int j = 0; j < 8; ++j)
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    int tok = tbase + ((8 * j + cc + e) ^ wg);
                    bool ok0 = tok < end, ok1 = tok < end;
                    if (P.window > 0) { ok0 = ok0 && tok >= w0; ok1 = ok1 && tok >= w1; }
                    if (!ok0) s[j * 4 + e] = -INFINITY;
                    if (!ok1) s[j * 4 + 2 + e] = -INFINITY;
                }
        }
#if FP8PV
        u32 p8[2][4];
        softmax_tile8(s, st, o, f, p8);
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        wg_bar(1 + wgi);
        wpp_sync(par, wg);
        wgmma_fence();
        wgmma_pv72(o, p8[0], vtd);
        wgmma_pv72(o, p8[1], vtd + 2);
#else
        u32 pa[4][4];
        softmax_tile(s, st, o, f, pa);
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        wg_bar(1 + wgi);
        wpp_sync(par, wg);
        wgmma_fence();
        const u64 vd = ((u64)vd_hi << 32) | (vd_lo0 + (it % VDB) * ((BN * 64 * 2) >> 4));
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) wgmma_pv(o, pa[kk], vd + kk * (2048 >> 4));
#endif

        wgmma_commit();
        wgmma_wait<0>();
    }
    if (par < ntiles) wpp_arrive(par, wg);
    if (wg == 0) wpp_sync(par, 0);
    wgmma_wait<0>();
#if NCW == 4
    // ---- the two warpgroups of each head merge their states (the ring is free once all consumers are done)
    asm volatile("bar.sync 6, 512;\n" ::: "memory");
    float* xb = reinterpret_cast<float*>(&sm.k[0][0]) + (size_t)(wg * 128 + t) * (NACC + 4);
    if (par == 1) {
#pragma unroll
        for (int i = 0; i < NACC; ++i) xb[i] = o[i];
        xb[NACC] = st.m[0]; xb[NACC + 1] = st.m[1]; xb[NACC + 2] = st.l[0]; xb[NACC + 3] = st.l[1];
    }
    asm volatile("bar.sync 6, 512;\n" ::: "memory");
    if (par == 1) return;
    {
        const float mb0 = xb[NACC], mb1 = xb[NACC + 1];
        const float M0 = fmaxf(st.m[0], mb0), M1 = fmaxf(st.m[1], mb1);
        const float M0u = (M0 == -INFINITY) ? 0.f : M0, M1u = (M1 == -INFINITY) ? 0.f : M1;
        const float a0 = ex2(st.m[0] - M0u), b0 = ex2(mb0 - M0u), a1 = ex2(st.m[1] - M1u), b1 = ex2(mb1 - M1u);
#pragma unroll
        for (int j = 0; j < NACC / 4; ++j) {
            o[j * 4 + 0] = o[j * 4 + 0] * a0 + xb[j * 4 + 0] * b0; o[j * 4 + 1] = o[j * 4 + 1] * a0 + xb[j * 4 + 1] * b0;
            o[j * 4 + 2] = o[j * 4 + 2] * a1 + xb[j * 4 + 2] * b1; o[j * 4 + 3] = o[j * 4 + 3] * a1 + xb[j * 4 + 3] * b1;
        }
        st.l[0] = st.l[0] * a0 + xb[NACC + 2] * b0; st.l[1] = st.l[1] * a1 + xb[NACC + 3] * b1;
        st.m[0] = M0; st.m[1] = M1;
    }
#endif
    // ---- partial: normalized output and LSE (log2) for rows r0, r1 of this KV head
    const int M = 8 * L;  // rows per KV head (64)
    float l0 = st.l[0] + __shfl_xor_sync(0xffffffff, st.l[0], 1);
    l0 += __shfl_xor_sync(0xffffffff, l0, 2);
    float l1 = st.l[1] + __shfl_xor_sync(0xffffffff, st.l[1], 1);
    l1 += __shfl_xor_sync(0xffffffff, l1, 2);
#if FP8PV
    l0 += o[32]; l1 += o[34];   // the cached tiles' sums (P V's ones columns)
#endif
    float inv0 = (l0 > 0.f) ? vs / l0 : 0.f, inv1 = (l1 > 0.f) ? vs / l1 : 0.f;
    float* po0 = P.po + ((size_t)(c * 2 + wg) * M + r0) * D;
    float* po1 = P.po + ((size_t)(c * 2 + wg) * M + r1) * D;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        *reinterpret_cast<float2*>(po0 + 8 * j + cc) = make_float2(o[j * 4 + 0] * inv0, o[j * 4 + 1] * inv0);
        *reinterpret_cast<float2*>(po1 + 8 * j + cc) = make_float2(o[j * 4 + 2] * inv1, o[j * 4 + 3] * inv1);
    }
    if ((lane & 3) == 0) {
        P.plse[(size_t)(c * 2 + wg) * M + r0] = st.m[0] + (log2f(l0 > 0.f ? l0 : 1.f) - PSH);
        P.plse[(size_t)(c * 2 + wg) * M + r1] = st.m[1] + (log2f(l1 > 0.f ? l1 : 1.f) - PSH);
    }
}
'''

CUDA_WV_SRC = r'''
// Verify attention for 8-token blocks. Work units are (request b, KV-head pair hp); unit u covers its attended
// cached tokens plus one slot for the block's new tokens, and the concatenation of all units is split evenly over
// the P CTAs, so a CTA may cover the end of one unit and the start of the next (segments). Each segment leaves a
// partial (normalized output and log2-sum-exp per query row) in slot u + c, merged by _merge_wide_kernel; the
// segment that reaches a unit's end also builds the block's new keys/values, stores them to the cache and
// attends to them (causally).
// Warps 0-3 / 4-7: consumer warpgroups for KV heads 2hp / 2hp + 1 with 64 query rows each (row r = block token
// r / 8, query head r % 8): QK^T on FP8 wgmma (queries in registers), P V on FP16 wgmma (P in registers, V
// converted to a swizzled FP16 tile). Warps 8-11: producer warpgroup gathering the 128-byte K/V rows of both heads
// with cp.async into an NST-stage ring (full/empty mbarriers). Two CTAs per SM: setmaxnreg moves registers from
// the producer (32) to the consumers (104).
#define INFINITY __int_as_float(0x7f800000)
typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;

#ifndef NST
#define NST 4            // ring stages
#endif
#ifndef MINB
#define MINB 2           // CTAs per SM
#endif
#ifndef CREG
#define CREG 104
#endif
#ifndef PREG
#define PREG 32
#endif
#ifndef PSH
#define PSH 8.f          // P scale 2^PSH: a row's running max maps to 256 (E4M3 P in [0, 256], as FA3's FP8 path)
#endif
#define BN 64            // tokens per tile
#define D 64

struct Params {
    const u16* qkv;          // bf16 [B, L, QKVW]
    const int* seq_lens;     // [B]
    const long long* cache_loc;  // [B*L]
    const int* page_table;   // [B, pt_stride]
    unsigned char* k_cache;  // fp8 rows of HKV*64
    unsigned char* v_cache;
    const float* k_scale;
    const float* v_scale;
    const float* inv_freq;   // [32]
    float* po;               // [slots, 2*M, 64]
    float* plse;             // [slots, 2*M]
    int pt_stride;
    float qscale;            // qk_scale * sm_scale * log2(e)
    int L, HQ, HKV, page, window, has_rope, P, U;
};

__device__ __forceinline__ u32 smem_u32(const void* p) {
    return (u32)__cvta_generic_to_shared(p);
}
__device__ __forceinline__ void cp_async16(u32 dst, const void* src, bool pred) {
    int sz = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(sz));
}
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N)); }
__device__ __forceinline__ void wg_bar(int id) { asm volatile("bar.sync %0, 128;\n" :: "r"(id)); }

__device__ __forceinline__ float bf16_to_f(u16 x) { return __uint_as_float(((u32)x) << 16); }
__device__ __forceinline__ u16 f2e4m3x2(float lo, float hi) {
    u16 r; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(r) : "f"(hi), "f"(lo)); return r;
}
__device__ __forceinline__ u32 e4m3x2_to_f16x2(u16 x) {
    u32 r; asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(r) : "h"(x)); return r;
}
__device__ __forceinline__ void e4m3x4_to_f16x4(u32 w, u32& lo, u32& hi) {
    asm("{\n.reg .b16 l, h;\nmov.b32 {l, h}, %2;\ncvt.rn.f16x2.e4m3x2 %0, l;\ncvt.rn.f16x2.e4m3x2 %1, h;\n}\n"
        : "=r"(lo), "=r"(hi) : "r"(w));
}
__device__ __forceinline__ u32 hadd2(u32 a, u32 b) { u32 r; asm("add.rn.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(b)); return r; }
__device__ __forceinline__ float h2f_lo(u32 x) {
    float r; asm("{\n.reg .b16 l, h;\nmov.b32 {l, h}, %1;\ncvt.f32.f16 %0, l;\n}\n" : "=f"(r) : "r"(x)); return r;
}
__device__ __forceinline__ float h2f_hi(u32 x) {
    float r; asm("{\n.reg .b16 l, h;\nmov.b32 {l, h}, %1;\ncvt.f32.f16 %0, h;\n}\n" : "=f"(r) : "r"(x)); return r;
}
__device__ __forceinline__ u32 f2_to_f16x2(float lo, float hi) {
    u32 r; asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo)); return r;
}
__device__ __forceinline__ float ex2(float x) { float r; asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x)); return r; }
#ifndef EMASK_T8
#define EMASK_T8 0x52
#endif

// ---- exp2 -> E4M3 without MUFU (dev/expsearch; dev/expint/README.md). x' = s f - (m - PSH) from the caller's FFMA.
#ifndef EXPSEQ
#define EXPSEQ 0
#endif
__device__ __forceinline__ u32 e4m3_quad(u16 lo, u16 hi) {
    u32 r; asm("mov.b32 %0, {%1, %2};" : "=r"(r) : "h"(lo), "h"(hi)); return r;
}
// s16q (families "square form"): t = fma.rn.f32(x', 2^-139, 14746 * 2^-149) is an fp32 DENORMAL whose bits are
// k = RNE(1024 x' + 14746) (non-.ftz on purpose); L = sat_u16 pack (k0, k1) (x' < -14.4, -inf -> 0) = f16 bits of
// 2^n (1 + f); L' = 0.5 (1 + f), C = 2^n (1 + 20/1024); r = L L' + C ~ 2^x' (f16x2); cvt.rn.satfinite.e4m3x2.f16x2.
__device__ __forceinline__ u16 exp2_e4m3x2_s16q(float x0, float x1) {
    u32 t0, t1, L, Lh, C, r; u16 o;
    asm("fma.rn.f32 %0, %1, 0f00000400, 0f0000399A;" : "=r"(t0) : "f"(x0));
    asm("fma.rn.f32 %0, %1, 0f00000400, 0f0000399A;" : "=r"(t1) : "f"(x1));
    asm("cvt.pack.sat.u16.s32 %0, %1, %2;" : "=r"(L) : "r"(t1), "r"(t0));
    asm("lop3.b32 %0, %1, 0x03FF03FF, 0x38003800, 0xEA;" : "=r"(Lh) : "r"(L));
    asm("lop3.b32 %0, %1, 0x7C007C00, 0x00140014, 0xEA;" : "=r"(C) : "r"(L));
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(L), "r"(Lh), "r"(C));
    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(o) : "r"(r));
    return o;
}
// s16m2 (families, multiplicative degree 2): m = 1 + f; q = (A m + B1) m + C ~ 2^f / (1 + f); r = L q.
__device__ __forceinline__ u16 exp2_e4m3x2_s16m2(float x0, float x1) {
    u32 t0, t1, L, mm, q, r; u16 o;
    asm("fma.rn.f32 %0, %1, 0f00000400, 0f00003C02;" : "=r"(t0) : "f"(x0));
    asm("fma.rn.f32 %0, %1, 0f00000400, 0f00003C02;" : "=r"(t1) : "f"(x1));
    asm("cvt.pack.sat.u16.s32 %0, %1, %2;" : "=r"(L) : "r"(t1), "r"(t0));
    asm("lop3.b32 %0, %1, 0x03FF03FF, 0x3C003C00, 0xEA;" : "=r"(mm) : "r"(L));
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(q) : "r"(mm), "r"(0x337D337Du), "r"(0xB987B987u));
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(q) : "r"(q), "r"(mm), "r"(0x3DCD3DCDu));
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(L), "r"(q));
    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(o) : "r"(r));
    return o;
}
// g14 (search "g-schr-sat-M14+EJ-HFMA2(v,M14,EJ)", non-folded): u = sat(x'/32 + 0.450077772); y = u 32768 + 1.5 2^23
// (low 16 bits = f16 bits of 2^n (1 + f)); v = PRMT(y0, y1); w = v (0.5 (1 + f)) + 2^n (1 + 17/1024); cvt.
__device__ __forceinline__ u16 exp2_e4m3x2_g14(float x0, float x1) {
    u32 y0, y1, v, M14, EJ, w; float u0, u1; u16 o;
    asm("fma.rn.sat.f32 %0, %1, 0f3D000000, 0f3EE67098;" : "=f"(u0) : "f"(x0));
    asm("fma.rn.sat.f32 %0, %1, 0f3D000000, 0f3EE67098;" : "=f"(u1) : "f"(x1));
    asm("fma.rn.f32 %0, %1, 0f47000000, 0f4B400000;" : "=r"(y0) : "f"(u0));
    asm("fma.rn.f32 %0, %1, 0f47000000, 0f4B400000;" : "=r"(y1) : "f"(u1));
    asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(v) : "r"(y0), "r"(y1));
    asm("lop3.b32 %0, %1, 0x03FF03FF, 0x38003800, 0xEA;" : "=r"(M14) : "r"(v));
    asm("lop3.b32 %0, %1, 0x7C007C00, 0x00110011, 0xEA;" : "=r"(EJ) : "r"(v));
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(w) : "r"(v), "r"(M14), "r"(EJ));
    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(o) : "r"(w));
    return o;
}
#if EXPSEQ == 1
#define EXP2_E4M3X2 exp2_e4m3x2_s16m2
#elif EXPSEQ == 2
#define EXP2_E4M3X2 exp2_e4m3x2_g14
#else
#define EXP2_E4M3X2 exp2_e4m3x2_s16q
#endif
#ifdef PDUMP
// debug build: every P register (x' of its 4 elements, the 4 E4M3 codes, emulated or not) to global memory
__device__ float4* g_dx;
__device__ uint2* g_dp;
__device__ unsigned int* g_dcnt;
__device__ unsigned int g_dmax;
__device__ unsigned int g_dstride;
#endif
// one P register: E4M3 of 2^x' for x' = s f - mu of 4 scores of one row (byte i = element i)
__device__ __forceinline__ u32 pexp4(const bool emu, float s0, float s1, float s2, float s3, float f, float mu) {
    const float x0 = fmaf(s0, f, -mu), x1 = fmaf(s1, f, -mu), x2 = fmaf(s2, f, -mu), x3 = fmaf(s3, f, -mu);
    u32 r;
    if (emu) r = e4m3_quad(EXP2_E4M3X2(x0, x1), EXP2_E4M3X2(x2, x3));
    else r = (u32)f2e4m3x2(ex2(x0), ex2(x1)) | ((u32)f2e4m3x2(ex2(x2), ex2(x3)) << 16);
#ifdef PDUMP
    if (g_dx) {
        const unsigned int i = atomicAdd(g_dcnt, 1u);
        if (i % g_dstride == 0 && i / g_dstride < g_dmax) {
            g_dx[i / g_dstride] = make_float4(x0, x1, x2, x3); g_dp[i / g_dstride] = make_uint2(r, emu ? 1u : 0u);
        }
    }
#endif
    return r;
}
__device__ __forceinline__ float fast_cos(float x) { float r; asm("cos.approx.f32 %0, %1;\n" : "=f"(r) : "f"(x)); return r; }
__device__ __forceinline__ float fast_sin(float x) { float r; asm("sin.approx.f32 %0, %1;\n" : "=f"(r) : "f"(x)); return r; }
__device__ __forceinline__ void cos_sin(float ang, float& c, float& s) {
    float k = rintf(ang * 0.15915494309189535f);
    float r = fmaf(k, -6.28125f, ang);
    r = fmaf(k, -0.0019353071693331003f, r);
    r = fmaf(k, -1.0253131677018246e-11f, r);
    c = fast_cos(r); s = fast_sin(r);
}

// wgmma descriptors
__device__ __forceinline__ u64 desc_encode(u32 x) { return (u64)((x & 0x3FFFF) >> 4); }
// MN-major 128B swizzle: rows of 128 B, 8-row atoms of 1024 B (SBO), LBO unused for a single atom.
__device__ __forceinline__ u64 make_desc_sw128(u32 addr) {
    return desc_encode(addr) | (desc_encode(16) << 16) | (desc_encode(1024) << 32) | (1ull << 62);
}

__device__ __forceinline__ void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void wgmma_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory"); }

// S[64 x 64] (+)= A[64 x 32] (e4m3, registers) * B[64 tokens x 32] (e4m3, smem K-major)
__device__ __forceinline__ void wgmma_qk(float (&d)[32], const u32 (&a)[4], u64 desc, int scale_d) {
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
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
}
// S16[64 x 16] = A[64 x 32] (e4m3, registers) * B[16 tokens x 32]
__device__ __forceinline__ void wgmma_qk16(float (&d)[8], const u32 (&a)[4], u64 desc, int scale_d) {
    asm volatile(
    "{\n.reg .pred p;\nsetp.ne.b32 p, %13, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 "
    "{%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, p, 1, 1;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
}
// S[64 x 64] (+)= Q[64 x 32] (e4m3, smem K-major 64B swizzle) * B[64 tokens x 32] (e4m3, smem K-major)
__device__ __forceinline__ void wgmma_qk_ss(float (&d)[32], u64 adesc, u64 bdesc, int scale_d) {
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
    : "l"(adesc), "l"(bdesc), "r"(scale_d));
}
__device__ __forceinline__ void wgmma_qk16_ss(float (&d)[8], u64 adesc, u64 bdesc, int scale_d) {
    asm volatile(
    "{\n.reg .pred p;\nsetp.ne.b32 p, %10, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 "
    "{%0, %1, %2, %3, %4, %5, %6, %7}, %8, %9, p, 1, 1;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
    : "l"(adesc), "l"(bdesc), "r"(scale_d));
}
// O[64 x 64] += P[64 x 16] (f16, registers) * V[16 tokens x 64] (f16, smem MN-major SW128)
__device__ __forceinline__ void wgmma_pv(float (&d)[36], const u32 (&a)[4], u64 desc) {
    asm volatile(
    "{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
    "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
    "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
    "{%32, %33, %34, %35}, %36, p, 1, 1, 1;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
      "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
      "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
      "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}

// O[64 x 72] += P[64 x 32] (e4m3, registers) * V^T[72 x 32] (e4m3, smem K-major 64B swizzle); rows 64..71 of
// V^T are ones, so accumulator columns 64..71 (d[32..35]) carry the row sums of the E4M3 P.
__device__ __forceinline__ void wgmma_pv72(float (&d)[36], const u32 (&a)[4], u64 desc) {
    asm volatile(
    "{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 "
    "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
    "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35}, "
    "{%36, %37, %38, %39}, %40, p, 1, 1;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
      "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
      "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
      "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
      "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}

// K tiles: K-major with the 64-byte swizzle (each token's 64 B contiguous, 16-byte chunks permuted by
// (row / 2) % 4), 4 KB per head; head 1's rows are token-pair swapped (row = tok ^ 1) so that a producer
// instruction's 8-lane phase (one token, 8 chunks over both heads) hits distinct banks (cp.async fills are slow
// when a 128-byte source row is scattered in 16-byte pieces). Columns of head 1's scores are then tokens col ^ 1,
// and its converted V rows are swapped the same way. V raw rows: [tok][64] per head, heads VH apart.
#define KH 4096
#ifndef NEWW
#define NEWW 1           // split weight of a unit's new-token slot (positions)
#endif
#define VH (BN * 64 + 64)
#define VTB (72 * 64)    // V^T buffer: 64 dim rows + 8 rows of ones (E4M3 1.0)
__device__ __forceinline__ u32 ksw_off(int r, int chunk) { return r * 64 + ((chunk ^ ((r >> 1) & 3)) << 4); }
// K-major 64B swizzle: 8-row groups of 512 B (SBO); LBO unused
__device__ __forceinline__ u64 make_desc_sw64(u32 addr) {
    return desc_encode(addr) | (desc_encode(16) << 16) | (desc_encode(512) << 32) | (2ull << 62);
}
__device__ __forceinline__ u32 v16_off(int tok, int chunk) { return tok * 128 + ((chunk ^ (tok & 7)) << 4); }

// One warpgroup's online softmax state for its 64 rows: each thread owns rows (warp*16 + lane/4) and +8.
struct Soft { float m[2]; float l[2]; };

__device__ __forceinline__ void softmax_tile(float (&s)[32], Soft& st, float (&o)[36], float f, u32 (&pa)[4][4]) {
    // s: accumulator layout, s[j*4 + 0..1] row0 cols 8j+2c+{0,1}; s[j*4+2..3] row1.
    float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        mx0 = fmaxf(mx0, fmaxf(s[j * 4 + 0], s[j * 4 + 1]));
        mx1 = fmaxf(mx1, fmaxf(s[j * 4 + 2], s[j * 4 + 3]));
    }
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 1));
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 2));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 1));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 2));
    float mn0 = fmaxf(st.m[0], mx0 * f), mn1 = fmaxf(st.m[1], mx1 * f);
    float mu0 = (mn0 == -INFINITY) ? 0.f : mn0, mu1 = (mn1 == -INFINITY) ? 0.f : mn1;
    float a0 = ex2(st.m[0] - mu0), a1 = ex2(st.m[1] - mu1);
    st.m[0] = mn0; st.m[1] = mn1;
    mu0 -= PSH; mu1 -= PSH;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        float p0 = ex2(fmaf(s[j * 4 + 0], f, -mu0));
        float p1 = ex2(fmaf(s[j * 4 + 1], f, -mu0));
        float p2 = ex2(fmaf(s[j * 4 + 2], f, -mu1));
        float p3 = ex2(fmaf(s[j * 4 + 3], f, -mu1));
        // A fragment for k16 chunk kk = j/2: j even -> regs 0 (row0), 1 (row1); j odd -> regs 2, 3.
        pa[j >> 1][(j & 1) * 2 + 0] = f2_to_f16x2(p0, p1);
        pa[j >> 1][(j & 1) * 2 + 1] = f2_to_f16x2(p2, p3);
    }
    // row sums of the f16 probabilities (the values P V uses)
    u32 h0 = hadd2(hadd2(hadd2(pa[0][0], pa[0][2]), hadd2(pa[1][0], pa[1][2])), hadd2(hadd2(pa[2][0], pa[2][2]), hadd2(pa[3][0], pa[3][2])));
    u32 h1 = hadd2(hadd2(hadd2(pa[0][1], pa[0][3]), hadd2(pa[1][1], pa[1][3])), hadd2(hadd2(pa[2][1], pa[2][3]), hadd2(pa[3][1], pa[3][3])));
    st.l[0] = st.l[0] * a0 + (h2f_lo(h0) + h2f_hi(h0));
    st.l[1] = st.l[1] * a1 + (h2f_lo(h1) + h2f_hi(h1));
    if (!__all_sync(0xffffffff, (a0 == 1.f) & (a1 == 1.f))) {
#pragma unroll
        for (int j = 0; j < 9; ++j) {
            o[j * 4 + 0] *= a0; o[j * 4 + 1] *= a0;
            o[j * 4 + 2] *= a1; o[j * 4 + 3] *= a1;
        }
    }
}

// The same with E4M3 P (A fragments of the two k32 steps of P V): register r of step k holds row r0 (r even) or
// r1 (r odd), score columns 32 k + 16 (r / 2) + {2q, 2q + 1, 8 + 2q, 9 + 2q} (q = lane % 4): positions 4q .. 4q + 3
// of V^T as built by the transpose.
__device__ __forceinline__ u32 h2_to_e4m3x4(u32 a, u32 b) {
    unsigned short x, y;
    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(x) : "r"(a));
    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(y) : "r"(b));
    return (u32)x | ((u32)y << 16);
}
// Exact online softmax of a cached tile with E4M3 P against the running max (P in [0, 2^PSH]); the row sums come
// out of P V (the ones rows of V^T), so only the max is reduced here. O (with its row-sum columns) and the new
// tokens' partial sums st.l are rescaled when some row's max grew.
__device__ __forceinline__ void softmax_tile8(float (&s)[32], Soft& st, float (&o)[36], float f, u32 (&p8)[2][4]) {
    float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        mx0 = fmaxf(mx0, fmaxf(s[j * 4 + 0], s[j * 4 + 1]));
        mx1 = fmaxf(mx1, fmaxf(s[j * 4 + 2], s[j * 4 + 3]));
    }
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 1));
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 2));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 1));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 2));
    const float mn0 = fmaxf(st.m[0], mx0 * f), mn1 = fmaxf(st.m[1], mx1 * f);
    float mu0 = (mn0 == -INFINITY) ? 0.f : mn0, mu1 = (mn1 == -INFINITY) ? 0.f : mn1;
    const float a0 = ex2(st.m[0] - mu0), a1 = ex2(st.m[1] - mu1);
    st.m[0] = mn0; st.m[1] = mn1;
    if (!__all_sync(0xffffffff, (a0 == 1.f) & (a1 == 1.f))) {
#pragma unroll
        for (int j = 0; j < 9; ++j) {
            o[j * 4 + 0] *= a0; o[j * 4 + 1] *= a0;
            o[j * 4 + 2] *= a1; o[j * 4 + 3] *= a1;
        }
        st.l[0] *= a0; st.l[1] *= a1;
    }
    mu0 -= PSH; mu1 -= PSH;
    // register r of k32 step k: row r0 (r even) / r1 (r odd), score column blocks j = 4k + 2 (r / 2) and j + 1;
    // registers whose bit k * 4 + r of EMASK_T8 is set use the MUFU-free sequence
#pragma unroll
    for (int k = 0; k < 2; ++k)
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int j = 4 * k + 2 * (r >> 1), e = (r & 1) * 2;
            p8[k][r] = pexp4((EMASK_T8 >> (k * 4 + r)) & 1, s[j * 4 + e], s[j * 4 + e + 1], s[(j + 1) * 4 + e], s[(j + 1) * 4 + e + 1], f, e ? mu1 : mu0);
        }
}
__device__ __forceinline__ u32 prmt(u32 a, u32 b, u32 sel) {
    u32 d; asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(b), "r"(sel)); return d;
}
__device__ __forceinline__ void ldsm_x4_t(u32& r0, u32& r1, u32& r2, u32& r3, u32 addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr) : "memory");
}
__device__ __forceinline__ void stsm_x4(u32 addr, u32 r0, u32 r1, u32 r2, u32 r3) {
    asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};\n"
                 :: "r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}

#ifndef STALE
#define STALE 1
#endif
// Fast path: p = 2^(s f - m) against the running row max m, kept as is (no row max, no rescale; p above 1 is fine
// in f16 / f32). Returns false when some row of the warp may have outgrown m (a thread's f16 partial row sum above
// 2^14, or not finite, e.g. m = -inf before a segment's first tile); the scores are then recomputed (requk) and the
// exact softmax runs.
__device__ __forceinline__ bool softmax_fast(const float (&s)[32], Soft& st, float f, u32 (&pa)[4][4]) {
    const float m0 = st.m[0], m1 = st.m[1];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float p0 = ex2(fmaf(s[j * 4 + 0], f, -m0));
        const float p1 = ex2(fmaf(s[j * 4 + 1], f, -m0));
        const float p2 = ex2(fmaf(s[j * 4 + 2], f, -m1));
        const float p3 = ex2(fmaf(s[j * 4 + 3], f, -m1));
        pa[j >> 1][(j & 1) * 2 + 0] = f2_to_f16x2(p0, p1);
        pa[j >> 1][(j & 1) * 2 + 1] = f2_to_f16x2(p2, p3);
    }
    u32 h0 = hadd2(hadd2(hadd2(pa[0][0], pa[0][2]), hadd2(pa[1][0], pa[1][2])), hadd2(hadd2(pa[2][0], pa[2][2]), hadd2(pa[3][0], pa[3][2])));
    u32 h1 = hadd2(hadd2(hadd2(pa[0][1], pa[0][3]), hadd2(pa[1][1], pa[1][3])), hadd2(hadd2(pa[2][1], pa[2][3]), hadd2(pa[3][1], pa[3][3])));
    const float s0 = h2f_lo(h0) + h2f_hi(h0), s1 = h2f_lo(h1) + h2f_hi(h1);
    if (!__all_sync(0xffffffff, (s0 <= 16384.f) & (s1 <= 16384.f))) return false;
    st.l[0] += s0; st.l[1] += s1;
    return true;
}
// the same with the decision taken over the whole warpgroup (named barrier `bar`, 128 threads): either every warp
// keeps its fast-path P or every warp redoes the tile
// ping-pong of the two consumer warpgroups over the tensor core: warpgroup w runs its GEMM phase (P V of a tile,
// then QK of the next) between bar.sync 4 + w and bar.arrive 4 + (1 - w), so one warpgroup's softmax overlaps the
// other's GEMMs
__device__ __forceinline__ void pp_sync(int wg) { asm volatile("bar.sync %0, 256;\n" :: "r"(4 + wg) : "memory"); }
__device__ __forceinline__ void pp_arrive(int wg) { asm volatile("bar.arrive %0, 256;\n" :: "r"(5 - wg) : "memory"); }
__device__ __forceinline__ bool softmax_fast_wg(const float (&s)[32], Soft& st, float f, u32 (&pa)[4][4], int bar) {
    const float m0 = st.m[0], m1 = st.m[1];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float p0 = ex2(fmaf(s[j * 4 + 0], f, -m0));
        const float p1 = ex2(fmaf(s[j * 4 + 1], f, -m0));
        const float p2 = ex2(fmaf(s[j * 4 + 2], f, -m1));
        const float p3 = ex2(fmaf(s[j * 4 + 3], f, -m1));
        pa[j >> 1][(j & 1) * 2 + 0] = f2_to_f16x2(p0, p1);
        pa[j >> 1][(j & 1) * 2 + 1] = f2_to_f16x2(p2, p3);
    }
    u32 h0 = hadd2(hadd2(hadd2(pa[0][0], pa[0][2]), hadd2(pa[1][0], pa[1][2])), hadd2(hadd2(pa[2][0], pa[2][2]), hadd2(pa[3][0], pa[3][2])));
    u32 h1 = hadd2(hadd2(hadd2(pa[0][1], pa[0][3]), hadd2(pa[1][1], pa[1][3])), hadd2(hadd2(pa[2][1], pa[2][3]), hadd2(pa[3][1], pa[3][3])));
    const float s0 = h2f_lo(h0) + h2f_hi(h0), s1 = h2f_lo(h1) + h2f_hi(h1);
    const int okp = (s0 <= 16384.f) & (s1 <= 16384.f);
    int ok;
    asm volatile("{\n.reg .pred p, q;\nsetp.ne.b32 p, %1, 0;\nbar.red.and.pred q, %2, 128, p;\nselp.b32 %0, 1, 0, q;\n}\n"
                 : "=r"(ok) : "r"(okp), "r"(bar) : "memory");
    if (!ok) return false;
    st.l[0] += s0; st.l[1] += s1;
    return true;
}
__device__ __forceinline__ void ldsm_x4(u32& r0, u32& r1, u32& r2, u32& r3, u32 addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr) : "memory");
}
__device__ __forceinline__ void mma_e4m3(float* d, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// This warp's 16 rows of S, in the wgmma accumulator layout (which matches mma.sync's per n-tile), recomputed
// with per-warp mma.sync from the head's K tile (smem row = score column, as the wgmma reads it); the query
// fragments double as mma.sync A fragments (rows r0 / r1, k halves).
__device__ __forceinline__ void requk(float (&s)[32], const u32 (&qa)[2][4], u32 kbase, int lane) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        s[j * 4 + 0] = s[j * 4 + 1] = s[j * 4 + 2] = s[j * 4 + 3] = 0.f;
        u32 b0, b1, b2, b3;
        const int r = 8 * j + (lane & 7);
        ldsm_x4(b0, b1, b2, b3, kbase + ksw_off(r, lane >> 3));
        mma_e4m3(&s[j * 4], qa[0][0], qa[0][1], qa[0][2], qa[0][3], b0, b1);
        mma_e4m3(&s[j * 4], qa[1][0], qa[1][1], qa[1][2], qa[1][3], b2, b3);
    }
}

// Unit u's attended cached tokens [lo, seq) and its share n = seq - lo + 1 of the concatenation.
__device__ __forceinline__ int unit_seq(const Params& P, int u) { return P.seq_lens[u / (P.HKV / 2)]; }
__device__ __forceinline__ int unit_lo(const Params& P, int seq) { return P.window > 0 ? max(seq - P.window + 1, 0) : 0; }
// Warp-cooperative scan over the units: total of all shares, and the unit containing global position g with
// its start (u = U if g is past the end). Every lane gets the results.
__device__ __forceinline__ void find_unit(const Params& P, int g, int& u, int& ustart, int& total) {
    const int lane = threadIdx.x & 31;
    int base = 0;
    u = P.U; ustart = 0;
    bool found = false;
    for (int c0 = 0; c0 < P.U; c0 += 32) {
        const int uu = c0 + lane;
        int n = 0;
        if (uu < P.U) { const int sq = unit_seq(P, uu); n = sq - unit_lo(P, sq) + NEWW; }
        int x = n;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) { const int y = __shfl_up_sync(0xffffffff, x, o); if (lane >= o) x += y; }
        const int excl = base + x - n;
        const unsigned m = __ballot_sync(0xffffffff, n > 0 && g >= excl && g < excl + n);
        if (!found && m) { const int src = __ffs(m) - 1; u = c0 + src; ustart = __shfl_sync(0xffffffff, excl, src); found = true; }
        base += __shfl_sync(0xffffffff, x, 31);
    }
    total = base;
}
__device__ __forceinline__ void mbar_init(u64* b, int cnt) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(smem_u32(b)), "r"(cnt));
}
__device__ __forceinline__ void mbar_arrive(u64* b) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(smem_u32(b)) : "memory");
}
__device__ __forceinline__ void mbar_wait(u64* b, u32 parity) {
    asm volatile("{\n.reg .pred p;\nWAIT_%=: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra WAIT_%=;\n}\n"
                 :: "r"(smem_u32(b)), "r"(parity) : "memory");
}
__device__ __forceinline__ void cp_arrive_noinc(u64* b) {
    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" :: "r"(smem_u32(b)) : "memory");
}

struct Smem {
    u64 full[NST];
    u64 empty[NST];
    alignas(1024) unsigned char k[NST][2 * KH];
    alignas(128) unsigned char v[NST][2 * VH];
    alignas(1024) unsigned char q[2][64 * 64];     // per warpgroup: its 64 query rows (E4M3, K-major 64B swizzle)
    alignas(1024) unsigned char vt[2][2][VTB];      // per warpgroup, two buffers: V^T (E4M3, K-major 64B swizzle,
                                                   // 64 dim rows + 8 rows of ones);
                                                   // before the loop of a segment, the new tokens' values and keys
};

extern "C" __global__ void __launch_bounds__(384, MINB) wide_bal(Params P) {
    extern __shared__ __align__(1024) unsigned char smem_raw[];
    unsigned char* base = smem_raw + ((1024 - (smem_u32(smem_raw) & 1023)) & 1023);
    Smem& sm = *reinterpret_cast<Smem*>(base);
    asm volatile("griddepcontrol.launch_dependents;\n" ::);
    const int tid = threadIdx.x;
    const int G = P.HQ / P.HKV;
    const int L = P.L;
    const int NHP = P.HKV / 2;
    const int QKVW = (2 * P.HQ + 2 * P.HKV) * D;
    const int c = blockIdx.x;
    int u0, us0, total;
    find_unit(P, 0, u0, us0, total);
    const int per = (total + P.P - 1) / P.P;
    const int g0 = c * per;
    const int g1 = min(g0 + per, total);
    if (g0 >= g1) return;
    find_unit(P, g0, u0, us0, total);
    if (tid == 0) {
        for (int i = 0; i < NST; ++i) { mbar_init(&sm.full[i], 128); mbar_init(&sm.empty[i], 256); }
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    __syncthreads();

    if (tid >= 256) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(PREG));
        // ---------------- producer: warp pw gathers rows 16 pw .. 16 pw + 15 of each tile, 8 lanes per 128-byte
        // row (chunk l % 8: head l / 4), 4 rows per instruction
        const int pt_i = tid - 256, pw = pt_i >> 5, l = tid & 31;
        const int rsub = l >> 3, ch = l & 7, hsw = ch >> 2;
        const u32 rowb = P.HKV * D;
        auto bar_prod = [&]() { asm volatile("bar.sync 3, 128;\n" ::: "memory"); };
        int it = 0;                                    // ring position
        int u = u0, ustart = us0;
        for (int g = g0; g < g1; ) {
            const int seq = unit_seq(P, u), lo = unit_lo(P, seq), n = seq - lo + NEWW;
            const int seg_end = min(g1, ustart + n);
            const int start = lo + (g - ustart), end = min(lo + (seg_end - ustart), seq);
            const int nt = end > start ? (end - start + BN - 1) / BN : 0;
            const int b = u / NHP, hp = u % NHP;
            const int* pt_row = P.page_table + (size_t)b * P.pt_stride;
            const unsigned char* kbase = P.k_cache + hp * 2 * D + ch * 16;
            const unsigned char* vbase = P.v_cache + hp * 2 * D + ch * 16;
            if (nt > 0 && P.page == 1) {
                // page-table entries two tiles ahead in registers: lane l holds row 16 pw + l % 16
                const int myrow = 16 * pw + (l & 15);
                auto pt_load = [&](int tok) -> int {
                    int v = 0;
                    if (tok < end) asm volatile("ld.global.nc.b32 %0, [%1];\n" : "=r"(v) : "l"(pt_row + tok));
                    return v;
                };
                int q0 = pt_load(start + myrow), q1 = pt_load(start + BN + myrow);
                for (int i = 0; i < nt; ++i, ++it) {
                    const int stg = it % NST;
                    if (it >= NST) mbar_wait(&sm.empty[stg], ((it / NST) - 1) & 1);
                    const int pcur = q0;
                    q0 = q1;
                    q1 = pt_load(start + (i + 2) * BN + myrow);
                    const u32 kdst = smem_u32(sm.k[stg]) + hsw * KH, vdst = smem_u32(sm.v[stg]) + hsw * VH;
                    const int lim = end - (start + i * BN);
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        const int tk = 16 * pw + 4 * r + rsub;
                        const size_t off = (size_t)(unsigned)__shfl_sync(0xffffffff, pcur, 4 * r + rsub) * rowb;
                        cp_async16(kdst + ksw_off(tk ^ hsw, ch & 3), kbase + off, tk < lim);
                        cp_async16(vdst + tk * 64 + (((ch & 3) ^ ((tk >> 1) & 3)) << 4), vbase + off, tk < lim);
                    }
                    cp_arrive_noinc(&sm.full[stg]);
                }
            } else if (nt > 0) {
                for (int i = 0; i < nt; ++i, ++it) {
                    const int stg = it % NST;
                    if (it >= NST) mbar_wait(&sm.empty[stg], ((it / NST) - 1) & 1);
                    const u32 kdst = smem_u32(sm.k[stg]) + hsw * KH, vdst = smem_u32(sm.v[stg]) + hsw * VH;
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        const int tk = 16 * pw + 4 * r + rsub;
                        const int tok = start + i * BN + tk;
                        const bool ok = tok < end;
                        const unsigned row = ok ? (unsigned)(pt_row[tok / P.page] * P.page + tok % P.page) : 0u;
                        const size_t off = (size_t)row * rowb;
                        cp_async16(kdst + ksw_off(tk ^ hsw, ch & 3), kbase + off, ok);
                        cp_async16(vdst + tk * 64 + (((ch & 3) ^ ((tk >> 1) & 3)) << 4), vbase + off, ok);
                    }
                    cp_arrive_noinc(&sm.full[stg]);
                }
            }
            g = seg_end; ustart += n; ++u;
        }
        cp_wait<0>();
        return;
    }
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(CREG));

    // ---------------- consumers: warpgroup wg = KV head 2 hp + wg of each segment's unit
    const int wg = tid >> 7;
    if (wg == 1) pp_arrive(1);   // warpgroup 0 goes first
    const int t = tid & 127;
    const int warp = t >> 5, lane = t & 31;
    const float ks = *P.k_scale, vs = *P.v_scale;
    const float f = ks * P.qscale;
    // this thread's rows r0 = warp*16 + lane/4, r1 = r0 + 8 (block tokens j0, j1); accumulator columns cc + 8j
    const int r0 = warp * 16 + (lane >> 2), r1 = r0 + 8;
    const int j0 = r0 / G, j1 = r1 / G;
    const int cq = (lane & 3) * 4, cc = (lane & 3) * 2;
    const int M = 8 * L;  // rows per KV head (64)
    // wgmma descriptors: low words (start address | LBO) per stage, constant high words (SBO | layout)
    const u32 kd_lo0 = ((smem_u32(sm.k[0]) + wg * KH) & 0x3FFFF) >> 4 | (1u << 16);
    const u32 kd_hi = (512u >> 4) | (2u << 30);
    const u64 qd = ((u64)kd_hi << 32) | ((smem_u32(sm.q[wg]) & 0x3FFFF) >> 4 | (1u << 16));
    u16* v16 = reinterpret_cast<u16*>(sm.vt[wg][0]);   // the new tokens' f16 values and keys (before the loop)
    const u64 vtd = ((u64)kd_hi << 32) | ((smem_u32(sm.vt[wg][0]) & 0x3FFFF) >> 4 | (1u << 16));
    // V transpose: warp w takes dims 16 w .. 16 w + 15 of all 64 tokens: ldmatrix.trans of 8-token x 16-dim blocks
    // (score columns 32 x + 8 m + 0..7 for lane group m, rows swapped in pairs for head 1 as its K rows), then
    // bytes regrouped (prmt) into rows of V^T and stored with stmatrix. Score column order within each 16-column
    // block: position 4 q + i holds column 8 (i / 2) + 2 q + i % 2, which is the order of the P registers.
    // Lanes of row group c8 >= 4 swap their even / odd dim words so that each stored 8-row matrix mixes dim parities
    // (distinct banks under the 64B swizzle).
    const int lm = lane >> 3, lr = lane & 7;
    const int vrow = (8 * lm + lr) ^ wg;
    const u32 vt_src0 = smem_u32(sm.v[0]) + wg * VH + vrow * 64 + ((warp ^ ((vrow >> 1) & 3)) << 4);
    const int vtdim = 16 * warp + 2 * lr + ((lm & 1) ? (lr < 4) : (lr >= 4));
    const u32 vt_dst0 = smem_u32(sm.vt[wg][0]) + vtdim * 64 + (((lm >> 1) ^ ((vtdim >> 1) & 3)) << 4);
    const u32 selA = (lane >> 2) < 4 ? 0x6420u : 0x7531u, selB = selA ^ 0x1111u;
    if (t < 64) *reinterpret_cast<uint4*>(sm.vt[wg][t >> 5] + 64 * 64 + (t & 31) * 16) = make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u);
    int it = 0;
    int u = u0, ustart = us0;
    for (int g = g0; g < g1; ) {
        const int seq = unit_seq(P, u), lo = unit_lo(P, seq), n = seq - lo + NEWW;
        const int seg_end = min(g1, ustart + n);
        const int start = lo + (g - ustart), end = min(lo + (seg_end - ustart), seq);
        const int nt = end > start ? (end - start + BN - 1) / BN : 0;
        const int b = u / NHP, hp = u % NHP;
        const int kvh = hp * 2 + wg;
        // ---- queries (RMS norm, RoPE, FP8) as FP8 wgmma A fragments: k32 step ksx, a0: row r0,
        // k = 4*(lane%4)+0..3; a1: row r1; a2: row r0, k+16; a3: row r1, k+16
        {
            u32 qa[2][4];
            float qv[2][16];   // [row][k32 step*8 + half*4 + e]
#pragma unroll
            for (int rr = 0; rr < 2; ++rr) {
                const int r = rr ? r1 : r0;
                const u16* src = P.qkv + (size_t)(b * L + r / G) * QKVW + (size_t)(kvh * G + r % G) * D;
#pragma unroll
                for (int ksx = 0; ksx < 2; ++ksx)
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        uint2 raw = *reinterpret_cast<const uint2*>(src + ksx * 32 + h * 16 + cq);
                        qv[rr][ksx * 8 + h * 4 + 0] = bf16_to_f(raw.x & 0xffff);
                        qv[rr][ksx * 8 + h * 4 + 1] = bf16_to_f(raw.x >> 16);
                        qv[rr][ksx * 8 + h * 4 + 2] = bf16_to_f(raw.y & 0xffff);
                        qv[rr][ksx * 8 + h * 4 + 3] = bf16_to_f(raw.y >> 16);
                    }
            }
#pragma unroll
            for (int rr = 0; rr < 2; ++rr) {
                float ss = 0.f;
#pragma unroll
                for (int e = 0; e < 16; ++e) ss += qv[rr][e] * qv[rr][e];
                ss += __shfl_xor_sync(0xffffffff, ss, 1);
                ss += __shfl_xor_sync(0xffffffff, ss, 2);
                const float rs = rsqrtf(ss / D + 1e-5f);
                const float pos = (float)(seq + (rr ? j1 : j0));
#pragma unroll
                for (int ksx = 0; ksx < 2; ++ksx)
#pragma unroll
                    for (int h = 0; h < 2; ++h)
#pragma unroll
                        for (int e = 0; e < 4; e += 2) {
                            float x0 = qv[rr][ksx * 8 + h * 4 + e] * rs, x1 = qv[rr][ksx * 8 + h * 4 + e + 1] * rs;
                            if (P.has_rope) {
                                const int dim = ksx * 32 + h * 16 + cq + e;
                                float cs, sn; cos_sin(pos * P.inv_freq[dim >> 1], cs, sn);
                                const float y0 = x0 * cs - x1 * sn, y1 = x0 * sn + x1 * cs;
                                x0 = y0; x1 = y1;
                            }
                            qv[rr][ksx * 8 + h * 4 + e] = x0; qv[rr][ksx * 8 + h * 4 + e + 1] = x1;
                        }
            }
#pragma unroll
            for (int ksx = 0; ksx < 2; ++ksx)
#pragma unroll
                for (int h = 0; h < 2; ++h)
#pragma unroll
                    for (int rr = 0; rr < 2; ++rr) {
                        const float* v = &qv[rr][ksx * 8 + h * 4];
                        qa[ksx][h * 2 + rr] = (u32)f2e4m3x2(v[0], v[1]) | ((u32)f2e4m3x2(v[2], v[3]) << 16);
                    }
            // to shared memory (the QK GEMMs' A operand; the previous segment's GEMMs are complete)
#pragma unroll
            for (int ksx = 0; ksx < 2; ++ksx)
#pragma unroll
                for (int h = 0; h < 2; ++h)
#pragma unroll
                    for (int rr = 0; rr < 2; ++rr) {
                        const int kb = ksx * 32 + h * 16 + cq;
                        asm volatile("st.shared.b32 [%0], %1;\n" :: "r"(smem_u32(sm.q[wg]) + ksw_off(rr ? r1 : r0, kb >> 4) + (kb & 15)), "r"(qa[ksx][h * 2 + rr]) : "memory");
                    }
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        }
        float o[36];   // O and (columns 64..71) the cached tiles' row sums
#pragma unroll
        for (int i = 0; i < 36; ++i) o[i] = 0.f;
        Soft st; st.m[0] = st.m[1] = -INFINITY; st.l[0] = st.l[1] = 0.f;

        // ---- the block's new tokens (the segment that ends the unit): built, stored to the cache, attended
        if (seg_end == ustart + n) {
            unsigned char* vn16 = reinterpret_cast<unsigned char*>(v16);   // 16 rows f16 swizzled (2 KB)
            unsigned char* kn = vn16 + 2048;                                 // 16 rows K-major SW64 (1 KB)
            // thread t < 8 L: token i = t / 8, dims (t % 8) * 8 .. + 7
            if (t < 8 * L) {
                const int i = t >> 3, d0 = (t & 7) * 8;
                const u16* src = P.qkv + (size_t)(b * L + i) * QKVW + (size_t)(P.HQ + kvh) * D;
                float kx[8], vx[8];
                const uint4 kr = *reinterpret_cast<const uint4*>(src + d0);
                const uint4 vr = *reinterpret_cast<const uint4*>(src + P.HKV * D + d0);
                const u32 kw[4] = {kr.x, kr.y, kr.z, kr.w}, vw[4] = {vr.x, vr.y, vr.z, vr.w};
                float ss = 0.f;
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    kx[2 * e] = bf16_to_f(kw[e] & 0xffff); kx[2 * e + 1] = bf16_to_f(kw[e] >> 16);
                    vx[2 * e] = bf16_to_f(vw[e] & 0xffff); vx[2 * e + 1] = bf16_to_f(vw[e] >> 16);
                    ss += kx[2 * e] * kx[2 * e] + kx[2 * e + 1] * kx[2 * e + 1];
                }
                ss += __shfl_xor_sync(0xffffffff, ss, 1);
                ss += __shfl_xor_sync(0xffffffff, ss, 2);
                ss += __shfl_xor_sync(0xffffffff, ss, 4);
                const float rs = rsqrtf(ss / D + 1e-5f);
                const float pos = (float)(seq + i);
#pragma unroll
                for (int e = 0; e < 8; e += 2) {
                    float x0 = kx[e] * rs, x1 = kx[e + 1] * rs;
                    if (P.has_rope) {
                        float cs, sn; cos_sin(pos * P.inv_freq[(d0 + e) >> 1], cs, sn);
                        const float y0 = x0 * cs - x1 * sn, y1 = x0 * sn + x1 * cs; x0 = y0; x1 = y1;
                    }
                    kx[e] = x0 / ks; kx[e + 1] = x1 / ks;
                }
                u32 k8[2], v8[2];
                k8[0] = (u32)f2e4m3x2(kx[0], kx[1]) | ((u32)f2e4m3x2(kx[2], kx[3]) << 16);
                k8[1] = (u32)f2e4m3x2(kx[4], kx[5]) | ((u32)f2e4m3x2(kx[6], kx[7]) << 16);
                v8[0] = (u32)f2e4m3x2(vx[0] / vs, vx[1] / vs) | ((u32)f2e4m3x2(vx[2] / vs, vx[3] / vs) << 16);
                v8[1] = (u32)f2e4m3x2(vx[4] / vs, vx[5] / vs) | ((u32)f2e4m3x2(vx[6] / vs, vx[7] / vs) << 16);
                const long long row = P.cache_loc[b * L + i];
                *reinterpret_cast<uint2*>(P.k_cache + row * (P.HKV * D) + kvh * D + d0) = make_uint2(k8[0], k8[1]);
                *reinterpret_cast<uint2*>(P.v_cache + row * (P.HKV * D) + kvh * D + d0) = make_uint2(v8[0], v8[1]);
                *reinterpret_cast<uint2*>(kn + ksw_off(i, d0 >> 4) + (d0 & 8)) = make_uint2(k8[0], k8[1]);
                uint4 vh;
                vh.x = e4m3x2_to_f16x2(v8[0] & 0xffff); vh.y = e4m3x2_to_f16x2(v8[0] >> 16);
                vh.z = e4m3x2_to_f16x2(v8[1] & 0xffff); vh.w = e4m3x2_to_f16x2(v8[1] >> 16);
                *reinterpret_cast<uint4*>(vn16 + v16_off(i, d0 >> 3)) = vh;
            }
            // zero rows L..15 of kn / vn16
            for (int idx = t; idx < (16 - L) * 8; idx += 128) {
                const int i = L + idx / 8, d0 = (idx % 8) * 8;
                *reinterpret_cast<uint2*>(kn + ksw_off(i, d0 >> 4) + (d0 & 8)) = make_uint2(0, 0);
                *reinterpret_cast<uint4*>(vn16 + v16_off(i, d0 >> 3)) = make_uint4(0, 0, 0, 0);
            }
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
            wg_bar(1 + wg);
            float s16[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) s16[i] = 0.f;
            const u32 kb = smem_u32(kn);
            wgmma_fence();
            wgmma_qk16_ss(s16, qd, make_desc_sw64(kb), 0);
            wgmma_qk16_ss(s16, qd + 2, make_desc_sw64(kb + 32), 1);
            wgmma_commit();
            wgmma_wait<0>();
            // token i (column) visible to row iff i <= j(row) (i < L follows)
            float s[32];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int col = 8 * j + cc;
                if (j < 2) {
                    s[j * 4 + 0] = (col <= j0) ? s16[j * 4 + 0] : -INFINITY;
                    s[j * 4 + 1] = (col + 1 <= j0) ? s16[j * 4 + 1] : -INFINITY;
                    s[j * 4 + 2] = (col <= j1) ? s16[j * 4 + 2] : -INFINITY;
                    s[j * 4 + 3] = (col + 1 <= j1) ? s16[j * 4 + 3] : -INFINITY;
                } else {
                    s[j * 4 + 0] = s[j * 4 + 1] = s[j * 4 + 2] = s[j * 4 + 3] = -INFINITY;
                }
            }
            u32 pa[4][4];
            softmax_tile(s, st, o, f, pa);
            wgmma_fence();
            wgmma_pv(o, pa[0], make_desc_sw128(smem_u32(vn16)));
            wgmma_commit();
            wgmma_wait<0>();
            wg_bar(1 + wg);   // the new tokens' buffer is the loop's converted-V buffer
        }

        // ---- cached tiles. Ping-pong: a warpgroup's turn covers P V of tile i and QK of tile i + 1 (two wgmma
        // round trips); the next tile's data wait, proxy fence and V conversion (converted V double buffered) run
        // in the softmax phase. The segment's first tile (running max not yet set by the cached tokens) takes the
        // exact softmax; the others the stale-max fast path, redone exactly (QK again) on a warpgroup's overflow.
        if (nt > 0) {
            u32 pa[2][4];
#define VCONV(STG, VB)                                                                                              \
            {                                                                                                       \
                const u32 src = vt_src0 + (STG) * (2 * VH), dst = vt_dst0 + (VB);                                   \
                u32 x0, x1, x2, x3, x4, x5, x6, x7;                                                                 \
                ldsm_x4_t(x0, x1, x2, x3, src);                                                                     \
                ldsm_x4_t(x4, x5, x6, x7, src + 32 * 64);                                                           \
                stsm_x4(dst, prmt(x0, x1, selA), prmt(x0, x1, selB), prmt(x2, x3, selA), prmt(x2, x3, selB));       \
                stsm_x4(dst ^ 32, prmt(x4, x5, selA), prmt(x4, x5, selB), prmt(x6, x7, selA), prmt(x6, x7, selB));  \
            }
#define TILE_MASK(TBASE)                                                                                            \
            {                                                                                                       \
                const int w0 = seq + j0 - P.window + 1, w1 = seq + j1 - P.window + 1;                               \
                _Pragma("unroll")                                                                                   \
                for (int j = 0; j < 8; ++j)                                                                         \
                    _Pragma("unroll")                                                                               \
                    for (int e = 0; e < 2; ++e) {                                                                   \
                        const int tok = (TBASE) + ((8 * j + cc + e) ^ wg);                                          \
                        bool ok0 = tok < end, ok1 = tok < end;                                                      \
                        if (P.window > 0) { ok0 = ok0 && tok >= w0; ok1 = ok1 && tok >= w1; }                       \
                        if (!ok0) s[j * 4 + e] = -INFINITY;                                                         \
                        if (!ok1) s[j * 4 + 2 + e] = -INFINITY;                                                     \
                    }                                                                                               \
            }
            {
                const int stg = it % NST;
                mbar_wait(&sm.full[stg], (it / NST) & 1);
                asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
                float s[32];
                const u64 kd = ((u64)kd_hi << 32) | (kd_lo0 + stg * ((2 * KH) >> 4));
                pp_sync(wg);
                wgmma_fence();
                wgmma_qk_ss(s, qd, kd, 0);
                wgmma_qk_ss(s, qd + 2, kd + 2, 1);
                wgmma_commit();
                wgmma_wait<0>();
                pp_arrive(wg);
                VCONV(stg, 0)
                const int tbase = start;
                const bool edge = tbase + BN > end || (P.window > 0 && tbase < lo + L);
                if (edge) TILE_MASK(tbase)
                softmax_tile8(s, st, o, f, pa);
                mbar_arrive(&sm.empty[stg]);
                asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
                wg_bar(1 + wg);
                pp_sync(wg);
                wgmma_fence();
                wgmma_pv72(o, pa[0], vtd);
                wgmma_pv72(o, pa[1], vtd + 2);
                wgmma_commit();
                if (0 + 1 < nt) {
                    const int stn = (it + 1) % NST;
                    mbar_wait(&sm.full[stn], ((it + 1) / NST) & 1);
                    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
                }
                wgmma_wait<0>();
                ++it;
            }
            for (int i = 1; i < nt; ++i, ++it) {
                const int stg = it % NST;
                float s[32];
                const u64 kd = ((u64)kd_hi << 32) | (kd_lo0 + stg * ((2 * KH) >> 4));
                wgmma_fence();
                wgmma_qk_ss(s, qd, kd, 0);
                wgmma_qk_ss(s, qd + 2, kd + 2, 1);
                wgmma_commit();
                wgmma_wait<0>();
                pp_arrive(wg);
                const int tbase = start + i * BN;
                const bool edge = tbase + BN > end || (P.window > 0 && tbase < lo + L);
                if (edge) TILE_MASK(tbase)
                softmax_tile8(s, st, o, f, pa);
                VCONV(stg, (i & 1) * VTB)
                mbar_arrive(&sm.empty[stg]);
                asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
                wg_bar(1 + wg);
                pp_sync(wg);
                wgmma_fence();
                const u32 vb = (i & 1) * (VTB >> 4);
                wgmma_pv72(o, pa[0], vtd + vb);
                wgmma_pv72(o, pa[1], vtd + vb + 2);
                wgmma_commit();
                if (i + 1 < nt) {
                    const int stn = (it + 1) % NST;
                    mbar_wait(&sm.full[stn], ((it + 1) / NST) & 1);
                    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
                }
                wgmma_wait<0>();
            }
#undef VCONV
#undef TILE_MASK
            pp_arrive(wg);
        }

        // ---- partial of this segment: normalized output and log2-sum-exp for rows r0, r1 (slot u + c)
        float l0 = st.l[0] + __shfl_xor_sync(0xffffffff, st.l[0], 1);
        l0 += __shfl_xor_sync(0xffffffff, l0, 2);
        float l1 = st.l[1] + __shfl_xor_sync(0xffffffff, st.l[1], 1);
        l1 += __shfl_xor_sync(0xffffffff, l1, 2);
        l0 += o[32]; l1 += o[34];   // the cached tiles' sums (P V's ones columns)
        const float inv0 = (l0 > 0.f) ? vs / l0 : 0.f, inv1 = (l1 > 0.f) ? vs / l1 : 0.f;
        const size_t slot = (size_t)(u + c) * 2 + wg;
        float* po0 = P.po + (slot * M + r0) * D;
        float* po1 = P.po + (slot * M + r1) * D;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            *reinterpret_cast<float2*>(po0 + 8 * j + cc) = make_float2(o[j * 4 + 0] * inv0, o[j * 4 + 1] * inv0);
            *reinterpret_cast<float2*>(po1 + 8 * j + cc) = make_float2(o[j * 4 + 2] * inv1, o[j * 4 + 3] * inv1);
        }
        if ((lane & 3) == 0) {
            P.plse[slot * M + r0] = st.m[0] + (__log2f(l0 > 0.f ? l0 : 1.f) - PSH);
            P.plse[slot * M + r1] = st.m[1] + (__log2f(l1 > 0.f ? l1 : 1.f) - PSH);
        }
        g = seg_end; ustart += n; ++u;
    }
    if (wg == 0) pp_sync(0);
}
'''

CUDA_WC_SRC = r'''

// Verify attention for 8-token blocks. Work units are (request b, KV-head pair hp); unit u covers its attended
// cached tokens plus one slot for the block's new tokens, and the concatenation of all units is split evenly over
// the P CTAs, so a CTA may cover the end of one unit and the start of the next (segments). Each segment leaves a
// partial (normalized output and log2-sum-exp per query row) in slot u + c, merged by _merge_wide_kernel; the
// segment that reaches a unit's end also builds the block's new keys/values, stores them to the cache and
// attends to them (causally).
// Warps 0-3 / 4-7: consumer warpgroups for KV heads 2hp / 2hp + 1 with 64 query rows each (row r = block token
// r / 8, query head r % 8): QK^T on FP8 wgmma (queries in registers), P V on FP16 wgmma (P in registers, V
// converted to a swizzled FP16 tile). Warps 8-11: producer warpgroup gathering the 128-byte K/V rows of both heads
// with cp.async into an NST-stage ring (full/empty mbarriers). Two CTAs per SM: setmaxnreg moves registers from
// the producer (32) to the consumers (104).
#define INFINITY __int_as_float(0x7f800000)
typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;

#ifndef NST
#define NST 4            // ring stages
#endif
#ifndef MINB
#define MINB 2           // CTAs per SM
#endif
#ifndef CREG
#define CREG 104
#endif
#ifndef TP2
#define TP2 0            // cached tiles in pairs (128 columns per softmax; one CTA per SM, 224 consumer registers)
#endif
#ifndef PREG
#define PREG 32
#endif
#ifndef RTAU
#define RTAU 2.0f         // lazy rescale: a row may outgrow its running max by up to 2^RTAU
#endif
#ifndef PSH
#define PSH (8.f - RTAU) // P scale 2^PSH: P <= 2^(PSH + RTAU) = 256 (E4M3 P in [0, 256], as FA3's FP8 path)
#endif
#define BN 64            // tokens per tile
#define D 64

struct Params {
    const u16* qkv;          // bf16 [B, L, QKVW]
    const int* seq_lens;     // [B]
    const long long* cache_loc;  // [B*L]
    const int* page_table;   // [B, pt_stride]
    unsigned char* k_cache;  // fp8 rows of HKV*64
    unsigned char* v_cache;
    const float* k_scale;
    const float* v_scale;
    const float* inv_freq;   // [32]
    float* po;               // [slots, 2*M, 64]
    float* plse;             // [slots, 2*M]
    int pt_stride;
    float qscale;            // qk_scale * sm_scale * log2(e)
    int L, HQ, HKV, page, window, has_rope, P, U;
};

__device__ __forceinline__ u32 smem_u32(const void* p) {
    return (u32)__cvta_generic_to_shared(p);
}
__device__ __forceinline__ void cp_async16(u32 dst, const void* src, bool pred) {
    int sz = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(sz));
}
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N)); }
__device__ __forceinline__ void wg_bar(int id) { asm volatile("bar.sync %0, 128;\n" :: "r"(id)); }

__device__ __forceinline__ float bf16_to_f(u16 x) { return __uint_as_float(((u32)x) << 16); }
__device__ __forceinline__ u16 f2e4m3x2(float lo, float hi) {
    u16 r; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(r) : "f"(hi), "f"(lo)); return r;
}
__device__ __forceinline__ u32 e4m3x2_to_f16x2(u16 x) {
    u32 r; asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(r) : "h"(x)); return r;
}
__device__ __forceinline__ void e4m3x4_to_f16x4(u32 w, u32& lo, u32& hi) {
    asm("{\n.reg .b16 l, h;\nmov.b32 {l, h}, %2;\ncvt.rn.f16x2.e4m3x2 %0, l;\ncvt.rn.f16x2.e4m3x2 %1, h;\n}\n"
        : "=r"(lo), "=r"(hi) : "r"(w));
}
__device__ __forceinline__ u32 hadd2(u32 a, u32 b) { u32 r; asm("add.rn.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(b)); return r; }
__device__ __forceinline__ float h2f_lo(u32 x) {
    float r; asm("{\n.reg .b16 l, h;\nmov.b32 {l, h}, %1;\ncvt.f32.f16 %0, l;\n}\n" : "=f"(r) : "r"(x)); return r;
}
__device__ __forceinline__ float h2f_hi(u32 x) {
    float r; asm("{\n.reg .b16 l, h;\nmov.b32 {l, h}, %1;\ncvt.f32.f16 %0, h;\n}\n" : "=f"(r) : "r"(x)); return r;
}
__device__ __forceinline__ u32 f2_to_f16x2(float lo, float hi) {
    u32 r; asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo)); return r;
}
__device__ __forceinline__ float ex2(float x) { float r; asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x)); return r; }
#ifndef EMASK_WC
#define EMASK_WC 0x5252
#endif

// ---- exp2 -> E4M3 without MUFU (dev/expsearch; dev/expint/README.md). x' = s f - (m - PSH) from the caller's FFMA.
#ifndef EXPSEQ
#define EXPSEQ 0
#endif
__device__ __forceinline__ u32 e4m3_quad(u16 lo, u16 hi) {
    u32 r; asm("mov.b32 %0, {%1, %2};" : "=r"(r) : "h"(lo), "h"(hi)); return r;
}
// s16q (families "square form"): t = fma.rn.f32(x', 2^-139, 14746 * 2^-149) is an fp32 DENORMAL whose bits are
// k = RNE(1024 x' + 14746) (non-.ftz on purpose); L = sat_u16 pack (k0, k1) (x' < -14.4, -inf -> 0) = f16 bits of
// 2^n (1 + f); L' = 0.5 (1 + f), C = 2^n (1 + 20/1024); r = L L' + C ~ 2^x' (f16x2); cvt.rn.satfinite.e4m3x2.f16x2.
__device__ __forceinline__ u16 exp2_e4m3x2_s16q(float x0, float x1) {
    u32 t0, t1, L, Lh, C, r; u16 o;
    asm("fma.rn.f32 %0, %1, 0f00000400, 0f0000399A;" : "=r"(t0) : "f"(x0));
    asm("fma.rn.f32 %0, %1, 0f00000400, 0f0000399A;" : "=r"(t1) : "f"(x1));
    asm("cvt.pack.sat.u16.s32 %0, %1, %2;" : "=r"(L) : "r"(t1), "r"(t0));
    asm("lop3.b32 %0, %1, 0x03FF03FF, 0x38003800, 0xEA;" : "=r"(Lh) : "r"(L));
    asm("lop3.b32 %0, %1, 0x7C007C00, 0x00140014, 0xEA;" : "=r"(C) : "r"(L));
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(L), "r"(Lh), "r"(C));
    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(o) : "r"(r));
    return o;
}
// s16m2 (families, multiplicative degree 2): m = 1 + f; q = (A m + B1) m + C ~ 2^f / (1 + f); r = L q.
__device__ __forceinline__ u16 exp2_e4m3x2_s16m2(float x0, float x1) {
    u32 t0, t1, L, mm, q, r; u16 o;
    asm("fma.rn.f32 %0, %1, 0f00000400, 0f00003C02;" : "=r"(t0) : "f"(x0));
    asm("fma.rn.f32 %0, %1, 0f00000400, 0f00003C02;" : "=r"(t1) : "f"(x1));
    asm("cvt.pack.sat.u16.s32 %0, %1, %2;" : "=r"(L) : "r"(t1), "r"(t0));
    asm("lop3.b32 %0, %1, 0x03FF03FF, 0x3C003C00, 0xEA;" : "=r"(mm) : "r"(L));
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(q) : "r"(mm), "r"(0x337D337Du), "r"(0xB987B987u));
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(q) : "r"(q), "r"(mm), "r"(0x3DCD3DCDu));
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(L), "r"(q));
    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(o) : "r"(r));
    return o;
}
// g14 (search "g-schr-sat-M14+EJ-HFMA2(v,M14,EJ)", non-folded): u = sat(x'/32 + 0.450077772); y = u 32768 + 1.5 2^23
// (low 16 bits = f16 bits of 2^n (1 + f)); v = PRMT(y0, y1); w = v (0.5 (1 + f)) + 2^n (1 + 17/1024); cvt.
__device__ __forceinline__ u16 exp2_e4m3x2_g14(float x0, float x1) {
    u32 y0, y1, v, M14, EJ, w; float u0, u1; u16 o;
    asm("fma.rn.sat.f32 %0, %1, 0f3D000000, 0f3EE67098;" : "=f"(u0) : "f"(x0));
    asm("fma.rn.sat.f32 %0, %1, 0f3D000000, 0f3EE67098;" : "=f"(u1) : "f"(x1));
    asm("fma.rn.f32 %0, %1, 0f47000000, 0f4B400000;" : "=r"(y0) : "f"(u0));
    asm("fma.rn.f32 %0, %1, 0f47000000, 0f4B400000;" : "=r"(y1) : "f"(u1));
    asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(v) : "r"(y0), "r"(y1));
    asm("lop3.b32 %0, %1, 0x03FF03FF, 0x38003800, 0xEA;" : "=r"(M14) : "r"(v));
    asm("lop3.b32 %0, %1, 0x7C007C00, 0x00110011, 0xEA;" : "=r"(EJ) : "r"(v));
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(w) : "r"(v), "r"(M14), "r"(EJ));
    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(o) : "r"(w));
    return o;
}
#if EXPSEQ == 1
#define EXP2_E4M3X2 exp2_e4m3x2_s16m2
#elif EXPSEQ == 2
#define EXP2_E4M3X2 exp2_e4m3x2_g14
#else
#define EXP2_E4M3X2 exp2_e4m3x2_s16q
#endif
#ifdef PDUMP
// debug build: every P register (x' of its 4 elements, the 4 E4M3 codes, emulated or not) to global memory
__device__ float4* g_dx;
__device__ uint2* g_dp;
__device__ unsigned int* g_dcnt;
__device__ unsigned int g_dmax;
__device__ unsigned int g_dstride;
#endif
// one P register: E4M3 of 2^x' for x' = s f - mu of 4 scores of one row (byte i = element i)
__device__ __forceinline__ u32 pexp4(const bool emu, float s0, float s1, float s2, float s3, float f, float mu) {
    const float x0 = fmaf(s0, f, -mu), x1 = fmaf(s1, f, -mu), x2 = fmaf(s2, f, -mu), x3 = fmaf(s3, f, -mu);
    u32 r;
    if (emu) r = e4m3_quad(EXP2_E4M3X2(x0, x1), EXP2_E4M3X2(x2, x3));
    else r = (u32)f2e4m3x2(ex2(x0), ex2(x1)) | ((u32)f2e4m3x2(ex2(x2), ex2(x3)) << 16);
#ifdef PDUMP
    if (g_dx) {
        const unsigned int i = atomicAdd(g_dcnt, 1u);
        if (i % g_dstride == 0 && i / g_dstride < g_dmax) {
            g_dx[i / g_dstride] = make_float4(x0, x1, x2, x3); g_dp[i / g_dstride] = make_uint2(r, emu ? 1u : 0u);
        }
    }
#endif
    return r;
}
__device__ __forceinline__ float fast_cos(float x) { float r; asm("cos.approx.f32 %0, %1;\n" : "=f"(r) : "f"(x)); return r; }
__device__ __forceinline__ float fast_sin(float x) { float r; asm("sin.approx.f32 %0, %1;\n" : "=f"(r) : "f"(x)); return r; }
__device__ __forceinline__ void cos_sin(float ang, float& c, float& s) {
    float k = rintf(ang * 0.15915494309189535f);
    float r = fmaf(k, -6.28125f, ang);
    r = fmaf(k, -0.0019353071693331003f, r);
    r = fmaf(k, -1.0253131677018246e-11f, r);
    c = fast_cos(r); s = fast_sin(r);
}

// wgmma descriptors
__device__ __forceinline__ u64 desc_encode(u32 x) { return (u64)((x & 0x3FFFF) >> 4); }
// MN-major 128B swizzle: rows of 128 B, 8-row atoms of 1024 B (SBO), LBO unused for a single atom.
__device__ __forceinline__ u64 make_desc_sw128(u32 addr) {
    return desc_encode(addr) | (desc_encode(16) << 16) | (desc_encode(1024) << 32) | (1ull << 62);
}

__device__ __forceinline__ void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void wgmma_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory"); }

// S[64 x 64] (+)= A[64 x 32] (e4m3, registers) * B[64 tokens x 32] (e4m3, smem K-major)
__device__ __forceinline__ void wgmma_qk(float (&d)[32], const u32 (&a)[4], u64 desc, int scale_d) {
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
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
}
// S16[64 x 16] = A[64 x 32] (e4m3, registers) * B[16 tokens x 32]
__device__ __forceinline__ void wgmma_qk16(float (&d)[8], const u32 (&a)[4], u64 desc, int scale_d) {
    asm volatile(
    "{\n.reg .pred p;\nsetp.ne.b32 p, %13, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 "
    "{%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, p, 1, 1;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
}
// S[64 x 64] (+)= Q[64 x 32] (e4m3, smem K-major 64B swizzle) * B[64 tokens x 32] (e4m3, smem K-major)
__device__ __forceinline__ void wgmma_qk_ss(float (&d)[32], u64 adesc, u64 bdesc, int scale_d) {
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
    : "l"(adesc), "l"(bdesc), "r"(scale_d));
}
// the same with D = A * B (scale-d 0): write-only accumulators, so nothing has to define them before
__device__ __forceinline__ void wgmma_qk_ss0(float (&d)[32], u64 adesc, u64 bdesc) {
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
__device__ __forceinline__ void wgmma_qk16_ss(float (&d)[8], u64 adesc, u64 bdesc, int scale_d) {
    asm volatile(
    "{\n.reg .pred p;\nsetp.ne.b32 p, %10, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 "
    "{%0, %1, %2, %3, %4, %5, %6, %7}, %8, %9, p, 1, 1;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
    : "l"(adesc), "l"(bdesc), "r"(scale_d));
}
// O[64 x 64] += P[64 x 16] (f16, registers) * V[16 tokens x 64] (f16, smem MN-major SW128)
__device__ __forceinline__ void wgmma_pv(float (&d)[36], const u32 (&a)[4], u64 desc) {
    asm volatile(
    "{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
    "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
    "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
    "{%32, %33, %34, %35}, %36, p, 1, 1, 1;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
      "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
      "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
      "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}

// O[64 x 72] += P[64 x 32] (e4m3, registers) * V^T[72 x 32] (e4m3, smem K-major 64B swizzle); rows 64..71 of
// V^T are ones, so accumulator columns 64..71 (d[32..35]) carry the row sums of the E4M3 P.
__device__ __forceinline__ void wgmma_pv72(float (&d)[36], const u32 (&a)[4], u64 desc) {
    asm volatile(
    "{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 "
    "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
    "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35}, "
    "{%36, %37, %38, %39}, %40, p, 1, 1;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
      "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
      "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
      "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
      "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}

// K tiles: K-major with the 64-byte swizzle (each token's 64 B contiguous, 16-byte chunks permuted by
// (row / 2) % 4), 4 KB per head; head 1's rows are token-pair swapped (row = tok ^ 1) so that a producer
// instruction's 8-lane phase (one token, 8 chunks over both heads) hits distinct banks (cp.async fills are slow
// when a 128-byte source row is scattered in 16-byte pieces). Columns of head 1's scores are then tokens col ^ 1,
// and its converted V rows are swapped the same way. V raw rows: [tok][64] per head, heads VH apart.
#define KH 4096
#ifndef NEWW
#define NEWW 1           // split weight of a unit's new-token slot (positions)
#endif
#define VH (BN * 64 + 64)
#define VTB (72 * 64)    // V^T buffer: 64 dim rows + 8 rows of ones (E4M3 1.0)
__device__ __forceinline__ u32 ksw_off(int r, int chunk) { return r * 64 + ((chunk ^ ((r >> 1) & 3)) << 4); }
// K-major 64B swizzle: 8-row groups of 512 B (SBO); LBO unused
__device__ __forceinline__ u64 make_desc_sw64(u32 addr) {
    return desc_encode(addr) | (desc_encode(16) << 16) | (desc_encode(512) << 32) | (2ull << 62);
}
__device__ __forceinline__ u32 v16_off(int tok, int chunk) { return tok * 128 + ((chunk ^ (tok & 7)) << 4); }

// One warpgroup's online softmax state for its 64 rows: each thread owns rows (warp*16 + lane/4) and +8.
struct Soft { float m[2]; float l[2]; };

__device__ __forceinline__ void softmax_tile(float (&s)[32], Soft& st, float (&o)[36], float f, u32 (&pa)[4][4]) {
    // s: accumulator layout, s[j*4 + 0..1] row0 cols 8j+2c+{0,1}; s[j*4+2..3] row1.
    float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        mx0 = fmaxf(mx0, fmaxf(s[j * 4 + 0], s[j * 4 + 1]));
        mx1 = fmaxf(mx1, fmaxf(s[j * 4 + 2], s[j * 4 + 3]));
    }
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 1));
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 2));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 1));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 2));
    float mn0 = fmaxf(st.m[0], mx0 * f), mn1 = fmaxf(st.m[1], mx1 * f);
    float mu0 = (mn0 == -INFINITY) ? 0.f : mn0, mu1 = (mn1 == -INFINITY) ? 0.f : mn1;
    float a0 = ex2(st.m[0] - mu0), a1 = ex2(st.m[1] - mu1);
    st.m[0] = mn0; st.m[1] = mn1;
    mu0 -= PSH; mu1 -= PSH;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        float p0 = ex2(fmaf(s[j * 4 + 0], f, -mu0));
        float p1 = ex2(fmaf(s[j * 4 + 1], f, -mu0));
        float p2 = ex2(fmaf(s[j * 4 + 2], f, -mu1));
        float p3 = ex2(fmaf(s[j * 4 + 3], f, -mu1));
        // A fragment for k16 chunk kk = j/2: j even -> regs 0 (row0), 1 (row1); j odd -> regs 2, 3.
        pa[j >> 1][(j & 1) * 2 + 0] = f2_to_f16x2(p0, p1);
        pa[j >> 1][(j & 1) * 2 + 1] = f2_to_f16x2(p2, p3);
    }
    // row sums of the f16 probabilities (the values P V uses)
    u32 h0 = hadd2(hadd2(hadd2(pa[0][0], pa[0][2]), hadd2(pa[1][0], pa[1][2])), hadd2(hadd2(pa[2][0], pa[2][2]), hadd2(pa[3][0], pa[3][2])));
    u32 h1 = hadd2(hadd2(hadd2(pa[0][1], pa[0][3]), hadd2(pa[1][1], pa[1][3])), hadd2(hadd2(pa[2][1], pa[2][3]), hadd2(pa[3][1], pa[3][3])));
    st.l[0] = st.l[0] * a0 + (h2f_lo(h0) + h2f_hi(h0));
    st.l[1] = st.l[1] * a1 + (h2f_lo(h1) + h2f_hi(h1));
    if (!__all_sync(0xffffffff, (a0 == 1.f) & (a1 == 1.f))) {
#pragma unroll
        for (int j = 0; j < 9; ++j) {
            o[j * 4 + 0] *= a0; o[j * 4 + 1] *= a0;
            o[j * 4 + 2] *= a1; o[j * 4 + 3] *= a1;
        }
    }
}

// The same with E4M3 P (A fragments of the two k32 steps of P V): register r of step k holds row r0 (r even) or
// r1 (r odd), score columns 32 k + 16 (r / 2) + {2q, 2q + 1, 8 + 2q, 9 + 2q} (q = lane % 4): positions 4q .. 4q + 3
// of V^T as built by the transpose.
__device__ __forceinline__ u32 h2_to_e4m3x4(u32 a, u32 b) {
    unsigned short x, y;
    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(x) : "r"(a));
    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(y) : "r"(b));
    return (u32)x | ((u32)y << 16);
}
// Exact online softmax of a cached tile with E4M3 P against the running max (P in [0, 2^PSH]); the row sums come
// out of P V (the ones rows of V^T), so only the max is reduced here. O (with its row-sum columns) and the new
// tokens' partial sums st.l are rescaled when some row's max grew.
__device__ __forceinline__ void softmax_tile8(float (&s)[32], Soft& st, float (&o)[36], float f, u32 (&p8)[2][4]) {
    float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        mx0 = fmaxf(mx0, fmaxf(s[j * 4 + 0], s[j * 4 + 1]));
        mx1 = fmaxf(mx1, fmaxf(s[j * 4 + 2], s[j * 4 + 3]));
    }
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 1));
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 2));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 1));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 2));
    const float mn0 = fmaxf(st.m[0], mx0 * f), mn1 = fmaxf(st.m[1], mx1 * f);
    float mu0 = (mn0 == -INFINITY) ? 0.f : mn0, mu1 = (mn1 == -INFINITY) ? 0.f : mn1;
    const float a0 = ex2(st.m[0] - mu0), a1 = ex2(st.m[1] - mu1);
    st.m[0] = mn0; st.m[1] = mn1;
    if (!__all_sync(0xffffffff, (a0 == 1.f) & (a1 == 1.f))) {
#pragma unroll
        for (int j = 0; j < 9; ++j) {
            o[j * 4 + 0] *= a0; o[j * 4 + 1] *= a0;
            o[j * 4 + 2] *= a1; o[j * 4 + 3] *= a1;
        }
        st.l[0] *= a0; st.l[1] *= a1;
    }
    mu0 -= PSH; mu1 -= PSH;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        s[j * 4 + 0] = ex2(fmaf(s[j * 4 + 0], f, -mu0));
        s[j * 4 + 1] = ex2(fmaf(s[j * 4 + 1], f, -mu0));
        s[j * 4 + 2] = ex2(fmaf(s[j * 4 + 2], f, -mu1));
        s[j * 4 + 3] = ex2(fmaf(s[j * 4 + 3], f, -mu1));
    }
    // register r of k32 step k: row r0 (r even) / r1 (r odd), score column blocks j = 4k + 2 (r / 2) and j + 1
#pragma unroll
    for (int k = 0; k < 2; ++k)
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int j = 4 * k + 2 * (r >> 1), e = (r & 1) * 2;
            p8[k][r] = (u32)f2e4m3x2(s[j * 4 + e], s[j * 4 + e + 1]) | ((u32)f2e4m3x2(s[(j + 1) * 4 + e], s[(j + 1) * 4 + e + 1]) << 16);
        }
}
// The same over a pair of 64-token tiles (sa: columns 0..63, sb: 64..127): one max and one rescale per 128
// columns; p8[k] for k32 steps 0, 1 come from sa, 2, 3 from sb.
__device__ __forceinline__ void softmax_tile8x2(float (&sa)[32], float (&sb)[32], Soft& st, float (&o)[36], float f, u32 (&p8)[4][4]) {
    float mx0 = fmaxf(sa[0], sa[1]), mx1 = fmaxf(sa[2], sa[3]);
    mx0 = fmaxf(mx0, fmaxf(sb[0], sb[1])); mx1 = fmaxf(mx1, fmaxf(sb[2], sb[3]));
#pragma unroll
    for (int j = 1; j < 8; ++j) {
        mx0 = fmaxf(mx0, fmaxf(fmaxf(sa[j * 4 + 0], sa[j * 4 + 1]), fmaxf(sb[j * 4 + 0], sb[j * 4 + 1])));
        mx1 = fmaxf(mx1, fmaxf(fmaxf(sa[j * 4 + 2], sa[j * 4 + 3]), fmaxf(sb[j * 4 + 2], sb[j * 4 + 3])));
    }
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 1));
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 2));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 1));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 2));
    const float mn0 = fmaxf(st.m[0], mx0 * f), mn1 = fmaxf(st.m[1], mx1 * f);
    float mu0 = (mn0 == -INFINITY) ? 0.f : mn0, mu1 = (mn1 == -INFINITY) ? 0.f : mn1;
    const float a0 = ex2(st.m[0] - mu0), a1 = ex2(st.m[1] - mu1);
    st.m[0] = mn0; st.m[1] = mn1;
    if (!__all_sync(0xffffffff, (a0 == 1.f) & (a1 == 1.f))) {
#pragma unroll
        for (int j = 0; j < 9; ++j) {
            o[j * 4 + 0] *= a0; o[j * 4 + 1] *= a0;
            o[j * 4 + 2] *= a1; o[j * 4 + 3] *= a1;
        }
        
    }
    mu0 -= PSH; mu1 -= PSH;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        sa[j * 4 + 0] = ex2(fmaf(sa[j * 4 + 0], f, -mu0));
        sa[j * 4 + 1] = ex2(fmaf(sa[j * 4 + 1], f, -mu0));
        sa[j * 4 + 2] = ex2(fmaf(sa[j * 4 + 2], f, -mu1));
        sa[j * 4 + 3] = ex2(fmaf(sa[j * 4 + 3], f, -mu1));
        sb[j * 4 + 0] = ex2(fmaf(sb[j * 4 + 0], f, -mu0));
        sb[j * 4 + 1] = ex2(fmaf(sb[j * 4 + 1], f, -mu0));
        sb[j * 4 + 2] = ex2(fmaf(sb[j * 4 + 2], f, -mu1));
        sb[j * 4 + 3] = ex2(fmaf(sb[j * 4 + 3], f, -mu1));
    }
#pragma unroll
    for (int k = 0; k < 2; ++k)
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int j = 4 * k + 2 * (r >> 1), e = (r & 1) * 2;
            p8[k][r] = (u32)f2e4m3x2(sa[j * 4 + e], sa[j * 4 + e + 1]) | ((u32)f2e4m3x2(sa[(j + 1) * 4 + e], sa[(j + 1) * 4 + e + 1]) << 16);
            p8[2 + k][r] = (u32)f2e4m3x2(sb[j * 4 + e], sb[j * 4 + e + 1]) | ((u32)f2e4m3x2(sb[(j + 1) * 4 + e], sb[(j + 1) * 4 + e + 1]) << 16);
        }
}
// softmax_tile8x2 in two parts: the row maxima of the 128 columns (thread-local, then over the quad) ...
__device__ __forceinline__ void rowmax8x2(const float (&sa)[32], const float (&sb)[32], float& mx0, float& mx1) {
    mx0 = fmaxf(sa[0], sa[1]); mx1 = fmaxf(sa[2], sa[3]);
    mx0 = fmaxf(mx0, fmaxf(sb[0], sb[1])); mx1 = fmaxf(mx1, fmaxf(sb[2], sb[3]));
#pragma unroll
    for (int j = 1; j < 8; ++j) {
        mx0 = fmaxf(mx0, fmaxf(fmaxf(sa[j * 4 + 0], sa[j * 4 + 1]), fmaxf(sb[j * 4 + 0], sb[j * 4 + 1])));
        mx1 = fmaxf(mx1, fmaxf(fmaxf(sa[j * 4 + 2], sa[j * 4 + 3]), fmaxf(sb[j * 4 + 2], sb[j * 4 + 3])));
    }
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 1));
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 2));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 1));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 2));
}
// ... and the rescale / exponentials / E4M3 P
__device__ __forceinline__ void softexp8x2(float (&sa)[32], float (&sb)[32], Soft& st, float (&o)[36], float f, u32 (&p8)[4][4], float mx0, float mx1) {
    const float mn0 = fmaxf(st.m[0], mx0 * f), mn1 = fmaxf(st.m[1], mx1 * f);
    float mu0 = (mn0 == -INFINITY) ? 0.f : mn0, mu1 = (mn1 == -INFINITY) ? 0.f : mn1;
    const float a0 = ex2(st.m[0] - mu0), a1 = ex2(st.m[1] - mu1);
    st.m[0] = mn0; st.m[1] = mn1;
    if (!__all_sync(0xffffffff, (a0 == 1.f) & (a1 == 1.f))) {
#pragma unroll
        for (int j = 0; j < 9; ++j) {
            o[j * 4 + 0] *= a0; o[j * 4 + 1] *= a0;
            o[j * 4 + 2] *= a1; o[j * 4 + 3] *= a1;
        }
    }
    mu0 -= PSH; mu1 -= PSH;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        sa[j * 4 + 0] = ex2(fmaf(sa[j * 4 + 0], f, -mu0));
        sa[j * 4 + 1] = ex2(fmaf(sa[j * 4 + 1], f, -mu0));
        sa[j * 4 + 2] = ex2(fmaf(sa[j * 4 + 2], f, -mu1));
        sa[j * 4 + 3] = ex2(fmaf(sa[j * 4 + 3], f, -mu1));
        sb[j * 4 + 0] = ex2(fmaf(sb[j * 4 + 0], f, -mu0));
        sb[j * 4 + 1] = ex2(fmaf(sb[j * 4 + 1], f, -mu0));
        sb[j * 4 + 2] = ex2(fmaf(sb[j * 4 + 2], f, -mu1));
        sb[j * 4 + 3] = ex2(fmaf(sb[j * 4 + 3], f, -mu1));
    }
#pragma unroll
    for (int k = 0; k < 2; ++k)
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int j = 4 * k + 2 * (r >> 1), e = (r & 1) * 2;
            p8[k][r] = (u32)f2e4m3x2(sa[j * 4 + e], sa[j * 4 + e + 1]) | ((u32)f2e4m3x2(sa[(j + 1) * 4 + e], sa[(j + 1) * 4 + e + 1]) << 16);
            p8[2 + k][r] = (u32)f2e4m3x2(sb[j * 4 + e], sb[j * 4 + e + 1]) | ((u32)f2e4m3x2(sb[(j + 1) * 4 + e], sb[(j + 1) * 4 + e + 1]) << 16);
        }
}
__device__ __forceinline__ u32 prmt(u32 a, u32 b, u32 sel) {
    u32 d; asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(b), "r"(sel)); return d;
}
__device__ __forceinline__ void ldsm_x4_t(u32& r0, u32& r1, u32& r2, u32& r3, u32 addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr) : "memory");
}
__device__ __forceinline__ void stsm_x4(u32 addr, u32 r0, u32 r1, u32 r2, u32 r3) {
    asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};\n"
                 :: "r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}

#ifndef STALE
#define STALE 1
#endif
// Fast path: p = 2^(s f - m) against the running row max m, kept as is (no row max, no rescale; p above 1 is fine
// in f16 / f32). Returns false when some row of the warp may have outgrown m (a thread's f16 partial row sum above
// 2^14, or not finite, e.g. m = -inf before a segment's first tile); the scores are then recomputed (requk) and the
// exact softmax runs.
__device__ __forceinline__ bool softmax_fast(const float (&s)[32], Soft& st, float f, u32 (&pa)[4][4]) {
    const float m0 = st.m[0], m1 = st.m[1];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float p0 = ex2(fmaf(s[j * 4 + 0], f, -m0));
        const float p1 = ex2(fmaf(s[j * 4 + 1], f, -m0));
        const float p2 = ex2(fmaf(s[j * 4 + 2], f, -m1));
        const float p3 = ex2(fmaf(s[j * 4 + 3], f, -m1));
        pa[j >> 1][(j & 1) * 2 + 0] = f2_to_f16x2(p0, p1);
        pa[j >> 1][(j & 1) * 2 + 1] = f2_to_f16x2(p2, p3);
    }
    u32 h0 = hadd2(hadd2(hadd2(pa[0][0], pa[0][2]), hadd2(pa[1][0], pa[1][2])), hadd2(hadd2(pa[2][0], pa[2][2]), hadd2(pa[3][0], pa[3][2])));
    u32 h1 = hadd2(hadd2(hadd2(pa[0][1], pa[0][3]), hadd2(pa[1][1], pa[1][3])), hadd2(hadd2(pa[2][1], pa[2][3]), hadd2(pa[3][1], pa[3][3])));
    const float s0 = h2f_lo(h0) + h2f_hi(h0), s1 = h2f_lo(h1) + h2f_hi(h1);
    if (!__all_sync(0xffffffff, (s0 <= 16384.f) & (s1 <= 16384.f))) return false;
    st.l[0] += s0; st.l[1] += s1;
    return true;
}
// the same with the decision taken over the whole warpgroup (named barrier `bar`, 128 threads): either every warp
// keeps its fast-path P or every warp redoes the tile
// ping-pong of the two consumer warpgroups over the tensor core: warpgroup w runs its GEMM phase (P V of a tile,
// then QK of the next) between bar.sync 4 + w and bar.arrive 4 + (1 - w), so one warpgroup's softmax overlaps the
// other's GEMMs
#ifndef NOPP
#define NOPP 0
#endif
__device__ __forceinline__ void pp_sync(int wg) { if (!NOPP) asm volatile("bar.sync %0, 256;\n" :: "r"(4 + wg) : "memory"); }
__device__ __forceinline__ void pp_arrive(int wg) { if (!NOPP) asm volatile("bar.arrive %0, 256;\n" :: "r"(5 - wg) : "memory"); }
__device__ __forceinline__ bool softmax_fast_wg(const float (&s)[32], Soft& st, float f, u32 (&pa)[4][4], int bar) {
    const float m0 = st.m[0], m1 = st.m[1];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float p0 = ex2(fmaf(s[j * 4 + 0], f, -m0));
        const float p1 = ex2(fmaf(s[j * 4 + 1], f, -m0));
        const float p2 = ex2(fmaf(s[j * 4 + 2], f, -m1));
        const float p3 = ex2(fmaf(s[j * 4 + 3], f, -m1));
        pa[j >> 1][(j & 1) * 2 + 0] = f2_to_f16x2(p0, p1);
        pa[j >> 1][(j & 1) * 2 + 1] = f2_to_f16x2(p2, p3);
    }
    u32 h0 = hadd2(hadd2(hadd2(pa[0][0], pa[0][2]), hadd2(pa[1][0], pa[1][2])), hadd2(hadd2(pa[2][0], pa[2][2]), hadd2(pa[3][0], pa[3][2])));
    u32 h1 = hadd2(hadd2(hadd2(pa[0][1], pa[0][3]), hadd2(pa[1][1], pa[1][3])), hadd2(hadd2(pa[2][1], pa[2][3]), hadd2(pa[3][1], pa[3][3])));
    const float s0 = h2f_lo(h0) + h2f_hi(h0), s1 = h2f_lo(h1) + h2f_hi(h1);
    const int okp = (s0 <= 16384.f) & (s1 <= 16384.f);
    int ok;
    asm volatile("{\n.reg .pred p, q;\nsetp.ne.b32 p, %1, 0;\nbar.red.and.pred q, %2, 128, p;\nselp.b32 %0, 1, 0, q;\n}\n"
                 : "=r"(ok) : "r"(okp), "r"(bar) : "memory");
    if (!ok) return false;
    st.l[0] += s0; st.l[1] += s1;
    return true;
}
__device__ __forceinline__ void ldsm_x4(u32& r0, u32& r1, u32& r2, u32& r3, u32 addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr) : "memory");
}
__device__ __forceinline__ void mma_e4m3(float* d, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// This warp's 16 rows of S, in the wgmma accumulator layout (which matches mma.sync's per n-tile), recomputed
// with per-warp mma.sync from the head's K tile (smem row = score column, as the wgmma reads it); the query
// fragments double as mma.sync A fragments (rows r0 / r1, k halves).
__device__ __forceinline__ void requk(float (&s)[32], const u32 (&qa)[2][4], u32 kbase, int lane) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        s[j * 4 + 0] = s[j * 4 + 1] = s[j * 4 + 2] = s[j * 4 + 3] = 0.f;
        u32 b0, b1, b2, b3;
        const int r = 8 * j + (lane & 7);
        ldsm_x4(b0, b1, b2, b3, kbase + ksw_off(r, lane >> 3));
        mma_e4m3(&s[j * 4], qa[0][0], qa[0][1], qa[0][2], qa[0][3], b0, b1);
        mma_e4m3(&s[j * 4], qa[1][0], qa[1][1], qa[1][2], qa[1][3], b2, b3);
    }
}

// Unit u's attended cached tokens [lo, seq) and its share n = seq - lo + 1 of the concatenation.
__device__ __forceinline__ int unit_seq(const Params& P, int u) { return P.seq_lens[u / (P.HKV / 2)]; }
__device__ __forceinline__ int unit_lo(const Params& P, int seq) { return P.window > 0 ? max(seq - P.window + 1, 0) : 0; }
// Warp-cooperative scan over the units: total of all shares, and the unit containing global position g with
// its start (u = U if g is past the end). Every lane gets the results.
__device__ __forceinline__ void find_unit(const Params& P, int g, int& u, int& ustart, int& total) {
    const int lane = threadIdx.x & 31;
    int base = 0;
    u = P.U; ustart = 0;
    bool found = false;
    for (int c0 = 0; c0 < P.U; c0 += 32) {
        const int uu = c0 + lane;
        int n = 0;
        if (uu < P.U) { const int sq = unit_seq(P, uu); n = sq - unit_lo(P, sq) + NEWW; }
        int x = n;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) { const int y = __shfl_up_sync(0xffffffff, x, o); if (lane >= o) x += y; }
        const int excl = base + x - n;
        const unsigned m = __ballot_sync(0xffffffff, n > 0 && g >= excl && g < excl + n);
        if (!found && m) { const int src = __ffs(m) - 1; u = c0 + src; ustart = __shfl_sync(0xffffffff, excl, src); found = true; }
        base += __shfl_sync(0xffffffff, x, 31);
    }
    total = base;
}
__device__ __forceinline__ void mbar_init(u64* b, int cnt) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(smem_u32(b)), "r"(cnt));
}
__device__ __forceinline__ void mbar_arrive(u64* b) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(smem_u32(b)) : "memory");
}
__device__ __forceinline__ void mbar_wait(u64* b, u32 parity) {
    asm volatile("{\n.reg .pred p;\nWAIT_%=: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra WAIT_%=;\n}\n"
                 :: "r"(smem_u32(b)), "r"(parity) : "memory");
}
__device__ __forceinline__ void cp_arrive_noinc(u64* b) {
    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" :: "r"(smem_u32(b)) : "memory");
}


// softexp8x2 with the warp vote first: the alpha exponentials and the O rescale only when some row's max grew
__device__ __forceinline__ void softexp8x2v(float (&sa)[32], float (&sb)[32], Soft& st, float (&o)[36], float f, u32 (&p8)[4][4], float mx0, float mx1) {
    const float mn0 = fmaxf(st.m[0], mx0 * f), mn1 = fmaxf(st.m[1], mx1 * f);
    if (!__all_sync(0xffffffff, (mx0 * f <= st.m[0] + RTAU) & (mx1 * f <= st.m[1] + RTAU))) {
        const float a0 = ex2(st.m[0] - mn0), a1 = ex2(st.m[1] - mn1);
#pragma unroll
        for (int j = 0; j < 9; ++j) {
            o[j * 4 + 0] *= a0; o[j * 4 + 1] *= a0;
            o[j * 4 + 2] *= a1; o[j * 4 + 3] *= a1;
        }
        st.m[0] = mn0; st.m[1] = mn1;
    }
    // (a row with no valid score yet keeps m = -inf: its exponent base must stay finite)
    const float mu0 = (st.m[0] == -INFINITY ? 0.f : st.m[0]) - PSH, mu1 = (st.m[1] == -INFINITY ? 0.f : st.m[1]) - PSH;
    // P register (kk, r): row r0 (r even) / r1 (r odd), columns of blocks j, j + 1 (j = 4 (kk % 2) + 2 (r / 2)) of
    // sa (kk < 2) / sb; registers whose bit kk * 4 + r of EMASK_WC is set use the MUFU-free sequence
#pragma unroll
    for (int k = 0; k < 2; ++k)
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int j = 4 * k + 2 * (r >> 1), e = (r & 1) * 2;
            const float mu = e ? mu1 : mu0;
            p8[k][r] = pexp4((EMASK_WC >> (k * 4 + r)) & 1, sa[j * 4 + e], sa[j * 4 + e + 1], sa[(j + 1) * 4 + e], sa[(j + 1) * 4 + e + 1], f, mu);
            p8[2 + k][r] = pexp4((EMASK_WC >> (8 + k * 4 + r)) & 1, sb[j * 4 + e], sb[j * 4 + e + 1], sb[(j + 1) * 4 + e], sb[(j + 1) * 4 + e + 1], f, mu);
        }
}

// ============================================================================================================
// wide_c2: verify attention for full layers with 128 score columns per softmax and four consumer warpgroups per SM:
// two CTAs per SM of 256 threads (warpgroup w = KV head 2 hp + w), no producer warpgroup - every thread issues its
// share of the K/V gathers (cp.async, whole 128-byte rows of both heads, 128B swizzle) a few tiles ahead, from its
// softmax phase. The CTA's work is a stream of 64-token tiles over its segments (segment table built at entry);
// page-table entries are staged into shared memory by cp.async in blocks of 4 tiles (own mbarriers). Tiles are
// consumed in pairs (one max / rescale per 128 columns); P V on FP8 with V^T and tensor-core row sums as wide_bal.
#ifndef SEGMAX
#define SEGMAX 64        // segments per CTA (the host passes the number of units)
#endif
struct SegE { int k0; int u; int start; int end; };   // first stream tile, unit (bit 31: ends the unit), [start, end)
// The stream is consumed in pairs of tiles (a segment's tile count is padded to even: the padding tile is all
// masked, its rows zero-filled); pair q lives in ring slot q % 2 (tiles 2 (q % 2), 2 (q % 2) + 1 of k / v).
struct CSmem {
    u64 full[2];                                    // pair slot loaded (128 arrivals: warpgroup 1's copies)
    u64 empty[2];                                   // pair slot released by both warpgroups (256)
    u64 ptfull[4];                                  // page-table buffer staged (128: warpgroup 0)
    int nseg, ntot;
    alignas(16) SegE seg[SEGMAX + 1];
    alignas(16) int ptb[4][2 * BN];                 // cache rows of the tokens of pair q in buffer q % 4 (~0: none)
    alignas(1024) unsigned char k[4][2 * KH];       // 64 tokens x 128 B (both heads), 128B swizzle
    alignas(1024) unsigned char v[4][2 * KH];
    alignas(1024) unsigned char q[2][64 * 64];
    alignas(1024) unsigned char vt[2][2][VTB];
};

extern "C" __global__ void __launch_bounds__(256, 2) wide_c2(Params P) {
    extern __shared__ __align__(1024) unsigned char smem_raw[];
    unsigned char* base = smem_raw + ((1024 - (smem_u32(smem_raw) & 1023)) & 1023);
    CSmem& sm = *reinterpret_cast<CSmem*>(base);
    asm volatile("griddepcontrol.launch_dependents;\n" ::);
    const int tid = threadIdx.x;
    const int G = P.HQ / P.HKV;
    const int L = P.L;
    const int NHP = P.HKV / 2;
    const int QKVW = (2 * P.HQ + 2 * P.HKV) * D;
    const int c = blockIdx.x;
    int u0, us0, total;
    find_unit(P, 0, u0, us0, total);
    const int per = (total + P.P - 1) / P.P;
    const int g0 = c * per;
    const int g1 = min(g0 + per, total);
    if (g0 >= g1) return;
    find_unit(P, g0, u0, us0, total);
    if (tid == 0) {
        for (int i = 0; i < 2; ++i) { mbar_init(&sm.full[i], 128); mbar_init(&sm.empty[i], 256); }
        for (int i = 0; i < 4; ++i) mbar_init(&sm.ptfull[i], 128);
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
        int k = 0, ns = 0, u = u0, ustart = us0;
        for (int g = g0; g < g1; ) {
            const int seq = unit_seq(P, u), lo = unit_lo(P, seq), n = seq - lo + NEWW;
            const int seg_end = min(g1, ustart + n);
            const int start = lo + (g - ustart), end = min(lo + (seg_end - ustart), seq);
            const int nt = end > start ? (end - start + BN - 1) / BN : 0;
            sm.seg[ns].k0 = k; sm.seg[ns].u = u | ((seg_end == ustart + n) ? (int)0x80000000 : 0);
            sm.seg[ns].start = start; sm.seg[ns].end = end;
            k += (nt + 1) & ~1; ++ns;
            g = seg_end; ustart += n; ++u;
        }
        sm.seg[ns].k0 = k;
        sm.nseg = ns; sm.ntot = k;
    }
    __syncthreads();
    const int nseg = sm.nseg, NP = sm.ntot >> 1;

    // ---- loads. Warpgroup 0 stages the page-table entries of pair q (4 pairs ahead of its consumption) into buffer
    // q % 4: the cache row of each token, ~0 past its segment's end. Warpgroup 1 - the second of the ping-pong, so
    // the last to release a slot - gathers the K/V rows of pair q + 2 into the slot pair q just released
    // (cp.async, zero-filled rows for ~0): thread t takes rows lr + 16 i (i < 8: both tiles), 16-byte chunk lch.
    const int wg = __shfl_sync(0xffffffff, tid >> 7, 0);   // (broadcast: compiled as warp-uniform)
    const int t = tid & 127;
    const int lr = t >> 3, lch = t & 7;
    int lhint = 0, phint = 0;
    const u32 ldst = lr * 128 + ((lch ^ (lr & 7)) << 4);           // smem offset of row lr (row lr + 16 i: + 2048 i)
    auto stage_pair = [&](int q) {                 // warpgroup 0: entry t of pair q
        while (sm.seg[phint + 1].k0 <= 2 * q) ++phint;
        const int su = sm.seg[phint].u & 0x7fffffff;
        const int tok = sm.seg[phint].start + (2 * q - sm.seg[phint].k0) * BN + t;
        const bool ok = tok < sm.seg[phint].end;
        const int* ptr = P.page_table + (size_t)(su / NHP) * P.pt_stride;
        if (P.page == 1 && ok) {
            asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n"
                         :: "r"(smem_u32(&sm.ptb[q & 3][t])), "l"(ptr + tok));
            cp_arrive_noinc(&sm.ptfull[q & 3]);
        } else {
            sm.ptb[q & 3][t] = ok ? ptr[tok / P.page] * P.page + tok % P.page : -1;
            mbar_arrive(&sm.ptfull[q & 3]);
        }
    };
    auto issue = [&](int q) {                      // warpgroup 1: the K/V rows of pair q
        mbar_wait(&sm.ptfull[q & 3], (q >> 2) & 1);
        const int stg = q & 1;
        if (q >= 2) mbar_wait(&sm.empty[stg], ((q >> 1) - 1) & 1);
        size_t hoff = lch * 16;
        if (NHP > 1) {
            while (sm.seg[lhint + 1].k0 <= 2 * q) ++lhint;
            hoff += (size_t)((sm.seg[lhint].u & 0x7fffffff) % NHP) * 128;
        }
        const int* pb = sm.ptb[q & 3] + lr;
        const u32 kdst = smem_u32(sm.k[2 * stg]) + ldst, vdst = smem_u32(sm.v[2 * stg]) + ldst;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            u32 rows[4];
#pragma unroll
            for (int rr = 0; rr < 4; ++rr) rows[rr] = (u32)pb[64 * h + 16 * rr];
#pragma unroll
            for (int rr = 0; rr < 4; ++rr) {
                const size_t off = (size_t)rows[rr] * (NHP * 128) + hoff;
                cp_async16(kdst + 8192 * h + 2048 * rr, P.k_cache + off, rows[rr] != 0xffffffffu);
                cp_async16(vdst + 8192 * h + 2048 * rr, P.v_cache + off, rows[rr] != 0xffffffffu);
            }
        }
        cp_arrive_noinc(&sm.full[stg]);
    };
    if (wg == 0) {
        for (int q = 0; q < min(4, NP); ++q) stage_pair(q);
    } else {
        for (int q = 0; q < min(2, NP); ++q) issue(q);
    }

    // ---------------- consumers: warpgroup wg = KV head 2 hp + wg of each segment's unit
    if (wg == 1) pp_arrive(1);   // warpgroup 0 goes first
    const int warp = t >> 5, lane = t & 31;
    const float ks = *P.k_scale, vs = *P.v_scale;
    const float f = ks * P.qscale;
    const int r0 = warp * 16 + (lane >> 2), r1 = r0 + 8;
    const int j0 = r0 / G, j1 = r1 / G;
    const int cq = (lane & 3) * 4, cc = (lane & 3) * 2;
    const int M = 8 * L;
    const u32 kd_lo0 = ((smem_u32(sm.k[0]) + wg * 64) & 0x3FFFF) >> 4 | (1u << 16);
    const u32 kk_hi = (1024u >> 4) | (1u << 30);
    const u32 kd_hi = (512u >> 4) | (2u << 30);
    const u64 qd = ((u64)kd_hi << 32) | ((smem_u32(sm.q[wg]) & 0x3FFFF) >> 4 | (1u << 16));
    u16* v16 = reinterpret_cast<u16*>(sm.vt[wg][0]);
    const u64 vtd = ((u64)kd_hi << 32) | ((smem_u32(sm.vt[wg][0]) & 0x3FFFF) >> 4 | (1u << 16));
    const int lm = lane >> 3, lrr = lane & 7;
    const int vrow = 8 * lm + lrr;
    // per-thread parts of the V transpose addresses, kept in registers (opaque: not rematerialized from tid)
    u32 vt_src_t, vt_dst_t, selA;
    asm volatile("mov.b32 %0, %1;\n" : "=r"(vt_src_t) : "r"(vrow * 128 + (((4 * wg + warp) ^ (vrow & 7)) << 4)));
    const int vtdim = 16 * warp + 2 * lrr + ((lm & 1) ? (lrr < 4) : (lrr >= 4));
    asm volatile("mov.b32 %0, %1;\n" : "=r"(vt_dst_t) : "r"(vtdim * 64 + (((lm >> 1) ^ ((vtdim >> 1) & 3)) << 4)));
    asm volatile("mov.b32 %0, %1;\n" : "=r"(selA) : "r"((lane >> 2) < 4 ? 0x6420u : 0x7531u));
    const u32 vt_src0 = smem_u32(sm.v[0]) + vt_src_t, vt_dst0 = smem_u32(sm.vt[wg][0]) + vt_dst_t;
    if (t < 64) *reinterpret_cast<uint4*>(sm.vt[wg][t >> 5] + 64 * 64 + (t & 31) * 16) = make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u);
    int gp = 0;   // stream pair being consumed
    for (int si = 0; si < nseg; ++si) {
        const int nt = sm.seg[si + 1].k0 - sm.seg[si].k0;   // (even)
        const int u = sm.seg[si].u & 0x7fffffff;
        const bool ends_unit = sm.seg[si].u < 0;
        const int start = sm.seg[si].start, end = sm.seg[si].end;
        const int seq = unit_seq(P, u), lo = unit_lo(P, seq);
        const int b = u / NHP, hp = u % NHP;
        const int kvh = hp * 2 + wg;
        // ---- queries (RMS norm, RoPE, FP8) as FP8 wgmma A fragments: k32 step ksx, a0: row r0,
        // k = 4*(lane%4)+0..3; a1: row r1; a2: row r0, k+16; a3: row r1, k+16
        {
            u32 qa[2][4];
            float qv[2][16];   // [row][k32 step*8 + half*4 + e]
#pragma unroll
            for (int rr = 0; rr < 2; ++rr) {
                const int r = rr ? r1 : r0;
                const u16* src = P.qkv + (size_t)(b * L + r / G) * QKVW + (size_t)(kvh * G + r % G) * D;
#pragma unroll
                for (int ksx = 0; ksx < 2; ++ksx)
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        uint2 raw = *reinterpret_cast<const uint2*>(src + ksx * 32 + h * 16 + cq);
                        qv[rr][ksx * 8 + h * 4 + 0] = bf16_to_f(raw.x & 0xffff);
                        qv[rr][ksx * 8 + h * 4 + 1] = bf16_to_f(raw.x >> 16);
                        qv[rr][ksx * 8 + h * 4 + 2] = bf16_to_f(raw.y & 0xffff);
                        qv[rr][ksx * 8 + h * 4 + 3] = bf16_to_f(raw.y >> 16);
                    }
            }
#pragma unroll
            for (int rr = 0; rr < 2; ++rr) {
                float ss = 0.f;
#pragma unroll
                for (int e = 0; e < 16; ++e) ss += qv[rr][e] * qv[rr][e];
                ss += __shfl_xor_sync(0xffffffff, ss, 1);
                ss += __shfl_xor_sync(0xffffffff, ss, 2);
                const float rs = rsqrtf(ss / D + 1e-5f);
                const float pos = (float)(seq + (rr ? j1 : j0));
#pragma unroll
                for (int ksx = 0; ksx < 2; ++ksx)
#pragma unroll
                    for (int h = 0; h < 2; ++h)
#pragma unroll
                        for (int e = 0; e < 4; e += 2) {
                            float x0 = qv[rr][ksx * 8 + h * 4 + e] * rs, x1 = qv[rr][ksx * 8 + h * 4 + e + 1] * rs;
                            if (P.has_rope) {
                                const int dim = ksx * 32 + h * 16 + cq + e;
                                float cs, sn; cos_sin(pos * P.inv_freq[dim >> 1], cs, sn);
                                const float y0 = x0 * cs - x1 * sn, y1 = x0 * sn + x1 * cs;
                                x0 = y0; x1 = y1;
                            }
                            qv[rr][ksx * 8 + h * 4 + e] = x0; qv[rr][ksx * 8 + h * 4 + e + 1] = x1;
                        }
            }
#pragma unroll
            for (int ksx = 0; ksx < 2; ++ksx)
#pragma unroll
                for (int h = 0; h < 2; ++h)
#pragma unroll
                    for (int rr = 0; rr < 2; ++rr) {
                        const float* v = &qv[rr][ksx * 8 + h * 4];
                        qa[ksx][h * 2 + rr] = (u32)f2e4m3x2(v[0], v[1]) | ((u32)f2e4m3x2(v[2], v[3]) << 16);
                    }
            // to shared memory (the QK GEMMs' A operand; the previous segment's GEMMs are complete)
#pragma unroll
            for (int ksx = 0; ksx < 2; ++ksx)
#pragma unroll
                for (int h = 0; h < 2; ++h)
#pragma unroll
                    for (int rr = 0; rr < 2; ++rr) {
                        const int kb = ksx * 32 + h * 16 + cq;
                        asm volatile("st.shared.b32 [%0], %1;\n" :: "r"(smem_u32(sm.q[wg]) + ksw_off(rr ? r1 : r0, kb >> 4) + (kb & 15)), "r"(qa[ksx][h * 2 + rr]) : "memory");
                    }
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        }
        float o[36];   // O and (columns 64..71) the cached tiles' row sums
#pragma unroll
        for (int i = 0; i < 36; ++i) o[i] = 0.f;
        Soft st; st.m[0] = st.m[1] = -INFINITY; st.l[0] = st.l[1] = 0.f;

        // ---- the block's new tokens (the segment that ends the unit): built, stored to the cache, attended
        if (ends_unit) {
            unsigned char* vn16 = reinterpret_cast<unsigned char*>(v16);   // 16 rows f16 swizzled (2 KB)
            unsigned char* kn = vn16 + 2048;                                 // 16 rows K-major SW64 (1 KB)
            // thread t < 8 L: token i = t / 8, dims (t % 8) * 8 .. + 7
            if (t < 8 * L) {
                const int i = t >> 3, d0 = (t & 7) * 8;
                const u16* src = P.qkv + (size_t)(b * L + i) * QKVW + (size_t)(P.HQ + kvh) * D;
                float kx[8], vx[8];
                const uint4 kr = *reinterpret_cast<const uint4*>(src + d0);
                const uint4 vr = *reinterpret_cast<const uint4*>(src + P.HKV * D + d0);
                const u32 kw[4] = {kr.x, kr.y, kr.z, kr.w}, vw[4] = {vr.x, vr.y, vr.z, vr.w};
                float ss = 0.f;
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    kx[2 * e] = bf16_to_f(kw[e] & 0xffff); kx[2 * e + 1] = bf16_to_f(kw[e] >> 16);
                    vx[2 * e] = bf16_to_f(vw[e] & 0xffff); vx[2 * e + 1] = bf16_to_f(vw[e] >> 16);
                    ss += kx[2 * e] * kx[2 * e] + kx[2 * e + 1] * kx[2 * e + 1];
                }
                ss += __shfl_xor_sync(0xffffffff, ss, 1);
                ss += __shfl_xor_sync(0xffffffff, ss, 2);
                ss += __shfl_xor_sync(0xffffffff, ss, 4);
                const float rs = rsqrtf(ss / D + 1e-5f);
                const float pos = (float)(seq + i);
#pragma unroll
                for (int e = 0; e < 8; e += 2) {
                    float x0 = kx[e] * rs, x1 = kx[e + 1] * rs;
                    if (P.has_rope) {
                        float cs, sn; cos_sin(pos * P.inv_freq[(d0 + e) >> 1], cs, sn);
                        const float y0 = x0 * cs - x1 * sn, y1 = x0 * sn + x1 * cs; x0 = y0; x1 = y1;
                    }
                    kx[e] = x0 / ks; kx[e + 1] = x1 / ks;
                }
                u32 k8[2], v8[2];
                k8[0] = (u32)f2e4m3x2(kx[0], kx[1]) | ((u32)f2e4m3x2(kx[2], kx[3]) << 16);
                k8[1] = (u32)f2e4m3x2(kx[4], kx[5]) | ((u32)f2e4m3x2(kx[6], kx[7]) << 16);
                v8[0] = (u32)f2e4m3x2(vx[0] / vs, vx[1] / vs) | ((u32)f2e4m3x2(vx[2] / vs, vx[3] / vs) << 16);
                v8[1] = (u32)f2e4m3x2(vx[4] / vs, vx[5] / vs) | ((u32)f2e4m3x2(vx[6] / vs, vx[7] / vs) << 16);
                const long long row = P.cache_loc[b * L + i];
                *reinterpret_cast<uint2*>(P.k_cache + row * (P.HKV * D) + kvh * D + d0) = make_uint2(k8[0], k8[1]);
                *reinterpret_cast<uint2*>(P.v_cache + row * (P.HKV * D) + kvh * D + d0) = make_uint2(v8[0], v8[1]);
                *reinterpret_cast<uint2*>(kn + ksw_off(i, d0 >> 4) + (d0 & 8)) = make_uint2(k8[0], k8[1]);
                uint4 vh;
                vh.x = e4m3x2_to_f16x2(v8[0] & 0xffff); vh.y = e4m3x2_to_f16x2(v8[0] >> 16);
                vh.z = e4m3x2_to_f16x2(v8[1] & 0xffff); vh.w = e4m3x2_to_f16x2(v8[1] >> 16);
                *reinterpret_cast<uint4*>(vn16 + v16_off(i, d0 >> 3)) = vh;
            }
            // zero rows L..15 of kn / vn16
            for (int idx = t; idx < (16 - L) * 8; idx += 128) {
                const int i = L + idx / 8, d0 = (idx % 8) * 8;
                *reinterpret_cast<uint2*>(kn + ksw_off(i, d0 >> 4) + (d0 & 8)) = make_uint2(0, 0);
                *reinterpret_cast<uint4*>(vn16 + v16_off(i, d0 >> 3)) = make_uint4(0, 0, 0, 0);
            }
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
            wg_bar(1 + wg);
            float s16[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) s16[i] = 0.f;
            const u32 kb = smem_u32(kn);
            wgmma_fence();
            wgmma_qk16_ss(s16, qd, make_desc_sw64(kb), 0);
            wgmma_qk16_ss(s16, qd + 2, make_desc_sw64(kb + 32), 1);
            wgmma_commit();
            wgmma_wait<0>();
            // token i (column) visible to row iff i <= j(row) (i < L follows)
            float s[32];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int col = 8 * j + cc;
                if (j < 2) {
                    s[j * 4 + 0] = (col <= j0) ? s16[j * 4 + 0] : -INFINITY;
                    s[j * 4 + 1] = (col + 1 <= j0) ? s16[j * 4 + 1] : -INFINITY;
                    s[j * 4 + 2] = (col <= j1) ? s16[j * 4 + 2] : -INFINITY;
                    s[j * 4 + 3] = (col + 1 <= j1) ? s16[j * 4 + 3] : -INFINITY;
                } else {
                    s[j * 4 + 0] = s[j * 4 + 1] = s[j * 4 + 2] = s[j * 4 + 3] = -INFINITY;
                }
            }
            u32 pa[4][4];
            softmax_tile(s, st, o, f, pa);
            wgmma_fence();
            wgmma_pv(o, pa[0], make_desc_sw128(smem_u32(vn16)));
            wgmma_commit();
            wgmma_wait<0>();
            wg_bar(1 + wg);   // the new tokens' buffer is the loop's converted-V buffer
            // the new tokens' partial row sums ride in the (duplicate) row-sum columns o[33] / o[35]
            o[33] += st.l[0]; o[35] += st.l[1];
        }

        // ---- cached tiles in pairs (ping-pong of the two warpgroups over the tensor core, as wide_bal)
        if (nt > 0) {
            u32 pa[4][4];
#define VCONV(STG, VB)                                                                                              \
            {                                                                                                       \
                const u32 src = vt_src0 + (STG) * (2 * KH), dst = vt_dst0 + (VB), selB = selA ^ 0x1111u;           \
                u32 x0, x1, x2, x3, x4, x5, x6, x7;                                                                 \
                ldsm_x4_t(x0, x1, x2, x3, src);                                                                     \
                ldsm_x4_t(x4, x5, x6, x7, src + 32 * 128);                                                          \
                stsm_x4(dst, prmt(x0, x1, selA), prmt(x0, x1, selB), prmt(x2, x3, selA), prmt(x2, x3, selB));       \
                stsm_x4(dst ^ 32, prmt(x4, x5, selA), prmt(x4, x5, selB), prmt(x6, x7, selA), prmt(x6, x7, selB));  \
            }
#define TILE_MASK(S, TBASE)                                                                                            \
            {                                                                                                       \
                const int w0 = seq + j0 - P.window + 1, w1 = seq + j1 - P.window + 1;                               \
                _Pragma("unroll")                                                                                   \
                for (int j = 0; j < 8; ++j)                                                                         \
                    _Pragma("unroll")                                                                               \
                    for (int e = 0; e < 2; ++e) {                                                                   \
                        const int tok = (TBASE) + 8 * j + cc + e;                                          \
                        bool ok0 = tok < end, ok1 = tok < end;                                                      \
                        if (P.window > 0) { ok0 = ok0 && tok >= w0; ok1 = ok1 && tok >= w1; }                       \
                        if (!ok0) S[j * 4 + e] = -INFINITY;                                                         \
                        if (!ok1) S[j * 4 + 2 + e] = -INFINITY;                                                     \
                    }                                                                                               \
            }
            const int npair = nt >> 1;
            for (int ip = 0; ip < npair; ++ip, ++gp) {
                const int sl = gp & 1;
                if (ip == 0) {
                    mbar_wait(&sm.full[sl], (gp >> 1) & 1);
                    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
                    pp_sync(wg);
                }
                float sa[32], sb[32];
                const u64 kdA = ((u64)kk_hi << 32) | (kd_lo0 + sl * ((4 * KH) >> 4));
                const u64 kdB = kdA + ((2 * KH) >> 4);
                wgmma_fence();
                wgmma_qk_ss0(sa, qd, kdA);
                wgmma_qk_ss(sa, qd + 2, kdA + 2, 1);
                wgmma_qk_ss0(sb, qd, kdB);
                wgmma_qk_ss(sb, qd + 2, kdB + 2, 1);
                wgmma_commit();
                wgmma_wait<0>();
                pp_arrive(wg);
                const int tbA = start + 2 * ip * BN, tbB = tbA + BN;
                if (tbA + BN > end || (P.window > 0 && tbA < lo + L)) TILE_MASK(sa, tbA)
                if (tbB + BN > end || (P.window > 0 && tbB < lo + L)) TILE_MASK(sb, tbB)
                // V^T of both tiles (its load latency hidden by the row maxima), then the slot is free (K read by
                // the QK GEMMs, V converted)
                float mx0, mx1;
                VCONV(2 * sl, 0)
                rowmax8x2(sa, sb, mx0, mx1);
                VCONV(2 * sl + 1, VTB)
                mbar_arrive(&sm.empty[sl]);
                if (wg == 0) { if (gp + 4 < NP) stage_pair(gp + 4); }
                else if (gp + 2 < NP) issue(gp + 2);
                softexp8x2v(sa, sb, st, o, f, pa, mx0, mx1);
                asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
                if (NOPP) wg_bar(1 + wg);   // (else the ping-pong barrier, which all of this warpgroup's warps wait on, orders V^T)
                pp_sync(wg);
                wgmma_fence();
                wgmma_pv72(o, pa[0], vtd);
                wgmma_pv72(o, pa[1], vtd + 2);
                wgmma_pv72(o, pa[2], vtd + (VTB >> 4));
                wgmma_pv72(o, pa[3], vtd + (VTB >> 4) + 2);
                wgmma_commit();
                if (ip + 1 < npair) {
                    mbar_wait(&sm.full[sl ^ 1], ((gp + 1) >> 1) & 1);
                    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
                }
                wgmma_wait<0>();
            }
#undef VCONV
#undef TILE_MASK
            pp_arrive(wg);
        }

        // ---- partial of this segment: normalized output and log2-sum-exp for rows r0, r1 (slot u + c)
        float l0 = o[33] - o[32], l1 = o[35] - o[34];
        l0 += __shfl_xor_sync(0xffffffff, l0, 1);
        l0 += __shfl_xor_sync(0xffffffff, l0, 2);
        l1 += __shfl_xor_sync(0xffffffff, l1, 1);
        l1 += __shfl_xor_sync(0xffffffff, l1, 2);
        l0 += o[32]; l1 += o[34];
        const float inv0 = (l0 > 0.f) ? vs / l0 : 0.f, inv1 = (l1 > 0.f) ? vs / l1 : 0.f;
        const size_t slot = (size_t)(u + c) * 2 + wg;
        float* po0 = P.po + (slot * M + r0) * D;
        float* po1 = P.po + (slot * M + r1) * D;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            *reinterpret_cast<float2*>(po0 + 8 * j + cc) = make_float2(o[j * 4 + 0] * inv0, o[j * 4 + 1] * inv0);
            *reinterpret_cast<float2*>(po1 + 8 * j + cc) = make_float2(o[j * 4 + 2] * inv1, o[j * 4 + 3] * inv1);
        }
        if ((lane & 3) == 0) {
            P.plse[slot * M + r0] = st.m[0] + (__log2f(l0 > 0.f ? l0 : 1.f) - PSH);
            P.plse[slot * M + r1] = st.m[1] + (__log2f(l1 > 0.f ? l1 : 1.f) - PSH);
        }
    }
    // remaining loads (none are consumed: every issued tile belongs to this CTA's stream) - wait for them before exit
    cp_wait<0>();
    if (wg == 0) pp_sync(0);
}
'''

# (dev/svf) page-1 verify full: wide_c2 folded into two teams of a 512-thread CTA
CUDA_WCF_SRC = r'''

// Verify attention for 8-token blocks. Work units are (request b, KV-head pair hp); unit u covers its attended
// cached tokens plus one slot for the block's new tokens, and the concatenation of all units is split evenly over
// the P CTAs, so a CTA may cover the end of one unit and the start of the next (segments). Each segment leaves a
// partial (normalized output and log2-sum-exp per query row) in slot u + c, merged by _merge_wide_kernel; the
// segment that reaches a unit's end also builds the block's new keys/values, stores them to the cache and
// attends to them (causally).
// Warps 0-3 / 4-7: consumer warpgroups for KV heads 2hp / 2hp + 1 with 64 query rows each (row r = block token
// r / 8, query head r % 8): QK^T on FP8 wgmma (queries in registers), P V on FP16 wgmma (P in registers, V
// converted to a swizzled FP16 tile). Warps 8-11: producer warpgroup gathering the 128-byte K/V rows of both heads
// with cp.async into an NST-stage ring (full/empty mbarriers). Two CTAs per SM: setmaxnreg moves registers from
// the producer (32) to the consumers (104).
#define INFINITY __int_as_float(0x7f800000)
typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;

#ifndef NST
#define NST 4            // ring stages
#endif
#ifndef MINB
#define MINB 2           // CTAs per SM
#endif
#ifndef CREG
#define CREG 104
#endif
#ifndef TP2
#define TP2 0            // cached tiles in pairs (128 columns per softmax; one CTA per SM, 224 consumer registers)
#endif
#ifndef PREG
#define PREG 32
#endif
#ifndef RTAU
#define RTAU 2.0f         // lazy rescale: a row may outgrow its running max by up to 2^RTAU
#endif
#ifndef PSH
#define PSH (8.f - RTAU) // P scale 2^PSH: P <= 2^(PSH + RTAU) = 256 (E4M3 P in [0, 256], as FA3's FP8 path)
#endif
#define BN 64            // tokens per tile
#define D 64

struct Params {
    const u16* qkv;          // bf16 [B, L, QKVW]
    const int* seq_lens;     // [B]
    const long long* cache_loc;  // [B*L]
    const int* page_table;   // [B, pt_stride]
    unsigned char* k_cache;  // fp8 rows of HKV*64
    unsigned char* v_cache;
    const float* k_scale;
    const float* v_scale;
    const float* inv_freq;   // [32]
    float* po;               // [slots, 2*M, 64]
    float* plse;             // [slots, 2*M]
    int pt_stride;
    float qscale;            // qk_scale * sm_scale * log2(e)
    int L, HQ, HKV, page, window, has_rope, P, U;
};

__device__ __forceinline__ u32 smem_u32(const void* p) {
    return (u32)__cvta_generic_to_shared(p);
}
__device__ __forceinline__ void cp_async16(u32 dst, const void* src, bool pred) {
    int sz = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(sz));
}
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N)); }
__device__ __forceinline__ void wg_bar(int id) { asm volatile("bar.sync %0, 128;\n" :: "r"(id)); }

__device__ __forceinline__ float bf16_to_f(u16 x) { return __uint_as_float(((u32)x) << 16); }
__device__ __forceinline__ u16 f2e4m3x2(float lo, float hi) {
    u16 r; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(r) : "f"(hi), "f"(lo)); return r;
}
__device__ __forceinline__ u32 e4m3x2_to_f16x2(u16 x) {
    u32 r; asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(r) : "h"(x)); return r;
}
__device__ __forceinline__ void e4m3x4_to_f16x4(u32 w, u32& lo, u32& hi) {
    asm("{\n.reg .b16 l, h;\nmov.b32 {l, h}, %2;\ncvt.rn.f16x2.e4m3x2 %0, l;\ncvt.rn.f16x2.e4m3x2 %1, h;\n}\n"
        : "=r"(lo), "=r"(hi) : "r"(w));
}
__device__ __forceinline__ u32 hadd2(u32 a, u32 b) { u32 r; asm("add.rn.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(b)); return r; }
__device__ __forceinline__ float h2f_lo(u32 x) {
    float r; asm("{\n.reg .b16 l, h;\nmov.b32 {l, h}, %1;\ncvt.f32.f16 %0, l;\n}\n" : "=f"(r) : "r"(x)); return r;
}
__device__ __forceinline__ float h2f_hi(u32 x) {
    float r; asm("{\n.reg .b16 l, h;\nmov.b32 {l, h}, %1;\ncvt.f32.f16 %0, h;\n}\n" : "=f"(r) : "r"(x)); return r;
}
__device__ __forceinline__ u32 f2_to_f16x2(float lo, float hi) {
    u32 r; asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo)); return r;
}
__device__ __forceinline__ float ex2(float x) { float r; asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x)); return r; }
#ifndef EMASK_WC
#define EMASK_WC 0x5252
#endif

// ---- exp2 -> E4M3 without MUFU (dev/expsearch; dev/expint/README.md). x' = s f - (m - PSH) from the caller's FFMA.
#ifndef EXPSEQ
#define EXPSEQ 0
#endif
__device__ __forceinline__ u32 e4m3_quad(u16 lo, u16 hi) {
    u32 r; asm("mov.b32 %0, {%1, %2};" : "=r"(r) : "h"(lo), "h"(hi)); return r;
}
// s16q (families "square form"): t = fma.rn.f32(x', 2^-139, 14746 * 2^-149) is an fp32 DENORMAL whose bits are
// k = RNE(1024 x' + 14746) (non-.ftz on purpose); L = sat_u16 pack (k0, k1) (x' < -14.4, -inf -> 0) = f16 bits of
// 2^n (1 + f); L' = 0.5 (1 + f), C = 2^n (1 + 20/1024); r = L L' + C ~ 2^x' (f16x2); cvt.rn.satfinite.e4m3x2.f16x2.
__device__ __forceinline__ u16 exp2_e4m3x2_s16q(float x0, float x1) {
    u32 t0, t1, L, Lh, C, r; u16 o;
    asm("fma.rn.f32 %0, %1, 0f00000400, 0f0000399A;" : "=r"(t0) : "f"(x0));
    asm("fma.rn.f32 %0, %1, 0f00000400, 0f0000399A;" : "=r"(t1) : "f"(x1));
    asm("cvt.pack.sat.u16.s32 %0, %1, %2;" : "=r"(L) : "r"(t1), "r"(t0));
    asm("lop3.b32 %0, %1, 0x03FF03FF, 0x38003800, 0xEA;" : "=r"(Lh) : "r"(L));
    asm("lop3.b32 %0, %1, 0x7C007C00, 0x00140014, 0xEA;" : "=r"(C) : "r"(L));
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(L), "r"(Lh), "r"(C));
    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(o) : "r"(r));
    return o;
}
// s16m2 (families, multiplicative degree 2): m = 1 + f; q = (A m + B1) m + C ~ 2^f / (1 + f); r = L q.
__device__ __forceinline__ u16 exp2_e4m3x2_s16m2(float x0, float x1) {
    u32 t0, t1, L, mm, q, r; u16 o;
    asm("fma.rn.f32 %0, %1, 0f00000400, 0f00003C02;" : "=r"(t0) : "f"(x0));
    asm("fma.rn.f32 %0, %1, 0f00000400, 0f00003C02;" : "=r"(t1) : "f"(x1));
    asm("cvt.pack.sat.u16.s32 %0, %1, %2;" : "=r"(L) : "r"(t1), "r"(t0));
    asm("lop3.b32 %0, %1, 0x03FF03FF, 0x3C003C00, 0xEA;" : "=r"(mm) : "r"(L));
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(q) : "r"(mm), "r"(0x337D337Du), "r"(0xB987B987u));
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(q) : "r"(q), "r"(mm), "r"(0x3DCD3DCDu));
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(L), "r"(q));
    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(o) : "r"(r));
    return o;
}
// g14 (search "g-schr-sat-M14+EJ-HFMA2(v,M14,EJ)", non-folded): u = sat(x'/32 + 0.450077772); y = u 32768 + 1.5 2^23
// (low 16 bits = f16 bits of 2^n (1 + f)); v = PRMT(y0, y1); w = v (0.5 (1 + f)) + 2^n (1 + 17/1024); cvt.
__device__ __forceinline__ u16 exp2_e4m3x2_g14(float x0, float x1) {
    u32 y0, y1, v, M14, EJ, w; float u0, u1; u16 o;
    asm("fma.rn.sat.f32 %0, %1, 0f3D000000, 0f3EE67098;" : "=f"(u0) : "f"(x0));
    asm("fma.rn.sat.f32 %0, %1, 0f3D000000, 0f3EE67098;" : "=f"(u1) : "f"(x1));
    asm("fma.rn.f32 %0, %1, 0f47000000, 0f4B400000;" : "=r"(y0) : "f"(u0));
    asm("fma.rn.f32 %0, %1, 0f47000000, 0f4B400000;" : "=r"(y1) : "f"(u1));
    asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(v) : "r"(y0), "r"(y1));
    asm("lop3.b32 %0, %1, 0x03FF03FF, 0x38003800, 0xEA;" : "=r"(M14) : "r"(v));
    asm("lop3.b32 %0, %1, 0x7C007C00, 0x00110011, 0xEA;" : "=r"(EJ) : "r"(v));
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(w) : "r"(v), "r"(M14), "r"(EJ));
    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(o) : "r"(w));
    return o;
}
#if EXPSEQ == 1
#define EXP2_E4M3X2 exp2_e4m3x2_s16m2
#elif EXPSEQ == 2
#define EXP2_E4M3X2 exp2_e4m3x2_g14
#else
#define EXP2_E4M3X2 exp2_e4m3x2_s16q
#endif
#ifdef PDUMP
// debug build: every P register (x' of its 4 elements, the 4 E4M3 codes, emulated or not) to global memory
__device__ float4* g_dx;
__device__ uint2* g_dp;
__device__ unsigned int* g_dcnt;
__device__ unsigned int g_dmax;
__device__ unsigned int g_dstride;
#endif
// one P register: E4M3 of 2^x' for x' = s f - mu of 4 scores of one row (byte i = element i)
__device__ __forceinline__ u32 pexp4(const bool emu, float s0, float s1, float s2, float s3, float f, float mu) {
    const float x0 = fmaf(s0, f, -mu), x1 = fmaf(s1, f, -mu), x2 = fmaf(s2, f, -mu), x3 = fmaf(s3, f, -mu);
    u32 r;
    if (emu) r = e4m3_quad(EXP2_E4M3X2(x0, x1), EXP2_E4M3X2(x2, x3));
    else r = (u32)f2e4m3x2(ex2(x0), ex2(x1)) | ((u32)f2e4m3x2(ex2(x2), ex2(x3)) << 16);
#ifdef PDUMP
    if (g_dx) {
        const unsigned int i = atomicAdd(g_dcnt, 1u);
        if (i % g_dstride == 0 && i / g_dstride < g_dmax) {
            g_dx[i / g_dstride] = make_float4(x0, x1, x2, x3); g_dp[i / g_dstride] = make_uint2(r, emu ? 1u : 0u);
        }
    }
#endif
    return r;
}
__device__ __forceinline__ float fast_cos(float x) { float r; asm("cos.approx.f32 %0, %1;\n" : "=f"(r) : "f"(x)); return r; }
__device__ __forceinline__ float fast_sin(float x) { float r; asm("sin.approx.f32 %0, %1;\n" : "=f"(r) : "f"(x)); return r; }
__device__ __forceinline__ void cos_sin(float ang, float& c, float& s) {
    float k = rintf(ang * 0.15915494309189535f);
    float r = fmaf(k, -6.28125f, ang);
    r = fmaf(k, -0.0019353071693331003f, r);
    r = fmaf(k, -1.0253131677018246e-11f, r);
    c = fast_cos(r); s = fast_sin(r);
}

// wgmma descriptors
__device__ __forceinline__ u64 desc_encode(u32 x) { return (u64)((x & 0x3FFFF) >> 4); }
// MN-major 128B swizzle: rows of 128 B, 8-row atoms of 1024 B (SBO), LBO unused for a single atom.
__device__ __forceinline__ u64 make_desc_sw128(u32 addr) {
    return desc_encode(addr) | (desc_encode(16) << 16) | (desc_encode(1024) << 32) | (1ull << 62);
}

__device__ __forceinline__ void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void wgmma_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory"); }

// S[64 x 64] (+)= A[64 x 32] (e4m3, registers) * B[64 tokens x 32] (e4m3, smem K-major)
__device__ __forceinline__ void wgmma_qk(float (&d)[32], const u32 (&a)[4], u64 desc, int scale_d) {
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
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
}
// S16[64 x 16] = A[64 x 32] (e4m3, registers) * B[16 tokens x 32]
__device__ __forceinline__ void wgmma_qk16(float (&d)[8], const u32 (&a)[4], u64 desc, int scale_d) {
    asm volatile(
    "{\n.reg .pred p;\nsetp.ne.b32 p, %13, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 "
    "{%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, p, 1, 1;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
}
// S[64 x 64] (+)= Q[64 x 32] (e4m3, smem K-major 64B swizzle) * B[64 tokens x 32] (e4m3, smem K-major)
__device__ __forceinline__ void wgmma_qk_ss(float (&d)[32], u64 adesc, u64 bdesc, int scale_d) {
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
    : "l"(adesc), "l"(bdesc), "r"(scale_d));
}
// the same with D = A * B (scale-d 0): write-only accumulators, so nothing has to define them before
__device__ __forceinline__ void wgmma_qk_ss0(float (&d)[32], u64 adesc, u64 bdesc) {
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
__device__ __forceinline__ void wgmma_qk16_ss(float (&d)[8], u64 adesc, u64 bdesc, int scale_d) {
    asm volatile(
    "{\n.reg .pred p;\nsetp.ne.b32 p, %10, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 "
    "{%0, %1, %2, %3, %4, %5, %6, %7}, %8, %9, p, 1, 1;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
    : "l"(adesc), "l"(bdesc), "r"(scale_d));
}
// O[64 x 64] += P[64 x 16] (f16, registers) * V[16 tokens x 64] (f16, smem MN-major SW128)
__device__ __forceinline__ void wgmma_pv(float (&d)[36], const u32 (&a)[4], u64 desc) {
    asm volatile(
    "{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
    "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
    "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
    "{%32, %33, %34, %35}, %36, p, 1, 1, 1;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
      "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
      "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
      "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}

// O[64 x 72] += P[64 x 32] (e4m3, registers) * V^T[72 x 32] (e4m3, smem K-major 64B swizzle); rows 64..71 of
// V^T are ones, so accumulator columns 64..71 (d[32..35]) carry the row sums of the E4M3 P.
__device__ __forceinline__ void wgmma_pv72(float (&d)[36], const u32 (&a)[4], u64 desc) {
    asm volatile(
    "{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 "
    "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
    "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35}, "
    "{%36, %37, %38, %39}, %40, p, 1, 1;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
      "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
      "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
      "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
      "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}

// K tiles: K-major with the 64-byte swizzle (each token's 64 B contiguous, 16-byte chunks permuted by
// (row / 2) % 4), 4 KB per head; head 1's rows are token-pair swapped (row = tok ^ 1) so that a producer
// instruction's 8-lane phase (one token, 8 chunks over both heads) hits distinct banks (cp.async fills are slow
// when a 128-byte source row is scattered in 16-byte pieces). Columns of head 1's scores are then tokens col ^ 1,
// and its converted V rows are swapped the same way. V raw rows: [tok][64] per head, heads VH apart.
#define KH 4096
#ifndef NEWW
#define NEWW 1           // split weight of a unit's new-token slot (positions)
#endif
#define VH (BN * 64 + 64)
#define VTB (72 * 64)    // V^T buffer: 64 dim rows + 8 rows of ones (E4M3 1.0)
__device__ __forceinline__ u32 ksw_off(int r, int chunk) { return r * 64 + ((chunk ^ ((r >> 1) & 3)) << 4); }
// K-major 64B swizzle: 8-row groups of 512 B (SBO); LBO unused
__device__ __forceinline__ u64 make_desc_sw64(u32 addr) {
    return desc_encode(addr) | (desc_encode(16) << 16) | (desc_encode(512) << 32) | (2ull << 62);
}
__device__ __forceinline__ u32 v16_off(int tok, int chunk) { return tok * 128 + ((chunk ^ (tok & 7)) << 4); }

// One warpgroup's online softmax state for its 64 rows: each thread owns rows (warp*16 + lane/4) and +8.
struct Soft { float m[2]; float l[2]; };

__device__ __forceinline__ void softmax_tile(float (&s)[32], Soft& st, float (&o)[36], float f, u32 (&pa)[4][4]) {
    // s: accumulator layout, s[j*4 + 0..1] row0 cols 8j+2c+{0,1}; s[j*4+2..3] row1.
    float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        mx0 = fmaxf(mx0, fmaxf(s[j * 4 + 0], s[j * 4 + 1]));
        mx1 = fmaxf(mx1, fmaxf(s[j * 4 + 2], s[j * 4 + 3]));
    }
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 1));
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 2));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 1));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 2));
    float mn0 = fmaxf(st.m[0], mx0 * f), mn1 = fmaxf(st.m[1], mx1 * f);
    float mu0 = (mn0 == -INFINITY) ? 0.f : mn0, mu1 = (mn1 == -INFINITY) ? 0.f : mn1;
    float a0 = ex2(st.m[0] - mu0), a1 = ex2(st.m[1] - mu1);
    st.m[0] = mn0; st.m[1] = mn1;
    mu0 -= PSH; mu1 -= PSH;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        float p0 = ex2(fmaf(s[j * 4 + 0], f, -mu0));
        float p1 = ex2(fmaf(s[j * 4 + 1], f, -mu0));
        float p2 = ex2(fmaf(s[j * 4 + 2], f, -mu1));
        float p3 = ex2(fmaf(s[j * 4 + 3], f, -mu1));
        // A fragment for k16 chunk kk = j/2: j even -> regs 0 (row0), 1 (row1); j odd -> regs 2, 3.
        pa[j >> 1][(j & 1) * 2 + 0] = f2_to_f16x2(p0, p1);
        pa[j >> 1][(j & 1) * 2 + 1] = f2_to_f16x2(p2, p3);
    }
    // row sums of the f16 probabilities (the values P V uses)
    u32 h0 = hadd2(hadd2(hadd2(pa[0][0], pa[0][2]), hadd2(pa[1][0], pa[1][2])), hadd2(hadd2(pa[2][0], pa[2][2]), hadd2(pa[3][0], pa[3][2])));
    u32 h1 = hadd2(hadd2(hadd2(pa[0][1], pa[0][3]), hadd2(pa[1][1], pa[1][3])), hadd2(hadd2(pa[2][1], pa[2][3]), hadd2(pa[3][1], pa[3][3])));
    st.l[0] = st.l[0] * a0 + (h2f_lo(h0) + h2f_hi(h0));
    st.l[1] = st.l[1] * a1 + (h2f_lo(h1) + h2f_hi(h1));
    if (!__all_sync(0xffffffff, (a0 == 1.f) & (a1 == 1.f))) {
#pragma unroll
        for (int j = 0; j < 9; ++j) {
            o[j * 4 + 0] *= a0; o[j * 4 + 1] *= a0;
            o[j * 4 + 2] *= a1; o[j * 4 + 3] *= a1;
        }
    }
}

// The same with E4M3 P (A fragments of the two k32 steps of P V): register r of step k holds row r0 (r even) or
// r1 (r odd), score columns 32 k + 16 (r / 2) + {2q, 2q + 1, 8 + 2q, 9 + 2q} (q = lane % 4): positions 4q .. 4q + 3
// of V^T as built by the transpose.
__device__ __forceinline__ u32 h2_to_e4m3x4(u32 a, u32 b) {
    unsigned short x, y;
    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(x) : "r"(a));
    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(y) : "r"(b));
    return (u32)x | ((u32)y << 16);
}
// Exact online softmax of a cached tile with E4M3 P against the running max (P in [0, 2^PSH]); the row sums come
// out of P V (the ones rows of V^T), so only the max is reduced here. O (with its row-sum columns) and the new
// tokens' partial sums st.l are rescaled when some row's max grew.
__device__ __forceinline__ void softmax_tile8(float (&s)[32], Soft& st, float (&o)[36], float f, u32 (&p8)[2][4]) {
    float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        mx0 = fmaxf(mx0, fmaxf(s[j * 4 + 0], s[j * 4 + 1]));
        mx1 = fmaxf(mx1, fmaxf(s[j * 4 + 2], s[j * 4 + 3]));
    }
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 1));
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 2));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 1));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 2));
    const float mn0 = fmaxf(st.m[0], mx0 * f), mn1 = fmaxf(st.m[1], mx1 * f);
    float mu0 = (mn0 == -INFINITY) ? 0.f : mn0, mu1 = (mn1 == -INFINITY) ? 0.f : mn1;
    const float a0 = ex2(st.m[0] - mu0), a1 = ex2(st.m[1] - mu1);
    st.m[0] = mn0; st.m[1] = mn1;
    if (!__all_sync(0xffffffff, (a0 == 1.f) & (a1 == 1.f))) {
#pragma unroll
        for (int j = 0; j < 9; ++j) {
            o[j * 4 + 0] *= a0; o[j * 4 + 1] *= a0;
            o[j * 4 + 2] *= a1; o[j * 4 + 3] *= a1;
        }
        st.l[0] *= a0; st.l[1] *= a1;
    }
    mu0 -= PSH; mu1 -= PSH;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        s[j * 4 + 0] = ex2(fmaf(s[j * 4 + 0], f, -mu0));
        s[j * 4 + 1] = ex2(fmaf(s[j * 4 + 1], f, -mu0));
        s[j * 4 + 2] = ex2(fmaf(s[j * 4 + 2], f, -mu1));
        s[j * 4 + 3] = ex2(fmaf(s[j * 4 + 3], f, -mu1));
    }
    // register r of k32 step k: row r0 (r even) / r1 (r odd), score column blocks j = 4k + 2 (r / 2) and j + 1
#pragma unroll
    for (int k = 0; k < 2; ++k)
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int j = 4 * k + 2 * (r >> 1), e = (r & 1) * 2;
            p8[k][r] = (u32)f2e4m3x2(s[j * 4 + e], s[j * 4 + e + 1]) | ((u32)f2e4m3x2(s[(j + 1) * 4 + e], s[(j + 1) * 4 + e + 1]) << 16);
        }
}
// The same over a pair of 64-token tiles (sa: columns 0..63, sb: 64..127): one max and one rescale per 128
// columns; p8[k] for k32 steps 0, 1 come from sa, 2, 3 from sb.
__device__ __forceinline__ void softmax_tile8x2(float (&sa)[32], float (&sb)[32], Soft& st, float (&o)[36], float f, u32 (&p8)[4][4]) {
    float mx0 = fmaxf(sa[0], sa[1]), mx1 = fmaxf(sa[2], sa[3]);
    mx0 = fmaxf(mx0, fmaxf(sb[0], sb[1])); mx1 = fmaxf(mx1, fmaxf(sb[2], sb[3]));
#pragma unroll
    for (int j = 1; j < 8; ++j) {
        mx0 = fmaxf(mx0, fmaxf(fmaxf(sa[j * 4 + 0], sa[j * 4 + 1]), fmaxf(sb[j * 4 + 0], sb[j * 4 + 1])));
        mx1 = fmaxf(mx1, fmaxf(fmaxf(sa[j * 4 + 2], sa[j * 4 + 3]), fmaxf(sb[j * 4 + 2], sb[j * 4 + 3])));
    }
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 1));
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 2));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 1));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 2));
    const float mn0 = fmaxf(st.m[0], mx0 * f), mn1 = fmaxf(st.m[1], mx1 * f);
    float mu0 = (mn0 == -INFINITY) ? 0.f : mn0, mu1 = (mn1 == -INFINITY) ? 0.f : mn1;
    const float a0 = ex2(st.m[0] - mu0), a1 = ex2(st.m[1] - mu1);
    st.m[0] = mn0; st.m[1] = mn1;
    if (!__all_sync(0xffffffff, (a0 == 1.f) & (a1 == 1.f))) {
#pragma unroll
        for (int j = 0; j < 9; ++j) {
            o[j * 4 + 0] *= a0; o[j * 4 + 1] *= a0;
            o[j * 4 + 2] *= a1; o[j * 4 + 3] *= a1;
        }
        
    }
    mu0 -= PSH; mu1 -= PSH;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        sa[j * 4 + 0] = ex2(fmaf(sa[j * 4 + 0], f, -mu0));
        sa[j * 4 + 1] = ex2(fmaf(sa[j * 4 + 1], f, -mu0));
        sa[j * 4 + 2] = ex2(fmaf(sa[j * 4 + 2], f, -mu1));
        sa[j * 4 + 3] = ex2(fmaf(sa[j * 4 + 3], f, -mu1));
        sb[j * 4 + 0] = ex2(fmaf(sb[j * 4 + 0], f, -mu0));
        sb[j * 4 + 1] = ex2(fmaf(sb[j * 4 + 1], f, -mu0));
        sb[j * 4 + 2] = ex2(fmaf(sb[j * 4 + 2], f, -mu1));
        sb[j * 4 + 3] = ex2(fmaf(sb[j * 4 + 3], f, -mu1));
    }
#pragma unroll
    for (int k = 0; k < 2; ++k)
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int j = 4 * k + 2 * (r >> 1), e = (r & 1) * 2;
            p8[k][r] = (u32)f2e4m3x2(sa[j * 4 + e], sa[j * 4 + e + 1]) | ((u32)f2e4m3x2(sa[(j + 1) * 4 + e], sa[(j + 1) * 4 + e + 1]) << 16);
            p8[2 + k][r] = (u32)f2e4m3x2(sb[j * 4 + e], sb[j * 4 + e + 1]) | ((u32)f2e4m3x2(sb[(j + 1) * 4 + e], sb[(j + 1) * 4 + e + 1]) << 16);
        }
}
// softmax_tile8x2 in two parts: the row maxima of the 128 columns (thread-local, then over the quad) ...
__device__ __forceinline__ void rowmax8x2(const float (&sa)[32], const float (&sb)[32], float& mx0, float& mx1) {
    mx0 = fmaxf(sa[0], sa[1]); mx1 = fmaxf(sa[2], sa[3]);
    mx0 = fmaxf(mx0, fmaxf(sb[0], sb[1])); mx1 = fmaxf(mx1, fmaxf(sb[2], sb[3]));
#pragma unroll
    for (int j = 1; j < 8; ++j) {
        mx0 = fmaxf(mx0, fmaxf(fmaxf(sa[j * 4 + 0], sa[j * 4 + 1]), fmaxf(sb[j * 4 + 0], sb[j * 4 + 1])));
        mx1 = fmaxf(mx1, fmaxf(fmaxf(sa[j * 4 + 2], sa[j * 4 + 3]), fmaxf(sb[j * 4 + 2], sb[j * 4 + 3])));
    }
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 1));
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 2));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 1));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 2));
}
// ... and the rescale / exponentials / E4M3 P
__device__ __forceinline__ void softexp8x2(float (&sa)[32], float (&sb)[32], Soft& st, float (&o)[36], float f, u32 (&p8)[4][4], float mx0, float mx1) {
    const float mn0 = fmaxf(st.m[0], mx0 * f), mn1 = fmaxf(st.m[1], mx1 * f);
    float mu0 = (mn0 == -INFINITY) ? 0.f : mn0, mu1 = (mn1 == -INFINITY) ? 0.f : mn1;
    const float a0 = ex2(st.m[0] - mu0), a1 = ex2(st.m[1] - mu1);
    st.m[0] = mn0; st.m[1] = mn1;
    if (!__all_sync(0xffffffff, (a0 == 1.f) & (a1 == 1.f))) {
#pragma unroll
        for (int j = 0; j < 9; ++j) {
            o[j * 4 + 0] *= a0; o[j * 4 + 1] *= a0;
            o[j * 4 + 2] *= a1; o[j * 4 + 3] *= a1;
        }
    }
    mu0 -= PSH; mu1 -= PSH;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        sa[j * 4 + 0] = ex2(fmaf(sa[j * 4 + 0], f, -mu0));
        sa[j * 4 + 1] = ex2(fmaf(sa[j * 4 + 1], f, -mu0));
        sa[j * 4 + 2] = ex2(fmaf(sa[j * 4 + 2], f, -mu1));
        sa[j * 4 + 3] = ex2(fmaf(sa[j * 4 + 3], f, -mu1));
        sb[j * 4 + 0] = ex2(fmaf(sb[j * 4 + 0], f, -mu0));
        sb[j * 4 + 1] = ex2(fmaf(sb[j * 4 + 1], f, -mu0));
        sb[j * 4 + 2] = ex2(fmaf(sb[j * 4 + 2], f, -mu1));
        sb[j * 4 + 3] = ex2(fmaf(sb[j * 4 + 3], f, -mu1));
    }
#pragma unroll
    for (int k = 0; k < 2; ++k)
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int j = 4 * k + 2 * (r >> 1), e = (r & 1) * 2;
            p8[k][r] = (u32)f2e4m3x2(sa[j * 4 + e], sa[j * 4 + e + 1]) | ((u32)f2e4m3x2(sa[(j + 1) * 4 + e], sa[(j + 1) * 4 + e + 1]) << 16);
            p8[2 + k][r] = (u32)f2e4m3x2(sb[j * 4 + e], sb[j * 4 + e + 1]) | ((u32)f2e4m3x2(sb[(j + 1) * 4 + e], sb[(j + 1) * 4 + e + 1]) << 16);
        }
}
__device__ __forceinline__ u32 prmt(u32 a, u32 b, u32 sel) {
    u32 d; asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(b), "r"(sel)); return d;
}
__device__ __forceinline__ void ldsm_x4_t(u32& r0, u32& r1, u32& r2, u32& r3, u32 addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr) : "memory");
}
__device__ __forceinline__ void stsm_x4(u32 addr, u32 r0, u32 r1, u32 r2, u32 r3) {
    asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};\n"
                 :: "r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}

#ifndef STALE
#define STALE 1
#endif
// Fast path: p = 2^(s f - m) against the running row max m, kept as is (no row max, no rescale; p above 1 is fine
// in f16 / f32). Returns false when some row of the warp may have outgrown m (a thread's f16 partial row sum above
// 2^14, or not finite, e.g. m = -inf before a segment's first tile); the scores are then recomputed (requk) and the
// exact softmax runs.
__device__ __forceinline__ bool softmax_fast(const float (&s)[32], Soft& st, float f, u32 (&pa)[4][4]) {
    const float m0 = st.m[0], m1 = st.m[1];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float p0 = ex2(fmaf(s[j * 4 + 0], f, -m0));
        const float p1 = ex2(fmaf(s[j * 4 + 1], f, -m0));
        const float p2 = ex2(fmaf(s[j * 4 + 2], f, -m1));
        const float p3 = ex2(fmaf(s[j * 4 + 3], f, -m1));
        pa[j >> 1][(j & 1) * 2 + 0] = f2_to_f16x2(p0, p1);
        pa[j >> 1][(j & 1) * 2 + 1] = f2_to_f16x2(p2, p3);
    }
    u32 h0 = hadd2(hadd2(hadd2(pa[0][0], pa[0][2]), hadd2(pa[1][0], pa[1][2])), hadd2(hadd2(pa[2][0], pa[2][2]), hadd2(pa[3][0], pa[3][2])));
    u32 h1 = hadd2(hadd2(hadd2(pa[0][1], pa[0][3]), hadd2(pa[1][1], pa[1][3])), hadd2(hadd2(pa[2][1], pa[2][3]), hadd2(pa[3][1], pa[3][3])));
    const float s0 = h2f_lo(h0) + h2f_hi(h0), s1 = h2f_lo(h1) + h2f_hi(h1);
    if (!__all_sync(0xffffffff, (s0 <= 16384.f) & (s1 <= 16384.f))) return false;
    st.l[0] += s0; st.l[1] += s1;
    return true;
}
// the same with the decision taken over the whole warpgroup (named barrier `bar`, 128 threads): either every warp
// keeps its fast-path P or every warp redoes the tile
// ping-pong of the two consumer warpgroups over the tensor core: warpgroup w runs its GEMM phase (P V of a tile,
// then QK of the next) between bar.sync 4 + w and bar.arrive 4 + (1 - w), so one warpgroup's softmax overlaps the
// other's GEMMs
#ifndef NOPP
#define NOPP 0
#endif
__device__ __forceinline__ void pp_sync(int wg) { if (!NOPP) asm volatile("bar.sync %0, 256;\n" :: "r"(4 + wg) : "memory"); }
__device__ __forceinline__ void pp_arrive(int wg) { if (!NOPP) asm volatile("bar.arrive %0, 256;\n" :: "r"(5 - wg) : "memory"); }
__device__ __forceinline__ bool softmax_fast_wg(const float (&s)[32], Soft& st, float f, u32 (&pa)[4][4], int bar) {
    const float m0 = st.m[0], m1 = st.m[1];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float p0 = ex2(fmaf(s[j * 4 + 0], f, -m0));
        const float p1 = ex2(fmaf(s[j * 4 + 1], f, -m0));
        const float p2 = ex2(fmaf(s[j * 4 + 2], f, -m1));
        const float p3 = ex2(fmaf(s[j * 4 + 3], f, -m1));
        pa[j >> 1][(j & 1) * 2 + 0] = f2_to_f16x2(p0, p1);
        pa[j >> 1][(j & 1) * 2 + 1] = f2_to_f16x2(p2, p3);
    }
    u32 h0 = hadd2(hadd2(hadd2(pa[0][0], pa[0][2]), hadd2(pa[1][0], pa[1][2])), hadd2(hadd2(pa[2][0], pa[2][2]), hadd2(pa[3][0], pa[3][2])));
    u32 h1 = hadd2(hadd2(hadd2(pa[0][1], pa[0][3]), hadd2(pa[1][1], pa[1][3])), hadd2(hadd2(pa[2][1], pa[2][3]), hadd2(pa[3][1], pa[3][3])));
    const float s0 = h2f_lo(h0) + h2f_hi(h0), s1 = h2f_lo(h1) + h2f_hi(h1);
    const int okp = (s0 <= 16384.f) & (s1 <= 16384.f);
    int ok;
    asm volatile("{\n.reg .pred p, q;\nsetp.ne.b32 p, %1, 0;\nbar.red.and.pred q, %2, 128, p;\nselp.b32 %0, 1, 0, q;\n}\n"
                 : "=r"(ok) : "r"(okp), "r"(bar) : "memory");
    if (!ok) return false;
    st.l[0] += s0; st.l[1] += s1;
    return true;
}
__device__ __forceinline__ void ldsm_x4(u32& r0, u32& r1, u32& r2, u32& r3, u32 addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr) : "memory");
}
__device__ __forceinline__ void mma_e4m3(float* d, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// This warp's 16 rows of S, in the wgmma accumulator layout (which matches mma.sync's per n-tile), recomputed
// with per-warp mma.sync from the head's K tile (smem row = score column, as the wgmma reads it); the query
// fragments double as mma.sync A fragments (rows r0 / r1, k halves).
__device__ __forceinline__ void requk(float (&s)[32], const u32 (&qa)[2][4], u32 kbase, int lane) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        s[j * 4 + 0] = s[j * 4 + 1] = s[j * 4 + 2] = s[j * 4 + 3] = 0.f;
        u32 b0, b1, b2, b3;
        const int r = 8 * j + (lane & 7);
        ldsm_x4(b0, b1, b2, b3, kbase + ksw_off(r, lane >> 3));
        mma_e4m3(&s[j * 4], qa[0][0], qa[0][1], qa[0][2], qa[0][3], b0, b1);
        mma_e4m3(&s[j * 4], qa[1][0], qa[1][1], qa[1][2], qa[1][3], b2, b3);
    }
}

// Unit u's attended cached tokens [lo, seq) and its share n = seq - lo + 1 of the concatenation.
__device__ __forceinline__ int unit_seq(const Params& P, int u) { return P.seq_lens[u / (P.HKV / 2)]; }
__device__ __forceinline__ int unit_lo(const Params& P, int seq) { return P.window > 0 ? max(seq - P.window + 1, 0) : 0; }
// Warp-cooperative scan over the units: total of all shares, and the unit containing global position g with
// its start (u = U if g is past the end). Every lane gets the results.
__device__ __forceinline__ void find_unit(const Params& P, int g, int& u, int& ustart, int& total) {
    const int lane = threadIdx.x & 31;
    int base = 0;
    u = P.U; ustart = 0;
    bool found = false;
    for (int c0 = 0; c0 < P.U; c0 += 32) {
        const int uu = c0 + lane;
        int n = 0;
        if (uu < P.U) { const int sq = unit_seq(P, uu); n = sq - unit_lo(P, sq) + NEWW; }
        int x = n;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) { const int y = __shfl_up_sync(0xffffffff, x, o); if (lane >= o) x += y; }
        const int excl = base + x - n;
        const unsigned m = __ballot_sync(0xffffffff, n > 0 && g >= excl && g < excl + n);
        if (!found && m) { const int src = __ffs(m) - 1; u = c0 + src; ustart = __shfl_sync(0xffffffff, excl, src); found = true; }
        base += __shfl_sync(0xffffffff, x, 31);
    }
    total = base;
}
__device__ __forceinline__ void mbar_init(u64* b, int cnt) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(smem_u32(b)), "r"(cnt));
}
__device__ __forceinline__ void mbar_arrive(u64* b) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(smem_u32(b)) : "memory");
}
__device__ __forceinline__ void mbar_wait(u64* b, u32 parity) {
    asm volatile("{\n.reg .pred p;\nWAIT_%=: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra WAIT_%=;\n}\n"
                 :: "r"(smem_u32(b)), "r"(parity) : "memory");
}
__device__ __forceinline__ void cp_arrive_noinc(u64* b) {
    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" :: "r"(smem_u32(b)) : "memory");
}


// softexp8x2 with the warp vote first: the alpha exponentials and the O rescale only when some row's max grew
__device__ __forceinline__ void softexp8x2v(float (&sa)[32], float (&sb)[32], Soft& st, float (&o)[36], float f, u32 (&p8)[4][4], float mx0, float mx1) {
    const float mn0 = fmaxf(st.m[0], mx0 * f), mn1 = fmaxf(st.m[1], mx1 * f);
    if (!__all_sync(0xffffffff, (mx0 * f <= st.m[0] + RTAU) & (mx1 * f <= st.m[1] + RTAU))) {
        const float a0 = ex2(st.m[0] - mn0), a1 = ex2(st.m[1] - mn1);
#pragma unroll
        for (int j = 0; j < 9; ++j) {
            o[j * 4 + 0] *= a0; o[j * 4 + 1] *= a0;
            o[j * 4 + 2] *= a1; o[j * 4 + 3] *= a1;
        }
        st.m[0] = mn0; st.m[1] = mn1;
    }
    // (a row with no valid score yet keeps m = -inf: its exponent base must stay finite)
    const float mu0 = (st.m[0] == -INFINITY ? 0.f : st.m[0]) - PSH, mu1 = (st.m[1] == -INFINITY ? 0.f : st.m[1]) - PSH;
    // P register (kk, r): row r0 (r even) / r1 (r odd), columns of blocks j, j + 1 (j = 4 (kk % 2) + 2 (r / 2)) of
    // sa (kk < 2) / sb; registers whose bit kk * 4 + r of EMASK_WC is set use the MUFU-free sequence
#pragma unroll
    for (int k = 0; k < 2; ++k)
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int j = 4 * k + 2 * (r >> 1), e = (r & 1) * 2;
            const float mu = e ? mu1 : mu0;
            p8[k][r] = pexp4((EMASK_WC >> (k * 4 + r)) & 1, sa[j * 4 + e], sa[j * 4 + e + 1], sa[(j + 1) * 4 + e], sa[(j + 1) * 4 + e + 1], f, mu);
            p8[2 + k][r] = pexp4((EMASK_WC >> (8 + k * 4 + r)) & 1, sb[j * 4 + e], sb[j * 4 + e + 1], sb[(j + 1) * 4 + e], sb[(j + 1) * 4 + e + 1], f, mu);
        }
}

// ============================================================================================================
// wide_c2: verify attention for full layers with 128 score columns per softmax and four consumer warpgroups per SM:
// two CTAs per SM of 256 threads (warpgroup w = KV head 2 hp + w), no producer warpgroup - every thread issues its
// share of the K/V gathers (cp.async, whole 128-byte rows of both heads, 128B swizzle) a few tiles ahead, from its
// softmax phase. The CTA's work is a stream of 64-token tiles over its segments (segment table built at entry);
// page-table entries are staged into shared memory by cp.async in blocks of 4 tiles (own mbarriers). Tiles are
// consumed in pairs (one max / rescale per 128 columns); P V on FP8 with V^T and tensor-core row sums as wide_bal.
#ifndef SEGMAX
#define SEGMAX 64        // segments per CTA (the host passes the number of units)
#endif
struct SegE { int k0; int u; int start; int end; };   // first stream tile, unit (bit 31: ends the unit), [start, end)
// The stream is consumed in pairs of tiles (a segment's tile count is padded to even: the padding tile is all
// masked, its rows zero-filled); pair q lives in ring slot q % 2 (tiles 2 (q % 2), 2 (q % 2) + 1 of k / v).
struct CSmem {
    u64 full[2];                                    // pair slot loaded (128 arrivals: warpgroup 1's copies)
    u64 empty[2];                                   // pair slot released by both warpgroups (256)
    u64 ptfull[4];                                  // page-table buffer staged (128: warpgroup 0)
    int nseg, ntot;
    alignas(16) SegE seg[SEGMAX + 1];
    alignas(16) int ptb[4][2 * BN];                 // cache rows of the tokens of pair q in buffer q % 4 (~0: none)
    alignas(1024) unsigned char k[4][2 * KH];       // 64 tokens x 128 B (both heads), 128B swizzle
    alignas(1024) unsigned char v[4][2 * KH];
    alignas(1024) unsigned char q[2][64 * 64];
    alignas(1024) unsigned char vt[2][2][VTB];
};

__device__ __forceinline__ void pp_sync_t(int team, int w) { asm volatile("bar.sync %0, 256;\n" :: "r"(6 + 2 * team + w) : "memory"); }
__device__ __forceinline__ void pp_arrive_t(int team, int w) { asm volatile("bar.arrive %0, 256;\n" :: "r"(7 + 2 * team - w) : "memory"); }
// wide_c2f: wide_c2 folded into one CTA of 512 threads per SM - two teams of two warpgroups, each team one former CTA
// (virtual CTA 2 blockIdx + team: its own share, ring, barriers, segment table, query and V^T buffers)
extern "C" __global__ void __launch_bounds__(512, 1) wide_c2f(Params P) {
    extern __shared__ __align__(1024) unsigned char smem_raw[];
    unsigned char* base = smem_raw + ((1024 - (smem_u32(smem_raw) & 1023)) & 1023);
    const int team = __shfl_sync(0xffffffff, (int)threadIdx.x >> 8, 0);
    CSmem& sm = reinterpret_cast<CSmem*>(base)[team];
    asm volatile("griddepcontrol.launch_dependents;\n" ::);
    const int tid = threadIdx.x & 255;             // (team-local)
    const int G = P.HQ / P.HKV;
    const int L = P.L;
    const int NHP = P.HKV / 2;
    const int QKVW = (2 * P.HQ + 2 * P.HKV) * D;
    const int c = 2 * blockIdx.x + team;           // virtual CTA
    int u0, us0, total;
    find_unit(P, 0, u0, us0, total);
    const int per = (total + P.P - 1) / P.P;
    const int g0 = c * per;
    const int g1 = min(g0 + per, total);
    if (g0 >= g1) return;
    find_unit(P, g0, u0, us0, total);
    if (tid == 0) {
        for (int i = 0; i < 2; ++i) { mbar_init(&sm.full[i], 128); mbar_init(&sm.empty[i], 256); }
        for (int i = 0; i < 4; ++i) mbar_init(&sm.ptfull[i], 128);
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
        int k = 0, ns = 0, u = u0, ustart = us0;
        for (int g = g0; g < g1; ) {
            const int seq = unit_seq(P, u), lo = unit_lo(P, seq), n = seq - lo + NEWW;
            const int seg_end = min(g1, ustart + n);
            const int start = lo + (g - ustart), end = min(lo + (seg_end - ustart), seq);
            const int nt = end > start ? (end - start + BN - 1) / BN : 0;
            sm.seg[ns].k0 = k; sm.seg[ns].u = u | ((seg_end == ustart + n) ? (int)0x80000000 : 0);
            sm.seg[ns].start = start; sm.seg[ns].end = end;
            k += (nt + 1) & ~1; ++ns;
            g = seg_end; ustart += n; ++u;
        }
        sm.seg[ns].k0 = k;
        sm.nseg = ns; sm.ntot = k;
    }
    asm volatile("bar.sync %0, 256;\n" :: "r"(10 + team) : "memory");   // (team sync)
    const int nseg = sm.nseg, NP = sm.ntot >> 1;

    // ---- loads. Warpgroup 0 stages the page-table entries of pair q (4 pairs ahead of its consumption) into buffer
    // q % 4: the cache row of each token, ~0 past its segment's end. Warpgroup 1 - the second of the ping-pong, so
    // the last to release a slot - gathers the K/V rows of pair q + 2 into the slot pair q just released
    // (cp.async, zero-filled rows for ~0): thread t takes rows lr + 16 i (i < 8: both tiles), 16-byte chunk lch.
    const int wg = __shfl_sync(0xffffffff, tid >> 7, 0);   // (broadcast: compiled as warp-uniform)
    const int t = tid & 127;
    const int lr = t >> 3, lch = t & 7;
    int lhint = 0, phint = 0;
    const u32 ldst = lr * 128 + ((lch ^ (lr & 7)) << 4);           // smem offset of row lr (row lr + 16 i: + 2048 i)
    auto stage_pair = [&](int q) {                 // warpgroup 0: entry t of pair q
        while (sm.seg[phint + 1].k0 <= 2 * q) ++phint;
        const int su = sm.seg[phint].u & 0x7fffffff;
        const int tok = sm.seg[phint].start + (2 * q - sm.seg[phint].k0) * BN + t;
        const bool ok = tok < sm.seg[phint].end;
        const int* ptr = P.page_table + (size_t)(su / NHP) * P.pt_stride;
        if (P.page == 1 && ok) {
            asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n"
                         :: "r"(smem_u32(&sm.ptb[q & 3][t])), "l"(ptr + tok));
            cp_arrive_noinc(&sm.ptfull[q & 3]);
        } else {
            sm.ptb[q & 3][t] = ok ? ptr[tok / P.page] * P.page + tok % P.page : -1;
            mbar_arrive(&sm.ptfull[q & 3]);
        }
    };
    auto issue = [&](int q) {                      // warpgroup 1: the K/V rows of pair q
        mbar_wait(&sm.ptfull[q & 3], (q >> 2) & 1);
        const int stg = q & 1;
        if (q >= 2) mbar_wait(&sm.empty[stg], ((q >> 1) - 1) & 1);
        size_t hoff = lch * 16;
        if (NHP > 1) {
            while (sm.seg[lhint + 1].k0 <= 2 * q) ++lhint;
            hoff += (size_t)((sm.seg[lhint].u & 0x7fffffff) % NHP) * 128;
        }
        const int* pb = sm.ptb[q & 3] + lr;
        const u32 kdst = smem_u32(sm.k[2 * stg]) + ldst, vdst = smem_u32(sm.v[2 * stg]) + ldst;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            u32 rows[4];
#pragma unroll
            for (int rr = 0; rr < 4; ++rr) rows[rr] = (u32)pb[64 * h + 16 * rr];
#pragma unroll
            for (int rr = 0; rr < 4; ++rr) {
                const size_t off = (size_t)rows[rr] * (NHP * 128) + hoff;
                cp_async16(kdst + 8192 * h + 2048 * rr, P.k_cache + off, rows[rr] != 0xffffffffu);
                cp_async16(vdst + 8192 * h + 2048 * rr, P.v_cache + off, rows[rr] != 0xffffffffu);
            }
        }
        cp_arrive_noinc(&sm.full[stg]);
    };
    if (wg == 0) {
        for (int q = 0; q < min(4, NP); ++q) stage_pair(q);
    } else {
        for (int q = 0; q < min(2, NP); ++q) issue(q);
    }

    // ---------------- consumers: warpgroup wg = KV head 2 hp + wg of each segment's unit
    if (wg == 1) pp_arrive_t(team, 1);   // warpgroup 0 goes first
    const int warp = t >> 5, lane = t & 31;
    const float ks = *P.k_scale, vs = *P.v_scale;
    const float f = ks * P.qscale;
    const int r0 = warp * 16 + (lane >> 2), r1 = r0 + 8;
    const int j0 = r0 / G, j1 = r1 / G;
    const int cq = (lane & 3) * 4, cc = (lane & 3) * 2;
    const int M = 8 * L;
    const u32 kd_lo0 = ((smem_u32(sm.k[0]) + wg * 64) & 0x3FFFF) >> 4 | (1u << 16);
    const u32 kk_hi = (1024u >> 4) | (1u << 30);
    const u32 kd_hi = (512u >> 4) | (2u << 30);
    const u64 qd = ((u64)kd_hi << 32) | ((smem_u32(sm.q[wg]) & 0x3FFFF) >> 4 | (1u << 16));
    u16* v16 = reinterpret_cast<u16*>(sm.vt[wg][0]);
    const u64 vtd = ((u64)kd_hi << 32) | ((smem_u32(sm.vt[wg][0]) & 0x3FFFF) >> 4 | (1u << 16));
    const int lm = lane >> 3, lrr = lane & 7;
    const int vrow = 8 * lm + lrr;
    // per-thread parts of the V transpose addresses, kept in registers (opaque: not rematerialized from tid)
    u32 vt_src_t, vt_dst_t, selA;
    asm volatile("mov.b32 %0, %1;\n" : "=r"(vt_src_t) : "r"(vrow * 128 + (((4 * wg + warp) ^ (vrow & 7)) << 4)));
    const int vtdim = 16 * warp + 2 * lrr + ((lm & 1) ? (lrr < 4) : (lrr >= 4));
    asm volatile("mov.b32 %0, %1;\n" : "=r"(vt_dst_t) : "r"(vtdim * 64 + (((lm >> 1) ^ ((vtdim >> 1) & 3)) << 4)));
    asm volatile("mov.b32 %0, %1;\n" : "=r"(selA) : "r"((lane >> 2) < 4 ? 0x6420u : 0x7531u));
    const u32 vt_src0 = smem_u32(sm.v[0]) + vt_src_t, vt_dst0 = smem_u32(sm.vt[wg][0]) + vt_dst_t;
    if (t < 64) *reinterpret_cast<uint4*>(sm.vt[wg][t >> 5] + 64 * 64 + (t & 31) * 16) = make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u);
    int gp = 0;   // stream pair being consumed
    for (int si = 0; si < nseg; ++si) {
        const int nt = sm.seg[si + 1].k0 - sm.seg[si].k0;   // (even)
        const int u = sm.seg[si].u & 0x7fffffff;
        const bool ends_unit = sm.seg[si].u < 0;
        const int start = sm.seg[si].start, end = sm.seg[si].end;
        const int seq = unit_seq(P, u), lo = unit_lo(P, seq);
        const int b = u / NHP, hp = u % NHP;
        const int kvh = hp * 2 + wg;
        // ---- queries (RMS norm, RoPE, FP8) as FP8 wgmma A fragments: k32 step ksx, a0: row r0,
        // k = 4*(lane%4)+0..3; a1: row r1; a2: row r0, k+16; a3: row r1, k+16
        {
            u32 qa[2][4];
            float qv[2][16];   // [row][k32 step*8 + half*4 + e]
#pragma unroll
            for (int rr = 0; rr < 2; ++rr) {
                const int r = rr ? r1 : r0;
                const u16* src = P.qkv + (size_t)(b * L + r / G) * QKVW + (size_t)(kvh * G + r % G) * D;
#pragma unroll
                for (int ksx = 0; ksx < 2; ++ksx)
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        uint2 raw = *reinterpret_cast<const uint2*>(src + ksx * 32 + h * 16 + cq);
                        qv[rr][ksx * 8 + h * 4 + 0] = bf16_to_f(raw.x & 0xffff);
                        qv[rr][ksx * 8 + h * 4 + 1] = bf16_to_f(raw.x >> 16);
                        qv[rr][ksx * 8 + h * 4 + 2] = bf16_to_f(raw.y & 0xffff);
                        qv[rr][ksx * 8 + h * 4 + 3] = bf16_to_f(raw.y >> 16);
                    }
            }
#pragma unroll
            for (int rr = 0; rr < 2; ++rr) {
                float ss = 0.f;
#pragma unroll
                for (int e = 0; e < 16; ++e) ss += qv[rr][e] * qv[rr][e];
                ss += __shfl_xor_sync(0xffffffff, ss, 1);
                ss += __shfl_xor_sync(0xffffffff, ss, 2);
                const float rs = rsqrtf(ss / D + 1e-5f);
                const float pos = (float)(seq + (rr ? j1 : j0));
#pragma unroll
                for (int ksx = 0; ksx < 2; ++ksx)
#pragma unroll
                    for (int h = 0; h < 2; ++h)
#pragma unroll
                        for (int e = 0; e < 4; e += 2) {
                            float x0 = qv[rr][ksx * 8 + h * 4 + e] * rs, x1 = qv[rr][ksx * 8 + h * 4 + e + 1] * rs;
                            if (P.has_rope) {
                                const int dim = ksx * 32 + h * 16 + cq + e;
                                float cs, sn; cos_sin(pos * P.inv_freq[dim >> 1], cs, sn);
                                const float y0 = x0 * cs - x1 * sn, y1 = x0 * sn + x1 * cs;
                                x0 = y0; x1 = y1;
                            }
                            qv[rr][ksx * 8 + h * 4 + e] = x0; qv[rr][ksx * 8 + h * 4 + e + 1] = x1;
                        }
            }
#pragma unroll
            for (int ksx = 0; ksx < 2; ++ksx)
#pragma unroll
                for (int h = 0; h < 2; ++h)
#pragma unroll
                    for (int rr = 0; rr < 2; ++rr) {
                        const float* v = &qv[rr][ksx * 8 + h * 4];
                        qa[ksx][h * 2 + rr] = (u32)f2e4m3x2(v[0], v[1]) | ((u32)f2e4m3x2(v[2], v[3]) << 16);
                    }
            // to shared memory (the QK GEMMs' A operand; the previous segment's GEMMs are complete)
#pragma unroll
            for (int ksx = 0; ksx < 2; ++ksx)
#pragma unroll
                for (int h = 0; h < 2; ++h)
#pragma unroll
                    for (int rr = 0; rr < 2; ++rr) {
                        const int kb = ksx * 32 + h * 16 + cq;
                        asm volatile("st.shared.b32 [%0], %1;\n" :: "r"(smem_u32(sm.q[wg]) + ksw_off(rr ? r1 : r0, kb >> 4) + (kb & 15)), "r"(qa[ksx][h * 2 + rr]) : "memory");
                    }
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        }
        float o[36];   // O and (columns 64..71) the cached tiles' row sums
#pragma unroll
        for (int i = 0; i < 36; ++i) o[i] = 0.f;
        Soft st; st.m[0] = st.m[1] = -INFINITY; st.l[0] = st.l[1] = 0.f;

        // ---- the block's new tokens (the segment that ends the unit): built, stored to the cache, attended
        if (ends_unit) {
            unsigned char* vn16 = reinterpret_cast<unsigned char*>(v16);   // 16 rows f16 swizzled (2 KB)
            unsigned char* kn = vn16 + 2048;                                 // 16 rows K-major SW64 (1 KB)
            // thread t < 8 L: token i = t / 8, dims (t % 8) * 8 .. + 7
            if (t < 8 * L) {
                const int i = t >> 3, d0 = (t & 7) * 8;
                const u16* src = P.qkv + (size_t)(b * L + i) * QKVW + (size_t)(P.HQ + kvh) * D;
                float kx[8], vx[8];
                const uint4 kr = *reinterpret_cast<const uint4*>(src + d0);
                const uint4 vr = *reinterpret_cast<const uint4*>(src + P.HKV * D + d0);
                const u32 kw[4] = {kr.x, kr.y, kr.z, kr.w}, vw[4] = {vr.x, vr.y, vr.z, vr.w};
                float ss = 0.f;
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    kx[2 * e] = bf16_to_f(kw[e] & 0xffff); kx[2 * e + 1] = bf16_to_f(kw[e] >> 16);
                    vx[2 * e] = bf16_to_f(vw[e] & 0xffff); vx[2 * e + 1] = bf16_to_f(vw[e] >> 16);
                    ss += kx[2 * e] * kx[2 * e] + kx[2 * e + 1] * kx[2 * e + 1];
                }
                ss += __shfl_xor_sync(0xffffffff, ss, 1);
                ss += __shfl_xor_sync(0xffffffff, ss, 2);
                ss += __shfl_xor_sync(0xffffffff, ss, 4);
                const float rs = rsqrtf(ss / D + 1e-5f);
                const float pos = (float)(seq + i);
#pragma unroll
                for (int e = 0; e < 8; e += 2) {
                    float x0 = kx[e] * rs, x1 = kx[e + 1] * rs;
                    if (P.has_rope) {
                        float cs, sn; cos_sin(pos * P.inv_freq[(d0 + e) >> 1], cs, sn);
                        const float y0 = x0 * cs - x1 * sn, y1 = x0 * sn + x1 * cs; x0 = y0; x1 = y1;
                    }
                    kx[e] = x0 / ks; kx[e + 1] = x1 / ks;
                }
                u32 k8[2], v8[2];
                k8[0] = (u32)f2e4m3x2(kx[0], kx[1]) | ((u32)f2e4m3x2(kx[2], kx[3]) << 16);
                k8[1] = (u32)f2e4m3x2(kx[4], kx[5]) | ((u32)f2e4m3x2(kx[6], kx[7]) << 16);
                v8[0] = (u32)f2e4m3x2(vx[0] / vs, vx[1] / vs) | ((u32)f2e4m3x2(vx[2] / vs, vx[3] / vs) << 16);
                v8[1] = (u32)f2e4m3x2(vx[4] / vs, vx[5] / vs) | ((u32)f2e4m3x2(vx[6] / vs, vx[7] / vs) << 16);
                const long long row = P.cache_loc[b * L + i];
                *reinterpret_cast<uint2*>(P.k_cache + row * (P.HKV * D) + kvh * D + d0) = make_uint2(k8[0], k8[1]);
                *reinterpret_cast<uint2*>(P.v_cache + row * (P.HKV * D) + kvh * D + d0) = make_uint2(v8[0], v8[1]);
                *reinterpret_cast<uint2*>(kn + ksw_off(i, d0 >> 4) + (d0 & 8)) = make_uint2(k8[0], k8[1]);
                uint4 vh;
                vh.x = e4m3x2_to_f16x2(v8[0] & 0xffff); vh.y = e4m3x2_to_f16x2(v8[0] >> 16);
                vh.z = e4m3x2_to_f16x2(v8[1] & 0xffff); vh.w = e4m3x2_to_f16x2(v8[1] >> 16);
                *reinterpret_cast<uint4*>(vn16 + v16_off(i, d0 >> 3)) = vh;
            }
            // zero rows L..15 of kn / vn16
            for (int idx = t; idx < (16 - L) * 8; idx += 128) {
                const int i = L + idx / 8, d0 = (idx % 8) * 8;
                *reinterpret_cast<uint2*>(kn + ksw_off(i, d0 >> 4) + (d0 & 8)) = make_uint2(0, 0);
                *reinterpret_cast<uint4*>(vn16 + v16_off(i, d0 >> 3)) = make_uint4(0, 0, 0, 0);
            }
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
            wg_bar(1 + 2 * team + wg);
            float s16[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) s16[i] = 0.f;
            const u32 kb = smem_u32(kn);
            wgmma_fence();
            wgmma_qk16_ss(s16, qd, make_desc_sw64(kb), 0);
            wgmma_qk16_ss(s16, qd + 2, make_desc_sw64(kb + 32), 1);
            wgmma_commit();
            wgmma_wait<0>();
            // token i (column) visible to row iff i <= j(row) (i < L follows)
            float s[32];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int col = 8 * j + cc;
                if (j < 2) {
                    s[j * 4 + 0] = (col <= j0) ? s16[j * 4 + 0] : -INFINITY;
                    s[j * 4 + 1] = (col + 1 <= j0) ? s16[j * 4 + 1] : -INFINITY;
                    s[j * 4 + 2] = (col <= j1) ? s16[j * 4 + 2] : -INFINITY;
                    s[j * 4 + 3] = (col + 1 <= j1) ? s16[j * 4 + 3] : -INFINITY;
                } else {
                    s[j * 4 + 0] = s[j * 4 + 1] = s[j * 4 + 2] = s[j * 4 + 3] = -INFINITY;
                }
            }
            u32 pa[4][4];
            softmax_tile(s, st, o, f, pa);
            wgmma_fence();
            wgmma_pv(o, pa[0], make_desc_sw128(smem_u32(vn16)));
            wgmma_commit();
            wgmma_wait<0>();
            wg_bar(1 + 2 * team + wg);   // the new tokens' buffer is the loop's converted-V buffer
            // the new tokens' partial row sums ride in the (duplicate) row-sum columns o[33] / o[35]
            o[33] += st.l[0]; o[35] += st.l[1];
        }

        // ---- cached tiles in pairs (ping-pong of the two warpgroups over the tensor core, as wide_bal)
        if (nt > 0) {
            u32 pa[4][4];
#define VCONV(STG, VB)                                                                                              \
            {                                                                                                       \
                const u32 src = vt_src0 + (STG) * (2 * KH), dst = vt_dst0 + (VB), selB = selA ^ 0x1111u;           \
                u32 x0, x1, x2, x3, x4, x5, x6, x7;                                                                 \
                ldsm_x4_t(x0, x1, x2, x3, src);                                                                     \
                ldsm_x4_t(x4, x5, x6, x7, src + 32 * 128);                                                          \
                stsm_x4(dst, prmt(x0, x1, selA), prmt(x0, x1, selB), prmt(x2, x3, selA), prmt(x2, x3, selB));       \
                stsm_x4(dst ^ 32, prmt(x4, x5, selA), prmt(x4, x5, selB), prmt(x6, x7, selA), prmt(x6, x7, selB));  \
            }
#define TILE_MASK(S, TBASE)                                                                                            \
            {                                                                                                       \
                const int w0 = seq + j0 - P.window + 1, w1 = seq + j1 - P.window + 1;                               \
                _Pragma("unroll")                                                                                   \
                for (int j = 0; j < 8; ++j)                                                                         \
                    _Pragma("unroll")                                                                               \
                    for (int e = 0; e < 2; ++e) {                                                                   \
                        const int tok = (TBASE) + 8 * j + cc + e;                                          \
                        bool ok0 = tok < end, ok1 = tok < end;                                                      \
                        if (P.window > 0) { ok0 = ok0 && tok >= w0; ok1 = ok1 && tok >= w1; }                       \
                        if (!ok0) S[j * 4 + e] = -INFINITY;                                                         \
                        if (!ok1) S[j * 4 + 2 + e] = -INFINITY;                                                     \
                    }                                                                                               \
            }
            const int npair = nt >> 1;
            for (int ip = 0; ip < npair; ++ip, ++gp) {
                const int sl = gp & 1;
                if (ip == 0) {
                    mbar_wait(&sm.full[sl], (gp >> 1) & 1);
                    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
                    pp_sync_t(team, wg);
                }
                float sa[32], sb[32];
                const u64 kdA = ((u64)kk_hi << 32) | (kd_lo0 + sl * ((4 * KH) >> 4));
                const u64 kdB = kdA + ((2 * KH) >> 4);
                wgmma_fence();
                wgmma_qk_ss0(sa, qd, kdA);
                wgmma_qk_ss(sa, qd + 2, kdA + 2, 1);
                wgmma_qk_ss0(sb, qd, kdB);
                wgmma_qk_ss(sb, qd + 2, kdB + 2, 1);
                wgmma_commit();
                wgmma_wait<0>();
                pp_arrive_t(team, wg);
                const int tbA = start + 2 * ip * BN, tbB = tbA + BN;
                if (tbA + BN > end || (P.window > 0 && tbA < lo + L)) TILE_MASK(sa, tbA)
                if (tbB + BN > end || (P.window > 0 && tbB < lo + L)) TILE_MASK(sb, tbB)
                // V^T of both tiles (its load latency hidden by the row maxima), then the slot is free (K read by
                // the QK GEMMs, V converted)
                float mx0, mx1;
                VCONV(2 * sl, 0)
                rowmax8x2(sa, sb, mx0, mx1);
                VCONV(2 * sl + 1, VTB)
                mbar_arrive(&sm.empty[sl]);
                if (wg == 0) { if (gp + 4 < NP) stage_pair(gp + 4); }
                else if (gp + 2 < NP) issue(gp + 2);
                softexp8x2v(sa, sb, st, o, f, pa, mx0, mx1);
                asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
                if (NOPP) wg_bar(1 + 2 * team + wg);   // (else the ping-pong barrier, which all of this warpgroup's warps wait on, orders V^T)
                pp_sync_t(team, wg);
                wgmma_fence();
                wgmma_pv72(o, pa[0], vtd);
                wgmma_pv72(o, pa[1], vtd + 2);
                wgmma_pv72(o, pa[2], vtd + (VTB >> 4));
                wgmma_pv72(o, pa[3], vtd + (VTB >> 4) + 2);
                wgmma_commit();
                if (ip + 1 < npair) {
                    mbar_wait(&sm.full[sl ^ 1], ((gp + 1) >> 1) & 1);
                    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
                }
                wgmma_wait<0>();
            }
#undef VCONV
#undef TILE_MASK
            pp_arrive_t(team, wg);
        }

        // ---- partial of this segment: normalized output and log2-sum-exp for rows r0, r1 (slot u + c)
        float l0 = o[33] - o[32], l1 = o[35] - o[34];
        l0 += __shfl_xor_sync(0xffffffff, l0, 1);
        l0 += __shfl_xor_sync(0xffffffff, l0, 2);
        l1 += __shfl_xor_sync(0xffffffff, l1, 1);
        l1 += __shfl_xor_sync(0xffffffff, l1, 2);
        l0 += o[32]; l1 += o[34];
        const float inv0 = (l0 > 0.f) ? vs / l0 : 0.f, inv1 = (l1 > 0.f) ? vs / l1 : 0.f;
        const size_t slot = (size_t)(u + c) * 2 + wg;
        float* po0 = P.po + (slot * M + r0) * D;
        float* po1 = P.po + (slot * M + r1) * D;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            *reinterpret_cast<float2*>(po0 + 8 * j + cc) = make_float2(o[j * 4 + 0] * inv0, o[j * 4 + 1] * inv0);
            *reinterpret_cast<float2*>(po1 + 8 * j + cc) = make_float2(o[j * 4 + 2] * inv1, o[j * 4 + 3] * inv1);
        }
        if ((lane & 3) == 0) {
            P.plse[slot * M + r0] = st.m[0] + (__log2f(l0 > 0.f ? l0 : 1.f) - PSH);
            P.plse[slot * M + r1] = st.m[1] + (__log2f(l1 > 0.f ? l1 : 1.f) - PSH);
        }
    }
    // remaining loads (none are consumed: every issued tile belongs to this CTA's stream) - wait for them before exit
    cp_wait<0>();
    if (wg == 0) pp_sync_t(team, 0);
}
'''


# (dev/svf) page-64 verify-full path: wide_c2 on whole-page tiles by 2-D TMA (ATTN_A1_ADDENDUM_page64.md)
CUDA_WCP_SRC = r'''

// Verify attention for 8-token blocks. Work units are (request b, KV-head pair hp); unit u covers its attended
// cached tokens plus one slot for the block's new tokens, and the concatenation of all units is split evenly over
// the P CTAs, so a CTA may cover the end of one unit and the start of the next (segments). Each segment leaves a
// partial (normalized output and log2-sum-exp per query row) in slot u + c, merged by _merge_wide_kernel; the
// segment that reaches a unit's end also builds the block's new keys/values, stores them to the cache and
// attends to them (causally).
// Warps 0-3 / 4-7: consumer warpgroups for KV heads 2hp / 2hp + 1 with 64 query rows each (row r = block token
// r / 8, query head r % 8): QK^T on FP8 wgmma (queries in registers), P V on FP16 wgmma (P in registers, V
// converted to a swizzled FP16 tile). Warps 8-11: producer warpgroup gathering the 128-byte K/V rows of both heads
// with cp.async into an NST-stage ring (full/empty mbarriers). Two CTAs per SM: setmaxnreg moves registers from
// the producer (32) to the consumers (104).
#define INFINITY __int_as_float(0x7f800000)
typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;

#ifndef NST
#define NST 4            // ring stages
#endif
#ifndef MINB
#define MINB 2           // CTAs per SM
#endif
#ifndef CREG
#define CREG 104
#endif
#ifndef TP2
#define TP2 0            // cached tiles in pairs (128 columns per softmax; one CTA per SM, 224 consumer registers)
#endif
#ifndef PREG
#define PREG 32
#endif
#ifndef RTAU
#define RTAU 2.0f         // lazy rescale: a row may outgrow its running max by up to 2^RTAU
#endif
#ifndef PSH
#define PSH (8.f - RTAU) // P scale 2^PSH: P <= 2^(PSH + RTAU) = 256 (E4M3 P in [0, 256], as FA3's FP8 path)
#endif
#define BN 64            // tokens per tile
#define D 64

struct Params {
    const u16* qkv;          // bf16 [B, L, QKVW]
    const int* seq_lens;     // [B]
    const long long* cache_loc;  // [B*L]
    const int* page_table;   // [B, pt_stride]
    unsigned char* k_cache;  // fp8 rows of HKV*64
    unsigned char* v_cache;
    const float* k_scale;
    const float* v_scale;
    const float* inv_freq;   // [32]
    float* po;               // [slots, 2*M, 64]
    float* plse;             // [slots, 2*M]
    int pt_stride;
    float qscale;            // qk_scale * sm_scale * log2(e)
    int L, HQ, HKV, page, window, has_rope, P, U;
};

__device__ __forceinline__ u32 smem_u32(const void* p) {
    return (u32)__cvta_generic_to_shared(p);
}
__device__ __forceinline__ void cp_async16(u32 dst, const void* src, bool pred) {
    int sz = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(sz));
}
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N)); }
__device__ __forceinline__ void wg_bar(int id) { asm volatile("bar.sync %0, 128;\n" :: "r"(id)); }

__device__ __forceinline__ float bf16_to_f(u16 x) { return __uint_as_float(((u32)x) << 16); }
__device__ __forceinline__ u16 f2e4m3x2(float lo, float hi) {
    u16 r; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(r) : "f"(hi), "f"(lo)); return r;
}
__device__ __forceinline__ u32 e4m3x2_to_f16x2(u16 x) {
    u32 r; asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(r) : "h"(x)); return r;
}
__device__ __forceinline__ void e4m3x4_to_f16x4(u32 w, u32& lo, u32& hi) {
    asm("{\n.reg .b16 l, h;\nmov.b32 {l, h}, %2;\ncvt.rn.f16x2.e4m3x2 %0, l;\ncvt.rn.f16x2.e4m3x2 %1, h;\n}\n"
        : "=r"(lo), "=r"(hi) : "r"(w));
}
__device__ __forceinline__ u32 hadd2(u32 a, u32 b) { u32 r; asm("add.rn.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(b)); return r; }
__device__ __forceinline__ float h2f_lo(u32 x) {
    float r; asm("{\n.reg .b16 l, h;\nmov.b32 {l, h}, %1;\ncvt.f32.f16 %0, l;\n}\n" : "=f"(r) : "r"(x)); return r;
}
__device__ __forceinline__ float h2f_hi(u32 x) {
    float r; asm("{\n.reg .b16 l, h;\nmov.b32 {l, h}, %1;\ncvt.f32.f16 %0, h;\n}\n" : "=f"(r) : "r"(x)); return r;
}
__device__ __forceinline__ u32 f2_to_f16x2(float lo, float hi) {
    u32 r; asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo)); return r;
}
__device__ __forceinline__ float ex2(float x) { float r; asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x)); return r; }
#ifndef EMASK_WC
#define EMASK_WC 0x5252
#endif

// ---- exp2 -> E4M3 without MUFU (dev/expsearch; dev/expint/README.md). x' = s f - (m - PSH) from the caller's FFMA.
#ifndef EXPSEQ
#define EXPSEQ 0
#endif
__device__ __forceinline__ u32 e4m3_quad(u16 lo, u16 hi) {
    u32 r; asm("mov.b32 %0, {%1, %2};" : "=r"(r) : "h"(lo), "h"(hi)); return r;
}
// s16q (families "square form"): t = fma.rn.f32(x', 2^-139, 14746 * 2^-149) is an fp32 DENORMAL whose bits are
// k = RNE(1024 x' + 14746) (non-.ftz on purpose); L = sat_u16 pack (k0, k1) (x' < -14.4, -inf -> 0) = f16 bits of
// 2^n (1 + f); L' = 0.5 (1 + f), C = 2^n (1 + 20/1024); r = L L' + C ~ 2^x' (f16x2); cvt.rn.satfinite.e4m3x2.f16x2.
__device__ __forceinline__ u16 exp2_e4m3x2_s16q(float x0, float x1) {
    u32 t0, t1, L, Lh, C, r; u16 o;
    asm("fma.rn.f32 %0, %1, 0f00000400, 0f0000399A;" : "=r"(t0) : "f"(x0));
    asm("fma.rn.f32 %0, %1, 0f00000400, 0f0000399A;" : "=r"(t1) : "f"(x1));
    asm("cvt.pack.sat.u16.s32 %0, %1, %2;" : "=r"(L) : "r"(t1), "r"(t0));
    asm("lop3.b32 %0, %1, 0x03FF03FF, 0x38003800, 0xEA;" : "=r"(Lh) : "r"(L));
    asm("lop3.b32 %0, %1, 0x7C007C00, 0x00140014, 0xEA;" : "=r"(C) : "r"(L));
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(L), "r"(Lh), "r"(C));
    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(o) : "r"(r));
    return o;
}
// s16m2 (families, multiplicative degree 2): m = 1 + f; q = (A m + B1) m + C ~ 2^f / (1 + f); r = L q.
__device__ __forceinline__ u16 exp2_e4m3x2_s16m2(float x0, float x1) {
    u32 t0, t1, L, mm, q, r; u16 o;
    asm("fma.rn.f32 %0, %1, 0f00000400, 0f00003C02;" : "=r"(t0) : "f"(x0));
    asm("fma.rn.f32 %0, %1, 0f00000400, 0f00003C02;" : "=r"(t1) : "f"(x1));
    asm("cvt.pack.sat.u16.s32 %0, %1, %2;" : "=r"(L) : "r"(t1), "r"(t0));
    asm("lop3.b32 %0, %1, 0x03FF03FF, 0x3C003C00, 0xEA;" : "=r"(mm) : "r"(L));
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(q) : "r"(mm), "r"(0x337D337Du), "r"(0xB987B987u));
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(q) : "r"(q), "r"(mm), "r"(0x3DCD3DCDu));
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(L), "r"(q));
    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(o) : "r"(r));
    return o;
}
// g14 (search "g-schr-sat-M14+EJ-HFMA2(v,M14,EJ)", non-folded): u = sat(x'/32 + 0.450077772); y = u 32768 + 1.5 2^23
// (low 16 bits = f16 bits of 2^n (1 + f)); v = PRMT(y0, y1); w = v (0.5 (1 + f)) + 2^n (1 + 17/1024); cvt.
__device__ __forceinline__ u16 exp2_e4m3x2_g14(float x0, float x1) {
    u32 y0, y1, v, M14, EJ, w; float u0, u1; u16 o;
    asm("fma.rn.sat.f32 %0, %1, 0f3D000000, 0f3EE67098;" : "=f"(u0) : "f"(x0));
    asm("fma.rn.sat.f32 %0, %1, 0f3D000000, 0f3EE67098;" : "=f"(u1) : "f"(x1));
    asm("fma.rn.f32 %0, %1, 0f47000000, 0f4B400000;" : "=r"(y0) : "f"(u0));
    asm("fma.rn.f32 %0, %1, 0f47000000, 0f4B400000;" : "=r"(y1) : "f"(u1));
    asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(v) : "r"(y0), "r"(y1));
    asm("lop3.b32 %0, %1, 0x03FF03FF, 0x38003800, 0xEA;" : "=r"(M14) : "r"(v));
    asm("lop3.b32 %0, %1, 0x7C007C00, 0x00110011, 0xEA;" : "=r"(EJ) : "r"(v));
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(w) : "r"(v), "r"(M14), "r"(EJ));
    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(o) : "r"(w));
    return o;
}
#if EXPSEQ == 1
#define EXP2_E4M3X2 exp2_e4m3x2_s16m2
#elif EXPSEQ == 2
#define EXP2_E4M3X2 exp2_e4m3x2_g14
#else
#define EXP2_E4M3X2 exp2_e4m3x2_s16q
#endif
#ifdef PDUMP
// debug build: every P register (x' of its 4 elements, the 4 E4M3 codes, emulated or not) to global memory
__device__ float4* g_dx;
__device__ uint2* g_dp;
__device__ unsigned int* g_dcnt;
__device__ unsigned int g_dmax;
__device__ unsigned int g_dstride;
#endif
// one P register: E4M3 of 2^x' for x' = s f - mu of 4 scores of one row (byte i = element i)
__device__ __forceinline__ u32 pexp4(const bool emu, float s0, float s1, float s2, float s3, float f, float mu) {
    const float x0 = fmaf(s0, f, -mu), x1 = fmaf(s1, f, -mu), x2 = fmaf(s2, f, -mu), x3 = fmaf(s3, f, -mu);
    u32 r;
    if (emu) r = e4m3_quad(EXP2_E4M3X2(x0, x1), EXP2_E4M3X2(x2, x3));
    else r = (u32)f2e4m3x2(ex2(x0), ex2(x1)) | ((u32)f2e4m3x2(ex2(x2), ex2(x3)) << 16);
#ifdef PDUMP
    if (g_dx) {
        const unsigned int i = atomicAdd(g_dcnt, 1u);
        if (i % g_dstride == 0 && i / g_dstride < g_dmax) {
            g_dx[i / g_dstride] = make_float4(x0, x1, x2, x3); g_dp[i / g_dstride] = make_uint2(r, emu ? 1u : 0u);
        }
    }
#endif
    return r;
}
__device__ __forceinline__ float fast_cos(float x) { float r; asm("cos.approx.f32 %0, %1;\n" : "=f"(r) : "f"(x)); return r; }
__device__ __forceinline__ float fast_sin(float x) { float r; asm("sin.approx.f32 %0, %1;\n" : "=f"(r) : "f"(x)); return r; }
__device__ __forceinline__ void cos_sin(float ang, float& c, float& s) {
    float k = rintf(ang * 0.15915494309189535f);
    float r = fmaf(k, -6.28125f, ang);
    r = fmaf(k, -0.0019353071693331003f, r);
    r = fmaf(k, -1.0253131677018246e-11f, r);
    c = fast_cos(r); s = fast_sin(r);
}

// wgmma descriptors
__device__ __forceinline__ u64 desc_encode(u32 x) { return (u64)((x & 0x3FFFF) >> 4); }
// MN-major 128B swizzle: rows of 128 B, 8-row atoms of 1024 B (SBO), LBO unused for a single atom.
__device__ __forceinline__ u64 make_desc_sw128(u32 addr) {
    return desc_encode(addr) | (desc_encode(16) << 16) | (desc_encode(1024) << 32) | (1ull << 62);
}

__device__ __forceinline__ void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void wgmma_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory"); }

// S[64 x 64] (+)= A[64 x 32] (e4m3, registers) * B[64 tokens x 32] (e4m3, smem K-major)
__device__ __forceinline__ void wgmma_qk(float (&d)[32], const u32 (&a)[4], u64 desc, int scale_d) {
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
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
}
// S16[64 x 16] = A[64 x 32] (e4m3, registers) * B[16 tokens x 32]
__device__ __forceinline__ void wgmma_qk16(float (&d)[8], const u32 (&a)[4], u64 desc, int scale_d) {
    asm volatile(
    "{\n.reg .pred p;\nsetp.ne.b32 p, %13, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 "
    "{%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, p, 1, 1;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
}
// S[64 x 64] (+)= Q[64 x 32] (e4m3, smem K-major 64B swizzle) * B[64 tokens x 32] (e4m3, smem K-major)
__device__ __forceinline__ void wgmma_qk_ss(float (&d)[32], u64 adesc, u64 bdesc, int scale_d) {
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
    : "l"(adesc), "l"(bdesc), "r"(scale_d));
}
// the same with D = A * B (scale-d 0): write-only accumulators, so nothing has to define them before
__device__ __forceinline__ void wgmma_qk_ss0(float (&d)[32], u64 adesc, u64 bdesc) {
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
__device__ __forceinline__ void wgmma_qk16_ss(float (&d)[8], u64 adesc, u64 bdesc, int scale_d) {
    asm volatile(
    "{\n.reg .pred p;\nsetp.ne.b32 p, %10, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 "
    "{%0, %1, %2, %3, %4, %5, %6, %7}, %8, %9, p, 1, 1;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
    : "l"(adesc), "l"(bdesc), "r"(scale_d));
}
// O[64 x 64] += P[64 x 16] (f16, registers) * V[16 tokens x 64] (f16, smem MN-major SW128)
__device__ __forceinline__ void wgmma_pv(float (&d)[36], const u32 (&a)[4], u64 desc) {
    asm volatile(
    "{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
    "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
    "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
    "{%32, %33, %34, %35}, %36, p, 1, 1, 1;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
      "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
      "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
      "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}

// O[64 x 72] += P[64 x 32] (e4m3, registers) * V^T[72 x 32] (e4m3, smem K-major 64B swizzle); rows 64..71 of
// V^T are ones, so accumulator columns 64..71 (d[32..35]) carry the row sums of the E4M3 P.
__device__ __forceinline__ void wgmma_pv72(float (&d)[36], const u32 (&a)[4], u64 desc) {
    asm volatile(
    "{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 "
    "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
    "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35}, "
    "{%36, %37, %38, %39}, %40, p, 1, 1;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
      "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
      "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
      "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
      "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}

// K tiles: K-major with the 64-byte swizzle (each token's 64 B contiguous, 16-byte chunks permuted by
// (row / 2) % 4), 4 KB per head; head 1's rows are token-pair swapped (row = tok ^ 1) so that a producer
// instruction's 8-lane phase (one token, 8 chunks over both heads) hits distinct banks (cp.async fills are slow
// when a 128-byte source row is scattered in 16-byte pieces). Columns of head 1's scores are then tokens col ^ 1,
// and its converted V rows are swapped the same way. V raw rows: [tok][64] per head, heads VH apart.
#define KH 4096
#ifndef NEWW
#define NEWW 1           // split weight of a unit's new-token slot (positions)
#endif
#define VH (BN * 64 + 64)
#define VTB (72 * 64)    // V^T buffer: 64 dim rows + 8 rows of ones (E4M3 1.0)
__device__ __forceinline__ u32 ksw_off(int r, int chunk) { return r * 64 + ((chunk ^ ((r >> 1) & 3)) << 4); }
// K-major 64B swizzle: 8-row groups of 512 B (SBO); LBO unused
__device__ __forceinline__ u64 make_desc_sw64(u32 addr) {
    return desc_encode(addr) | (desc_encode(16) << 16) | (desc_encode(512) << 32) | (2ull << 62);
}
__device__ __forceinline__ u32 v16_off(int tok, int chunk) { return tok * 128 + ((chunk ^ (tok & 7)) << 4); }

// One warpgroup's online softmax state for its 64 rows: each thread owns rows (warp*16 + lane/4) and +8.
struct Soft { float m[2]; float l[2]; };

__device__ __forceinline__ void softmax_tile(float (&s)[32], Soft& st, float (&o)[36], float f, u32 (&pa)[4][4]) {
    // s: accumulator layout, s[j*4 + 0..1] row0 cols 8j+2c+{0,1}; s[j*4+2..3] row1.
    float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        mx0 = fmaxf(mx0, fmaxf(s[j * 4 + 0], s[j * 4 + 1]));
        mx1 = fmaxf(mx1, fmaxf(s[j * 4 + 2], s[j * 4 + 3]));
    }
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 1));
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 2));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 1));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 2));
    float mn0 = fmaxf(st.m[0], mx0 * f), mn1 = fmaxf(st.m[1], mx1 * f);
    float mu0 = (mn0 == -INFINITY) ? 0.f : mn0, mu1 = (mn1 == -INFINITY) ? 0.f : mn1;
    float a0 = ex2(st.m[0] - mu0), a1 = ex2(st.m[1] - mu1);
    st.m[0] = mn0; st.m[1] = mn1;
    mu0 -= PSH; mu1 -= PSH;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        float p0 = ex2(fmaf(s[j * 4 + 0], f, -mu0));
        float p1 = ex2(fmaf(s[j * 4 + 1], f, -mu0));
        float p2 = ex2(fmaf(s[j * 4 + 2], f, -mu1));
        float p3 = ex2(fmaf(s[j * 4 + 3], f, -mu1));
        // A fragment for k16 chunk kk = j/2: j even -> regs 0 (row0), 1 (row1); j odd -> regs 2, 3.
        pa[j >> 1][(j & 1) * 2 + 0] = f2_to_f16x2(p0, p1);
        pa[j >> 1][(j & 1) * 2 + 1] = f2_to_f16x2(p2, p3);
    }
    // row sums of the f16 probabilities (the values P V uses)
    u32 h0 = hadd2(hadd2(hadd2(pa[0][0], pa[0][2]), hadd2(pa[1][0], pa[1][2])), hadd2(hadd2(pa[2][0], pa[2][2]), hadd2(pa[3][0], pa[3][2])));
    u32 h1 = hadd2(hadd2(hadd2(pa[0][1], pa[0][3]), hadd2(pa[1][1], pa[1][3])), hadd2(hadd2(pa[2][1], pa[2][3]), hadd2(pa[3][1], pa[3][3])));
    st.l[0] = st.l[0] * a0 + (h2f_lo(h0) + h2f_hi(h0));
    st.l[1] = st.l[1] * a1 + (h2f_lo(h1) + h2f_hi(h1));
    if (!__all_sync(0xffffffff, (a0 == 1.f) & (a1 == 1.f))) {
#pragma unroll
        for (int j = 0; j < 9; ++j) {
            o[j * 4 + 0] *= a0; o[j * 4 + 1] *= a0;
            o[j * 4 + 2] *= a1; o[j * 4 + 3] *= a1;
        }
    }
}

// The same with E4M3 P (A fragments of the two k32 steps of P V): register r of step k holds row r0 (r even) or
// r1 (r odd), score columns 32 k + 16 (r / 2) + {2q, 2q + 1, 8 + 2q, 9 + 2q} (q = lane % 4): positions 4q .. 4q + 3
// of V^T as built by the transpose.
__device__ __forceinline__ u32 h2_to_e4m3x4(u32 a, u32 b) {
    unsigned short x, y;
    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(x) : "r"(a));
    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(y) : "r"(b));
    return (u32)x | ((u32)y << 16);
}
// Exact online softmax of a cached tile with E4M3 P against the running max (P in [0, 2^PSH]); the row sums come
// out of P V (the ones rows of V^T), so only the max is reduced here. O (with its row-sum columns) and the new
// tokens' partial sums st.l are rescaled when some row's max grew.
__device__ __forceinline__ void softmax_tile8(float (&s)[32], Soft& st, float (&o)[36], float f, u32 (&p8)[2][4]) {
    float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        mx0 = fmaxf(mx0, fmaxf(s[j * 4 + 0], s[j * 4 + 1]));
        mx1 = fmaxf(mx1, fmaxf(s[j * 4 + 2], s[j * 4 + 3]));
    }
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 1));
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 2));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 1));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 2));
    const float mn0 = fmaxf(st.m[0], mx0 * f), mn1 = fmaxf(st.m[1], mx1 * f);
    float mu0 = (mn0 == -INFINITY) ? 0.f : mn0, mu1 = (mn1 == -INFINITY) ? 0.f : mn1;
    const float a0 = ex2(st.m[0] - mu0), a1 = ex2(st.m[1] - mu1);
    st.m[0] = mn0; st.m[1] = mn1;
    if (!__all_sync(0xffffffff, (a0 == 1.f) & (a1 == 1.f))) {
#pragma unroll
        for (int j = 0; j < 9; ++j) {
            o[j * 4 + 0] *= a0; o[j * 4 + 1] *= a0;
            o[j * 4 + 2] *= a1; o[j * 4 + 3] *= a1;
        }
        st.l[0] *= a0; st.l[1] *= a1;
    }
    mu0 -= PSH; mu1 -= PSH;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        s[j * 4 + 0] = ex2(fmaf(s[j * 4 + 0], f, -mu0));
        s[j * 4 + 1] = ex2(fmaf(s[j * 4 + 1], f, -mu0));
        s[j * 4 + 2] = ex2(fmaf(s[j * 4 + 2], f, -mu1));
        s[j * 4 + 3] = ex2(fmaf(s[j * 4 + 3], f, -mu1));
    }
    // register r of k32 step k: row r0 (r even) / r1 (r odd), score column blocks j = 4k + 2 (r / 2) and j + 1
#pragma unroll
    for (int k = 0; k < 2; ++k)
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int j = 4 * k + 2 * (r >> 1), e = (r & 1) * 2;
            p8[k][r] = (u32)f2e4m3x2(s[j * 4 + e], s[j * 4 + e + 1]) | ((u32)f2e4m3x2(s[(j + 1) * 4 + e], s[(j + 1) * 4 + e + 1]) << 16);
        }
}
// The same over a pair of 64-token tiles (sa: columns 0..63, sb: 64..127): one max and one rescale per 128
// columns; p8[k] for k32 steps 0, 1 come from sa, 2, 3 from sb.
__device__ __forceinline__ void softmax_tile8x2(float (&sa)[32], float (&sb)[32], Soft& st, float (&o)[36], float f, u32 (&p8)[4][4]) {
    float mx0 = fmaxf(sa[0], sa[1]), mx1 = fmaxf(sa[2], sa[3]);
    mx0 = fmaxf(mx0, fmaxf(sb[0], sb[1])); mx1 = fmaxf(mx1, fmaxf(sb[2], sb[3]));
#pragma unroll
    for (int j = 1; j < 8; ++j) {
        mx0 = fmaxf(mx0, fmaxf(fmaxf(sa[j * 4 + 0], sa[j * 4 + 1]), fmaxf(sb[j * 4 + 0], sb[j * 4 + 1])));
        mx1 = fmaxf(mx1, fmaxf(fmaxf(sa[j * 4 + 2], sa[j * 4 + 3]), fmaxf(sb[j * 4 + 2], sb[j * 4 + 3])));
    }
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 1));
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 2));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 1));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 2));
    const float mn0 = fmaxf(st.m[0], mx0 * f), mn1 = fmaxf(st.m[1], mx1 * f);
    float mu0 = (mn0 == -INFINITY) ? 0.f : mn0, mu1 = (mn1 == -INFINITY) ? 0.f : mn1;
    const float a0 = ex2(st.m[0] - mu0), a1 = ex2(st.m[1] - mu1);
    st.m[0] = mn0; st.m[1] = mn1;
    if (!__all_sync(0xffffffff, (a0 == 1.f) & (a1 == 1.f))) {
#pragma unroll
        for (int j = 0; j < 9; ++j) {
            o[j * 4 + 0] *= a0; o[j * 4 + 1] *= a0;
            o[j * 4 + 2] *= a1; o[j * 4 + 3] *= a1;
        }
        
    }
    mu0 -= PSH; mu1 -= PSH;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        sa[j * 4 + 0] = ex2(fmaf(sa[j * 4 + 0], f, -mu0));
        sa[j * 4 + 1] = ex2(fmaf(sa[j * 4 + 1], f, -mu0));
        sa[j * 4 + 2] = ex2(fmaf(sa[j * 4 + 2], f, -mu1));
        sa[j * 4 + 3] = ex2(fmaf(sa[j * 4 + 3], f, -mu1));
        sb[j * 4 + 0] = ex2(fmaf(sb[j * 4 + 0], f, -mu0));
        sb[j * 4 + 1] = ex2(fmaf(sb[j * 4 + 1], f, -mu0));
        sb[j * 4 + 2] = ex2(fmaf(sb[j * 4 + 2], f, -mu1));
        sb[j * 4 + 3] = ex2(fmaf(sb[j * 4 + 3], f, -mu1));
    }
#pragma unroll
    for (int k = 0; k < 2; ++k)
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int j = 4 * k + 2 * (r >> 1), e = (r & 1) * 2;
            p8[k][r] = (u32)f2e4m3x2(sa[j * 4 + e], sa[j * 4 + e + 1]) | ((u32)f2e4m3x2(sa[(j + 1) * 4 + e], sa[(j + 1) * 4 + e + 1]) << 16);
            p8[2 + k][r] = (u32)f2e4m3x2(sb[j * 4 + e], sb[j * 4 + e + 1]) | ((u32)f2e4m3x2(sb[(j + 1) * 4 + e], sb[(j + 1) * 4 + e + 1]) << 16);
        }
}
// softmax_tile8x2 in two parts: the row maxima of the 128 columns (thread-local, then over the quad) ...
__device__ __forceinline__ void rowmax8x2(const float (&sa)[32], const float (&sb)[32], float& mx0, float& mx1) {
    mx0 = fmaxf(sa[0], sa[1]); mx1 = fmaxf(sa[2], sa[3]);
    mx0 = fmaxf(mx0, fmaxf(sb[0], sb[1])); mx1 = fmaxf(mx1, fmaxf(sb[2], sb[3]));
#pragma unroll
    for (int j = 1; j < 8; ++j) {
        mx0 = fmaxf(mx0, fmaxf(fmaxf(sa[j * 4 + 0], sa[j * 4 + 1]), fmaxf(sb[j * 4 + 0], sb[j * 4 + 1])));
        mx1 = fmaxf(mx1, fmaxf(fmaxf(sa[j * 4 + 2], sa[j * 4 + 3]), fmaxf(sb[j * 4 + 2], sb[j * 4 + 3])));
    }
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 1));
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 2));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 1));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 2));
}
// ... and the rescale / exponentials / E4M3 P
__device__ __forceinline__ void softexp8x2(float (&sa)[32], float (&sb)[32], Soft& st, float (&o)[36], float f, u32 (&p8)[4][4], float mx0, float mx1) {
    const float mn0 = fmaxf(st.m[0], mx0 * f), mn1 = fmaxf(st.m[1], mx1 * f);
    float mu0 = (mn0 == -INFINITY) ? 0.f : mn0, mu1 = (mn1 == -INFINITY) ? 0.f : mn1;
    const float a0 = ex2(st.m[0] - mu0), a1 = ex2(st.m[1] - mu1);
    st.m[0] = mn0; st.m[1] = mn1;
    if (!__all_sync(0xffffffff, (a0 == 1.f) & (a1 == 1.f))) {
#pragma unroll
        for (int j = 0; j < 9; ++j) {
            o[j * 4 + 0] *= a0; o[j * 4 + 1] *= a0;
            o[j * 4 + 2] *= a1; o[j * 4 + 3] *= a1;
        }
    }
    mu0 -= PSH; mu1 -= PSH;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        sa[j * 4 + 0] = ex2(fmaf(sa[j * 4 + 0], f, -mu0));
        sa[j * 4 + 1] = ex2(fmaf(sa[j * 4 + 1], f, -mu0));
        sa[j * 4 + 2] = ex2(fmaf(sa[j * 4 + 2], f, -mu1));
        sa[j * 4 + 3] = ex2(fmaf(sa[j * 4 + 3], f, -mu1));
        sb[j * 4 + 0] = ex2(fmaf(sb[j * 4 + 0], f, -mu0));
        sb[j * 4 + 1] = ex2(fmaf(sb[j * 4 + 1], f, -mu0));
        sb[j * 4 + 2] = ex2(fmaf(sb[j * 4 + 2], f, -mu1));
        sb[j * 4 + 3] = ex2(fmaf(sb[j * 4 + 3], f, -mu1));
    }
#pragma unroll
    for (int k = 0; k < 2; ++k)
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int j = 4 * k + 2 * (r >> 1), e = (r & 1) * 2;
            p8[k][r] = (u32)f2e4m3x2(sa[j * 4 + e], sa[j * 4 + e + 1]) | ((u32)f2e4m3x2(sa[(j + 1) * 4 + e], sa[(j + 1) * 4 + e + 1]) << 16);
            p8[2 + k][r] = (u32)f2e4m3x2(sb[j * 4 + e], sb[j * 4 + e + 1]) | ((u32)f2e4m3x2(sb[(j + 1) * 4 + e], sb[(j + 1) * 4 + e + 1]) << 16);
        }
}
__device__ __forceinline__ u32 prmt(u32 a, u32 b, u32 sel) {
    u32 d; asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(b), "r"(sel)); return d;
}
__device__ __forceinline__ void ldsm_x4_t(u32& r0, u32& r1, u32& r2, u32& r3, u32 addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr) : "memory");
}
__device__ __forceinline__ void stsm_x4(u32 addr, u32 r0, u32 r1, u32 r2, u32 r3) {
    asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};\n"
                 :: "r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}

#ifndef STALE
#define STALE 1
#endif
// Fast path: p = 2^(s f - m) against the running row max m, kept as is (no row max, no rescale; p above 1 is fine
// in f16 / f32). Returns false when some row of the warp may have outgrown m (a thread's f16 partial row sum above
// 2^14, or not finite, e.g. m = -inf before a segment's first tile); the scores are then recomputed (requk) and the
// exact softmax runs.
__device__ __forceinline__ bool softmax_fast(const float (&s)[32], Soft& st, float f, u32 (&pa)[4][4]) {
    const float m0 = st.m[0], m1 = st.m[1];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float p0 = ex2(fmaf(s[j * 4 + 0], f, -m0));
        const float p1 = ex2(fmaf(s[j * 4 + 1], f, -m0));
        const float p2 = ex2(fmaf(s[j * 4 + 2], f, -m1));
        const float p3 = ex2(fmaf(s[j * 4 + 3], f, -m1));
        pa[j >> 1][(j & 1) * 2 + 0] = f2_to_f16x2(p0, p1);
        pa[j >> 1][(j & 1) * 2 + 1] = f2_to_f16x2(p2, p3);
    }
    u32 h0 = hadd2(hadd2(hadd2(pa[0][0], pa[0][2]), hadd2(pa[1][0], pa[1][2])), hadd2(hadd2(pa[2][0], pa[2][2]), hadd2(pa[3][0], pa[3][2])));
    u32 h1 = hadd2(hadd2(hadd2(pa[0][1], pa[0][3]), hadd2(pa[1][1], pa[1][3])), hadd2(hadd2(pa[2][1], pa[2][3]), hadd2(pa[3][1], pa[3][3])));
    const float s0 = h2f_lo(h0) + h2f_hi(h0), s1 = h2f_lo(h1) + h2f_hi(h1);
    if (!__all_sync(0xffffffff, (s0 <= 16384.f) & (s1 <= 16384.f))) return false;
    st.l[0] += s0; st.l[1] += s1;
    return true;
}
// the same with the decision taken over the whole warpgroup (named barrier `bar`, 128 threads): either every warp
// keeps its fast-path P or every warp redoes the tile
// ping-pong of the two consumer warpgroups over the tensor core: warpgroup w runs its GEMM phase (P V of a tile,
// then QK of the next) between bar.sync 4 + w and bar.arrive 4 + (1 - w), so one warpgroup's softmax overlaps the
// other's GEMMs
#ifndef NOPP
#define NOPP 0
#endif
__device__ __forceinline__ void pp_sync(int wg) { if (!NOPP) asm volatile("bar.sync %0, 256;\n" :: "r"(4 + wg) : "memory"); }
__device__ __forceinline__ void pp_arrive(int wg) { if (!NOPP) asm volatile("bar.arrive %0, 256;\n" :: "r"(5 - wg) : "memory"); }
__device__ __forceinline__ bool softmax_fast_wg(const float (&s)[32], Soft& st, float f, u32 (&pa)[4][4], int bar) {
    const float m0 = st.m[0], m1 = st.m[1];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float p0 = ex2(fmaf(s[j * 4 + 0], f, -m0));
        const float p1 = ex2(fmaf(s[j * 4 + 1], f, -m0));
        const float p2 = ex2(fmaf(s[j * 4 + 2], f, -m1));
        const float p3 = ex2(fmaf(s[j * 4 + 3], f, -m1));
        pa[j >> 1][(j & 1) * 2 + 0] = f2_to_f16x2(p0, p1);
        pa[j >> 1][(j & 1) * 2 + 1] = f2_to_f16x2(p2, p3);
    }
    u32 h0 = hadd2(hadd2(hadd2(pa[0][0], pa[0][2]), hadd2(pa[1][0], pa[1][2])), hadd2(hadd2(pa[2][0], pa[2][2]), hadd2(pa[3][0], pa[3][2])));
    u32 h1 = hadd2(hadd2(hadd2(pa[0][1], pa[0][3]), hadd2(pa[1][1], pa[1][3])), hadd2(hadd2(pa[2][1], pa[2][3]), hadd2(pa[3][1], pa[3][3])));
    const float s0 = h2f_lo(h0) + h2f_hi(h0), s1 = h2f_lo(h1) + h2f_hi(h1);
    const int okp = (s0 <= 16384.f) & (s1 <= 16384.f);
    int ok;
    asm volatile("{\n.reg .pred p, q;\nsetp.ne.b32 p, %1, 0;\nbar.red.and.pred q, %2, 128, p;\nselp.b32 %0, 1, 0, q;\n}\n"
                 : "=r"(ok) : "r"(okp), "r"(bar) : "memory");
    if (!ok) return false;
    st.l[0] += s0; st.l[1] += s1;
    return true;
}
__device__ __forceinline__ void ldsm_x4(u32& r0, u32& r1, u32& r2, u32& r3, u32 addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr) : "memory");
}
__device__ __forceinline__ void mma_e4m3(float* d, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// This warp's 16 rows of S, in the wgmma accumulator layout (which matches mma.sync's per n-tile), recomputed
// with per-warp mma.sync from the head's K tile (smem row = score column, as the wgmma reads it); the query
// fragments double as mma.sync A fragments (rows r0 / r1, k halves).
__device__ __forceinline__ void requk(float (&s)[32], const u32 (&qa)[2][4], u32 kbase, int lane) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        s[j * 4 + 0] = s[j * 4 + 1] = s[j * 4 + 2] = s[j * 4 + 3] = 0.f;
        u32 b0, b1, b2, b3;
        const int r = 8 * j + (lane & 7);
        ldsm_x4(b0, b1, b2, b3, kbase + ksw_off(r, lane >> 3));
        mma_e4m3(&s[j * 4], qa[0][0], qa[0][1], qa[0][2], qa[0][3], b0, b1);
        mma_e4m3(&s[j * 4], qa[1][0], qa[1][1], qa[1][2], qa[1][3], b2, b3);
    }
}

// Unit u's attended cached tokens [lo, seq) and its share n = seq - lo + 1 of the concatenation.
__device__ __forceinline__ int unit_seq(const Params& P, int u) { return P.seq_lens[u / (P.HKV / 2)]; }
__device__ __forceinline__ int unit_lo(const Params& P, int seq) { return P.window > 0 ? max(seq - P.window + 1, 0) : 0; }
// Warp-cooperative scan over the units: total of all shares, and the unit containing global position g with
// its start (u = U if g is past the end). Every lane gets the results.
__device__ __forceinline__ void find_unit(const Params& P, int g, int& u, int& ustart, int& total) {
    const int lane = threadIdx.x & 31;
    int base = 0;
    u = P.U; ustart = 0;
    bool found = false;
    for (int c0 = 0; c0 < P.U; c0 += 32) {
        const int uu = c0 + lane;
        int n = 0;
        if (uu < P.U) { const int sq = unit_seq(P, uu); n = ((sq - (unit_lo(P, sq) & ~63) + 63) & ~63) + NEWW; }
        int x = n;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) { const int y = __shfl_up_sync(0xffffffff, x, o); if (lane >= o) x += y; }
        const int excl = base + x - n;
        const unsigned m = __ballot_sync(0xffffffff, n > 0 && g >= excl && g < excl + n);
        if (!found && m) { const int src = __ffs(m) - 1; u = c0 + src; ustart = __shfl_sync(0xffffffff, excl, src); found = true; }
        base += __shfl_sync(0xffffffff, x, 31);
    }
    total = base;
}
__device__ __forceinline__ void mbar_init(u64* b, int cnt) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(smem_u32(b)), "r"(cnt));
}
__device__ __forceinline__ void mbar_arrive(u64* b) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(smem_u32(b)) : "memory");
}
__device__ __forceinline__ void mbar_wait(u64* b, u32 parity) {
    asm volatile("{\n.reg .pred p;\nWAIT_%=: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra WAIT_%=;\n}\n"
                 :: "r"(smem_u32(b)), "r"(parity) : "memory");
}
__device__ __forceinline__ void cp_arrive_noinc(u64* b) {
    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" :: "r"(smem_u32(b)) : "memory");
}


// softexp8x2 with the warp vote first: the alpha exponentials and the O rescale only when some row's max grew
__device__ __forceinline__ void softexp8x2v(float (&sa)[32], float (&sb)[32], Soft& st, float (&o)[36], float f, u32 (&p8)[4][4], float mx0, float mx1) {
    const float mn0 = fmaxf(st.m[0], mx0 * f), mn1 = fmaxf(st.m[1], mx1 * f);
    if (!__all_sync(0xffffffff, (mx0 * f <= st.m[0] + RTAU) & (mx1 * f <= st.m[1] + RTAU))) {
        const float a0 = ex2(st.m[0] - mn0), a1 = ex2(st.m[1] - mn1);
#pragma unroll
        for (int j = 0; j < 9; ++j) {
            o[j * 4 + 0] *= a0; o[j * 4 + 1] *= a0;
            o[j * 4 + 2] *= a1; o[j * 4 + 3] *= a1;
        }
        st.m[0] = mn0; st.m[1] = mn1;
    }
    // (a row with no valid score yet keeps m = -inf: its exponent base must stay finite)
    const float mu0 = (st.m[0] == -INFINITY ? 0.f : st.m[0]) - PSH, mu1 = (st.m[1] == -INFINITY ? 0.f : st.m[1]) - PSH;
    // P register (kk, r): row r0 (r even) / r1 (r odd), columns of blocks j, j + 1 (j = 4 (kk % 2) + 2 (r / 2)) of
    // sa (kk < 2) / sb; registers whose bit kk * 4 + r of EMASK_WC is set use the MUFU-free sequence
#pragma unroll
    for (int k = 0; k < 2; ++k)
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int j = 4 * k + 2 * (r >> 1), e = (r & 1) * 2;
            const float mu = e ? mu1 : mu0;
            p8[k][r] = pexp4((EMASK_WC >> (k * 4 + r)) & 1, sa[j * 4 + e], sa[j * 4 + e + 1], sa[(j + 1) * 4 + e], sa[(j + 1) * 4 + e + 1], f, mu);
            p8[2 + k][r] = pexp4((EMASK_WC >> (8 + k * 4 + r)) & 1, sb[j * 4 + e], sb[j * 4 + e + 1], sb[(j + 1) * 4 + e], sb[(j + 1) * 4 + e + 1], f, mu);
        }
}

// ============================================================================================================
// wide_c2: verify attention for full layers with 128 score columns per softmax and four consumer warpgroups per SM:
// two CTAs per SM of 256 threads (warpgroup w = KV head 2 hp + w), no producer warpgroup - every thread issues its
// share of the K/V gathers (cp.async, whole 128-byte rows of both heads, 128B swizzle) a few tiles ahead, from its
// softmax phase. The CTA's work is a stream of 64-token tiles over its segments (segment table built at entry);
// page-table entries are staged into shared memory by cp.async in blocks of 4 tiles (own mbarriers). Tiles are
// consumed in pairs (one max / rescale per 128 columns); P V on FP8 with V^T and tensor-core row sums as wide_bal.
#ifndef SEGMAX
#define SEGMAX 64        // segments per CTA (the host passes the number of units)
#endif
struct SegE { int k0; int u; int start; int end; };   // first stream tile, unit (bit 31: ends the unit), [start, end)
// The stream is consumed in pairs of tiles (a segment's tile count is padded to even: the padding tile is all
// masked, its rows zero-filled); pair q lives in ring slot q % 2 (tiles 2 (q % 2), 2 (q % 2) + 1 of k / v).
#ifndef NTL
#define NTL 5            // K / V tile slots (64 tokens each); tile k of the stream lives in slot k % NTL
#endif
#ifndef PTA
#define PTA 5            // page entries staged this many pairs ahead (8 buffers)
#endif
struct CSmem {
    u64 full[NTL];                                  // tile slot loaded (expect-tx: its K and V pages)
    u64 empty[NTL];                                 // tile slot released by both warpgroups (256)
    u64 ptfull[8];                                  // page-entry buffer staged (128: warpgroup 0)
    int nseg, ntot;
    alignas(16) SegE seg[SEGMAX + 1];
    alignas(16) int ptb[8][2];                      // page entries of pair q's two tiles in buffer q % 8
    alignas(16) int tdx[8][2];                      // their TMA descriptors: x | (row offset in the page) << 16, -1: none
    alignas(1024) unsigned char k[NTL][2 * KH];     // 64 tokens x 128 B (both heads), 128B swizzle
    alignas(1024) unsigned char v[NTL][2 * KH];
    alignas(1024) unsigned char q[2][64 * 64];
    alignas(1024) unsigned char vt[2][2][VTB];
};

struct __align__(64) TMap { u64 d[16]; };
__device__ __forceinline__ void mbar_arrive_expect_tx(u64* b, u32 bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(smem_u32(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void tma2d(void* dst, const TMap* tm, int x, int y, u64* bar) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n"
                 :: "r"(smem_u32(dst)), "l"((u64)tm), "r"(x), "r"(y), "r"(smem_u32(bar)) : "memory");
}
// wide_c2p: wide_c2 on whole-page K / V tiles (page size a multiple of 64): one page entry per 64-token tile, the pair's
// pages by 2-D TMA (tensor maps tmK / tmV over the pools as [rows, HKV * 64 B], box 64 rows x 128 B, 128B swizzle)
extern "C" __global__ void __launch_bounds__(256, 2) wide_c2p(const __grid_constant__ TMap tmK, const __grid_constant__ TMap tmV, Params P) {
    extern __shared__ __align__(1024) unsigned char smem_raw[];
    unsigned char* base = smem_raw + ((1024 - (smem_u32(smem_raw) & 1023)) & 1023);
    CSmem& sm = *reinterpret_cast<CSmem*>(base);
    asm volatile("griddepcontrol.launch_dependents;\n" ::);
    const int tid = threadIdx.x;
    const int G = P.HQ / P.HKV;
    const int L = P.L;
    const int NHP = P.HKV / 2;
    const int QKVW = (2 * P.HQ + 2 * P.HKV) * D;
    const int c = blockIdx.x;
    int u0, us0, total;
    find_unit(P, 0, u0, us0, total);
    const int per = (((total + P.P - 1) / P.P) + 63) & ~63;   // (whole tiles)
    const int g0 = c * per;
    const int g1 = min(g0 + per, total);
    if (g0 >= g1) return;
    find_unit(P, g0, u0, us0, total);
    if (tid == 0) {
        for (int i = 0; i < NTL; ++i) { mbar_init(&sm.full[i], 1); mbar_init(&sm.empty[i], 256); }   // (full: expect-tx)
        for (int i = 0; i < 8; ++i) mbar_init(&sm.ptfull[i], 128);
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
        int k = 0, ns = 0, u = u0, ustart = us0;
        for (int g = g0; g < g1; ) {
            const int seq = unit_seq(P, u), lo = unit_lo(P, seq) & ~63, n = ((seq - lo + 63) & ~63) + NEWW;
            const int seg_end = min(g1, ustart + n);
            const int start = lo + (g - ustart), end = min(lo + (seg_end - ustart), seq);   // (start: page-aligned)
            const int nt = end > start ? (end - start + BN - 1) / BN : 0;
            sm.seg[ns].k0 = k; sm.seg[ns].u = u | ((seg_end == ustart + n) ? (int)0x80000000 : 0);
            sm.seg[ns].start = start; sm.seg[ns].end = end;
            k += (nt + 1) & ~1; ++ns;
            g = seg_end; ustart += n; ++u;
        }
        sm.seg[ns].k0 = k;
        sm.nseg = ns; sm.ntot = k;
    }
    __syncthreads();
    const int nseg = sm.nseg, NP = sm.ntot >> 1;

    // ---- loads. Warpgroup 0 stages the page-table entries of pair q (4 pairs ahead of its consumption) into buffer
    // q % 4: the cache row of each token, ~0 past its segment's end. Warpgroup 1 - the second of the ping-pong, so
    // the last to release a slot - gathers the K/V rows of pair q + 2 into the slot pair q just released
    // (cp.async, zero-filled rows for ~0): thread t takes rows lr + 16 i (i < 8: both tiles), 16-byte chunk lch.
    const int wg = __shfl_sync(0xffffffff, tid >> 7, 0);   // (broadcast: compiled as warp-uniform)
    const int t = tid & 127;
    const int lr = t >> 3, lch = t & 7;
    int lhint = 0, phint = 0;
    const u32 ldst = lr * 128 + ((lch ^ (lr & 7)) << 4);           // smem offset of row lr (row lr + 16 i: + 2048 i)
    auto stage_pair = [&](int q) {                 // warpgroup 0: the page entries of pair q's two tiles (threads 0, 1)
        while (sm.seg[phint + 1].k0 <= 2 * q) ++phint;
        const int su = sm.seg[phint].u & 0x7fffffff;
        const int tok = sm.seg[phint].start + (2 * q - sm.seg[phint].k0 + t) * BN;
        if (t < 2 && tok < sm.seg[phint].end) {
            asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n"
                         :: "r"(smem_u32(&sm.ptb[q & 7][t])), "l"(P.page_table + (size_t)(su / NHP) * P.pt_stride + tok / P.page));
            cp_arrive_noinc(&sm.ptfull[q & 7]);
        } else {
            if ((t & ~1) == 2) {                   // threads 2, 3: tile 2 q + (t & 1)'s descriptor (plain store, then a release-arrive)
                const int tk = tok - 2 * BN;
                sm.tdx[q & 7][t & 1] = tk < sm.seg[phint].end ? ((su % NHP) * 128) | ((tk % P.page) << 16) : -1;
            }
            mbar_arrive(&sm.ptfull[q & 7]);
        }
    };
    auto issue = [&](int k) {                      // warpgroup 1 (one lane): the K / V pages of stream tile k by TMA
        if (k >= 2 * NP) return;
        const int q = k >> 1, sl = k % NTL;
        mbar_wait(&sm.ptfull[q & 7], (q >> 3) & 1);
        if (k >= NTL) mbar_wait(&sm.empty[sl], ((k / NTL) - 1) & 1);
        const int d = sm.tdx[q & 7][k & 1];
        if (d >= 0) {
            const int row = sm.ptb[q & 7][k & 1] * P.page + (d >> 16);
            mbar_arrive_expect_tx(&sm.full[sl], 2 * (2 * KH));
            tma2d(sm.k[sl], &tmK, d & 0xffff, row, &sm.full[sl]);
            tma2d(sm.v[sl], &tmV, d & 0xffff, row, &sm.full[sl]);
        } else {
            mbar_arrive(&sm.full[sl]);             // (a segment's padding tile: all masked, V rows zeroed)
        }
    };
    if (wg == 0) {
        for (int q = 0; q < min(PTA, NP); ++q) stage_pair(q);
        if (t < min(NTL, 2 * NP)) {                // the first NTL tiles: lane k reads tile k's page entry directly
            const int k = t;
            int h = 0;
            while (sm.seg[h + 1].k0 <= k) ++h;
            const int su = sm.seg[h].u & 0x7fffffff;
            const int tok = sm.seg[h].start + (k - sm.seg[h].k0) * BN;
            if (tok < sm.seg[h].end) {
                const int row = P.page_table[(size_t)(su / NHP) * P.pt_stride + tok / P.page] * P.page + tok % P.page;
                mbar_arrive_expect_tx(&sm.full[k], 2 * (2 * KH));
                tma2d(sm.k[k], &tmK, (su % NHP) * 128, row, &sm.full[k]);
                tma2d(sm.v[k], &tmV, (su % NHP) * 128, row, &sm.full[k]);
            } else {
                mbar_arrive(&sm.full[k]);
            }
        }
    }

    // ---------------- consumers: warpgroup wg = KV head 2 hp + wg of each segment's unit
    if (wg == 1) pp_arrive(1);   // warpgroup 0 goes first
    const int warp = t >> 5, lane = t & 31;
    const float ks = *P.k_scale, vs = *P.v_scale;
    const float f = ks * P.qscale;
    const int r0 = warp * 16 + (lane >> 2), r1 = r0 + 8;
    const int j0 = r0 / G, j1 = r1 / G;
    const int cq = (lane & 3) * 4, cc = (lane & 3) * 2;
    const int M = 8 * L;
    const u32 kd_lo0 = ((smem_u32(sm.k[0]) + wg * 64) & 0x3FFFF) >> 4 | (1u << 16);
    const u32 kk_hi = (1024u >> 4) | (1u << 30);
    const u32 kd_hi = (512u >> 4) | (2u << 30);
    const u64 qd = ((u64)kd_hi << 32) | ((smem_u32(sm.q[wg]) & 0x3FFFF) >> 4 | (1u << 16));
    u16* v16 = reinterpret_cast<u16*>(sm.vt[wg][0]);
    const u64 vtd = ((u64)kd_hi << 32) | ((smem_u32(sm.vt[wg][0]) & 0x3FFFF) >> 4 | (1u << 16));
    const int lm = lane >> 3, lrr = lane & 7;
    const int vrow = 8 * lm + lrr;
    // per-thread parts of the V transpose addresses, kept in registers (opaque: not rematerialized from tid)
    u32 vt_src_t, vt_dst_t, selA;
    asm volatile("mov.b32 %0, %1;\n" : "=r"(vt_src_t) : "r"(vrow * 128 + (((4 * wg + warp) ^ (vrow & 7)) << 4)));
    const int vtdim = 16 * warp + 2 * lrr + ((lm & 1) ? (lrr < 4) : (lrr >= 4));
    asm volatile("mov.b32 %0, %1;\n" : "=r"(vt_dst_t) : "r"(vtdim * 64 + (((lm >> 1) ^ ((vtdim >> 1) & 3)) << 4)));
    asm volatile("mov.b32 %0, %1;\n" : "=r"(selA) : "r"((lane >> 2) < 4 ? 0x6420u : 0x7531u));
    const u32 vt_src0 = smem_u32(sm.v[0]) + vt_src_t, vt_dst0 = smem_u32(sm.vt[wg][0]) + vt_dst_t;
    if (t < 64) *reinterpret_cast<uint4*>(sm.vt[wg][t >> 5] + 64 * 64 + (t & 31) * 16) = make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u);
    int gp = 0;   // stream pair being consumed
    for (int si = 0; si < nseg; ++si) {
        const int nt = sm.seg[si + 1].k0 - sm.seg[si].k0;   // (even)
        const int u = sm.seg[si].u & 0x7fffffff;
        const bool ends_unit = sm.seg[si].u < 0;
        const int start = sm.seg[si].start, end = sm.seg[si].end;
        const int seq = unit_seq(P, u), lo = unit_lo(P, seq);
        const int b = u / NHP, hp = u % NHP;
        const int kvh = hp * 2 + wg;
        // ---- queries (RMS norm, RoPE, FP8) as FP8 wgmma A fragments: k32 step ksx, a0: row r0,
        // k = 4*(lane%4)+0..3; a1: row r1; a2: row r0, k+16; a3: row r1, k+16
        {
            u32 qa[2][4];
            float qv[2][16];   // [row][k32 step*8 + half*4 + e]
#pragma unroll
            for (int rr = 0; rr < 2; ++rr) {
                const int r = rr ? r1 : r0;
                const u16* src = P.qkv + (size_t)(b * L + r / G) * QKVW + (size_t)(kvh * G + r % G) * D;
#pragma unroll
                for (int ksx = 0; ksx < 2; ++ksx)
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        uint2 raw = *reinterpret_cast<const uint2*>(src + ksx * 32 + h * 16 + cq);
                        qv[rr][ksx * 8 + h * 4 + 0] = bf16_to_f(raw.x & 0xffff);
                        qv[rr][ksx * 8 + h * 4 + 1] = bf16_to_f(raw.x >> 16);
                        qv[rr][ksx * 8 + h * 4 + 2] = bf16_to_f(raw.y & 0xffff);
                        qv[rr][ksx * 8 + h * 4 + 3] = bf16_to_f(raw.y >> 16);
                    }
            }
#pragma unroll
            for (int rr = 0; rr < 2; ++rr) {
                float ss = 0.f;
#pragma unroll
                for (int e = 0; e < 16; ++e) ss += qv[rr][e] * qv[rr][e];
                ss += __shfl_xor_sync(0xffffffff, ss, 1);
                ss += __shfl_xor_sync(0xffffffff, ss, 2);
                const float rs = rsqrtf(ss / D + 1e-5f);
                const float pos = (float)(seq + (rr ? j1 : j0));
#pragma unroll
                for (int ksx = 0; ksx < 2; ++ksx)
#pragma unroll
                    for (int h = 0; h < 2; ++h)
#pragma unroll
                        for (int e = 0; e < 4; e += 2) {
                            float x0 = qv[rr][ksx * 8 + h * 4 + e] * rs, x1 = qv[rr][ksx * 8 + h * 4 + e + 1] * rs;
                            if (P.has_rope) {
                                const int dim = ksx * 32 + h * 16 + cq + e;
                                float cs, sn; cos_sin(pos * P.inv_freq[dim >> 1], cs, sn);
                                const float y0 = x0 * cs - x1 * sn, y1 = x0 * sn + x1 * cs;
                                x0 = y0; x1 = y1;
                            }
                            qv[rr][ksx * 8 + h * 4 + e] = x0; qv[rr][ksx * 8 + h * 4 + e + 1] = x1;
                        }
            }
#pragma unroll
            for (int ksx = 0; ksx < 2; ++ksx)
#pragma unroll
                for (int h = 0; h < 2; ++h)
#pragma unroll
                    for (int rr = 0; rr < 2; ++rr) {
                        const float* v = &qv[rr][ksx * 8 + h * 4];
                        qa[ksx][h * 2 + rr] = (u32)f2e4m3x2(v[0], v[1]) | ((u32)f2e4m3x2(v[2], v[3]) << 16);
                    }
            // to shared memory (the QK GEMMs' A operand; the previous segment's GEMMs are complete)
#pragma unroll
            for (int ksx = 0; ksx < 2; ++ksx)
#pragma unroll
                for (int h = 0; h < 2; ++h)
#pragma unroll
                    for (int rr = 0; rr < 2; ++rr) {
                        const int kb = ksx * 32 + h * 16 + cq;
                        asm volatile("st.shared.b32 [%0], %1;\n" :: "r"(smem_u32(sm.q[wg]) + ksw_off(rr ? r1 : r0, kb >> 4) + (kb & 15)), "r"(qa[ksx][h * 2 + rr]) : "memory");
                    }
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        }
        float o[36];   // O and (columns 64..71) the cached tiles' row sums
#pragma unroll
        for (int i = 0; i < 36; ++i) o[i] = 0.f;
        Soft st; st.m[0] = st.m[1] = -INFINITY; st.l[0] = st.l[1] = 0.f;

        // ---- the block's new tokens (the segment that ends the unit): built, stored to the cache, attended
        if (ends_unit) {
            unsigned char* vn16 = reinterpret_cast<unsigned char*>(v16);   // 16 rows f16 swizzled (2 KB)
            unsigned char* kn = vn16 + 2048;                                 // 16 rows K-major SW64 (1 KB)
            // thread t < 8 L: token i = t / 8, dims (t % 8) * 8 .. + 7
            if (t < 8 * L) {
                const int i = t >> 3, d0 = (t & 7) * 8;
                const u16* src = P.qkv + (size_t)(b * L + i) * QKVW + (size_t)(P.HQ + kvh) * D;
                float kx[8], vx[8];
                const uint4 kr = *reinterpret_cast<const uint4*>(src + d0);
                const uint4 vr = *reinterpret_cast<const uint4*>(src + P.HKV * D + d0);
                const u32 kw[4] = {kr.x, kr.y, kr.z, kr.w}, vw[4] = {vr.x, vr.y, vr.z, vr.w};
                float ss = 0.f;
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    kx[2 * e] = bf16_to_f(kw[e] & 0xffff); kx[2 * e + 1] = bf16_to_f(kw[e] >> 16);
                    vx[2 * e] = bf16_to_f(vw[e] & 0xffff); vx[2 * e + 1] = bf16_to_f(vw[e] >> 16);
                    ss += kx[2 * e] * kx[2 * e] + kx[2 * e + 1] * kx[2 * e + 1];
                }
                ss += __shfl_xor_sync(0xffffffff, ss, 1);
                ss += __shfl_xor_sync(0xffffffff, ss, 2);
                ss += __shfl_xor_sync(0xffffffff, ss, 4);
                const float rs = rsqrtf(ss / D + 1e-5f);
                const float pos = (float)(seq + i);
#pragma unroll
                for (int e = 0; e < 8; e += 2) {
                    float x0 = kx[e] * rs, x1 = kx[e + 1] * rs;
                    if (P.has_rope) {
                        float cs, sn; cos_sin(pos * P.inv_freq[(d0 + e) >> 1], cs, sn);
                        const float y0 = x0 * cs - x1 * sn, y1 = x0 * sn + x1 * cs; x0 = y0; x1 = y1;
                    }
                    kx[e] = x0 / ks; kx[e + 1] = x1 / ks;
                }
                u32 k8[2], v8[2];
                k8[0] = (u32)f2e4m3x2(kx[0], kx[1]) | ((u32)f2e4m3x2(kx[2], kx[3]) << 16);
                k8[1] = (u32)f2e4m3x2(kx[4], kx[5]) | ((u32)f2e4m3x2(kx[6], kx[7]) << 16);
                v8[0] = (u32)f2e4m3x2(vx[0] / vs, vx[1] / vs) | ((u32)f2e4m3x2(vx[2] / vs, vx[3] / vs) << 16);
                v8[1] = (u32)f2e4m3x2(vx[4] / vs, vx[5] / vs) | ((u32)f2e4m3x2(vx[6] / vs, vx[7] / vs) << 16);
                const long long row = P.cache_loc[b * L + i];
                *reinterpret_cast<uint2*>(P.k_cache + row * (P.HKV * D) + kvh * D + d0) = make_uint2(k8[0], k8[1]);
                *reinterpret_cast<uint2*>(P.v_cache + row * (P.HKV * D) + kvh * D + d0) = make_uint2(v8[0], v8[1]);
                *reinterpret_cast<uint2*>(kn + ksw_off(i, d0 >> 4) + (d0 & 8)) = make_uint2(k8[0], k8[1]);
                uint4 vh;
                vh.x = e4m3x2_to_f16x2(v8[0] & 0xffff); vh.y = e4m3x2_to_f16x2(v8[0] >> 16);
                vh.z = e4m3x2_to_f16x2(v8[1] & 0xffff); vh.w = e4m3x2_to_f16x2(v8[1] >> 16);
                *reinterpret_cast<uint4*>(vn16 + v16_off(i, d0 >> 3)) = vh;
            }
            // zero rows L..15 of kn / vn16
            for (int idx = t; idx < (16 - L) * 8; idx += 128) {
                const int i = L + idx / 8, d0 = (idx % 8) * 8;
                *reinterpret_cast<uint2*>(kn + ksw_off(i, d0 >> 4) + (d0 & 8)) = make_uint2(0, 0);
                *reinterpret_cast<uint4*>(vn16 + v16_off(i, d0 >> 3)) = make_uint4(0, 0, 0, 0);
            }
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
            wg_bar(1 + wg);
            float s16[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) s16[i] = 0.f;
            const u32 kb = smem_u32(kn);
            wgmma_fence();
            wgmma_qk16_ss(s16, qd, make_desc_sw64(kb), 0);
            wgmma_qk16_ss(s16, qd + 2, make_desc_sw64(kb + 32), 1);
            wgmma_commit();
            wgmma_wait<0>();
            // token i (column) visible to row iff i <= j(row) (i < L follows)
            float s[32];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int col = 8 * j + cc;
                if (j < 2) {
                    s[j * 4 + 0] = (col <= j0) ? s16[j * 4 + 0] : -INFINITY;
                    s[j * 4 + 1] = (col + 1 <= j0) ? s16[j * 4 + 1] : -INFINITY;
                    s[j * 4 + 2] = (col <= j1) ? s16[j * 4 + 2] : -INFINITY;
                    s[j * 4 + 3] = (col + 1 <= j1) ? s16[j * 4 + 3] : -INFINITY;
                } else {
                    s[j * 4 + 0] = s[j * 4 + 1] = s[j * 4 + 2] = s[j * 4 + 3] = -INFINITY;
                }
            }
            u32 pa[4][4];
            softmax_tile(s, st, o, f, pa);
            wgmma_fence();
            wgmma_pv(o, pa[0], make_desc_sw128(smem_u32(vn16)));
            wgmma_commit();
            wgmma_wait<0>();
            wg_bar(1 + wg);   // the new tokens' buffer is the loop's converted-V buffer
            // the new tokens' partial row sums ride in the (duplicate) row-sum columns o[33] / o[35]
            o[33] += st.l[0]; o[35] += st.l[1];
        }

        // zero this warpgroup's head half of the V rows of tokens outside [lo, end) (a partial page: stale pool bytes
        // must not meet P = 0 as NaN), then sync the warpgroup before its transpose reads them
        auto vzero = [&](int tile, int tbase) {
            const int r = t >> 1, tok = tbase + r;
            if (tok >= end || tok < lo) {
                unsigned char* rowp = sm.v[tile] + r * 128;
#pragma unroll
                for (int cz = 0; cz < 2; ++cz) {
                    const int ch = 4 * wg + (t & 1) * 2 + cz;
                    *reinterpret_cast<uint4*>(rowp + ((ch ^ (r & 7)) << 4)) = make_uint4(0, 0, 0, 0);
                }
                asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");   // (before the TMA refills the slot)
            }
            wg_bar(1 + wg);
        };
        // ---- cached tiles in pairs (ping-pong of the two warpgroups over the tensor core, as wide_bal)
        if (nt > 0) {
            u32 pa[4][4];
#define VCONV(STG, VB)                                                                                              \
            {                                                                                                       \
                const u32 src = vt_src0 + (STG) * (2 * KH), dst = vt_dst0 + (VB), selB = selA ^ 0x1111u;           \
                u32 x0, x1, x2, x3, x4, x5, x6, x7;                                                                 \
                ldsm_x4_t(x0, x1, x2, x3, src);                                                                     \
                ldsm_x4_t(x4, x5, x6, x7, src + 32 * 128);                                                          \
                stsm_x4(dst, prmt(x0, x1, selA), prmt(x0, x1, selB), prmt(x2, x3, selA), prmt(x2, x3, selB));       \
                stsm_x4(dst ^ 32, prmt(x4, x5, selA), prmt(x4, x5, selB), prmt(x6, x7, selA), prmt(x6, x7, selB));  \
            }
#define TILE_MASK(S, TBASE)                                                                                            \
            {                                                                                                       \
                const int w0 = seq + j0 - P.window + 1, w1 = seq + j1 - P.window + 1;                               \
                _Pragma("unroll")                                                                                   \
                for (int j = 0; j < 8; ++j)                                                                         \
                    _Pragma("unroll")                                                                               \
                    for (int e = 0; e < 2; ++e) {                                                                   \
                        const int tok = (TBASE) + 8 * j + cc + e;                                          \
                        bool ok0 = tok < end, ok1 = tok < end;                                                      \
                        if (P.window > 0) { ok0 = ok0 && tok >= w0; ok1 = ok1 && tok >= w1; }                       \
                        if (!ok0) S[j * 4 + e] = -INFINITY;                                                         \
                        if (!ok1) S[j * 4 + 2 + e] = -INFINITY;                                                     \
                    }                                                                                               \
            }
            const int npair = nt >> 1;
            for (int ip = 0; ip < npair; ++ip, ++gp) {
                const int sA = (2 * gp) % NTL, sB = (2 * gp + 1) % NTL;
                if (ip == 0) {
                    mbar_wait(&sm.full[sA], ((2 * gp) / NTL) & 1);
                    mbar_wait(&sm.full[sB], ((2 * gp + 1) / NTL) & 1);
                    pp_sync(wg);
                }
                float sa[32], sb[32];
                const u64 kdA = ((u64)kk_hi << 32) | (kd_lo0 + sA * ((2 * KH) >> 4));
                const u64 kdB = ((u64)kk_hi << 32) | (kd_lo0 + sB * ((2 * KH) >> 4));
                wgmma_fence();
                wgmma_qk_ss0(sa, qd, kdA);
                wgmma_qk_ss(sa, qd + 2, kdA + 2, 1);
                wgmma_qk_ss0(sb, qd, kdB);
                wgmma_qk_ss(sb, qd + 2, kdB + 2, 1);
                wgmma_commit();
                wgmma_wait<0>();
                pp_arrive(wg);
                const int tbA = start + 2 * ip * BN, tbB = tbA + BN;
                if (tbA + BN > end || (P.window > 0 && tbA < lo + L)) TILE_MASK(sa, tbA)
                if (tbB + BN > end || (P.window > 0 && tbB < lo + L)) TILE_MASK(sb, tbB)
                // V^T of both tiles (its load latency hidden by the row maxima), then the slot is free (K read by
                // the QK GEMMs, V converted)
                float mx0, mx1;
                if (tbA + BN > end || tbA < lo) vzero(sA, tbA);
                if (tbB + BN > end || tbB < lo) vzero(sB, tbB);
                VCONV(sA, 0)
                rowmax8x2(sa, sb, mx0, mx1);
                VCONV(sB, VTB)
                mbar_arrive(&sm.empty[sA]);
                mbar_arrive(&sm.empty[sB]);
                if (wg == 0) { if (gp + PTA < NP) stage_pair(gp + PTA); }
                else if (t == 0) issue(2 * gp + NTL);
                else if (t == 32) issue(2 * gp + NTL + 1);
                softexp8x2v(sa, sb, st, o, f, pa, mx0, mx1);
                asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
                if (NOPP) wg_bar(1 + wg);   // (else the ping-pong barrier, which all of this warpgroup's warps wait on, orders V^T)
                pp_sync(wg);
                wgmma_fence();
                wgmma_pv72(o, pa[0], vtd);
                wgmma_pv72(o, pa[1], vtd + 2);
                wgmma_pv72(o, pa[2], vtd + (VTB >> 4));
                wgmma_pv72(o, pa[3], vtd + (VTB >> 4) + 2);
                wgmma_commit();
                if (ip + 1 < npair) {
                    mbar_wait(&sm.full[(2 * gp + 2) % NTL], ((2 * gp + 2) / NTL) & 1);
                    mbar_wait(&sm.full[(2 * gp + 3) % NTL], ((2 * gp + 3) / NTL) & 1);
                }
                wgmma_wait<0>();
            }
#undef VCONV
#undef TILE_MASK
            pp_arrive(wg);
        }

        // ---- partial of this segment: normalized output and log2-sum-exp for rows r0, r1 (slot u + c)
        float l0 = o[33] - o[32], l1 = o[35] - o[34];
        l0 += __shfl_xor_sync(0xffffffff, l0, 1);
        l0 += __shfl_xor_sync(0xffffffff, l0, 2);
        l1 += __shfl_xor_sync(0xffffffff, l1, 1);
        l1 += __shfl_xor_sync(0xffffffff, l1, 2);
        l0 += o[32]; l1 += o[34];
        const float inv0 = (l0 > 0.f) ? vs / l0 : 0.f, inv1 = (l1 > 0.f) ? vs / l1 : 0.f;
        const size_t slot = (size_t)(u + c) * 2 + wg;
        float* po0 = P.po + (slot * M + r0) * D;
        float* po1 = P.po + (slot * M + r1) * D;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            *reinterpret_cast<float2*>(po0 + 8 * j + cc) = make_float2(o[j * 4 + 0] * inv0, o[j * 4 + 1] * inv0);
            *reinterpret_cast<float2*>(po1 + 8 * j + cc) = make_float2(o[j * 4 + 2] * inv1, o[j * 4 + 3] * inv1);
        }
        if ((lane & 3) == 0) {
            P.plse[slot * M + r0] = st.m[0] + (__log2f(l0 > 0.f ? l0 : 1.f) - PSH);
            P.plse[slot * M + r1] = st.m[1] + (__log2f(l1 > 0.f ? l1 : 1.f) - PSH);
        }
    }
    // remaining loads (none are consumed: every issued tile belongs to this CTA's stream) - wait for them before exit
    cp_wait<0>();
    if (wg == 0) pp_sync(0);
}
'''

# (dev/svf) one CTA per SM: wide_c2p folded into two teams of a 512-thread CTA
CUDA_WCT_SRC = r'''

// Verify attention for 8-token blocks. Work units are (request b, KV-head pair hp); unit u covers its attended
// cached tokens plus one slot for the block's new tokens, and the concatenation of all units is split evenly over
// the P CTAs, so a CTA may cover the end of one unit and the start of the next (segments). Each segment leaves a
// partial (normalized output and log2-sum-exp per query row) in slot u + c, merged by _merge_wide_kernel; the
// segment that reaches a unit's end also builds the block's new keys/values, stores them to the cache and
// attends to them (causally).
// Warps 0-3 / 4-7: consumer warpgroups for KV heads 2hp / 2hp + 1 with 64 query rows each (row r = block token
// r / 8, query head r % 8): QK^T on FP8 wgmma (queries in registers), P V on FP16 wgmma (P in registers, V
// converted to a swizzled FP16 tile). Warps 8-11: producer warpgroup gathering the 128-byte K/V rows of both heads
// with cp.async into an NST-stage ring (full/empty mbarriers). Two CTAs per SM: setmaxnreg moves registers from
// the producer (32) to the consumers (104).
#define INFINITY __int_as_float(0x7f800000)
typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;

#ifndef NST
#define NST 4            // ring stages
#endif
#ifndef MINB
#define MINB 2           // CTAs per SM
#endif
#ifndef CREG
#define CREG 104
#endif
#ifndef TP2
#define TP2 0            // cached tiles in pairs (128 columns per softmax; one CTA per SM, 224 consumer registers)
#endif
#ifndef PREG
#define PREG 32
#endif
#ifndef RTAU
#define RTAU 2.0f         // lazy rescale: a row may outgrow its running max by up to 2^RTAU
#endif
#ifndef PSH
#define PSH (8.f - RTAU) // P scale 2^PSH: P <= 2^(PSH + RTAU) = 256 (E4M3 P in [0, 256], as FA3's FP8 path)
#endif
#define BN 64            // tokens per tile
#define D 64

struct Params {
    const u16* qkv;          // bf16 [B, L, QKVW]
    const int* seq_lens;     // [B]
    const long long* cache_loc;  // [B*L]
    const int* page_table;   // [B, pt_stride]
    unsigned char* k_cache;  // fp8 rows of HKV*64
    unsigned char* v_cache;
    const float* k_scale;
    const float* v_scale;
    const float* inv_freq;   // [32]
    float* po;               // [slots, 2*M, 64]
    float* plse;             // [slots, 2*M]
    int pt_stride;
    float qscale;            // qk_scale * sm_scale * log2(e)
    int L, HQ, HKV, page, window, has_rope, P, U;
};

__device__ __forceinline__ u32 smem_u32(const void* p) {
    return (u32)__cvta_generic_to_shared(p);
}
__device__ __forceinline__ void cp_async16(u32 dst, const void* src, bool pred) {
    int sz = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(sz));
}
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N)); }
__device__ __forceinline__ void wg_bar(int id) { asm volatile("bar.sync %0, 128;\n" :: "r"(id)); }

__device__ __forceinline__ float bf16_to_f(u16 x) { return __uint_as_float(((u32)x) << 16); }
__device__ __forceinline__ u16 f2e4m3x2(float lo, float hi) {
    u16 r; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(r) : "f"(hi), "f"(lo)); return r;
}
__device__ __forceinline__ u32 e4m3x2_to_f16x2(u16 x) {
    u32 r; asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(r) : "h"(x)); return r;
}
__device__ __forceinline__ void e4m3x4_to_f16x4(u32 w, u32& lo, u32& hi) {
    asm("{\n.reg .b16 l, h;\nmov.b32 {l, h}, %2;\ncvt.rn.f16x2.e4m3x2 %0, l;\ncvt.rn.f16x2.e4m3x2 %1, h;\n}\n"
        : "=r"(lo), "=r"(hi) : "r"(w));
}
__device__ __forceinline__ u32 hadd2(u32 a, u32 b) { u32 r; asm("add.rn.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(b)); return r; }
__device__ __forceinline__ float h2f_lo(u32 x) {
    float r; asm("{\n.reg .b16 l, h;\nmov.b32 {l, h}, %1;\ncvt.f32.f16 %0, l;\n}\n" : "=f"(r) : "r"(x)); return r;
}
__device__ __forceinline__ float h2f_hi(u32 x) {
    float r; asm("{\n.reg .b16 l, h;\nmov.b32 {l, h}, %1;\ncvt.f32.f16 %0, h;\n}\n" : "=f"(r) : "r"(x)); return r;
}
__device__ __forceinline__ u32 f2_to_f16x2(float lo, float hi) {
    u32 r; asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo)); return r;
}
__device__ __forceinline__ float ex2(float x) { float r; asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x)); return r; }
#ifndef EMASK_WC
#define EMASK_WC 0x5252
#endif

// ---- exp2 -> E4M3 without MUFU (dev/expsearch; dev/expint/README.md). x' = s f - (m - PSH) from the caller's FFMA.
#ifndef EXPSEQ
#define EXPSEQ 0
#endif
__device__ __forceinline__ u32 e4m3_quad(u16 lo, u16 hi) {
    u32 r; asm("mov.b32 %0, {%1, %2};" : "=r"(r) : "h"(lo), "h"(hi)); return r;
}
// s16q (families "square form"): t = fma.rn.f32(x', 2^-139, 14746 * 2^-149) is an fp32 DENORMAL whose bits are
// k = RNE(1024 x' + 14746) (non-.ftz on purpose); L = sat_u16 pack (k0, k1) (x' < -14.4, -inf -> 0) = f16 bits of
// 2^n (1 + f); L' = 0.5 (1 + f), C = 2^n (1 + 20/1024); r = L L' + C ~ 2^x' (f16x2); cvt.rn.satfinite.e4m3x2.f16x2.
__device__ __forceinline__ u16 exp2_e4m3x2_s16q(float x0, float x1) {
    u32 t0, t1, L, Lh, C, r; u16 o;
    asm("fma.rn.f32 %0, %1, 0f00000400, 0f0000399A;" : "=r"(t0) : "f"(x0));
    asm("fma.rn.f32 %0, %1, 0f00000400, 0f0000399A;" : "=r"(t1) : "f"(x1));
    asm("cvt.pack.sat.u16.s32 %0, %1, %2;" : "=r"(L) : "r"(t1), "r"(t0));
    asm("lop3.b32 %0, %1, 0x03FF03FF, 0x38003800, 0xEA;" : "=r"(Lh) : "r"(L));
    asm("lop3.b32 %0, %1, 0x7C007C00, 0x00140014, 0xEA;" : "=r"(C) : "r"(L));
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(L), "r"(Lh), "r"(C));
    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(o) : "r"(r));
    return o;
}
// s16q from precomputed t (bits of the denormal 1024 x' + 14746, as the fold's FFMA produced them)
__device__ __forceinline__ u16 exp2_e4m3x2_s16q_t(u32 t0, u32 t1) {
    u32 L, Lh, C, r; u16 o;
    asm("cvt.pack.sat.u16.s32 %0, %1, %2;" : "=r"(L) : "r"(t1), "r"(t0));
    asm("lop3.b32 %0, %1, 0x03FF03FF, 0x38003800, 0xEA;" : "=r"(Lh) : "r"(L));
    asm("lop3.b32 %0, %1, 0x7C007C00, 0x00140014, 0xEA;" : "=r"(C) : "r"(L));
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(L), "r"(Lh), "r"(C));
    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(o) : "r"(r));
    return o;
}
__device__ __forceinline__ u32 tfold(float s, float F2, float C) {   // RN(s n 2^-149 + C), denormals kept
    u32 t; asm("fma.rn.f32 %0, %1, %2, %3;" : "=r"(t) : "f"(s), "f"(F2), "f"(C)); return t;
}
// s16m2 (families, multiplicative degree 2): m = 1 + f; q = (A m + B1) m + C ~ 2^f / (1 + f); r = L q.
__device__ __forceinline__ u16 exp2_e4m3x2_s16m2(float x0, float x1) {
    u32 t0, t1, L, mm, q, r; u16 o;
    asm("fma.rn.f32 %0, %1, 0f00000400, 0f00003C02;" : "=r"(t0) : "f"(x0));
    asm("fma.rn.f32 %0, %1, 0f00000400, 0f00003C02;" : "=r"(t1) : "f"(x1));
    asm("cvt.pack.sat.u16.s32 %0, %1, %2;" : "=r"(L) : "r"(t1), "r"(t0));
    asm("lop3.b32 %0, %1, 0x03FF03FF, 0x3C003C00, 0xEA;" : "=r"(mm) : "r"(L));
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(q) : "r"(mm), "r"(0x337D337Du), "r"(0xB987B987u));
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(q) : "r"(q), "r"(mm), "r"(0x3DCD3DCDu));
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(L), "r"(q));
    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(o) : "r"(r));
    return o;
}
// g14 (search "g-schr-sat-M14+EJ-HFMA2(v,M14,EJ)", non-folded): u = sat(x'/32 + 0.450077772); y = u 32768 + 1.5 2^23
// (low 16 bits = f16 bits of 2^n (1 + f)); v = PRMT(y0, y1); w = v (0.5 (1 + f)) + 2^n (1 + 17/1024); cvt.
__device__ __forceinline__ u16 exp2_e4m3x2_g14(float x0, float x1) {
    u32 y0, y1, v, M14, EJ, w; float u0, u1; u16 o;
    asm("fma.rn.sat.f32 %0, %1, 0f3D000000, 0f3EE67098;" : "=f"(u0) : "f"(x0));
    asm("fma.rn.sat.f32 %0, %1, 0f3D000000, 0f3EE67098;" : "=f"(u1) : "f"(x1));
    asm("fma.rn.f32 %0, %1, 0f47000000, 0f4B400000;" : "=r"(y0) : "f"(u0));
    asm("fma.rn.f32 %0, %1, 0f47000000, 0f4B400000;" : "=r"(y1) : "f"(u1));
    asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(v) : "r"(y0), "r"(y1));
    asm("lop3.b32 %0, %1, 0x03FF03FF, 0x38003800, 0xEA;" : "=r"(M14) : "r"(v));
    asm("lop3.b32 %0, %1, 0x7C007C00, 0x00110011, 0xEA;" : "=r"(EJ) : "r"(v));
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(w) : "r"(v), "r"(M14), "r"(EJ));
    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(o) : "r"(w));
    return o;
}
#if EXPSEQ == 1
#define EXP2_E4M3X2 exp2_e4m3x2_s16m2
#elif EXPSEQ == 2
#define EXP2_E4M3X2 exp2_e4m3x2_g14
#else
#define EXP2_E4M3X2 exp2_e4m3x2_s16q
#endif
#ifdef PDUMP
// debug build: every P register (x' of its 4 elements, the 4 E4M3 codes, emulated or not) to global memory
__device__ float4* g_dx;
__device__ uint2* g_dp;
__device__ unsigned int* g_dcnt;
__device__ unsigned int g_dmax;
__device__ unsigned int g_dstride;
#endif
// one P register: E4M3 of 2^x' for x' = s f - mu of 4 scores of one row (byte i = element i)
__device__ __forceinline__ u32 pexp4(const bool emu, float s0, float s1, float s2, float s3, float f, float mu, float F2 = 0.f, float C = 0.f) {
    u32 r;
    if (emu) {   // (one FFMA per element: t = s n 2^-149 + C_row)
        r = e4m3_quad(exp2_e4m3x2_s16q_t(tfold(s0, F2, C), tfold(s1, F2, C)), exp2_e4m3x2_s16q_t(tfold(s2, F2, C), tfold(s3, F2, C)));
    } else {
        const float x0 = fmaf(s0, f, -mu), x1 = fmaf(s1, f, -mu), x2 = fmaf(s2, f, -mu), x3 = fmaf(s3, f, -mu);
        r = (u32)f2e4m3x2(ex2(x0), ex2(x1)) | ((u32)f2e4m3x2(ex2(x2), ex2(x3)) << 16);
    }
    const float x0 = 0.f, x1 = 0.f, x2 = 0.f, x3 = 0.f; (void)x0; (void)x1; (void)x2; (void)x3;
#ifdef PDUMP
    if (g_dx) {
        const unsigned int i = atomicAdd(g_dcnt, 1u);
        if (i % g_dstride == 0 && i / g_dstride < g_dmax) {
            g_dx[i / g_dstride] = make_float4(x0, x1, x2, x3); g_dp[i / g_dstride] = make_uint2(r, emu ? 1u : 0u);
        }
    }
#endif
    return r;
}
__device__ __forceinline__ float fast_cos(float x) { float r; asm("cos.approx.f32 %0, %1;\n" : "=f"(r) : "f"(x)); return r; }
__device__ __forceinline__ float fast_sin(float x) { float r; asm("sin.approx.f32 %0, %1;\n" : "=f"(r) : "f"(x)); return r; }
__device__ __forceinline__ void cos_sin(float ang, float& c, float& s) {
    float k = rintf(ang * 0.15915494309189535f);
    float r = fmaf(k, -6.28125f, ang);
    r = fmaf(k, -0.0019353071693331003f, r);
    r = fmaf(k, -1.0253131677018246e-11f, r);
    c = fast_cos(r); s = fast_sin(r);
}

// wgmma descriptors
__device__ __forceinline__ u64 desc_encode(u32 x) { return (u64)((x & 0x3FFFF) >> 4); }
// MN-major 128B swizzle: rows of 128 B, 8-row atoms of 1024 B (SBO), LBO unused for a single atom.
__device__ __forceinline__ u64 make_desc_sw128(u32 addr) {
    return desc_encode(addr) | (desc_encode(16) << 16) | (desc_encode(1024) << 32) | (1ull << 62);
}

__device__ __forceinline__ void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void wgmma_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory"); }

// S[64 x 64] (+)= A[64 x 32] (e4m3, registers) * B[64 tokens x 32] (e4m3, smem K-major)
__device__ __forceinline__ void wgmma_qk(float (&d)[32], const u32 (&a)[4], u64 desc, int scale_d) {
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
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
}
// S16[64 x 16] = A[64 x 32] (e4m3, registers) * B[16 tokens x 32]
__device__ __forceinline__ void wgmma_qk16(float (&d)[8], const u32 (&a)[4], u64 desc, int scale_d) {
    asm volatile(
    "{\n.reg .pred p;\nsetp.ne.b32 p, %13, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 "
    "{%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, p, 1, 1;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
}
// S[64 x 64] (+)= Q[64 x 32] (e4m3, smem K-major 64B swizzle) * B[64 tokens x 32] (e4m3, smem K-major)
__device__ __forceinline__ void wgmma_qk_ss(float (&d)[32], u64 adesc, u64 bdesc, int scale_d) {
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
    : "l"(adesc), "l"(bdesc), "r"(scale_d));
}
// the same with D = A * B (scale-d 0): write-only accumulators, so nothing has to define them before
__device__ __forceinline__ void wgmma_qk_ss0(float (&d)[32], u64 adesc, u64 bdesc) {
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
__device__ __forceinline__ void wgmma_qk16_ss(float (&d)[8], u64 adesc, u64 bdesc, int scale_d) {
    asm volatile(
    "{\n.reg .pred p;\nsetp.ne.b32 p, %10, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 "
    "{%0, %1, %2, %3, %4, %5, %6, %7}, %8, %9, p, 1, 1;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
    : "l"(adesc), "l"(bdesc), "r"(scale_d));
}
// O[64 x 64] += P[64 x 16] (f16, registers) * V[16 tokens x 64] (f16, smem MN-major SW128)
__device__ __forceinline__ void wgmma_pv(float (&d)[36], const u32 (&a)[4], u64 desc) {
    asm volatile(
    "{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
    "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
    "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
    "{%32, %33, %34, %35}, %36, p, 1, 1, 1;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
      "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
      "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
      "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}

// O[64 x 72] += P[64 x 32] (e4m3, registers) * V^T[72 x 32] (e4m3, smem K-major 64B swizzle); rows 64..71 of
// V^T are ones, so accumulator columns 64..71 (d[32..35]) carry the row sums of the E4M3 P.
__device__ __forceinline__ void wgmma_pv72(float (&d)[36], const u32 (&a)[4], u64 desc) {
    asm volatile(
    "{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 "
    "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
    "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35}, "
    "{%36, %37, %38, %39}, %40, p, 1, 1;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
      "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
      "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
      "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
      "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}

// K tiles: K-major with the 64-byte swizzle (each token's 64 B contiguous, 16-byte chunks permuted by
// (row / 2) % 4), 4 KB per head; head 1's rows are token-pair swapped (row = tok ^ 1) so that a producer
// instruction's 8-lane phase (one token, 8 chunks over both heads) hits distinct banks (cp.async fills are slow
// when a 128-byte source row is scattered in 16-byte pieces). Columns of head 1's scores are then tokens col ^ 1,
// and its converted V rows are swapped the same way. V raw rows: [tok][64] per head, heads VH apart.
#define KH 4096
#ifndef NEWW
#define NEWW 1           // split weight of a unit's new-token slot (positions)
#endif
#define VH (BN * 64 + 64)
#define VTB (72 * 64)    // V^T buffer: 64 dim rows + 8 rows of ones (E4M3 1.0)
__device__ __forceinline__ u32 ksw_off(int r, int chunk) { return r * 64 + ((chunk ^ ((r >> 1) & 3)) << 4); }
// K-major 64B swizzle: 8-row groups of 512 B (SBO); LBO unused
__device__ __forceinline__ u64 make_desc_sw64(u32 addr) {
    return desc_encode(addr) | (desc_encode(16) << 16) | (desc_encode(512) << 32) | (2ull << 62);
}
__device__ __forceinline__ u32 v16_off(int tok, int chunk) { return tok * 128 + ((chunk ^ (tok & 7)) << 4); }

// One warpgroup's online softmax state for its 64 rows: each thread owns rows (warp*16 + lane/4) and +8.
struct Soft { float m[2]; float l[2]; };

__device__ __forceinline__ void softmax_tile(float (&s)[32], Soft& st, float (&o)[36], float f, u32 (&pa)[4][4]) {
    // s: accumulator layout, s[j*4 + 0..1] row0 cols 8j+2c+{0,1}; s[j*4+2..3] row1.
    float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        mx0 = fmaxf(mx0, fmaxf(s[j * 4 + 0], s[j * 4 + 1]));
        mx1 = fmaxf(mx1, fmaxf(s[j * 4 + 2], s[j * 4 + 3]));
    }
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 1));
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 2));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 1));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 2));
    float mn0 = fmaxf(st.m[0], mx0 * f), mn1 = fmaxf(st.m[1], mx1 * f);
    float mu0 = (mn0 == -INFINITY) ? 0.f : mn0, mu1 = (mn1 == -INFINITY) ? 0.f : mn1;
    float a0 = ex2(st.m[0] - mu0), a1 = ex2(st.m[1] - mu1);
    st.m[0] = mn0; st.m[1] = mn1;
    mu0 -= PSH; mu1 -= PSH;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        float p0 = ex2(fmaf(s[j * 4 + 0], f, -mu0));
        float p1 = ex2(fmaf(s[j * 4 + 1], f, -mu0));
        float p2 = ex2(fmaf(s[j * 4 + 2], f, -mu1));
        float p3 = ex2(fmaf(s[j * 4 + 3], f, -mu1));
        // A fragment for k16 chunk kk = j/2: j even -> regs 0 (row0), 1 (row1); j odd -> regs 2, 3.
        pa[j >> 1][(j & 1) * 2 + 0] = f2_to_f16x2(p0, p1);
        pa[j >> 1][(j & 1) * 2 + 1] = f2_to_f16x2(p2, p3);
    }
    // row sums of the f16 probabilities (the values P V uses)
    u32 h0 = hadd2(hadd2(hadd2(pa[0][0], pa[0][2]), hadd2(pa[1][0], pa[1][2])), hadd2(hadd2(pa[2][0], pa[2][2]), hadd2(pa[3][0], pa[3][2])));
    u32 h1 = hadd2(hadd2(hadd2(pa[0][1], pa[0][3]), hadd2(pa[1][1], pa[1][3])), hadd2(hadd2(pa[2][1], pa[2][3]), hadd2(pa[3][1], pa[3][3])));
    st.l[0] = st.l[0] * a0 + (h2f_lo(h0) + h2f_hi(h0));
    st.l[1] = st.l[1] * a1 + (h2f_lo(h1) + h2f_hi(h1));
    if (!__all_sync(0xffffffff, (a0 == 1.f) & (a1 == 1.f))) {
#pragma unroll
        for (int j = 0; j < 9; ++j) {
            o[j * 4 + 0] *= a0; o[j * 4 + 1] *= a0;
            o[j * 4 + 2] *= a1; o[j * 4 + 3] *= a1;
        }
    }
}

// The same with E4M3 P (A fragments of the two k32 steps of P V): register r of step k holds row r0 (r even) or
// r1 (r odd), score columns 32 k + 16 (r / 2) + {2q, 2q + 1, 8 + 2q, 9 + 2q} (q = lane % 4): positions 4q .. 4q + 3
// of V^T as built by the transpose.
__device__ __forceinline__ u32 h2_to_e4m3x4(u32 a, u32 b) {
    unsigned short x, y;
    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(x) : "r"(a));
    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(y) : "r"(b));
    return (u32)x | ((u32)y << 16);
}
// Exact online softmax of a cached tile with E4M3 P against the running max (P in [0, 2^PSH]); the row sums come
// out of P V (the ones rows of V^T), so only the max is reduced here. O (with its row-sum columns) and the new
// tokens' partial sums st.l are rescaled when some row's max grew.
__device__ __forceinline__ void softmax_tile8(float (&s)[32], Soft& st, float (&o)[36], float f, u32 (&p8)[2][4]) {
    float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        mx0 = fmaxf(mx0, fmaxf(s[j * 4 + 0], s[j * 4 + 1]));
        mx1 = fmaxf(mx1, fmaxf(s[j * 4 + 2], s[j * 4 + 3]));
    }
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 1));
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 2));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 1));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 2));
    const float mn0 = fmaxf(st.m[0], mx0 * f), mn1 = fmaxf(st.m[1], mx1 * f);
    float mu0 = (mn0 == -INFINITY) ? 0.f : mn0, mu1 = (mn1 == -INFINITY) ? 0.f : mn1;
    const float a0 = ex2(st.m[0] - mu0), a1 = ex2(st.m[1] - mu1);
    st.m[0] = mn0; st.m[1] = mn1;
    if (!__all_sync(0xffffffff, (a0 == 1.f) & (a1 == 1.f))) {
#pragma unroll
        for (int j = 0; j < 9; ++j) {
            o[j * 4 + 0] *= a0; o[j * 4 + 1] *= a0;
            o[j * 4 + 2] *= a1; o[j * 4 + 3] *= a1;
        }
        st.l[0] *= a0; st.l[1] *= a1;
    }
    mu0 -= PSH; mu1 -= PSH;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        s[j * 4 + 0] = ex2(fmaf(s[j * 4 + 0], f, -mu0));
        s[j * 4 + 1] = ex2(fmaf(s[j * 4 + 1], f, -mu0));
        s[j * 4 + 2] = ex2(fmaf(s[j * 4 + 2], f, -mu1));
        s[j * 4 + 3] = ex2(fmaf(s[j * 4 + 3], f, -mu1));
    }
    // register r of k32 step k: row r0 (r even) / r1 (r odd), score column blocks j = 4k + 2 (r / 2) and j + 1
#pragma unroll
    for (int k = 0; k < 2; ++k)
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int j = 4 * k + 2 * (r >> 1), e = (r & 1) * 2;
            p8[k][r] = (u32)f2e4m3x2(s[j * 4 + e], s[j * 4 + e + 1]) | ((u32)f2e4m3x2(s[(j + 1) * 4 + e], s[(j + 1) * 4 + e + 1]) << 16);
        }
}
// The same over a pair of 64-token tiles (sa: columns 0..63, sb: 64..127): one max and one rescale per 128
// columns; p8[k] for k32 steps 0, 1 come from sa, 2, 3 from sb.
__device__ __forceinline__ void softmax_tile8x2(float (&sa)[32], float (&sb)[32], Soft& st, float (&o)[36], float f, u32 (&p8)[4][4]) {
    float mx0 = fmaxf(sa[0], sa[1]), mx1 = fmaxf(sa[2], sa[3]);
    mx0 = fmaxf(mx0, fmaxf(sb[0], sb[1])); mx1 = fmaxf(mx1, fmaxf(sb[2], sb[3]));
#pragma unroll
    for (int j = 1; j < 8; ++j) {
        mx0 = fmaxf(mx0, fmaxf(fmaxf(sa[j * 4 + 0], sa[j * 4 + 1]), fmaxf(sb[j * 4 + 0], sb[j * 4 + 1])));
        mx1 = fmaxf(mx1, fmaxf(fmaxf(sa[j * 4 + 2], sa[j * 4 + 3]), fmaxf(sb[j * 4 + 2], sb[j * 4 + 3])));
    }
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 1));
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 2));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 1));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 2));
    const float mn0 = fmaxf(st.m[0], mx0 * f), mn1 = fmaxf(st.m[1], mx1 * f);
    float mu0 = (mn0 == -INFINITY) ? 0.f : mn0, mu1 = (mn1 == -INFINITY) ? 0.f : mn1;
    const float a0 = ex2(st.m[0] - mu0), a1 = ex2(st.m[1] - mu1);
    st.m[0] = mn0; st.m[1] = mn1;
    if (!__all_sync(0xffffffff, (a0 == 1.f) & (a1 == 1.f))) {
#pragma unroll
        for (int j = 0; j < 9; ++j) {
            o[j * 4 + 0] *= a0; o[j * 4 + 1] *= a0;
            o[j * 4 + 2] *= a1; o[j * 4 + 3] *= a1;
        }
        
    }
    mu0 -= PSH; mu1 -= PSH;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        sa[j * 4 + 0] = ex2(fmaf(sa[j * 4 + 0], f, -mu0));
        sa[j * 4 + 1] = ex2(fmaf(sa[j * 4 + 1], f, -mu0));
        sa[j * 4 + 2] = ex2(fmaf(sa[j * 4 + 2], f, -mu1));
        sa[j * 4 + 3] = ex2(fmaf(sa[j * 4 + 3], f, -mu1));
        sb[j * 4 + 0] = ex2(fmaf(sb[j * 4 + 0], f, -mu0));
        sb[j * 4 + 1] = ex2(fmaf(sb[j * 4 + 1], f, -mu0));
        sb[j * 4 + 2] = ex2(fmaf(sb[j * 4 + 2], f, -mu1));
        sb[j * 4 + 3] = ex2(fmaf(sb[j * 4 + 3], f, -mu1));
    }
#pragma unroll
    for (int k = 0; k < 2; ++k)
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int j = 4 * k + 2 * (r >> 1), e = (r & 1) * 2;
            p8[k][r] = (u32)f2e4m3x2(sa[j * 4 + e], sa[j * 4 + e + 1]) | ((u32)f2e4m3x2(sa[(j + 1) * 4 + e], sa[(j + 1) * 4 + e + 1]) << 16);
            p8[2 + k][r] = (u32)f2e4m3x2(sb[j * 4 + e], sb[j * 4 + e + 1]) | ((u32)f2e4m3x2(sb[(j + 1) * 4 + e], sb[(j + 1) * 4 + e + 1]) << 16);
        }
}
// row maxima on f16x2-packed scores (pack + 3-input packed max): one F2FP per 2 and one VHMNMX per 4 elements, one
// shuffle pair for both rows. Saturated packs (scores beyond +-65504: kv_scale << 1) fall back to the f32 tree below.
__device__ __forceinline__ u32 f2h2sat(float lo, float hi) {
    u32 r; asm("cvt.rn.satfinite.f16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo)); return r;
}
__device__ __forceinline__ u32 hmax2(u32 a, u32 b) { u32 r; asm("max.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(b)); return r; }
__device__ __forceinline__ void rowmax8x2(const float (&sa)[32], const float (&sb)[32], float& mx0, float& mx1);
__device__ __forceinline__ void rowmax8x2h(const float (&sa)[32], const float (&sb)[32], float& mx0, float& mx1) {
    u32 a0 = f2h2sat(sa[0], sa[1]), a1 = f2h2sat(sa[2], sa[3]), b0 = f2h2sat(sb[0], sb[1]), b1 = f2h2sat(sb[2], sb[3]);
#pragma unroll
    for (int j = 1; j < 7; j += 2) {   // (column blocks j, j + 1; chained pairs: ptxas fuses them into 3-input VHMNMX)
        a0 = hmax2(hmax2(a0, f2h2sat(sa[j * 4 + 0], sa[j * 4 + 1])), f2h2sat(sa[j * 4 + 4], sa[j * 4 + 5]));
        b0 = hmax2(hmax2(b0, f2h2sat(sb[j * 4 + 0], sb[j * 4 + 1])), f2h2sat(sb[j * 4 + 4], sb[j * 4 + 5]));
        a1 = hmax2(hmax2(a1, f2h2sat(sa[j * 4 + 2], sa[j * 4 + 3])), f2h2sat(sa[j * 4 + 6], sa[j * 4 + 7]));
        b1 = hmax2(hmax2(b1, f2h2sat(sb[j * 4 + 2], sb[j * 4 + 3])), f2h2sat(sb[j * 4 + 6], sb[j * 4 + 7]));
    }
    a0 = hmax2(a0, f2h2sat(sa[28], sa[29])); b0 = hmax2(b0, f2h2sat(sb[28], sb[29]));   // (column block 7)
    a1 = hmax2(a1, f2h2sat(sa[30], sa[31])); b1 = hmax2(b1, f2h2sat(sb[30], sb[31]));
    const u32 r0 = hmax2(a0, b0), r1 = hmax2(a1, b1);
    // (lo, hi) = (row r0, row r1): max of each register's two halves, both rows in one register
    u32 r = hmax2(__byte_perm(r0, r1, 0x5410u), __byte_perm(r0, r1, 0x7632u));
    r = hmax2(r, __shfl_xor_sync(0xffffffff, r, 1));
    r = hmax2(r, __shfl_xor_sync(0xffffffff, r, 2));
    // saturated (+-65504 in either row; -inf of fully masked rows is exact): the exact f32 tree
    if (__any_sync(0xffffffff, ((r & 0x7fffu) == 0x7bffu) | ((r & 0x7fff0000u) == 0x7bff0000u))) {
        rowmax8x2(sa, sb, mx0, mx1);
        return;
    }
    mx0 = h2f_lo(r); mx1 = h2f_hi(r);
}
// softmax_tile8x2 in two parts: the row maxima of the 128 columns (thread-local, then over the quad) ...
__device__ __forceinline__ void rowmax8x2(const float (&sa)[32], const float (&sb)[32], float& mx0, float& mx1) {
    mx0 = fmaxf(sa[0], sa[1]); mx1 = fmaxf(sa[2], sa[3]);
    mx0 = fmaxf(mx0, fmaxf(sb[0], sb[1])); mx1 = fmaxf(mx1, fmaxf(sb[2], sb[3]));
#pragma unroll
    for (int j = 1; j < 8; ++j) {
        mx0 = fmaxf(mx0, fmaxf(fmaxf(sa[j * 4 + 0], sa[j * 4 + 1]), fmaxf(sb[j * 4 + 0], sb[j * 4 + 1])));
        mx1 = fmaxf(mx1, fmaxf(fmaxf(sa[j * 4 + 2], sa[j * 4 + 3]), fmaxf(sb[j * 4 + 2], sb[j * 4 + 3])));
    }
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 1));
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 2));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 1));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 2));
}
// ... and the rescale / exponentials / E4M3 P
__device__ __forceinline__ void softexp8x2(float (&sa)[32], float (&sb)[32], Soft& st, float (&o)[36], float f, u32 (&p8)[4][4], float mx0, float mx1) {
    const float mn0 = fmaxf(st.m[0], mx0 * f), mn1 = fmaxf(st.m[1], mx1 * f);
    float mu0 = (mn0 == -INFINITY) ? 0.f : mn0, mu1 = (mn1 == -INFINITY) ? 0.f : mn1;
    const float a0 = ex2(st.m[0] - mu0), a1 = ex2(st.m[1] - mu1);
    st.m[0] = mn0; st.m[1] = mn1;
    if (!__all_sync(0xffffffff, (a0 == 1.f) & (a1 == 1.f))) {
#pragma unroll
        for (int j = 0; j < 9; ++j) {
            o[j * 4 + 0] *= a0; o[j * 4 + 1] *= a0;
            o[j * 4 + 2] *= a1; o[j * 4 + 3] *= a1;
        }
    }
    mu0 -= PSH; mu1 -= PSH;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        sa[j * 4 + 0] = ex2(fmaf(sa[j * 4 + 0], f, -mu0));
        sa[j * 4 + 1] = ex2(fmaf(sa[j * 4 + 1], f, -mu0));
        sa[j * 4 + 2] = ex2(fmaf(sa[j * 4 + 2], f, -mu1));
        sa[j * 4 + 3] = ex2(fmaf(sa[j * 4 + 3], f, -mu1));
        sb[j * 4 + 0] = ex2(fmaf(sb[j * 4 + 0], f, -mu0));
        sb[j * 4 + 1] = ex2(fmaf(sb[j * 4 + 1], f, -mu0));
        sb[j * 4 + 2] = ex2(fmaf(sb[j * 4 + 2], f, -mu1));
        sb[j * 4 + 3] = ex2(fmaf(sb[j * 4 + 3], f, -mu1));
    }
#pragma unroll
    for (int k = 0; k < 2; ++k)
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int j = 4 * k + 2 * (r >> 1), e = (r & 1) * 2;
            p8[k][r] = (u32)f2e4m3x2(sa[j * 4 + e], sa[j * 4 + e + 1]) | ((u32)f2e4m3x2(sa[(j + 1) * 4 + e], sa[(j + 1) * 4 + e + 1]) << 16);
            p8[2 + k][r] = (u32)f2e4m3x2(sb[j * 4 + e], sb[j * 4 + e + 1]) | ((u32)f2e4m3x2(sb[(j + 1) * 4 + e], sb[(j + 1) * 4 + e + 1]) << 16);
        }
}
__device__ __forceinline__ u32 prmt(u32 a, u32 b, u32 sel) {
    u32 d; asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(b), "r"(sel)); return d;
}
__device__ __forceinline__ void ldsm_x4_t(u32& r0, u32& r1, u32& r2, u32& r3, u32 addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr) : "memory");
}
__device__ __forceinline__ void stsm_x4(u32 addr, u32 r0, u32 r1, u32 r2, u32 r3) {
    asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};\n"
                 :: "r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}

#ifndef STALE
#define STALE 1
#endif
// Fast path: p = 2^(s f - m) against the running row max m, kept as is (no row max, no rescale; p above 1 is fine
// in f16 / f32). Returns false when some row of the warp may have outgrown m (a thread's f16 partial row sum above
// 2^14, or not finite, e.g. m = -inf before a segment's first tile); the scores are then recomputed (requk) and the
// exact softmax runs.
__device__ __forceinline__ bool softmax_fast(const float (&s)[32], Soft& st, float f, u32 (&pa)[4][4]) {
    const float m0 = st.m[0], m1 = st.m[1];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float p0 = ex2(fmaf(s[j * 4 + 0], f, -m0));
        const float p1 = ex2(fmaf(s[j * 4 + 1], f, -m0));
        const float p2 = ex2(fmaf(s[j * 4 + 2], f, -m1));
        const float p3 = ex2(fmaf(s[j * 4 + 3], f, -m1));
        pa[j >> 1][(j & 1) * 2 + 0] = f2_to_f16x2(p0, p1);
        pa[j >> 1][(j & 1) * 2 + 1] = f2_to_f16x2(p2, p3);
    }
    u32 h0 = hadd2(hadd2(hadd2(pa[0][0], pa[0][2]), hadd2(pa[1][0], pa[1][2])), hadd2(hadd2(pa[2][0], pa[2][2]), hadd2(pa[3][0], pa[3][2])));
    u32 h1 = hadd2(hadd2(hadd2(pa[0][1], pa[0][3]), hadd2(pa[1][1], pa[1][3])), hadd2(hadd2(pa[2][1], pa[2][3]), hadd2(pa[3][1], pa[3][3])));
    const float s0 = h2f_lo(h0) + h2f_hi(h0), s1 = h2f_lo(h1) + h2f_hi(h1);
    if (!__all_sync(0xffffffff, (s0 <= 16384.f) & (s1 <= 16384.f))) return false;
    st.l[0] += s0; st.l[1] += s1;
    return true;
}
// the same with the decision taken over the whole warpgroup (named barrier `bar`, 128 threads): either every warp
// keeps its fast-path P or every warp redoes the tile
// ping-pong of the two consumer warpgroups over the tensor core: warpgroup w runs its GEMM phase (P V of a tile,
// then QK of the next) between bar.sync 4 + w and bar.arrive 4 + (1 - w), so one warpgroup's softmax overlaps the
// other's GEMMs
#ifndef NOPP
#define NOPP 1
#endif
__device__ __forceinline__ void pp_sync(int wg) { if (!NOPP) asm volatile("bar.sync %0, 256;\n" :: "r"(4 + wg) : "memory"); }
__device__ __forceinline__ void pp_arrive(int wg) { if (!NOPP) asm volatile("bar.arrive %0, 256;\n" :: "r"(5 - wg) : "memory"); }
__device__ __forceinline__ bool softmax_fast_wg(const float (&s)[32], Soft& st, float f, u32 (&pa)[4][4], int bar) {
    const float m0 = st.m[0], m1 = st.m[1];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float p0 = ex2(fmaf(s[j * 4 + 0], f, -m0));
        const float p1 = ex2(fmaf(s[j * 4 + 1], f, -m0));
        const float p2 = ex2(fmaf(s[j * 4 + 2], f, -m1));
        const float p3 = ex2(fmaf(s[j * 4 + 3], f, -m1));
        pa[j >> 1][(j & 1) * 2 + 0] = f2_to_f16x2(p0, p1);
        pa[j >> 1][(j & 1) * 2 + 1] = f2_to_f16x2(p2, p3);
    }
    u32 h0 = hadd2(hadd2(hadd2(pa[0][0], pa[0][2]), hadd2(pa[1][0], pa[1][2])), hadd2(hadd2(pa[2][0], pa[2][2]), hadd2(pa[3][0], pa[3][2])));
    u32 h1 = hadd2(hadd2(hadd2(pa[0][1], pa[0][3]), hadd2(pa[1][1], pa[1][3])), hadd2(hadd2(pa[2][1], pa[2][3]), hadd2(pa[3][1], pa[3][3])));
    const float s0 = h2f_lo(h0) + h2f_hi(h0), s1 = h2f_lo(h1) + h2f_hi(h1);
    const int okp = (s0 <= 16384.f) & (s1 <= 16384.f);
    int ok;
    asm volatile("{\n.reg .pred p, q;\nsetp.ne.b32 p, %1, 0;\nbar.red.and.pred q, %2, 128, p;\nselp.b32 %0, 1, 0, q;\n}\n"
                 : "=r"(ok) : "r"(okp), "r"(bar) : "memory");
    if (!ok) return false;
    st.l[0] += s0; st.l[1] += s1;
    return true;
}
__device__ __forceinline__ void ldsm_x4(u32& r0, u32& r1, u32& r2, u32& r3, u32 addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr) : "memory");
}
__device__ __forceinline__ void mma_e4m3(float* d, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// This warp's 16 rows of S, in the wgmma accumulator layout (which matches mma.sync's per n-tile), recomputed
// with per-warp mma.sync from the head's K tile (smem row = score column, as the wgmma reads it); the query
// fragments double as mma.sync A fragments (rows r0 / r1, k halves).
__device__ __forceinline__ void requk(float (&s)[32], const u32 (&qa)[2][4], u32 kbase, int lane) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        s[j * 4 + 0] = s[j * 4 + 1] = s[j * 4 + 2] = s[j * 4 + 3] = 0.f;
        u32 b0, b1, b2, b3;
        const int r = 8 * j + (lane & 7);
        ldsm_x4(b0, b1, b2, b3, kbase + ksw_off(r, lane >> 3));
        mma_e4m3(&s[j * 4], qa[0][0], qa[0][1], qa[0][2], qa[0][3], b0, b1);
        mma_e4m3(&s[j * 4], qa[1][0], qa[1][1], qa[1][2], qa[1][3], b2, b3);
    }
}

// Unit u's attended cached tokens [lo, seq) and its share n = seq - lo + 1 of the concatenation.
__device__ __forceinline__ int unit_seq(const Params& P, int u) { return P.seq_lens[u / (P.HKV / 2)]; }
#ifndef NHPV
#define NHPV 1           // head pairs sharing one share slot (virtual CTA = slot x NHPV + head pair); 1: shares over units
#endif
// share-split unit r (a unit for NHPV = 1, a request for NHPV = NHP): its sequence length
__device__ __forceinline__ int ru_seq(const Params& P, int r) { return P.seq_lens[(r * NHPV) / (P.HKV / 2)]; }
__device__ __forceinline__ int unit_lo(const Params& P, int seq) { return P.window > 0 ? max(seq - P.window + 1, 0) : 0; }
// Warp-cooperative scan over the units: total of all shares, and the unit containing global position g with
// its start (u = U if g is past the end). Every lane gets the results.
__device__ __forceinline__ void find_unit(const Params& P, int g, int& u, int& ustart, int& total) {
    const int lane = threadIdx.x & 31;
    int base = 0;
    u = P.U / NHPV; ustart = 0;
    bool found = false;
    for (int c0 = 0; c0 < P.U / NHPV; c0 += 32) {
        const int uu = c0 + lane;
        int n = 0;
        if (uu < P.U / NHPV) { const int sq = ru_seq(P, uu); n = ((sq - (unit_lo(P, sq) & ~63) + 63) & ~63) + NEWW; }
        int x = n;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) { const int y = __shfl_up_sync(0xffffffff, x, o); if (lane >= o) x += y; }
        const int excl = base + x - n;
        const unsigned m = __ballot_sync(0xffffffff, n > 0 && g >= excl && g < excl + n);
        if (!found && m) { const int src = __ffs(m) - 1; u = c0 + src; ustart = __shfl_sync(0xffffffff, excl, src); found = true; }
        base += __shfl_sync(0xffffffff, x, 31);
    }
    total = base;
}
__device__ __forceinline__ void mbar_init(u64* b, int cnt) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(smem_u32(b)), "r"(cnt));
}
__device__ __forceinline__ void mbar_arrive(u64* b) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(smem_u32(b)) : "memory");
}
__device__ __forceinline__ void mbar_wait(u64* b, u32 parity) {
    asm volatile("{\n.reg .pred p;\nWAIT_%=: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra WAIT_%=;\n}\n"
                 :: "r"(smem_u32(b)), "r"(parity) : "memory");
}
__device__ __forceinline__ void cp_arrive_noinc(u64* b) {
    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" :: "r"(smem_u32(b)) : "memory");
}


// softexp8x2 with the warp vote first: the alpha exponentials and the O rescale only when some row's max grew
template <bool skipb = false>
__device__ __forceinline__ void softexp8x2v(float (&sa)[32], float (&sb)[32], Soft& st, float (&o)[36], float f, u32 (&p8)[4][4], float mx0, float mx1) {
    const float mn0 = fmaxf(st.m[0], mx0 * f), mn1 = fmaxf(st.m[1], mx1 * f);
    if (!__all_sync(0xffffffff, (mx0 * f <= st.m[0] + RTAU) & (mx1 * f <= st.m[1] + RTAU))) {
        const float a0 = ex2(st.m[0] - mn0), a1 = ex2(st.m[1] - mn1);
#pragma unroll
        for (int j = 0; j < 9; ++j) {
            o[j * 4 + 0] *= a0; o[j * 4 + 1] *= a0;
            o[j * 4 + 2] *= a1; o[j * 4 + 3] *= a1;
        }
        st.m[0] = mn0; st.m[1] = mn1;
    }
    // (a row with no valid score yet keeps m = -inf: its exponent base must stay finite)
    const float mu0 = (st.m[0] == -INFINITY ? 0.f : st.m[0]) - PSH, mu1 = (st.m[1] == -INFINITY ? 0.f : st.m[1]) - PSH;
    // (the fold: F2 = f 2^-139 = n 2^-149 exactly, C_row = 14746 2^-149 - mu 2^-139)
    float F2, C0, C1;
    asm("mul.rn.f32 %0, %1, 0f00000400;" : "=f"(F2) : "f"(f));
    asm("fma.rn.f32 %0, %1, 0f80000400, 0f0000399A;" : "=f"(C0) : "f"(mu0));
    asm("fma.rn.f32 %0, %1, 0f80000400, 0f0000399A;" : "=f"(C1) : "f"(mu1));
    // P register (kk, r): row r0 (r even) / r1 (r odd), columns of blocks j, j + 1 (j = 4 (kk % 2) + 2 (r / 2)) of
    // sa (kk < 2) / sb; registers whose bit kk * 4 + r of EMASK_WC is set use the MUFU-free sequence
#pragma unroll
    for (int k = 0; k < 2; ++k)
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int j = 4 * k + 2 * (r >> 1), e = (r & 1) * 2;
            const float mu = e ? mu1 : mu0, Cr = e ? C1 : C0;
            p8[k][r] = pexp4((EMASK_WC >> (k * 4 + r)) & 1, sa[j * 4 + e], sa[j * 4 + e + 1], sa[(j + 1) * 4 + e], sa[(j + 1) * 4 + e + 1], f, mu, F2, Cr);
            p8[2 + k][r] = skipb ? 0u : pexp4((EMASK_WC >> (8 + k * 4 + r)) & 1, sb[j * 4 + e], sb[j * 4 + e + 1], sb[(j + 1) * 4 + e], sb[(j + 1) * 4 + e + 1], f, mu, F2, Cr);
        }
}

// ============================================================================================================
// wide_c2: verify attention for full layers with 128 score columns per softmax and four consumer warpgroups per SM:
// two CTAs per SM of 256 threads (warpgroup w = KV head 2 hp + w), no producer warpgroup - every thread issues its
// share of the K/V gathers (cp.async, whole 128-byte rows of both heads, 128B swizzle) a few tiles ahead, from its
// softmax phase. The CTA's work is a stream of 64-token tiles over its segments (segment table built at entry);
// page-table entries are staged into shared memory by cp.async in blocks of 4 tiles (own mbarriers). Tiles are
// consumed in pairs (one max / rescale per 128 columns); P V on FP8 with V^T and tensor-core row sums as wide_bal.
#ifndef SEGMAX
#define SEGMAX 64        // segments per CTA (the host passes the number of units)
#endif
struct SegE { int k0; int u; int start; int end; };   // first stream tile, unit (bit 31: ends the unit), [start, end)
// The stream is consumed in pairs of tiles (a segment's tile count is padded to even: the padding tile is all
// masked, its rows zero-filled); pair q lives in ring slot q % 2 (tiles 2 (q % 2), 2 (q % 2) + 1 of k / v).
#ifndef NTL
#define NTL 5            // K / V tile slots (64 tokens each); tile k of the stream lives in slot k % NTL
#endif
#ifndef PTA
#define PTA 5            // page entries staged this many pairs ahead (8 buffers)
#endif
#ifndef NPMAX
#define NPMAX 512        // pairs per team staged in the prologue (the host routes larger teams elsewhere)
#endif
struct CSmem {
    u64 full[2];                                    // pair slot loaded (2 arrivals: the pair's two expect-tx lanes)
    u64 empty[2];                                   // pair slot released by both warpgroups (256)
    u64 ptready, tdready;                           // all page entries / TMA descriptors staged (128 each: warpgroup 0)
    int nseg, ntot;
    alignas(16) SegE seg[SEGMAX + 1];
    alignas(16) int segx[SEGMAX + 1][2];            // segment's unit: its stream start, its token count
    alignas(16) int ptb[2 * NPMAX];                 // page entry of stream tile k
    alignas(16) int tdx[2 * NPMAX];                 // its TMA descriptor: x | (row offset in the page) << 16, -1: none
    alignas(1024) unsigned char k[NTL][2 * KH];     // 64 tokens x 128 B (both heads), 128B swizzle
    alignas(1024) unsigned char v[NTL][2 * KH];
    alignas(1024) unsigned char q[2][64 * 64];
    alignas(1024) unsigned char vt[2][2][VTB];
};

struct __align__(64) TMap { u64 d[16]; };
#ifndef SKIPB
#define SKIPB 0          // skip a segment's padding tile (V^T, exponentials) in its last pair (host: short page tables)
#endif
__device__ __forceinline__ void mbar_arrive_expect_tx(u64* b, u32 bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(smem_u32(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void tma2d(void* dst, const TMap* tm, int x, int y, u64* bar) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n"
                 :: "r"(smem_u32(dst)), "l"((u64)tm), "r"(x), "r"(y), "r"(smem_u32(bar)) : "memory");
}
// wide_c2p: wide_c2 on whole-page K / V tiles (page size a multiple of 64): one page entry per 64-token tile, the pair's
// pages by 2-D TMA (tensor maps tmK / tmV over the pools as [rows, HKV * 64 B], box 64 rows x 128 B, 128B swizzle)
__device__ __forceinline__ void pp_sync_t(int team, int w) { }   // (NOPP: no ping-pong between a team's warpgroups)
__device__ __forceinline__ void pp_arrive_t(int team, int w) { }
// wide_c2t: wide_c2p folded into one CTA of 512 threads per SM - two teams of two warpgroups, each team one former CTA
// (virtual CTA 2 blockIdx + team: its own share, ring, barriers, segment table, query and V^T buffers)
extern "C" __global__ void __launch_bounds__(512, 1) wide_c2t(const __grid_constant__ TMap tmK, const __grid_constant__ TMap tmV, Params P) {
    extern __shared__ __align__(1024) unsigned char smem_raw[];
    unsigned char* base = smem_raw + ((1024 - (smem_u32(smem_raw) & 1023)) & 1023);
    const int team = __shfl_sync(0xffffffff, (int)threadIdx.x >> 8, 0);
    CSmem& sm = reinterpret_cast<CSmem*>(base)[team];
    // the two teams' shared unit: team 1's parked partial (O as f16 per thread, log2-sum-exp per row) and its barrier
    // (placed at the end of the dynamic shared memory; trap if the host's size leaves no room after the team structs)
    u32 dsz; asm("mov.u32 %0, %%dynamic_smem_size;" : "=r"(dsz));
    u32* xo = reinterpret_cast<u32*>(smem_raw + ((dsz - (2 * 16 * 128 * 4 + 2 * 2 * 128 * 4 + 16)) & ~15u));   // [wg][16][128]
    if (reinterpret_cast<unsigned char*>(xo) < base + 2 * sizeof(CSmem)) __trap();
    float* xl = reinterpret_cast<float*>(xo + 2 * 16 * 128);              // [wg][2][128]
    u64* xready = reinterpret_cast<u64*>(xl + 2 * 2 * 128);
    if (threadIdx.x == 0) { mbar_init(xready, 256); asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory"); }
    asm volatile("bar.sync 12, 512;\n" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;\n" ::);
    const int tid = threadIdx.x & 255;             // (team-local)
    const int G = P.HQ / P.HKV;
    const int L = P.L;
    const int NHP = P.HKV / 2;
    const int QKVW = (2 * P.HQ + 2 * P.HKV) * D;
    const int c = 2 * blockIdx.x + team;           // virtual CTA
    const int cs = c / NHPV, chp = c % NHPV;       // its share slot and head pair in the slot (NHPV = 1: c, 0)
    int u0, us0, total;
    find_unit(P, 0, u0, us0, total);
    const int per = (((total + P.P / NHPV - 1) / (P.P / NHPV)) + 63) & ~63;   // (whole tiles)
    const int g0 = cs * per;
    const int g1 = min(g0 + per, total);
    if (g0 >= g1) return;
    find_unit(P, g0, u0, us0, total);
    if (tid == 0) {
        for (int i = 0; i < 2; ++i) { mbar_init(&sm.full[i], 2); mbar_init(&sm.empty[i], 256); }   // (full: 2 expect-tx lanes)
        mbar_init(&sm.ptready, 128); mbar_init(&sm.tdready, 128);
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
        int k = 0, ns = 0, u = u0, ustart = us0;
        for (int g = g0; g < g1; ) {
            const int seq = ru_seq(P, u), lo = unit_lo(P, seq) & ~63, n = ((seq - lo + 63) & ~63) + NEWW;
            const int seg_end = min(g1, ustart + n);
            const int start = lo + (g - ustart), end = min(lo + (seg_end - ustart), seq);   // (start: page-aligned)
            const int nt = end > start ? (end - start + BN - 1) / BN : 0;
            sm.seg[ns].k0 = k; sm.seg[ns].u = (u * NHPV + chp) | ((seg_end == ustart + n) ? (int)0x80000000 : 0);
            sm.segx[ns][0] = ustart; sm.segx[ns][1] = n;
            sm.seg[ns].start = start; sm.seg[ns].end = end;
            k += (nt + 1) & ~1; ++ns;
            g = seg_end; ustart += n; ++u;
        }
        sm.seg[ns].k0 = k;
        sm.nseg = ns; sm.ntot = k;
    }
    asm volatile("bar.sync %0, 256;\n" :: "r"(10 + team) : "memory");   // (team sync)
    const int nseg = sm.nseg, NP = sm.ntot >> 1;

    // ---- loads. Warpgroup 0 stages the page-table entries of pair q (4 pairs ahead of its consumption) into buffer
    // q % 4: the cache row of each token, ~0 past its segment's end. Warpgroup 1 - the second of the ping-pong, so
    // the last to release a slot - gathers the K/V rows of pair q + 2 into the slot pair q just released
    // (cp.async, zero-filled rows for ~0): thread t takes rows lr + 16 i (i < 8: both tiles), 16-byte chunk lch.
    const int wg = __shfl_sync(0xffffffff, tid >> 7, 0);   // (broadcast: compiled as warp-uniform)
    const int t = tid & 127;
    const int lr = t >> 3, lch = t & 7;
    int lhint = 0, phint = 0;
    const u32 ldst = lr * 128 + ((lch ^ (lr & 7)) << 4);           // smem offset of row lr (row lr + 16 i: + 2048 i)
    auto stage_all = [&]() {                       // warpgroup 0: every tile's page entry (cp.async) and TMA descriptor
        int h = 0;
        for (int k = t; k < 2 * NP; k += 128) {
            while (sm.seg[h + 1].k0 <= k) ++h;
            const int su = sm.seg[h].u & 0x7fffffff;
            const int tok = sm.seg[h].start + (k - sm.seg[h].k0) * BN;
            const bool ok = tok < sm.seg[h].end;
            if (ok)
                asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n"
                             :: "r"(smem_u32(&sm.ptb[k])), "l"(P.page_table + (size_t)(su / NHP) * P.pt_stride + tok / P.page));
            sm.tdx[k] = ok ? ((su % NHP) * 128) | ((tok % P.page) << 16) : -1;
        }
        cp_arrive_noinc(&sm.ptready);
        mbar_arrive(&sm.tdready);
    };
    auto issue = [&](int k) {                      // warpgroup 1 (one lane): the K / V pages of stream tile k by TMA
        if (k >= 2 * NP) return;
        const int sl = (k >> 1) & 1;               // (pair k / 2 in pair slot (k / 2) % 2, tile k in slot k % 4)
        mbar_wait(&sm.ptready, 0); mbar_wait(&sm.tdready, 0);
        if (k >= NTL) mbar_wait(&sm.empty[sl], ((k >> 2) - 1) & 1);
        const int d = sm.tdx[k];
        if (d >= 0) {
            const int row = sm.ptb[k] * P.page + (d >> 16);
            mbar_arrive_expect_tx(&sm.full[sl], 2 * (2 * KH));
            tma2d(sm.k[k & 3], &tmK, d & 0xffff, row, &sm.full[sl]);
            tma2d(sm.v[k & 3], &tmV, d & 0xffff, row, &sm.full[sl]);
        } else {
            mbar_arrive(&sm.full[sl]);             // (a segment's padding tile: all masked, V rows zeroed)
        }
    };
    if (wg == 0) {
        stage_all();
        if (t < NTL) {                             // the first NTL tiles: lane k reads tile k's page entry directly (each pair slot
            if (t >= 2 * NP) { mbar_arrive(&sm.full[t >> 1]); } else {   // gets its 2 arrivals even past the stream's end)
            const int k = t;
            int h = 0;
            while (sm.seg[h + 1].k0 <= k) ++h;
            const int su = sm.seg[h].u & 0x7fffffff;
            const int tok = sm.seg[h].start + (k - sm.seg[h].k0) * BN;
            if (tok < sm.seg[h].end) {
                const int row = P.page_table[(size_t)(su / NHP) * P.pt_stride + tok / P.page] * P.page + tok % P.page;
                mbar_arrive_expect_tx(&sm.full[k >> 1], 2 * (2 * KH));
                tma2d(sm.k[k], &tmK, (su % NHP) * 128, row, &sm.full[k >> 1]);
                tma2d(sm.v[k], &tmV, (su % NHP) * 128, row, &sm.full[k >> 1]);
            } else {
                mbar_arrive(&sm.full[k >> 1]);
            }
            }
        }
    }

    // ---------------- consumers: warpgroup wg = KV head 2 hp + wg of each segment's unit
    if (wg == 1) pp_arrive_t(team, 1);   // warpgroup 0 goes first
    const int warp = t >> 5, lane = t & 31;
    const float ks = *P.k_scale, vs = *P.v_scale;
    const float f = (float)max(1, __float2int_rn(ks * P.qscale * 1024.f)) * (1.f / 1024.f);   // (the fold: f on the 2^-10 grid)
    const int r0 = warp * 16 + (lane >> 2), r1 = r0 + 8;
    const int j0 = r0 / G, j1 = r1 / G;
    const int cq = (lane & 3) * 4, cc = (lane & 3) * 2;
    const int M = 8 * L;
    const u32 kd_lo0 = ((smem_u32(sm.k[0]) + wg * 64) & 0x3FFFF) >> 4 | (1u << 16);
    const u32 kk_hi = (1024u >> 4) | (1u << 30);
    const u32 kd_hi = (512u >> 4) | (2u << 30);
    const u64 qd = ((u64)kd_hi << 32) | ((smem_u32(sm.q[wg]) & 0x3FFFF) >> 4 | (1u << 16));
    u16* v16 = reinterpret_cast<u16*>(sm.vt[wg][0]);
    const u64 vtd = ((u64)kd_hi << 32) | ((smem_u32(sm.vt[wg][0]) & 0x3FFFF) >> 4 | (1u << 16));
    const int lm = lane >> 3, lrr = lane & 7;
    const int vrow = 8 * lm + lrr;
    // per-thread parts of the V transpose addresses, kept in registers (opaque: not rematerialized from tid)
    u32 vt_src_t, vt_dst_t, selA;
    asm volatile("mov.b32 %0, %1;\n" : "=r"(vt_src_t) : "r"(vrow * 128 + (((4 * wg + warp) ^ (vrow & 7)) << 4)));
    const int vtdim = 16 * warp + 2 * lrr + ((lm & 1) ? (lrr < 4) : (lrr >= 4));
    asm volatile("mov.b32 %0, %1;\n" : "=r"(vt_dst_t) : "r"(vtdim * 64 + (((lm >> 1) ^ ((vtdim >> 1) & 3)) << 4)));
    asm volatile("mov.b32 %0, %1;\n" : "=r"(selA) : "r"((lane >> 2) < 4 ? 0x6420u : 0x7531u));
    const u32 vt_src0 = smem_u32(sm.v[0]) + vt_src_t, vt_dst0 = smem_u32(sm.vt[wg][0]) + vt_dst_t;
    if (SKIPB) for (int i = t; i < 64 * 64 / 16; i += 128)   // (V^T tiles zeroed once: a skipped padding tile's P = 0 meets finite bytes)
        *reinterpret_cast<uint4*>(sm.vt[wg][1] + i * 16) = make_uint4(0u, 0u, 0u, 0u);
    if (t < 64) *reinterpret_cast<uint4*>(sm.vt[wg][t >> 5] + 64 * 64 + (t & 31) * 16) = make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u);
    int gp = 0;   // stream pair being consumed
    for (int si = 0; si < nseg; ++si) {
        const int nt = sm.seg[si + 1].k0 - sm.seg[si].k0;   // (even)
        const int u = sm.seg[si].u & 0x7fffffff;
        const bool ends_unit = sm.seg[si].u < 0;
        const int start = sm.seg[si].start, end = sm.seg[si].end;
        const int seq = unit_seq(P, u), lo = unit_lo(P, seq);
        const int b = u / NHP, hp = u % NHP;
        const int kvh = hp * 2 + wg;
        // ---- queries (RMS norm, RoPE, FP8) as FP8 wgmma A fragments: k32 step ksx, a0: row r0,
        // k = 4*(lane%4)+0..3; a1: row r1; a2: row r0, k+16; a3: row r1, k+16
        {
            u32 qa[2][4];
            float qv[2][16];   // [row][k32 step*8 + half*4 + e]
#pragma unroll
            for (int rr = 0; rr < 2; ++rr) {
                const int r = rr ? r1 : r0;
                const u16* src = P.qkv + (size_t)(b * L + r / G) * QKVW + (size_t)(kvh * G + r % G) * D;
#pragma unroll
                for (int ksx = 0; ksx < 2; ++ksx)
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        uint2 raw = *reinterpret_cast<const uint2*>(src + ksx * 32 + h * 16 + cq);
                        qv[rr][ksx * 8 + h * 4 + 0] = bf16_to_f(raw.x & 0xffff);
                        qv[rr][ksx * 8 + h * 4 + 1] = bf16_to_f(raw.x >> 16);
                        qv[rr][ksx * 8 + h * 4 + 2] = bf16_to_f(raw.y & 0xffff);
                        qv[rr][ksx * 8 + h * 4 + 3] = bf16_to_f(raw.y >> 16);
                    }
            }
#pragma unroll
            for (int rr = 0; rr < 2; ++rr) {
                float ss = 0.f;
#pragma unroll
                for (int e = 0; e < 16; ++e) ss += qv[rr][e] * qv[rr][e];
                ss += __shfl_xor_sync(0xffffffff, ss, 1);
                ss += __shfl_xor_sync(0xffffffff, ss, 2);
                const float rs = rsqrtf(ss / D + 1e-5f);
                const float pos = (float)(seq + (rr ? j1 : j0));
#pragma unroll
                for (int ksx = 0; ksx < 2; ++ksx)
#pragma unroll
                    for (int h = 0; h < 2; ++h)
#pragma unroll
                        for (int e = 0; e < 4; e += 2) {
                            float x0 = qv[rr][ksx * 8 + h * 4 + e] * rs, x1 = qv[rr][ksx * 8 + h * 4 + e + 1] * rs;
                            if (P.has_rope) {
                                const int dim = ksx * 32 + h * 16 + cq + e;
                                float cs, sn; cos_sin(pos * P.inv_freq[dim >> 1], cs, sn);
                                const float y0 = x0 * cs - x1 * sn, y1 = x0 * sn + x1 * cs;
                                x0 = y0; x1 = y1;
                            }
                            qv[rr][ksx * 8 + h * 4 + e] = x0; qv[rr][ksx * 8 + h * 4 + e + 1] = x1;
                        }
            }
#pragma unroll
            for (int ksx = 0; ksx < 2; ++ksx)
#pragma unroll
                for (int h = 0; h < 2; ++h)
#pragma unroll
                    for (int rr = 0; rr < 2; ++rr) {
                        const float* v = &qv[rr][ksx * 8 + h * 4];
                        const float qc = (ks * P.qscale) / f;   // (the scale's residual, in the queries before FP8)
                        qa[ksx][h * 2 + rr] = (u32)f2e4m3x2(v[0] * qc, v[1] * qc) | ((u32)f2e4m3x2(v[2] * qc, v[3] * qc) << 16);
                    }
            // to shared memory (the QK GEMMs' A operand; the previous segment's GEMMs are complete)
#pragma unroll
            for (int ksx = 0; ksx < 2; ++ksx)
#pragma unroll
                for (int h = 0; h < 2; ++h)
#pragma unroll
                    for (int rr = 0; rr < 2; ++rr) {
                        const int kb = ksx * 32 + h * 16 + cq;
                        asm volatile("st.shared.b32 [%0], %1;\n" :: "r"(smem_u32(sm.q[wg]) + ksw_off(rr ? r1 : r0, kb >> 4) + (kb & 15)), "r"(qa[ksx][h * 2 + rr]) : "memory");
                    }
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        }
        float o[36];   // O and (columns 64..71) the cached tiles' row sums
#pragma unroll
        for (int i = 0; i < 36; ++i) o[i] = 0.f;
        Soft st; st.m[0] = st.m[1] = -INFINITY; st.l[0] = st.l[1] = 0.f;

        // ---- the block's new tokens (the segment that ends the unit): built, stored to the cache, attended
        if (ends_unit) {
            unsigned char* vn16 = reinterpret_cast<unsigned char*>(v16);   // 16 rows f16 swizzled (2 KB)
            unsigned char* kn = vn16 + 2048;                                 // 16 rows K-major SW64 (1 KB)
            // thread t < 8 L: token i = t / 8, dims (t % 8) * 8 .. + 7
            if (t < 8 * L) {
                const int i = t >> 3, d0 = (t & 7) * 8;
                const u16* src = P.qkv + (size_t)(b * L + i) * QKVW + (size_t)(P.HQ + kvh) * D;
                float kx[8], vx[8];
                const uint4 kr = *reinterpret_cast<const uint4*>(src + d0);
                const uint4 vr = *reinterpret_cast<const uint4*>(src + P.HKV * D + d0);
                const u32 kw[4] = {kr.x, kr.y, kr.z, kr.w}, vw[4] = {vr.x, vr.y, vr.z, vr.w};
                float ss = 0.f;
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    kx[2 * e] = bf16_to_f(kw[e] & 0xffff); kx[2 * e + 1] = bf16_to_f(kw[e] >> 16);
                    vx[2 * e] = bf16_to_f(vw[e] & 0xffff); vx[2 * e + 1] = bf16_to_f(vw[e] >> 16);
                    ss += kx[2 * e] * kx[2 * e] + kx[2 * e + 1] * kx[2 * e + 1];
                }
                ss += __shfl_xor_sync(0xffffffff, ss, 1);
                ss += __shfl_xor_sync(0xffffffff, ss, 2);
                ss += __shfl_xor_sync(0xffffffff, ss, 4);
                const float rs = rsqrtf(ss / D + 1e-5f);
                const float pos = (float)(seq + i);
#pragma unroll
                for (int e = 0; e < 8; e += 2) {
                    float x0 = kx[e] * rs, x1 = kx[e + 1] * rs;
                    if (P.has_rope) {
                        float cs, sn; cos_sin(pos * P.inv_freq[(d0 + e) >> 1], cs, sn);
                        const float y0 = x0 * cs - x1 * sn, y1 = x0 * sn + x1 * cs; x0 = y0; x1 = y1;
                    }
                    kx[e] = x0 / ks; kx[e + 1] = x1 / ks;
                }
                u32 k8[2], v8[2];
                k8[0] = (u32)f2e4m3x2(kx[0], kx[1]) | ((u32)f2e4m3x2(kx[2], kx[3]) << 16);
                k8[1] = (u32)f2e4m3x2(kx[4], kx[5]) | ((u32)f2e4m3x2(kx[6], kx[7]) << 16);
                v8[0] = (u32)f2e4m3x2(vx[0] / vs, vx[1] / vs) | ((u32)f2e4m3x2(vx[2] / vs, vx[3] / vs) << 16);
                v8[1] = (u32)f2e4m3x2(vx[4] / vs, vx[5] / vs) | ((u32)f2e4m3x2(vx[6] / vs, vx[7] / vs) << 16);
                const long long row = P.cache_loc[b * L + i];
                *reinterpret_cast<uint2*>(P.k_cache + row * (P.HKV * D) + kvh * D + d0) = make_uint2(k8[0], k8[1]);
                *reinterpret_cast<uint2*>(P.v_cache + row * (P.HKV * D) + kvh * D + d0) = make_uint2(v8[0], v8[1]);
                *reinterpret_cast<uint2*>(kn + ksw_off(i, d0 >> 4) + (d0 & 8)) = make_uint2(k8[0], k8[1]);
                uint4 vh;
                vh.x = e4m3x2_to_f16x2(v8[0] & 0xffff); vh.y = e4m3x2_to_f16x2(v8[0] >> 16);
                vh.z = e4m3x2_to_f16x2(v8[1] & 0xffff); vh.w = e4m3x2_to_f16x2(v8[1] >> 16);
                *reinterpret_cast<uint4*>(vn16 + v16_off(i, d0 >> 3)) = vh;
            }
            // zero rows L..15 of kn / vn16
            for (int idx = t; idx < (16 - L) * 8; idx += 128) {
                const int i = L + idx / 8, d0 = (idx % 8) * 8;
                *reinterpret_cast<uint2*>(kn + ksw_off(i, d0 >> 4) + (d0 & 8)) = make_uint2(0, 0);
                *reinterpret_cast<uint4*>(vn16 + v16_off(i, d0 >> 3)) = make_uint4(0, 0, 0, 0);
            }
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
            wg_bar(1 + 2 * team + wg);
            float s16[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) s16[i] = 0.f;
            const u32 kb = smem_u32(kn);
            wgmma_fence();
            wgmma_qk16_ss(s16, qd, make_desc_sw64(kb), 0);
            wgmma_qk16_ss(s16, qd + 2, make_desc_sw64(kb + 32), 1);
            wgmma_commit();
            wgmma_wait<0>();
            // token i (column) visible to row iff i <= j(row) (i < L follows)
            float s[32];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int col = 8 * j + cc;
                if (j < 2) {
                    s[j * 4 + 0] = (col <= j0) ? s16[j * 4 + 0] : -INFINITY;
                    s[j * 4 + 1] = (col + 1 <= j0) ? s16[j * 4 + 1] : -INFINITY;
                    s[j * 4 + 2] = (col <= j1) ? s16[j * 4 + 2] : -INFINITY;
                    s[j * 4 + 3] = (col + 1 <= j1) ? s16[j * 4 + 3] : -INFINITY;
                } else {
                    s[j * 4 + 0] = s[j * 4 + 1] = s[j * 4 + 2] = s[j * 4 + 3] = -INFINITY;
                }
            }
            u32 pa[4][4];
            softmax_tile(s, st, o, f, pa);
            wgmma_fence();
            wgmma_pv(o, pa[0], make_desc_sw128(smem_u32(vn16)));
            wgmma_commit();
            wgmma_wait<0>();
            wg_bar(1 + 2 * team + wg);   // the new tokens' buffer is the loop's converted-V buffer
            // the new tokens' partial row sums ride in the (duplicate) row-sum columns o[33] / o[35]
            o[33] += st.l[0]; o[35] += st.l[1];
        }

        // zero this warpgroup's head half of the V rows of tokens outside [lo, end) (a partial page: stale pool bytes
        // must not meet P = 0 as NaN), then sync the warpgroup before its transpose reads them
        auto vzero = [&](int tile, int tbase) {
            const int r = t >> 1, tok = tbase + r;
            if (tok >= end || tok < lo) {
                unsigned char* rowp = sm.v[tile] + r * 128;
#pragma unroll
                for (int cz = 0; cz < 2; ++cz) {
                    const int ch = 4 * wg + (t & 1) * 2 + cz;
                    *reinterpret_cast<uint4*>(rowp + ((ch ^ (r & 7)) << 4)) = make_uint4(0, 0, 0, 0);
                }
                asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");   // (before the TMA refills the slot)
            }
            wg_bar(1 + 2 * team + wg);
        };
        // ---- cached tiles in pairs (ping-pong of the two warpgroups over the tensor core, as wide_bal)
        if (nt > 0) {
            u32 pa[4][4];
#define VCONV(STG, VB)                                                                                              \
            {                                                                                                       \
                const u32 src = vt_src0 + (STG) * (2 * KH), dst = vt_dst0 + (VB), selB = selA ^ 0x1111u;           \
                u32 x0, x1, x2, x3, x4, x5, x6, x7;                                                                 \
                ldsm_x4_t(x0, x1, x2, x3, src);                                                                     \
                ldsm_x4_t(x4, x5, x6, x7, src + 32 * 128);                                                          \
                stsm_x4(dst, prmt(x0, x1, selA), prmt(x0, x1, selB), prmt(x2, x3, selA), prmt(x2, x3, selB));       \
                stsm_x4(dst ^ 32, prmt(x4, x5, selA), prmt(x4, x5, selB), prmt(x6, x7, selA), prmt(x6, x7, selB));  \
            }
#define TILE_MASK(S, TBASE)                                                                                            \
            {                                                                                                       \
                const int w0 = seq + j0 - P.window + 1, w1 = seq + j1 - P.window + 1;                               \
                _Pragma("unroll")                                                                                   \
                for (int j = 0; j < 8; ++j)                                                                         \
                    _Pragma("unroll")                                                                               \
                    for (int e = 0; e < 2; ++e) {                                                                   \
                        const int tok = (TBASE) + 8 * j + cc + e;                                          \
                        bool ok0 = tok < end, ok1 = tok < end;                                                      \
                        if (P.window > 0) { ok0 = ok0 && tok >= w0; ok1 = ok1 && tok >= w1; }                       \
                        if (!ok0) S[j * 4 + e] = -INFINITY;                                                         \
                        if (!ok1) S[j * 4 + 2 + e] = -INFINITY;                                                     \
                    }                                                                                               \
            }
            const int npair = nt >> 1;
            for (int ip = 0; ip < npair; ++ip, ++gp) {
                const int sA = (2 * gp) & 3, sB = sA + 1;
                if (ip == 0) {
                    mbar_wait(&sm.full[gp & 1], (gp >> 1) & 1);
                    pp_sync_t(team, wg);
                }
                float sa[32], sb[32];
                const u64 kdA = ((u64)kk_hi << 32) | (kd_lo0 + sA * ((2 * KH) >> 4));
                const u64 kdB = ((u64)kk_hi << 32) | (kd_lo0 + sB * ((2 * KH) >> 4));
                wgmma_fence();
                wgmma_qk_ss0(sa, qd, kdA);
                wgmma_qk_ss(sa, qd + 2, kdA + 2, 1);
                wgmma_qk_ss0(sb, qd, kdB);
                wgmma_qk_ss(sb, qd + 2, kdB + 2, 1);
                wgmma_commit();
                wgmma_wait<0>();
                pp_arrive_t(team, wg);
                const int tbA = start + 2 * ip * BN, tbB = tbA + BN;
                const bool skipb = SKIPB && tbB >= end;   // (tile B all padding: warpgroup-uniform; its P = 0, its V^T stale-finite)
                if (tbA + BN > end || (P.window > 0 && tbA < lo + L)) TILE_MASK(sa, tbA)
                if (tbB + BN > end || (P.window > 0 && tbB < lo + L)) TILE_MASK(sb, tbB)
                // V^T of both tiles (its load latency hidden by the row maxima), then the slot is free (K read by
                // the QK GEMMs, V converted)
                float mx0, mx1;
                if (tbA + BN > end || tbA < lo) vzero(sA, tbA);
                if (!skipb && (tbB + BN > end || tbB < lo)) vzero(sB, tbB);
                VCONV(sA, 0)
                rowmax8x2h(sa, sb, mx0, mx1);
                if (!skipb) VCONV(sB, VTB)
                mbar_arrive(&sm.empty[gp & 1]);
                if (wg == 0) { }
                else if (t == 0) issue(2 * gp + NTL);
                else if (t == 32) issue(2 * gp + NTL + 1);
                if (skipb) softexp8x2v<true>(sa, sb, st, o, f, pa, mx0, mx1);
                else softexp8x2v<false>(sa, sb, st, o, f, pa, mx0, mx1);
                asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
                if (NOPP) wg_bar(1 + 2 * team + wg);   // (else the ping-pong barrier, which all of this warpgroup's warps wait on, orders V^T)
                pp_sync_t(team, wg);
                wgmma_fence();
                wgmma_pv72(o, pa[0], vtd);
                wgmma_pv72(o, pa[1], vtd + 2);
                wgmma_pv72(o, pa[2], vtd + (VTB >> 4));
                wgmma_pv72(o, pa[3], vtd + (VTB >> 4) + 2);
                wgmma_commit();
                if (ip + 1 < npair) {
                    mbar_wait(&sm.full[(gp + 1) & 1], ((gp + 1) >> 1) & 1);
                }
                wgmma_wait<0>();
            }
#undef VCONV
#undef TILE_MASK
            pp_arrive_t(team, wg);
        }

        // ---- partial of this segment: normalized output and log2-sum-exp for rows r0, r1 (slot u + c)
        float l0 = o[33] - o[32], l1 = o[35] - o[34];
        l0 += __shfl_xor_sync(0xffffffff, l0, 1);
        l0 += __shfl_xor_sync(0xffffffff, l0, 2);
        l1 += __shfl_xor_sync(0xffffffff, l1, 1);
        l1 += __shfl_xor_sync(0xffffffff, l1, 2);
        l0 += o[32]; l1 += o[34];
        float inv0 = (l0 > 0.f) ? vs / l0 : 0.f, inv1 = (l1 > 0.f) ? vs / l1 : 0.f;
        float lse0 = (l0 > 0.f) ? st.m[0] + (__log2f(l0) - PSH) : -INFINITY;
        float lse1 = (l1 > 0.f) ? st.m[1] + (__log2f(l1) - PSH) : -INFINITY;
        // the unit both teams of this CTA cover (team 0's last segment, team 1's first): one partial for the CTA
        const int bnd = (2 * (int)blockIdx.x + 1) * per;
        const bool shared_u = NHPV == 1 && (team == 0 ? sm.segx[si][0] + sm.segx[si][1] > bnd : sm.segx[si][0] < bnd);
        if (shared_u && team == 1) {               // park it (O normalized, as f16), then release team 0
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                xo[(wg * 16 + 2 * j) * 128 + t] = f2_to_f16x2(o[j * 4 + 0] * inv0, o[j * 4 + 1] * inv0);
                xo[(wg * 16 + 2 * j + 1) * 128 + t] = f2_to_f16x2(o[j * 4 + 2] * inv1, o[j * 4 + 3] * inv1);
            }
            xl[(wg * 2) * 128 + t] = lse0; xl[(wg * 2 + 1) * 128 + t] = lse1;
            mbar_arrive(xready);
            continue;
        }
        float w0a = 1.f, w1a = 1.f, w0b = 0.f, w1b = 0.f, x0[16], x1[16];
        if (shared_u) {                            // team 0: combine with team 1's parked partial
            mbar_wait(xready, 0);
            const float lb0 = xl[(wg * 2) * 128 + t], lb1 = xl[(wg * 2 + 1) * 128 + t];
            const float n0 = fmaxf(lse0, lb0), n1 = fmaxf(lse1, lb1);
            const float u0 = (n0 == -INFINITY) ? 0.f : n0, u1 = (n1 == -INFINITY) ? 0.f : n1;
            w0a = ex2(lse0 - u0); w0b = ex2(lb0 - u0); w1a = ex2(lse1 - u1); w1b = ex2(lb1 - u1);
            const float d0 = w0a + w0b, d1 = w1a + w1b;
            lse0 = (d0 > 0.f) ? u0 + __log2f(d0) : -INFINITY; lse1 = (d1 > 0.f) ? u1 + __log2f(d1) : -INFINITY;
            const float r0i = (d0 > 0.f) ? 1.f / d0 : 0.f, r1i = (d1 > 0.f) ? 1.f / d1 : 0.f;
            w0a *= r0i; w0b *= r0i; w1a *= r1i; w1b *= r1i;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const u32 ha = xo[(wg * 16 + 2 * j) * 128 + t], hb = xo[(wg * 16 + 2 * j + 1) * 128 + t];
                x0[2 * j] = h2f_lo(ha); x0[2 * j + 1] = h2f_hi(ha); x1[2 * j] = h2f_lo(hb); x1[2 * j + 1] = h2f_hi(hb);
            }
        } else {
#pragma unroll
            for (int j = 0; j < 16; ++j) { x0[j] = 0.f; x1[j] = 0.f; }
        }
        // (CTA-level partial slots; NHPV > 1: (share slot + request) x NHPV + head pair, from special registers)
        const size_t slot = NHPV == 1 ? (size_t)(u + blockIdx.x) * 2 + wg
            : ((size_t)((2 * (int)blockIdx.x + ((int)threadIdx.x >> 8)) / NHPV + u / NHPV) * NHPV + u % NHPV) * 2 + wg;
        float* po0 = P.po + (slot * M + r0) * D;
        float* po1 = P.po + (slot * M + r1) * D;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            *reinterpret_cast<float2*>(po0 + 8 * j + cc) = make_float2(o[j * 4 + 0] * inv0 * w0a + x0[2 * j] * w0b, o[j * 4 + 1] * inv0 * w0a + x0[2 * j + 1] * w0b);
            *reinterpret_cast<float2*>(po1 + 8 * j + cc) = make_float2(o[j * 4 + 2] * inv1 * w1a + x1[2 * j] * w1b, o[j * 4 + 3] * inv1 * w1a + x1[2 * j + 1] * w1b);
        }
        if ((lane & 3) == 0) {
            P.plse[slot * M + r0] = lse0 == -INFINITY ? -INFINITY : lse0;
            P.plse[slot * M + r1] = lse1 == -INFINITY ? -INFINITY : lse1;
        }
    }
    // remaining loads (none are consumed: every issued tile belongs to this CTA's stream) - wait for them before exit
    cp_wait<0>();
    if (wg == 0) pp_sync_t(team, 0);
}
'''




CUDA_WS4_SRC = r'''

// (wide_i4 / wide_s4 share these helpers with wide_c2.)
// Verify attention for 8-token blocks. Work units are (request b, KV-head pair hp); unit u covers its attended
// cached tokens plus one slot for the block's new tokens, and the concatenation of all units is split evenly over
// the P CTAs, so a CTA may cover the end of one unit and the start of the next (segments). Each segment leaves a
// partial (normalized output and log2-sum-exp per query row) in slot u + c, merged by _merge_wide_kernel; the
// segment that reaches a unit's end also builds the block's new keys/values, stores them to the cache and
// attends to them (causally).
// Warps 0-3 / 4-7: consumer warpgroups for KV heads 2hp / 2hp + 1 with 64 query rows each (row r = block token
// r / 8, query head r % 8): QK^T on FP8 wgmma (queries in registers), P V on FP16 wgmma (P in registers, V
// converted to a swizzled FP16 tile). Warps 8-11: producer warpgroup gathering the 128-byte K/V rows of both heads
// with cp.async into an NST-stage ring (full/empty mbarriers). Two CTAs per SM: setmaxnreg moves registers from
// the producer (32) to the consumers (104).
#define INFINITY __int_as_float(0x7f800000)
typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;

#ifndef NST
#define NST 4            // ring stages
#endif
#ifndef MINB
#define MINB 2           // CTAs per SM
#endif
#ifndef CREG
#define CREG 104
#endif
#ifndef TP2
#define TP2 0            // cached tiles in pairs (128 columns per softmax; one CTA per SM, 224 consumer registers)
#endif
#ifndef PREG
#define PREG 32
#endif
#ifndef RTAU
#define RTAU 2.0f         // lazy rescale: a row may outgrow its running max by up to 2^RTAU
#endif
#ifndef PSH
#define PSH (8.f - RTAU) // P scale 2^PSH: P <= 2^(PSH + RTAU) = 256 (E4M3 P in [0, 256], as FA3's FP8 path)
#endif
#define BN 64            // tokens per tile
#define D 64

struct Params {
    const u16* qkv;          // bf16 [B, L, QKVW]
    const int* seq_lens;     // [B]
    const long long* cache_loc;  // [B*L]
    const int* page_table;   // [B, pt_stride]
    unsigned char* k_cache;  // fp8 rows of HKV*64
    unsigned char* v_cache;
    const float* k_scale;
    const float* v_scale;
    const float* inv_freq;   // [32]
    float* po;               // [slots, 2*M, 64]
    float* plse;             // [slots, 2*M]
    int pt_stride;
    float qscale;            // qk_scale * sm_scale * log2(e)
    int L, HQ, HKV, page, window, has_rope, P, U;
    unsigned* sync;          // wide_i4 / wide_s4 in-kernel merge: arrival / departure counters (zero between calls)
    u16* out;                // bf16 [B, L, HQ * 64]
    unsigned long long kvb;  // bytes of each of the K / V pools (TLB warm-up)
};

__device__ __forceinline__ u32 smem_u32(const void* p) {
    return (u32)__cvta_generic_to_shared(p);
}
__device__ __forceinline__ void cp_async16(u32 dst, const void* src, bool pred) {
    int sz = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(sz));
}
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N)); }
__device__ __forceinline__ void wg_bar(int id) { asm volatile("bar.sync %0, 128;\n" :: "r"(id)); }

__device__ __forceinline__ float bf16_to_f(u16 x) { return __uint_as_float(((u32)x) << 16); }
__device__ __forceinline__ u16 f2e4m3x2(float lo, float hi) {
    u16 r; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(r) : "f"(hi), "f"(lo)); return r;
}
__device__ __forceinline__ u32 e4m3x2_to_f16x2(u16 x) {
    u32 r; asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(r) : "h"(x)); return r;
}
__device__ __forceinline__ void e4m3x4_to_f16x4(u32 w, u32& lo, u32& hi) {
    asm("{\n.reg .b16 l, h;\nmov.b32 {l, h}, %2;\ncvt.rn.f16x2.e4m3x2 %0, l;\ncvt.rn.f16x2.e4m3x2 %1, h;\n}\n"
        : "=r"(lo), "=r"(hi) : "r"(w));
}
__device__ __forceinline__ u32 hadd2(u32 a, u32 b) { u32 r; asm("add.rn.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(b)); return r; }
__device__ __forceinline__ float h2f_lo(u32 x) {
    float r; asm("{\n.reg .b16 l, h;\nmov.b32 {l, h}, %1;\ncvt.f32.f16 %0, l;\n}\n" : "=f"(r) : "r"(x)); return r;
}
__device__ __forceinline__ float h2f_hi(u32 x) {
    float r; asm("{\n.reg .b16 l, h;\nmov.b32 {l, h}, %1;\ncvt.f32.f16 %0, h;\n}\n" : "=f"(r) : "r"(x)); return r;
}
__device__ __forceinline__ u32 f2_to_f16x2(float lo, float hi) {
    u32 r; asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo)); return r;
}
__device__ __forceinline__ float ex2(float x) { float r; asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x)); return r; }
#ifndef EMASK_W4
#define EMASK_W4 0x5252
#endif

// ---- exp2 -> E4M3 without MUFU (dev/expsearch; dev/expint/README.md). x' = s f - (m - PSH) from the caller's FFMA.
#ifndef EXPSEQ
#define EXPSEQ 0
#endif
__device__ __forceinline__ u32 e4m3_quad(u16 lo, u16 hi) {
    u32 r; asm("mov.b32 %0, {%1, %2};" : "=r"(r) : "h"(lo), "h"(hi)); return r;
}
// s16q (families "square form"): t = fma.rn.f32(x', 2^-139, 14746 * 2^-149) is an fp32 DENORMAL whose bits are
// k = RNE(1024 x' + 14746) (non-.ftz on purpose); L = sat_u16 pack (k0, k1) (x' < -14.4, -inf -> 0) = f16 bits of
// 2^n (1 + f); L' = 0.5 (1 + f), C = 2^n (1 + 20/1024); r = L L' + C ~ 2^x' (f16x2); cvt.rn.satfinite.e4m3x2.f16x2.
__device__ __forceinline__ u16 exp2_e4m3x2_s16q(float x0, float x1) {
    u32 t0, t1, L, Lh, C, r; u16 o;
    asm("fma.rn.f32 %0, %1, 0f00000400, 0f0000399A;" : "=r"(t0) : "f"(x0));
    asm("fma.rn.f32 %0, %1, 0f00000400, 0f0000399A;" : "=r"(t1) : "f"(x1));
    asm("cvt.pack.sat.u16.s32 %0, %1, %2;" : "=r"(L) : "r"(t1), "r"(t0));
    asm("lop3.b32 %0, %1, 0x03FF03FF, 0x38003800, 0xEA;" : "=r"(Lh) : "r"(L));
    asm("lop3.b32 %0, %1, 0x7C007C00, 0x00140014, 0xEA;" : "=r"(C) : "r"(L));
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(L), "r"(Lh), "r"(C));
    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(o) : "r"(r));
    return o;
}
// s16m2 (families, multiplicative degree 2): m = 1 + f; q = (A m + B1) m + C ~ 2^f / (1 + f); r = L q.
__device__ __forceinline__ u16 exp2_e4m3x2_s16m2(float x0, float x1) {
    u32 t0, t1, L, mm, q, r; u16 o;
    asm("fma.rn.f32 %0, %1, 0f00000400, 0f00003C02;" : "=r"(t0) : "f"(x0));
    asm("fma.rn.f32 %0, %1, 0f00000400, 0f00003C02;" : "=r"(t1) : "f"(x1));
    asm("cvt.pack.sat.u16.s32 %0, %1, %2;" : "=r"(L) : "r"(t1), "r"(t0));
    asm("lop3.b32 %0, %1, 0x03FF03FF, 0x3C003C00, 0xEA;" : "=r"(mm) : "r"(L));
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(q) : "r"(mm), "r"(0x337D337Du), "r"(0xB987B987u));
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(q) : "r"(q), "r"(mm), "r"(0x3DCD3DCDu));
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(L), "r"(q));
    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(o) : "r"(r));
    return o;
}
// g14 (search "g-schr-sat-M14+EJ-HFMA2(v,M14,EJ)", non-folded): u = sat(x'/32 + 0.450077772); y = u 32768 + 1.5 2^23
// (low 16 bits = f16 bits of 2^n (1 + f)); v = PRMT(y0, y1); w = v (0.5 (1 + f)) + 2^n (1 + 17/1024); cvt.
__device__ __forceinline__ u16 exp2_e4m3x2_g14(float x0, float x1) {
    u32 y0, y1, v, M14, EJ, w; float u0, u1; u16 o;
    asm("fma.rn.sat.f32 %0, %1, 0f3D000000, 0f3EE67098;" : "=f"(u0) : "f"(x0));
    asm("fma.rn.sat.f32 %0, %1, 0f3D000000, 0f3EE67098;" : "=f"(u1) : "f"(x1));
    asm("fma.rn.f32 %0, %1, 0f47000000, 0f4B400000;" : "=r"(y0) : "f"(u0));
    asm("fma.rn.f32 %0, %1, 0f47000000, 0f4B400000;" : "=r"(y1) : "f"(u1));
    asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(v) : "r"(y0), "r"(y1));
    asm("lop3.b32 %0, %1, 0x03FF03FF, 0x38003800, 0xEA;" : "=r"(M14) : "r"(v));
    asm("lop3.b32 %0, %1, 0x7C007C00, 0x00110011, 0xEA;" : "=r"(EJ) : "r"(v));
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(w) : "r"(v), "r"(M14), "r"(EJ));
    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(o) : "r"(w));
    return o;
}
#if EXPSEQ == 1
#define EXP2_E4M3X2 exp2_e4m3x2_s16m2
#elif EXPSEQ == 2
#define EXP2_E4M3X2 exp2_e4m3x2_g14
#else
#define EXP2_E4M3X2 exp2_e4m3x2_s16q
#endif
#ifdef PDUMP
// debug build: every P register (x' of its 4 elements, the 4 E4M3 codes, emulated or not) to global memory
__device__ float4* g_dx;
__device__ uint2* g_dp;
__device__ unsigned int* g_dcnt;
__device__ unsigned int g_dmax;
__device__ unsigned int g_dstride;
#endif
// one P register: E4M3 of 2^x' for x' = s f - mu of 4 scores of one row (byte i = element i)
__device__ __forceinline__ u32 pexp4(const bool emu, float s0, float s1, float s2, float s3, float f, float mu) {
    const float x0 = fmaf(s0, f, -mu), x1 = fmaf(s1, f, -mu), x2 = fmaf(s2, f, -mu), x3 = fmaf(s3, f, -mu);
    u32 r;
    if (emu) r = e4m3_quad(EXP2_E4M3X2(x0, x1), EXP2_E4M3X2(x2, x3));
    else r = (u32)f2e4m3x2(ex2(x0), ex2(x1)) | ((u32)f2e4m3x2(ex2(x2), ex2(x3)) << 16);
#ifdef PDUMP
    if (g_dx) {
        const unsigned int i = atomicAdd(g_dcnt, 1u);
        if (i % g_dstride == 0 && i / g_dstride < g_dmax) {
            g_dx[i / g_dstride] = make_float4(x0, x1, x2, x3); g_dp[i / g_dstride] = make_uint2(r, emu ? 1u : 0u);
        }
    }
#endif
    return r;
}
__device__ __forceinline__ float fast_cos(float x) { float r; asm("cos.approx.f32 %0, %1;\n" : "=f"(r) : "f"(x)); return r; }
__device__ __forceinline__ float fast_sin(float x) { float r; asm("sin.approx.f32 %0, %1;\n" : "=f"(r) : "f"(x)); return r; }
__device__ __forceinline__ void cos_sin(float ang, float& c, float& s) {
    float k = rintf(ang * 0.15915494309189535f);
    float r = fmaf(k, -6.28125f, ang);
    r = fmaf(k, -0.0019353071693331003f, r);
    r = fmaf(k, -1.0253131677018246e-11f, r);
    c = fast_cos(r); s = fast_sin(r);
}

// wgmma descriptors
__device__ __forceinline__ u64 desc_encode(u32 x) { return (u64)((x & 0x3FFFF) >> 4); }
// MN-major 128B swizzle: rows of 128 B, 8-row atoms of 1024 B (SBO), LBO unused for a single atom.
__device__ __forceinline__ u64 make_desc_sw128(u32 addr) {
    return desc_encode(addr) | (desc_encode(16) << 16) | (desc_encode(1024) << 32) | (1ull << 62);
}

__device__ __forceinline__ void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void wgmma_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory"); }

// S[64 x 64] (+)= A[64 x 32] (e4m3, registers) * B[64 tokens x 32] (e4m3, smem K-major)
__device__ __forceinline__ void wgmma_qk(float (&d)[32], const u32 (&a)[4], u64 desc, int scale_d) {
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
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
}
// S16[64 x 16] = A[64 x 32] (e4m3, registers) * B[16 tokens x 32]
__device__ __forceinline__ void wgmma_qk16(float (&d)[8], const u32 (&a)[4], u64 desc, int scale_d) {
    asm volatile(
    "{\n.reg .pred p;\nsetp.ne.b32 p, %13, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 "
    "{%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, p, 1, 1;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
}
// S[64 x 64] (+)= Q[64 x 32] (e4m3, smem K-major 64B swizzle) * B[64 tokens x 32] (e4m3, smem K-major)
__device__ __forceinline__ void wgmma_qk_ss(float (&d)[32], u64 adesc, u64 bdesc, int scale_d) {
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
    : "l"(adesc), "l"(bdesc), "r"(scale_d));
}
// the same with D = A * B (scale-d 0): write-only accumulators, so nothing has to define them before
__device__ __forceinline__ void wgmma_qk_ss0(float (&d)[32], u64 adesc, u64 bdesc) {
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
__device__ __forceinline__ void wgmma_qk16_ss(float (&d)[8], u64 adesc, u64 bdesc, int scale_d) {
    asm volatile(
    "{\n.reg .pred p;\nsetp.ne.b32 p, %10, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 "
    "{%0, %1, %2, %3, %4, %5, %6, %7}, %8, %9, p, 1, 1;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
    : "l"(adesc), "l"(bdesc), "r"(scale_d));
}
// O[64 x 64] += P[64 x 16] (f16, registers) * V[16 tokens x 64] (f16, smem MN-major SW128)
__device__ __forceinline__ void wgmma_pv(float (&d)[36], const u32 (&a)[4], u64 desc) {
    asm volatile(
    "{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
    "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
    "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
    "{%32, %33, %34, %35}, %36, p, 1, 1, 1;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
      "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
      "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
      "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}

// O[64 x 72] += P[64 x 32] (e4m3, registers) * V^T[72 x 32] (e4m3, smem K-major 64B swizzle); rows 64..71 of
// V^T are ones, so accumulator columns 64..71 (d[32..35]) carry the row sums of the E4M3 P.
__device__ __forceinline__ void wgmma_pv72(float (&d)[36], const u32 (&a)[4], u64 desc) {
    asm volatile(
    "{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 "
    "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
    "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35}, "
    "{%36, %37, %38, %39}, %40, p, 1, 1;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
      "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
      "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
      "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
      "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}

// K tiles: K-major with the 64-byte swizzle (each token's 64 B contiguous, 16-byte chunks permuted by
// (row / 2) % 4), 4 KB per head; head 1's rows are token-pair swapped (row = tok ^ 1) so that a producer
// instruction's 8-lane phase (one token, 8 chunks over both heads) hits distinct banks (cp.async fills are slow
// when a 128-byte source row is scattered in 16-byte pieces). Columns of head 1's scores are then tokens col ^ 1,
// and its converted V rows are swapped the same way. V raw rows: [tok][64] per head, heads VH apart.
#define KH 4096
#ifndef NEWW
#define NEWW 1           // split weight of a unit's new-token slot (positions)
#endif
#define VH (BN * 64 + 64)
#define VTB (72 * 64)    // V^T buffer: 64 dim rows + 8 rows of ones (E4M3 1.0)
__device__ __forceinline__ u32 ksw_off(int r, int chunk) { return r * 64 + ((chunk ^ ((r >> 1) & 3)) << 4); }
// K-major 64B swizzle: 8-row groups of 512 B (SBO); LBO unused
__device__ __forceinline__ u64 make_desc_sw64(u32 addr) {
    return desc_encode(addr) | (desc_encode(16) << 16) | (desc_encode(512) << 32) | (2ull << 62);
}
__device__ __forceinline__ u32 v16_off(int tok, int chunk) { return tok * 128 + ((chunk ^ (tok & 7)) << 4); }

// One warpgroup's online softmax state for its 64 rows: each thread owns rows (warp*16 + lane/4) and +8.
struct Soft { float m[2]; float l[2]; };

__device__ __forceinline__ void softmax_tile(float (&s)[32], Soft& st, float (&o)[36], float f, u32 (&pa)[4][4]) {
    // s: accumulator layout, s[j*4 + 0..1] row0 cols 8j+2c+{0,1}; s[j*4+2..3] row1.
    float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        mx0 = fmaxf(mx0, fmaxf(s[j * 4 + 0], s[j * 4 + 1]));
        mx1 = fmaxf(mx1, fmaxf(s[j * 4 + 2], s[j * 4 + 3]));
    }
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 1));
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 2));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 1));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 2));
    float mn0 = fmaxf(st.m[0], mx0 * f), mn1 = fmaxf(st.m[1], mx1 * f);
    float mu0 = (mn0 == -INFINITY) ? 0.f : mn0, mu1 = (mn1 == -INFINITY) ? 0.f : mn1;
    float a0 = ex2(st.m[0] - mu0), a1 = ex2(st.m[1] - mu1);
    st.m[0] = mn0; st.m[1] = mn1;
    mu0 -= PSH; mu1 -= PSH;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        float p0 = ex2(fmaf(s[j * 4 + 0], f, -mu0));
        float p1 = ex2(fmaf(s[j * 4 + 1], f, -mu0));
        float p2 = ex2(fmaf(s[j * 4 + 2], f, -mu1));
        float p3 = ex2(fmaf(s[j * 4 + 3], f, -mu1));
        // A fragment for k16 chunk kk = j/2: j even -> regs 0 (row0), 1 (row1); j odd -> regs 2, 3.
        pa[j >> 1][(j & 1) * 2 + 0] = f2_to_f16x2(p0, p1);
        pa[j >> 1][(j & 1) * 2 + 1] = f2_to_f16x2(p2, p3);
    }
    // row sums of the f16 probabilities (the values P V uses)
    u32 h0 = hadd2(hadd2(hadd2(pa[0][0], pa[0][2]), hadd2(pa[1][0], pa[1][2])), hadd2(hadd2(pa[2][0], pa[2][2]), hadd2(pa[3][0], pa[3][2])));
    u32 h1 = hadd2(hadd2(hadd2(pa[0][1], pa[0][3]), hadd2(pa[1][1], pa[1][3])), hadd2(hadd2(pa[2][1], pa[2][3]), hadd2(pa[3][1], pa[3][3])));
    st.l[0] = st.l[0] * a0 + (h2f_lo(h0) + h2f_hi(h0));
    st.l[1] = st.l[1] * a1 + (h2f_lo(h1) + h2f_hi(h1));
    if (!__all_sync(0xffffffff, (a0 == 1.f) & (a1 == 1.f))) {
#pragma unroll
        for (int j = 0; j < 9; ++j) {
            o[j * 4 + 0] *= a0; o[j * 4 + 1] *= a0;
            o[j * 4 + 2] *= a1; o[j * 4 + 3] *= a1;
        }
    }
}

// The same with E4M3 P (A fragments of the two k32 steps of P V): register r of step k holds row r0 (r even) or
// r1 (r odd), score columns 32 k + 16 (r / 2) + {2q, 2q + 1, 8 + 2q, 9 + 2q} (q = lane % 4): positions 4q .. 4q + 3
// of V^T as built by the transpose.
__device__ __forceinline__ u32 h2_to_e4m3x4(u32 a, u32 b) {
    unsigned short x, y;
    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(x) : "r"(a));
    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(y) : "r"(b));
    return (u32)x | ((u32)y << 16);
}
// Exact online softmax of a cached tile with E4M3 P against the running max (P in [0, 2^PSH]); the row sums come
// out of P V (the ones rows of V^T), so only the max is reduced here. O (with its row-sum columns) and the new
// tokens' partial sums st.l are rescaled when some row's max grew.
__device__ __forceinline__ void softmax_tile8(float (&s)[32], Soft& st, float (&o)[36], float f, u32 (&p8)[2][4]) {
    float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        mx0 = fmaxf(mx0, fmaxf(s[j * 4 + 0], s[j * 4 + 1]));
        mx1 = fmaxf(mx1, fmaxf(s[j * 4 + 2], s[j * 4 + 3]));
    }
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 1));
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 2));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 1));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 2));
    const float mn0 = fmaxf(st.m[0], mx0 * f), mn1 = fmaxf(st.m[1], mx1 * f);
    float mu0 = (mn0 == -INFINITY) ? 0.f : mn0, mu1 = (mn1 == -INFINITY) ? 0.f : mn1;
    const float a0 = ex2(st.m[0] - mu0), a1 = ex2(st.m[1] - mu1);
    st.m[0] = mn0; st.m[1] = mn1;
    if (!__all_sync(0xffffffff, (a0 == 1.f) & (a1 == 1.f))) {
#pragma unroll
        for (int j = 0; j < 9; ++j) {
            o[j * 4 + 0] *= a0; o[j * 4 + 1] *= a0;
            o[j * 4 + 2] *= a1; o[j * 4 + 3] *= a1;
        }
        st.l[0] *= a0; st.l[1] *= a1;
    }
    mu0 -= PSH; mu1 -= PSH;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        s[j * 4 + 0] = ex2(fmaf(s[j * 4 + 0], f, -mu0));
        s[j * 4 + 1] = ex2(fmaf(s[j * 4 + 1], f, -mu0));
        s[j * 4 + 2] = ex2(fmaf(s[j * 4 + 2], f, -mu1));
        s[j * 4 + 3] = ex2(fmaf(s[j * 4 + 3], f, -mu1));
    }
    // register r of k32 step k: row r0 (r even) / r1 (r odd), score column blocks j = 4k + 2 (r / 2) and j + 1
#pragma unroll
    for (int k = 0; k < 2; ++k)
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int j = 4 * k + 2 * (r >> 1), e = (r & 1) * 2;
            p8[k][r] = (u32)f2e4m3x2(s[j * 4 + e], s[j * 4 + e + 1]) | ((u32)f2e4m3x2(s[(j + 1) * 4 + e], s[(j + 1) * 4 + e + 1]) << 16);
        }
}
// The same over a pair of 64-token tiles (sa: columns 0..63, sb: 64..127): one max and one rescale per 128
// columns; p8[k] for k32 steps 0, 1 come from sa, 2, 3 from sb.
__device__ __forceinline__ void softmax_tile8x2(float (&sa)[32], float (&sb)[32], Soft& st, float (&o)[36], float f, u32 (&p8)[4][4]) {
    float mx0 = fmaxf(sa[0], sa[1]), mx1 = fmaxf(sa[2], sa[3]);
    mx0 = fmaxf(mx0, fmaxf(sb[0], sb[1])); mx1 = fmaxf(mx1, fmaxf(sb[2], sb[3]));
#pragma unroll
    for (int j = 1; j < 8; ++j) {
        mx0 = fmaxf(mx0, fmaxf(fmaxf(sa[j * 4 + 0], sa[j * 4 + 1]), fmaxf(sb[j * 4 + 0], sb[j * 4 + 1])));
        mx1 = fmaxf(mx1, fmaxf(fmaxf(sa[j * 4 + 2], sa[j * 4 + 3]), fmaxf(sb[j * 4 + 2], sb[j * 4 + 3])));
    }
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 1));
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 2));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 1));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 2));
    const float mn0 = fmaxf(st.m[0], mx0 * f), mn1 = fmaxf(st.m[1], mx1 * f);
    float mu0 = (mn0 == -INFINITY) ? 0.f : mn0, mu1 = (mn1 == -INFINITY) ? 0.f : mn1;
    const float a0 = ex2(st.m[0] - mu0), a1 = ex2(st.m[1] - mu1);
    st.m[0] = mn0; st.m[1] = mn1;
    if (!__all_sync(0xffffffff, (a0 == 1.f) & (a1 == 1.f))) {
#pragma unroll
        for (int j = 0; j < 9; ++j) {
            o[j * 4 + 0] *= a0; o[j * 4 + 1] *= a0;
            o[j * 4 + 2] *= a1; o[j * 4 + 3] *= a1;
        }
        
    }
    mu0 -= PSH; mu1 -= PSH;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        sa[j * 4 + 0] = ex2(fmaf(sa[j * 4 + 0], f, -mu0));
        sa[j * 4 + 1] = ex2(fmaf(sa[j * 4 + 1], f, -mu0));
        sa[j * 4 + 2] = ex2(fmaf(sa[j * 4 + 2], f, -mu1));
        sa[j * 4 + 3] = ex2(fmaf(sa[j * 4 + 3], f, -mu1));
        sb[j * 4 + 0] = ex2(fmaf(sb[j * 4 + 0], f, -mu0));
        sb[j * 4 + 1] = ex2(fmaf(sb[j * 4 + 1], f, -mu0));
        sb[j * 4 + 2] = ex2(fmaf(sb[j * 4 + 2], f, -mu1));
        sb[j * 4 + 3] = ex2(fmaf(sb[j * 4 + 3], f, -mu1));
    }
#pragma unroll
    for (int k = 0; k < 2; ++k)
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int j = 4 * k + 2 * (r >> 1), e = (r & 1) * 2;
            p8[k][r] = (u32)f2e4m3x2(sa[j * 4 + e], sa[j * 4 + e + 1]) | ((u32)f2e4m3x2(sa[(j + 1) * 4 + e], sa[(j + 1) * 4 + e + 1]) << 16);
            p8[2 + k][r] = (u32)f2e4m3x2(sb[j * 4 + e], sb[j * 4 + e + 1]) | ((u32)f2e4m3x2(sb[(j + 1) * 4 + e], sb[(j + 1) * 4 + e + 1]) << 16);
        }
}
// softmax_tile8x2 in two parts: the row maxima of the 128 columns (thread-local, then over the quad) ...
__device__ __forceinline__ void rowmax8x2(const float (&sa)[32], const float (&sb)[32], float& mx0, float& mx1) {
    mx0 = fmaxf(sa[0], sa[1]); mx1 = fmaxf(sa[2], sa[3]);
    mx0 = fmaxf(mx0, fmaxf(sb[0], sb[1])); mx1 = fmaxf(mx1, fmaxf(sb[2], sb[3]));
#pragma unroll
    for (int j = 1; j < 8; ++j) {
        mx0 = fmaxf(mx0, fmaxf(fmaxf(sa[j * 4 + 0], sa[j * 4 + 1]), fmaxf(sb[j * 4 + 0], sb[j * 4 + 1])));
        mx1 = fmaxf(mx1, fmaxf(fmaxf(sa[j * 4 + 2], sa[j * 4 + 3]), fmaxf(sb[j * 4 + 2], sb[j * 4 + 3])));
    }
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 1));
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 2));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 1));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 2));
}
// ... and the rescale / exponentials / E4M3 P
__device__ __forceinline__ void softexp8x2(float (&sa)[32], float (&sb)[32], Soft& st, float (&o)[36], float f, u32 (&p8)[4][4], float mx0, float mx1) {
    const float mn0 = fmaxf(st.m[0], mx0 * f), mn1 = fmaxf(st.m[1], mx1 * f);
    float mu0 = (mn0 == -INFINITY) ? 0.f : mn0, mu1 = (mn1 == -INFINITY) ? 0.f : mn1;
    const float a0 = ex2(st.m[0] - mu0), a1 = ex2(st.m[1] - mu1);
    st.m[0] = mn0; st.m[1] = mn1;
    if (!__all_sync(0xffffffff, (a0 == 1.f) & (a1 == 1.f))) {
#pragma unroll
        for (int j = 0; j < 9; ++j) {
            o[j * 4 + 0] *= a0; o[j * 4 + 1] *= a0;
            o[j * 4 + 2] *= a1; o[j * 4 + 3] *= a1;
        }
    }
    mu0 -= PSH; mu1 -= PSH;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        sa[j * 4 + 0] = ex2(fmaf(sa[j * 4 + 0], f, -mu0));
        sa[j * 4 + 1] = ex2(fmaf(sa[j * 4 + 1], f, -mu0));
        sa[j * 4 + 2] = ex2(fmaf(sa[j * 4 + 2], f, -mu1));
        sa[j * 4 + 3] = ex2(fmaf(sa[j * 4 + 3], f, -mu1));
        sb[j * 4 + 0] = ex2(fmaf(sb[j * 4 + 0], f, -mu0));
        sb[j * 4 + 1] = ex2(fmaf(sb[j * 4 + 1], f, -mu0));
        sb[j * 4 + 2] = ex2(fmaf(sb[j * 4 + 2], f, -mu1));
        sb[j * 4 + 3] = ex2(fmaf(sb[j * 4 + 3], f, -mu1));
    }
#pragma unroll
    for (int k = 0; k < 2; ++k)
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int j = 4 * k + 2 * (r >> 1), e = (r & 1) * 2;
            p8[k][r] = (u32)f2e4m3x2(sa[j * 4 + e], sa[j * 4 + e + 1]) | ((u32)f2e4m3x2(sa[(j + 1) * 4 + e], sa[(j + 1) * 4 + e + 1]) << 16);
            p8[2 + k][r] = (u32)f2e4m3x2(sb[j * 4 + e], sb[j * 4 + e + 1]) | ((u32)f2e4m3x2(sb[(j + 1) * 4 + e], sb[(j + 1) * 4 + e + 1]) << 16);
        }
}
__device__ __forceinline__ u32 prmt(u32 a, u32 b, u32 sel) {
    u32 d; asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(b), "r"(sel)); return d;
}
__device__ __forceinline__ void ldsm_x4_t(u32& r0, u32& r1, u32& r2, u32& r3, u32 addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr) : "memory");
}
__device__ __forceinline__ void stsm_x4(u32 addr, u32 r0, u32 r1, u32 r2, u32 r3) {
    asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};\n"
                 :: "r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}

#ifndef STALE
#define STALE 1
#endif
// Fast path: p = 2^(s f - m) against the running row max m, kept as is (no row max, no rescale; p above 1 is fine
// in f16 / f32). Returns false when some row of the warp may have outgrown m (a thread's f16 partial row sum above
// 2^14, or not finite, e.g. m = -inf before a segment's first tile); the scores are then recomputed (requk) and the
// exact softmax runs.
__device__ __forceinline__ bool softmax_fast(const float (&s)[32], Soft& st, float f, u32 (&pa)[4][4]) {
    const float m0 = st.m[0], m1 = st.m[1];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float p0 = ex2(fmaf(s[j * 4 + 0], f, -m0));
        const float p1 = ex2(fmaf(s[j * 4 + 1], f, -m0));
        const float p2 = ex2(fmaf(s[j * 4 + 2], f, -m1));
        const float p3 = ex2(fmaf(s[j * 4 + 3], f, -m1));
        pa[j >> 1][(j & 1) * 2 + 0] = f2_to_f16x2(p0, p1);
        pa[j >> 1][(j & 1) * 2 + 1] = f2_to_f16x2(p2, p3);
    }
    u32 h0 = hadd2(hadd2(hadd2(pa[0][0], pa[0][2]), hadd2(pa[1][0], pa[1][2])), hadd2(hadd2(pa[2][0], pa[2][2]), hadd2(pa[3][0], pa[3][2])));
    u32 h1 = hadd2(hadd2(hadd2(pa[0][1], pa[0][3]), hadd2(pa[1][1], pa[1][3])), hadd2(hadd2(pa[2][1], pa[2][3]), hadd2(pa[3][1], pa[3][3])));
    const float s0 = h2f_lo(h0) + h2f_hi(h0), s1 = h2f_lo(h1) + h2f_hi(h1);
    if (!__all_sync(0xffffffff, (s0 <= 16384.f) & (s1 <= 16384.f))) return false;
    st.l[0] += s0; st.l[1] += s1;
    return true;
}
// the same with the decision taken over the whole warpgroup (named barrier `bar`, 128 threads): either every warp
// keeps its fast-path P or every warp redoes the tile
// ping-pong of the two consumer warpgroups over the tensor core: warpgroup w runs its GEMM phase (P V of a tile,
// then QK of the next) between bar.sync 4 + w and bar.arrive 4 + (1 - w), so one warpgroup's softmax overlaps the
// other's GEMMs
#ifndef NOPP
#define NOPP 0
#endif
__device__ __forceinline__ void pp_sync(int wg) { if (!NOPP) asm volatile("bar.sync %0, 256;\n" :: "r"(4 + wg) : "memory"); }
__device__ __forceinline__ void pp_arrive(int wg) { if (!NOPP) asm volatile("bar.arrive %0, 256;\n" :: "r"(5 - wg) : "memory"); }
__device__ __forceinline__ bool softmax_fast_wg(const float (&s)[32], Soft& st, float f, u32 (&pa)[4][4], int bar) {
    const float m0 = st.m[0], m1 = st.m[1];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float p0 = ex2(fmaf(s[j * 4 + 0], f, -m0));
        const float p1 = ex2(fmaf(s[j * 4 + 1], f, -m0));
        const float p2 = ex2(fmaf(s[j * 4 + 2], f, -m1));
        const float p3 = ex2(fmaf(s[j * 4 + 3], f, -m1));
        pa[j >> 1][(j & 1) * 2 + 0] = f2_to_f16x2(p0, p1);
        pa[j >> 1][(j & 1) * 2 + 1] = f2_to_f16x2(p2, p3);
    }
    u32 h0 = hadd2(hadd2(hadd2(pa[0][0], pa[0][2]), hadd2(pa[1][0], pa[1][2])), hadd2(hadd2(pa[2][0], pa[2][2]), hadd2(pa[3][0], pa[3][2])));
    u32 h1 = hadd2(hadd2(hadd2(pa[0][1], pa[0][3]), hadd2(pa[1][1], pa[1][3])), hadd2(hadd2(pa[2][1], pa[2][3]), hadd2(pa[3][1], pa[3][3])));
    const float s0 = h2f_lo(h0) + h2f_hi(h0), s1 = h2f_lo(h1) + h2f_hi(h1);
    const int okp = (s0 <= 16384.f) & (s1 <= 16384.f);
    int ok;
    asm volatile("{\n.reg .pred p, q;\nsetp.ne.b32 p, %1, 0;\nbar.red.and.pred q, %2, 128, p;\nselp.b32 %0, 1, 0, q;\n}\n"
                 : "=r"(ok) : "r"(okp), "r"(bar) : "memory");
    if (!ok) return false;
    st.l[0] += s0; st.l[1] += s1;
    return true;
}
__device__ __forceinline__ void ldsm_x4(u32& r0, u32& r1, u32& r2, u32& r3, u32 addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr) : "memory");
}
__device__ __forceinline__ void mma_e4m3(float* d, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// This warp's 16 rows of S, in the wgmma accumulator layout (which matches mma.sync's per n-tile), recomputed
// with per-warp mma.sync from the head's K tile (smem row = score column, as the wgmma reads it); the query
// fragments double as mma.sync A fragments (rows r0 / r1, k halves).
__device__ __forceinline__ void requk(float (&s)[32], const u32 (&qa)[2][4], u32 kbase, int lane) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        s[j * 4 + 0] = s[j * 4 + 1] = s[j * 4 + 2] = s[j * 4 + 3] = 0.f;
        u32 b0, b1, b2, b3;
        const int r = 8 * j + (lane & 7);
        ldsm_x4(b0, b1, b2, b3, kbase + ksw_off(r, lane >> 3));
        mma_e4m3(&s[j * 4], qa[0][0], qa[0][1], qa[0][2], qa[0][3], b0, b1);
        mma_e4m3(&s[j * 4], qa[1][0], qa[1][1], qa[1][2], qa[1][3], b2, b3);
    }
}

// Unit u's attended cached tokens [lo, seq) and its share n = seq - lo + 1 of the concatenation.
__device__ __forceinline__ int unit_seq(const Params& P, int u) { return P.seq_lens[u / (P.HKV / 2)]; }
__device__ __forceinline__ int unit_lo(const Params& P, int seq) { return P.window > 0 ? max(seq - P.window + 1, 0) : 0; }
// Warp-cooperative scan over the units: total of all shares, and the unit containing global position g with
// its start (u = U if g is past the end). Every lane gets the results.
__device__ __forceinline__ void find_unit(const Params& P, int g, int& u, int& ustart, int& total) {
    const int lane = threadIdx.x & 31;
    int base = 0;
    u = P.U; ustart = 0;
    bool found = false;
    for (int c0 = 0; c0 < P.U; c0 += 32) {
        const int uu = c0 + lane;
        int n = 0;
        if (uu < P.U) { const int sq = unit_seq(P, uu); n = sq - unit_lo(P, sq) + NEWW; }
        int x = n;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) { const int y = __shfl_up_sync(0xffffffff, x, o); if (lane >= o) x += y; }
        const int excl = base + x - n;
        const unsigned m = __ballot_sync(0xffffffff, n > 0 && g >= excl && g < excl + n);
        if (!found && m) { const int src = __ffs(m) - 1; u = c0 + src; ustart = __shfl_sync(0xffffffff, excl, src); found = true; }
        base += __shfl_sync(0xffffffff, x, 31);
    }
    total = base;
}
__device__ __forceinline__ void mbar_init(u64* b, int cnt) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(smem_u32(b)), "r"(cnt));
}
__device__ __forceinline__ void mbar_arrive(u64* b) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(smem_u32(b)) : "memory");
}
__device__ __forceinline__ void mbar_wait(u64* b, u32 parity) {
    asm volatile("{\n.reg .pred p;\nWAIT_%=: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra WAIT_%=;\n}\n"
                 :: "r"(smem_u32(b)), "r"(parity) : "memory");
}
__device__ __forceinline__ void cp_arrive_noinc(u64* b) {
    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" :: "r"(smem_u32(b)) : "memory");
}


// softexp8x2 with the warp vote first: the alpha exponentials and the O rescale only when some row's max grew
__device__ __forceinline__ void softexp8x2v(float (&sa)[32], float (&sb)[32], Soft& st, float (&o)[36], float f, u32 (&p8)[4][4], float mx0, float mx1) {
    const float mn0 = fmaxf(st.m[0], mx0 * f), mn1 = fmaxf(st.m[1], mx1 * f);
    if (!__all_sync(0xffffffff, (mx0 * f <= st.m[0] + RTAU) & (mx1 * f <= st.m[1] + RTAU))) {
        const float a0 = ex2(st.m[0] - mn0), a1 = ex2(st.m[1] - mn1);
#pragma unroll
        for (int j = 0; j < 9; ++j) {
            o[j * 4 + 0] *= a0; o[j * 4 + 1] *= a0;
            o[j * 4 + 2] *= a1; o[j * 4 + 3] *= a1;
        }
        st.m[0] = mn0; st.m[1] = mn1;
    }
    // (a row with no valid score yet keeps m = -inf: its exponent base must stay finite)
    const float mu0 = (st.m[0] == -INFINITY ? 0.f : st.m[0]) - PSH, mu1 = (st.m[1] == -INFINITY ? 0.f : st.m[1]) - PSH;
#if EMASK_W4
    // P register (kk, r): row r0 (r even) / r1 (r odd), columns of blocks j, j + 1 (j = 4 (kk % 2) + 2 (r / 2)) of
    // sa (kk < 2) / sb; registers whose bit kk * 4 + r of EMASK_W4 is set use the MUFU-free sequence
#pragma unroll
    for (int k = 0; k < 2; ++k)
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int j = 4 * k + 2 * (r >> 1), e = (r & 1) * 2;
            const float mu = e ? mu1 : mu0;
            p8[k][r] = pexp4((EMASK_W4 >> (k * 4 + r)) & 1, sa[j * 4 + e], sa[j * 4 + e + 1], sa[(j + 1) * 4 + e], sa[(j + 1) * 4 + e + 1], f, mu);
            p8[2 + k][r] = pexp4((EMASK_W4 >> (8 + k * 4 + r)) & 1, sb[j * 4 + e], sb[j * 4 + e + 1], sb[(j + 1) * 4 + e], sb[(j + 1) * 4 + e + 1], f, mu);
        }
#else
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        sa[j * 4 + 0] = ex2(fmaf(sa[j * 4 + 0], f, -mu0));
        sa[j * 4 + 1] = ex2(fmaf(sa[j * 4 + 1], f, -mu0));
        sa[j * 4 + 2] = ex2(fmaf(sa[j * 4 + 2], f, -mu1));
        sa[j * 4 + 3] = ex2(fmaf(sa[j * 4 + 3], f, -mu1));
        sb[j * 4 + 0] = ex2(fmaf(sb[j * 4 + 0], f, -mu0));
        sb[j * 4 + 1] = ex2(fmaf(sb[j * 4 + 1], f, -mu0));
        sb[j * 4 + 2] = ex2(fmaf(sb[j * 4 + 2], f, -mu1));
        sb[j * 4 + 3] = ex2(fmaf(sb[j * 4 + 3], f, -mu1));
    }
#pragma unroll
    for (int k = 0; k < 2; ++k)
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int j = 4 * k + 2 * (r >> 1), e = (r & 1) * 2;
            p8[k][r] = (u32)f2e4m3x2(sa[j * 4 + e], sa[j * 4 + e + 1]) | ((u32)f2e4m3x2(sa[(j + 1) * 4 + e], sa[(j + 1) * 4 + e + 1]) << 16);
            p8[2 + k][r] = (u32)f2e4m3x2(sb[j * 4 + e], sb[j * 4 + e + 1]) | ((u32)f2e4m3x2(sb[(j + 1) * 4 + e], sb[(j + 1) * 4 + e + 1]) << 16);
        }
#endif
}


// ============================================================================================================
// wide_i4 / wide_s4: verify attention for full layers with one CTA of 512 threads per SM (four consumer warpgroups,
// as wide_c2's two CTAs per SM): two teams of two warpgroups (warpgroup w: team w / 2, KV head 2 hp + w % 2); each
// team runs wide_c2's pair loop (128 score columns per softmax, consumer-issued K/V gathers and page-table staging,
// ping-pong of its two warpgroups) over every other 128-token pair of the CTA's share, with its own ring, page-table
// buffers, barriers and query tile. A team issues the gathers of its next pair once the current pair has landed
// (about one pair in flight per team: under a saturated HBM a deeper queue only delays the first landing). At the
// end team 1 hands its softmax state to team 0 through shared memory, team 0 writes the CTA's one partial, and the
// CTAs merge in the kernel (counter barrier over the co-resident grid; cooperative launch).
#ifndef AHEAD
#define AHEAD 1          // 1: a team issues its pair j + 1 once pair j has landed; 2: pair j + 2 once pair j is
                         // consumed; 3: pair 1 once pair 0 has landed, then as 2
#endif
#ifndef STAG
#define STAG 0           // 1: team 1's first gather waits for team 0's first pair to land
#endif
#ifndef FMERGE
#define FMERGE 1         // in-kernel merge (counter barrier over the P co-resident CTAs)
#endif
#ifndef FMK
#define FMK 5            // slots per lane per load round of the in-kernel merge
#endif
#ifndef FMR
#define FMR 1            // output rows per CTA of the in-kernel merge (power of two >= ceil(U 2M / P))
#endif
#ifndef FMW
#define FMW 5            // flag words per lane of the streaming merge (32 FMW >= a unit's CTAs)
#endif
#ifndef FMB
#define FMB 4            // slots per half-warp per load batch of the streaming merge
#endif
#ifndef FMNS
#define FMNS 64          // poll back-off (ns) of the streaming merge
#endif
#ifndef FMACQ
#define FMACQ 1          // streaming merge polls: 1 acquire loads; 0 relaxed loads + a fence by the lanes that saw a flag
#endif
#ifndef FMNW
#define FMNW 16          // streaming merge: polling warps per output row (at most)
#endif
#ifndef TLBW
#define TLBW 0           // 1: at entry, touch every 2 MB page of the K / V pools (one line each, spread over the CTAs)
#endif
#ifndef FMST
#define FMST 32          // words between two CTAs' flags (streaming merge)
#endif
#ifndef SW
#define SW 512           // split weight of a unit's fixed costs (tokens)
#endif
struct C4Smem {
    u64 full[2][2];                                 // [team][pair slot] loaded (128 arrivals: the team's warpgroup 1)
    u64 empty[2][2];                                // released by both of the team's warpgroups (256)
    u64 ptfull[2][4];                               // [team][buffer] page-table entries staged (128: warpgroup 0)
    u64 go;                                         // team 0's first pair landed (128: its warpgroup 1; STAG)
    alignas(16) int ptb[2][4][2 * BN];              // [team][local pair % 4]: cache rows of the pair's tokens (~0: none)
    alignas(1024) unsigned char k[2][4][2 * KH];    // [team][tile]: 64 tokens x 128 B (both heads), 128B swizzle
    alignas(1024) unsigned char v[2][4][2 * KH];
    alignas(1024) unsigned char q[2][2][64 * 64];   // [team][head]
    alignas(1024) unsigned char vt[2][2][2][VTB];   // [team][head][buffer]
    alignas(16) float x[2][38][128];                // [head]: team 1's state handed to team 0 (o[36], m[2]) per thread
};
#ifdef SMEMSZ
static_assert(sizeof(C4Smem) + 1024 <= SMEMSZ, "wide_i4 / wide_s4 shared memory");
#endif
// named barriers: ping-pong of warpgroup w: sync 4 + w, arrive (4 + w) ^ 1 (its team mate's); warpgroup barrier
// 8 + w; hand-over 12 + head / 14 + head (both teams' warpgroups of the head)
__device__ __forceinline__ void pp4_sync(int wg) { asm volatile("bar.sync %0, 256;\n" :: "r"(4 + wg) : "memory"); }
__device__ __forceinline__ void pp4_arrive(int wg) { asm volatile("bar.arrive %0, 256;\n" :: "r"((4 + wg) ^ 1) : "memory"); }
// wide_i4: wide_c4 for a single unit (one request, one KV-head pair: U == 1), full layers, with a static split:
// the unit's 128-token pair q (tokens 128 q .. 128 q + 127) belongs to CTA q % P as its local pair k = q / P, and
// local pair k to team k % 2 (team-local j = k / 2). Positions do not depend on seq_lens, so the page-table
// entries and the query rows are loaded at entry, alongside seq_lens; rows at or past seq_lens are never read
// (zero-filled). CTA P - 1 (the fewest pairs) builds and attends the block's new tokens (team 1). One partial per
// CTA (slot c; an empty CTA leaves lse -inf).
extern "C" __global__ void __launch_bounds__(512, 1) wide_i4(Params P) {
    extern __shared__ __align__(1024) unsigned char smem_raw[];
    unsigned char* base = smem_raw + ((1024 - (smem_u32(smem_raw) & 1023)) & 1023);
    C4Smem& sm = *reinterpret_cast<C4Smem*>(base);
    asm volatile("griddepcontrol.launch_dependents;\n" ::);
    const int tid = threadIdx.x;
    const int G = P.HQ / P.HKV;
    const int L = P.L;
    const int NHP = P.HKV / 2;
    const int QKVW = (2 * P.HQ + 2 * P.HKV) * D;
    const int c = blockIdx.x;
    const int wg = __shfl_sync(0xffffffff, tid >> 7, 0);
    const int team = wg >> 1, hw = wg & 1;
    const int t = tid & 127;
    const int warp = t >> 5, lane = t & 31;
    const int r0 = warp * 16 + (lane >> 2), r1 = r0 + 8;
    const int j0 = r0 / G, j1 = r1 / G;
    const int cq = (lane & 3) * 4, cc = (lane & 3) * 2;
    const int seq = P.seq_lens[0];                 // (in flight while the page table and the queries load)
    const int ptlen = P.pt_stride * P.page;        // tokens a page-table row covers
    if (TLBW && tid < 2 * 32) {                    // (warm the address translation of the pools before the gathers)
        const unsigned long long off = ((unsigned long long)(c + P.P * (tid >> 1)) << 21);
        if (off < P.kvb) asm volatile("prefetch.global.L2 [%0];\n" :: "l"((tid & 1 ? P.v_cache : P.k_cache) + off));
    }
    if (tid == 0) {
        for (int tm = 0; tm < 2; ++tm) {
            for (int i = 0; i < 2; ++i) { mbar_init(&sm.full[tm][i], 128); mbar_init(&sm.empty[tm][i], 256); }
            for (int i = 0; i < 4; ++i) mbar_init(&sm.ptfull[tm][i], 128);
        }
        mbar_init(&sm.go, 128);
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    __syncthreads();
    const int lr = t >> 3, lch = t & 7;
    const u32 ldst = lr * 128 + ((lch ^ (lr & 7)) << 4);
    auto stage_pair = [&](int j) {                 // warpgroup 0: page-table entry t of team-local pair j
        const int q = c + P.P * (2 * j + team);
        const int tok = 128 * q + t;
        const bool ok = tok < ptlen;
        const int* ptr = P.page_table;
        if (ok && (P.page == 1 || P.page % 64 == 0)) {   // asynchronously: page 1 the row, pages of 64k the page entry
            asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n"
                         :: "r"(smem_u32(&sm.ptb[team][j & 3][t])), "l"(ptr + tok / P.page));
            cp_arrive_noinc(&sm.ptfull[team][j & 3]);
        } else {                                   // (other page sizes: the row, synchronously)
            sm.ptb[team][j & 3][t] = ok ? ptr[tok / P.page] * P.page + tok % P.page : -1;
            mbar_arrive(&sm.ptfull[team][j & 3]);
        }
    };
    auto issue = [&](int j) {                      // warpgroup 1: the K/V rows of local pair j
        const int q = c + P.P * (2 * j + team);   // the unit's pair (tokens 128 q ..)
        mbar_wait(&sm.ptfull[team][j & 3], (j >> 2) & 1);
        const int stg = j & 1;
        if (j >= 2) mbar_wait(&sm.empty[team][stg], ((j >> 1) - 1) & 1);
        const size_t hoff = lch * 16;
        const int* pb = sm.ptb[team][j & 3] + lr;
        const u32 kdst = smem_u32(sm.k[team][2 * stg]) + ldst, vdst = smem_u32(sm.v[team][2 * stg]) + ldst;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            u32 rows[4];
#pragma unroll
            for (int rr = 0; rr < 4; ++rr) rows[rr] = (u32)pb[64 * h + 16 * rr];
#pragma unroll
            for (int rr = 0; rr < 4; ++rr) {
                // (pages of 64k: rows[] holds the page entry; the token's row in the page is ((128 q + 64 h) % page) + 16 rr + lr)
                const size_t off = ((P.page == 1 || P.page % 64 != 0) ? (size_t)rows[rr]
                                    : (size_t)rows[rr] * P.page + (size_t)((128 * q + 64 * h) % P.page + 16 * rr + lr)) * (NHP * 128) + hoff;
                cp_async16(kdst + 8192 * h + 2048 * rr, P.k_cache + off, 128 * q + 64 * h + 16 * rr + lr < seq);
                cp_async16(vdst + 8192 * h + 2048 * rr, P.v_cache + off, 128 * q + 64 * h + 16 * rr + lr < seq);
            }
        }
        cp_arrive_noinc(&sm.full[team][stg]);
    };

    // ---------------- consumers: warpgroup (team, hw) = KV head 2 hp + hw of each segment's unit
    const float ks = *P.k_scale, vs = *P.v_scale;
    const float f = ks * P.qscale;
    const int M = 8 * L;
    const u32 kd_lo0 = ((smem_u32(sm.k[team][0]) + hw * 64) & 0x3FFFF) >> 4 | (1u << 16);
    const u32 kk_hi = (1024u >> 4) | (1u << 30);
    const u32 kd_hi = (512u >> 4) | (2u << 30);
    const u64 qd = ((u64)kd_hi << 32) | ((smem_u32(sm.q[team][hw]) & 0x3FFFF) >> 4 | (1u << 16));
    const u64 vtd = ((u64)kd_hi << 32) | ((smem_u32(sm.vt[team][hw][0]) & 0x3FFFF) >> 4 | (1u << 16));
    const int lm = lane >> 3, lrr = lane & 7;
    const int vrow = 8 * lm + lrr;
    u32 vt_src_t, vt_dst_t, selA;
    asm volatile("mov.b32 %0, %1;\n" : "=r"(vt_src_t) : "r"(vrow * 128 + (((4 * hw + warp) ^ (vrow & 7)) << 4)));
    const int vtdim = 16 * warp + 2 * lrr + ((lm & 1) ? (lrr < 4) : (lrr >= 4));
    asm volatile("mov.b32 %0, %1;\n" : "=r"(vt_dst_t) : "r"(vtdim * 64 + (((lm >> 1) ^ ((vtdim >> 1) & 3)) << 4)));
    asm volatile("mov.b32 %0, %1;\n" : "=r"(selA) : "r"((lane >> 2) < 4 ? 0x6420u : 0x7531u));
    const u32 vt_src0 = smem_u32(sm.v[team][0]) + vt_src_t, vt_dst0 = smem_u32(sm.vt[team][hw][0]) + vt_dst_t;
    if (t < 64) *reinterpret_cast<uint4*>(sm.vt[team][hw][t >> 5] + 64 * 64 + (t & 31) * 16) = make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u);
    // the queries of unit u_ (RMS norm, RoPE, FP8) into this warpgroup's query tile
    auto prep_q = [&](int u_, int seq) {
        const int b = u_ / NHP, kvh = (u_ % NHP) * 2 + hw;
            u32 qa[2][4];
            float qv[2][16];
#pragma unroll
            for (int rr = 0; rr < 2; ++rr) {
                const int r = rr ? r1 : r0;
                const u16* src = P.qkv + (size_t)(b * L + r / G) * QKVW + (size_t)(kvh * G + r % G) * D;
#pragma unroll
                for (int ksx = 0; ksx < 2; ++ksx)
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const uint2 raw = *reinterpret_cast<const uint2*>(src + ksx * 32 + h * 16 + cq);
                        qv[rr][ksx * 8 + h * 4 + 0] = bf16_to_f(raw.x & 0xffff);
                        qv[rr][ksx * 8 + h * 4 + 1] = bf16_to_f(raw.x >> 16);
                        qv[rr][ksx * 8 + h * 4 + 2] = bf16_to_f(raw.y & 0xffff);
                        qv[rr][ksx * 8 + h * 4 + 3] = bf16_to_f(raw.y >> 16);
                    }
            }
#pragma unroll
            for (int rr = 0; rr < 2; ++rr) {
                float ss = 0.f;
#pragma unroll
                for (int e = 0; e < 16; ++e) ss += qv[rr][e] * qv[rr][e];
                ss += __shfl_xor_sync(0xffffffff, ss, 1);
                ss += __shfl_xor_sync(0xffffffff, ss, 2);
                const float rs = rsqrtf(ss / D + 1e-5f);
                const float pos = (float)(seq + (rr ? j1 : j0));
#pragma unroll
                for (int ksx = 0; ksx < 2; ++ksx)
#pragma unroll
                    for (int h = 0; h < 2; ++h)
#pragma unroll
                        for (int e = 0; e < 4; e += 2) {
                            float x0 = qv[rr][ksx * 8 + h * 4 + e] * rs, x1 = qv[rr][ksx * 8 + h * 4 + e + 1] * rs;
                            if (P.has_rope) {
                                const int dim = ksx * 32 + h * 16 + cq + e;
                                float cs, sn; cos_sin(pos * P.inv_freq[dim >> 1], cs, sn);
                                const float y0 = x0 * cs - x1 * sn, y1 = x0 * sn + x1 * cs;
                                x0 = y0; x1 = y1;
                            }
                            qv[rr][ksx * 8 + h * 4 + e] = x0; qv[rr][ksx * 8 + h * 4 + e + 1] = x1;
                        }
            }
#pragma unroll
            for (int ksx = 0; ksx < 2; ++ksx)
#pragma unroll
                for (int h = 0; h < 2; ++h)
#pragma unroll
                    for (int rr = 0; rr < 2; ++rr) {
                        const float* v = &qv[rr][ksx * 8 + h * 4];
                        qa[ksx][h * 2 + rr] = (u32)f2e4m3x2(v[0], v[1]) | ((u32)f2e4m3x2(v[2], v[3]) << 16);
                    }
#pragma unroll
            for (int ksx = 0; ksx < 2; ++ksx)
#pragma unroll
                for (int h = 0; h < 2; ++h)
#pragma unroll
                    for (int rr = 0; rr < 2; ++rr) {
                        const int kb = ksx * 32 + h * 16 + cq;
                        asm volatile("st.shared.b32 [%0], %1;\n" :: "r"(smem_u32(sm.q[team][hw]) + ksw_off(rr ? r1 : r0, kb >> 4) + (kb & 15)), "r"(qa[ksx][h * 2 + rr]) : "memory");
                    }
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    };
    // the block's new keys / values of unit u_ (team 0): normalized, RoPE'd, E4M3, stored to the cache and to
    // this warpgroup's new-token tiles (in its V^T buffer)
    unsigned char* vn16 = reinterpret_cast<unsigned char*>(sm.vt[team][hw][0]);   // 16 rows f16 swizzled (2 KB)
    unsigned char* kn = vn16 + 2048;                                               // 16 rows K-major SW64 (1 KB)
    auto prep_new = [&](int u_, int seq) {
        const int b = u_ / NHP, kvh = (u_ % NHP) * 2 + hw;
            if (t < 8 * L) {
                const int i = t >> 3, d0 = (t & 7) * 8;
                const u16* src = P.qkv + (size_t)(b * L + i) * QKVW + (size_t)(P.HQ + kvh) * D;
                float kx[8], vx[8];
                const uint4 kr = *reinterpret_cast<const uint4*>(src + d0);
                const uint4 vr = *reinterpret_cast<const uint4*>(src + P.HKV * D + d0);
                const u32 kw[4] = {kr.x, kr.y, kr.z, kr.w}, vw[4] = {vr.x, vr.y, vr.z, vr.w};
                float ss = 0.f;
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    kx[2 * e] = bf16_to_f(kw[e] & 0xffff); kx[2 * e + 1] = bf16_to_f(kw[e] >> 16);
                    vx[2 * e] = bf16_to_f(vw[e] & 0xffff); vx[2 * e + 1] = bf16_to_f(vw[e] >> 16);
                    ss += kx[2 * e] * kx[2 * e] + kx[2 * e + 1] * kx[2 * e + 1];
                }
                ss += __shfl_xor_sync(0xffffffff, ss, 1);
                ss += __shfl_xor_sync(0xffffffff, ss, 2);
                ss += __shfl_xor_sync(0xffffffff, ss, 4);
                const float rs = rsqrtf(ss / D + 1e-5f);
                const float pos = (float)(seq + i);
#pragma unroll
                for (int e = 0; e < 8; e += 2) {
                    float x0 = kx[e] * rs, x1 = kx[e + 1] * rs;
                    if (P.has_rope) {
                        float cs, sn; cos_sin(pos * P.inv_freq[(d0 + e) >> 1], cs, sn);
                        const float y0 = x0 * cs - x1 * sn, y1 = x0 * sn + x1 * cs; x0 = y0; x1 = y1;
                    }
                    kx[e] = x0 / ks; kx[e + 1] = x1 / ks;
                }
                u32 k8[2], v8[2];
                k8[0] = (u32)f2e4m3x2(kx[0], kx[1]) | ((u32)f2e4m3x2(kx[2], kx[3]) << 16);
                k8[1] = (u32)f2e4m3x2(kx[4], kx[5]) | ((u32)f2e4m3x2(kx[6], kx[7]) << 16);
                v8[0] = (u32)f2e4m3x2(vx[0] / vs, vx[1] / vs) | ((u32)f2e4m3x2(vx[2] / vs, vx[3] / vs) << 16);
                v8[1] = (u32)f2e4m3x2(vx[4] / vs, vx[5] / vs) | ((u32)f2e4m3x2(vx[6] / vs, vx[7] / vs) << 16);
                const long long row = P.cache_loc[b * L + i];
                *reinterpret_cast<uint2*>(P.k_cache + row * (P.HKV * D) + kvh * D + d0) = make_uint2(k8[0], k8[1]);
                *reinterpret_cast<uint2*>(P.v_cache + row * (P.HKV * D) + kvh * D + d0) = make_uint2(v8[0], v8[1]);
                *reinterpret_cast<uint2*>(kn + ksw_off(i, d0 >> 4) + (d0 & 8)) = make_uint2(k8[0], k8[1]);
                uint4 vh;
                vh.x = e4m3x2_to_f16x2(v8[0] & 0xffff); vh.y = e4m3x2_to_f16x2(v8[0] >> 16);
                vh.z = e4m3x2_to_f16x2(v8[1] & 0xffff); vh.w = e4m3x2_to_f16x2(v8[1] >> 16);
                *reinterpret_cast<uint4*>(vn16 + v16_off(i, d0 >> 3)) = vh;
            }
            for (int idx = t; idx < (16 - L) * 8; idx += 128) {
                const int i = L + idx / 8, d0 = (idx % 8) * 8;
                *reinterpret_cast<uint2*>(kn + ksw_off(i, d0 >> 4) + (d0 & 8)) = make_uint2(0, 0);
                *reinterpret_cast<uint4*>(vn16 + v16_off(i, d0 >> 3)) = make_uint4(0, 0, 0, 0);
            }
    };
    if (hw == 0) for (int j = 0; j < 4; ++j) stage_pair(j);     // (positions known at entry)
    const int NQ = (seq + 2 * BN - 1) / (2 * BN);                 // the unit's pairs
    const int KC = c < NQ ? (NQ - 1 - c) / P.P + 1 : 0;           // this CTA's
    const int NPT = (KC - team + 1) >> 1, NPO = (KC - (team ^ 1) + 1) >> 1;
    const int end = seq;
    // the first gathers go out as soon as the page table and seq_lens are in: before the issuing warpgroup's
    // query prep (team 0; team 1 too without the stagger)
    const bool early = hw == 1 && (team == 0 || !STAG);
    if (early) for (int j = 0; j < min(AHEAD == 2 ? 2 : 1, NPT); ++j) issue(j);
    prep_q(0, seq);
    if (team == 1 && c == P.P - 1) prep_new(0, seq);
    if (hw == 1 && !early) {
        if (NPO > 0 && NPT > 0) mbar_wait(&sm.go, 0);   // team 0's first pair landed
        for (int j = 0; j < min(AHEAD == 2 ? 2 : 1, NPT); ++j) issue(j);
    }
    if (hw == 1) pp4_arrive(wg);   // warpgroup 0 of each team goes first
    {
        float o[36];
#pragma unroll
        for (int i = 0; i < 36; ++i) o[i] = 0.f;
        Soft st; st.m[0] = st.m[1] = -INFINITY; st.l[0] = st.l[1] = 0.f;
        if (team == 1 && c == P.P - 1) {
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
            wg_bar(8 + wg);
            float s16[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) s16[i] = 0.f;
            const u32 kb = smem_u32(kn);
            wgmma_fence();
            wgmma_qk16_ss(s16, qd, make_desc_sw64(kb), 0);
            wgmma_qk16_ss(s16, qd + 2, make_desc_sw64(kb + 32), 1);
            wgmma_commit();
            wgmma_wait<0>();
            float s[32];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int col = 8 * j + cc;
                if (j < 2) {
                    s[j * 4 + 0] = (col <= j0) ? s16[j * 4 + 0] : -INFINITY;
                    s[j * 4 + 1] = (col + 1 <= j0) ? s16[j * 4 + 1] : -INFINITY;
                    s[j * 4 + 2] = (col <= j1) ? s16[j * 4 + 2] : -INFINITY;
                    s[j * 4 + 3] = (col + 1 <= j1) ? s16[j * 4 + 3] : -INFINITY;
                } else {
                    s[j * 4 + 0] = s[j * 4 + 1] = s[j * 4 + 2] = s[j * 4 + 3] = -INFINITY;
                }
            }
            u32 pa[4][4];
            softmax_tile(s, st, o, f, pa);
            wgmma_fence();
            wgmma_pv(o, pa[0], make_desc_sw128(smem_u32(vn16)));
            wgmma_commit();
            wgmma_wait<0>();
            wg_bar(8 + wg);   // the new tokens' buffer is the loop's converted-V buffer
            o[33] += st.l[0]; o[35] += st.l[1];
        }
        if (NPT > 0) {
            u32 pa[4][4];
#define VCONV(STG, VB)                                                                                              \
            {                                                                                                       \
                const u32 src = vt_src0 + (STG) * (2 * KH), dst = vt_dst0 + (VB), selB = selA ^ 0x1111u;           \
                u32 x0, x1, x2, x3, x4, x5, x6, x7;                                                                 \
                ldsm_x4_t(x0, x1, x2, x3, src);                                                                     \
                ldsm_x4_t(x4, x5, x6, x7, src + 32 * 128);                                                          \
                stsm_x4(dst, prmt(x0, x1, selA), prmt(x0, x1, selB), prmt(x2, x3, selA), prmt(x2, x3, selB));       \
                stsm_x4(dst ^ 32, prmt(x4, x5, selA), prmt(x4, x5, selB), prmt(x6, x7, selA), prmt(x6, x7, selB));  \
            }
#define TILE_MASK(S, TBASE)                                                                                         \
            {                                                                                                       \
                const int w0 = seq + j0 - P.window + 1, w1 = seq + j1 - P.window + 1;                               \
                _Pragma("unroll")                                                                                   \
                for (int j = 0; j < 8; ++j)                                                                         \
                    _Pragma("unroll")                                                                               \
                    for (int e = 0; e < 2; ++e) {                                                                   \
                        const int tok = (TBASE) + 8 * j + cc + e;                                                   \
                        bool ok0 = tok < end, ok1 = tok < end;                                                      \
                        if (P.window > 0) { ok0 = ok0 && tok >= w0; ok1 = ok1 && tok >= w1; }                       \
                        if (!ok0) S[j * 4 + e] = -INFINITY;                                                         \
                        if (!ok1) S[j * 4 + 2 + e] = -INFINITY;                                                     \
                    }                                                                                               \
            }
            for (int j = 0; j < NPT; ++j) {
                const int sl = j & 1;
                if (j == 0) {
                    mbar_wait(&sm.full[team][sl], (j >> 1) & 1);
                    if (STAG && hw == 1 && team == 0) mbar_arrive(&sm.go);
                    if ((AHEAD == 1 || AHEAD == 3) && hw == 1 && j + 1 < NPT) issue(j + 1);
                    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
                    pp4_sync(wg);
                }
                float sa[32], sb[32];
                const u64 kdA = ((u64)kk_hi << 32) | (kd_lo0 + sl * ((4 * KH) >> 4));
                const u64 kdB = kdA + ((2 * KH) >> 4);
                wgmma_fence();
                wgmma_qk_ss0(sa, qd, kdA);
                wgmma_qk_ss(sa, qd + 2, kdA + 2, 1);
                wgmma_qk_ss0(sb, qd, kdB);
                wgmma_qk_ss(sb, qd + 2, kdB + 2, 1);
                wgmma_commit();
                wgmma_wait<0>();
                pp4_arrive(wg);
                const int tbA = 128 * (c + P.P * (2 * j + team)), tbB = tbA + BN;
                if (tbA + BN > end) TILE_MASK(sa, tbA)
                if (tbB + BN > end) TILE_MASK(sb, tbB)
                float mx0, mx1;
                VCONV(2 * sl, 0)
                rowmax8x2(sa, sb, mx0, mx1);
                VCONV(2 * sl + 1, VTB)
                mbar_arrive(&sm.empty[team][sl]);
                if (hw == 0) { if (j + 4 < NPT) stage_pair(j + 4); }
                else if ((AHEAD == 2 || AHEAD == 3) && j + 2 < NPT) issue(j + 2);
                softexp8x2v(sa, sb, st, o, f, pa, mx0, mx1);
                asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
                pp4_sync(wg);
                wgmma_fence();
                wgmma_pv72(o, pa[0], vtd);
                wgmma_pv72(o, pa[1], vtd + 2);
                wgmma_pv72(o, pa[2], vtd + (VTB >> 4));
                wgmma_pv72(o, pa[3], vtd + (VTB >> 4) + 2);
                wgmma_commit();
                if (j + 1 < NPT) {
                    mbar_wait(&sm.full[team][sl ^ 1], ((j + 1) >> 1) & 1);
                    if (AHEAD == 1 && hw == 1 && j + 2 < NPT) issue(j + 2);
                    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
                }
                wgmma_wait<0>();
            }
#undef VCONV
#undef TILE_MASK
            pp4_arrive(wg);
        }

        // ---- team 1 hands its state to team 0 (same head), which merges it and writes the partial
        if (team == 1) {
#pragma unroll
            for (int i = 0; i < 36; ++i) sm.x[hw][i][t] = o[i];
            sm.x[hw][36][t] = st.m[0]; sm.x[hw][37][t] = st.m[1];
            asm volatile("bar.arrive %0, 256;\n" :: "r"(12 + hw) : "memory");
            asm volatile("bar.sync %0, 256;\n" :: "r"(14 + hw) : "memory");   // x is free again
        } else {
        asm volatile("bar.sync %0, 256;\n" :: "r"(12 + hw) : "memory");
        {
            const float m10 = sm.x[hw][36][t], m11 = sm.x[hw][37][t];
            const float mn0 = fmaxf(st.m[0], m10), mn1 = fmaxf(st.m[1], m11);
            const float mu0 = mn0 == -INFINITY ? 0.f : mn0, mu1 = mn1 == -INFINITY ? 0.f : mn1;
            const float a0 = ex2(st.m[0] - mu0), a1 = ex2(st.m[1] - mu1);
            const float b0 = ex2(m10 - mu0), b1 = ex2(m11 - mu1);
#pragma unroll
            for (int j = 0; j < 9; ++j) {
                o[j * 4 + 0] = o[j * 4 + 0] * a0 + sm.x[hw][j * 4 + 0][t] * b0;
                o[j * 4 + 1] = o[j * 4 + 1] * a0 + sm.x[hw][j * 4 + 1][t] * b0;
                o[j * 4 + 2] = o[j * 4 + 2] * a1 + sm.x[hw][j * 4 + 2][t] * b1;
                o[j * 4 + 3] = o[j * 4 + 3] * a1 + sm.x[hw][j * 4 + 3][t] * b1;
            }
            st.m[0] = mn0; st.m[1] = mn1;
        }
        asm volatile("bar.arrive %0, 256;\n" :: "r"(14 + hw) : "memory");

        // ---- the CTA's partial: normalized output and log2-sum-exp for rows r0, r1 (slot c)
        float l0 = o[33] - o[32], l1 = o[35] - o[34];
        l0 += __shfl_xor_sync(0xffffffff, l0, 1);
        l0 += __shfl_xor_sync(0xffffffff, l0, 2);
        l1 += __shfl_xor_sync(0xffffffff, l1, 1);
        l1 += __shfl_xor_sync(0xffffffff, l1, 2);
        l0 += o[32]; l1 += o[34];
        const float inv0 = (l0 > 0.f) ? vs / l0 : 0.f, inv1 = (l1 > 0.f) ? vs / l1 : 0.f;
        const size_t slot = (size_t)c * 2 + hw;
        float* po0 = P.po + (slot * M + r0) * D;
        float* po1 = P.po + (slot * M + r1) * D;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            *reinterpret_cast<float2*>(po0 + 8 * j + cc) = make_float2(o[j * 4 + 0] * inv0, o[j * 4 + 1] * inv0);
            *reinterpret_cast<float2*>(po1 + 8 * j + cc) = make_float2(o[j * 4 + 2] * inv1, o[j * 4 + 3] * inv1);
        }
        if ((lane & 3) == 0) {
            P.plse[slot * M + r0] = st.m[0] + (__log2f(l0 > 0.f ? l0 : 1.f) - PSH);
            P.plse[slot * M + r1] = st.m[1] + (__log2f(l1 > 0.f ? l1 : 1.f) - PSH);
        }
        }
    }
    cp_wait<0>();
    if (hw == 0) pp4_sync(wg);
#if FMERGE
    // ---- in-kernel merge: every CTA publishes its partial (release add on P.sync[0]), waits for all P, then CTA
    // c < 2M merges output row c over the P slots (+ RMSNorm, gate); the last CTA out resets the counters.
    {
        const int M2 = 16 * L;                     // rows of the unit (KV-head major)
        const int row = c, kvl = row / (M2 / 2), rin = row % (M2 / 2);
        const int dl = tid & 15, sl = tid >> 4;    // dim lane (4 dims), slot lane (32)
        const int head = kvl * G + rin % G, tokq = rin / G;
        __syncthreads();                           // (every partial store of this CTA issued)
        if (tid == 0) {                            // (the fence waits for this thread's outstanding accesses: nothing else
            asm volatile("fence.acq_rel.gpu;\n" ::: "memory");   // may be in flight here)
            asm volatile("red.relaxed.gpu.global.add.u32 [%0], 1;\n" :: "l"(P.sync) : "memory");
        }
        uint2 graw = make_uint2(0, 0);
        if (row < M2) graw = *reinterpret_cast<const uint2*>(P.qkv + (size_t)tokq * QKVW + (P.HQ + 2 * P.HKV) * D + head * D + dl * 4);
        if (tid == 0) {
            unsigned v;
            do {
                asm volatile("ld.acquire.gpu.global.u32 %0, [%1];\n" : "=r"(v) : "l"(P.sync) : "memory");
            } while (v < (unsigned)P.P);
        }
        __syncthreads();
        if (row < M2) {
            float* sx = &sm.x[0][0][0];            // scratch: [16 warps] m, den, acc (16 dim lanes x 4)
            float lv[FMK];
            float4 ov[FMK];
#pragma unroll
            for (int k2 = 0; k2 < FMK; ++k2) {
                const int s = min(sl + 32 * k2, P.P - 1);
                lv[k2] = __ldcg(P.plse + (size_t)s * M2 + row);
                ov[k2] = __ldcg(reinterpret_cast<const float4*>(P.po + ((size_t)s * M2 + row) * D + dl * 4));
            }
            float m = -INFINITY;
#pragma unroll
            for (int k2 = 0; k2 < FMK; ++k2) { if (sl + 32 * k2 >= P.P) lv[k2] = -INFINITY; m = fmaxf(m, lv[k2]); }
            m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, 16));
            const int w = tid >> 5;
            if ((tid & 31) == 0) sx[w] = m;
            __syncthreads();
            float mm = sx[0];
#pragma unroll
            for (int i = 1; i < 16; ++i) mm = fmaxf(mm, sx[i]);
            const float mu = mm == -INFINITY ? 0.f : mm;
            float den = 0.f;
            float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
            for (int k2 = 0; k2 < FMK; ++k2) {
                const float wt = ex2(lv[k2] - mu);
                den += wt;
                acc.x = fmaf(wt, ov[k2].x, acc.x); acc.y = fmaf(wt, ov[k2].y, acc.y);
                acc.z = fmaf(wt, ov[k2].z, acc.z); acc.w = fmaf(wt, ov[k2].w, acc.w);
            }
            den += __shfl_xor_sync(0xffffffff, den, 16);
            acc.x += __shfl_xor_sync(0xffffffff, acc.x, 16); acc.y += __shfl_xor_sync(0xffffffff, acc.y, 16);
            acc.z += __shfl_xor_sync(0xffffffff, acc.z, 16); acc.w += __shfl_xor_sync(0xffffffff, acc.w, 16);
            if ((tid & 31) < 16) {
                reinterpret_cast<float4*>(sx + 32)[w * 16 + dl] = acc;
                if (dl == 0) sx[16 + w] = den;
            }
            __syncthreads();
            if (tid < 16) {
                float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
                float dn = 0.f;
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    const float4 b = reinterpret_cast<const float4*>(sx + 32)[i * 16 + dl];
                    a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w; dn += sx[16 + i];
                }
                const float inv = dn > 0.f ? 1.f / dn : 0.f;
                const float o0 = a.x * inv, o1 = a.y * inv, o2 = a.z * inv, o3 = a.w * inv;
                float ss = o0 * o0 + o1 * o1 + o2 * o2 + o3 * o3;
                ss += __shfl_xor_sync(0x0000ffff, ss, 1);
                ss += __shfl_xor_sync(0x0000ffff, ss, 2);
                ss += __shfl_xor_sync(0x0000ffff, ss, 4);
                ss += __shfl_xor_sync(0x0000ffff, ss, 8);
                const float rs = rsqrtf(ss / D + 1e-5f);
                const float g0 = __uint_as_float(graw.x << 16), g1 = __uint_as_float(graw.x & 0xffff0000u);
                const float g2 = __uint_as_float(graw.y << 16), g3 = __uint_as_float(graw.y & 0xffff0000u);
                const float y0 = o0 * rs / (1.f + __expf(-g0)), y1 = o1 * rs / (1.f + __expf(-g1));
                const float y2 = o2 * rs / (1.f + __expf(-g2)), y3 = o3 * rs / (1.f + __expf(-g3));
                u32 p01, p23;
                asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(p01) : "f"(y1), "f"(y0));
                asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(p23) : "f"(y3), "f"(y2));
                *reinterpret_cast<uint2*>(P.out + (size_t)tokq * (P.HQ * D) + head * D + dl * 4) = make_uint2(p01, p23);
            }
        }
        __syncthreads();                           // (this CTA's partial reads are done)
        if (tid == 0) {
            unsigned old;
            asm volatile("atom.relaxed.gpu.global.add.u32 %0, [%1], 1;\n" : "=r"(old) : "l"(P.sync + 1) : "memory");
            if (old == (unsigned)P.P - 1) {        // last out: every CTA is past its wait
                asm volatile("st.relaxed.gpu.global.u32 [%0], 0;\n" :: "l"(P.sync) : "memory");
                asm volatile("st.relaxed.gpu.global.u32 [%0], 0;\n" :: "l"(P.sync + 1) : "memory");
            }
        }
    }
#endif
}

// wide_s4: wide_c4 with a static split for a few units (U <= 8; full layers): unit u (request u / NHP, KV-head pair
// u % NHP) gets C_u >= 1 consecutive CTAs, C_u - 1 proportional to its cached tokens + SW (every CTA computes the
// same table from seq_lens; with U == 1 nothing waits for it). Within the unit, its 128-token pair q (tokens
// 128 q .. 128 q + 127) belongs to the unit's CTA q % C_u as its local pair k = q / C_u, and local pair k to team
// k % 2 (team-local j = k / 2). The unit's last CTA (the fewest pairs) builds and attends the block's new tokens
// (team 1). Rows at or past seq_lens are never read (zero-filled). One partial per CTA (slot c; lse -inf if empty).
#ifndef SW
#define SW 512           // split weight of a unit's fixed costs (tokens)
#endif
#ifndef HSPLIT
#define HSPLIT 0         // 1: an odd last pair of a CTA is split, one 64-token tile per team (both teams then have
                         // the same work)
#endif
// single-tile versions of rowmax8x2 / softexp8x2v (64 score columns; E4M3 P for the two k32 steps of P V)
__device__ __forceinline__ void rowmax8(const float (&sa)[32], float& mx0, float& mx1) {
    mx0 = fmaxf(sa[0], sa[1]); mx1 = fmaxf(sa[2], sa[3]);
#pragma unroll
    for (int j = 1; j < 8; ++j) {
        mx0 = fmaxf(mx0, fmaxf(sa[j * 4 + 0], sa[j * 4 + 1]));
        mx1 = fmaxf(mx1, fmaxf(sa[j * 4 + 2], sa[j * 4 + 3]));
    }
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 1));
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 2));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 1));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 2));
}
__device__ __forceinline__ void softexp8v(float (&sa)[32], Soft& st, float (&o)[36], float f, u32 (&p8)[4][4], float mx0, float mx1) {
    const float mn0 = fmaxf(st.m[0], mx0 * f), mn1 = fmaxf(st.m[1], mx1 * f);
    if (!__all_sync(0xffffffff, (mx0 * f <= st.m[0] + RTAU) & (mx1 * f <= st.m[1] + RTAU))) {
        const float a0 = ex2(st.m[0] - mn0), a1 = ex2(st.m[1] - mn1);
#pragma unroll
        for (int j = 0; j < 9; ++j) {
            o[j * 4 + 0] *= a0; o[j * 4 + 1] *= a0;
            o[j * 4 + 2] *= a1; o[j * 4 + 3] *= a1;
        }
        st.m[0] = mn0; st.m[1] = mn1;
    }
    const float mu0 = (st.m[0] == -INFINITY ? 0.f : st.m[0]) - PSH, mu1 = (st.m[1] == -INFINITY ? 0.f : st.m[1]) - PSH;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        sa[j * 4 + 0] = ex2(fmaf(sa[j * 4 + 0], f, -mu0));
        sa[j * 4 + 1] = ex2(fmaf(sa[j * 4 + 1], f, -mu0));
        sa[j * 4 + 2] = ex2(fmaf(sa[j * 4 + 2], f, -mu1));
        sa[j * 4 + 3] = ex2(fmaf(sa[j * 4 + 3], f, -mu1));
    }
#pragma unroll
    for (int k2 = 0; k2 < 2; ++k2)
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int j = 4 * k2 + 2 * (r >> 1), e = (r & 1) * 2;
            p8[k2][r] = (u32)f2e4m3x2(sa[j * 4 + e], sa[j * 4 + e + 1]) | ((u32)f2e4m3x2(sa[(j + 1) * 4 + e], sa[(j + 1) * 4 + e + 1]) << 16);
        }
}
extern "C" __global__ void __launch_bounds__(512, 1) wide_s4(Params P) {
    extern __shared__ __align__(1024) unsigned char smem_raw[];
    unsigned char* base = smem_raw + ((1024 - (smem_u32(smem_raw) & 1023)) & 1023);
    C4Smem& sm = *reinterpret_cast<C4Smem*>(base);
    asm volatile("griddepcontrol.launch_dependents;\n" ::);
    const int tid = threadIdx.x;
    const int G = P.HQ / P.HKV;
    const int L = P.L;
    const int NHP = P.HKV / 2;
    const int QKVW = (2 * P.HQ + 2 * P.HKV) * D;
    const int c = blockIdx.x;
    const int wg = __shfl_sync(0xffffffff, tid >> 7, 0);
    const int team = wg >> 1, hw = wg & 1;
    const int t = tid & 127;
    const int warp = t >> 5, lane = t & 31;
    const int r0 = warp * 16 + (lane >> 2), r1 = r0 + 8;
    const int j0 = r0 / G, j1 = r1 / G;
    const int cq = (lane & 3) * 4, cc = (lane & 3) * 2;
    // unit table: CTAs [cs, cs + Cu) for unit u; this CTA's unit and index cl within it
    int u = 0, cs = 0, Cu = P.P, seq = 0;
    if (P.U == 1) {
        seq = P.seq_lens[0];                       // (in flight while the page table and the queries load)
    } else {
        long long tot = 0, cum = 0;
        for (int v = 0; v < P.U; ++v) tot += P.seq_lens[v / NHP] + SW;
        for (int v = 0; v < P.U; ++v) {
            const int sv = P.seq_lens[v / NHP];
            const int a = v + (int)((long long)(P.P - P.U) * cum / tot);
            cum += sv + SW;
            const int bnd = v + 1 + (int)((long long)(P.P - P.U) * cum / tot);
            if (c >= a && c < bnd) { u = v; cs = a; Cu = bnd - a; seq = sv; }
        }
    }
    const int cl = c - cs;
    const int b = u / NHP, hp = u % NHP;
    const int ptlen = P.pt_stride * P.page;        // tokens a page-table row covers
    if (TLBW && tid < 2 * 32) {                    // (warm the address translation of the pools before the gathers)
        const unsigned long long off = ((unsigned long long)(c + P.P * (tid >> 1)) << 21);
        if (off < P.kvb) asm volatile("prefetch.global.L2 [%0];\n" :: "l"((tid & 1 ? P.v_cache : P.k_cache) + off));
    }
    if (tid == 0) {
        for (int tm = 0; tm < 2; ++tm) {
            for (int i = 0; i < 2; ++i) { mbar_init(&sm.full[tm][i], 128); mbar_init(&sm.empty[tm][i], 256); }
            for (int i = 0; i < 4; ++i) mbar_init(&sm.ptfull[tm][i], 128);
        }
        mbar_init(&sm.go, 128);
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    __syncthreads();
    const int lr = t >> 3, lch = t & 7;
    const u32 ldst = lr * 128 + ((lch ^ (lr & 7)) << 4);
    // (HSPLIT, odd pair count KC: team-local pair NPF is the CTA's last pair KC - 1, half of it per team)
    int KC = 0, NPF = 0, HALF = 0;
    auto pairq = [&](int j) { return (HSPLIT && HALF && j == NPF) ? cl + Cu * (KC - 1) : cl + Cu * (2 * j + team); };
    auto stage_pair = [&](int j) {                 // warpgroup 0: page-table entry t of team-local pair j
        const int q = cl + Cu * (2 * j + team);   // (team 1's half tile reads team 0's entries of that pair)
        const int tok = 128 * q + t;
        const bool ok = tok < ptlen;
        const int* ptr = P.page_table + (size_t)b * P.pt_stride;
        if (ok && (P.page == 1 || P.page % 64 == 0)) {   // asynchronously: page 1 the row, pages of 64k the page entry
            asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n"
                         :: "r"(smem_u32(&sm.ptb[team][j & 3][t])), "l"(ptr + tok / P.page));
            cp_arrive_noinc(&sm.ptfull[team][j & 3]);
        } else {                                   // (other page sizes: the row, synchronously)
            sm.ptb[team][j & 3][t] = ok ? ptr[tok / P.page] * P.page + tok % P.page : -1;
            mbar_arrive(&sm.ptfull[team][j & 3]);
        }
    };
    auto issue = [&](int j) {                      // warpgroup 1: the K/V rows of local pair j
        const int q = pairq(j);                     // the unit's pair (tokens 128 q ..)
        const bool half = HSPLIT && HALF && j == NPF;    // (this team's tile of it only, into the slot's first tile)
        const int ptt = half ? 0 : team;            // (team 1's half: team 0 staged that pair as its local j)
        mbar_wait(&sm.ptfull[ptt][j & 3], (j >> 2) & 1);
        const int stg = j & 1;
        if (j >= 2) mbar_wait(&sm.empty[team][stg], ((j >> 1) - 1) & 1);
        const size_t hoff = lch * 16 + (size_t)hp * 128;
        const int* pb = sm.ptb[ptt][j & 3] + lr;
        const u32 kdst = smem_u32(sm.k[team][2 * stg]) + ldst, vdst = smem_u32(sm.v[team][2 * stg]) + ldst;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            if (half && h) break;
            const int hs = half ? team : h;          // source tile of the pair
            u32 rows[4];
#pragma unroll
            for (int rr = 0; rr < 4; ++rr) rows[rr] = (u32)pb[64 * hs + 16 * rr];
#pragma unroll
            for (int rr = 0; rr < 4; ++rr) {
                // (pages of 64k: rows[] holds the page entry; the token's row in the page is ((128 q + 64 hs) % page) + 16 rr + lr)
                const size_t off = ((P.page == 1 || P.page % 64 != 0) ? (size_t)rows[rr]
                                    : (size_t)rows[rr] * P.page + (size_t)((128 * q + 64 * hs) % P.page + 16 * rr + lr)) * (NHP * 128) + hoff;
                cp_async16(kdst + 8192 * h + 2048 * rr, P.k_cache + off, 128 * q + 64 * hs + 16 * rr + lr < seq);
                cp_async16(vdst + 8192 * h + 2048 * rr, P.v_cache + off, 128 * q + 64 * hs + 16 * rr + lr < seq);
            }
        }
        cp_arrive_noinc(&sm.full[team][stg]);
    };

    // ---------------- consumers: warpgroup (team, hw) = KV head 2 hp + hw of each segment's unit
    const float ks = *P.k_scale, vs = *P.v_scale;
    const float f = ks * P.qscale;
    const int M = 8 * L;
    const u32 kd_lo0 = ((smem_u32(sm.k[team][0]) + hw * 64) & 0x3FFFF) >> 4 | (1u << 16);
    const u32 kk_hi = (1024u >> 4) | (1u << 30);
    const u32 kd_hi = (512u >> 4) | (2u << 30);
    const u64 qd = ((u64)kd_hi << 32) | ((smem_u32(sm.q[team][hw]) & 0x3FFFF) >> 4 | (1u << 16));
    const u64 vtd = ((u64)kd_hi << 32) | ((smem_u32(sm.vt[team][hw][0]) & 0x3FFFF) >> 4 | (1u << 16));
    const int lm = lane >> 3, lrr = lane & 7;
    const int vrow = 8 * lm + lrr;
    u32 vt_src_t, vt_dst_t, selA;
    asm volatile("mov.b32 %0, %1;\n" : "=r"(vt_src_t) : "r"(vrow * 128 + (((4 * hw + warp) ^ (vrow & 7)) << 4)));
    const int vtdim = 16 * warp + 2 * lrr + ((lm & 1) ? (lrr < 4) : (lrr >= 4));
    asm volatile("mov.b32 %0, %1;\n" : "=r"(vt_dst_t) : "r"(vtdim * 64 + (((lm >> 1) ^ ((vtdim >> 1) & 3)) << 4)));
    asm volatile("mov.b32 %0, %1;\n" : "=r"(selA) : "r"((lane >> 2) < 4 ? 0x6420u : 0x7531u));
    const u32 vt_src0 = smem_u32(sm.v[team][0]) + vt_src_t, vt_dst0 = smem_u32(sm.vt[team][hw][0]) + vt_dst_t;
    if (t < 64) *reinterpret_cast<uint4*>(sm.vt[team][hw][t >> 5] + 64 * 64 + (t & 31) * 16) = make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u);
    // the queries of unit u_ (RMS norm, RoPE, FP8) into this warpgroup's query tile
    auto prep_q = [&](int u_, int seq) {
        const int b = u_ / NHP, kvh = (u_ % NHP) * 2 + hw;
            u32 qa[2][4];
            float qv[2][16];
#pragma unroll
            for (int rr = 0; rr < 2; ++rr) {
                const int r = rr ? r1 : r0;
                const u16* src = P.qkv + (size_t)(b * L + r / G) * QKVW + (size_t)(kvh * G + r % G) * D;
#pragma unroll
                for (int ksx = 0; ksx < 2; ++ksx)
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const uint2 raw = *reinterpret_cast<const uint2*>(src + ksx * 32 + h * 16 + cq);
                        qv[rr][ksx * 8 + h * 4 + 0] = bf16_to_f(raw.x & 0xffff);
                        qv[rr][ksx * 8 + h * 4 + 1] = bf16_to_f(raw.x >> 16);
                        qv[rr][ksx * 8 + h * 4 + 2] = bf16_to_f(raw.y & 0xffff);
                        qv[rr][ksx * 8 + h * 4 + 3] = bf16_to_f(raw.y >> 16);
                    }
            }
#pragma unroll
            for (int rr = 0; rr < 2; ++rr) {
                float ss = 0.f;
#pragma unroll
                for (int e = 0; e < 16; ++e) ss += qv[rr][e] * qv[rr][e];
                ss += __shfl_xor_sync(0xffffffff, ss, 1);
                ss += __shfl_xor_sync(0xffffffff, ss, 2);
                const float rs = rsqrtf(ss / D + 1e-5f);
                const float pos = (float)(seq + (rr ? j1 : j0));
#pragma unroll
                for (int ksx = 0; ksx < 2; ++ksx)
#pragma unroll
                    for (int h = 0; h < 2; ++h)
#pragma unroll
                        for (int e = 0; e < 4; e += 2) {
                            float x0 = qv[rr][ksx * 8 + h * 4 + e] * rs, x1 = qv[rr][ksx * 8 + h * 4 + e + 1] * rs;
                            if (P.has_rope) {
                                const int dim = ksx * 32 + h * 16 + cq + e;
                                float cs, sn; cos_sin(pos * P.inv_freq[dim >> 1], cs, sn);
                                const float y0 = x0 * cs - x1 * sn, y1 = x0 * sn + x1 * cs;
                                x0 = y0; x1 = y1;
                            }
                            qv[rr][ksx * 8 + h * 4 + e] = x0; qv[rr][ksx * 8 + h * 4 + e + 1] = x1;
                        }
            }
#pragma unroll
            for (int ksx = 0; ksx < 2; ++ksx)
#pragma unroll
                for (int h = 0; h < 2; ++h)
#pragma unroll
                    for (int rr = 0; rr < 2; ++rr) {
                        const float* v = &qv[rr][ksx * 8 + h * 4];
                        qa[ksx][h * 2 + rr] = (u32)f2e4m3x2(v[0], v[1]) | ((u32)f2e4m3x2(v[2], v[3]) << 16);
                    }
#pragma unroll
            for (int ksx = 0; ksx < 2; ++ksx)
#pragma unroll
                for (int h = 0; h < 2; ++h)
#pragma unroll
                    for (int rr = 0; rr < 2; ++rr) {
                        const int kb = ksx * 32 + h * 16 + cq;
                        asm volatile("st.shared.b32 [%0], %1;\n" :: "r"(smem_u32(sm.q[team][hw]) + ksw_off(rr ? r1 : r0, kb >> 4) + (kb & 15)), "r"(qa[ksx][h * 2 + rr]) : "memory");
                    }
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    };
    // the block's new keys / values of unit u_ (team 0): normalized, RoPE'd, E4M3, stored to the cache and to
    // this warpgroup's new-token tiles (in its V^T buffer)
    unsigned char* vn16 = reinterpret_cast<unsigned char*>(sm.vt[team][hw][0]);   // 16 rows f16 swizzled (2 KB)
    unsigned char* kn = vn16 + 2048;                                               // 16 rows K-major SW64 (1 KB)
    auto prep_new = [&](int u_, int seq) {
        const int b = u_ / NHP, kvh = (u_ % NHP) * 2 + hw;
            if (t < 8 * L) {
                const int i = t >> 3, d0 = (t & 7) * 8;
                const u16* src = P.qkv + (size_t)(b * L + i) * QKVW + (size_t)(P.HQ + kvh) * D;
                float kx[8], vx[8];
                const uint4 kr = *reinterpret_cast<const uint4*>(src + d0);
                const uint4 vr = *reinterpret_cast<const uint4*>(src + P.HKV * D + d0);
                const u32 kw[4] = {kr.x, kr.y, kr.z, kr.w}, vw[4] = {vr.x, vr.y, vr.z, vr.w};
                float ss = 0.f;
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    kx[2 * e] = bf16_to_f(kw[e] & 0xffff); kx[2 * e + 1] = bf16_to_f(kw[e] >> 16);
                    vx[2 * e] = bf16_to_f(vw[e] & 0xffff); vx[2 * e + 1] = bf16_to_f(vw[e] >> 16);
                    ss += kx[2 * e] * kx[2 * e] + kx[2 * e + 1] * kx[2 * e + 1];
                }
                ss += __shfl_xor_sync(0xffffffff, ss, 1);
                ss += __shfl_xor_sync(0xffffffff, ss, 2);
                ss += __shfl_xor_sync(0xffffffff, ss, 4);
                const float rs = rsqrtf(ss / D + 1e-5f);
                const float pos = (float)(seq + i);
#pragma unroll
                for (int e = 0; e < 8; e += 2) {
                    float x0 = kx[e] * rs, x1 = kx[e + 1] * rs;
                    if (P.has_rope) {
                        float cs, sn; cos_sin(pos * P.inv_freq[(d0 + e) >> 1], cs, sn);
                        const float y0 = x0 * cs - x1 * sn, y1 = x0 * sn + x1 * cs; x0 = y0; x1 = y1;
                    }
                    kx[e] = x0 / ks; kx[e + 1] = x1 / ks;
                }
                u32 k8[2], v8[2];
                k8[0] = (u32)f2e4m3x2(kx[0], kx[1]) | ((u32)f2e4m3x2(kx[2], kx[3]) << 16);
                k8[1] = (u32)f2e4m3x2(kx[4], kx[5]) | ((u32)f2e4m3x2(kx[6], kx[7]) << 16);
                v8[0] = (u32)f2e4m3x2(vx[0] / vs, vx[1] / vs) | ((u32)f2e4m3x2(vx[2] / vs, vx[3] / vs) << 16);
                v8[1] = (u32)f2e4m3x2(vx[4] / vs, vx[5] / vs) | ((u32)f2e4m3x2(vx[6] / vs, vx[7] / vs) << 16);
                const long long row = P.cache_loc[b * L + i];
                *reinterpret_cast<uint2*>(P.k_cache + row * (P.HKV * D) + kvh * D + d0) = make_uint2(k8[0], k8[1]);
                *reinterpret_cast<uint2*>(P.v_cache + row * (P.HKV * D) + kvh * D + d0) = make_uint2(v8[0], v8[1]);
                *reinterpret_cast<uint2*>(kn + ksw_off(i, d0 >> 4) + (d0 & 8)) = make_uint2(k8[0], k8[1]);
                uint4 vh;
                vh.x = e4m3x2_to_f16x2(v8[0] & 0xffff); vh.y = e4m3x2_to_f16x2(v8[0] >> 16);
                vh.z = e4m3x2_to_f16x2(v8[1] & 0xffff); vh.w = e4m3x2_to_f16x2(v8[1] >> 16);
                *reinterpret_cast<uint4*>(vn16 + v16_off(i, d0 >> 3)) = vh;
            }
            for (int idx = t; idx < (16 - L) * 8; idx += 128) {
                const int i = L + idx / 8, d0 = (idx % 8) * 8;
                *reinterpret_cast<uint2*>(kn + ksw_off(i, d0 >> 4) + (d0 & 8)) = make_uint2(0, 0);
                *reinterpret_cast<uint4*>(vn16 + v16_off(i, d0 >> 3)) = make_uint4(0, 0, 0, 0);
            }
    };
    if (hw == 0) for (int j = 0; j < 4; ++j) stage_pair(j);     // (positions known at entry)
    const int NQ = (seq + 2 * BN - 1) / (2 * BN);                 // the unit's pairs
    KC = cl < NQ ? (NQ - 1 - cl) / Cu + 1 : 0;                    // this CTA's
    NPF = HSPLIT ? KC >> 1 : (KC - team + 1) >> 1;                // full pairs of this team
    HALF = HSPLIT ? KC & 1 : 0;
    const int NPT = NPF + HALF, NPO = HSPLIT ? NPT : (KC - (team ^ 1) + 1) >> 1;
    const int end = seq;
    // the first gathers go out as soon as the page table and seq_lens are in: before the issuing warpgroup's
    // query prep (team 0; team 1 too without the stagger)
    const bool early = hw == 1 && (team == 0 || !STAG);
    if (early) for (int j = 0; j < min(AHEAD == 2 ? 2 : 1, NPT); ++j) issue(j);
    prep_q(u, seq);
    if (team == 1 && cl == Cu - 1) prep_new(u, seq);
    if (hw == 1 && !early) {
        if (NPO > 0 && NPT > 0) mbar_wait(&sm.go, 0);   // team 0's first pair landed
        for (int j = 0; j < min(AHEAD == 2 ? 2 : 1, NPT); ++j) issue(j);
    }
    if (hw == 1) pp4_arrive(wg);   // warpgroup 0 of each team goes first
    {
        float o[36];
#pragma unroll
        for (int i = 0; i < 36; ++i) o[i] = 0.f;
        Soft st; st.m[0] = st.m[1] = -INFINITY; st.l[0] = st.l[1] = 0.f;
        if (team == 1 && cl == Cu - 1) {
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
            wg_bar(8 + wg);
            float s16[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) s16[i] = 0.f;
            const u32 kb = smem_u32(kn);
            wgmma_fence();
            wgmma_qk16_ss(s16, qd, make_desc_sw64(kb), 0);
            wgmma_qk16_ss(s16, qd + 2, make_desc_sw64(kb + 32), 1);
            wgmma_commit();
            wgmma_wait<0>();
            float s[32];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int col = 8 * j + cc;
                if (j < 2) {
                    s[j * 4 + 0] = (col <= j0) ? s16[j * 4 + 0] : -INFINITY;
                    s[j * 4 + 1] = (col + 1 <= j0) ? s16[j * 4 + 1] : -INFINITY;
                    s[j * 4 + 2] = (col <= j1) ? s16[j * 4 + 2] : -INFINITY;
                    s[j * 4 + 3] = (col + 1 <= j1) ? s16[j * 4 + 3] : -INFINITY;
                } else {
                    s[j * 4 + 0] = s[j * 4 + 1] = s[j * 4 + 2] = s[j * 4 + 3] = -INFINITY;
                }
            }
            u32 pa[4][4];
            softmax_tile(s, st, o, f, pa);
            wgmma_fence();
            wgmma_pv(o, pa[0], make_desc_sw128(smem_u32(vn16)));
            wgmma_commit();
            wgmma_wait<0>();
            wg_bar(8 + wg);   // the new tokens' buffer is the loop's converted-V buffer
            o[33] += st.l[0]; o[35] += st.l[1];
        }
        if (NPT > 0) {
            u32 pa[4][4];
#define VCONV(STG, VB)                                                                                              \
            {                                                                                                       \
                const u32 src = vt_src0 + (STG) * (2 * KH), dst = vt_dst0 + (VB), selB = selA ^ 0x1111u;           \
                u32 x0, x1, x2, x3, x4, x5, x6, x7;                                                                 \
                ldsm_x4_t(x0, x1, x2, x3, src);                                                                     \
                ldsm_x4_t(x4, x5, x6, x7, src + 32 * 128);                                                          \
                stsm_x4(dst, prmt(x0, x1, selA), prmt(x0, x1, selB), prmt(x2, x3, selA), prmt(x2, x3, selB));       \
                stsm_x4(dst ^ 32, prmt(x4, x5, selA), prmt(x4, x5, selB), prmt(x6, x7, selA), prmt(x6, x7, selB));  \
            }
#define TILE_MASK(S, TBASE)                                                                                         \
            {                                                                                                       \
                const int w0 = seq + j0 - P.window + 1, w1 = seq + j1 - P.window + 1;                               \
                _Pragma("unroll")                                                                                   \
                for (int j = 0; j < 8; ++j)                                                                         \
                    _Pragma("unroll")                                                                               \
                    for (int e = 0; e < 2; ++e) {                                                                   \
                        const int tok = (TBASE) + 8 * j + cc + e;                                                   \
                        bool ok0 = tok < end, ok1 = tok < end;                                                      \
                        if (P.window > 0) { ok0 = ok0 && tok >= w0; ok1 = ok1 && tok >= w1; }                       \
                        if (!ok0) S[j * 4 + e] = -INFINITY;                                                         \
                        if (!ok1) S[j * 4 + 2 + e] = -INFINITY;                                                     \
                    }                                                                                               \
            }
            for (int j = 0; j < NPF; ++j) {
                const int sl = j & 1;
                if (j == 0) {
                    mbar_wait(&sm.full[team][sl], (j >> 1) & 1);
                    if (STAG && hw == 1 && team == 0) mbar_arrive(&sm.go);
                    if ((AHEAD == 1 || AHEAD == 3) && hw == 1 && j + 1 < NPT) issue(j + 1);
                    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
                    pp4_sync(wg);
                }
                float sa[32], sb[32];
                const u64 kdA = ((u64)kk_hi << 32) | (kd_lo0 + sl * ((4 * KH) >> 4));
                const u64 kdB = kdA + ((2 * KH) >> 4);
                wgmma_fence();
                wgmma_qk_ss0(sa, qd, kdA);
                wgmma_qk_ss(sa, qd + 2, kdA + 2, 1);
                wgmma_qk_ss0(sb, qd, kdB);
                wgmma_qk_ss(sb, qd + 2, kdB + 2, 1);
                wgmma_commit();
                wgmma_wait<0>();
                pp4_arrive(wg);
                const int tbA = 128 * pairq(j), tbB = tbA + BN;
                if (tbA + BN > end) TILE_MASK(sa, tbA)
                if (tbB + BN > end) TILE_MASK(sb, tbB)
                float mx0, mx1;
                VCONV(2 * sl, 0)
                rowmax8x2(sa, sb, mx0, mx1);
                VCONV(2 * sl + 1, VTB)
                mbar_arrive(&sm.empty[team][sl]);
                if (hw == 0) { if (j + 4 < NPT) stage_pair(j + 4); }
                else if ((AHEAD == 2 || AHEAD == 3) && j + 2 < NPT) issue(j + 2);
                softexp8x2v(sa, sb, st, o, f, pa, mx0, mx1);
                asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
                pp4_sync(wg);
                wgmma_fence();
                wgmma_pv72(o, pa[0], vtd);
                wgmma_pv72(o, pa[1], vtd + 2);
                wgmma_pv72(o, pa[2], vtd + (VTB >> 4));
                wgmma_pv72(o, pa[3], vtd + (VTB >> 4) + 2);
                wgmma_commit();
                if (j + 1 < NPT) {
                    mbar_wait(&sm.full[team][sl ^ 1], ((j + 1) >> 1) & 1);
                    if (AHEAD == 1 && hw == 1 && j + 2 < NPT) issue(j + 2);
                    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
                }
                wgmma_wait<0>();
            }
            if (HSPLIT && HALF) {                  // this team's tile of the CTA's last (odd) pair
                const int j = NPF, sl = j & 1;
                if (j == 0) {
                    mbar_wait(&sm.full[team][sl], 0);
                    if (STAG && hw == 1 && team == 0) mbar_arrive(&sm.go);
                    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
                    pp4_sync(wg);
                }
                float sa[32];
                const u64 kdA = ((u64)kk_hi << 32) | (kd_lo0 + sl * ((4 * KH) >> 4));
                wgmma_fence();
                wgmma_qk_ss0(sa, qd, kdA);
                wgmma_qk_ss(sa, qd + 2, kdA + 2, 1);
                wgmma_commit();
                wgmma_wait<0>();
                pp4_arrive(wg);
                const int tbA = 128 * pairq(j) + 64 * team;
                if (tbA + BN > end) TILE_MASK(sa, tbA)
                float mx0, mx1;
                VCONV(2 * sl, 0)
                rowmax8(sa, mx0, mx1);
                mbar_arrive(&sm.empty[team][sl]);
                softexp8v(sa, st, o, f, pa, mx0, mx1);
                asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
                pp4_sync(wg);
                wgmma_fence();
                wgmma_pv72(o, pa[0], vtd);
                wgmma_pv72(o, pa[1], vtd + 2);
                wgmma_commit();
                wgmma_wait<0>();
            }
#undef VCONV
#undef TILE_MASK
            pp4_arrive(wg);
        }

        // ---- team 1 hands its state to team 0 (same head), which merges it and writes the partial
        if (team == 1) {
#pragma unroll
            for (int i = 0; i < 36; ++i) sm.x[hw][i][t] = o[i];
            sm.x[hw][36][t] = st.m[0]; sm.x[hw][37][t] = st.m[1];
            asm volatile("bar.arrive %0, 256;\n" :: "r"(12 + hw) : "memory");
            asm volatile("bar.sync %0, 256;\n" :: "r"(14 + hw) : "memory");   // x is free again
        } else {
        asm volatile("bar.sync %0, 256;\n" :: "r"(12 + hw) : "memory");
        {
            const float m10 = sm.x[hw][36][t], m11 = sm.x[hw][37][t];
            const float mn0 = fmaxf(st.m[0], m10), mn1 = fmaxf(st.m[1], m11);
            const float mu0 = mn0 == -INFINITY ? 0.f : mn0, mu1 = mn1 == -INFINITY ? 0.f : mn1;
            const float a0 = ex2(st.m[0] - mu0), a1 = ex2(st.m[1] - mu1);
            const float b0 = ex2(m10 - mu0), b1 = ex2(m11 - mu1);
#pragma unroll
            for (int j = 0; j < 9; ++j) {
                o[j * 4 + 0] = o[j * 4 + 0] * a0 + sm.x[hw][j * 4 + 0][t] * b0;
                o[j * 4 + 1] = o[j * 4 + 1] * a0 + sm.x[hw][j * 4 + 1][t] * b0;
                o[j * 4 + 2] = o[j * 4 + 2] * a1 + sm.x[hw][j * 4 + 2][t] * b1;
                o[j * 4 + 3] = o[j * 4 + 3] * a1 + sm.x[hw][j * 4 + 3][t] * b1;
            }
            st.m[0] = mn0; st.m[1] = mn1;
        }
        asm volatile("bar.arrive %0, 256;\n" :: "r"(14 + hw) : "memory");

        // ---- the CTA's partial: normalized output and log2-sum-exp for rows r0, r1 (slot c)
        float l0 = o[33] - o[32], l1 = o[35] - o[34];
        l0 += __shfl_xor_sync(0xffffffff, l0, 1);
        l0 += __shfl_xor_sync(0xffffffff, l0, 2);
        l1 += __shfl_xor_sync(0xffffffff, l1, 1);
        l1 += __shfl_xor_sync(0xffffffff, l1, 2);
        l0 += o[32]; l1 += o[34];
        const float inv0 = (l0 > 0.f) ? vs / l0 : 0.f, inv1 = (l1 > 0.f) ? vs / l1 : 0.f;
        const size_t slot = (size_t)c * 2 + hw;
        float* po0 = P.po + (slot * M + r0) * D;
        float* po1 = P.po + (slot * M + r1) * D;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            *reinterpret_cast<float2*>(po0 + 8 * j + cc) = make_float2(o[j * 4 + 0] * inv0, o[j * 4 + 1] * inv0);
            *reinterpret_cast<float2*>(po1 + 8 * j + cc) = make_float2(o[j * 4 + 2] * inv1, o[j * 4 + 3] * inv1);
        }
        if ((lane & 3) == 0) {
            P.plse[slot * M + r0] = st.m[0] + (__log2f(l0 > 0.f ? l0 : 1.f) - PSH);
            P.plse[slot * M + r1] = st.m[1] + (__log2f(l1 > 0.f ? l1 : 1.f) - PSH);
        }
        }
    }
    cp_wait<0>();
    if (hw == 0) pp4_sync(wg);
#if FMERGE == 4
    // ---- streaming in-kernel merge: every CTA publishes its partial with a flag (fence, flag[c] = 1; one flag per FMST words: the pollers of a flag hit their own line). Output row
    // R = c + P g (g < FMR; unit R / 2M) is merged by row group g (512 / FMR threads, NW warps); warp w of the group
    // owns the unit's CTAs [w SPW, w SPW + SPW): it polls their flags with one relaxed load (lane = CTA), the lanes
    // that see a new flag take the acquire fence, and after __syncwarp the warp loads the new rows (half-warp per
    // row, lane = 4 dims) and folds them into an online max / sum; so after the last CTA publishes only its row is
    // left to read. Then the group combines its warps, RMS-normalizes, gates; the last CTA out clears the flags.
    {
        const int M2 = 16 * L;
        unsigned* flags = P.sync + 32;
        __syncthreads();                           // (every partial store of this CTA issued)
        if (tid == 0) {
            asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
            asm volatile("st.relaxed.gpu.global.u32 [%0], 1;\n" :: "l"(flags + FMST * c) : "memory");
        }
        const int TPR = 512 / FMR, NW = TPR / 32;
        const int g = tid / TPR, gl = tid % TPR, wq = gl >> 5, ln = tid & 31, dl = ln & 15, hh = ln >> 4;
        const int R = c + P.P * g;
        const bool live = R < P.U * M2;
        const int uu = live ? R / M2 : 0, r = R % M2;
        int ucs = 0, uC = P.P;
        if (P.U > 1) {
            long long tot = 0, cum = 0;
            for (int v = 0; v < P.U; ++v) tot += P.seq_lens[v / NHP] + SW;
            for (int v = 0; v < P.U; ++v) {
                const int a = v + (int)((long long)(P.P - P.U) * cum / tot);
                cum += P.seq_lens[v / NHP] + SW;
                const int bnd = v + 1 + (int)((long long)(P.P - P.U) * cum / tot);
                if (v == uu) { ucs = a; uC = bnd - a; }
            }
        }
        const int ob = uu / NHP, ohp = uu % NHP, kvl = r / (M2 / 2), rin = r % (M2 / 2);
        const int head = (ohp * 2 + kvl) * G + rin % G, tokq = ob * L + rin / G;
        uint2 graw = make_uint2(0, 0);
        if (live) graw = *reinterpret_cast<const uint2*>(P.qkv + (size_t)tokq * QKVW + (P.HQ + 2 * P.HKV) * D + head * D + dl * 4);
        const int NWP = NW < FMNW ? NW : FMNW;     // polling warps per row
        const int spw = (uC + NWP - 1) / NWP;      // this warp's CTAs: [ucs + wq spw, + nmine)
        const int c0 = wq * spw, nmine = (live && wq < NWP) ? max(0, min(spw, uC - c0)) : 0;
        float m = -INFINITY, den = 0.f;
        float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
        for (int cb = 0; cb < nmine; cb += 32) {   // (VERIFY FIX: a warp may own more than 32 CTAs)
        const int ncb = min(32, nmine - cb);
        const float* pob = P.po + ((size_t)(ucs + c0 + cb) * M2 + r) * D + dl * 4;
        const float* plb = P.plse + (size_t)(ucs + c0 + cb) * M2 + r;
        unsigned seen = 0u;
        const unsigned all = ncb >= 32 ? 0xffffffffu : ((1u << ncb) - 1u);
        while (seen != all) {
            unsigned f = 0;
            if (ln < ncb && !((seen >> ln) & 1u)) {   // (acquire: the CTA's partial is visible once seen)
                if (FMACQ) asm volatile("ld.acquire.gpu.global.u32 %0, [%1];\n" : "=r"(f) : "l"(flags + FMST * (ucs + c0 + cb + ln)) : "memory");
                else asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];\n" : "=r"(f) : "l"(flags + FMST * (ucs + c0 + cb + ln)) : "memory");
            }
            const unsigned nw = __ballot_sync(0xffffffff, f != 0u);
            if (!nw) { __nanosleep(FMNS); continue; }
            if (!FMACQ && f) asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
            __syncwarp();
            seen |= nw;
            unsigned bits = nw;
            while (bits) {
                int sl_[FMB];
#pragma unroll
                for (int q2 = 0; q2 < FMB; ++q2) {
                    int s0 = -1, s1 = -1;
                    if (bits) { s0 = __ffs(bits) - 1; bits &= bits - 1; }
                    if (bits) { s1 = __ffs(bits) - 1; bits &= bits - 1; }
                    sl_[q2] = hh ? s1 : s0;
                }
                float lv[FMB];
                float4 ov[FMB];
#pragma unroll
                for (int q2 = 0; q2 < FMB; ++q2) {
                    const int s = sl_[q2] < 0 ? 0 : sl_[q2];
                    lv[q2] = __ldcg(plb + (size_t)s * M2);
                    ov[q2] = __ldcg(reinterpret_cast<const float4*>(pob + (size_t)s * M2 * D));
                }
#pragma unroll
                for (int q2 = 0; q2 < FMB; ++q2) {
                    if (sl_[q2] < 0) continue;
                    const float mn = fmaxf(m, lv[q2]);
                    const float mu = mn == -INFINITY ? 0.f : mn;
                    const float sc = ex2(m - mu), wt = ex2(lv[q2] - mu);
                    den = den * sc + wt;
                    acc.x = acc.x * sc + wt * ov[q2].x; acc.y = acc.y * sc + wt * ov[q2].y;
                    acc.z = acc.z * sc + wt * ov[q2].z; acc.w = acc.w * sc + wt * ov[q2].w;
                    m = mn;
                }
            }
        }
        }
        {   // the two half-warps
            const float m2 = __shfl_xor_sync(0xffffffff, m, 16);
            const float mm = fmaxf(m, m2);
            const float mu = mm == -INFINITY ? 0.f : mm;
            const float sc = ex2(m - mu);
            den *= sc; acc.x *= sc; acc.y *= sc; acc.z *= sc; acc.w *= sc;
            den += __shfl_xor_sync(0xffffffff, den, 16);
            acc.x += __shfl_xor_sync(0xffffffff, acc.x, 16); acc.y += __shfl_xor_sync(0xffffffff, acc.y, 16);
            acc.z += __shfl_xor_sync(0xffffffff, acc.z, 16); acc.w += __shfl_xor_sync(0xffffffff, acc.w, 16);
            m = mm;
        }
        float* sx = &sm.x[0][0][0];
        const int w = tid >> 5;
        if (ln < 16) {
            reinterpret_cast<float4*>(sx + 64)[w * 16 + dl] = acc;
            if (dl == 0) { sx[w] = m; sx[32 + w] = den; }
        }
        __syncthreads();
        if (live && gl < 16) {
            const int w0 = g * NW;
            float mm = -INFINITY;
            for (int i = 0; i < NW; ++i) mm = fmaxf(mm, sx[w0 + i]);
            const float mu = mm == -INFINITY ? 0.f : mm;
            float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
            float dn = 0.f;
            for (int i = 0; i < NW; ++i) {
                const float sc = ex2(sx[w0 + i] - mu);
                const float4 bq = reinterpret_cast<const float4*>(sx + 64)[(w0 + i) * 16 + dl];
                a.x += sc * bq.x; a.y += sc * bq.y; a.z += sc * bq.z; a.w += sc * bq.w; dn += sc * sx[32 + w0 + i];
            }
            const float inv = dn > 0.f ? 1.f / dn : 0.f;
            const float o0 = a.x * inv, o1 = a.y * inv, o2 = a.z * inv, o3 = a.w * inv;
            float ss = o0 * o0 + o1 * o1 + o2 * o2 + o3 * o3;
            ss += __shfl_xor_sync(0x0000ffff, ss, 1);
            ss += __shfl_xor_sync(0x0000ffff, ss, 2);
            ss += __shfl_xor_sync(0x0000ffff, ss, 4);
            ss += __shfl_xor_sync(0x0000ffff, ss, 8);
            const float rs = rsqrtf(ss / D + 1e-5f);
            const float g0 = __uint_as_float(graw.x << 16), g1 = __uint_as_float(graw.x & 0xffff0000u);
            const float g2 = __uint_as_float(graw.y << 16), g3 = __uint_as_float(graw.y & 0xffff0000u);
            const float y0 = o0 * rs / (1.f + __expf(-g0)), y1 = o1 * rs / (1.f + __expf(-g1));
            const float y2 = o2 * rs / (1.f + __expf(-g2)), y3 = o3 * rs / (1.f + __expf(-g3));
            u32 p01, p23;
            asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(p01) : "f"(y1), "f"(y0));
            asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(p23) : "f"(y3), "f"(y2));
            *reinterpret_cast<uint2*>(P.out + (size_t)tokq * (P.HQ * D) + head * D + dl * 4) = make_uint2(p01, p23);
        }
        __syncthreads();                           // (this CTA's flag polls and partial reads are done)
        __shared__ unsigned s_lastout;             // (not sm.go: that word is an mbarrier)
        if (tid == 0) {
            unsigned old;
            asm volatile("atom.relaxed.gpu.global.add.u32 %0, [%1], 1;\n" : "=r"(old) : "l"(P.sync) : "memory");
            s_lastout = old == (unsigned)P.P - 1;
        }
        __syncthreads();
        if (s_lastout) {                               // last out: every CTA is past its polls
            for (int s = tid; s < P.P; s += 512) asm volatile("st.relaxed.gpu.global.u32 [%0], 0;\n" :: "l"(flags + FMST * s) : "memory");
            if (tid == 0) asm volatile("st.relaxed.gpu.global.u32 [%0], 0;\n" :: "l"(P.sync) : "memory");
        }
    }
#elif FMERGE
    // ---- in-kernel merge: every CTA publishes its partial (release add on P.sync[0]), waits for all P, then merges
    // output rows c + P g (g < FMR; row R = unit R / 2M, row R % 2M of it) over the unit's C slots (+ RMSNorm, gate),
    // 512 / FMR threads per row; the last CTA out resets the counters.
    {
        const int M2 = 16 * L;
        const int TPR = 512 / FMR, SLR = TPR / 16;
        const int g = tid / TPR, gl = tid % TPR, dl = gl & 15, sl = gl >> 4;
        const int R = c + P.P * g;
        const bool live = R < P.U * M2;
        const int uu = live ? R / M2 : 0, r = R % M2;
        // the row's unit: CTAs [ucs, ucs + uC)
        int ucs = 0, uC = P.P;
        if (P.U > 1) {
            long long tot = 0, cum = 0;
            for (int v = 0; v < P.U; ++v) tot += P.seq_lens[v / NHP] + SW;
            for (int v = 0; v < P.U; ++v) {
                const int a = v + (int)((long long)(P.P - P.U) * cum / tot);
                cum += P.seq_lens[v / NHP] + SW;
                const int bnd = v + 1 + (int)((long long)(P.P - P.U) * cum / tot);
                if (v == uu) { ucs = a; uC = bnd - a; }
            }
        }
        const int ob = uu / NHP, ohp = uu % NHP, kvl = r / (M2 / 2), rin = r % (M2 / 2);
        const int head = (ohp * 2 + kvl) * G + rin % G, tokq = ob * L + rin / G;
        __syncthreads();                           // (every partial store of this CTA issued)
        if (tid == 0) {                            // (the fence waits for this thread's outstanding accesses: nothing else
            asm volatile("fence.acq_rel.gpu;\n" ::: "memory");   // may be in flight here)
            asm volatile("red.relaxed.gpu.global.add.u32 [%0], 1;\n" :: "l"(P.sync) : "memory");
        }
        uint2 graw = make_uint2(0, 0);
        if (live) graw = *reinterpret_cast<const uint2*>(P.qkv + (size_t)tokq * QKVW + (P.HQ + 2 * P.HKV) * D + head * D + dl * 4);
        if (tid == 0) {
            unsigned v;
            do {
                asm volatile("ld.acquire.gpu.global.u32 %0, [%1];\n" : "=r"(v) : "l"(P.sync) : "memory");
            } while (v < (unsigned)P.P);
        }
        __syncthreads();
        float* sx = &sm.x[0][0][0];                // scratch: per warp m, den, acc (16 dim lanes x 4)
        const int w = tid >> 5;
        float m = -INFINITY, den = 0.f;
        float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
        if (live) {
            const float* pob = P.po + ((size_t)ucs * M2 + r) * D + dl * 4;
            const float* plb = P.plse + (size_t)ucs * M2 + r;
            for (int k0 = 0; k0 < uC; k0 += SLR * FMK) {
                float lv[FMK];
                float4 ov[FMK];
#pragma unroll
                for (int k2 = 0; k2 < FMK; ++k2) {
                    const int s = min(k0 + sl + SLR * k2, uC - 1);
                    lv[k2] = __ldcg(plb + (size_t)s * M2);
                    ov[k2] = __ldcg(reinterpret_cast<const float4*>(pob + (size_t)s * M2 * D));
                }
                float mc = m;
#pragma unroll
                for (int k2 = 0; k2 < FMK; ++k2) { if (k0 + sl + SLR * k2 >= uC) lv[k2] = -INFINITY; mc = fmaxf(mc, lv[k2]); }
                const float mu = mc == -INFINITY ? 0.f : mc;
                const float sc = ex2(m - mu);
                den *= sc; acc.x *= sc; acc.y *= sc; acc.z *= sc; acc.w *= sc;
#pragma unroll
                for (int k2 = 0; k2 < FMK; ++k2) {
                    const float wt = ex2(lv[k2] - mu);
                    den += wt;
                    acc.x = fmaf(wt, ov[k2].x, acc.x); acc.y = fmaf(wt, ov[k2].y, acc.y);
                    acc.z = fmaf(wt, ov[k2].z, acc.z); acc.w = fmaf(wt, ov[k2].w, acc.w);
                }
                m = mc;
            }
        }
        {   // the two slot lanes of this warp (same row: TPR >= 32)
            const float m2 = __shfl_xor_sync(0xffffffff, m, 16);
            const float mm = fmaxf(m, m2);
            const float mu = mm == -INFINITY ? 0.f : mm;
            const float sc = ex2(m - mu);
            den *= sc; acc.x *= sc; acc.y *= sc; acc.z *= sc; acc.w *= sc;
            den += __shfl_xor_sync(0xffffffff, den, 16);
            acc.x += __shfl_xor_sync(0xffffffff, acc.x, 16); acc.y += __shfl_xor_sync(0xffffffff, acc.y, 16);
            acc.z += __shfl_xor_sync(0xffffffff, acc.z, 16); acc.w += __shfl_xor_sync(0xffffffff, acc.w, 16);
            m = mm;
        }
        if ((tid & 31) < 16) {
            reinterpret_cast<float4*>(sx + 64)[w * 16 + dl] = acc;
            if (dl == 0) { sx[w] = m; sx[32 + w] = den; }
        }
        __syncthreads();
        if (live && gl < 16) {
            const int w0 = g * (TPR / 32);
            float mm = -INFINITY;
            for (int i = 0; i < TPR / 32; ++i) mm = fmaxf(mm, sx[w0 + i]);
            const float mu = mm == -INFINITY ? 0.f : mm;
            float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
            float dn = 0.f;
            for (int i = 0; i < TPR / 32; ++i) {
                const float sc = ex2(sx[w0 + i] - mu);
                const float4 bq = reinterpret_cast<const float4*>(sx + 64)[(w0 + i) * 16 + dl];
                a.x += sc * bq.x; a.y += sc * bq.y; a.z += sc * bq.z; a.w += sc * bq.w; dn += sc * sx[32 + w0 + i];
            }
            const float inv = dn > 0.f ? 1.f / dn : 0.f;
            const float o0 = a.x * inv, o1 = a.y * inv, o2 = a.z * inv, o3 = a.w * inv;
            float ss = o0 * o0 + o1 * o1 + o2 * o2 + o3 * o3;
            ss += __shfl_xor_sync(0x0000ffff, ss, 1);
            ss += __shfl_xor_sync(0x0000ffff, ss, 2);
            ss += __shfl_xor_sync(0x0000ffff, ss, 4);
            ss += __shfl_xor_sync(0x0000ffff, ss, 8);
            const float rs = rsqrtf(ss / D + 1e-5f);
            const float g0 = __uint_as_float(graw.x << 16), g1 = __uint_as_float(graw.x & 0xffff0000u);
            const float g2 = __uint_as_float(graw.y << 16), g3 = __uint_as_float(graw.y & 0xffff0000u);
            const float y0 = o0 * rs / (1.f + __expf(-g0)), y1 = o1 * rs / (1.f + __expf(-g1));
            const float y2 = o2 * rs / (1.f + __expf(-g2)), y3 = o3 * rs / (1.f + __expf(-g3));
            u32 p01, p23;
            asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(p01) : "f"(y1), "f"(y0));
            asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(p23) : "f"(y3), "f"(y2));
            *reinterpret_cast<uint2*>(P.out + (size_t)tokq * (P.HQ * D) + head * D + dl * 4) = make_uint2(p01, p23);
        }
        __syncthreads();                           // (this CTA's partial reads are done)
        if (tid == 0) {
            unsigned old;
            asm volatile("atom.relaxed.gpu.global.add.u32 %0, [%1], 1;\n" : "=r"(old) : "l"(P.sync + 1) : "memory");
            if (old == (unsigned)P.P - 1) {        // last out: every CTA is past its wait
                asm volatile("st.relaxed.gpu.global.u32 [%0], 0;\n" :: "l"(P.sync) : "memory");
                asm volatile("st.relaxed.gpu.global.u32 [%0], 0;\n" :: "l"(P.sync + 1) : "memory");
            }
        }
    }
#endif
}
'''





CUDA_NARROW_SRC = r'''
// Decode (L == 1) attention for one (request, KV-head pair) slice: 16 query rows (2 KV heads x 8 q heads,
// block-diagonal over the pair's 128 head dims) against full 128-byte K/V rows.
// Warps 0-3: consumers; warp w owns tokens [16 w, 16 w + 16) of every 64-token tile with its own online
// softmax (merged at the end). Warps 4-7: producer gathering K/V rows with cp.async into an NST-stage ring
// (16-byte chunks XOR-swizzled by row so the consumers' 32-bit fragment loads are bank-conflict free).
// mma.sync m16n8k16 FP16 (E4M3 -> FP16 is exact). Head dims are permuted consistently between Q and K
// (and output dims for P V) so every operand fragment comes from one 32-bit shared load per row.
#define INFINITY __int_as_float(0x7f800000)
typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;
#define D 64
#define NBN 64
#ifndef FASTP
#define FASTP 0
#endif
// warp-specialized kernels at two CTAs per SM: the producer warpgroup gives registers to the consumers
// (128 per thread on average; consumers otherwise spill)
#ifndef NREG_P
#define NREG_P 40
#endif
#ifndef NREG_C
#define NREG_C 216
#endif

struct Params {
    const u16* qkv; const int* seq_lens; const long long* cache_loc; const int* page_table;
    unsigned char* k_cache; unsigned char* v_cache; const float* k_scale; const float* v_scale;
    const float* inv_freq; float* po; float* plse; int pt_stride; float qscale;
    int L, HQ, HKV, page, window, has_rope, S, sepnew;
    float* acc; float* accl; int* acnt; int* afb; u16* out;   // AMERGE (narrow_os): atomic cross-CTA merge
    int acnt_off;                                             // AMERGE 2: fallback counters at acnt[acnt_off + u]
};

__device__ __forceinline__ u32 smem_u32(const void* p) { return (u32)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void cp_async16(u32 dst, const void* src, bool pred) {
    int sz = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(sz));
}
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N)); }
__device__ __forceinline__ void mbar_init(u64* b, int cnt) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(smem_u32(b)), "r"(cnt));
}
__device__ __forceinline__ void mbar_arrive(u64* b) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(smem_u32(b)) : "memory");
}
__device__ __forceinline__ void mbar_wait(u64* b, u32 parity) {
    asm volatile("{\n.reg .pred p;\nWAIT_%=: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra WAIT_%=;\n}\n"
                 :: "r"(smem_u32(b)), "r"(parity) : "memory");
}
__device__ __forceinline__ void cp_arrive_noinc(u64* b) {
    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" :: "r"(smem_u32(b)) : "memory");
}
__device__ __forceinline__ float bf16_to_f(u16 x) { return __uint_as_float(((u32)x) << 16); }
__device__ __forceinline__ u16 f2e4m3x2(float lo, float hi) {
    u16 r; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(r) : "f"(hi), "f"(lo)); return r;
}
__device__ __forceinline__ u32 e4m3x2_to_f16x2(u32 x16) {
    u32 r; u16 h = (u16)x16; asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(r) : "h"(h)); return r;
}
// both halves of 4 E4M3 bytes (bytes 0-1 -> lo, 2-3 -> hi); the b32 split lets ptxas read the halves in place
__device__ __forceinline__ void e4m3x4_to_f16x4(u32 w, u32& lo, u32& hi) {
    asm("{\n.reg .b16 l, h;\nmov.b32 {l, h}, %2;\ncvt.rn.f16x2.e4m3x2 %0, l;\ncvt.rn.f16x2.e4m3x2 %1, h;\n}\n"
        : "=r"(lo), "=r"(hi) : "r"(w));
}
__device__ __forceinline__ float h2f(u16 h) { float r; asm("cvt.f32.f16 %0, %1;\n" : "=f"(r) : "h"(h)); return r; }
__device__ __forceinline__ float e4m3_to_f(u32 byte) {
    u32 r = e4m3x2_to_f16x2(byte & 0xff);
    return h2f((u16)(r & 0xffff));
}
__device__ __forceinline__ u32 f2_to_f16x2(float lo, float hi) {
    u32 r; asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo)); return r;
}
__device__ __forceinline__ float ex2(float x) { float r; asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x)); return r; }
__device__ __forceinline__ void cos_sin(float ang, float& c, float& s) {
    float k = rintf(ang * 0.15915494309189535f);
    float r = fmaf(k, -6.28125f, ang);
    r = fmaf(k, -0.0019353071693331003f, r);
    r = fmaf(k, -1.0253131677018246e-11f, r);
    asm("cos.approx.f32 %0, %1;\n" : "=f"(c) : "f"(r));
    asm("sin.approx.f32 %0, %1;\n" : "=f"(s) : "f"(r));
}
__device__ __forceinline__ u32 prmt(u32 a, u32 b, u32 sel) {
    u32 d; asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(b), "r"(sel)); return d;
}
__device__ __forceinline__ void mma16816(float (&d)[4], u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma_e4m3(float (&d)[4], u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// The E4M3 QK steps as FP16 mma.sync (sm_90 has no E4M3 mma.sync: ptxas emulates it by unpacking both operands
// every call). The queries are unpacked once: qh[kh][k32 step] = f16x2 of bytes 0-1 / 2-3 of the A fragments a0
// (dims 4 cq..) and a2 (16 + 4 cq..), so a k32 step is two k16 steps over the even / odd byte pairs (a consistent
// permutation of k between A and B; exact E4M3 products, FP32 accumulation as before).
__device__ __forceinline__ void qh_make(const u32 (&qa)[2][2][2], u32 (&qh)[2][2][4]) {
#pragma unroll
    for (int kh = 0; kh < 2; ++kh)
#pragma unroll
        for (int st = 0; st < 2; ++st) {
            e4m3x4_to_f16x4(qa[kh][st][0], qh[kh][st][0], qh[kh][st][2]);
            e4m3x4_to_f16x4(qa[kh][st][1], qh[kh][st][1], qh[kh][st][3]);
        }
}
// k32 step jj over the pair's 128 dims (0, 1: head 0, rows g; 2, 3: head 1, rows g + 8) with K fragments b0, b1
__device__ __forceinline__ void qk_step(float (&d)[4], const u32 (&qh)[2][2][4], int jj, u32 b0, u32 b1) {
    u32 bl0, bl1, bh0, bh1;
    e4m3x4_to_f16x4(b0, bl0, bh0);
    e4m3x4_to_f16x4(b1, bl1, bh1);
    if (jj < 2) {
        mma16816(d, qh[0][jj][0], 0u, qh[0][jj][1], 0u, bl0, bl1);
        mma16816(d, qh[0][jj][2], 0u, qh[0][jj][3], 0u, bh0, bh1);
    } else {
        mma16816(d, 0u, qh[1][jj - 2][0], 0u, qh[1][jj - 2][1], bl0, bl1);
        mma16816(d, 0u, qh[1][jj - 2][2], 0u, qh[1][jj - 2][3], bh0, bh1);
    }
}
// (the same with masked / shifted halves: kept for narrow_os, where it times better)
__device__ __forceinline__ void qk_step_b(float (&d)[4], const u32 (&qh)[2][2][4], int jj, u32 b0, u32 b1) {
    const u32 bl0 = e4m3x2_to_f16x2(b0 & 0xffff), bl1 = e4m3x2_to_f16x2(b1 & 0xffff);
    const u32 bh0 = e4m3x2_to_f16x2(b0 >> 16), bh1 = e4m3x2_to_f16x2(b1 >> 16);
    if (jj < 2) {
        mma16816(d, qh[0][jj][0], 0u, qh[0][jj][1], 0u, bl0, bl1);
        mma16816(d, qh[0][jj][2], 0u, qh[0][jj][3], 0u, bh0, bh1);
    } else {
        mma16816(d, 0u, qh[1][jj - 2][0], 0u, qh[1][jj - 2][1], bl0, bl1);
        mma16816(d, 0u, qh[1][jj - 2][2], 0u, qh[1][jj - 2][3], bh0, bh1);
    }
}
__device__ __forceinline__ void qh_make_b(const u32 (&qa)[2][2][2], u32 (&qh)[2][2][4]) {
#pragma unroll
    for (int kh = 0; kh < 2; ++kh)
#pragma unroll
        for (int st = 0; st < 2; ++st) {
            qh[kh][st][0] = e4m3x2_to_f16x2(qa[kh][st][0] & 0xffff); qh[kh][st][1] = e4m3x2_to_f16x2(qa[kh][st][1] & 0xffff);
            qh[kh][st][2] = e4m3x2_to_f16x2(qa[kh][st][0] >> 16);    qh[kh][st][3] = e4m3x2_to_f16x2(qa[kh][st][1] >> 16);
        }
}
__device__ __forceinline__ void ldsm_x4(u32& r0, u32& r1, u32& r2, u32& r3, u32 addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr) : "memory");
}
__device__ __forceinline__ u32 swz(int t, int byte) { return t * 128 + ((((byte >> 4) ^ (t & 7)) << 4) | (byte & 15)); }

struct NSmem {
    u64 full[NST];
    u64 empty[NST];
    int ptb[2][512];                               // page-table entries of 8-tile blocks (page == 1)
    alignas(128) unsigned char k[NST][NBN * 128];
    alignas(128) unsigned char v[NST][NBN * 128];
};

#ifndef AM_REP
#define AM_REP 1          // accumulator replicas (slice % AM_REP): fewer reductions per L2 address
#endif
#ifndef AM_LIM
#define AM_LIM 90.f      // |reference-scaled max| bound of the accumulated rows (2^90 keeps FP32 far from overflow)
#endif
#if AMERGE
__device__ __forceinline__ void red_add_v4(float* p, float a, float b, float c, float d) {
    asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(p), "f"(a), "f"(b), "f"(c), "f"(d) : "memory");
}
__device__ __forceinline__ void red_add_f(float* p, float a) {
    asm volatile("red.global.add.f32 [%0], %1;" :: "l"(p), "f"(a) : "memory");
}
__device__ __forceinline__ float ldcg_f(const float* p) { float x; asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(x) : "l"(p)); return x; }
__device__ __forceinline__ int ldcg_i(const int* p) { int x; asm volatile("ld.global.cg.b32 %0, [%1];" : "=r"(x) : "l"(p)); return x; }
__device__ __forceinline__ void gbar_sync(int id) { asm volatile("bar.sync %0, 128;" :: "r"(id) : "memory"); }
__device__ __forceinline__ int gbar_any(int pred, int id) {
    int r;
    asm volatile("{\n.reg .pred p, q;\nsetp.ne.b32 p, %1, 0;\nbar.red.or.pred q, %2, 128, p;\nselp.b32 %0, 1, 0, q;\n}\n"
                 : "=r"(r) : "r"(pred), "r"(id) : "memory");
    return r;
}
// arrival of one 128-thread group (named barrier gbar) at unit u; the last arriver finishes the unit: thread (row,
// d0) owns output dims d0 .. d0 + 7 of row `row` (row = KV head kh * 8 + q head g)
__device__ __forceinline__ void os_arrive(const Params& P, int u, int tid, int gbar, int row, int d0, int half,
                                          uint4 graw, size_t out_off, int* s_flag, float* s_ss) {
    __threadfence();
    gbar_sync(gbar);
    if (tid == 0) *s_flag = (atomicAdd(&P.acnt[u], 1) == P.S);   // S + 1 arrivals per unit
    gbar_sync(gbar);
    if (!*s_flag) return;
    __threadfence();
    float o[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float lt = 0.f;
#pragma unroll
    for (int r = 0; r < AM_REP; ++r) {
        const float* ap = P.acc + ((size_t)u * AM_REP + r) * 1024 + row * 64 + d0;
        float4 x, y;
        asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(x.x), "=f"(x.y), "=f"(x.z), "=f"(x.w) : "l"(ap));
        asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(y.x), "=f"(y.y), "=f"(y.z), "=f"(y.w) : "l"(ap + 4));
        o[0] += x.x; o[1] += x.y; o[2] += x.z; o[3] += x.w; o[4] += y.x; o[5] += y.y; o[6] += y.z; o[7] += y.w;
        lt += ldcg_f(P.accl + (u * AM_REP + r) * 16 + row);
    }
    const int nfb = ldcg_i(P.acnt + gridDim.x + u);      // fallback slots of this unit (counted before arriving)
    float lse = lt > 0.f ? log2f(lt) : -INFINITY;
    const float il = lt > 0.f ? 1.f / lt : 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) o[e] *= il;
    for (int s2 = 0; nfb > 0 && s2 < P.S + P.sepnew; ++s2) {
        const int slot = u * (P.S + P.sepnew) + s2;
        if (ldcg_i(P.afb + slot)) {
            const float ls = ldcg_f(P.plse + (size_t)slot * 16 + row);
            if (ls != -INFINITY) {
                const float mx = fmaxf(lse, ls);
                const float wa = (lse == -INFINITY) ? 0.f : exp2f(lse - mx), wb = exp2f(ls - mx);
                const float* ps = P.po + ((size_t)slot * 16 + row) * 64 + d0;
#pragma unroll
                for (int e = 0; e < 8; ++e) o[e] = (wa * o[e] + wb * ldcg_f(ps + e)) / (wa + wb);
                lse = mx + log2f(wa + wb);
            }
        }
    }
    float ss = 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) ss += o[e] * o[e];
    ss += __shfl_xor_sync(0xffffffff, ss, 1);
    ss += __shfl_xor_sync(0xffffffff, ss, 2);
    if ((tid & 3) == 0) s_ss[row * 2 + half] = ss;
    gbar_sync(gbar);
    const float rs = rsqrtf((s_ss[row * 2] + s_ss[row * 2 + 1]) / D + 1e-5f);
    const u32 gw[4] = {graw.x, graw.y, graw.z, graw.w};
    u32 ow[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const float g0 = bf16_to_f(gw[e] & 0xffff), g1 = bf16_to_f(gw[e] >> 16);
        const float y0 = o[2 * e] * rs / (1.f + __expf(-g0)), y1 = o[2 * e + 1] * rs / (1.f + __expf(-g1));
        u16 b0, b1;
        asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(b0) : "f"(y0));
        asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(b1) : "f"(y1));
        ow[e] = (u32)b0 | ((u32)b1 << 16);
    }
    *reinterpret_cast<uint4*>(P.out + out_off) = make_uint4(ow[0], ow[1], ow[2], ow[3]);
    // reset this unit's accumulator, flags and counter for the next call
#pragma unroll
    for (int r = 0; r < AM_REP; ++r) {
        float* aw = P.acc + ((size_t)u * AM_REP + r) * 1024 + row * 64 + d0;
        *reinterpret_cast<float4*>(aw) = make_float4(0.f, 0.f, 0.f, 0.f);
        *reinterpret_cast<float4*>(aw + 4) = make_float4(0.f, 0.f, 0.f, 0.f);
        if (half == 0 && (tid & 3) == 0) P.accl[(u * AM_REP + r) * 16 + row] = 0.f;   // one thread per row
    }
    if (nfb > 0)
        for (int s2 = tid; s2 < P.S + P.sepnew; s2 += 128) P.afb[u * (P.S + P.sepnew) + s2] = 0;
    if (tid == 0) { P.acnt[u] = 0; P.acnt[gridDim.x + u] = 0; }
}
#endif
#ifndef ILV
#define ILV 0            // full layers: CTA (slice) c takes tiles c, c + S, c + 2S, ... (positions independent of
                         // seq_lens, so the first page-table block is loaded before seq_lens arrives)
#endif
extern "C" __global__ void __launch_bounds__(256, NMINB) narrow_ws(Params P) {
    extern __shared__ __align__(128) unsigned char smem_raw[];
    NSmem& sm = *reinterpret_cast<NSmem*>(smem_raw);
    asm volatile("griddepcontrol.launch_dependents;\n" ::);
    const int tid = threadIdx.x;
    const int G = 8;
    const int NHP = P.HKV / 2;
    const int QKVW = (2 * P.HQ + 2 * P.HKV) * D;
    const int c = blockIdx.x;
    const int SN = P.S + P.sepnew;                 // CTAs per unit (sepnew: slice 0 only builds the new token)
    const int u = c / SN, sl = c % SN;
    const int b = u / NHP, hp = u % NHP;
    // consumers issue their query loads (and slice 0 / warp 0 the new token's) before anything waits
    const int w = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, cq = lane & 3;
    uint2 q_raw[2][4];
    uint2 nk_raw[2][4]; uint4 nv_raw[4]; long long crow = 0;
    const bool do_new = (sl == 0 && w == 0);
    if (tid < 128) {
#pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            const u16* src = P.qkv + (size_t)b * QKVW + (size_t)((2 * hp + kh) * G + g) * D;
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) q_raw[kh][kk] = *reinterpret_cast<const uint2*>(src + 16 * kk + 4 * cq);
        }
        if (do_new) {
            const u16* ksrc = P.qkv + (size_t)b * QKVW + (size_t)(P.HQ + 2 * hp) * D;
            const u16* vsrc = ksrc + P.HKV * D;
#pragma unroll
            for (int kh = 0; kh < 2; ++kh)
#pragma unroll
                for (int kk = 0; kk < 4; ++kk) nk_raw[kh][kk] = *reinterpret_cast<const uint2*>(ksrc + kh * D + 16 * kk + 4 * cq);
#pragma unroll
            for (int mm = 0; mm < 4; ++mm) nv_raw[mm] = *reinterpret_cast<const uint4*>(vsrc + (mm >> 1) * D + 32 * (mm & 1) + 8 * cq);
            crow = P.cache_loc[b];
        }
    }
#if ILV
    // the first page-table block (tiles csl + k S, k = 0..7) is issued before seq_lens is known
    int4 ilv_pt0 = make_int4(0, 0, 0, 0);
    if (tid >= 128 && P.page == 1) {
        const int pti = tid - 128;
        const int tok = (sl - P.sepnew + (pti >> 4) * P.S) * NBN + 4 * (pti & 15);
        const int* ptr = P.page_table + (size_t)b * P.pt_stride + tok;
        if (tok + 3 < P.pt_stride && ((reinterpret_cast<size_t>(ptr) & 15) == 0)) ilv_pt0 = *reinterpret_cast<const int4*>(ptr);
        else {
            if (tok < P.pt_stride) ilv_pt0.x = ptr[0];
            if (tok + 1 < P.pt_stride) ilv_pt0.y = ptr[1];
            if (tok + 2 < P.pt_stride) ilv_pt0.z = ptr[2];
            if (tok + 3 < P.pt_stride) ilv_pt0.w = ptr[3];
        }
    }
#endif
    const int seq = P.seq_lens[b];
    int lo = 0;
    if (P.window > 0) lo = max(seq - P.window + 1, 0);
    const int n_u = seq - lo;
    const int per = max((n_u + P.S - 1) / P.S, 1);
    const int csl = sl - P.sepnew;                 // cached slice index (-1: the new-token-only CTA)
#if ILV
    const int start = lo, end = (csl < 0) ? lo : seq;
    const int ntot = (n_u + NBN - 1) / NBN;
    const int ntiles = (csl >= 0 && csl < ntot) ? (ntot - csl + P.S - 1) / P.S : 0;
    if (!(ntiles > 0 || sl == 0)) return;
#define TILE0(it) (start + (csl + (it) * P.S) * NBN)  /* first position of the CTA's tile it */
#else
    const int start = lo + max(csl, 0) * per;
    const int end = (csl < 0) ? start : min(start + per, seq);
    if (!(start < end || sl == 0)) return;
    const int ntiles = (end > start) ? (end - start + NBN - 1) / NBN : 0;
#define TILE0(it) (start + (it) * NBN)
#endif
    if (tid == 0) {
        for (int i = 0; i < NST; ++i) { mbar_init(&sm.full[i], 128); mbar_init(&sm.empty[i], 128); }
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    __syncthreads();

    if (tid >= 128) {
#if NMINB == 2
        asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(NREG_P));
#endif
        // ---------------- producer warpgroup: warp pw gathers rows 16 pw .. 16 pw + 15 of each tile,
        // 8 lanes per 128-byte row (chunk l % 8), 4 rows per instruction. Page-table entries come from
        // shared memory, staged a block of 8 tiles at a time with the next block's load in flight.
        const int pt_i = tid - 128, pw = pt_i >> 5, l = tid & 31;
        const int* pt_row = P.page_table + (size_t)b * P.pt_stride;
        const int rsub = l >> 3, ch = l & 7;
        auto load_blk = [&](int blk) -> int4 {
            int4 v = make_int4(0, 0, 0, 0);
#if ILV
            const int tok = TILE0(blk * 8 + (pt_i >> 4)) + 4 * (pt_i & 15);
#else
            const int tok = start + blk * 512 + 4 * pt_i;
#endif
            if (P.page == 1 && tok < end) {
                if (tok + 3 < end && ((reinterpret_cast<size_t>(pt_row + tok) & 15) == 0)) v = *reinterpret_cast<const int4*>(pt_row + tok);
                else {
                    v.x = pt_row[tok];
                    if (tok + 1 < end) v.y = pt_row[tok + 1];
                    if (tok + 2 < end) v.z = pt_row[tok + 2];
                    if (tok + 3 < end) v.w = pt_row[tok + 3];
                }
            }
            return v;
        };
        auto bar_prod = [&]() { asm volatile("bar.sync 2, 128;\n" ::: "memory"); };
#if FASTP
        const u32 rowb = P.HKV * D;
        const unsigned char* kbase = P.k_cache + hp * 2 * D + ch * 16;
        const unsigned char* vbase = P.v_cache + hp * 2 * D + ch * 16;
#endif
#if ILV
        int4 nxt = ilv_pt0;
#else
        int4 nxt = load_blk(0);
#endif
        *reinterpret_cast<int4*>(&sm.ptb[0][4 * pt_i]) = nxt;
        nxt = load_blk(1);
        bar_prod();
        for (int it = 0; it < ntiles; ++it) {
            const int stg = it % NST;
            if ((it & 7) == 0 && it > 0) {
                *reinterpret_cast<int4*>(&sm.ptb[(it >> 3) & 1][4 * pt_i]) = nxt;
                nxt = load_blk((it >> 3) + 1);
                bar_prod();
            }
            if (it >= NST) mbar_wait(&sm.empty[stg], ((it / NST) - 1) & 1);
            const u32 kdst = smem_u32(sm.k[stg]), vdst = smem_u32(sm.v[stg]);
            const int* ptbuf = sm.ptb[(it >> 3) & 1] + (it & 7) * NBN;
#if FASTP
            // page size 1 without per-row index arithmetic (faster on long slices, slower on short ones)
            const int lim = end - TILE0(it);
            if (P.page == 1) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int tk = 16 * pw + 4 * i + rsub;
                    const size_t off = (size_t)(unsigned)ptbuf[tk] * rowb;
                    const u32 so = tk * 128 + ((ch ^ (tk & 7)) << 4);
                    cp_async16(kdst + so, kbase + off, tk < lim);
                    cp_async16(vdst + so, vbase + off, tk < lim);
                }
            } else
#endif
            {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int tk = 16 * pw + 4 * i + rsub;
                const int tok = TILE0(it) + tk;
                const bool ok = tok < end;
                int pg;
                if (P.page == 1) pg = ptbuf[tk];
                else pg = ok ? pt_row[tok / P.page] : 0;
                const long long row = (long long)pg * P.page + tok % P.page;
                const size_t off = row * (P.HKV * D) + hp * 2 * D + ch * 16;
                const u32 so = tk * 128 + ((ch ^ (tk & 7)) << 4);
                cp_async16(kdst + so, P.k_cache + off, ok);
                cp_async16(vdst + so, P.v_cache + off, ok);
            }
            }
            cp_arrive_noinc(&sm.full[stg]);
        }
        cp_wait<0>();
        return;
    }

    // ---------------- consumers
#if NMINB == 2
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(NREG_C));
#endif
    const float kscale = *P.k_scale, vscale = *P.v_scale;
    const float f = kscale * P.qscale;             // softmax scale (log2 domain) applied to the scores
    // queries: row g = q head g of KV head 2hp, row g+8 = q head g of KV head 2hp+1; this thread holds
    // dims 16 kk + 4 cq + e (kk 0..3, e 0..3) of each, rounded to E4M3 (as FA3 does) as the A fragments of the
    // m16n8k32 steps over the pair's 128 dims (row g of steps 0, 1 / row g + 8 of steps 2, 3; the other row 0)
    u32 qa[2][2][2];                               // [kh][k32 step][dims 4 cq.. / 16 + 4 cq..]
    float qv[2][4][4];
    // RoPE rotation of dim pair (16 kk + 4 cq + e) / 2 at position seq: shared by both heads' queries and keys
    float rcs[4][2], rsn[4][2];
    if (P.has_rope) {
#pragma unroll
        for (int kk = 0; kk < 4; ++kk)
#pragma unroll
            for (int e2 = 0; e2 < 2; ++e2) cos_sin((float)seq * P.inv_freq[8 * kk + 2 * cq + e2], rcs[kk][e2], rsn[kk][e2]);
    }
    {
#pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            float ss = 0.f;
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                uint2 raw = q_raw[kh][kk];
                qv[kh][kk][0] = bf16_to_f(raw.x & 0xffff); qv[kh][kk][1] = bf16_to_f(raw.x >> 16);
                qv[kh][kk][2] = bf16_to_f(raw.y & 0xffff); qv[kh][kk][3] = bf16_to_f(raw.y >> 16);
#pragma unroll
                for (int e = 0; e < 4; ++e) ss += qv[kh][kk][e] * qv[kh][kk][e];
            }
            ss += __shfl_xor_sync(0xffffffff, ss, 1);
            ss += __shfl_xor_sync(0xffffffff, ss, 2);
            const float rs = rsqrtf(ss / D + 1e-5f);
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
#pragma unroll
                for (int e = 0; e < 4; e += 2) {
                    float x0 = qv[kh][kk][e] * rs, x1 = qv[kh][kk][e + 1] * rs;
                    if (P.has_rope) {
                        const float cs = rcs[kk][e >> 1], sn = rsn[kk][e >> 1];
                        float y0 = x0 * cs - x1 * sn, y1 = x0 * sn + x1 * cs; x0 = y0; x1 = y1;
                    }
                    qv[kh][kk][e] = x0; qv[kh][kk][e + 1] = x1;
                }
                qa[kh][kk >> 1][kk & 1] = (u32)f2e4m3x2(qv[kh][kk][0], qv[kh][kk][1]) | ((u32)f2e4m3x2(qv[kh][kk][2], qv[kh][kk][3]) << 16);
            }
        }
    }
    u32 qh[2][2][4];
    qh_make(qa, qh);
    u32 kofs[2][2];                                // ldmatrix row addresses relative to the stage's K tile
#pragma unroll
    for (int jt = 0; jt < 2; ++jt)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int r = lane & 7, tk = 16 * w + 8 * jt + r, ch = 4 * h + (lane >> 3);
            kofs[jt][h] = tk * 128 + ((ch ^ (tk & 7)) << 4);
        }
    float m_[2] = {-INFINITY, -INFINITY}, l_[2] = {0.f, 0.f};
    float o[16][4];
#pragma unroll
    for (int i = 0; i < 16; ++i) { o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f; }

    if (do_new) {
        // the new token: keys (dims 16 kk + 4 cq + e of each KV head) and values (dims 32 (m&1) + 8 cq + e8 of
        // KV head m >> 1), normalized / RoPE'd / E4M3 as cached, stored by lanes 0..3, attended by warp 0
        float sn2[2];
#pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            float kx[4][4]; float ss = 0.f;
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                uint2 raw = nk_raw[kh][kk];
                kx[kk][0] = bf16_to_f(raw.x & 0xffff); kx[kk][1] = bf16_to_f(raw.x >> 16);
                kx[kk][2] = bf16_to_f(raw.y & 0xffff); kx[kk][3] = bf16_to_f(raw.y >> 16);
#pragma unroll
                for (int e = 0; e < 4; ++e) ss += kx[kk][e] * kx[kk][e];
            }
            ss += __shfl_xor_sync(0xffffffff, ss, 1);
            ss += __shfl_xor_sync(0xffffffff, ss, 2);
            const float rs = rsqrtf(ss / D + 1e-5f);
            float dot = 0.f;
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
#pragma unroll
                for (int e = 0; e < 4; e += 2) {
                    float x0 = kx[kk][e] * rs, x1 = kx[kk][e + 1] * rs;
                    if (P.has_rope) {
                        const float cs = rcs[kk][e >> 1], sn = rsn[kk][e >> 1];
                        float y0 = x0 * cs - x1 * sn, y1 = x0 * sn + x1 * cs; x0 = y0; x1 = y1;
                    }
                    kx[kk][e] = x0 / kscale; kx[kk][e + 1] = x1 / kscale;
                }
                u32 k8 = (u32)f2e4m3x2(kx[kk][0], kx[kk][1]) | ((u32)f2e4m3x2(kx[kk][2], kx[kk][3]) << 16);
                if (g == 0)
                    *reinterpret_cast<u32*>(P.k_cache + crow * (P.HKV * D) + hp * 2 * D + kh * D + 16 * kk + 4 * cq) = k8;
                // the E4M3 query (as the dots see it) against the stored key
                const u32 q8 = qa[kh][kk >> 1][kk & 1];
                const float q0 = e4m3_to_f(q8), q1 = e4m3_to_f(q8 >> 8), q2 = e4m3_to_f(q8 >> 16), q3 = e4m3_to_f(q8 >> 24);
                dot += q0 * e4m3_to_f(k8) + q1 * e4m3_to_f(k8 >> 8) + q2 * e4m3_to_f(k8 >> 16) + q3 * e4m3_to_f(k8 >> 24);
            }
            dot += __shfl_xor_sync(0xffffffff, dot, 1);
            dot += __shfl_xor_sync(0xffffffff, dot, 2);
            sn2[kh] = dot * f;
        }
        // single-token softmax state: m = s, l = 1 (counted once per row: lane cq == 0), o = v
#pragma unroll
        for (int r = 0; r < 2; ++r) { m_[r] = sn2[r]; l_[r] = (cq == 0) ? 1.f : 0.f; }
#pragma unroll
        for (int mm = 0; mm < 4; ++mm) {
            const int kh = mm >> 1;
            uint4 raw = nv_raw[mm];
            u32 wv[4] = {raw.x, raw.y, raw.z, raw.w};
            float vx[8];
#pragma unroll
            for (int e = 0; e < 4; ++e) { vx[2 * e] = bf16_to_f(wv[e] & 0xffff) / vscale; vx[2 * e + 1] = bf16_to_f(wv[e] >> 16) / vscale; }
            u32 v8a = (u32)f2e4m3x2(vx[0], vx[1]) | ((u32)f2e4m3x2(vx[2], vx[3]) << 16);
            u32 v8b = (u32)f2e4m3x2(vx[4], vx[5]) | ((u32)f2e4m3x2(vx[6], vx[7]) << 16);
            if (g == 0)
                *reinterpret_cast<uint2*>(P.v_cache + crow * (P.HKV * D) + hp * 2 * D + kh * D + 32 * (mm & 1) + 8 * cq) = make_uint2(v8a, v8b);
            // o[nt] (nt = 4 mm + e) holds physical dims 32 mm + 8 cq + e (col 2cq) and + 4 (col 2cq+1)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float va = e4m3_to_f(v8a >> (8 * e)), vb = e4m3_to_f(v8b >> (8 * e));
                if (kh == 0) { o[4 * mm + e][0] = va; o[4 * mm + e][1] = vb; }
                else { o[4 * mm + e][2] = va; o[4 * mm + e][3] = vb; }
            }
        }
    }

    for (int it = 0; it < ntiles; ++it) {
        const int stg = it % NST;
        mbar_wait(&sm.full[stg], (it / NST) & 1);
        const unsigned char* vb = sm.v[stg];
        // S = Q K^T over this warp's 16 tokens (n-tiles jt = 0, 1): E4M3 m16n8k32, B fragments (token 8 jt + g,
        // bytes 16 c + 4 cq..) straight from the swizzled K rows by ldmatrix (matrix = 8 tokens x one 16-byte chunk)
        float s[2][4];
        u32 kw[2][8];
        const u32 kb = smem_u32(sm.k[stg]);
#pragma unroll
        for (int jt = 0; jt < 2; ++jt) {
            s[jt][0] = s[jt][1] = s[jt][2] = s[jt][3] = 0.f;
#pragma unroll
            for (int c0 = 0; c0 < 8; c0 += 4)
                ldsm_x4(kw[jt][c0], kw[jt][c0 + 1], kw[jt][c0 + 2], kw[jt][c0 + 3], kb + kofs[jt][c0 >> 2]);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
#pragma unroll
            for (int jt = 0; jt < 2; ++jt) {
                qk_step(s[jt], qh, j, kw[jt][2 * j], kw[jt][2 * j + 1]);
            }
        }
        const int tbase = TILE0(it) + 16 * w;
        if (tbase + 16 > end) {
#pragma unroll
            for (int jt = 0; jt < 2; ++jt)
#pragma unroll
                for (int e = 0; e < 2; ++e)
                    if (tbase + 8 * jt + 2 * cq + e >= end) { s[jt][e] = -INFINITY; s[jt][2 + e] = -INFINITY; }
        }
        // online softmax (rows g: s[.][0..1], g+8: s[.][2..3]); l kept as per-thread partial sums
        float mx0 = fmaxf(fmaxf(s[0][0], s[0][1]), fmaxf(s[1][0], s[1][1]));
        float mx1 = fmaxf(fmaxf(s[0][2], s[0][3]), fmaxf(s[1][2], s[1][3]));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 2));
        // the running max moves only when a row's tile max exceeds it by 2^8 (p <= 2^8 in f16 otherwise)
        const float mn0 = (mx0 * f > m_[0] + 8.f) ? mx0 * f : m_[0], mn1 = (mx1 * f > m_[1] + 8.f) ? mx1 * f : m_[1];
        const float mu0 = (mn0 == -INFINITY) ? 0.f : mn0, mu1 = (mn1 == -INFINITY) ? 0.f : mn1;
        const float a0 = ex2(m_[0] - mu0), a1 = ex2(m_[1] - mu1);
        m_[0] = mn0; m_[1] = mn1;
        float p[2][4];
#pragma unroll
        for (int jt = 0; jt < 2; ++jt) {
            p[jt][0] = ex2(fmaf(s[jt][0], f, -mu0)); p[jt][1] = ex2(fmaf(s[jt][1], f, -mu0));
            p[jt][2] = ex2(fmaf(s[jt][2], f, -mu1)); p[jt][3] = ex2(fmaf(s[jt][3], f, -mu1));
        }
        l_[0] = l_[0] * a0 + p[0][0] + p[0][1] + p[1][0] + p[1][1];
        l_[1] = l_[1] * a1 + p[0][2] + p[0][3] + p[1][2] + p[1][3];
        if (!__all_sync(0xffffffff, a0 == 1.f && a1 == 1.f)) {
#pragma unroll
            for (int nt = 0; nt < 16; ++nt) { o[nt][0] *= a0; o[nt][1] *= a0; o[nt][2] *= a1; o[nt][3] *= a1; }
        }
        const u32 pa0 = f2_to_f16x2(p[0][0], p[0][1]), pa1 = f2_to_f16x2(p[0][2], p[0][3]);
        const u32 pa2 = f2_to_f16x2(p[1][0], p[1][1]), pa3 = f2_to_f16x2(p[1][2], p[1][3]);
        // O += P V: tokens 2cq, 2cq+1 (b0) and 2cq+8, 2cq+9 (b1) of this warp's 16; n-tile nt = 4 mm + e
        // covers output column n <-> physical dim 32 mm + 4 n + e
        const int t0 = 16 * w + 2 * cq;
#pragma unroll
        for (int mm = 0; mm < 4; ++mm) {
            const int by = 32 * mm + 4 * g;
            const u32 w0 = *reinterpret_cast<const u32*>(vb + swz(t0, by));
            const u32 w1 = *reinterpret_cast<const u32*>(vb + swz(t0 + 1, by));
            const u32 w2 = *reinterpret_cast<const u32*>(vb + swz(t0 + 8, by));
            const u32 w3 = *reinterpret_cast<const u32*>(vb + swz(t0 + 9, by));
            const u32 x01a = prmt(w0, w1, 0x5140), x01b = prmt(w0, w1, 0x7362);
            const u32 x23a = prmt(w2, w3, 0x5140), x23b = prmt(w2, w3, 0x7362);
            u32 v01al, v01ah, v23al, v23ah, v01bl, v01bh, v23bl, v23bh;
            e4m3x4_to_f16x4(x01a, v01al, v01ah); e4m3x4_to_f16x4(x23a, v23al, v23ah);
            e4m3x4_to_f16x4(x01b, v01bl, v01bh); e4m3x4_to_f16x4(x23b, v23bl, v23bh);
            mma16816(o[4 * mm + 0], pa0, pa1, pa2, pa3, v01al, v23al);
            mma16816(o[4 * mm + 1], pa0, pa1, pa2, pa3, v01ah, v23ah);
            mma16816(o[4 * mm + 2], pa0, pa1, pa2, pa3, v01bl, v23bl);
            mma16816(o[4 * mm + 3], pa0, pa1, pa2, pa3, v01bh, v23bh);
        }
        mbar_arrive(&sm.empty[stg]);
    }

    // ---- merge the 4 warps' states in shared memory (the ring is free now), then write the partial
    asm volatile("bar.sync 1, 128;\n" ::: "memory");
    float* obuf = reinterpret_cast<float*>(&sm.k[0][0]);        // [4][16][64]
    float* mbuf = obuf + 4 * 16 * 64;                           // [4][16]
    float* lbuf = mbuf + 4 * 16;                                // [4][16]
    float lr0 = l_[0], lr1 = l_[1];
    lr0 += __shfl_xor_sync(0xffffffff, lr0, 1); lr0 += __shfl_xor_sync(0xffffffff, lr0, 2);
    lr1 += __shfl_xor_sync(0xffffffff, lr1, 1); lr1 += __shfl_xor_sync(0xffffffff, lr1, 2);
    if (cq == 0) {
        mbuf[w * 16 + g] = m_[0]; mbuf[w * 16 + g + 8] = m_[1];
        lbuf[w * 16 + g] = lr0; lbuf[w * 16 + g + 8] = lr1;
    }
#pragma unroll
    for (int mm = 0; mm < 4; ++mm) {
        const int kh = mm >> 1;
        const int row = kh ? g + 8 : g;
        const int ci = kh ? 2 : 0;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int dd = 32 * (mm & 1) + 8 * cq + e;             // dim within the row's KV head
            obuf[(w * 16 + row) * 64 + dd] = o[4 * mm + e][ci];
            obuf[(w * 16 + row) * 64 + dd + 4] = o[4 * mm + e][ci + 1];
        }
    }
    asm volatile("bar.sync 1, 128;\n" ::: "memory");
    {
        const int row = tid >> 3, d0 = (tid & 7) * 8;
        float mw[4], M = -INFINITY;
#pragma unroll
        for (int ww = 0; ww < 4; ++ww) { mw[ww] = mbuf[ww * 16 + row]; M = fmaxf(M, mw[ww]); }
        const float Mu = (M == -INFINITY) ? 0.f : M;
        float Lsum = 0.f, wt[4];
#pragma unroll
        for (int ww = 0; ww < 4; ++ww) { wt[ww] = ex2(mw[ww] - Mu); Lsum += wt[ww] * lbuf[ww * 16 + row]; }
        const float inv = (Lsum > 0.f) ? vscale / Lsum : 0.f;
#if AMERGE == 2
        const int oor = gbar_any((Lsum > 0.f) && !(Mu >= -AM_LIM && Mu <= AM_LIM), 1);
        if (!oor) {
            if (Lsum > 0.f) {
                const float cf = exp2f(Mu), cv = cf * vscale;
                float av[8];
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    float acc = 0.f;
#pragma unroll
                    for (int ww = 0; ww < 4; ++ww) acc += wt[ww] * obuf[(ww * 16 + row) * 64 + d0 + e];
                    av[e] = acc * cv;
                }
                const int rr = sl % AM_REP;
                float* ap = P.acc + ((size_t)u * AM_REP + rr) * 1024 + row * 64 + d0;
                red_add_v4(ap, av[0], av[1], av[2], av[3]);
                red_add_v4(ap + 4, av[4], av[5], av[6], av[7]);
                if ((tid & 7) == 0) red_add_f(P.accl + (u * AM_REP + rr) * 16 + row, cf * Lsum);
            }
            return;
        }
        if (tid == 0) { P.afb[c] = 1; atomicAdd(&P.acnt[P.acnt_off + u], 1); }
#endif
        float* dst = P.po + ((size_t)c * 16 + row) * D + d0;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            float acc = 0.f;
#pragma unroll
            for (int ww = 0; ww < 4; ++ww) acc += wt[ww] * obuf[(ww * 16 + row) * 64 + d0 + e];
            dst[e] = acc * inv;
        }
        if ((tid & 7) == 0) P.plse[(size_t)c * 16 + row] = (Lsum > 0.f) ? Mu + log2f(Lsum) : -INFINITY;
    }
}

#undef TILE0
// One-shot narrow kernel (small-batch sliding layers): unit u = (request b, block token j, KV-head pair hp), 16
// query rows as in narrow_ws. CTA 0 of a unit builds the block's new tokens 0..L-1 (normalized, RoPE'd, E4M3,
// stored to the cache by the j == 0 unit) and attends tokens 0..j; CTAs 1..S each attend one slice of <= 64 cached
// tokens, all of whose K / V rows are gathered in a single cp.async round. 4 warps; warp w scores tokens
// 16 w .. 16 w + 15 of the tile (m16n8k32 E4M3, as narrow_ws); the warps exchange row maxima, then P (FP16) and
// row sums through shared memory, and warp w computes P V over all the tile's tokens for physical dims
// 32 w .. 32 w + 31 (m16n8k16), writing its part of the CTA's partial (slot = blockIdx.x, merged by
// _merge_static_kernel with SEPNEW).
// OS_UPC > 1: one CTA serves OS_UPC consecutive block tokens j0.. of a (request, KV pair), one 4-warp group each,
// sharing the gathered tile: slices follow unit j0's window (the widest), later units mask the positions before
// their own window start; CTA 0 builds the new tokens once (group 0).
#ifndef AMERGE
#define AMERGE 0         // narrow_os: cross-CTA merge by L2 reductions with a fixed reference max (0, log2 domain):
                         // every CTA adds 2^m (vscale o, l) of its rows into a per-unit FP32 accumulator; the last
                         // arriver (counter) normalizes, applies RMSNorm and the gate and resets the accumulator.
                         // Rows with |m| > 90 fall back to the LSE partial slot (merged exactly by the last arriver).
#endif
#ifndef OS_UPC
#define OS_UPC 1
#endif
extern "C" __global__ void __launch_bounds__(128 * OS_UPC) narrow_os(Params P) {
    __shared__ __align__(128) unsigned char tile[2 * NBN * 128];   // K rows, then V rows (swizzled)
#if OS_UPC > 1
    __shared__ __align__(16) u16 pbuf_all[OS_UPC][16 * 72];
    __shared__ float mbuf_all[OS_UPC][4 * 16], lbuf_all[OS_UPC][4 * 16];
    const int gi = threadIdx.x >> 7;               // unit group
    u16* pbuf = pbuf_all[gi];
    float* mbuf = mbuf_all[gi];
    float* lbuf = lbuf_all[gi];
#else
    __shared__ __align__(16) u16 pbuf[16 * 72];                    // P [16 rows][64 tokens] FP16, rows padded
    __shared__ float mbuf[4 * 16], lbuf[4 * 16];
#endif
    unsigned char* kt = tile;
    unsigned char* vt = tile + NBN * 128;
#if AMERGE
    __shared__ int s_last[OS_UPC];
    __shared__ float s_ssq[OS_UPC][32];
#endif
    asm volatile("griddepcontrol.launch_dependents;\n" ::);
#if OS_UPC > 1
    const int tid = threadIdx.x & 127;
#else
    const int tid = threadIdx.x;
#endif
    const int w = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, cq = lane & 3;
    const int G = 8;
    const int NHP = P.HKV / 2;
    const int L = P.L;
    const int QKVW = (2 * P.HQ + 2 * P.HKV) * D;
#if OS_UPC > 1
    const int u0 = blockIdx.x / (P.S + 1), sl = blockIdx.x % (P.S + 1);
    const int LG = L / OS_UPC;
    const int b = u0 / (LG * NHP), j0 = ((u0 / NHP) % LG) * OS_UPC, hp = u0 % NHP;
    const int j = j0 + gi;
    const int c = ((b * L + j) * NHP + hp) * (P.S + 1) + sl;   // this unit's partial slot
#else
    const int c = blockIdx.x;
    const int u = c / (P.S + 1), sl = c % (P.S + 1);
    const int b = u / (L * NHP), j = (u / NHP) % L, hp = u % NHP;
    const int j0 = j, gi = 0;
#endif
    const bool new_cta = (sl == 0);
#if AMERGE
    // this thread's output row / dims in the last-arriver epilogue (as in the partial below), and its gate values
    const int am_row = (w >> 1) * 8 + g, am_d0 = 32 * (w & 1) + 8 * cq;
    const int am_u = (b * L + j) * NHP + hp;
    const size_t am_out = (size_t)(b * L + j) * (P.HQ * D) + (size_t)((2 * hp + (w >> 1)) * G + g) * D + am_d0;
    const uint4 am_gate = *reinterpret_cast<const uint4*>(P.qkv + (size_t)(b * L + j) * QKVW + (size_t)(P.HQ + 2 * P.HKV) * D
                                                           + (size_t)((2 * hp + (w >> 1)) * G + g) * D + am_d0);
#if OS_UPC > 1
    const int am_bar = 1 + gi;
#else
    const int am_bar = 0;
#endif
#endif
    const int seq = P.seq_lens[b];                 // first: the slice and everything after it wait on it
    // then everything else that does not depend on it: the queries (rows g / g + 8 = q head g of KV
    // head 2hp / 2hp + 1; dims 16 kk + 4 cq + e), their RoPE frequencies, and (CTA 0) the new tokens: thread t ->
    // block token ni = t >> 4, KV head nkh = (t >> 3) & 1, dims 8 part .. 8 part + 7
    uint2 q_raw[2][4];
    float ifq[4][2];
#pragma unroll
    for (int kh = 0; kh < 2; ++kh) {
        const u16* src = P.qkv + (size_t)(b * L + j) * QKVW + (size_t)((2 * hp + kh) * G + g) * D;
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) q_raw[kh][kk] = *reinterpret_cast<const uint2*>(src + 16 * kk + 4 * cq);
    }
#pragma unroll
    for (int kk = 0; kk < 4; ++kk)
#pragma unroll
        for (int e2 = 0; e2 < 2; ++e2) ifq[kk][e2] = P.has_rope ? P.inv_freq[8 * kk + 2 * cq + e2] : 0.f;
    const int ni = tid >> 4, nkh = (tid >> 3) & 1, part = tid & 7;
    uint4 nk_raw = make_uint4(0, 0, 0, 0), nv_raw = make_uint4(0, 0, 0, 0);
    float4 ifn = make_float4(0.f, 0.f, 0.f, 0.f);
    long long n_row = 0;
    if (new_cta && gi == 0 && ni < L) {
        const u16* src = P.qkv + (size_t)(b * L + ni) * QKVW + (size_t)(P.HQ + 2 * hp + nkh) * D + 8 * part;
        nk_raw = *reinterpret_cast<const uint4*>(src);
        nv_raw = *reinterpret_cast<const uint4*>(src + P.HKV * D);
        if (P.has_rope) ifn = *reinterpret_cast<const float4*>(P.inv_freq + 4 * part);
        if (j0 == 0) n_row = P.cache_loc[b * L + ni];
    }
    const float kscale = *P.k_scale, vscale = *P.v_scale;
    int lo = 0;
    if (P.window > 0) lo = max(seq + j0 - P.window + 1, 0);
    const int n_u = seq - lo;
    const int per = max((n_u + P.S - 1) / P.S, 1);
    const int start = lo + max(sl - 1, 0) * per;
    const int end = new_cta ? start : min(start + per, seq);
#if AMERGE == 2
    if (!new_cta && start >= end) return;
#elif AMERGE
    if (!new_cta && start >= end) {
        os_arrive(P, am_u, tid, am_bar, am_row, am_d0, w & 1, am_gate, am_out, &s_last[gi], s_ssq[gi]);
        return;
    }
#else
    if (!new_cta && start >= end) return;
#endif
    const int nval = new_cta ? j + 1 : end - start;  // valid tokens of the tile (rows 0 .. nval - 1)
#if OS_UPC > 1
    // units after j0 skip the rows before their own window start
    const int r_lo = (new_cta || P.window <= 0) ? 0 : max(max(seq + j - P.window + 1, 0) - start, 0);
#endif
    if (!new_cta) {
        // the slice's K and V rows: thread t -> tile row t / (2 OS_UPC), 64 / OS_UPC bytes of the pair's K and V rows
        const int CPT = 4 / OS_UPC;
#if OS_UPC > 1
        const int r = threadIdx.x / (2 * OS_UPC), h = threadIdx.x % (2 * OS_UPC), tok = start + r;
#else
        const int r = tid >> 1, h = tid & 1, tok = start + r;
#endif
        const bool ok = tok < end;
        long long row = 0;
        if (ok) {
            if (P.page == 1) row = P.page_table[(size_t)b * P.pt_stride + tok];
            else row = (long long)P.page_table[(size_t)b * P.pt_stride + tok / P.page] * P.page + tok % P.page;
        }
        const size_t off = (size_t)row * (P.HKV * D) + hp * 2 * D + 16 * CPT * h;
#pragma unroll
        for (int i = 0; i < CPT; ++i) {
            const int ch = CPT * h + i;
            const u32 so = r * 128 + ((ch ^ (r & 7)) << 4);
            cp_async16(smem_u32(kt) + so, P.k_cache + off + 16 * i, ok);
            cp_async16(smem_u32(vt) + so, P.v_cache + off + 16 * i, ok);
        }
        asm volatile("cp.async.commit_group;\n" ::);
    }
    const float f = kscale * P.qscale;             // softmax scale (log2 domain) applied to the scores
    // queries -> E4M3 A fragments of the m16n8k32 steps (as narrow_ws); one rotation per dim pair, both heads
    u32 qa[2][2][2];
#if OS_UPC == 1
    float qcs[4][2], qsn[4][2];
    if (P.has_rope) {
#pragma unroll
        for (int kk = 0; kk < 4; ++kk)
#pragma unroll
            for (int e2 = 0; e2 < 2; ++e2) cos_sin((float)(seq + j) * ifq[kk][e2], qcs[kk][e2], qsn[kk][e2]);
    }
#endif
#pragma unroll
    for (int kh = 0; kh < 2; ++kh) {
        float qv[4][4];
        float ss = 0.f;
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            uint2 raw = q_raw[kh][kk];
            qv[kk][0] = bf16_to_f(raw.x & 0xffff); qv[kk][1] = bf16_to_f(raw.x >> 16);
            qv[kk][2] = bf16_to_f(raw.y & 0xffff); qv[kk][3] = bf16_to_f(raw.y >> 16);
#pragma unroll
            for (int e = 0; e < 4; ++e) ss += qv[kk][e] * qv[kk][e];
        }
        ss += __shfl_xor_sync(0xffffffff, ss, 1);
        ss += __shfl_xor_sync(0xffffffff, ss, 2);
        const float rs = rsqrtf(ss / D + 1e-5f);
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
#pragma unroll
            for (int e = 0; e < 4; e += 2) {
                float x0 = qv[kk][e] * rs, x1 = qv[kk][e + 1] * rs;
                if (P.has_rope) {
#if OS_UPC == 1
                    const float cs = qcs[kk][e >> 1], sn = qsn[kk][e >> 1];
#else
                    float cs, sn; cos_sin((float)(seq + j) * ifq[kk][e >> 1], cs, sn);
#endif
                    float y0 = x0 * cs - x1 * sn, y1 = x0 * sn + x1 * cs; x0 = y0; x1 = y1;
                }
                qv[kk][e] = x0; qv[kk][e + 1] = x1;
            }
            qa[kh][kk >> 1][kk & 1] = (u32)f2e4m3x2(qv[kk][0], qv[kk][1]) | ((u32)f2e4m3x2(qv[kk][2], qv[kk][3]) << 16);
        }
    }
    u32 qh[2][2][4];
    qh_make_b(qa, qh);
    if (new_cta && gi == 0) {
        // the block's new tokens as tile rows 0..L-1 (rows L..15 zero); the j0 == 0 CTA stores them to the cache
        u32 kw[4] = {nk_raw.x, nk_raw.y, nk_raw.z, nk_raw.w}, vw[4] = {nv_raw.x, nv_raw.y, nv_raw.z, nv_raw.w};
        float kx[8], vx[8], ss = 0.f;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            kx[2 * e] = bf16_to_f(kw[e] & 0xffff); kx[2 * e + 1] = bf16_to_f(kw[e] >> 16);
            vx[2 * e] = bf16_to_f(vw[e] & 0xffff) / vscale; vx[2 * e + 1] = bf16_to_f(vw[e] >> 16) / vscale;
            ss += kx[2 * e] * kx[2 * e] + kx[2 * e + 1] * kx[2 * e + 1];
        }
        ss += __shfl_xor_sync(0xffffffff, ss, 1);
        ss += __shfl_xor_sync(0xffffffff, ss, 2);
        ss += __shfl_xor_sync(0xffffffff, ss, 4);
        const float rs = rsqrtf(ss / D + 1e-5f);
        const float fr[4] = {ifn.x, ifn.y, ifn.z, ifn.w};
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            float x0 = kx[2 * e] * rs, x1 = kx[2 * e + 1] * rs;
            if (P.has_rope) {
                float cs, sn; cos_sin((float)(seq + ni) * fr[e], cs, sn);
                float y0 = x0 * cs - x1 * sn, y1 = x0 * sn + x1 * cs; x0 = y0; x1 = y1;
            }
            kx[2 * e] = x0 / kscale; kx[2 * e + 1] = x1 / kscale;
        }
        uint2 k8 = make_uint2((u32)f2e4m3x2(kx[0], kx[1]) | ((u32)f2e4m3x2(kx[2], kx[3]) << 16),
                              (u32)f2e4m3x2(kx[4], kx[5]) | ((u32)f2e4m3x2(kx[6], kx[7]) << 16));
        uint2 v8 = make_uint2((u32)f2e4m3x2(vx[0], vx[1]) | ((u32)f2e4m3x2(vx[2], vx[3]) << 16),
                              (u32)f2e4m3x2(vx[4], vx[5]) | ((u32)f2e4m3x2(vx[6], vx[7]) << 16));
        if (ni >= L) { k8 = make_uint2(0, 0); v8 = make_uint2(0, 0); }
        const int byte = 64 * nkh + 8 * part, ch = byte >> 4;
        const u32 so = ni * 128 + ((ch ^ (ni & 7)) << 4) + (byte & 15);
        *reinterpret_cast<uint2*>(kt + so) = k8;
        *reinterpret_cast<uint2*>(vt + so) = v8;
        // rows 8..15 (read by warp 0's second n-tile / P V k-step) must be finite: zero them
        reinterpret_cast<uint4*>(tile + (tid < 64 ? 0 : NBN * 128) + 8 * 128)[tid & 63] = make_uint4(0, 0, 0, 0);
        if (j0 == 0 && ni < L) {
            const size_t dst = (size_t)n_row * (P.HKV * D) + hp * 2 * D + byte;
            *reinterpret_cast<uint2*>(P.k_cache + dst) = k8;
            *reinterpret_cast<uint2*>(P.v_cache + dst) = v8;
        }
#if OS_UPC > 1
    } else if (!new_cta) {
#else
    } else {
#endif
        cp_wait<0>();
    }
    __syncthreads();
#if OS_UPC > 1
#define GROUP_SYNC() asm volatile("bar.sync %0, 128;\n" :: "r"(1 + gi) : "memory")
#else
#define GROUP_SYNC() __syncthreads()
#endif

    // S = Q K^T over this warp's 16 tokens (n-tiles jt = 0, 1) for all 16 rows
    float s[2][4];
    float mx0 = -INFINITY, mx1 = -INFINITY;
#if OS_UPC > 1
    if (16 * w < nval && 16 * w + 16 > r_lo) {
#else
    if (16 * w < nval) {
#endif
        u32 kw[2][8];
        const u32 kb = smem_u32(kt);
#pragma unroll
        for (int jt = 0; jt < 2; ++jt) {
            s[jt][0] = s[jt][1] = s[jt][2] = s[jt][3] = 0.f;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int r = lane & 7, tk = 16 * w + 8 * jt + r, ch = 4 * h + (lane >> 3);
                ldsm_x4(kw[jt][4 * h], kw[jt][4 * h + 1], kw[jt][4 * h + 2], kw[jt][4 * h + 3], kb + tk * 128 + ((ch ^ (tk & 7)) << 4));
            }
        }
#pragma unroll
        for (int jj = 0; jj < 4; ++jj) {
#pragma unroll
            for (int jt = 0; jt < 2; ++jt) {
                qk_step_b(s[jt], qh, jj, kw[jt][2 * jj], kw[jt][2 * jj + 1]);
            }
        }
#pragma unroll
        for (int jt = 0; jt < 2; ++jt)
#pragma unroll
            for (int e = 0; e < 2; ++e)
#if OS_UPC > 1
                if (16 * w + 8 * jt + 2 * cq + e >= nval || 16 * w + 8 * jt + 2 * cq + e < r_lo) {
                    s[jt][e] = -INFINITY; s[jt][2 + e] = -INFINITY;
                }
#else
                if (16 * w + 8 * jt + 2 * cq + e >= nval) { s[jt][e] = -INFINITY; s[jt][2 + e] = -INFINITY; }
#endif
        mx0 = fmaxf(fmaxf(s[0][0], s[0][1]), fmaxf(s[1][0], s[1][1]));
        mx1 = fmaxf(fmaxf(s[0][2], s[0][3]), fmaxf(s[1][2], s[1][3]));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 2));
    } else {
#pragma unroll
        for (int jt = 0; jt < 2; ++jt) s[jt][0] = s[jt][1] = s[jt][2] = s[jt][3] = -INFINITY;
    }
    if (cq == 0) { mbuf[w * 16 + g] = mx0; mbuf[w * 16 + g + 8] = mx1; }
    GROUP_SYNC();
    // row maxima over the tile (log2 domain; finite: every row has the tile's valid tokens, except with OS_UPC > 1
    // a unit whose window starts after this slice: 0 then, with all its weights 0)
#if OS_UPC > 1
    float M0 = f * fmaxf(fmaxf(mbuf[g], mbuf[16 + g]), fmaxf(mbuf[32 + g], mbuf[48 + g]));
    float M1 = f * fmaxf(fmaxf(mbuf[8 + g], mbuf[24 + g]), fmaxf(mbuf[40 + g], mbuf[56 + g]));
    if (M0 == -INFINITY) M0 = 0.f;
    if (M1 == -INFINITY) M1 = 0.f;
#else
    const float M0 = f * fmaxf(fmaxf(mbuf[g], mbuf[16 + g]), fmaxf(mbuf[32 + g], mbuf[48 + g]));
    const float M1 = f * fmaxf(fmaxf(mbuf[8 + g], mbuf[24 + g]), fmaxf(mbuf[40 + g], mbuf[56 + g]));
#endif
    float ls0 = 0.f, ls1 = 0.f;
#pragma unroll
    for (int jt = 0; jt < 2; ++jt) {
        const float p0 = ex2(fmaf(s[jt][0], f, -M0)), p1 = ex2(fmaf(s[jt][1], f, -M0));
        const float p2 = ex2(fmaf(s[jt][2], f, -M1)), p3 = ex2(fmaf(s[jt][3], f, -M1));
        ls0 += p0 + p1; ls1 += p2 + p3;
        const int t = 16 * w + 8 * jt + 2 * cq;
        *reinterpret_cast<u32*>(&pbuf[g * 72 + t]) = f2_to_f16x2(p0, p1);
        *reinterpret_cast<u32*>(&pbuf[(g + 8) * 72 + t]) = f2_to_f16x2(p2, p3);
    }
    ls0 += __shfl_xor_sync(0xffffffff, ls0, 1); ls0 += __shfl_xor_sync(0xffffffff, ls0, 2);
    ls1 += __shfl_xor_sync(0xffffffff, ls1, 1); ls1 += __shfl_xor_sync(0xffffffff, ls1, 2);
    if (cq == 0) { lbuf[w * 16 + g] = ls0; lbuf[w * 16 + g + 8] = ls1; }
    GROUP_SYNC();
    // O = P V for physical dims 32 w .. 32 w + 31 (n-tile n: dims 32 w + 4 n' + n, see narrow_ws) over the tile's
    // k-steps of 16 tokens; A fragments of P by ldmatrix.x4 (rows 0-7 / 8-15 x tokens 0-7 / 8-15 of the step)
    const int nks = (nval + 15) >> 4;
    float o[4][4];
#pragma unroll
    for (int n = 0; n < 4; ++n) { o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.f; }
    const u32 pb = smem_u32(pbuf) + ((lane & 15) * 72 + (lane >> 4) * 8) * 2;
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        if (ks < nks) {
            u32 pa0, pa1, pa2, pa3;
            ldsm_x4(pa0, pa1, pa2, pa3, pb + ks * 32);
            const int t0 = 16 * ks + 2 * cq;
            const int by = 32 * w + 4 * g;
            const u32 w0 = *reinterpret_cast<const u32*>(vt + swz(t0, by));
            const u32 w1 = *reinterpret_cast<const u32*>(vt + swz(t0 + 1, by));
            const u32 w2 = *reinterpret_cast<const u32*>(vt + swz(t0 + 8, by));
            const u32 w3 = *reinterpret_cast<const u32*>(vt + swz(t0 + 9, by));
            const u32 x01a = prmt(w0, w1, 0x5140), x01b = prmt(w0, w1, 0x7362);
            const u32 x23a = prmt(w2, w3, 0x5140), x23b = prmt(w2, w3, 0x7362);
            mma16816(o[0], pa0, pa1, pa2, pa3, e4m3x2_to_f16x2(x01a & 0xffff), e4m3x2_to_f16x2(x23a & 0xffff));
            mma16816(o[1], pa0, pa1, pa2, pa3, e4m3x2_to_f16x2(x01a >> 16), e4m3x2_to_f16x2(x23a >> 16));
            mma16816(o[2], pa0, pa1, pa2, pa3, e4m3x2_to_f16x2(x01b & 0xffff), e4m3x2_to_f16x2(x23b & 0xffff));
            mma16816(o[3], pa0, pa1, pa2, pa3, e4m3x2_to_f16x2(x01b >> 16), e4m3x2_to_f16x2(x23b >> 16));
        }
    }
    // this warp's head kh = w >> 1: row kh * 8 + g (C values 0, 1 for head 0 / 2, 3 for head 1), head dims
    // 32 (w & 1) + 8 cq + n (column 2 cq) and + 4 (column 2 cq + 1)
    const int kh = w >> 1, row = kh * 8 + g;
    const float Lsum = lbuf[row] + lbuf[16 + row] + lbuf[32 + row] + lbuf[48 + row];
#if OS_UPC > 1
    const float inv = Lsum > 0.f ? vscale / Lsum : 0.f;
#else
    const float inv = vscale / Lsum;
#endif
#if AMERGE
    {
        const float Mrow = kh ? M1 : M0;
        const int oor = gbar_any((Lsum > 0.f) && !(Mrow >= -AM_LIM && Mrow <= AM_LIM), am_bar);
        if (!oor) {
            if (Lsum > 0.f) {
                const float cf = exp2f(Mrow);
                const float cv = cf * vscale;
                const int am_r = sl % AM_REP;
                float* ap = P.acc + ((size_t)am_u * AM_REP + am_r) * 1024 + row * 64 + 32 * (w & 1) + 8 * cq;
#define OA(n, e) ((kh ? o[n][2 + (e)] : o[n][e]) * cv)
                red_add_v4(ap, OA(0, 0), OA(1, 0), OA(2, 0), OA(3, 0));
                red_add_v4(ap + 4, OA(0, 1), OA(1, 1), OA(2, 1), OA(3, 1));
#undef OA
                if ((w & 1) == 0 && cq == 0) red_add_f(P.accl + (am_u * AM_REP + am_r) * 16 + row, cf * Lsum);
            }
        } else {
#define OV(n, e) ((kh ? o[n][2 + (e)] : o[n][e]) * inv)
        float4* dst = reinterpret_cast<float4*>(P.po + ((size_t)c * 16 + row) * D + 32 * (w & 1) + 8 * cq);
        dst[0] = make_float4(OV(0, 0), OV(1, 0), OV(2, 0), OV(3, 0));
        dst[1] = make_float4(OV(0, 1), OV(1, 1), OV(2, 1), OV(3, 1));
    #undef OV
    #if OS_UPC > 1
        if ((w & 1) == 0 && cq == 0) P.plse[(size_t)c * 16 + row] = Lsum > 0.f ? (kh ? M1 : M0) + log2f(Lsum) : -INFINITY;
    #else
        if ((w & 1) == 0 && cq == 0) P.plse[(size_t)c * 16 + row] = (kh ? M1 : M0) + log2f(Lsum);
    #endif
#if AMERGE == 2
            if (tid == 0) { P.afb[c] = 1; atomicAdd(&P.acnt[P.acnt_off + am_u], 1); }
#else
            if (tid == 0) { P.afb[c] = 1; atomicAdd(&P.acnt[gridDim.x + am_u], 1); }
#endif
        }
#if AMERGE != 2
        os_arrive(P, am_u, tid, am_bar, am_row, am_d0, w & 1, am_gate, am_out, &s_last[gi], s_ssq[gi]);
#endif
    }
#else
#define OV(n, e) ((kh ? o[n][2 + (e)] : o[n][e]) * inv)
    float4* dst = reinterpret_cast<float4*>(P.po + ((size_t)c * 16 + row) * D + 32 * (w & 1) + 8 * cq);
    dst[0] = make_float4(OV(0, 0), OV(1, 0), OV(2, 0), OV(3, 0));
    dst[1] = make_float4(OV(0, 1), OV(1, 1), OV(2, 1), OV(3, 1));
#undef OV
#if OS_UPC > 1
    if ((w & 1) == 0 && cq == 0) P.plse[(size_t)c * 16 + row] = Lsum > 0.f ? (kh ? M1 : M0) + log2f(Lsum) : -INFINITY;
#else
    if ((w & 1) == 0 && cq == 0) P.plse[(size_t)c * 16 + row] = (kh ? M1 : M0) + log2f(Lsum);
#endif
#endif
#undef GROUP_SYNC
}

// Balanced decode kernel: units (request, KV-head pair) cover their attended cached tokens plus one slot for the
// new token, the concatenation split evenly over the P.S CTAs (P.sepnew holds the number of units). A CTA may
// span the end of one unit and the start of the next (segments); each segment's partial goes to slot u + c,
// merged by _merge_narrow_kernel. The segment reaching a unit's end builds, stores and attends the new token.
__device__ __forceinline__ int nunit_seq(const Params& P, int u) { return P.seq_lens[u / (P.HKV / 2)]; }
__device__ __forceinline__ int nunit_lo(const Params& P, int seq) { return P.window > 0 ? max(seq - P.window + 1, 0) : 0; }
#ifndef NEWW
#define NEWW 1           // split weight of a unit's new-token slot (positions)
#endif
__device__ __forceinline__ void nfind_unit(const Params& P, int g, int& u, int& ustart, int& total) {
    const int lane = threadIdx.x & 31, U = P.sepnew;
    int base = 0;
    u = U; ustart = 0;
    bool found = false;
    for (int c0 = 0; c0 < U; c0 += 32) {
        const int uu = c0 + lane;
        int n = 0;
        if (uu < U) { const int sq = nunit_seq(P, uu); n = sq - nunit_lo(P, sq) + NEWW; }
        int x = n;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) { const int y = __shfl_up_sync(0xffffffff, x, o); if (lane >= o) x += y; }
        const int excl = base + x - n;
        const unsigned m = __ballot_sync(0xffffffff, n > 0 && g >= excl && g < excl + n);
        if (!found && m) { const int src = __ffs(m) - 1; u = c0 + src; ustart = __shfl_sync(0xffffffff, excl, src); found = true; }
        base += __shfl_sync(0xffffffff, x, 31);
    }
    total = base;
}

extern "C" __global__ void __launch_bounds__(256, NMINB) narrow_bal(Params P) {
    extern __shared__ __align__(128) unsigned char smem_raw[];
    NSmem& sm = *reinterpret_cast<NSmem*>(smem_raw);
    float* obuf = reinterpret_cast<float*>(smem_raw + sizeof(NSmem));   // merge scratch [4][16][64]
    float* mbuf = obuf + 4 * 16 * 64;                                    // [4][16]
    float* lbuf = mbuf + 4 * 16;                                         // [4][16]
    asm volatile("griddepcontrol.launch_dependents;\n" ::);
    const int tid = threadIdx.x;
    const int G = 8;
    const int NHP = P.HKV / 2;
    const int QKVW = (2 * P.HQ + 2 * P.HKV) * D;
    const int c = blockIdx.x;
    int u0, us0, total;
    nfind_unit(P, 0, u0, us0, total);
    const int per = (total + P.S - 1) / P.S;
    const int g0 = c * per, g1 = min(g0 + per, total);
    if (g0 >= g1) return;
    nfind_unit(P, g0, u0, us0, total);
    if (tid == 0) {
        for (int i = 0; i < NST; ++i) { mbar_init(&sm.full[i], 128); mbar_init(&sm.empty[i], 128); }
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    __syncthreads();

    if (tid >= 128) {
#if NMINB == 2
        asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(NREG_P));
#endif
        // ---------------- producer warpgroup: warp pw gathers rows 16 pw .. 16 pw + 15 of each tile,
        // 8 lanes per 128-byte row (chunk l % 8), 4 rows per instruction. Page-table entries come from
        // shared memory, staged a block of 8 tiles at a time with the next block's load in flight.
        const int pt_i = tid - 128, pw = pt_i >> 5, l = tid & 31;
        const int rsub = l >> 3, ch = l & 7;
        const u32 rowb = P.HKV * D;
        auto bar_prod = [&]() { asm volatile("bar.sync 2, 128;\n" ::: "memory"); };
        int it = 0;
        int u = u0, ustart = us0;
        for (int gg = g0; gg < g1; ) {
            const int seq = nunit_seq(P, u), lo = nunit_lo(P, seq), n = seq - lo + NEWW;
            const int seg_end = min(g1, ustart + n);
            const int start = lo + (gg - ustart), end = min(lo + (seg_end - ustart), seq);
            const int nt = end > start ? (end - start + NBN - 1) / NBN : 0;
            const int b = u / NHP, hp = u % NHP;
            const int* pt_row = P.page_table + (size_t)b * P.pt_stride;
            const unsigned char* kbase = P.k_cache + hp * 2 * D + ch * 16;
            const unsigned char* vbase = P.v_cache + hp * 2 * D + ch * 16;
            if (nt > 0 && P.page == 1) {
                auto load_blk = [&](int blk) -> int4 {
                    int4 v = make_int4(0, 0, 0, 0);
                    const int tok = start + blk * 512 + 4 * pt_i;
                    if (tok < end) {
                        if (tok + 3 < end && ((reinterpret_cast<size_t>(pt_row + tok) & 15) == 0)) v = *reinterpret_cast<const int4*>(pt_row + tok);
                        else {
                            v.x = pt_row[tok];
                            if (tok + 1 < end) v.y = pt_row[tok + 1];
                            if (tok + 2 < end) v.z = pt_row[tok + 2];
                            if (tok + 3 < end) v.w = pt_row[tok + 3];
                        }
                    }
                    return v;
                };
                int4 nxt = load_blk(0);
                bar_prod();                            // the previous segment's tiles are issued
                *reinterpret_cast<int4*>(&sm.ptb[0][4 * pt_i]) = nxt;
                nxt = load_blk(1);
                bar_prod();
                for (int i = 0; i < nt; ++i, ++it) {
                    if ((i & 7) == 0 && i > 0) {
                        *reinterpret_cast<int4*>(&sm.ptb[(i >> 3) & 1][4 * pt_i]) = nxt;
                        nxt = load_blk((i >> 3) + 1);
                        bar_prod();
                    }
                    const int stg = it % NST;
                    if (it >= NST) mbar_wait(&sm.empty[stg], ((it / NST) - 1) & 1);
                    const u32 kdst = smem_u32(sm.k[stg]), vdst = smem_u32(sm.v[stg]);
                    const int* ptbuf = sm.ptb[(i >> 3) & 1] + (i & 7) * NBN;
                    const int lim = end - (start + i * NBN);
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        const int tk = 16 * pw + 4 * r + rsub;
                        const size_t off = (size_t)(unsigned)ptbuf[tk] * rowb;
                        const u32 so = tk * 128 + ((ch ^ (tk & 7)) << 4);
                        cp_async16(kdst + so, kbase + off, tk < lim);
                        cp_async16(vdst + so, vbase + off, tk < lim);
                    }
                    cp_arrive_noinc(&sm.full[stg]);
                }
            } else if (nt > 0) {
                for (int i = 0; i < nt; ++i, ++it) {
                    const int stg = it % NST;
                    if (it >= NST) mbar_wait(&sm.empty[stg], ((it / NST) - 1) & 1);
                    const u32 kdst = smem_u32(sm.k[stg]), vdst = smem_u32(sm.v[stg]);
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        const int tk = 16 * pw + 4 * r + rsub;
                        const int tok = start + i * NBN + tk;
                        const bool ok = tok < end;
                        const unsigned row = ok ? (unsigned)(pt_row[tok / P.page] * P.page + tok % P.page) : 0u;
                        const size_t off = (size_t)row * rowb;
                        const u32 so = tk * 128 + ((ch ^ (tk & 7)) << 4);
                        cp_async16(kdst + so, kbase + off, ok);
                        cp_async16(vdst + so, vbase + off, ok);
                    }
                    cp_arrive_noinc(&sm.full[stg]);
                }
            }
            gg = seg_end; ustart += n; ++u;
        }
        cp_wait<0>();
        return;
    }

    // ---------------- consumers
#if NMINB == 2
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(NREG_C));
#endif
    const int w = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, cq = lane & 3;
    const float kscale = *P.k_scale, vscale = *P.v_scale;
    const float f = kscale * P.qscale;             // softmax scale (log2 domain) applied to the scores
    u32 kofs[2][2];                                // ldmatrix row addresses relative to the stage's K tile
#pragma unroll
    for (int jt = 0; jt < 2; ++jt)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int r = lane & 7, tk = 16 * w + 8 * jt + r, ch = 4 * h + (lane >> 3);
            kofs[jt][h] = tk * 128 + ((ch ^ (tk & 7)) << 4);
        }
    int it = 0;
    int u = u0, ustart = us0;
    for (int gg = g0; gg < g1; ) {
        const int seq = nunit_seq(P, u), lo = nunit_lo(P, seq), n = seq - lo + NEWW;
        const int seg_end = min(g1, ustart + n);
        const int start = lo + (gg - ustart), end = min(lo + (seg_end - ustart), seq);
        const int nt = end > start ? (end - start + NBN - 1) / NBN : 0;
        const int b = u / NHP, hp = u % NHP;
        const bool do_new = (seg_end == ustart + n) && w == 0;
        uint2 q_raw[2][4];
        uint2 nk_raw[2][4]; uint4 nv_raw[4]; long long crow = 0;
#pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            const u16* src = P.qkv + (size_t)b * QKVW + (size_t)((2 * hp + kh) * G + g) * D;
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) q_raw[kh][kk] = *reinterpret_cast<const uint2*>(src + 16 * kk + 4 * cq);
        }
        if (do_new) {
            const u16* ksrc = P.qkv + (size_t)b * QKVW + (size_t)(P.HQ + 2 * hp) * D;
            const u16* vsrc = ksrc + P.HKV * D;
#pragma unroll
            for (int kh = 0; kh < 2; ++kh)
#pragma unroll
                for (int kk = 0; kk < 4; ++kk) nk_raw[kh][kk] = *reinterpret_cast<const uint2*>(ksrc + kh * D + 16 * kk + 4 * cq);
#pragma unroll
            for (int mm = 0; mm < 4; ++mm) nv_raw[mm] = *reinterpret_cast<const uint4*>(vsrc + (mm >> 1) * D + 32 * (mm & 1) + 8 * cq);
            crow = P.cache_loc[b];
        }
        u32 qa[2][2][2];                               // [kh][k32 step][dims 4 cq.. / 16 + 4 cq..] (E4M3)
        float qv[2][4][4];
        {
    #pragma unroll
            for (int kh = 0; kh < 2; ++kh) {
                float ss = 0.f;
    #pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    uint2 raw = q_raw[kh][kk];
                    qv[kh][kk][0] = bf16_to_f(raw.x & 0xffff); qv[kh][kk][1] = bf16_to_f(raw.x >> 16);
                    qv[kh][kk][2] = bf16_to_f(raw.y & 0xffff); qv[kh][kk][3] = bf16_to_f(raw.y >> 16);
    #pragma unroll
                    for (int e = 0; e < 4; ++e) ss += qv[kh][kk][e] * qv[kh][kk][e];
                }
                ss += __shfl_xor_sync(0xffffffff, ss, 1);
                ss += __shfl_xor_sync(0xffffffff, ss, 2);
                const float rs = rsqrtf(ss / D + 1e-5f);
    #pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
    #pragma unroll
                    for (int e = 0; e < 4; e += 2) {
                        float x0 = qv[kh][kk][e] * rs, x1 = qv[kh][kk][e + 1] * rs;
                        if (P.has_rope) {
                            float cs, sn; cos_sin((float)seq * P.inv_freq[(16 * kk + 4 * cq + e) >> 1], cs, sn);
                            float y0 = x0 * cs - x1 * sn, y1 = x0 * sn + x1 * cs; x0 = y0; x1 = y1;
                        }
                        qv[kh][kk][e] = x0; qv[kh][kk][e + 1] = x1;
                    }
                    qa[kh][kk >> 1][kk & 1] = (u32)f2e4m3x2(qv[kh][kk][0], qv[kh][kk][1]) | ((u32)f2e4m3x2(qv[kh][kk][2], qv[kh][kk][3]) << 16);
                }
            }
        }
        u32 qh[2][2][4];
        qh_make(qa, qh);
        float m_[2] = {-INFINITY, -INFINITY}, l_[2] = {0.f, 0.f};
        float o[16][4];
#pragma unroll
        for (int i = 0; i < 16; ++i) { o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f; }

        if (do_new) {
            // the new token: keys (dims 16 kk + 4 cq + e of each KV head) and values (dims 32 (m&1) + 8 cq + e8 of
            // KV head m >> 1), normalized / RoPE'd / E4M3 as cached, stored by lanes 0..3, attended by warp 0
            float sn2[2];
    #pragma unroll
            for (int kh = 0; kh < 2; ++kh) {
                float kx[4][4]; float ss = 0.f;
    #pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    uint2 raw = nk_raw[kh][kk];
                    kx[kk][0] = bf16_to_f(raw.x & 0xffff); kx[kk][1] = bf16_to_f(raw.x >> 16);
                    kx[kk][2] = bf16_to_f(raw.y & 0xffff); kx[kk][3] = bf16_to_f(raw.y >> 16);
    #pragma unroll
                    for (int e = 0; e < 4; ++e) ss += kx[kk][e] * kx[kk][e];
                }
                ss += __shfl_xor_sync(0xffffffff, ss, 1);
                ss += __shfl_xor_sync(0xffffffff, ss, 2);
                const float rs = rsqrtf(ss / D + 1e-5f);
                float dot = 0.f;
    #pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
    #pragma unroll
                    for (int e = 0; e < 4; e += 2) {
                        float x0 = kx[kk][e] * rs, x1 = kx[kk][e + 1] * rs;
                        if (P.has_rope) {
                            float cs, sn; cos_sin((float)seq * P.inv_freq[(16 * kk + 4 * cq + e) >> 1], cs, sn);
                            float y0 = x0 * cs - x1 * sn, y1 = x0 * sn + x1 * cs; x0 = y0; x1 = y1;
                        }
                        kx[kk][e] = x0 / kscale; kx[kk][e + 1] = x1 / kscale;
                    }
                    u32 k8 = (u32)f2e4m3x2(kx[kk][0], kx[kk][1]) | ((u32)f2e4m3x2(kx[kk][2], kx[kk][3]) << 16);
                    if (g == 0)
                        *reinterpret_cast<u32*>(P.k_cache + crow * (P.HKV * D) + hp * 2 * D + kh * D + 16 * kk + 4 * cq) = k8;
                    // the E4M3 query (as the dots see it) against the stored key
                    const u32 q8 = qa[kh][kk >> 1][kk & 1];
                    const float q0 = e4m3_to_f(q8), q1 = e4m3_to_f(q8 >> 8), q2 = e4m3_to_f(q8 >> 16), q3 = e4m3_to_f(q8 >> 24);
                    dot += q0 * e4m3_to_f(k8) + q1 * e4m3_to_f(k8 >> 8) + q2 * e4m3_to_f(k8 >> 16) + q3 * e4m3_to_f(k8 >> 24);
                }
                dot += __shfl_xor_sync(0xffffffff, dot, 1);
                dot += __shfl_xor_sync(0xffffffff, dot, 2);
                sn2[kh] = dot * f;
            }
            // single-token softmax state: m = s, l = 1 (counted once per row: lane cq == 0), o = v
    #pragma unroll
            for (int r = 0; r < 2; ++r) { m_[r] = sn2[r]; l_[r] = (cq == 0) ? 1.f : 0.f; }
    #pragma unroll
            for (int mm = 0; mm < 4; ++mm) {
                const int kh = mm >> 1;
                uint4 raw = nv_raw[mm];
                u32 wv[4] = {raw.x, raw.y, raw.z, raw.w};
                float vx[8];
    #pragma unroll
                for (int e = 0; e < 4; ++e) { vx[2 * e] = bf16_to_f(wv[e] & 0xffff) / vscale; vx[2 * e + 1] = bf16_to_f(wv[e] >> 16) / vscale; }
                u32 v8a = (u32)f2e4m3x2(vx[0], vx[1]) | ((u32)f2e4m3x2(vx[2], vx[3]) << 16);
                u32 v8b = (u32)f2e4m3x2(vx[4], vx[5]) | ((u32)f2e4m3x2(vx[6], vx[7]) << 16);
                if (g == 0)
                    *reinterpret_cast<uint2*>(P.v_cache + crow * (P.HKV * D) + hp * 2 * D + kh * D + 32 * (mm & 1) + 8 * cq) = make_uint2(v8a, v8b);
                // o[nt] (nt = 4 mm + e) holds physical dims 32 mm + 8 cq + e (col 2cq) and + 4 (col 2cq+1)
    #pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const float va = e4m3_to_f(v8a >> (8 * e)), vb = e4m3_to_f(v8b >> (8 * e));
                    if (kh == 0) { o[4 * mm + e][0] = va; o[4 * mm + e][1] = vb; }
                    else { o[4 * mm + e][2] = va; o[4 * mm + e][3] = vb; }
                }
            }
        }

        for (int i = 0; i < nt; ++i, ++it) {
            const int stg = it % NST;
            mbar_wait(&sm.full[stg], (it / NST) & 1);
            const unsigned char* vb = sm.v[stg];
            // S = Q K^T over this warp's 16 tokens (n-tiles jt = 0, 1): E4M3 m16n8k32, B fragments (token 8 jt + g,
            // bytes 16 c + 4 cq..) straight from the swizzled K rows by ldmatrix (matrix = 8 tokens x one 16-byte chunk)
            float s[2][4];
            u32 kw[2][8];
            const u32 kb = smem_u32(sm.k[stg]);
    #pragma unroll
            for (int jt = 0; jt < 2; ++jt) {
                s[jt][0] = s[jt][1] = s[jt][2] = s[jt][3] = 0.f;
    #pragma unroll
                for (int c0 = 0; c0 < 8; c0 += 4)
                    ldsm_x4(kw[jt][c0], kw[jt][c0 + 1], kw[jt][c0 + 2], kw[jt][c0 + 3], kb + kofs[jt][c0 >> 2]);
            }
    #pragma unroll
            for (int j = 0; j < 4; ++j) {
    #pragma unroll
                for (int jt = 0; jt < 2; ++jt) {
                    qk_step(s[jt], qh, j, kw[jt][2 * j], kw[jt][2 * j + 1]);
                }
            }
            const int tbase = start + i * NBN + 16 * w;
            if (tbase + 16 > end) {
    #pragma unroll
                for (int jt = 0; jt < 2; ++jt)
    #pragma unroll
                    for (int e = 0; e < 2; ++e)
                        if (tbase + 8 * jt + 2 * cq + e >= end) { s[jt][e] = -INFINITY; s[jt][2 + e] = -INFINITY; }
            }
            // online softmax (rows g: s[.][0..1], g+8: s[.][2..3]); l kept as per-thread partial sums
            float mx0 = fmaxf(fmaxf(s[0][0], s[0][1]), fmaxf(s[1][0], s[1][1]));
            float mx1 = fmaxf(fmaxf(s[0][2], s[0][3]), fmaxf(s[1][2], s[1][3]));
            mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 1));
            mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 2));
            mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 1));
            mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 2));
            // the running max moves only when a row's tile max exceeds it by 2^8 (p <= 2^8 in f16 otherwise)
            const float mn0 = (mx0 * f > m_[0] + 8.f) ? mx0 * f : m_[0], mn1 = (mx1 * f > m_[1] + 8.f) ? mx1 * f : m_[1];
            const float mu0 = (mn0 == -INFINITY) ? 0.f : mn0, mu1 = (mn1 == -INFINITY) ? 0.f : mn1;
            const float a0 = ex2(m_[0] - mu0), a1 = ex2(m_[1] - mu1);
            m_[0] = mn0; m_[1] = mn1;
            float p[2][4];
    #pragma unroll
            for (int jt = 0; jt < 2; ++jt) {
                p[jt][0] = ex2(fmaf(s[jt][0], f, -mu0)); p[jt][1] = ex2(fmaf(s[jt][1], f, -mu0));
                p[jt][2] = ex2(fmaf(s[jt][2], f, -mu1)); p[jt][3] = ex2(fmaf(s[jt][3], f, -mu1));
            }
            l_[0] = l_[0] * a0 + p[0][0] + p[0][1] + p[1][0] + p[1][1];
            l_[1] = l_[1] * a1 + p[0][2] + p[0][3] + p[1][2] + p[1][3];
            if (!__all_sync(0xffffffff, a0 == 1.f && a1 == 1.f)) {
    #pragma unroll
                for (int nt = 0; nt < 16; ++nt) { o[nt][0] *= a0; o[nt][1] *= a0; o[nt][2] *= a1; o[nt][3] *= a1; }
            }
            const u32 pa0 = f2_to_f16x2(p[0][0], p[0][1]), pa1 = f2_to_f16x2(p[0][2], p[0][3]);
            const u32 pa2 = f2_to_f16x2(p[1][0], p[1][1]), pa3 = f2_to_f16x2(p[1][2], p[1][3]);
            // O += P V: tokens 2cq, 2cq+1 (b0) and 2cq+8, 2cq+9 (b1) of this warp's 16; n-tile nt = 4 mm + e
            // covers output column n <-> physical dim 32 mm + 4 n + e
            const int t0 = 16 * w + 2 * cq;
    #pragma unroll
            for (int mm = 0; mm < 4; ++mm) {
                const int by = 32 * mm + 4 * g;
                const u32 w0 = *reinterpret_cast<const u32*>(vb + swz(t0, by));
                const u32 w1 = *reinterpret_cast<const u32*>(vb + swz(t0 + 1, by));
                const u32 w2 = *reinterpret_cast<const u32*>(vb + swz(t0 + 8, by));
                const u32 w3 = *reinterpret_cast<const u32*>(vb + swz(t0 + 9, by));
                const u32 x01a = prmt(w0, w1, 0x5140), x01b = prmt(w0, w1, 0x7362);
                const u32 x23a = prmt(w2, w3, 0x5140), x23b = prmt(w2, w3, 0x7362);
                u32 v01al, v01ah, v23al, v23ah, v01bl, v01bh, v23bl, v23bh;
                e4m3x4_to_f16x4(x01a, v01al, v01ah); e4m3x4_to_f16x4(x23a, v23al, v23ah);
                e4m3x4_to_f16x4(x01b, v01bl, v01bh); e4m3x4_to_f16x4(x23b, v23bl, v23bh);
                mma16816(o[4 * mm + 0], pa0, pa1, pa2, pa3, v01al, v23al);
                mma16816(o[4 * mm + 1], pa0, pa1, pa2, pa3, v01ah, v23ah);
                mma16816(o[4 * mm + 2], pa0, pa1, pa2, pa3, v01bl, v23bl);
                mma16816(o[4 * mm + 3], pa0, pa1, pa2, pa3, v01bh, v23bh);
            }
            mbar_arrive(&sm.empty[stg]);
        }

        // ---- merge the 4 warps' states in shared memory, then write the partial of this segment (slot u + c)
        asm volatile("bar.sync 1, 128;\n" ::: "memory");
        float lr0 = l_[0], lr1 = l_[1];
        lr0 += __shfl_xor_sync(0xffffffff, lr0, 1); lr0 += __shfl_xor_sync(0xffffffff, lr0, 2);
        lr1 += __shfl_xor_sync(0xffffffff, lr1, 1); lr1 += __shfl_xor_sync(0xffffffff, lr1, 2);
        if (cq == 0) {
            mbuf[w * 16 + g] = m_[0]; mbuf[w * 16 + g + 8] = m_[1];
            lbuf[w * 16 + g] = lr0; lbuf[w * 16 + g + 8] = lr1;
        }
    #pragma unroll
        for (int mm = 0; mm < 4; ++mm) {
            const int kh = mm >> 1;
            const int row = kh ? g + 8 : g;
            const int ci = kh ? 2 : 0;
    #pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int dd = 32 * (mm & 1) + 8 * cq + e;             // dim within the row's KV head
                obuf[(w * 16 + row) * 64 + dd] = o[4 * mm + e][ci];
                obuf[(w * 16 + row) * 64 + dd + 4] = o[4 * mm + e][ci + 1];
            }
        }
        asm volatile("bar.sync 1, 128;\n" ::: "memory");
        {
            const int row = tid >> 3, d0 = (tid & 7) * 8;
            float mw[4], M = -INFINITY;
    #pragma unroll
            for (int ww = 0; ww < 4; ++ww) { mw[ww] = mbuf[ww * 16 + row]; M = fmaxf(M, mw[ww]); }
            const float Mu = (M == -INFINITY) ? 0.f : M;
            float Lsum = 0.f, wt[4];
    #pragma unroll
            for (int ww = 0; ww < 4; ++ww) { wt[ww] = ex2(mw[ww] - Mu); Lsum += wt[ww] * lbuf[ww * 16 + row]; }
            const float inv = (Lsum > 0.f) ? vscale / Lsum : 0.f;
            float* dst = P.po + ((size_t)(u + c) * 16 + row) * D + d0;
    #pragma unroll
            for (int e = 0; e < 8; ++e) {
                float acc = 0.f;
    #pragma unroll
                for (int ww = 0; ww < 4; ++ww) acc += wt[ww] * obuf[(ww * 16 + row) * 64 + d0 + e];
                dst[e] = acc * inv;
            }
            // (an empty segment - only part of a unit's weighted new-token slots - publishes lse = -inf)
            if ((tid & 7) == 0) P.plse[(size_t)(u + c) * 16 + row] = (Lsum > 0.f) ? Mu + log2f(Lsum) : -INFINITY;
        }
        gg = seg_end; ustart += n; ++u;
    }
}

#if AMERGE == 2
// Epilogue of the atomic merge (PDL-launched after narrow_os): unit u = blockIdx.x, thread t -> row t / 8, dims
// 8 (t % 8) .. + 7: accumulator / l (+ the rare fallback slots, LSE-merged), RMSNorm, gate, BF16 out; then resets
// the unit's accumulator, flags and fallback count for the next call.
extern "C" __global__ void __launch_bounds__(128) os_epilogue(Params P) {
    const int u = blockIdx.x, t = threadIdx.x, row = t >> 3, d0 = (t & 7) * 8;
    const int G = 8, NHP = P.HKV / 2, L = P.L, QKVW = (2 * P.HQ + 2 * P.HKV) * D;
    const int b = u / (L * NHP), j = (u / NHP) % L, hp = u % NHP;
    const size_t tok = (size_t)b * L + j;
    const int head = hp * 2 * G + row;
    const uint4 graw = *reinterpret_cast<const uint4*>(P.qkv + tok * QKVW + (size_t)(P.HQ + 2 * P.HKV) * D + (size_t)head * D + d0);
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
    float o[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float lt = 0.f;
#pragma unroll
    for (int r = 0; r < AM_REP; ++r) {
        const float4* ap = reinterpret_cast<const float4*>(P.acc + ((size_t)u * AM_REP + r) * 1024 + row * 64 + d0);
        const float4 x = ap[0], y = ap[1];
        o[0] += x.x; o[1] += x.y; o[2] += x.z; o[3] += x.w; o[4] += y.x; o[5] += y.y; o[6] += y.z; o[7] += y.w;
        lt += P.accl[(u * AM_REP + r) * 16 + row];
    }
    const int nfb = P.acnt[P.acnt_off + u];
    float lse = lt > 0.f ? log2f(lt) : -INFINITY;
    const float il = lt > 0.f ? 1.f / lt : 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) o[e] *= il;
    for (int s2 = 0; nfb > 0 && s2 < P.S + P.sepnew; ++s2) {
        const int slot = u * (P.S + P.sepnew) + s2;
        if (P.afb[slot]) {
            const float ls = P.plse[(size_t)slot * 16 + row];
            if (ls != -INFINITY) {
                const float mx = fmaxf(lse, ls);
                const float wa = (lse == -INFINITY) ? 0.f : exp2f(lse - mx), wb = exp2f(ls - mx);
                const float* ps = P.po + ((size_t)slot * 16 + row) * 64 + d0;
#pragma unroll
                for (int e = 0; e < 8; ++e) o[e] = (wa * o[e] + wb * ps[e]) / (wa + wb);
                lse = mx + log2f(wa + wb);
            }
        }
    }
    float ss = 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) ss += o[e] * o[e];
    ss += __shfl_xor_sync(0xffffffff, ss, 1);
    ss += __shfl_xor_sync(0xffffffff, ss, 2);
    ss += __shfl_xor_sync(0xffffffff, ss, 4);
    const float rs = rsqrtf(ss / D + 1e-5f);
    const u32 gw[4] = {graw.x, graw.y, graw.z, graw.w};
    u32 ow[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const float g0 = bf16_to_f(gw[e] & 0xffff), g1 = bf16_to_f(gw[e] >> 16);
        const float y0 = o[2 * e] * rs / (1.f + __expf(-g0)), y1 = o[2 * e + 1] * rs / (1.f + __expf(-g1));
        u16 b0, b1;
        asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(b0) : "f"(y0));
        asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(b1) : "f"(y1));
        ow[e] = (u32)b0 | ((u32)b1 << 16);
    }
    *reinterpret_cast<uint4*>(P.out + tok * (P.HQ * D) + (size_t)head * D + d0) = make_uint4(ow[0], ow[1], ow[2], ow[3]);
#pragma unroll
    for (int r = 0; r < AM_REP; ++r) {
        float4* aw = reinterpret_cast<float4*>(P.acc + ((size_t)u * AM_REP + r) * 1024 + row * 64 + d0);
        aw[0] = make_float4(0.f, 0.f, 0.f, 0.f); aw[1] = make_float4(0.f, 0.f, 0.f, 0.f);
        if ((t & 7) == 0) P.accl[(u * AM_REP + r) * 16 + row] = 0.f;
    }
    if (nfb > 0) for (int s2 = t; s2 < P.S + P.sepnew; s2 += 128) P.afb[u * (P.S + P.sepnew) + s2] = 0;
    if (t == 0) P.acnt[u + P.acnt_off] = 0;
}
#endif
'''


_CU = {}


def _ck(r):
    if int(r[0]) != 0:
        raise RuntimeError(f"CUDA error: {r}")
    return r[1] if len(r) == 2 else r[1:]


def _struct_spec(cfg):
    """Public structural config fields baked into the wide kernels' source (as compile-time constants)."""
    return (("L", cfg["q_len"]), ("HQ", cfg["num_q_heads"]), ("HKV", cfg["num_kv_heads"]), ("page", cfg["page_size"]),
            ("window", cfg["window"]), ("has_rope", 1 if cfg["rope_theta"] else 0))


SPEC_PLAN = 1   # the wide kernels also bake the plan's slice / CTA / unit counts and the page-table stride
NARROW_SPEC = {"narrow_bal"}   # narrow kernels compiled with the structural config baked in (H200: narrow_ws / narrow_os gain nothing)


def _spec_defs(name, defs, cfg):
    """(defines + tag, spec) for a kernel compiled with the structural config fields as constants."""
    spec = _struct_spec(cfg)
    return defs + ("STRUCT_" + "_".join(str(int(x)) for _, x in spec),), spec


def _specialize(src, spec):
    import re
    for field, value in spec:
        src = re.sub(r"\bP\." + field + r"\b", str(int(value)), src)
    return src


def _cu_function(src, name, defines=(), spec=None):
    key = (name, defines, spec)
    fn = _CU.get(key)
    if fn is None:
        if spec is not None:
            src = _specialize(src, spec)
        prog = _ck(_nvrtc.nvrtcCreateProgram(src.encode(), (name + ".cu").encode(), 0, [], []))
        opts = [b"-arch=sm_90a", b"-std=c++17", b"--use_fast_math"] + [("-D" + d).encode() for d in defines]
        if name == "wide_vgrid":
            opts += [b"-I/usr/local/cuda/include", b"-I/usr/local/cuda/include/cccl"]
        res = _nvrtc.nvrtcCompileProgram(prog, len(opts), opts)
        if int(res[0]) != 0:
            n = _ck(_nvrtc.nvrtcGetProgramLogSize(prog))
            log = b" " * n
            _nvrtc.nvrtcGetProgramLog(prog, log)
            raise RuntimeError("NVRTC failed:\n" + log.decode(errors="replace"))
        n = _ck(_nvrtc.nvrtcGetCUBINSize(prog))
        cubin = b" " * n
        _ck(_nvrtc.nvrtcGetCUBIN(prog, cubin))
        mod = _ck(_cu.cuModuleLoadData(cubin))
        fn = _ck(_cu.cuModuleGetFunction(mod, name.encode()))
        _CU[key] = fn
    return fn


class _WideParams(ctypes.Structure):
    _fields_ = [("qkv", ctypes.c_void_p), ("seq_lens", ctypes.c_void_p), ("cache_loc", ctypes.c_void_p),
                ("page_table", ctypes.c_void_p), ("k_cache", ctypes.c_void_p), ("v_cache", ctypes.c_void_p),
                ("k_scale", ctypes.c_void_p), ("v_scale", ctypes.c_void_p), ("inv_freq", ctypes.c_void_p),
                ("po", ctypes.c_void_p), ("plse", ctypes.c_void_p), ("pt_stride", ctypes.c_int),
                ("qscale", ctypes.c_float), ("L", ctypes.c_int), ("HQ", ctypes.c_int), ("HKV", ctypes.c_int),
                ("page", ctypes.c_int), ("window", ctypes.c_int), ("has_rope", ctypes.c_int), ("S", ctypes.c_int)]



class _NarrowParams(ctypes.Structure):
    _fields_ = _WideParams._fields_ + [("sepnew", ctypes.c_int), ("acc", ctypes.c_void_p), ("accl", ctypes.c_void_p),
                                       ("acnt", ctypes.c_void_p), ("afb", ctypes.c_void_p), ("aout", ctypes.c_void_p),
                                       ("acnt_off", ctypes.c_int)]


def _launch_pdl(fn, grid, block, smem, params, stream):
    """Launch as a programmatic dependent of the previous kernel in the stream (griddepcontrol.wait inside)."""
    cfg = _cu.CUlaunchConfig()
    cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = grid, 1, 1
    cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = block, 1, 1
    cfg.sharedMemBytes = smem
    cfg.hStream = _cu.CUstream(stream)
    at = _cu.CUlaunchAttribute()
    at.id = _cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
    at.value.programmaticStreamSerializationAllowed = 1
    cfg.attrs = [at]
    cfg.numAttrs = 1
    holder = (ctypes.c_void_p * 1)(ctypes.addressof(params))
    _ck(_cu.cuLaunchKernelEx(cfg, fn, ctypes.addressof(holder), 0))


def _launch(fn, grid, block, smem, params, stream):
    holder = (ctypes.c_void_p * 1)(ctypes.addressof(params))
    _ck(_cu.cuLaunchKernel(fn, grid, 1, 1, block, 1, 1, smem, _cu.CUstream(stream), ctypes.addressof(holder), 0))


@triton.jit
def _merge_cuwide_kernel(po_ptr, plse_ptr, qkv_ptr, seq_lens_ptr, out_ptr,
                         L: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr,
                         WINDOW: tl.constexpr, S: tl.constexpr, MR: tl.constexpr, SB: tl.constexpr):
    """Merge for the CUDA wide kernel: unit (request, KV pair) split into S slices of its cached range,
    slice 0 also holding the block's new tokens."""
    NHP: tl.constexpr = HKV // 2
    M: tl.constexpr = (HQ // HKV) * L
    u = tl.program_id(0)
    seq = tl.load(seq_lens_ptr + u // NHP)
    if WINDOW > 0:
        lo = tl.maximum(seq - WINDOW + 1, 0)
    else:
        lo = seq * 0
    n_u = seq - lo
    nslot = tl.maximum(tl.cdiv(n_u, tl.maximum(tl.cdiv(n_u, S), 1)), 1)
    rows = tl.program_id(1) * MR + tl.arange(0, MR)
    gate = _wide_gate(qkv_ptr, u // NHP, u % NHP, rows, L, HQ, HKV, D, M)
    tl.extra.cuda.gdc_wait()
    _merge_and_gate(po_ptr, plse_ptr, qkv_ptr, out_ptr, u * S, nslot, u // NHP, u % NHP, rows, gate,
                    L, HQ, HKV, D, M, SB)


def _cuwide2(data, cfg, out, invf, s_slices, nst=4, mr=4, msb=0, mwarps=4, ncw=2, hoist=0):
    """CUDA verify kernel, each unit (request, KV pair) split into s_slices CTAs (two per SM at most)."""
    batch, length = cfg["batch"], cfg["q_len"]
    hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    qkv = data["qkv"]
    device = qkv.device
    nunits = batch * hkv // 2
    m = (hq // hkv) * length
    p = nunits * s_slices
    po, plse, cnt = _workspace(p, 2 * m, d, nunits, device)
    # ncw 4: two consumer warpgroups per KV head on alternate tiles, one CTA per SM
    defs = (f"NST={nst}", f"NCW={ncw}", f"HOIST={hoist}") + (("MINB=1", "CREG=112") if ncw == 4 else ("MINB=2",))
    spec = _struct_spec(cfg) + ((("S", s_slices), ("pt_stride", data["page_table"].stride(0))) if SPEC_PLAN else ())
    defs = defs + ("STRUCT_" + "_".join(str(int(x)) for _, x in spec),)
    fn = _cu_function(CUDA_WS2_SRC, "wide_ws2", defs, spec)
    off_v = (16 * nst + 1023) // 1024 * 1024 + nst * 2 * 4096
    smem = (off_v + nst * 2 * (64 * 64 + 64) + 1023) // 1024 * 1024 + ncw * (9216 if ncw == 2 else 8192) + 1024   # FP8PV iff ncw 2
    key = ("smemattr2",) + defs
    if key not in _CU:
        _ck(_cu.cuFuncSetAttribute(fn, _cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem))
        _CU[key] = True
    pr = _WideParams(qkv.data_ptr(), data["seq_lens"].data_ptr(), data["cache_loc"].data_ptr(),
                     data["page_table"].data_ptr(), data["k_cache"].data_ptr(), data["v_cache"].data_ptr(),
                     data["k_scale"].data_ptr(), data["v_scale"].data_ptr(), invf.data_ptr(), po.data_ptr(),
                     plse.data_ptr(), data["page_table"].stride(0),
                     cfg["qk_scale_factor"] * cfg["sm_scale"] * LOG2E, length, hq, hkv,
                     cfg["page_size"], cfg["window"], 1 if cfg["rope_theta"] else 0, s_slices)
    _launch(fn, p, 128 * ncw + 128, smem, pr, torch.cuda.current_stream().cuda_stream)
    _merge_cuwide_kernel[(nunits, 2 * m // mr)](
        po, plse, qkv, data["seq_lens"], out,
        L=length, HQ=hq, HKV=hkv, D=d, WINDOW=cfg["window"], S=s_slices, MR=mr,
        SB=msb or min(64, triton.next_power_of_2(s_slices), max(1, 16384 // (mr * d))), num_warps=mwarps,
        launch_pdl=True)
    return out



class _WvParams(ctypes.Structure):
    _fields_ = _WideParams._fields_ + [("U", ctypes.c_int)]


def _cuwv(data, cfg, out, invf, p, nst=4, mr=4, mwarps=4, neww=1, sb=0):
    """CUDA verify kernel over a balanced split of all units' cached tokens into p CTAs (two per SM)."""
    batch, length = cfg["batch"], cfg["q_len"]
    hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    qkv = data["qkv"]
    device = qkv.device
    nunits = batch * hkv // 2
    m = (hq // hkv) * length
    po, plse, cnt = _workspace(nunits + p, 2 * m, d, nunits, device)
    defs = (f"NST={nst}",) + ((f"NEWW={neww}",) if neww != 1 else ())
    spec = _struct_spec(cfg) + ((("P", p), ("U", nunits), ("pt_stride", data["page_table"].stride(0))) if SPEC_PLAN else ())
    defs = defs + ("STRUCT_" + "_".join(str(int(x)) for _, x in spec),)
    fn = _cu_function(CUDA_WV_SRC, "wide_bal", defs, spec)
    off_v = (16 * nst + 1023) // 1024 * 1024 + nst * 2 * 4096
    smem = (off_v + nst * 2 * (64 * 64 + 64) + 1023) // 1024 * 1024 + 2 * 4096 + 4 * 72 * 64 + 1024
    key = ("smemattr_wv",) + defs
    if key not in _CU:
        _ck(_cu.cuFuncSetAttribute(fn, _cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem))
        _CU[key] = True
    pr = _WvParams(qkv.data_ptr(), data["seq_lens"].data_ptr(), data["cache_loc"].data_ptr(),
                   data["page_table"].data_ptr(), data["k_cache"].data_ptr(), data["v_cache"].data_ptr(),
                   data["k_scale"].data_ptr(), data["v_scale"].data_ptr(), invf.data_ptr(), po.data_ptr(),
                   plse.data_ptr(), data["page_table"].stride(0),
                   cfg["qk_scale_factor"] * cfg["sm_scale"] * LOG2E, length, hq, hkv,
                   cfg["page_size"], cfg["window"], 1 if cfg["rope_theta"] else 0, p, nunits)
    _launch(fn, p, 384, smem, pr, torch.cuda.current_stream().cuda_stream)
    _merge_wide_kernel[(nunits, 2 * m // mr)](
        po, plse, qkv, data["seq_lens"], out,
        L=length, HQ=hq, HKV=hkv, D=d, WINDOW=cfg["window"], U=nunits, UB=triton.next_power_of_2(nunits), P=p,
        MR=mr, SB=sb or max(1, min(64, 8192 // (mr * d))), PDL=True, num_warps=mwarps, NEWW=neww, launch_pdl=True)
    return out



P64_ON = 1   # (dev/svf) page sizes that are multiples of 64: verify full on wide_c2p (whole-page TMA tiles)
WCP_NTL = 4   # (dev/svf) wide_c2p K/V tile slots (2 CTAs per SM: at most 5)
WCP_PTA = 5   # pairs of page entries staged ahead


class _TMapHolder:
    pass


def _tmap_rows(base, rows, row_bytes):
    """2-D tensor map over a KV pool as [rows, row_bytes] (uint8), box 64 rows x 128 B (one KV-head pair), 128B swizzle."""
    dt = _cu.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_UINT8
    u64, u32 = _cu.cuuint64_t, _cu.cuuint32_t
    return _ck(_cu.cuTensorMapEncodeTiled(dt, 2, base, [u64(row_bytes), u64(rows)], [u64(row_bytes)], [u32(128), u32(64)],
                                          [u32(1), u32(1)],
                                          _cu.CUtensorMapInterleave.CU_TENSOR_MAP_INTERLEAVE_NONE,
                                          _cu.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_128B,
                                          _cu.CUtensorMapL2promotion.CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                                          _cu.CUtensorMapFloatOOBfill.CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE))


def _cuwcp(data, cfg, out, invf, p, nst=5, mr=4, mwarps=4, neww=1):
    """CUDA verify kernel (full layers, page size a multiple of 64): wide_c2p = wide_c2 on whole-page tiles by TMA."""
    batch, length = cfg["batch"], cfg["q_len"]
    hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    qkv = data["qkv"]
    device = qkv.device
    nunits = batch * hkv // 2
    m = (hq // hkv) * length
    po, plse, cnt = _workspace(nunits + p, 2 * m, d, nunits, device)
    defs = (f"NST={nst}", f"SEGMAX={nunits}", f"NTL={WCP_NTL}", f"PTA={WCP_PTA}") + ((f"NEWW={neww}",) if neww != 1 else ())
    defs = defs + ("EMASK_WC=%#x" % (0x4912 if nunits <= 8 else 0x5252),)
    spec = _struct_spec(cfg) + (("P", p), ("U", nunits), ("pt_stride", data["page_table"].stride(0)))
    defs = defs + ("STRUCT_" + "_".join(str(int(x)) for _, x in spec),)
    fn = _cu_function(CUDA_WCP_SRC, "wide_c2p", defs, spec)
    hdr = 2 * WCP_NTL * 8 + 8 * 8 + 8
    hdr = (hdr + 15) // 16 * 16 + (nunits + 1) * 16
    hdr = (hdr + 15) // 16 * 16 + 8 * 2 * 4 * 2
    smem = (hdr + 1023) // 1024 * 1024 + WCP_NTL * 2 * 8192 + 8192 + 4 * 72 * 64 + 1024
    key = ("smemattr_wcp",) + defs
    if key not in _CU:
        _ck(_cu.cuFuncSetAttribute(fn, _cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem))
        _CU[key] = True
    kc, vc = data["k_cache"], data["v_cache"]
    rows = kc.shape[0] * kc.shape[1]
    tmk = _tmap_rows(kc.data_ptr(), rows, hkv * d)
    tmv = _tmap_rows(vc.data_ptr(), rows, hkv * d)
    pr = _WvParams(qkv.data_ptr(), data["seq_lens"].data_ptr(), data["cache_loc"].data_ptr(),
                   data["page_table"].data_ptr(), kc.data_ptr(), vc.data_ptr(),
                   data["k_scale"].data_ptr(), data["v_scale"].data_ptr(), invf.data_ptr(), po.data_ptr(),
                   plse.data_ptr(), data["page_table"].stride(0),
                   cfg["qk_scale_factor"] * cfg["sm_scale"] * LOG2E, length, hq, hkv,
                   cfg["page_size"], cfg["window"], 1 if cfg["rope_theta"] else 0, p, nunits)
    args = (ctypes.c_void_p * 3)(tmk.getPtr(), tmv.getPtr(), ctypes.addressof(pr))
    _ck(_cu.cuLaunchKernel(fn, p, 1, 1, 256, 1, 1, smem, _cu.CUstream(torch.cuda.current_stream().cuda_stream),
                           ctypes.addressof(args), 0))
    _merge_wide_kernel[(nunits, 2 * m // mr)](
        po, plse, qkv, data["seq_lens"], out,
        L=length, HQ=hq, HKV=hkv, D=d, WINDOW=cfg["window"], U=nunits, UB=triton.next_power_of_2(nunits), P=p,
        MR=mr, SB=max(1, min(64, 8192 // (mr * d))), PDL=True, num_warps=mwarps, NEWW=neww, P64=1, launch_pdl=True)
    return out


WCT_ON = 1   # (dev/svf) page-64 verify full on wide_c2t (one CTA of two teams per SM)
WCT_NPMAX = 512   # (dev/svf) wide_c2t: pairs per team staged in the prologue


def _wct_pairs_bound(batch, hkv, max_ctx, p, neww=None):
    """Upper bound on a wide_c2t team's 128-token pairs from the shapes only (every request at the page table's
    capacity, whole tiles, the new-token slot, segments padded to even tiles)."""
    units = batch * hkv // 2
    total = units * ((max_ctx + 63) // 64 * 64 + (neww or NEWW_DEFAULT))
    per = (triton.cdiv(total, p) + 63) // 64 * 64
    return per // 128 + units + 2


WCT_SB = 0      # (dev/svf) wide_c2t merge slot chunk from the shapes (0: 8192 // (MR D))
WCT_NEWW_LONG = 512   # (dev/svf) wide_c2t new-token share weight when the page table holds >= WCT_NEWW_CTX tokens
WCT_NEWW_CTX = 32768  # (H200: verify16 / 32 / 12 / 24 full at 80K -0.6 / -0.3 / -1.4 / -1.5 us vs 256; flat at 4K-16K)
WCT_SKIPB = 1         # (dev/svf) wide_c2t skips a segment's padding tile in its last pair (two softmax paths in the loop)
WCT_SKIPB_CTX = 32768  # (H200: B16 / B32 @16K -0.7 / -0.7 us, B12@8K -0.35; at 80K +0.6..+2 us: only below this page-table size)
WCT_EMASK = 0x5a52   # (dev/svf) wide_c2t MUFU-free P registers with the one-FFMA exponent (H200: verify16 / 32 -0.8 / -1.7 us vs 0x5252)
WCT_DP = 1   # (dev/svf) wide_c2t share slots over requests when a request has an even number > 1 of KV-head pairs
WCT_DP_CTX = 32768   # (H200: dp B2 / B4 / B8 at 80K -2..-3%; at 4K-16K +3..7%: only for page tables of >= 32K tokens)
WCT_MIN_UNITS = 8   # (H200: units <= 8 stay on wide_c2p, two CTAs per SM: B6 43.3 vs 44.3, B8 53.0 vs 53.7 us)


def _wct_neww(max_ctx):
    """wide_c2t's new-token share weight from the shapes: a unit's new-token block (plus its segment switch) is charged
    as this many stream positions."""
    return WCT_NEWW_LONG if max_ctx >= WCT_NEWW_CTX else NEWW_DEFAULT


def _wct_sb(p, nunits, mr, d):
    sb = max(1, min(64, 8192 // (mr * d)))
    if WCT_SB:
        sb = min(sb, max(8, triton.next_power_of_2(-(-p // (2 * nunits)) + 2)))
    return sb


def _cuwct(data, cfg, out, invf, p, nst=5, mr=4, mwarps=4, neww=1):
    """wide_c2p folded into one 512-thread CTA per SM (two teams = the former two CTAs; p virtual CTAs)."""
    batch, length = cfg["batch"], cfg["q_len"]
    hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    qkv = data["qkv"]
    device = qkv.device
    nunits = batch * hkv // 2
    m = (hq // hkv) * length
    po, plse, cnt = _workspace(nunits + p, 2 * m, d, nunits, device)
    nhp = hkv // 2
    nhpv = nhp if (WCT_DP and nhp > 1 and nhp % 2 == 0 and p % nhp == 0
                   and data["page_table"].shape[1] * cfg["page_size"] >= WCT_DP_CTX) else 1
    defs = (f"NST={nst}", f"SEGMAX={nunits}", f"NTL={WCP_NTL}", f"PTA={WCP_PTA}", f"NPMAX={WCT_NPMAX}") + ((f"NEWW={neww}",) if neww != 1 else ())
    defs = defs + ((f"NHPV={nhpv}",) if nhpv > 1 else ())
    if WCT_SKIPB and data["page_table"].shape[1] * cfg["page_size"] < WCT_SKIPB_CTX:
        defs = defs + ("SKIPB=1",)
    defs = defs + ("EMASK_WC=%#x" % (0x4912 if nunits <= 8 else WCT_EMASK),)
    spec = _struct_spec(cfg) + (("P", p), ("U", nunits), ("pt_stride", data["page_table"].stride(0)))
    defs = defs + ("STRUCT_" + "_".join(str(int(x)) for _, x in spec),)
    fn = _cu_function(CUDA_WCT_SRC, "wide_c2t", defs, spec)
    hdr = 2 * 2 * 8 + 2 * 8 + 8
    hdr = (hdr + 15) // 16 * 16 + (nunits + 1) * 16
    hdr = (hdr + 15) // 16 * 16 + (nunits + 1) * 8    # (segx)
    hdr = (hdr + 15) // 16 * 16 + 2 * WCT_NPMAX * 4 * 2
    team = (hdr + 1023) // 1024 * 1024 + WCP_NTL * 2 * 8192 + 8192 + 4 * 72 * 64
    smem = 2 * team + 1024 + 2 * 16 * 128 * 4 + 2 * 2 * 128 * 4 + 16   # (+ team 1's parked partial and its barrier)
    key = ("smemattr_wct",) + defs
    if key not in _CU:
        _ck(_cu.cuFuncSetAttribute(fn, _cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem))
        _CU[key] = True
    kc, vc = data["k_cache"], data["v_cache"]
    rows = kc.shape[0] * kc.shape[1]
    tmk = _tmap_rows(kc.data_ptr(), rows, hkv * d)
    tmv = _tmap_rows(vc.data_ptr(), rows, hkv * d)
    pr = _WvParams(qkv.data_ptr(), data["seq_lens"].data_ptr(), data["cache_loc"].data_ptr(),
                   data["page_table"].data_ptr(), kc.data_ptr(), vc.data_ptr(),
                   data["k_scale"].data_ptr(), data["v_scale"].data_ptr(), invf.data_ptr(), po.data_ptr(),
                   plse.data_ptr(), data["page_table"].stride(0),
                   cfg["qk_scale_factor"] * cfg["sm_scale"] * LOG2E, length, hq, hkv,
                   cfg["page_size"], cfg["window"], 1 if cfg["rope_theta"] else 0, p, nunits)
    args = (ctypes.c_void_p * 3)(tmk.getPtr(), tmv.getPtr(), ctypes.addressof(pr))
    _ck(_cu.cuLaunchKernel(fn, p // 2, 1, 1, 512, 1, 1, smem, _cu.CUstream(torch.cuda.current_stream().cuda_stream),
                           ctypes.addressof(args), 0))
    _merge_wide_kernel[(nunits, 2 * m // mr)](
        po, plse, qkv, data["seq_lens"], out,
        L=length, HQ=hq, HKV=hkv, D=d, WINDOW=cfg["window"], U=nunits, UB=triton.next_power_of_2(nunits), P=p,
        MR=mr, SB=_wct_sb(p, nunits, mr, d), PDL=True, num_warps=mwarps, NEWW=neww, P64=6 if nhpv > 1 else 5, launch_pdl=True)
    return out


def _cuwc(data, cfg, out, invf, p, nst=5, mr=4, mwarps=4, neww=1):
    """CUDA verify kernel (full layers): wide_c2, 128-column softmax, consumer-issued gathers, two CTAs per SM."""
    batch, length = cfg["batch"], cfg["q_len"]
    hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    qkv = data["qkv"]
    device = qkv.device
    nunits = batch * hkv // 2
    m = (hq // hkv) * length
    po, plse, cnt = _workspace(nunits + p, 2 * m, d, nunits, device)
    defs = (f"NST={nst}", f"SEGMAX={nunits}") + ((f"NEWW={neww}",) if neww != 1 else ())
    # MUFU-free exp2 -> E4M3 on a static subset of the P registers (dev/expint): split by launch size
    defs = defs + ("EMASK_WC=%#x" % (0x4912 if nunits <= 8 else 0x5252),)
    spec = _struct_spec(cfg) + ((("P", p), ("U", nunits), ("pt_stride", data["page_table"].stride(0))) if SPEC_PLAN else ())
    defs = defs + ("STRUCT_" + "_".join(str(int(x)) for _, x in spec),)
    fn = _cu_function(CUDA_WC_SRC, "wide_c2", defs, spec)
    hdr = 2 * 2 * 8 + 4 * 8 + 8
    hdr = (hdr + 15) // 16 * 16 + (nunits + 1) * 16
    hdr = (hdr + 15) // 16 * 16 + 4 * 128 * 4
    smem = (hdr + 1023) // 1024 * 1024 + 4 * 2 * 8192 + 8192 + 4 * 72 * 64 + 1024
    key = ("smemattr_wc",) + defs
    if key not in _CU:
        _ck(_cu.cuFuncSetAttribute(fn, _cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem))
        _CU[key] = True
    pr = _WvParams(qkv.data_ptr(), data["seq_lens"].data_ptr(), data["cache_loc"].data_ptr(),
                   data["page_table"].data_ptr(), data["k_cache"].data_ptr(), data["v_cache"].data_ptr(),
                   data["k_scale"].data_ptr(), data["v_scale"].data_ptr(), invf.data_ptr(), po.data_ptr(),
                   plse.data_ptr(), data["page_table"].stride(0),
                   cfg["qk_scale_factor"] * cfg["sm_scale"] * LOG2E, length, hq, hkv,
                   cfg["page_size"], cfg["window"], 1 if cfg["rope_theta"] else 0, p, nunits)
    _launch(fn, p, 256, smem, pr, torch.cuda.current_stream().cuda_stream)
    _merge_wide_kernel[(nunits, 2 * m // mr)](
        po, plse, qkv, data["seq_lens"], out,
        L=length, HQ=hq, HKV=hkv, D=d, WINDOW=cfg["window"], U=nunits, UB=triton.next_power_of_2(nunits), P=p,
        MR=mr, SB=max(1, min(64, 8192 // (mr * d))), PDL=True, num_warps=mwarps, NEWW=neww, launch_pdl=True)
    return out


WCF_ON = 1   # (dev/svf) verify full (cuwc plans) off the page-64 path on wide_c2f (one CTA of two teams per SM)
WCF_MIN_UNITS = 8
def _cuwcf(data, cfg, out, invf, p, nst=5, mr=4, mwarps=4, neww=1):
    """wide_c2 folded into one 512-thread CTA per SM (two teams = the former two CTAs; p virtual CTAs)."""
    batch, length = cfg["batch"], cfg["q_len"]
    hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    qkv = data["qkv"]
    device = qkv.device
    nunits = batch * hkv // 2
    m = (hq // hkv) * length
    po, plse, cnt = _workspace(nunits + p, 2 * m, d, nunits, device)
    defs = (f"NST={nst}", f"SEGMAX={nunits}") + ((f"NEWW={neww}",) if neww != 1 else ())
    # MUFU-free exp2 -> E4M3 on a static subset of the P registers (dev/expint): split by launch size
    defs = defs + ("EMASK_WC=%#x" % (0x4912 if nunits <= 8 else 0x5252),)
    spec = _struct_spec(cfg) + ((("P", p), ("U", nunits), ("pt_stride", data["page_table"].stride(0))) if SPEC_PLAN else ())
    defs = defs + ("STRUCT_" + "_".join(str(int(x)) for _, x in spec),)
    fn = _cu_function(CUDA_WCF_SRC, "wide_c2f", defs, spec)
    hdr = 2 * 2 * 8 + 4 * 8 + 8
    hdr = (hdr + 15) // 16 * 16 + (nunits + 1) * 16
    hdr = (hdr + 15) // 16 * 16 + 4 * 128 * 4
    smem = 2 * ((hdr + 1023) // 1024 * 1024 + 4 * 2 * 8192 + 8192 + 4 * 72 * 64) + 1024
    key = ("smemattr_wcf",) + defs
    if key not in _CU:
        _ck(_cu.cuFuncSetAttribute(fn, _cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem))
        _CU[key] = True
    pr = _WvParams(qkv.data_ptr(), data["seq_lens"].data_ptr(), data["cache_loc"].data_ptr(),
                   data["page_table"].data_ptr(), data["k_cache"].data_ptr(), data["v_cache"].data_ptr(),
                   data["k_scale"].data_ptr(), data["v_scale"].data_ptr(), invf.data_ptr(), po.data_ptr(),
                   plse.data_ptr(), data["page_table"].stride(0),
                   cfg["qk_scale_factor"] * cfg["sm_scale"] * LOG2E, length, hq, hkv,
                   cfg["page_size"], cfg["window"], 1 if cfg["rope_theta"] else 0, p, nunits)
    _launch(fn, p // 2, 512, smem, pr, torch.cuda.current_stream().cuda_stream)
    _merge_wide_kernel[(nunits, 2 * m // mr)](
        po, plse, qkv, data["seq_lens"], out,
        L=length, HQ=hq, HKV=hkv, D=d, WINDOW=cfg["window"], U=nunits, UB=triton.next_power_of_2(nunits), P=p,
        MR=mr, SB=max(1, min(64, 8192 // (mr * d))), PDL=True, num_warps=mwarps, NEWW=neww, launch_pdl=True)
    return out


class _C4Params(ctypes.Structure):
    _fields_ = _WvParams._fields_ + [("sync", ctypes.c_void_p), ("out", ctypes.c_void_p), ("kvb", ctypes.c_ulonglong)]


def _sync_buf(device):
    """In-kernel merge counters (arrival, departure): zero between calls (the last CTA out resets them)."""
    key = ("sync", device)
    t = _CACHE.get(key)
    if t is None:
        t = _CACHE[key] = torch.zeros(32 + 32 * 1024, dtype=torch.int32, device=device)   # counters; per-CTA flags at 32 +
    return t


def _num_sms(device):
    key = ("sms", device)
    n = _CACHE.get(key)
    if n is None:
        n = _CACHE[key] = torch.cuda.get_device_properties(device).multi_processor_count
    return n


def _launch_coop(fn, grid, block, smem, params, stream):
    """Launch with the cooperative attribute: all CTAs co-resident (the in-kernel merge spins on them), or the
    launch fails."""
    cfg = _cu.CUlaunchConfig()
    cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = grid, 1, 1
    cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = block, 1, 1
    cfg.sharedMemBytes = smem
    cfg.hStream = _cu.CUstream(stream)
    at = _cu.CUlaunchAttribute()
    at.id = _cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_COOPERATIVE
    at.value.cooperative = 1
    cfg.attrs = [at]
    cfg.numAttrs = 1
    holder = (ctypes.c_void_p * 1)(ctypes.addressof(params))
    _ck(_cu.cuLaunchKernelEx(cfg, fn, ctypes.addressof(holder), 0))


def _c4_smem():
    off = 144 + 4096
    off = (off + 1023) // 1024 * 1024 + 2 * 65536 + 16384 + 36864 + 38912
    return (off + 1023) // 1024 * 1024 + 1024


# per unit count: in-kernel merge variant (FMERGE 1: counter barrier, then one load round; 4: per-CTA flags, rows
# folded in as their CTAs publish) - H100: batch 1 counter 15.2-15.5 vs flags 16.1 us; batch 2-4 flags 0.9-2 us faster
WS4_XDEFS = {1: (), 2: ("FMERGE=4", "FMB=6"), 3: ("FMERGE=4", "FMB=6"), 4: ("FMERGE=4", "FMB=6")}


# emulated P registers (of 16 per 128-column softmax) of wide_i4 (1 unit) / wide_s4 (2..4 units): bit
# kk * 4 + r = P register p8[kk][r] uses the MUFU-free s16q sequence (dev/expint/v174/README.md)
EMASK_W4_UNITS = {1: 0x5252, 2: 0x2104, 3: 0x2104, 4: 0x2104}


def _cuws4(data, cfg, out, invf, xdefs=None):
    """CUDA verify kernel (full layers, at most a few KV-head-pair units), one CTA per SM, merged in the kernel:
    wide_i4 for a single unit (a static split of its 128-token pairs: page table and queries load at entry),
    wide_s4 otherwise (each unit a block of CTAs proportional to its length)."""
    batch, length = cfg["batch"], cfg["q_len"]
    hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    qkv = data["qkv"]
    device = qkv.device
    nunits = batch * hkv // 2
    m = (hq // hkv) * length
    p = _num_sms(device)
    if xdefs is None:
        xdefs = WS4_XDEFS.get(nunits, ("FMERGE=4", "FMB=6"))
    po, plse, cnt = _workspace(nunits + p, 2 * m, d, nunits, device)
    smem = _c4_smem()
    fmr = triton.next_power_of_2(triton.cdiv(nunits * 2 * m, p))
    fmk = triton.cdiv(p // nunits + 2, 512 // fmr // 16)
    stream_merge = any(x in xdefs for x in ("FMERGE=4", "HSPLIT=1"))   # (wide_s4 only)
    name = "wide_i4" if nunits == 1 and p >= 2 * m and not stream_merge else "wide_s4"   # (wide_i4: CTA c merges row c)
    defs = (f"SMEMSZ={smem}", f"FMR={fmr}", f"FMK={fmk}", f"FMW={triton.cdiv(p, 32)}") + tuple(xdefs)
    # MUFU-free exp2 -> E4M3 on a static subset of the P registers (dev/expint/v174): split per unit count
    defs = defs + ("EMASK_W4=%#x" % EMASK_W4_UNITS.get(nunits, EMASK_W4_UNITS[4]),)
    spec = _struct_spec(cfg) + (("P", p), ("U", nunits), ("pt_stride", data["page_table"].stride(0)))
    defs = defs + ("STRUCT_" + "_".join(str(int(x)) for _, x in spec),)
    fn = _cu_function(CUDA_WS4_SRC, name, defs, spec)
    key = ("smemattr_ws4", name) + defs
    if key not in _CU:
        _ck(_cu.cuFuncSetAttribute(fn, _cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem))
        _CU[key] = True
    pr = _C4Params(qkv.data_ptr(), data["seq_lens"].data_ptr(), data["cache_loc"].data_ptr(),
                   data["page_table"].data_ptr(), data["k_cache"].data_ptr(), data["v_cache"].data_ptr(),
                   data["k_scale"].data_ptr(), data["v_scale"].data_ptr(), invf.data_ptr(), po.data_ptr(),
                   plse.data_ptr(), data["page_table"].stride(0),
                   cfg["qk_scale_factor"] * cfg["sm_scale"] * LOG2E, length, hq, hkv,
                   cfg["page_size"], cfg["window"], 1 if cfg["rope_theta"] else 0, p, nunits,
                   _sync_buf(device).data_ptr(), out.data_ptr(), data["k_cache"].numel() * data["k_cache"].element_size())
    try:
        _launch_coop(fn, p, 512, smem, pr, torch.cuda.current_stream().cuda_stream)
    except RuntimeError:
        # the grid could not be made co-resident (the in-kernel merge needs it): the previous kernels from now on
        global WS4_UNITS
        WS4_UNITS = 0
        return kernel_fn(data)
    return out


def _cunarrow_bal(data, cfg, out, invf, p, nst=4, mr=1, minb=2, mwarps=4, neww=1):
    """CUDA decode kernel over a balanced split of all units' cached tokens into p CTAs."""
    batch = cfg["batch"]
    hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    qkv = data["qkv"]
    device = qkv.device
    nunits = batch * hkv // 2
    m = 2 * hq // hkv
    po, plse, cnt = _workspace(nunits + p, m, d, nunits, device)
    nb_defs = (f"NST={nst}", f"NMINB={minb}") + ((f"NEWW={neww}",) if neww != 1 else ())
    nb_spec = None
    if "narrow_bal" in NARROW_SPEC:
        nb_defs, nb_spec = _spec_defs("narrow_bal", nb_defs, cfg)
    fn = _cu_function(CUDA_NARROW_SRC, "narrow_bal", nb_defs, nb_spec)
    smem = (16 * nst + 4096 + 127) // 128 * 128 + 2 * nst * 64 * 128 + 4 * 16 * 64 * 4 + 2 * 64 * 4
    key = ("smemattr_nb",) + nb_defs
    if key not in _CU:
        _ck(_cu.cuFuncSetAttribute(fn, _cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem))
        _CU[key] = True
    pr = _NarrowParams(qkv.data_ptr(), data["seq_lens"].data_ptr(), data["cache_loc"].data_ptr(),
                       data["page_table"].data_ptr(), data["k_cache"].data_ptr(), data["v_cache"].data_ptr(),
                       data["k_scale"].data_ptr(), data["v_scale"].data_ptr(), invf.data_ptr(), po.data_ptr(),
                       plse.data_ptr(), data["page_table"].stride(0),
                       cfg["qk_scale_factor"] * cfg["sm_scale"] * LOG2E, 1, hq, hkv,
                       cfg["page_size"], cfg["window"], 1 if cfg["rope_theta"] else 0, p, nunits)
    _launch(fn, p, 256, smem, pr, torch.cuda.current_stream().cuda_stream)
    _merge_narrow_kernel[(nunits, m // mr)](
        po, plse, qkv, data["seq_lens"], out,
        L=1, HQ=hq, HKV=hkv, D=d, WINDOW=cfg["window"], U=nunits, UB=triton.next_power_of_2(nunits), P=p, MR=mr,
        SB=max(1, min(64, 8192 // (mr * d))), PDL=True, num_warps=mwarps, NEWW=neww, launch_pdl=True)
    return out


def _cunarrow(data, cfg, out, invf, s_slices, nst=4, mr=1, minb=2, sepnew=0, msb=0, mwarps=4, ilv=0, amerge=0):
    batch = cfg["batch"]
    hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    qkv = data["qkv"]
    device = qkv.device
    nunits = batch * hkv // 2
    m = 2 * hq // hkv
    p = nunits * (s_slices + sepnew)
    po, plse, cnt = _workspace(p, m, d, nunits, device)
    fastp = 0 if cfg["window"] else 1
    ilv = 1 if (ilv and not cfg["window"] and not sepnew) else 0
    nw_defs = (f"NST={nst}", f"NMINB={minb}", f"FASTP={fastp}") + (("ILV=1",) if ilv else ()) \
        + (("AMERGE=2", f"AM_REP={AM_REP_WS}") if amerge else ())
    nw_spec = None
    if "narrow_ws" in NARROW_SPEC:
        nw_defs, nw_spec = _spec_defs("narrow_ws", nw_defs, cfg)
    fn = _cu_function(CUDA_NARROW_SRC, "narrow_ws", nw_defs, nw_spec)
    smem = 2 * nst * 64 * 128 + 4096 + 256
    key = ("smemattr_n",) + nw_defs
    if key not in _CU:
        _ck(_cu.cuFuncSetAttribute(fn, _cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem))
        _CU[key] = True
    pr = _NarrowParams(qkv.data_ptr(), data["seq_lens"].data_ptr(), data["cache_loc"].data_ptr(),
                       data["page_table"].data_ptr(), data["k_cache"].data_ptr(), data["v_cache"].data_ptr(),
                       data["k_scale"].data_ptr(), data["v_scale"].data_ptr(), invf.data_ptr(), po.data_ptr(),
                       plse.data_ptr(), data["page_table"].stride(0),
                       cfg["qk_scale_factor"] * cfg["sm_scale"] * LOG2E, 1, hq, hkv,
                       cfg["page_size"], cfg["window"], 1 if cfg["rope_theta"] else 0, s_slices, sepnew)
    if amerge:
        acc, accl, acnt, afb = _amerge_ws(nunits, p, device)
        pr.acc, pr.accl, pr.acnt, pr.afb, pr.aout = acc.data_ptr(), accl.data_ptr(), acnt.data_ptr(), afb.data_ptr(), out.data_ptr()
        pr.acnt_off = 0
        _launch(fn, p, 256, smem, pr, torch.cuda.current_stream().cuda_stream)
        efn = _cu_function(CUDA_NARROW_SRC, "os_epilogue", nw_defs, nw_spec)
        _launch_pdl(efn, nunits, 128, 0, pr, torch.cuda.current_stream().cuda_stream)
        return out
    _launch(fn, p, 256, smem, pr, torch.cuda.current_stream().cuda_stream)
    _merge_static_kernel[(nunits, m // mr)](
        po, plse, qkv, data["seq_lens"], out,
        L=1, HQ=hq, HKV=hkv, D=d, WINDOW=cfg["window"], S=s_slices, SEPNEW=sepnew, MR=mr,
        SB=msb or min(triton.next_power_of_2(s_slices + sepnew), max(1, 8192 // (mr * d))), PDL=True,
        num_warps=mwarps, ILV=ilv, launch_pdl=True)
    return out

AM_REP = 1


def _amerge_ws(nunits, nslots, device):
    """Accumulator / flag / counter workspace of the atomic merge (zero; every call leaves it zeroed)."""
    key = ("amerge", nunits, nslots, device)
    ws = _CACHE.get(key)
    if ws is None:
        ws = _CACHE[key] = (torch.zeros((nunits * 32, 16, 64), dtype=torch.float32, device=device),
                            torch.zeros((nunits * 32, 16), dtype=torch.float32, device=device),
                            torch.zeros((2 * nslots,), dtype=torch.int32, device=device),
                            torch.zeros((nslots,), dtype=torch.int32, device=device))
    return ws


def _cunarrow_os(data, cfg, out, invf, s_slices, mr=1, msb=0, mwarps=4, upc=1, amerge=0):
    batch, length = cfg["batch"], cfg["q_len"]
    hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    qkv = data["qkv"]
    device = qkv.device
    nunits = batch * length * hkv // 2
    m = 2 * hq // hkv
    p = nunits * (s_slices + 1)
    po, plse, cnt = _workspace(p, m, d, nunits, device)
    os_defs, os_spec = ("NST=4", "NMINB=2", f"OS_UPC={upc}") + ((f"AMERGE={amerge}", f"AM_REP={AM_REP}") if amerge else ()), None
    if "narrow_os" in NARROW_SPEC:
        os_defs, os_spec = _spec_defs("narrow_os", os_defs, cfg)
    fn = _cu_function(CUDA_NARROW_SRC, "narrow_os", os_defs, os_spec)
    pr = _NarrowParams(qkv.data_ptr(), data["seq_lens"].data_ptr(), data["cache_loc"].data_ptr(),
                       data["page_table"].data_ptr(), data["k_cache"].data_ptr(), data["v_cache"].data_ptr(),
                       data["k_scale"].data_ptr(), data["v_scale"].data_ptr(), invf.data_ptr(), po.data_ptr(),
                       plse.data_ptr(), data["page_table"].stride(0),
                       cfg["qk_scale_factor"] * cfg["sm_scale"] * LOG2E, length, hq, hkv,
                       cfg["page_size"], cfg["window"], 1 if cfg["rope_theta"] else 0, s_slices, 1)
    if amerge:
        acc, accl, acnt, afb = _amerge_ws(nunits, p, device)
        pr.acc, pr.accl, pr.acnt, pr.afb, pr.aout = acc.data_ptr(), accl.data_ptr(), acnt.data_ptr(), afb.data_ptr(), out.data_ptr()
        pr.acnt_off = 0
        _launch(fn, p // upc, 128 * upc, 0, pr, torch.cuda.current_stream().cuda_stream)
        if amerge == 2:
            efn = _cu_function(CUDA_NARROW_SRC, "os_epilogue", os_defs, os_spec)
            _launch_pdl(efn, nunits, 128, 0, pr, torch.cuda.current_stream().cuda_stream)
        return out
    _launch(fn, p // upc, 128 * upc, 0, pr, torch.cuda.current_stream().cuda_stream)
    _merge_static_kernel[(nunits, m // mr)](
        po, plse, qkv, data["seq_lens"], out,
        L=length, HQ=hq, HKV=hkv, D=d, WINDOW=cfg["window"], S=s_slices, SEPNEW=1, MR=mr,
        SB=msb or min(triton.next_power_of_2(s_slices + 1), max(1, 8192 // (mr * d))), PDL=True,
        num_warps=mwarps, launch_pdl=True, UPC=upc)
    return out


_CACHE = {}


def _inv_freq(theta, d, device):
    key = ("invf", theta, d, device)
    t = _CACHE.get(key)
    if t is None:
        # Exactly as the reference builds it, so the angles round the same way.
        t = _CACHE[key] = 1.0 / (theta ** (torch.arange(0, d, 2, device=device).float() / d))
    return t


def _workspace(nslots, mp, d, nunits, device):
    key = ("ws", nslots, mp, d, nunits, device)
    ws = _CACHE.get(key)
    if ws is None:
        ws = _CACHE[key] = (torch.empty((nslots, mp, d), dtype=torch.float32, device=device),
                            torch.empty((nslots, mp), dtype=torch.float32, device=device),
                            torch.zeros((nunits,), dtype=torch.int32, device=device))
    return ws


# Tuning knobs (shape-based only), overridable for experiments.
PLAN = {}


NEWW_DEFAULT = 256
AM_REP_WS = 2
AMERGE_WS = 0   # narrow_ws: reductions + PDL epilogue (H200: decode1 full +0.9 us - 132 adds per address; off)
AMERGE_OS = 2   # narrow_os (one unit per CTA): cross-CTA merge by L2 reductions + a small PDL epilogue kernel
                # (H200: decode1 / decode16 sliding -0.1..0.3 us; with two units per CTA (verify1 sliding) slower)
NEWW_NARROW = 128

ROUTE_DP = 1    # (dev/svf) verify full at batch <= 2 with > WS4_UNITS KV-pair units (dp): the general plan (cuwc)
WS4_UNITS = 4   # verify full with up to this many KV-pair units: wide_i4 / wide_s4 (H100: batch 1/2/3/4 -6/-9/-17/-12%)


def _plan(batch, length, hkv, attend_max, window):
    """Kernel choice and tuning from shapes only (tuned on H100)."""
    key = (batch, length, hkv, window)
    if key in PLAN:
        return PLAN[key]
    nhp = hkv // 2
    if length == 1 or (batch <= 2 and not (ROUTE_DP and length == 8 and not window and batch * nhp > WS4_UNITS)):
        units = batch * length * nhp           # narrow units: (request, block token, KV pair)
        if length == 1 and not window and units > 2:
            # CUDA warp-specialized decode kernel, all units' tokens split evenly over two CTAs per SM
            return dict(cunb=True, p=264, nst=4, mr=1, neww=NEWW_NARROW)
        if window and units <= 16:
            # CUDA one-shot kernel: 32 slices of <= 64 cached tokens per unit plus a new-token CTA; block tokens
            # in pairs per CTA (sharing the gathered tiles)
            return dict(cuos=True, s=max(32, triton.cdiv(window, 64)), mr=2 if units >= 8 else 1, upc=2 if length > 1 else 1)
        if length == 1 and window:
            # CUDA warp-specialized decode kernel, sliding layers at larger batch
            return dict(cunarrow=True, s=max(2, 128 // units), nst=4, mr=2 if units >= 32 else 1)
        if length == 1 and not window:
            # CUDA warp-specialized decode kernel, full layers of one or two requests: ~one CTA per SM (two per SM was
            # faster in local H200 runs but ~1 us slower in the official checks), a single-round merge of all slices
            s = max(1, 132 // units)
            return dict(cunarrow=True, s=s, nst=4, mr=1, msb=triton.next_power_of_2(s), mwarps=8, ilv=1, amerge=1)
        if window:
            s, stages = (32, 3) if units <= 8 else ((16, 3) if units <= 16 else (4, 5))
            # A separate CTA per unit for the block's new tokens, when that adds no CTA to any SM.
            sepnew = triton.cdiv(units * (s + 1), 132) == triton.cdiv(units * s, 132)
            # one load round when every slice fits one 64-token tile
            oneshot = triton.cdiv(window, s) <= 64
            return dict(static=True, narrow=True, s=s, bn=64, oneshot=oneshot, newfirst=True, sepnew=sepnew,
                        warps=4, stages=stages, fused=False, mr=1, ex2h=False, pdl=True)
        # full verify, small batch: the balanced FP8 kernel (wide_bal) over 132 CTAs with a one-pass merge (from the
        # Codex agent's measurements; H200 verify1 full 16.4 -> 15.8 us, flush 21.8 -> 21.0); short contexts keep the
        # CUDA warp-specialized kernel (~one CTA per SM)
        # (a single unit only from >= 3 128-token pairs per SM on: below that most CTAs' second team idles and the
        # in-kernel barrier + merge tail costs more than wide_bal's PDL merge; H200 verify1 full: 20K-40K +3..7%,
        # 50K +1%, 60K -5%, 80K -7%, 100K -7%)
        if attend_max >= 4096 and length == 8 and batch * nhp <= WS4_UNITS and (batch * nhp > 1 or attend_max >= 3 * 128 * 132):
            return dict(cuws4=True)
        if attend_max >= 4096 and batch * nhp <= 2:
            return dict(cuwv=True, p=132, nst=4, mr=1, sb=256, mwarps=4, neww=NEWW_DEFAULT)
        s = max(1, 132 // (batch * nhp))
        return dict(cuwide2=True, s=s, nst=8, ncw=4, mr=1, msb=triton.next_power_of_2(s), mwarps=8)
    if window:
        # CUDA warp-specialized kernel, units (request, KV pair) split into <= 128 CTAs (a power of two: slices of
        # whole 64-token tiles for power-of-two windows)
        # (merge: 16 rows per program for up to 16 units - H200)
        return dict(cuwide2=True, s=max(2, 1 << ((128 // (batch * nhp)).bit_length() - 1)), nst=4,
                    mr=16 if batch * nhp <= 16 else 8, hoist=1)
    # full verify: all units' tokens split evenly over two CTAs per SM. 8-token blocks with up to 256 KV pairs:
    # wide_c2 (128 score columns per softmax, consumer-issued gathers; built for 64-row tiles = 8 tokens x 8 heads);
    # otherwise wide_bal (producer warpgroup)
    if length == 8 and batch * nhp <= WS4_UNITS and attend_max >= 4096 and (batch * nhp > 1 or attend_max >= 3 * 128 * 132):
        # one CTA per SM of four consumer warpgroups, static per-unit split, in-kernel merge
        return dict(cuws4=True)
    if length == 8 and batch * nhp <= 256:
        return dict(cuwc=True, p=264, nst=5, mr=8 if batch * nhp >= 32 else 4, neww=NEWW_DEFAULT)
    return dict(cuwv=True, p=264, nst=4, mr=8 if batch * nhp >= 32 else 4, neww=NEWW_DEFAULT)


def kernel_fn(data: Inputs) -> torch.Tensor:
    cfg = data["config"]
    batch, length = cfg["batch"], cfg["q_len"]
    hq, hkv, d, page = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"], cfg["page_size"]
    window = cfg["window"]
    qkv = data["qkv"]
    device = qkv.device
    pt = data["page_table"]
    max_ctx = pt.shape[1] * page
    attend_max = max(1, min(max_ctx, window - 1) if window else max_ctx)
    pl = _plan(batch, length, hkv, attend_max, window)
    p = pl.get("p", 0)
    out = torch.empty((batch, length, hq * d), dtype=torch.bfloat16, device=device)
    theta = cfg["rope_theta"]
    invf = _inv_freq(theta if theta else 10000.0, d, device)
    if (pl.get("cunarrow") or pl.get("cunb")) and not (length == 1 and hq // hkv == 8 and d == 64 and hkv % 2 == 0):
        # the CUDA decode kernel is written for single-token steps of 8 query heads per KV head of 64 dims
        pl = dict(static=True, narrow=True, s=16, bn=64, oneshot=False, newfirst=True, sepnew=False, warps=4,
                  stages=5, fused=False, mr=1, ex2h=False, pdl=True)
    if (pl.get("cuwide2") or pl.get("cuwv") or pl.get("cuwc") or pl.get("cuws4")) and not (length == 8 and hq // hkv == 8 and d == 64 and hkv % 2 == 0):
        # the CUDA kernel is written for 8-token blocks of 8 query heads per KV head of 64 dims
        pl = dict(narrow=False, p=264, bn=64, fused=False, warps=4, stages=5 if not window else 3, qfp8=True,
                  ex2h=True, pdl=True, mr=4, il=True)
        p = 264
    if pl.get("cuws4"):
        return _cuws4(data, cfg, out, invf, pl.get("xdefs"))
    if (pl.get("cuwc") and P64_ON and WCT_ON and page % 64 == 0 and not window and batch * hkv // 2 > WCT_MIN_UNITS
            and _wct_pairs_bound(batch, hkv, pt.shape[1] * page, pl["p"], _wct_neww(pt.shape[1] * page)) <= WCT_NPMAX):
        return _cuwct(data, cfg, out, invf, pl["p"], pl.get("nst", 5), pl.get("mr", 4), pl.get("mwarps", 4),
                      _wct_neww(pt.shape[1] * page))
    if pl.get("cuwc") and P64_ON and page % 64 == 0 and not window:
        return _cuwcp(data, cfg, out, invf, pl["p"], pl.get("nst", 5), pl.get("mr", 4), pl.get("mwarps", 4),
                      pl.get("neww", 1))
    if pl.get("cuwc") and WCF_ON and batch * hkv // 2 > WCF_MIN_UNITS:
        return _cuwcf(data, cfg, out, invf, pl["p"], pl.get("nst", 5), pl.get("mr", 4), pl.get("mwarps", 4),
                      pl.get("neww", 1))
    if pl.get("cuwc"):
        return _cuwc(data, cfg, out, invf, pl["p"], pl.get("nst", 5), pl.get("mr", 4), pl.get("mwarps", 4),
                     pl.get("neww", 1))
    if pl.get("cuwv"):
        return _cuwv(data, cfg, out, invf, pl["p"], pl.get("nst", 4), pl.get("mr", 4), pl.get("mwarps", 4),
                     pl.get("neww", 1), pl.get("sb", 0))
    if pl.get("cuwide2"):
        return _cuwide2(data, cfg, out, invf, pl["s"], pl.get("nst", 4), pl.get("mr", 4), pl.get("msb", 0),
                        pl.get("mwarps", 4), pl.get("ncw", 2), pl.get("hoist", 0))
    if pl.get("cunb"):
        return _cunarrow_bal(data, cfg, out, invf, pl["p"], pl.get("nst", 4), pl.get("mr", 1), pl.get("minb", 2),
                             pl.get("mwarps", 4), pl.get("neww", 1))
    if pl.get("cuos") and not (hq // hkv == 8 and d == 64 and hkv % 2 == 0 and window
                               and triton.cdiv(window, pl["s"]) <= 64):
        # the one-shot CUDA kernel takes 8 query heads per KV head of 64 dims, slices of at most 64 tokens
        pl = dict(static=True, narrow=True, s=32, bn=64, oneshot=triton.cdiv(window, 32) <= 64, newfirst=True,
                  sepnew=True, warps=4, stages=3, fused=False, mr=1, ex2h=False, pdl=True)
    if pl.get("cuos"):
        return _cunarrow_os(data, cfg, out, invf, pl["s"], pl.get("mr", 1), pl.get("msb", 0), pl.get("mwarps", 4),
                            pl.get("upc", 1) if length % pl.get("upc", 1) == 0 else 1,
                            pl.get("amerge", AMERGE_OS if pl.get("upc", 1) == 1 or length % pl.get("upc", 1) else 0))
    if pl.get("cunarrow"):
        return _cunarrow(data, cfg, out, invf, pl["s"], pl.get("nst", 4), pl.get("mr", 1), pl.get("minb", 2),
                         1 if pl.get("sepnew") else 0, pl.get("msb", 0), pl.get("mwarps", 4), pl.get("ilv", 0),
                         pl.get("amerge", AMERGE_WS))
    if pl.get("static"):
        nunits = batch * length * hkv // 2
        m = 2 * hq // hkv
        sl = pl["s"]
        sep = 1 if pl.get("sepnew") else 0
        p = nunits * (sl + sep)
        po, plse, cnt = _workspace(p, m, d, nunits, device)
        mr = pl["mr"]
        pdl = pl["pdl"] and not pl["fused"]
        _static_kernel[(p,)](
            qkv, data["seq_lens"], data["cache_loc"], pt, data["k_cache"], data["v_cache"],
            data["k_scale"], data["v_scale"], invf, po, plse, cnt, out,
            pt.stride(0), cfg["qk_scale_factor"] * cfg["sm_scale"] * LOG2E,
            L=length, HQ=hq, HKV=hkv, D=d, PAGE=page, WINDOW=window, HAS_ROPE=bool(theta),
            S=sl, BN=pl["bn"], ONESHOT=pl.get("oneshot", False), NB_NEW=max(16, triton.next_power_of_2(length)),
            NEWFIRST=pl.get("newfirst", False), SEPNEW=sep, FUSE_MERGE=pl["fused"],
            SB=pl.get("fsb", max(1, min(16, 8192 // (m * d)))), EX2H=pl["ex2h"], PDL=pdl,
            num_warps=pl["warps"], num_stages=pl["stages"])
        if not pl["fused"]:
            _merge_static_kernel[(nunits, m // mr)](
                po, plse, qkv, data["seq_lens"], out,
                L=length, HQ=hq, HKV=hkv, D=d, WINDOW=window, S=sl, SEPNEW=sep, MR=mr,
                SB=pl.get("msb", min(triton.next_power_of_2(sl + sep), max(1, 8192 // (mr * d)))), PDL=pdl,
                num_warps=pl.get("mwarps", 4), launch_pdl=pdl)
        return out
    nunits = batch * hkv // 2
    m = (hq // hkv) * length
    po, plse, cnt = _workspace(nunits + p, 2 * m, d, nunits, device)
    mr = pl.get("mr", min(2 * m, 32))
    sb = max(1, min(64, 8192 // (mr * d)))
    ub = triton.next_power_of_2(nunits)
    pdl = pl["pdl"] and not pl["fused"]
    extra = {"maxnreg": pl["maxnreg"]} if pl.get("maxnreg") else {}
    _wide_kernel[(p,)](
        qkv, data["seq_lens"], data["cache_loc"], pt, data["k_cache"], data["v_cache"],
        data["k_scale"], data["v_scale"], invf, po, plse, cnt, out,
        pt.stride(0), cfg["qk_scale_factor"] * cfg["sm_scale"] * LOG2E,
        L=length, HQ=hq, HKV=hkv, D=d, PAGE=page, WINDOW=window, HAS_ROPE=bool(theta),
        U=nunits, UB=ub, P=p, BN=pl["bn"], NB_NEW=max(16, triton.next_power_of_2(length)),
        FUSE_MERGE=pl["fused"], SB=sb, MR=mr, QFP8=pl["qfp8"], EX2H=pl["ex2h"], PDL=pdl, IL=pl.get("il", False),
        num_warps=pl["warps"], num_stages=pl["stages"], **extra)
    if not pl["fused"]:
        _merge_wide_kernel[(nunits, 2 * m // mr)](
            po, plse, qkv, data["seq_lens"], out,
            L=length, HQ=hq, HKV=hkv, D=d, WINDOW=window, U=nunits, UB=ub, P=p, MR=mr, SB=sb, PDL=pdl,
            num_warps=4, launch_pdl=pdl)
    return out


# One-shot grouped-query verify kernel for small-batch sliding windows.
CUDA_WOS_SRC = r'''

// Wide verify attention: one CTA = (request b, KV-head pair hp) x one slice of its cached range.
// Two warpgroups: warpgroup w handles KV head 2*hp + w with its 64 query rows (8 block tokens x 8 q heads),
// row r = token (r / 8), q head (r % 8). QK^T on FP8 wgmma (queries in registers), P V on FP16 wgmma with
// P in registers and V converted to a swizzled FP16 tile in shared memory.
#define INFINITY __int_as_float(0x7f800000)
typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;

#ifndef NST
#define NST 4            // cp.async stages
#endif
#define BN 64            // tokens per tile
#define NPW 4            // producer warps
#ifndef NCW
#define NCW 2            // consumer warpgroups: 2 (one per KV head) or 4 (two per head, alternate tiles)
#endif
#define VDB 1            // converted-V buffers per warpgroup
#ifndef HOIST
#define HOIST 0          // consumers issue the query / new-token loads before waiting on seq_lens
#endif
#ifndef CREG
#define CREG 104         // consumer registers after setmaxnreg (NPW == 4)
#endif
#ifndef PREG
#define PREG 32
#endif
#define D 64

struct Params {
    const u16* qkv;          // bf16 [B, L, QKVW]
    const int* seq_lens;     // [B]
    const long long* cache_loc;  // [B*L]
    const int* page_table;   // [B, pt_stride]
    unsigned char* k_cache;  // fp8 rows of HKV*64
    unsigned char* v_cache;
    const float* k_scale;
    const float* v_scale;
    const float* inv_freq;   // [32]
    float* po;               // [slots, 2*M, 64]
    float* plse;             // [slots, 2*M]
    int pt_stride;
    float qscale;            // qk_scale * sm_scale * log2(e)
    int L, HQ, HKV, page, window, has_rope, S;
};

__device__ __forceinline__ u32 smem_u32(const void* p) {
    return (u32)__cvta_generic_to_shared(p);
}
__device__ __forceinline__ void cp_async16(u32 dst, const void* src, bool pred) {
    int sz = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(sz));
}
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N)); }
__device__ __forceinline__ void wg_bar(int id) { asm volatile("bar.sync %0, 128;\n" :: "r"(id)); }
// ping-pong of the two warpgroups of a tile parity over the tensor core (as in wide_bal): warpgroup (head w,
// parity p) runs its GEMM phase between bar.sync 8 + 2p + w and bar.arrive 8 + 2p + (1 - w)
#ifndef WPP
#define WPP (NCW == 2)
#endif
__device__ __forceinline__ void wpp_sync(int par, int wg) { if (WPP) asm volatile("bar.sync %0, 256;\n" :: "r"(8 + 2 * par + wg) : "memory"); }
__device__ __forceinline__ void wpp_arrive(int par, int wg) { if (WPP) asm volatile("bar.arrive %0, 256;\n" :: "r"(9 + 2 * par - wg) : "memory"); }

__device__ __forceinline__ float bf16_to_f(u16 x) { return __uint_as_float(((u32)x) << 16); }
__device__ __forceinline__ u16 f2e4m3x2(float lo, float hi) {
    u16 r; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(r) : "f"(hi), "f"(lo)); return r;
}
__device__ __forceinline__ u32 e4m3x2_to_f16x2(u16 x) {
    u32 r; asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(r) : "h"(x)); return r;
}
__device__ __forceinline__ void e4m3x4_to_f16x4(u32 w, u32& lo, u32& hi) {
    asm("{\n.reg .b16 l, h;\nmov.b32 {l, h}, %2;\ncvt.rn.f16x2.e4m3x2 %0, l;\ncvt.rn.f16x2.e4m3x2 %1, h;\n}\n"
        : "=r"(lo), "=r"(hi) : "r"(w));
}
__device__ __forceinline__ u32 hadd2(u32 a, u32 b) { u32 r; asm("add.rn.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(b)); return r; }
__device__ __forceinline__ float h2f_lo(u32 x) {
    float r; asm("{\n.reg .b16 l, h;\nmov.b32 {l, h}, %1;\ncvt.f32.f16 %0, l;\n}\n" : "=f"(r) : "r"(x)); return r;
}
__device__ __forceinline__ float h2f_hi(u32 x) {
    float r; asm("{\n.reg .b16 l, h;\nmov.b32 {l, h}, %1;\ncvt.f32.f16 %0, h;\n}\n" : "=f"(r) : "r"(x)); return r;
}
__device__ __forceinline__ u32 f2_to_f16x2(float lo, float hi) {
    u32 r; asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo)); return r;
}
__device__ __forceinline__ float ex2(float x) { float r; asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x)); return r; }
__device__ __forceinline__ float fast_cos(float x) { float r; asm("cos.approx.f32 %0, %1;\n" : "=f"(r) : "f"(x)); return r; }
__device__ __forceinline__ float fast_sin(float x) { float r; asm("sin.approx.f32 %0, %1;\n" : "=f"(r) : "f"(x)); return r; }
__device__ __forceinline__ void cos_sin(float ang, float& c, float& s) {
    float k = rintf(ang * 0.15915494309189535f);
    float r = fmaf(k, -6.28125f, ang);
    r = fmaf(k, -0.0019353071693331003f, r);
    r = fmaf(k, -1.0253131677018246e-11f, r);
    c = fast_cos(r); s = fast_sin(r);
}

// wgmma descriptors
__device__ __forceinline__ u64 desc_encode(u32 x) { return (u64)((x & 0x3FFFF) >> 4); }
// MN-major 128B swizzle: rows of 128 B, 8-row atoms of 1024 B (SBO), LBO unused for a single atom.
__device__ __forceinline__ u64 make_desc_sw128(u32 addr) {
    return desc_encode(addr) | (desc_encode(16) << 16) | (desc_encode(1024) << 32) | (1ull << 62);
}

__device__ __forceinline__ void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void wgmma_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory"); }

// S[64 x 64] (+)= A[64 x 32] (e4m3, registers) * B[64 tokens x 32] (e4m3, smem K-major)
__device__ __forceinline__ void wgmma_qk(float (&d)[16], const u32 (&a)[4], u64 desc, int scale_d) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\nwgmma.mma_async.sync.aligned.m64n32k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16,%17,%18,%19}, %20, p, 1, 1;\n}\n"
  : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
"+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
"+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]),
"+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
  : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(desc),"r"(scale_d));
}
// S16[64 x 16] = A[64 x 32] (e4m3, registers) * B[16 tokens x 32]
__device__ __forceinline__ void wgmma_qk16(float (&d)[8], const u32 (&a)[4], u64 desc, int scale_d) {
    asm volatile(
    "{\n.reg .pred p;\nsetp.ne.b32 p, %13, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 "
    "{%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, p, 1, 1;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
}
// O[64 x 64] += P[64 x 16] (f16, registers) * V[16 tokens x 64] (f16, smem MN-major SW128)
__device__ __forceinline__ void wgmma_pv(float (&d)[32], const u32 (&a)[4], u64 desc) {
    asm volatile(
    "{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
    "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
    "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
    "{%32, %33, %34, %35}, %36, p, 1, 1, 1;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
      "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
      "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
      "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}

// K tiles: K-major with the 64-byte swizzle (each token's 64 B contiguous, 16-byte chunks permuted by
// (row / 2) % 4), 4 KB per head; head 1's rows are token-pair swapped (row = tok ^ 1) so that a producer
// instruction's 8-lane phase (one token, 8 chunks over both heads) hits distinct banks. Columns of head 1's
// scores are then tokens col ^ 1, and its converted V rows are swapped the same way. V raw rows: [tok][64] per
// head, heads VH apart (64 B apart mod 128).
#define KH 4096
#define VH (BN * 64 + 64)
// Shared memory per warpgroup: converted V, double-buffered; before the loop buffer 1 holds the new tokens'
// values (f16 swizzled, 16 rows) and keys (K-major core layout, 16 rows).
struct WGSmem {
    alignas(1024) u16 v16[VDB][BN * 64]; // f16 [tok][64] in 128B-swizzle layout
};

__device__ __forceinline__ u32 ksw_off(int r, int chunk) { return r * 64 + ((chunk ^ ((r >> 1) & 3)) << 4); }
// K-major 64B swizzle: 8-row groups of 512 B (SBO); LBO unused
__device__ __forceinline__ u64 make_desc_sw64(u32 addr) {
    return desc_encode(addr) | (desc_encode(16) << 16) | (desc_encode(512) << 32) | (2ull << 62);
}
__device__ __forceinline__ u32 v16_off(int tok, int chunk) { return tok * 128 + ((chunk ^ (tok & 7)) << 4); }

// One warpgroup's online softmax state for its 64 rows: each thread owns rows (warp*16 + lane/4) and +8.
struct Soft { float m[2]; float l[2]; };


__device__ __forceinline__ void softmax_tile(float (&s)[16], Soft& st, float (&o)[32], float f, u32 (&pa)[2][4]) {
  float mx0=-INFINITY,mx1=-INFINITY;
#pragma unroll
  for(int j=0;j<4;++j) {
    mx0=fmaxf(mx0,fmaxf(s[j*4],s[j*4+1]));
    mx1=fmaxf(mx1,fmaxf(s[j*4+2],s[j*4+3]));
  }
  mx0=fmaxf(mx0,__shfl_xor_sync(0xffffffff,mx0,1)); mx0=fmaxf(mx0,__shfl_xor_sync(0xffffffff,mx0,2));
  mx1=fmaxf(mx1,__shfl_xor_sync(0xffffffff,mx1,1)); mx1=fmaxf(mx1,__shfl_xor_sync(0xffffffff,mx1,2));
  st.m[0]=mx0*f;st.m[1]=mx1*f;
  const float m0=mx0==-INFINITY?0:mx0*f, m1=mx1==-INFINITY?0:mx1*f;
#pragma unroll
  for(int j=0;j<4;++j) {
    const float a=ex2(fmaf(s[j*4],f,-m0)),b=ex2(fmaf(s[j*4+1],f,-m0));
    const float c=ex2(fmaf(s[j*4+2],f,-m1)),d=ex2(fmaf(s[j*4+3],f,-m1));
    pa[j>>1][(j&1)*2]=f2_to_f16x2(a,b); pa[j>>1][(j&1)*2+1]=f2_to_f16x2(c,d);
  }
  const u32 h0=hadd2(hadd2(pa[0][0],pa[0][2]),hadd2(pa[1][0],pa[1][2]));
  const u32 h1=hadd2(hadd2(pa[0][1],pa[0][3]),hadd2(pa[1][1],pa[1][3]));
  st.l[0]=h2f_lo(h0)+h2f_hi(h0); st.l[1]=h2f_lo(h1)+h2f_hi(h1);
}
extern "C" __global__ void __launch_bounds__(128) wide_os(Params P) {
    __shared__ __align__(1024) unsigned char kn[2048];
    __shared__ __align__(128) unsigned char vt[2048];
    __shared__ __align__(1024) unsigned char vn16[4096];
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    const int t=threadIdx.x, tid=t, warp=t>>5, lane=t&31;
    const int c=blockIdx.x/2, wg=blockIdx.x%2;
    const int u=c/(P.S+1), sl=c%(P.S+1);
    const int hp=u%(P.HKV/2), b=u/(P.HKV/2), kvh=2*hp+wg;
    const int L=P.L, G=8, QKVW=(2*P.HQ+2*P.HKV)*64;
    const int seq=P.seq_lens[b];
    const int r0_ = warp*16 + lane/4, cq_=(lane&3)*4;
    uint2 q_raw[2][2][2];
#pragma unroll
    for(int rr=0;rr<2;++rr) {
      const int r=r0_+8*rr;
      const u16* src=P.qkv+(size_t)(b*L+r/G)*QKVW+(kvh*G+r%G)*D;
#pragma unroll
      for(int ksx=0;ksx<2;++ksx)
#pragma unroll
        for(int h=0;h<2;++h) q_raw[rr][ksx][h]=*reinterpret_cast<const uint2*>(src+ksx*32+h*16+cq_);
    }
    const int lo=P.window>0?max(seq-P.window+1,0):0;
    const int per=max((seq-lo+P.S-1)/P.S,1);
    const int start=lo+max(sl-1,0)*per, end=min(start+per,seq);
    if(sl>0 && start>=end) return;
    const float ks=*P.k_scale, vs=*P.v_scale, f=ks*P.qscale;
    if(sl>0) {
#pragma unroll
      for(int ii=0;ii<1;++ii) {
        const int row=t/4+32*ii, ch=t%4, tok=start+row;
        const int pg=tok<end?P.page_table[b*P.pt_stride+tok/P.page]:0;
        const size_t off=((size_t)pg*P.page+tok%P.page)*P.HKV*D+kvh*D+ch*16;
        cp_async16(smem_u32(kn)+ksw_off(row,ch), P.k_cache+off, tok<end);
        cp_async16(smem_u32(vt)+row*64+ch*16, P.v_cache+off, tok<end);
      }
      asm volatile("cp.async.commit_group;");
    }
    // ---- queries: this thread's rows r0 = warp*16 + lane/4, r1 = r0 + 8; k columns per A fragment.
    // m16n8k32 A layout (8-bit): a0: row r0, k = 4*(lane%4)+0..3; a1: row r1; a2: row r0, k+16; a3: row r1, k+16.
    const int r0 = warp * 16 + (lane >> 2), r1 = r0 + 8;
    const int cq = (lane & 3) * 4;
    u32 qa[2][4];   // two k32 steps
    {
        float qv[2][16];   // [row][k32 step*8 + half*4 + e]
#pragma unroll
        for (int rr = 0; rr < 2; ++rr) {
            int r = rr ? r1 : r0;
            int j = r / G, g = r % G;
            const u16* src = P.qkv + (size_t)(b * L + j) * QKVW + (size_t)(kvh * G + g) * D;
#pragma unroll
            for (int ksx = 0; ksx < 2; ++ksx)
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    uint2 raw = q_raw[rr][ksx][h];
                    qv[rr][ksx * 8 + h * 4 + 0] = bf16_to_f(raw.x & 0xffff);
                    qv[rr][ksx * 8 + h * 4 + 1] = bf16_to_f(raw.x >> 16);
                    qv[rr][ksx * 8 + h * 4 + 2] = bf16_to_f(raw.y & 0xffff);
                    qv[rr][ksx * 8 + h * 4 + 3] = bf16_to_f(raw.y >> 16);
                }
        }
#pragma unroll
        for (int rr = 0; rr < 2; ++rr) {
            float ss = 0.f;
#pragma unroll
            for (int e = 0; e < 16; ++e) ss += qv[rr][e] * qv[rr][e];
            ss += __shfl_xor_sync(0xffffffff, ss, 1);
            ss += __shfl_xor_sync(0xffffffff, ss, 2);
            float rs = rsqrtf(ss / D + 1e-5f);
            int r = rr ? r1 : r0;
            float pos = (float)(seq + r / G);
#pragma unroll
            for (int ksx = 0; ksx < 2; ++ksx)
#pragma unroll
                for (int h = 0; h < 2; ++h)
#pragma unroll
                    for (int e = 0; e < 4; e += 2) {
                        float x0 = qv[rr][ksx * 8 + h * 4 + e] * rs, x1 = qv[rr][ksx * 8 + h * 4 + e + 1] * rs;
                        if (P.has_rope) {
                            int dim = ksx * 32 + h * 16 + cq + e;
                            float cs, sn; cos_sin(pos * P.inv_freq[dim >> 1], cs, sn);
                            float y0 = x0 * cs - x1 * sn, y1 = x0 * sn + x1 * cs;
                            x0 = y0; x1 = y1;
                        }
                        qv[rr][ksx * 8 + h * 4 + e] = x0; qv[rr][ksx * 8 + h * 4 + e + 1] = x1;
                    }
        }
#pragma unroll
        for (int ksx = 0; ksx < 2; ++ksx) {
#pragma unroll
            for (int h = 0; h < 2; ++h)
#pragma unroll
                for (int rr = 0; rr < 2; ++rr) {
                    float* v = &qv[rr][ksx * 8 + h * 4];
                    u32 lo16 = f2e4m3x2(v[0], v[1]), hi16 = f2e4m3x2(v[2], v[3]);
                    qa[ksx][h * 2 + rr] = lo16 | (hi16 << 16);
                }
        }
    }

    if(sl==0) {
        // thread t < 64: token i = t / 8, 8 dims each (dims (t%8)*8 .. +7)
        if (t < 8 * L) {
            int i = t >> 3, d0 = (t & 7) * 8;
            const u16* src = P.qkv + (size_t)(b * L + i) * QKVW + (size_t)(P.HQ + kvh) * D;
            float kx[8], vx[8];
            uint4 kr = *reinterpret_cast<const uint4*>(src + d0);
            uint4 vr = *reinterpret_cast<const uint4*>(src + P.HKV * D + d0);
            u32 kw[4] = {kr.x, kr.y, kr.z, kr.w}, vw[4] = {vr.x, vr.y, vr.z, vr.w};
            float ss = 0.f;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                kx[2 * e] = bf16_to_f(kw[e] & 0xffff); kx[2 * e + 1] = bf16_to_f(kw[e] >> 16);
                vx[2 * e] = bf16_to_f(vw[e] & 0xffff); vx[2 * e + 1] = bf16_to_f(vw[e] >> 16);
                ss += kx[2 * e] * kx[2 * e] + kx[2 * e + 1] * kx[2 * e + 1];
            }
            ss += __shfl_xor_sync(0xffffffff, ss, 1);
            ss += __shfl_xor_sync(0xffffffff, ss, 2);
            ss += __shfl_xor_sync(0xffffffff, ss, 4);
            float rs = rsqrtf(ss / D + 1e-5f);
            float pos = (float)(seq + i);
#pragma unroll
            for (int e = 0; e < 8; e += 2) {
                float x0 = kx[e] * rs, x1 = kx[e + 1] * rs;
                if (P.has_rope) {
                    float cs, sn; cos_sin(pos * P.inv_freq[(d0 + e) >> 1], cs, sn);
                    float y0 = x0 * cs - x1 * sn, y1 = x0 * sn + x1 * cs; x0 = y0; x1 = y1;
                }
                kx[e] = x0 / ks; kx[e + 1] = x1 / ks;
            }
            u32 k8[2], v8[2];
            k8[0] = (u32)f2e4m3x2(kx[0], kx[1]) | ((u32)f2e4m3x2(kx[2], kx[3]) << 16);
            k8[1] = (u32)f2e4m3x2(kx[4], kx[5]) | ((u32)f2e4m3x2(kx[6], kx[7]) << 16);
            v8[0] = (u32)f2e4m3x2(vx[0] / vs, vx[1] / vs) | ((u32)f2e4m3x2(vx[2] / vs, vx[3] / vs) << 16);
            v8[1] = (u32)f2e4m3x2(vx[4] / vs, vx[5] / vs) | ((u32)f2e4m3x2(vx[6] / vs, vx[7] / vs) << 16);
            long long row = P.cache_loc[b * L + i];
            *reinterpret_cast<uint2*>(P.k_cache + row * (P.HKV * D) + kvh * D + d0) = make_uint2(k8[0], k8[1]);
            *reinterpret_cast<uint2*>(P.v_cache + row * (P.HKV * D) + kvh * D + d0) = make_uint2(v8[0], v8[1]);
            // smem copies: keys in K-major core layout (chunk = d0/16, half = (d0%16)/8), values as f16 swizzled
            *reinterpret_cast<uint2*>(kn + ksw_off(i, d0 >> 4) + (d0 & 8)) = make_uint2(k8[0], k8[1]);
            *reinterpret_cast<uint2*>(vt + i * 64 + d0) = make_uint2(v8[0], v8[1]);
        }
        // zero rows L..15 of kn / vn16
        for (int idx = t; idx < (32 - L) * 8; idx += 128) {
            int i = L + idx / 8, d0 = (idx % 8) * 8;
            *reinterpret_cast<uint2*>(kn + ksw_off(i, d0 >> 4) + (d0 & 8)) = make_uint2(0, 0);
            *reinterpret_cast<uint2*>(vt + i * 64 + d0) = make_uint2(0, 0);
        }

    }
    cp_wait<0>();
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncthreads();
    float scores[16];
    wgmma_fence();
    wgmma_qk(scores,qa[0],make_desc_sw64(smem_u32(kn)),0);
    wgmma_qk(scores,qa[1],make_desc_sw64(smem_u32(kn)+32),1);
    wgmma_commit();
#pragma unroll
    for(int ii=0;ii<1;++ii) {
      const int row=t/4+32*ii, ch=t%4;
      const uint4 raw=*reinterpret_cast<const uint4*>(vt+row*64+ch*16);
      uint4 a,b;
      e4m3x4_to_f16x4(raw.x,a.x,a.y); e4m3x4_to_f16x4(raw.y,a.z,a.w);
      e4m3x4_to_f16x4(raw.z,b.x,b.y); e4m3x4_to_f16x4(raw.w,b.z,b.w);
      *reinterpret_cast<uint4*>(vn16+v16_off(row,ch*2))=a;
      *reinterpret_cast<uint4*>(vn16+v16_off(row,ch*2+1))=b;
    }
    wgmma_wait<0>();
    const int cc=(lane&3)*2;
#pragma unroll
    for(int q=0;q<4;++q)
#pragma unroll
      for(int e=0;e<2;++e) {
        const int col=8*q+cc+e, tok=start+col;
        const bool v0=sl==0 ? col<=r0/G : (tok<end && (P.window==0 || tok>=seq+r0/G-P.window+1));
        const bool v1=sl==0 ? col<=r1/G : (tok<end && (P.window==0 || tok>=seq+r1/G-P.window+1));
        if(!v0) scores[q*4+e]=-INFINITY;
        if(!v1) scores[q*4+2+e]=-INFINITY;
      }
    float o[32]={0}; Soft st; st.m[0]=st.m[1]=-INFINITY; st.l[0]=st.l[1]=0.f;
    u32 pa[2][4]; softmax_tile(scores,st,o,f,pa);
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncthreads();
    wgmma_fence();
#pragma unroll
    for(int kk=0;kk<2;++kk) wgmma_pv(o,pa[kk],make_desc_sw128(smem_u32(vn16)+kk*2048));
    wgmma_commit(); wgmma_wait<0>();
    // ---- partial: normalized output and LSE (log2) for rows r0, r1 of this KV head
    const int M = 8 * L;  // rows per KV head (64)
    float l0 = st.l[0] + __shfl_xor_sync(0xffffffff, st.l[0], 1);
    l0 += __shfl_xor_sync(0xffffffff, l0, 2);
    float l1 = st.l[1] + __shfl_xor_sync(0xffffffff, st.l[1], 1);
    l1 += __shfl_xor_sync(0xffffffff, l1, 2);
    float inv0 = (l0 > 0.f) ? vs / l0 : 0.f, inv1 = (l1 > 0.f) ? vs / l1 : 0.f;
    float* po0 = P.po + ((size_t)(((b * L + r0/8) * (P.HKV/2) + hp) * (P.S+1) + sl) * 16 + wg*8 + r0%8) * D;
    float* po1 = P.po + ((size_t)(((b * L + r1/8) * (P.HKV/2) + hp) * (P.S+1) + sl) * 16 + wg*8 + r1%8) * D;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        *reinterpret_cast<float2*>(po0 + 8 * j + cc) = make_float2(o[j * 4 + 0] * inv0, o[j * 4 + 1] * inv0);
        *reinterpret_cast<float2*>(po1 + 8 * j + cc) = make_float2(o[j * 4 + 2] * inv1, o[j * 4 + 3] * inv1);
    }
    if ((lane & 3) == 0) {
        P.plse[(size_t)(((b * L + r0/8) * (P.HKV/2) + hp) * (P.S+1) + sl) * 16 + wg*8 + r0%8] = st.m[0] + log2f(l0 > 0.f ? l0 : 1.f);
        P.plse[(size_t)(((b * L + r1/8) * (P.HKV/2) + hp) * (P.S+1) + sl) * 16 + wg*8 + r1%8] = st.m[1] + log2f(l1 > 0.f ? l1 : 1.f);
    }
}

'''
_WOS_ORIG = kernel_fn
WOS_S=64
WOS_MR=1
def kernel_fn(data):
    cfg=data['config']
    if not (cfg['batch']<=2 and cfg['q_len']==8 and cfg['num_q_heads']//cfg['num_kv_heads']==8 and cfg['head_dim']==64 and cfg['window']==2048):
        return _WOS_ORIG(data)
    batch,L,hq,hkv=cfg['batch'],cfg['q_len'],cfg['num_q_heads'],cfg['num_kv_heads']
    qkv=data['qkv']; device=qkv.device; S=WOS_S; nu=batch*hkv//2
    out=torch.empty((batch,L,hq*64),dtype=torch.bfloat16,device=device)
    invf=_inv_freq(cfg['rope_theta'],64,device)
    po,plse,_=_workspace(nu*(S+1),128,64,nu,device)
    spec=_struct_spec(cfg)+(('S',S),('pt_stride',data['page_table'].stride(0)))
    fn=_cu_function(CUDA_WOS_SRC,'wide_os',(),spec)
    pr=_WideParams(qkv.data_ptr(),data['seq_lens'].data_ptr(),data['cache_loc'].data_ptr(),data['page_table'].data_ptr(),data['k_cache'].data_ptr(),data['v_cache'].data_ptr(),data['k_scale'].data_ptr(),data['v_scale'].data_ptr(),invf.data_ptr(),po.data_ptr(),plse.data_ptr(),data['page_table'].stride(0),cfg['qk_scale_factor']*cfg['sm_scale']*LOG2E,L,hq,hkv,cfg['page_size'],cfg['window'],1,S)
    _launch(fn,nu*(S+1)*2,128,0,pr,torch.cuda.current_stream().cuda_stream)
    _merge_static_kernel[(nu*L,16//WOS_MR)](po,plse,qkv,data['seq_lens'],out,
        L=L,HQ=hq,HKV=hkv,D=64,WINDOW=cfg['window'],S=S,SEPNEW=1,MR=WOS_MR,
        SB=triton.next_power_of_2(S+1),PDL=True,UPC=L,num_warps=4,launch_pdl=True)
    return out

CUDA_VS3_SRC = r'''
#include <cooperative_groups.h>

// Verify sliding attention, with invocation-private partials and a cooperative grid barrier.
// One CTA handles a (request, KV-head pair, KV slice). Four consumer warpgroups split
// the two heads and tile parity; a producer warpgroup gathers the slice into shared memory.
// Each partial contains unnormalized FP32 O, maximum, and denominator. The two parity
// states merge locally, then every thread joins cooperative_groups::this_grid().sync().
// Row owners combine the published partials, round attention to BF16, RMS-normalize,
// gate, and store BF16. Owned partial rows stay in shared memory. All scratch is private
// to this invocation; no flags, counters, or values survive for reuse in later calls.
// A cooperative launch and a one-CTA-per-SM grid bound guarantee barrier progress.
#define INFINITY __int_as_float(0x7f800000)
typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;
#define BN 64
#define NCW 2
#define VDB 1
#define FP8PV 1
#define NACC 36
#ifndef RTH_X10
#define RTH_X10 0        // RING softmax: running-max update threshold x 10 (log2 units); needs PSH + RTH <= 8.8
#endif
#if RTH_X10 > 0
#define PSH 7.f
#else
#define PSH 8.f
#endif
#define WPP 0
#define D 64
#ifndef NT
#define NT 8             // tiles of 64 tokens per CTA (compile time; the slice's tokens <= 64 NT)
#endif
#ifndef NWG
#define NWG 4            // consumer warpgroups (2: one per KV head)
#endif
#ifndef SMAX
#define SMAX 8           // slices per unit (compile time: P.S is specialized)
#endif
#ifndef TIMELINE
#define TIMELINE 0
#endif
#ifndef XSLEEP
#define XSLEEP 32
#endif
#ifndef PREF_ML
#define PREF_ML 1        // L2 prefetch of the owned rows' (m, l) exchange words at kernel start
#endif
#ifndef WEAKST
#define WEAKST 0
#endif
#ifndef NOPOLL
#define NOPOLL 0         // PROBE: no waiting for the other slices' partials (wrong values)
#endif
#ifndef PROD
#define PROD 0           // 1: a producer warpgroup issues the gathers (consumers do not)
#endif
#ifndef PREG
#define PREG 32
#endif
#ifndef CREG
#define CREG 112
#endif
#ifndef PHB_CG
#define PHB_CG 0         // phase-B loads of the exchange O words: 1 = ld.global.cg (L1 bypass) instead of ld.relaxed.gpu
#endif
#ifndef RING
#define RING 0           // MUFU token ring over the 4 consumer warpgroups (needs NWG 4)
#endif
#ifndef PWIN
#define PWIN 0           // producer: tiles in flight (0 = all at once)
#endif
#ifndef TAILV
#define TAILV 1          // cross-CTA merge protocol: 1 = sentinel words, 2 = release / acquire mailbox flags
#endif
#ifndef OWNL
#define OWNL 0           // the CTA's own merge rows stay in shared memory
#endif
#ifndef NEWPAR
#define NEWPAR -1        // tile parity of the warpgroups that attend the new tokens (-1: the last parity)
#endif
#ifndef COMPONLY
#define COMPONLY 0       // PROBE: the producer issues no gathers (wrong values)
#endif
#ifndef QSH
#define QSH 0            // the head's queries prepared once (half per parity warpgroup) with a shared RoPE table
#endif
#ifndef MRG2
#define MRG2 0           // merge phase: sigmoid before waiting, first O loads before the weight shuffles
#endif
#ifndef NEWSM
#define NEWSM 0          // the new tokens' softmax over their 16 columns only
#endif
#ifndef SL2K
#define SL2K 0           // slices over [seq - window, seq): whole tiles for a full window
#endif
#ifndef EXPOLY
#define EXPOLY 0         // score blocks (of 8 per thread and tile) whose exponentials use the FMA-pipe polynomial
#endif
__device__ __forceinline__ u32 smem_u32(const void* p) {
    return (u32)__cvta_generic_to_shared(p);
}
__device__ __forceinline__ void cp_async16(u32 dst, const void* src, bool pred) {
    int sz = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(sz));
}
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N)); }
__device__ __forceinline__ void wg_bar(int id) { asm volatile("bar.sync %0, 128;\n" :: "r"(id)); }
// ping-pong of the two warpgroups of a tile parity over the tensor core (as in wide_bal): warpgroup (head w,
// parity p) runs its GEMM phase between bar.sync 8 + 2p + w and bar.arrive 8 + 2p + (1 - w)
#ifndef WPP
#define WPP (NCW == 2)
#endif
__device__ __forceinline__ void wpp_sync(int par, int wg) { if (WPP) asm volatile("bar.sync %0, 256;\n" :: "r"(8 + 2 * par + wg) : "memory"); }
__device__ __forceinline__ void wpp_arrive(int par, int wg) { if (WPP) asm volatile("bar.arrive %0, 256;\n" :: "r"(9 + 2 * par - wg) : "memory"); }

__device__ __forceinline__ float bf16_to_f(u16 x) { return __uint_as_float(((u32)x) << 16); }
__device__ __forceinline__ u16 f2e4m3x2(float lo, float hi) {
    u16 r; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(r) : "f"(hi), "f"(lo)); return r;
}
__device__ __forceinline__ u32 e4m3x2_to_f16x2(u16 x) {
    u32 r; asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(r) : "h"(x)); return r;
}
__device__ __forceinline__ void e4m3x4_to_f16x4(u32 w, u32& lo, u32& hi) {
    asm("{\n.reg .b16 l, h;\nmov.b32 {l, h}, %2;\ncvt.rn.f16x2.e4m3x2 %0, l;\ncvt.rn.f16x2.e4m3x2 %1, h;\n}\n"
        : "=r"(lo), "=r"(hi) : "r"(w));
}
__device__ __forceinline__ u32 hadd2(u32 a, u32 b) { u32 r; asm("add.rn.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(b)); return r; }
__device__ __forceinline__ float h2f_lo(u32 x) {
    float r; asm("{\n.reg .b16 l, h;\nmov.b32 {l, h}, %1;\ncvt.f32.f16 %0, l;\n}\n" : "=f"(r) : "r"(x)); return r;
}
__device__ __forceinline__ float h2f_hi(u32 x) {
    float r; asm("{\n.reg .b16 l, h;\nmov.b32 {l, h}, %1;\ncvt.f32.f16 %0, h;\n}\n" : "=f"(r) : "r"(x)); return r;
}
__device__ __forceinline__ u32 f2_to_f16x2(float lo, float hi) {
    u32 r; asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo)); return r;
}
__device__ __forceinline__ float ex2(float x) { float r; asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x)); return r; }
__device__ __forceinline__ float fast_cos(float x) { float r; asm("cos.approx.f32 %0, %1;\n" : "=f"(r) : "f"(x)); return r; }
__device__ __forceinline__ float fast_sin(float x) { float r; asm("sin.approx.f32 %0, %1;\n" : "=f"(r) : "f"(x)); return r; }
__device__ __forceinline__ void cos_sin(float ang, float& c, float& s) {
    float k = rintf(ang * 0.15915494309189535f);
    float r = fmaf(k, -6.28125f, ang);
    r = fmaf(k, -0.0019353071693331003f, r);
    r = fmaf(k, -1.0253131677018246e-11f, r);
    c = fast_cos(r); s = fast_sin(r);
}

// wgmma descriptors
__device__ __forceinline__ u64 desc_encode(u32 x) { return (u64)((x & 0x3FFFF) >> 4); }
// MN-major 128B swizzle: rows of 128 B, 8-row atoms of 1024 B (SBO), LBO unused for a single atom.
__device__ __forceinline__ u64 make_desc_sw128(u32 addr) {
    return desc_encode(addr) | (desc_encode(16) << 16) | (desc_encode(1024) << 32) | (1ull << 62);
}

__device__ __forceinline__ void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void wgmma_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory"); }

// S[64 x 64] (+)= A[64 x 32] (e4m3, registers) * B[64 tokens x 32] (e4m3, smem K-major)
__device__ __forceinline__ void wgmma_qk(float (&d)[32], const u32 (&a)[4], u64 desc, int scale_d) {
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
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
}
// S16[64 x 16] = A[64 x 32] (e4m3, registers) * B[16 tokens x 32]
__device__ __forceinline__ void wgmma_qk16(float (&d)[8], const u32 (&a)[4], u64 desc, int scale_d) {
    asm volatile(
    "{\n.reg .pred p;\nsetp.ne.b32 p, %13, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 "
    "{%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, p, 1, 1;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
}
// O[64 x 64] += P[64 x 16] (f16, registers) * V[16 tokens x 64] (f16, smem MN-major SW128)
__device__ __forceinline__ void wgmma_pv(float (&d)[NACC], const u32 (&a)[4], u64 desc) {
    asm volatile(
    "{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
    "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
    "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
    "{%32, %33, %34, %35}, %36, p, 1, 1, 1;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
      "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
      "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
      "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}

// S[64 x 64] (+)= Q[64 x 32] (e4m3, smem K-major 64B swizzle) * B[64 tokens x 32] (e4m3, smem K-major)
__device__ __forceinline__ void wgmma_qk_ss(float (&d)[32], u64 adesc, u64 bdesc, int scale_d) {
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
    : "l"(adesc), "l"(bdesc), "r"(scale_d));
}
__device__ __forceinline__ void wgmma_qk16_ss(float (&d)[8], u64 adesc, u64 bdesc, int scale_d) {
    asm volatile(
    "{\n.reg .pred p;\nsetp.ne.b32 p, %10, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 "
    "{%0, %1, %2, %3, %4, %5, %6, %7}, %8, %9, p, 1, 1;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
    : "l"(adesc), "l"(bdesc), "r"(scale_d));
}
// O[64 x 72] += P[64 x 32] (e4m3, registers) * V^T[72 x 32] (e4m3, smem K-major 64B swizzle); rows 64..71 of
// V^T are ones, so accumulator columns 64..71 (d[32..35]) carry the row sums of the E4M3 P.
__device__ __forceinline__ void wgmma_pv72(float (&d)[36], const u32 (&a)[4], u64 desc) {
    asm volatile(
    "{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 "
    "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
    "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35}, "
    "{%36, %37, %38, %39}, %40, p, 1, 1;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
      "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
      "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
      "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
      "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}

// K tiles: K-major with the 64-byte swizzle (each token's 64 B contiguous, 16-byte chunks permuted by
// (row / 2) % 4), 4 KB per head; head 1's rows are token-pair swapped (row = tok ^ 1) so that a producer
// instruction's 8-lane phase (one token, 8 chunks over both heads) hits distinct banks. Columns of head 1's
// scores are then tokens col ^ 1, and its converted V rows are swapped the same way. V raw rows: [tok][64] per
// head, heads VH apart (64 B apart mod 128).
#define KH 4096
#define VH (BN * 64 + 64)
// Shared memory per warpgroup: converted V, double-buffered; before the loop buffer 1 holds the new tokens'
// values (f16 swizzled, 16 rows) and keys (K-major core layout, 16 rows).
#if FP8PV
#define VTB (72 * 64)    // V^T buffer: 64 dim rows + 8 rows of ones (E4M3 1.0)
struct WGSmem {
    alignas(1024) unsigned char q[64 * 64];  // the warpgroup's 64 query rows (E4M3, K-major 64B swizzle)
    alignas(1024) unsigned char vt[VTB];     // V^T (E4M3, K-major 64B swizzle); before the loop the new tokens'
                                             // values (f16 swizzled, 16 rows) and keys (K-major, 16 rows)
};
#else
struct WGSmem {
    alignas(1024) u16 v16[VDB][BN * 64]; // f16 [tok][64] in 128B-swizzle layout
};
#endif


__device__ __forceinline__ u32 ksw_off(int r, int chunk) { return r * 64 + ((chunk ^ ((r >> 1) & 3)) << 4); }
// K-major 64B swizzle: 8-row groups of 512 B (SBO); LBO unused
__device__ __forceinline__ u64 make_desc_sw64(u32 addr) {
    return desc_encode(addr) | (desc_encode(16) << 16) | (desc_encode(512) << 32) | (2ull << 62);
}
__device__ __forceinline__ u32 v16_off(int tok, int chunk) { return tok * 128 + ((chunk ^ (tok & 7)) << 4); }

// One warpgroup's online softmax state for its 64 rows: each thread owns rows (warp*16 + lane/4) and +8.
struct Soft { float m[2]; float l[2]; };

__device__ __forceinline__ void softmax_tile(float (&s)[32], Soft& st, float (&o)[NACC], float f, u32 (&pa)[4][4]) {
    // s: accumulator layout, s[j*4 + 0..1] row0 cols 8j+2c+{0,1}; s[j*4+2..3] row1.
    float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        mx0 = fmaxf(mx0, fmaxf(s[j * 4 + 0], s[j * 4 + 1]));
        mx1 = fmaxf(mx1, fmaxf(s[j * 4 + 2], s[j * 4 + 3]));
    }
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 1));
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 2));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 1));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 2));
    float mn0 = fmaxf(st.m[0], mx0 * f), mn1 = fmaxf(st.m[1], mx1 * f);
    float mu0 = (mn0 == -INFINITY) ? 0.f : mn0, mu1 = (mn1 == -INFINITY) ? 0.f : mn1;
    float a0 = ex2(st.m[0] - mu0), a1 = ex2(st.m[1] - mu1);
    st.m[0] = mn0; st.m[1] = mn1;
    mu0 -= PSH; mu1 -= PSH;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        float p0 = ex2(fmaf(s[j * 4 + 0], f, -mu0));
        float p1 = ex2(fmaf(s[j * 4 + 1], f, -mu0));
        float p2 = ex2(fmaf(s[j * 4 + 2], f, -mu1));
        float p3 = ex2(fmaf(s[j * 4 + 3], f, -mu1));
        // A fragment for k16 chunk kk = j/2: j even -> regs 0 (row0), 1 (row1); j odd -> regs 2, 3.
        pa[j >> 1][(j & 1) * 2 + 0] = f2_to_f16x2(p0, p1);
        pa[j >> 1][(j & 1) * 2 + 1] = f2_to_f16x2(p2, p3);
    }
    // row sums of the f16 probabilities (the values P V uses)
    u32 h0 = hadd2(hadd2(hadd2(pa[0][0], pa[0][2]), hadd2(pa[1][0], pa[1][2])), hadd2(hadd2(pa[2][0], pa[2][2]), hadd2(pa[3][0], pa[3][2])));
    u32 h1 = hadd2(hadd2(hadd2(pa[0][1], pa[0][3]), hadd2(pa[1][1], pa[1][3])), hadd2(hadd2(pa[2][1], pa[2][3]), hadd2(pa[3][1], pa[3][3])));
    st.l[0] = st.l[0] * a0 + (h2f_lo(h0) + h2f_hi(h0));
    st.l[1] = st.l[1] * a1 + (h2f_lo(h1) + h2f_hi(h1));
    if (!__all_sync(0xffffffff, (a0 == 1.f) & (a1 == 1.f))) {
#pragma unroll
        for (int j = 0; j < NACC / 4; ++j) {
            o[j * 4 + 0] *= a0; o[j * 4 + 1] *= a0;
            o[j * 4 + 2] *= a1; o[j * 4 + 3] *= a1;
        }
    }
}

#if FP8PV
// Exact online softmax of a cached tile with E4M3 P against the running max (P in [0, 2^PSH]); the row sums come
// out of P V (the ones rows of V^T), so only the max is reduced here. O (with its row-sum columns) and the new
// tokens' partial sums st.l are rescaled when some row's max grew.
__device__ __forceinline__ void softmax_tile8(float (&s)[32], Soft& st, float (&o)[36], float f, u32 (&p8)[2][4]) {
    float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        mx0 = fmaxf(mx0, fmaxf(s[j * 4 + 0], s[j * 4 + 1]));
        mx1 = fmaxf(mx1, fmaxf(s[j * 4 + 2], s[j * 4 + 3]));
    }
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 1));
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 2));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 1));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 2));
    const float mn0 = fmaxf(st.m[0], mx0 * f), mn1 = fmaxf(st.m[1], mx1 * f);
    float mu0 = (mn0 == -INFINITY) ? 0.f : mn0, mu1 = (mn1 == -INFINITY) ? 0.f : mn1;
    const float a0 = ex2(st.m[0] - mu0), a1 = ex2(st.m[1] - mu1);
    st.m[0] = mn0; st.m[1] = mn1;
    if (!__all_sync(0xffffffff, (a0 == 1.f) & (a1 == 1.f))) {
#pragma unroll
        for (int j = 0; j < 9; ++j) {
            o[j * 4 + 0] *= a0; o[j * 4 + 1] *= a0;
            o[j * 4 + 2] *= a1; o[j * 4 + 3] *= a1;
        }
        st.l[0] *= a0; st.l[1] *= a1;
    }
    mu0 -= PSH; mu1 -= PSH;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        s[j * 4 + 0] = ex2(fmaf(s[j * 4 + 0], f, -mu0));
        s[j * 4 + 1] = ex2(fmaf(s[j * 4 + 1], f, -mu0));
        s[j * 4 + 2] = ex2(fmaf(s[j * 4 + 2], f, -mu1));
        s[j * 4 + 3] = ex2(fmaf(s[j * 4 + 3], f, -mu1));
    }
    // register r of k32 step k: row r0 (r even) / r1 (r odd), score column blocks j = 4k + 2 (r / 2) and j + 1
#pragma unroll
    for (int k = 0; k < 2; ++k)
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int j = 4 * k + 2 * (r >> 1), e = (r & 1) * 2;
            p8[k][r] = (u32)f2e4m3x2(s[j * 4 + e], s[j * 4 + e + 1]) | ((u32)f2e4m3x2(s[(j + 1) * 4 + e], s[(j + 1) * 4 + e + 1]) << 16);
        }
}
#endif
__device__ __forceinline__ u32 prmt(u32 a, u32 b, u32 sel) {
    u32 d; asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(b), "r"(sel)); return d;
}
__device__ __forceinline__ void ldsm_x4_t(u32& r0, u32& r1, u32& r2, u32& r3, u32 addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr) : "memory");
}
__device__ __forceinline__ void stsm_x4(u32 addr, u32 r0, u32 r1, u32 r2, u32 r3) {
    asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};\n"
                 :: "r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}

__device__ __forceinline__ void mbar_init(u64* b, int cnt) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(smem_u32(b)), "r"(cnt));
}
__device__ __forceinline__ void mbar_arrive(u64* b) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(smem_u32(b)) : "memory");
}
__device__ __forceinline__ void mbar_wait(u64* b, u32 parity) {
    asm volatile("{\n.reg .pred p;\nWAIT_%=: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra WAIT_%=;\n}\n"
                 :: "r"(smem_u32(b)), "r"(parity) : "memory");
}
__device__ __forceinline__ void cp_arrive_noinc(u64* b) {
    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" :: "r"(smem_u32(b)) : "memory");
}

struct Params {
    const u16* qkv;          // bf16 [B, L, QKVW]
    const int* seq_lens;     // [B]
    const long long* cache_loc;  // [B*L]
    const int* page_table;   // [B, pt_stride]
    unsigned char* k_cache;  // fp8 rows of HKV*64
    unsigned char* v_cache;
    const float* k_scale;
    const float* v_scale;
    const float* inv_freq;   // [32]
    float* xo;               // private partials: [units * S][128 rows][64] unnormalized O
    float* xml;              // exchange: [units * S][128 rows][2] (running max m (log2), row sum l)
    u16* out;                // bf16 [B, L, HQ * 64]
    int pt_stride;
    float qscale;            // qk_scale * sm_scale * log2(e)
    int L, HQ, HKV, page, window, has_rope, S;
};

struct VSmem {
    u64 full[NT];
#if NT <= 4
    // Short slices publish K before V, allowing QK to overlap V's remaining loads.
    // Both arrays fit in the existing 1024-byte header before the K tile storage.
    u64 vfull[NT];
#endif
    float ringz[4][2];       // RING: [0] = 0.f (read after the ring barrier), [1] = scratch (written before the arrive)
    alignas(1024) unsigned char k[NT][2 * KH];
    alignas(128) unsigned char v[NT][2 * VH];
    alignas(1024) WGSmem wg[NWG];
#if NWG == 4
    float xb[2][36][128];    // parity-1 warpgroups' states for the parity merge (element-major: conflict-free)
#endif
    float2 cstab[8][32];     // QSH: RoPE (cos, sin) of the block's 8 positions x 32 frequencies
    float own[32][64];       // OWNL: this CTA's partial for its own merge rows (not sent through global memory)
    float ownml[32][2];
};

#if TIMELINE
__device__ unsigned long long g_vt[512][24];
__device__ __forceinline__ unsigned long long gtime() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__device__ unsigned long long g_vc[512][24];
__device__ __forceinline__ unsigned long long gclk() { unsigned long long t; asm volatile("mov.u64 %0, %%clock64;" : "=l"(t)); return t; }
#define STAMP(k) do { g_vt[blockIdx.x][k] = gtime(); g_vc[blockIdx.x][k] = gclk(); } while (0)
__device__ unsigned long long g_vt2[256][4][8][2];
#else
#define STAMP(k) do { } while (0)
#endif

__device__ __forceinline__ int ld_nc_s32(const int* p) {
    int v; asm volatile("ld.global.nc.b32 %0, [%1];\n" : "=r"(v) : "l"(p)); return v;
}
__device__ __forceinline__ void st_rlx_v2(float* p, float a, float b) {
#if WEAKST
    asm volatile("st.global.v2.f32 [%0], {%1, %2};\n" :: "l"(p), "f"(a), "f"(b) : "memory");
#else
    asm volatile("st.relaxed.gpu.global.v2.f32 [%0], {%1, %2};\n" :: "l"(p), "f"(a), "f"(b) : "memory");
#endif
}
__device__ __forceinline__ float4 ld_rlx_v4(const float* p) {
    float4 r;
    asm volatile("ld.relaxed.gpu.global.v4.f32 {%0, %1, %2, %3}, [%4];\n" : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w) : "l"(p) : "memory");
    return r;
}
__device__ __forceinline__ float4 ld_cg_v4(const float* p) {
    float4 r;
    asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];\n" : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w) : "l"(p) : "memory");
    return r;
}
__device__ __forceinline__ float2 ld_rlx_v2(const float* p) {
    float2 r;
    asm volatile("ld.relaxed.gpu.global.v2.f32 {%0, %1}, [%2];\n" : "=f"(r.x), "=f"(r.y) : "l"(p) : "memory");
    return r;
}
__device__ __forceinline__ bool is_sent(float x) { return __float_as_uint(x) == 0xFFFFFFFFu; }
__device__ __forceinline__ u32 f2_to_bf16x2(float lo, float hi) {
    u32 r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo)); return r;
}

// softmax_tile8 with a MUFU token ring over the consumer warpgroups (RING): the exponentials of warpgroup k run between
// bar.sync rw (arrivals of the previous warpgroup in the ring) and bar.arrive rn, so the warpgroups' exponential
// phases do not overlap (de-phased softmaxes; the MUFU pipe is the shared bottleneck).
// 2^x on the FMA pipe (FA4-style Cody-Waite + degree-3 minimax on [-0.5, 0.5], max rel. error 1.0e-4; the result
// is rounded to E4M3 next, whose step is 2^-3): x <= 2^22, x = -inf gives 0 (clamped to -127 -> 2^-127 -> E4M3 0).
__device__ __forceinline__ float ex2_poly(float x) {
    x = fmaxf(x, -127.f);
    const float t = x + 12582912.f;          // 1.5 * 2^23: round to nearest integer in the low mantissa bits
    const float r = t - 12582912.f;
    const float fr = x - r;                  // [-0.5, 0.5]
    const float p = fmaf(fmaf(fmaf(0.05504163f, fr, 0.24221884f), fr, 0.69327729f), fr, 1.0f);
    return __int_as_float(__float_as_int(p) + (__float_as_int(t) << 23));
}

// The block's new tokens (first block of the segment: running max -inf, O zero): only the 16 columns of the 16-token
// tile (score blocks j = 0, 1), f16 P with the 2^PSH scale (as softmax_tile), the row sums of the f16 values.
__device__ __forceinline__ void softmax_new(const float (&s)[8], Soft& st, float f, u32 (&pa)[4]) {
    float mx0 = fmaxf(fmaxf(s[0], s[1]), fmaxf(s[4], s[5]));
    float mx1 = fmaxf(fmaxf(s[2], s[3]), fmaxf(s[6], s[7]));
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 1));
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 2));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 1));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 2));
    const float mn0 = mx0 * f, mn1 = mx1 * f;
    float mu0 = (mn0 == -INFINITY) ? 0.f : mn0, mu1 = (mn1 == -INFINITY) ? 0.f : mn1;
    st.m[0] = mn0; st.m[1] = mn1;
    mu0 -= PSH; mu1 -= PSH;
    pa[0] = f2_to_f16x2(ex2(fmaf(s[0], f, -mu0)), ex2(fmaf(s[1], f, -mu0)));
    pa[1] = f2_to_f16x2(ex2(fmaf(s[2], f, -mu1)), ex2(fmaf(s[3], f, -mu1)));
    pa[2] = f2_to_f16x2(ex2(fmaf(s[4], f, -mu0)), ex2(fmaf(s[5], f, -mu0)));
    pa[3] = f2_to_f16x2(ex2(fmaf(s[6], f, -mu1)), ex2(fmaf(s[7], f, -mu1)));
    const u32 h0 = hadd2(pa[0], pa[2]), h1 = hadd2(pa[1], pa[3]);
    st.l[0] = h2f_lo(h0) + h2f_hi(h0);
    st.l[1] = h2f_lo(h1) + h2f_hi(h1);
}

template <bool RG>
__device__ __forceinline__ void softmax_tile8r(float (&s)[32], Soft& st, float (&o)[36], float f, u32 (&p8)[2][4], int rw, int rn, u32 zaddr) {
    float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        mx0 = fmaxf(mx0, fmaxf(s[j * 4 + 0], s[j * 4 + 1]));
        mx1 = fmaxf(mx1, fmaxf(s[j * 4 + 2], s[j * 4 + 3]));
    }
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 1));
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 2));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 1));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 2));
#if RTH_X10 > 0
    // the running max moves only when a row's tile max exceeds it by more than RTH (P <= 2^(RTH + PSH) <= 448)
    const float mn0 = (mx0 * f > st.m[0] + RTH_X10 * 0.1f) ? mx0 * f : st.m[0];
    const float mn1 = (mx1 * f > st.m[1] + RTH_X10 * 0.1f) ? mx1 * f : st.m[1];
#else
    const float mn0 = fmaxf(st.m[0], mx0 * f), mn1 = fmaxf(st.m[1], mx1 * f);
#endif
    float mu0 = (mn0 == -INFINITY) ? 0.f : mn0, mu1 = (mn1 == -INFINITY) ? 0.f : mn1;
    const float a0 = ex2(st.m[0] - mu0), a1 = ex2(st.m[1] - mu1);
    st.m[0] = mn0; st.m[1] = mn1;
    if (!__all_sync(0xffffffff, (a0 == 1.f) & (a1 == 1.f))) {
#pragma unroll
        for (int j = 0; j < 9; ++j) {
            o[j * 4 + 0] *= a0; o[j * 4 + 1] *= a0;
            o[j * 4 + 2] *= a1; o[j * 4 + 3] *= a1;
        }
        st.l[0] *= a0; st.l[1] *= a1;
    }
    mu0 -= PSH; mu1 -= PSH;
    if (RG) {
        // the exponentials depend on a shared load after the barrier (ptxas does not move memory ops across it)
        float z;
        asm volatile("bar.sync %1, 256;\n\tld.volatile.shared.f32 %0, [%2];\n" : "=f"(z) : "r"(rw), "r"(zaddr) : "memory");
        mu0 += z; mu1 += z;
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        if (j < EXPOLY) {
            s[j * 4 + 0] = ex2_poly(fmaf(s[j * 4 + 0], f, -mu0));
            s[j * 4 + 1] = ex2_poly(fmaf(s[j * 4 + 1], f, -mu0));
            s[j * 4 + 2] = ex2_poly(fmaf(s[j * 4 + 2], f, -mu1));
            s[j * 4 + 3] = ex2_poly(fmaf(s[j * 4 + 3], f, -mu1));
        } else {
            s[j * 4 + 0] = ex2(fmaf(s[j * 4 + 0], f, -mu0));
            s[j * 4 + 1] = ex2(fmaf(s[j * 4 + 1], f, -mu0));
            s[j * 4 + 2] = ex2(fmaf(s[j * 4 + 2], f, -mu1));
            s[j * 4 + 3] = ex2(fmaf(s[j * 4 + 3], f, -mu1));
        }
    }
#pragma unroll
    for (int k = 0; k < 2; ++k)
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int j = 4 * k + 2 * (r >> 1), e = (r & 1) * 2;
            p8[k][r] = (u32)f2e4m3x2(s[j * 4 + e], s[j * 4 + e + 1]) | ((u32)f2e4m3x2(s[(j + 1) * 4 + e], s[(j + 1) * 4 + e + 1]) << 16);
        }
    if (RG) {
        // the arrive after every exponential: a shared store of a value that depends on all of P precedes it
        const u32 x = (p8[0][0] ^ p8[0][1] ^ p8[0][2] ^ p8[0][3]) ^ (p8[1][0] ^ p8[1][1] ^ p8[1][2] ^ p8[1][3]);
        asm volatile("st.volatile.shared.u32 [%1], %2;\n\tbar.arrive %0, 256;\n" :: "r"(rn), "r"(zaddr + 4), "r"(x) : "memory");
    }
}

extern "C" __global__ void __launch_bounds__(128 * NWG + 128 * PROD, 1) wide_vgrid(Params P) {
    extern __shared__ __align__(1024) unsigned char smem_raw[];
    unsigned char* base = smem_raw + ((1024 - (smem_u32(smem_raw) & 1023)) & 1023);
    VSmem& sm = *reinterpret_cast<VSmem*>(base);
    const int tid = threadIdx.x;
    const int G = P.HQ / P.HKV;
    const int L = P.L;
    const int NHP = P.HKV / 2;
    const int QKVW = (2 * P.HQ + 2 * P.HKV) * D;
    const int c = blockIdx.x;
    const int u = c / P.S, sl = c % P.S;
    const int b = u / NHP, hp = u % NHP;
    const int wgi = tid >> 7, wg = wgi & 1, par = wgi >> 1;
    const int t = tid & 127, warp = t >> 5, lane = t & 31;
    const int w16 = tid >> 5;                      // warp in the CTA
    const int kvh = hp * 2 + wg;
    if (TIMELINE && tid == 0) STAMP(0);
    const int seq = ld_nc_s32(P.seq_lens + b);
    // ---- hoisted loads: queries (rows r0, r1 of head kvh), RoPE frequencies, the new tokens (slice 0), the gate
    const int r0 = warp * 16 + (lane >> 2), r1 = r0 + 8;
    const int cq = (lane & 3) * 4;
#if QSH
    // QSH: the two parity warpgroups of a head each prepare 32 of its 64 query rows (row 32 par + t / 4, 16 dims)
    const int qrow = 32 * par + (t >> 2);
    uint2 q_rawh[2][2];
    if (!PROD || tid < 128 * NWG) {
        const u16* src = P.qkv + (size_t)(b * L + qrow / G) * QKVW + (size_t)(kvh * G + qrow % G) * D;
#pragma unroll
        for (int ksx = 0; ksx < 2; ++ksx)
#pragma unroll
            for (int h = 0; h < 2; ++h) q_rawh[ksx][h] = *reinterpret_cast<const uint2*>(src + ksx * 32 + h * 16 + cq);
    }
    const float ifr = (P.has_rope && tid < 256) ? P.inv_freq[tid & 31] : 0.f;   // the table's frequency
#endif
    uint2 q_raw[2][2][2];                          // [row r0 / r1][k32 step][half]
#pragma unroll
    for (int rr = 0; rr < 2; ++rr) if (!QSH && (!PROD || tid < 128 * NWG)) {
        const int r = r0 + 8 * rr;
        const u16* src = P.qkv + (size_t)(b * L + r / G) * QKVW + (size_t)(kvh * G + r % G) * D;
#pragma unroll
        for (int ksx = 0; ksx < 2; ++ksx)
#pragma unroll
            for (int h = 0; h < 2; ++h) q_raw[rr][ksx][h] = *reinterpret_cast<const uint2*>(src + ksx * 32 + h * 16 + cq);
    }
    float ifq[2][2][2];
#pragma unroll
    for (int ksx = 0; ksx < 2; ++ksx)
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int e2 = 0; e2 < 2; ++e2) ifq[ksx][h][e2] = P.has_rope ? P.inv_freq[(ksx * 32 + h * 16 + cq + 2 * e2) >> 1] : 0.f;
    const bool newwg = (sl == 0) && (par == (NEWPAR < 0 ? NWG / 2 - 1 : NEWPAR)) && (!PROD || tid < 128 * NWG);   // attends the block's new tokens
    uint4 nk_raw = make_uint4(0, 0, 0, 0), nv_raw = make_uint4(0, 0, 0, 0);
    long long n_row = 0;
    float ifn[4] = {0.f, 0.f, 0.f, 0.f};
    if (newwg && t < 8 * L) {
        const int i_ = t >> 3, d0_ = (t & 7) * 8;
        const u16* srcn = P.qkv + (size_t)(b * L + i_) * QKVW + (size_t)(P.HQ + kvh) * D;
        nk_raw = *reinterpret_cast<const uint4*>(srcn + d0_);
        nv_raw = *reinterpret_cast<const uint4*>(srcn + P.HKV * D + d0_);
        n_row = P.cache_loc[b * L + i_];
#pragma unroll
        for (int e2 = 0; e2 < 4; ++e2) ifn[e2] = P.has_rope ? P.inv_freq[(d0_ + 2 * e2) >> 1] : 0.f;
    }
    // merge rows: thread (row mr_ = tid / 16 of the R rows this CTA owns, dims 4 * mq .. + 3)
    const int R = 128 / P.S;
    const bool mrow = tid < 16 * R;
    const int mr_ = tid >> 4, mq = tid & 15;
    const int mrow_u = sl * R + mr_;               // row of the unit: head mh = row / 64, token mj, q head mg
    const int mh = mrow_u >> 6, mi = mrow_u & 63, mj = mi / G, mg = mi % G;
    const size_t out_off = (size_t)(b * L + mj) * (P.HQ * D) + (size_t)((hp * 2 + mh) * G + mg) * D + 4 * mq;
    uint2 graw = make_uint2(0, 0);
    if (mrow) graw = *reinterpret_cast<const uint2*>(P.qkv + (size_t)(b * L + mj) * QKVW + (size_t)(P.HQ + 2 * P.HKV) * D
                                                        + (size_t)((hp * 2 + mh) * G + mg) * D + 4 * mq);

    if (tid == 0) {
#if NT <= 4
        for (int i = 0; i < NT; ++i) { mbar_init(&sm.full[i], PROD ? 128 : 128 * NWG); mbar_init(&sm.vfull[i], 128); }
#else
        for (int i = 0; i < NT; ++i) mbar_init(&sm.full[i], PROD ? 128 : 128 * NWG);
#endif
        for (int i = 0; i < 4; ++i) sm.ringz[i][0] = 0.f;
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    int lo = 0;
    if (P.window > 0) lo = max(seq - P.window + 1, 0);
    // SL2K: the slices cover [lo_s, seq) with lo_s = seq - window (one token before the window, masked for every row)
    // so that a full window splits into whole 64-token tiles (no partial tail tile); lo stays the window start
    const int lo_s = (SL2K && P.window > 0) ? max(seq - P.window, 0) : lo;
    const int n_u = seq - lo_s;
    const int per = max((n_u + P.S - 1) / P.S, 1);
    const int start = lo_s + sl * per;
    const int end = min(start + per, seq);
    const bool active = (start < end) || (sl == 0);
    const int ntiles = (end > start) ? (end - start + BN - 1) / BN : 0;
    // page-table entries: lane l -> tile l / 4, row 4 * w16 + l % 4 (every warp gathers 4 rows of every tile)
    int pv = 0;
    if (!PROD) {
        const int tt = lane >> 2;
        const int tok = start + tt * BN + 4 * w16 + (lane & 3);
        if (tt < ntiles && tok < end) pv = ld_nc_s32(P.page_table + (size_t)b * P.pt_stride + tok / P.page);
    }
    if (TIMELINE && tid == 0) { asm volatile("" :: "r"(seq)); STAMP(1); }
    __syncthreads();   // mbarrier init visible
#if PROD
    if (tid >= 128 * NWG) {
        // ---------------- producer warpgroup: warp pw gathers rows 16 pw .. 16 pw + 15 of every tile (tile-major), 8 lanes
        // per 128-byte row, 4 rows per instruction; all page-table entries of the slice loaded up front
        asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(PREG));
        if (active) {
            const int pw = (tid - 128 * NWG) >> 5;
            int pe[(NT + 1) / 2];       // entry e * 32 + lane: tile (e * 32 + lane) / 16, row 16 pw + lane % 16
#pragma unroll
            for (int e = 0; e < (NT + 1) / 2; ++e) {
                const int tt = 2 * e + (lane >> 4);
                const int tok = start + tt * BN + 16 * pw + (lane & 15);
                pe[e] = 0;
                if (tt < ntiles && tok < end) pe[e] = ld_nc_s32(P.page_table + (size_t)b * P.pt_stride + tok / P.page);
            }
            const int rsub = lane >> 3, ch = lane & 7, hsw = ch >> 2;
#pragma unroll
            for (int tt = 0; tt < NT; ++tt) {
                if (tt < ntiles) {
#if PWIN > 0
                    // at most PWIN tiles in flight: blocked cp.async issue stalls the consumers' shared-memory pipe
#if NT <= 4
                    if (tt >= PWIN) mbar_wait(&sm.vfull[tt - PWIN], 0);
#else
                    if (tt >= PWIN) mbar_wait(&sm.full[tt - PWIN], 0);
#endif
#endif
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const int tk = 16 * pw + 4 * i + rsub;
                        const int pg = __shfl_sync(0xffffffff, pe[tt >> 1], (tt & 1) * 16 + 4 * i + rsub);
                        const int tok = start + tt * BN + tk;
                        const bool ok = tok < end;
                        const long long row = (long long)pg * P.page + tok % P.page;
                        const size_t off = row * (P.HKV * D) + hp * 2 * D + ch * 16;
                        if (!COMPONLY) {
                        cp_async16(smem_u32(sm.k[tt]) + hsw * KH + ksw_off(tk ^ hsw, ch & 3), P.k_cache + off, ok);
#if NT <= 4
                        }
                    }
                    cp_arrive_noinc(&sm.full[tt]);   // release K to the attention warpgroups
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const int tk = 16 * pw + 4 * i + rsub;
                        const int pg = __shfl_sync(0xffffffff, pe[tt >> 1], (tt & 1) * 16 + 4 * i + rsub);
                        const int tok = start + tt * BN + tk;
                        const bool ok = tok < end;
                        const long long row = (long long)pg * P.page + tok % P.page;
                        const size_t off = row * (P.HKV * D) + hp * 2 * D + ch * 16;
                        if (!COMPONLY) {
#endif
                        cp_async16(smem_u32(sm.v[tt]) + hsw * VH + tk * 64 + (((ch & 3) ^ ((tk >> 1) & 3)) << 4), P.v_cache + off, ok);
                        }
                    }
#if NT <= 4
                    cp_arrive_noinc(&sm.vfull[tt]);
#else
                    cp_arrive_noinc(&sm.full[tt]);
#endif
                }
            }
            if (TIMELINE && tid == 128 * NWG) STAMP(2);
            cp_wait<0>();
        }
        cooperative_groups::this_grid().sync();
        return;
    }
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(CREG));
#endif
#if QSH
    if (P.has_rope) {
        if (tid < 256) {
            float cs, sn; cos_sin((float)(seq + (tid >> 5)) * ifr, cs, sn);
            sm.cstab[tid >> 5][tid & 31] = make_float2(cs, sn);
        }
        asm volatile("bar.sync 14, %0;\n" :: "n"(128 * NWG) : "memory");
    }
#endif
    const float ks = *P.k_scale, vs = *P.v_scale;
    const float f = ks * P.qscale;
    float o[NACC];
    Soft st;
    if (active) {
        // ---- gathers: tile-major; lane: row 4 * w16 + lane / 8, 16-byte chunk lane % 8 (chunks 0-3 head 0, 4-7 head 1)
        if (!PROD) {
            const int rsub = lane >> 3, ch = lane & 7, hsw = ch >> 2;
            const int tk = 4 * w16 + rsub;
            const u32 kdst = smem_u32(sm.k[0]) + hsw * KH + ksw_off(tk ^ hsw, ch & 3);
            const u32 vdst = smem_u32(sm.v[0]) + hsw * VH + tk * 64 + (((ch & 3) ^ ((tk >> 1) & 3)) << 4);
#pragma unroll
            for (int tt = 0; tt < NT; ++tt) {
                if (tt < ntiles) {
                    const int pg = __shfl_sync(0xffffffff, pv, 4 * tt + rsub);
                    const int tok = start + tt * BN + tk;
                    const bool ok = tok < end;
                    const long long row = (long long)pg * P.page + tok % P.page;
                    const size_t off = row * (P.HKV * D) + hp * 2 * D + ch * 16;
                    cp_async16(kdst + tt * (2 * KH), P.k_cache + off, ok);
                    cp_async16(vdst + tt * (2 * VH), P.v_cache + off, ok);
                    cp_arrive_noinc(&sm.full[tt]);
                }
            }
        }
        if (TIMELINE && !PROD && tid == 0) { asm volatile("" :: "r"(pv)); STAMP(2); }
        WGSmem& W = sm.wg[wgi];
#if QSH
        unsigned char* qbuf = sm.wg[wg].q;      // the head's queries (shared by its two parity warpgroups)
        {
            float qv[16];
#pragma unroll
            for (int ksx = 0; ksx < 2; ++ksx)
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    uint2 raw = q_rawh[ksx][h];
                    qv[ksx * 8 + h * 4 + 0] = bf16_to_f(raw.x & 0xffff);
                    qv[ksx * 8 + h * 4 + 1] = bf16_to_f(raw.x >> 16);
                    qv[ksx * 8 + h * 4 + 2] = bf16_to_f(raw.y & 0xffff);
                    qv[ksx * 8 + h * 4 + 3] = bf16_to_f(raw.y >> 16);
                }
            float ss = 0.f;
#pragma unroll
            for (int e = 0; e < 16; ++e) ss += qv[e] * qv[e];
            ss += __shfl_xor_sync(0xffffffff, ss, 1);
            ss += __shfl_xor_sync(0xffffffff, ss, 2);
            const float rs = rsqrtf(ss / D + 1e-5f);
            const int qj = qrow / G;
#pragma unroll
            for (int ksx = 0; ksx < 2; ++ksx)
#pragma unroll
                for (int h = 0; h < 2; ++h)
#pragma unroll
                    for (int e = 0; e < 4; e += 2) {
                        float x0 = qv[ksx * 8 + h * 4 + e] * rs, x1 = qv[ksx * 8 + h * 4 + e + 1] * rs;
                        if (P.has_rope) {
                            const float2 csn = sm.cstab[qj][(ksx * 32 + h * 16 + cq + e) >> 1];
                            float y0 = x0 * csn.x - x1 * csn.y, y1 = x0 * csn.y + x1 * csn.x;
                            x0 = y0; x1 = y1;
                        }
                        qv[ksx * 8 + h * 4 + e] = x0; qv[ksx * 8 + h * 4 + e + 1] = x1;
                    }
#pragma unroll
            for (int ksx = 0; ksx < 2; ++ksx)
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const float* v = &qv[ksx * 8 + h * 4];
                    const u32 w = (u32)f2e4m3x2(v[0], v[1]) | ((u32)f2e4m3x2(v[2], v[3]) << 16);
                    const int kb = ksx * 32 + h * 16 + cq;
                    asm volatile("st.shared.b32 [%0], %1;\n" :: "r"(smem_u32(qbuf) + ksw_off(qrow, kb >> 4) + (kb & 15)), "r"(w) : "memory");
                }
            if (t < 32) *reinterpret_cast<uint4*>(W.vt + 64 * 64 + t * 16) = make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u);
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
            asm volatile("bar.sync %0, 256;\n" :: "r"(5 + wg) : "memory");   // both halves of the head's queries
        }
        const u64 qd = ((u64)((512u >> 4) | (2u << 30)) << 32) | ((smem_u32(qbuf) & 0x3FFFF) >> 4 | (1u << 16));
#else
        // ---- queries: RMSNorm, RoPE, E4M3 into shared memory (A operand of the QK GEMMs) + the ones rows of V^T
        {
            float qv[2][16];
#pragma unroll
            for (int rr = 0; rr < 2; ++rr)
#pragma unroll
                for (int ksx = 0; ksx < 2; ++ksx)
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        uint2 raw = q_raw[rr][ksx][h];
                        qv[rr][ksx * 8 + h * 4 + 0] = bf16_to_f(raw.x & 0xffff);
                        qv[rr][ksx * 8 + h * 4 + 1] = bf16_to_f(raw.x >> 16);
                        qv[rr][ksx * 8 + h * 4 + 2] = bf16_to_f(raw.y & 0xffff);
                        qv[rr][ksx * 8 + h * 4 + 3] = bf16_to_f(raw.y >> 16);
                    }
#pragma unroll
            for (int rr = 0; rr < 2; ++rr) {
                float ss = 0.f;
#pragma unroll
                for (int e = 0; e < 16; ++e) ss += qv[rr][e] * qv[rr][e];
                ss += __shfl_xor_sync(0xffffffff, ss, 1);
                ss += __shfl_xor_sync(0xffffffff, ss, 2);
                float rs = rsqrtf(ss / D + 1e-5f);
                int r = rr ? r1 : r0;
                float pos = (float)(seq + r / G);
#pragma unroll
                for (int ksx = 0; ksx < 2; ++ksx)
#pragma unroll
                    for (int h = 0; h < 2; ++h)
#pragma unroll
                        for (int e = 0; e < 4; e += 2) {
                            float x0 = qv[rr][ksx * 8 + h * 4 + e] * rs, x1 = qv[rr][ksx * 8 + h * 4 + e + 1] * rs;
                            if (P.has_rope) {
                                float cs, sn; cos_sin(pos * ifq[ksx][h][e >> 1], cs, sn);
                                float y0 = x0 * cs - x1 * sn, y1 = x0 * sn + x1 * cs;
                                x0 = y0; x1 = y1;
                            }
                            qv[rr][ksx * 8 + h * 4 + e] = x0; qv[rr][ksx * 8 + h * 4 + e + 1] = x1;
                        }
            }
#pragma unroll
            for (int ksx = 0; ksx < 2; ++ksx)
#pragma unroll
                for (int h = 0; h < 2; ++h)
#pragma unroll
                    for (int rr = 0; rr < 2; ++rr) {
                        const float* v = &qv[rr][ksx * 8 + h * 4];
                        const u32 w = (u32)f2e4m3x2(v[0], v[1]) | ((u32)f2e4m3x2(v[2], v[3]) << 16);
                        const int kb = ksx * 32 + h * 16 + cq;
                        asm volatile("st.shared.b32 [%0], %1;\n" :: "r"(smem_u32(W.q) + ksw_off(rr ? r1 : r0, kb >> 4) + (kb & 15)), "r"(w) : "memory");
                    }
            if (t < 32) *reinterpret_cast<uint4*>(W.vt + 64 * 64 + t * 16) = make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u);
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
            wg_bar(1 + wgi);
        }
        const u64 qd = ((u64)((512u >> 4) | (2u << 30)) << 32) | ((smem_u32(W.q) & 0x3FFFF) >> 4 | (1u << 16));
#endif
        if (TIMELINE && tid == 0) STAMP(3);
#pragma unroll
        for (int i = 0; i < NACC; ++i) o[i] = 0.f;
        st.m[0] = st.m[1] = -INFINITY; st.l[0] = st.l[1] = 0.f;
        const int j0 = r0 / G, j1 = r1 / G;
        const int cc = (lane & 3) * 2;

        // ---- the block's new tokens (slice 0): built, stored to the cache, attended first (one warpgroup per head)
        if (newwg) {
            unsigned char* vn16 = W.vt;                 // 16 rows f16 swizzled (2 KB)
            unsigned char* kn = vn16 + 2048;            // 16 rows K-major SW64 (1 KB)
            if (t < 8 * L) {
                int i = t >> 3, d0 = (t & 7) * 8;
                float kx[8], vx[8];
                uint4 kr = nk_raw, vr = nv_raw;
                u32 kw[4] = {kr.x, kr.y, kr.z, kr.w}, vw[4] = {vr.x, vr.y, vr.z, vr.w};
                float ss = 0.f;
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    kx[2 * e] = bf16_to_f(kw[e] & 0xffff); kx[2 * e + 1] = bf16_to_f(kw[e] >> 16);
                    vx[2 * e] = bf16_to_f(vw[e] & 0xffff); vx[2 * e + 1] = bf16_to_f(vw[e] >> 16);
                    ss += kx[2 * e] * kx[2 * e] + kx[2 * e + 1] * kx[2 * e + 1];
                }
                ss += __shfl_xor_sync(0xffffffff, ss, 1);
                ss += __shfl_xor_sync(0xffffffff, ss, 2);
                ss += __shfl_xor_sync(0xffffffff, ss, 4);
                float rs = rsqrtf(ss / D + 1e-5f);
                float pos = (float)(seq + i);
#pragma unroll
                for (int e = 0; e < 8; e += 2) {
                    float x0 = kx[e] * rs, x1 = kx[e + 1] * rs;
                    if (P.has_rope) {
#if QSH
                        const float2 csn = sm.cstab[i][(d0 + e) >> 1];
                        const float cs = csn.x, sn = csn.y;
#else
                        float cs, sn; cos_sin(pos * ifn[e >> 1], cs, sn);
#endif
                        float y0 = x0 * cs - x1 * sn, y1 = x0 * sn + x1 * cs; x0 = y0; x1 = y1;
                    }
                    kx[e] = x0 / ks; kx[e + 1] = x1 / ks;
                }
                u32 k8[2], v8[2];
                k8[0] = (u32)f2e4m3x2(kx[0], kx[1]) | ((u32)f2e4m3x2(kx[2], kx[3]) << 16);
                k8[1] = (u32)f2e4m3x2(kx[4], kx[5]) | ((u32)f2e4m3x2(kx[6], kx[7]) << 16);
                v8[0] = (u32)f2e4m3x2(vx[0] / vs, vx[1] / vs) | ((u32)f2e4m3x2(vx[2] / vs, vx[3] / vs) << 16);
                v8[1] = (u32)f2e4m3x2(vx[4] / vs, vx[5] / vs) | ((u32)f2e4m3x2(vx[6] / vs, vx[7] / vs) << 16);
                const long long row = n_row;
                *reinterpret_cast<uint2*>(P.k_cache + row * (P.HKV * D) + kvh * D + d0) = make_uint2(k8[0], k8[1]);
                *reinterpret_cast<uint2*>(P.v_cache + row * (P.HKV * D) + kvh * D + d0) = make_uint2(v8[0], v8[1]);
                *reinterpret_cast<uint2*>(kn + ksw_off(i, d0 >> 4) + (d0 & 8)) = make_uint2(k8[0], k8[1]);
                uint4 vh;
                vh.x = e4m3x2_to_f16x2(v8[0] & 0xffff); vh.y = e4m3x2_to_f16x2(v8[0] >> 16);
                vh.z = e4m3x2_to_f16x2(v8[1] & 0xffff); vh.w = e4m3x2_to_f16x2(v8[1] >> 16);
                *reinterpret_cast<uint4*>(vn16 + v16_off(i, d0 >> 3)) = vh;
            }
            for (int idx = t; idx < (16 - L) * 8; idx += 128) {
                int i = L + idx / 8, d0 = (idx % 8) * 8;
                *reinterpret_cast<uint2*>(kn + ksw_off(i, d0 >> 4) + (d0 & 8)) = make_uint2(0, 0);
                *reinterpret_cast<uint4*>(vn16 + v16_off(i, d0 >> 3)) = make_uint4(0, 0, 0, 0);
            }
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
            wg_bar(1 + wgi);
            float s16[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) s16[i] = 0.f;
            u32 kb = smem_u32(kn);
            wgmma_fence();
            wgmma_qk16_ss(s16, qd, make_desc_sw64(kb), 0);
            wgmma_qk16_ss(s16, qd + 2, make_desc_sw64(kb + 32), 1);
            wgmma_commit();
            wgmma_wait<0>();
#if NEWSM
            float sn8[8];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int col = 8 * j + cc;
                sn8[j * 4 + 0] = (col <= j0) ? s16[j * 4 + 0] : -INFINITY;
                sn8[j * 4 + 1] = (col + 1 <= j0) ? s16[j * 4 + 1] : -INFINITY;
                sn8[j * 4 + 2] = (col <= j1) ? s16[j * 4 + 2] : -INFINITY;
                sn8[j * 4 + 3] = (col + 1 <= j1) ? s16[j * 4 + 3] : -INFINITY;
            }
            u32 pan[4];
            softmax_new(sn8, st, f, pan);
            wgmma_fence();
            wgmma_pv(o, pan, make_desc_sw128(smem_u32(vn16)));
#else
            float s[32];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                int col = 8 * j + cc;
                if (j < 2) {
                    s[j * 4 + 0] = (col <= j0) ? s16[j * 4 + 0] : -INFINITY;
                    s[j * 4 + 1] = (col + 1 <= j0) ? s16[j * 4 + 1] : -INFINITY;
                    s[j * 4 + 2] = (col <= j1) ? s16[j * 4 + 2] : -INFINITY;
                    s[j * 4 + 3] = (col + 1 <= j1) ? s16[j * 4 + 3] : -INFINITY;
                } else {
                    s[j * 4 + 0] = s[j * 4 + 1] = s[j * 4 + 2] = s[j * 4 + 3] = -INFINITY;
                }
            }
            u32 pa[4][4];
            softmax_tile(s, st, o, f, pa);
            wgmma_fence();
            wgmma_pv(o, pa[0], make_desc_sw128(smem_u32(vn16)));
#endif
            wgmma_commit();
            wgmma_wait<0>();
            wg_bar(1 + wgi);   // the new tokens' buffer is the loop's V^T buffer
        }

        const u32 kd_lo0 = ((smem_u32(sm.k[0]) + wg * KH) & 0x3FFFF) >> 4 | (1u << 16);
        const u32 kd_hi = (512u >> 4) | (2u << 30);
        const u64 vtd = ((u64)kd_hi << 32) | ((smem_u32(W.vt) & 0x3FFFF) >> 4 | (1u << 16));
        const int lm = lane >> 3, lr = lane & 7;
        const int vrow = (8 * lm + lr) ^ wg;
        const u32 vt_src0 = smem_u32(sm.v[0]) + wg * VH + vrow * 64 + ((warp ^ ((vrow >> 1) & 3)) << 4);
        const int vtdim = 16 * warp + 2 * lr + ((lm & 1) ? (lr < 4) : (lr >= 4));
        const u32 vt_dst0 = smem_u32(W.vt) + vtdim * 64 + (((lm >> 1) ^ ((vtdim >> 1) & 3)) << 4);
        const u32 selA = (lane >> 2) < 4 ? 0x6420u : 0x7531u, selB = selA ^ 0x1111u;

#if RING == 1
        const int ring_w = 7 + wgi, ring_n = 7 + ((wgi + 1) & 3);
        const int turns = (ntiles + 1) >> 1;
        const u32 ring_z = smem_u32(&sm.ringz[wgi][0]);
        if (wgi == 3 && turns > 0) asm volatile("bar.arrive %0, 256;\n" :: "r"(7) : "memory");   // WG 0 goes first
#elif RING == 2
        // ping-pong pairs (warpgroups 0 / 1 and 2 / 3: the two heads of one tile parity, equal tile counts)
        const int ring_w = 7 + wgi, ring_n = 7 + (wgi ^ 1);
        const int myturns = (ntiles - par + 1) >> 1;
        const u32 ring_z = smem_u32(&sm.ringz[wgi][0]);
        if ((wgi & 1) && myturns > 0) asm volatile("bar.arrive %0, 256;\n" :: "r"(ring_n) : "memory");   // even WG first
#endif
        for (int it = par; it < ntiles; it += NWG / 2) {
            mbar_wait(&sm.full[it], 0);
            if (TIMELINE && tid == 0 && it == 0) STAMP(4);
#if TIMELINE >= 2
            if (t == 0) g_vt2[blockIdx.x][wgi][it][0] = gtime();
#endif
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
            float s[32];
            const u64 kd = ((u64)kd_hi << 32) | (kd_lo0 + it * ((2 * KH) >> 4));
            wgmma_fence();
            wgmma_qk_ss(s, qd, kd, 0);
            wgmma_qk_ss(s, qd + 2, kd + 2, 1);
            wgmma_commit();
#if NT <= 4
            // QK is already in flight. Wait only now for the value transpose's input.
            mbar_wait(&sm.vfull[it], 0);
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
#endif
            {
                const u32 vsrc = vt_src0 + it * (2 * VH);
                u32 x0, x1, x2, x3, x4, x5, x6, x7;
                ldsm_x4_t(x0, x1, x2, x3, vsrc);
                ldsm_x4_t(x4, x5, x6, x7, vsrc + 32 * 64);
                stsm_x4(vt_dst0, prmt(x0, x1, selA), prmt(x0, x1, selB), prmt(x2, x3, selA), prmt(x2, x3, selB));
                stsm_x4(vt_dst0 ^ 32, prmt(x4, x5, selA), prmt(x4, x5, selB), prmt(x6, x7, selA), prmt(x6, x7, selB));
            }
            wgmma_wait<0>();
            const int tbase = start + it * BN;
            const bool tail = tbase + BN > end;
            const bool winmask = (P.window > 0) && (tbase < lo + L);
            if (tail || winmask) {
                int w0 = seq + j0 - P.window + 1, w1 = seq + j1 - P.window + 1;
#pragma unroll
                for (int j = 0; j < 8; ++j)
#pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        int tok = tbase + ((8 * j + cc + e) ^ wg);
                        bool ok0 = tok < end, ok1 = tok < end;
                        if (P.window > 0) { ok0 = ok0 && tok >= w0; ok1 = ok1 && tok >= w1; }
                        if (!ok0) s[j * 4 + e] = -INFINITY;
                        if (!ok1) s[j * 4 + 2 + e] = -INFINITY;
                    }
            }
            u32 p8[2][4];
#if RING
            softmax_tile8r<true>(s, st, o, f, p8, ring_w, ring_n, ring_z);
#elif RTH_X10 > 0 || EXPOLY > 0
            softmax_tile8r<false>(s, st, o, f, p8, 0, 0, 0);
#else
            softmax_tile8(s, st, o, f, p8);
#endif
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
            wg_bar(1 + wgi);
            wgmma_fence();
            wgmma_pv72(o, p8[0], vtd);
            wgmma_pv72(o, p8[1], vtd + 2);
            wgmma_commit();
            wgmma_wait<0>();
#if TIMELINE >= 2
            if (t == 0) g_vt2[blockIdx.x][wgi][it][1] = gtime();
#endif
        }
        wgmma_wait<0>();
#if RING == 1
        if (par + 2 * (turns - 1) >= ntiles && turns > 0) {   // a dummy last turn (parity 1, odd tile count)
            asm volatile("bar.sync %0, 256;\n" :: "r"(ring_w) : "memory");
            asm volatile("bar.arrive %0, 256;\n" :: "r"(ring_n) : "memory");
        }
        if (wgi == 0 && turns > 0) asm volatile("bar.sync %0, 256;\n" :: "r"(7) : "memory");   // absorb WG 3's last arrive
#elif RING == 2
        if (!(wgi & 1) && myturns > 0) asm volatile("bar.sync %0, 256;\n" :: "r"(ring_w) : "memory");   // absorb the odd WG's last arrive
#endif
        if (TIMELINE && t == 0) STAMP(5 + wgi);
        // ---- this warpgroup's rows: full sums l (new tokens' f16 sums + the cached tiles' tensor-core sums)
        float l0 = st.l[0] + __shfl_xor_sync(0xffffffff, st.l[0], 1);
        l0 += __shfl_xor_sync(0xffffffff, l0, 2);
        float l1 = st.l[1] + __shfl_xor_sync(0xffffffff, st.l[1], 1);
        l1 += __shfl_xor_sync(0xffffffff, l1, 2);
        l0 += o[32]; l1 += o[34];
        float m0 = st.m[0], m1 = st.m[1];
#if NWG == 4
        // ---- parity merge: parity 1 hands its state to parity 0 of the same head
        float* xb = &sm.xb[wg][0][0];
        if (par == 1) {
#pragma unroll
            for (int i = 0; i < 32; ++i) xb[i * 128 + t] = o[i];
            xb[32 * 128 + t] = m0; xb[33 * 128 + t] = m1; xb[34 * 128 + t] = l0; xb[35 * 128 + t] = l1;
        }
        asm volatile("bar.sync %0, 256;\n" :: "r"(5 + wg) : "memory");
        if (TIMELINE && tid == 0) STAMP(12);
        if (par == 0) {
            const float mb0 = xb[32 * 128 + t], mb1 = xb[33 * 128 + t];
            const float M0 = fmaxf(m0, mb0), M1 = fmaxf(m1, mb1);
            const float M0u = (M0 == -INFINITY) ? 0.f : M0, M1u = (M1 == -INFINITY) ? 0.f : M1;
            const float a0 = ex2(m0 - M0u), b0 = ex2(mb0 - M0u), a1 = ex2(m1 - M1u), b1 = ex2(mb1 - M1u);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                o[j * 4 + 0] = o[j * 4 + 0] * a0 + xb[(j * 4 + 0) * 128 + t] * b0;
                o[j * 4 + 1] = o[j * 4 + 1] * a0 + xb[(j * 4 + 1) * 128 + t] * b0;
                o[j * 4 + 2] = o[j * 4 + 2] * a1 + xb[(j * 4 + 2) * 128 + t] * b1;
                o[j * 4 + 3] = o[j * 4 + 3] * a1 + xb[(j * 4 + 3) * 128 + t] * b1;
            }
            l0 = l0 * a0 + xb[34 * 128 + t] * b0; l1 = l1 * a1 + xb[35 * 128 + t] * b1;
            m0 = M0; m1 = M1;
        }
#endif
        if (TIMELINE && tid == 0) STAMP(13);
        // ---- the partial to the exchange buffer (weak stores), each writer thread's release fence, then one thread
        // raises the flag of this slice in every reader's mailbox
        if (par == 0) {
            if(OWNL && (wg*64+16*warp)/R==sl){
                int qr0=wg*64+r0-sl*R,qr1=qr0+8;
                #pragma unroll
                for(int j=0;j<8;++j){
                  *reinterpret_cast<float2*>(&sm.own[qr0][8*j+cc])=make_float2(o[j*4],o[j*4+1]);
                  *reinterpret_cast<float2*>(&sm.own[qr1][8*j+cc])=make_float2(o[j*4+2],o[j*4+3]);
                }
                if((lane&3)==0){
                  *reinterpret_cast<float2*>(&sm.ownml[qr0][0])=make_float2(m0,l0);
                  *reinterpret_cast<float2*>(&sm.ownml[qr1][0])=make_float2(m1,l1);
                }
            } else {
            float* xo = P.xo + ((size_t)c * 128 + wg * 64) * 64;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                *reinterpret_cast<float2*>(xo + r0 * 64 + 8 * j + cc) = make_float2(o[j * 4 + 0], o[j * 4 + 1]);
                *reinterpret_cast<float2*>(xo + r1 * 64 + 8 * j + cc) = make_float2(o[j * 4 + 2], o[j * 4 + 3]);
            }
            if ((lane & 3) == 0) {
                *reinterpret_cast<float2*>(P.xml + ((size_t)c * 128 + wg * 64 + r0) * 2) = make_float2(m0, l0);
                *reinterpret_cast<float2*>(P.xml + ((size_t)c * 128 + wg * 64 + r1) * 2) = make_float2(m1, l1);
            }
            }

        }
        if (TIMELINE && tid == 0) STAMP(9);
    }
    cooperative_groups::this_grid().sync();
    if (mrow) {
        u32 present = 0;
#pragma unroll
        for (int s = 0; s < SMAX; ++s)
            if (s < P.S && ((lo_s + s * per < seq) || s == 0)) present |= 1u << s;
        if (TIMELINE && tid == 0) STAMP(10);
        const float* xo_u = P.xo + ((size_t)u * P.S * 128 + mrow_u) * 64 + 4 * mq;
        const float* xml_u = P.xml + ((size_t)u * P.S * 128 + mrow_u) * 2;
        float4 ov[SMAX];
        float2 ml[SMAX];
#pragma unroll
        for (int s = 0; s < SMAX; ++s)
            if ((present >> s) & 1) {
                if(OWNL && s==sl){
                  ov[s]=*reinterpret_cast<const float4*>(&sm.own[mrow_u-sl*R][mq*4]);
                  ml[s]=*reinterpret_cast<const float2*>(&sm.ownml[mrow_u-sl*R][0]);
                }else{
                ov[s] = ld_cg_v4(xo_u + (size_t)s * 128 * 64);
                asm volatile("ld.global.cg.v2.f32 {%0, %1}, [%2];\n" : "=f"(ml[s].x), "=f"(ml[s].y) : "l"(xml_u + (size_t)s * 128 * 2) : "memory");
                }
            }
        float M = -INFINITY;
#pragma unroll
        for (int s = 0; s < SMAX; ++s) if ((present >> s) & 1) M = fmaxf(M, ml[s].x);
        float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
        float den = 0.f;
#pragma unroll
        for (int s = 0; s < SMAX; ++s)
            if ((present >> s) & 1) {
                const float w = ex2(ml[s].x - M);
                acc.x += w * ov[s].x; acc.y += w * ov[s].y; acc.z += w * ov[s].z; acc.w += w * ov[s].w;
                den += w * ml[s].y;
            }
        if (TIMELINE && tid == 0) { asm volatile("" :: "f"(acc.x)); STAMP(14); }
        const float inv = vs / den;
        acc.x *= inv; acc.y *= inv; acc.z *= inv; acc.w *= inv;
        const u32 rounded01=f2_to_bf16x2(acc.x,acc.y),rounded23=f2_to_bf16x2(acc.z,acc.w);
        acc.x=bf16_to_f(rounded01&0xffff);acc.y=bf16_to_f(rounded01>>16);
        acc.z=bf16_to_f(rounded23&0xffff);acc.w=bf16_to_f(rounded23>>16);
        float ss = acc.x * acc.x + acc.y * acc.y + acc.z * acc.z + acc.w * acc.w;
        ss += __shfl_xor_sync(0xffffffff, ss, 1);
        ss += __shfl_xor_sync(0xffffffff, ss, 2);
        ss += __shfl_xor_sync(0xffffffff, ss, 4);
        ss += __shfl_xor_sync(0xffffffff, ss, 8);
        const float rs = rsqrtf(ss / D + 1e-5f);
        const float LOG2E_ = 1.4426950408889634f;
        const float g0 = bf16_to_f(graw.x & 0xffff), g1 = bf16_to_f(graw.x >> 16);
        const float g2 = bf16_to_f(graw.y & 0xffff), g3 = bf16_to_f(graw.y >> 16);
        const float y0 = acc.x * rs / (1.f + ex2(-g0 * LOG2E_)), y1 = acc.y * rs / (1.f + ex2(-g1 * LOG2E_));
        const float y2 = acc.z * rs / (1.f + ex2(-g2 * LOG2E_)), y3 = acc.w * rs / (1.f + ex2(-g3 * LOG2E_));
        *reinterpret_cast<uint2*>(P.out + out_off) = make_uint2(f2_to_bf16x2(y0, y1), f2_to_bf16x2(y2, y3));
        if (TIMELINE && tid == 0) STAMP(11);
    }
}

'''


# ---------------------------------------------------------------------------------------------------------------------
# Verify sliding layers in one cooperative kernel. Public shape/config dispatch only;
# private partial tensors are written completely before the grid barrier publishes them.
class _Vs3Params(ctypes.Structure):
    _fields_ = [("qkv", ctypes.c_void_p), ("seq_lens", ctypes.c_void_p), ("cache_loc", ctypes.c_void_p),
                ("page_table", ctypes.c_void_p), ("k_cache", ctypes.c_void_p), ("v_cache", ctypes.c_void_p),
                ("k_scale", ctypes.c_void_p), ("v_scale", ctypes.c_void_p), ("inv_freq", ctypes.c_void_p),
                ("xo", ctypes.c_void_p), ("xml", ctypes.c_void_p), ("out", ctypes.c_void_p), ("pt_stride", ctypes.c_int),
                ("qscale", ctypes.c_float), ("L", ctypes.c_int), ("HQ", ctypes.c_int), ("HKV", ctypes.c_int),
                ("page", ctypes.c_int), ("window", ctypes.c_int), ("has_rope", ctypes.c_int), ("S", ctypes.c_int)]


VS3_ON = True
VS3_NWG = 4
VS3_SLICES = (4, 8)      # slices per unit; merging CTA owns 32 / 16 rows
VS3_DEFS = ("PWIN=2","OWNL=1","QSH=1","MRG2=1","NEWSM=1","SL2K=1","TAILV=2","RTH_X10=10")            # extra defines (experiments)
VS3_PROD = 1             # 1: a producer warpgroup issues the gathers


def _vs3_smem(nt, nwg):
    off = 1024 + nt * 8192                        # mbarriers, then K tiles (1024-aligned)
    off = (off + 127) // 128 * 128 + nt * 2 * (64 * 64 + 64)   # V tiles
    off = (off + 1023) // 1024 * 1024 + nwg * 9216              # per-warpgroup Q + V^T
    off += 2 * 36 * 128 * 4 if nwg == 4 else 0                  # parity-merge scratch
    off += 32 * 66 * 4 + 8 * 32 * 8                             # own merge rows (OWNL), RoPE table (QSH)
    return off + 1024


def _vs3_slices(cfg, device):
    """Slices per unit for wide_vs3, or 0 when the shape keeps the previous path (shape-only)."""
    batch, length, hq, hkv, d, window = (cfg["batch"], cfg["q_len"], cfg["num_q_heads"], cfg["num_kv_heads"],
                                         cfg["head_dim"], cfg["window"])
    if not (VS3_ON and length == 8 and batch >= 3 and hq // hkv == 8 and hq % hkv == 0 and d == 64 and hkv % 2 == 0
            and window > 1 and cfg["rope_theta"]):
        return 0
    nunits = batch * hkv // 2
    if nunits > 128: return 0
    s = max(2, 1 << ((128 // nunits).bit_length() - 1))   # as the wide_ws2 plan
    if nunits <= 8: s = 8   # (dev/svf: small batches on 8 longer slices instead of the older path)
    nt = triton.cdiv(triton.cdiv(window, s), 64)
    if s not in VS3_SLICES or nt > 8:
        return 0
    key = ("vs3sms", device)
    if key not in _CACHE:
        _CACHE[key] = torch.cuda.get_device_properties(device).multi_processor_count
    # every CTA of a unit must be co-resident (the merge polls the other slices' partials): one CTA per SM
    return s if nunits * s <= _CACHE[key] else 0


def _cuvs3(data, cfg, out, invf, s, nwg=None):
    nwg = nwg or VS3_NWG
    batch, length = cfg["batch"], cfg["q_len"]
    hq, hkv = cfg["num_q_heads"], cfg["num_kv_heads"]
    qkv = data["qkv"]
    device = qkv.device
    nunits = batch * hkv // 2
    p = nunits * s
    nt = triton.cdiv(triton.cdiv(cfg["window"], s), 64)
    xo=torch.empty((p*128*64,),device=device,dtype=torch.float32)
    xml=torch.empty((p*128*2,),device=device,dtype=torch.float32)
    spec = _struct_spec(cfg) + (("S", s), ("pt_stride", data["page_table"].stride(0)))
    defs = (f"NT={nt}", f"NWG={nwg}", f"SMAX={s}", f"PROD={VS3_PROD}") + tuple(VS3_DEFS) + ("STRUCT_" + "_".join(str(int(x)) for _, x in spec),)
    fn = _cu_function(CUDA_VS3_SRC, "wide_vgrid", defs, spec)
    smem = _vs3_smem(nt, nwg)
    key = ("vs3smem",) + defs
    if key not in _CU:
        _ck(_cu.cuFuncSetAttribute(fn, _cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem))
        _CU[key] = True
    pr = _Vs3Params(qkv.data_ptr(), data["seq_lens"].data_ptr(), data["cache_loc"].data_ptr(),
                    data["page_table"].data_ptr(), data["k_cache"].data_ptr(), data["v_cache"].data_ptr(),
                    data["k_scale"].data_ptr(), data["v_scale"].data_ptr(), invf.data_ptr(), xo.data_ptr(),
                    xml.data_ptr(), out.data_ptr(), data["page_table"].stride(0),
                    cfg["qk_scale_factor"] * cfg["sm_scale"] * LOG2E, length, hq, hkv,
                    cfg["page_size"], cfg["window"], 1 if cfg["rope_theta"] else 0, s)
    _launch_coop(fn, p, 128 * nwg + 128 * VS3_PROD, smem, pr, torch.cuda.current_stream().cuda_stream)
    return out


_VS3_PREV = kernel_fn


def kernel_fn(data):
    cfg = data["config"]
    device = data["qkv"].device
    s = _vs3_slices(cfg, device)
    if not s:
        return _VS3_PREV(data)
    out = torch.empty((cfg["batch"], cfg["q_len"], cfg["num_q_heads"] * cfg["head_dim"]), dtype=torch.bfloat16,
                      device=device)
    invf = _inv_freq(cfg["rope_theta"], cfg["head_dim"], device)
    return _cuvs3(data, cfg, out, invf, s)

# Decode sliding-window kernel (L == 1) on FP8 wgmma: one warpgroup per 64-token tile, all tiles of a CTA's slice
# gathered at once; in-CTA merge of the warpgroups; cross-CTA merge by L2 reductions + a PDL epilogue kernel.
CUDA_DWG_SRC = r'''
// narrow_wg: decode (L == 1) sliding-window attention. CTA = (unit u = (request b, KV-head pair hp), slice cs of S);
// warpgroup wg takes the unit's 64-token tile tt = cs * NWG + wg of the attended window (window index i <-> position
// lo + i; index n_u = the block's new token, built in place by its owner warpgroup and written to the cache).
// Per tile: the 64 rows' K / V (128 B each, both heads of the pair) are gathered with cp.async into SW128-swizzled
// tiles (K and V as separate groups); S^T_h[64 tokens x 8 q heads] = K_h Q_h^T by two m64n8k32 E4M3 wgmmas per KV head
// (K straight from the gathered tile, E4M3 queries in smem); the tile's row max per query row (shuffles + one
// warpgroup exchange); P = 2^(s f - m + PSH) as E4M3 into a K-major P^T tile; O^T_h[64 dims x 8 q heads] = V_h^T P_h^T
// by two m64n8k32 wgmmas per head, V^T in registers (ldmatrix.trans + prmt). Each warpgroup scales O and l by 2^(m -
// PSH) (a fixed reference: partials just add); the CTA sums its warpgroups and adds the result into the unit's FP32
// accumulator with L2 reductions; a PDL epilogue kernel normalizes, applies RMSNorm and the gate, writes BF16 and resets
// the accumulator. Rows with |m| > AM_LIM fall back to exact (normalized O, LSE) slots merged by the epilogue.
// STAG < NWG: warpgroup k issues its gathers only once warpgroup k - STAG's K rows landed, so the tiles of an SM land
// in waves and the first wave's compute overlaps the second wave's transfer (all-at-once gathers land together at the
// end of the stream and leave all the compute on the tail).
#define INFINITY __int_as_float(0x7f800000)
typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;
#define D 64
#ifndef NWG
#define NWG 4            // warpgroups (tiles) per CTA
#endif
#ifndef PAGE1
#define PAGE1 0          // page size 1 (scored shapes): one page-table entry per token
#endif
#ifndef AM_LIM
#define AM_LIM 90.f
#endif
#define PSH 8.f          // P = 2^(s f - m + PSH) in [0, 256] (E4M3)
#ifndef STAG
#define STAG 16          // staggered issue: warpgroup k >= STAG issues its gathers once warpgroup k - STAG's K landed
#endif
#ifndef GATEW
#define GATEW 4          // STAG gate: warps of warpgroup k - STAG whose rows must have landed before warpgroup k issues
#endif

struct Params {
    const u16* qkv; const int* seq_lens; const long long* cache_loc; const int* page_table;
    unsigned char* k_cache; unsigned char* v_cache; const float* k_scale; const float* v_scale;
    const float* inv_freq; float* po; float* plse; int pt_stride; float qscale;
    int L, HQ, HKV, page, window, has_rope, S, sepnew;
    float* acc; float* accl; int* acnt; int* afb; u16* out;
    int acnt_off;
};

__device__ __forceinline__ u32 smem_u32(const void* p) { return (u32)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void cp_async16(u32 dst, const void* src, bool pred) {
    int sz = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(sz));
}
__device__ __forceinline__ float bf16_to_f(u32 x) { return __uint_as_float(x << 16); }
__device__ __forceinline__ u16 f2e4m3x2(float lo, float hi) {
    u16 r; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(r) : "f"(hi), "f"(lo)); return r;
}
__device__ __forceinline__ float ex2(float x) { float r; asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x)); return r; }
__device__ __forceinline__ void cos_sin(float ang, float& c, float& s) {
    float k = rintf(ang * 0.15915494309189535f);
    float r = fmaf(k, -6.28125f, ang);
    r = fmaf(k, -0.0019353071693331003f, r);
    r = fmaf(k, -1.0253131677018246e-11f, r);
    asm("cos.approx.f32 %0, %1;\n" : "=f"(c) : "f"(r));
    asm("sin.approx.f32 %0, %1;\n" : "=f"(s) : "f"(r));
}
__device__ __forceinline__ u32 prmt(u32 a, u32 b, u32 sel) {
    u32 d; asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(b), "r"(sel)); return d;
}
__device__ __forceinline__ void ldsm_x4_t(u32& r0, u32& r1, u32& r2, u32& r3, u32 addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr) : "memory");
}
__device__ __forceinline__ void mbar_init(u64* b, int cnt) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(smem_u32(b)), "r"(cnt));
}
__device__ __forceinline__ void mbar_arrive(u64* b) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(smem_u32(b)) : "memory");
}
__device__ __forceinline__ void mbar_wait(u64* b, u32 parity) {
    asm volatile("{\n.reg .pred p;\nWAIT_%=: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra WAIT_%=;\n}\n"
                 :: "r"(smem_u32(b)), "r"(parity) : "memory");
}
__device__ __forceinline__ void wg_bar(int id) { asm volatile("bar.sync %0, 128;\n" :: "r"(id) : "memory"); }
__device__ __forceinline__ void red_add_v4(float* p, float a, float b, float c, float d) {
    asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(p), "f"(a), "f"(b), "f"(c), "f"(d) : "memory");
}
__device__ __forceinline__ void red_add_f(float* p, float a) {
    asm volatile("red.global.add.f32 [%0], %1;" :: "l"(p), "f"(a) : "memory");
}
// wgmma descriptors: 128B swizzle K-major (rows of 128 B, 8-row atoms of 1024 B = SBO)
__device__ __forceinline__ u64 desc_sw128(u32 addr) {
    return (u64)((addr & 0x3FFFF) >> 4) | (1ull << 16) | (64ull << 32) | (1ull << 62);
}
// no swizzle K-major: core matrices of 8 rows x 16 B; LBO = K-direction stride, SBO = N-direction stride
__device__ __forceinline__ u64 desc_noswz(u32 addr, u32 lbo, u32 sbo) {
    return (u64)((addr & 0x3FFFF) >> 4) | ((u64)(lbo >> 4) << 16) | ((u64)(sbo >> 4) << 32);
}
__device__ __forceinline__ void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void wgmma_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory"); }
// S^T_h[64 x 8] (+)= A[64 x 32] (smem) * B[8 x 32]^T (smem)
__device__ __forceinline__ void wgmma_s8(float& d0, float& d1, float& d2, float& d3, u64 adesc, u64 bdesc, int scale_d) {
    asm volatile(
    "{\n.reg .pred p;\nsetp.ne.b32 p, %6, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 "
    "{%0, %1, %2, %3}, %4, %5, p, 1, 1;\n}\n"
    : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
    : "l"(adesc), "l"(bdesc), "r"(scale_d));
}
// O^T[64 x 8] (+)= A[64 x 32] (registers) * B[8 x 32]^T (smem)
__device__ __forceinline__ void wgmma_o8(float (&d)[4], const u32 (&a)[4], u64 bdesc, int scale_d) {
    asm volatile(
    "{\n.reg .pred p;\nsetp.ne.b32 p, %9, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 "
    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, p, 1, 1;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(bdesc), "r"(scale_d));
}

struct alignas(1024) WgSmem {
    unsigned char k[64 * 128];     // K tile, SW128 (token row r: 16-byte chunk c at c ^ (r & 7)); merge buffer later
    unsigned char v[64 * 128];     // V tile, same layout
    unsigned char pt[2 * 512];     // P^T (E4M3) per KV head: [k-step 2][k-chunk 2][8 query rows][16 B]
    float mx[4][16];               // per-warp row maxima
    float lw[4][16];               // per-warp row sums
    u64 gate;                      // STAG: arrived by warpgroup wgi - STAG's first GATEW warps once their K rows landed
    int contrib;                   // 1: this warpgroup's scaled O (in k[]) and l (lw) go into the CTA's sum
};
struct DSmem {
    WgSmem wg[NWG];
    alignas(1024) unsigned char q[16 * 128];   // Qbd, SW128 K-major
    u64 qbar;                                  // STAG: Qbd written (warpgroup 0 arrives)
};

// the unit's epilogue (thread t < 128 -> row t / 8, dims 8 (t % 8) .. + 7): accumulator / l (+ fallback slots, LSE),
// RMSNorm, gate, BF16 out; resets the accumulator, flags and fallback count for the next call
__device__ __forceinline__ void dwg_epi(const Params& P, int u, int t, uint4 graw) {
    const int row = t >> 3, d0 = (t & 7) * 8;
    const int G = 8, NHP = P.HKV / 2;
    const int b = u / NHP, hp = u % NHP;
    const int head = hp * 2 * G + row;
    const float4* apf = reinterpret_cast<const float4*>(P.acc + ((size_t)u * 16 + row) * 64 + d0);
    const float4 xa = apf[0], xb = apf[1];
    float o[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
    const float lt = P.accl[u * 16 + row];
    const int nfb = P.acnt[P.acnt_off + u];
    float lse = lt > 0.f ? log2f(lt) : -INFINITY;
    const float il = lt > 0.f ? 1.f / lt : 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) o[e] *= il;
    for (int s2 = 0; nfb > 0 && s2 < P.S * NWG; ++s2) {
        const int slot = u * P.S * NWG + s2;
        if (P.afb[slot]) {
            const float ls = P.plse[(size_t)slot * 16 + row];
            if (ls != -INFINITY) {
                const float mx = fmaxf(lse, ls);
                const float wa = (lse == -INFINITY) ? 0.f : exp2f(lse - mx), wb = exp2f(ls - mx);
                const float* ps = P.po + ((size_t)slot * 16 + row) * 64 + d0;
#pragma unroll
                for (int e = 0; e < 8; ++e) o[e] = (wa * o[e] + wb * ps[e]) / (wa + wb);
                lse = mx + log2f(wa + wb);
            }
        }
    }
    float ss = 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) ss += o[e] * o[e];
    ss += __shfl_xor_sync(0xffffffff, ss, 1);
    ss += __shfl_xor_sync(0xffffffff, ss, 2);
    ss += __shfl_xor_sync(0xffffffff, ss, 4);
    const float rs = rsqrtf(ss / D + 1e-5f);
    const u32 gw[4] = {graw.x, graw.y, graw.z, graw.w};
    u32 ow[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const float g0 = bf16_to_f(gw[e] & 0xffff), g1 = bf16_to_f(gw[e] >> 16);
        const float y0 = o[2 * e] * rs / (1.f + __expf(-g0)), y1 = o[2 * e + 1] * rs / (1.f + __expf(-g1));
        u16 b0, b1;
        asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(b0) : "f"(y0));
        asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(b1) : "f"(y1));
        ow[e] = (u32)b0 | ((u32)b1 << 16);
    }
    *reinterpret_cast<uint4*>(P.out + (size_t)b * (P.HQ * D) + (size_t)head * D + d0) = make_uint4(ow[0], ow[1], ow[2], ow[3]);
    float4* aw = reinterpret_cast<float4*>(P.acc + ((size_t)u * 16 + row) * 64 + d0);
    aw[0] = make_float4(0.f, 0.f, 0.f, 0.f); aw[1] = make_float4(0.f, 0.f, 0.f, 0.f);
    if ((t & 7) == 0) P.accl[u * 16 + row] = 0.f;
    if (nfb > 0) for (int s2 = t; s2 < P.S * NWG; s2 += 128) P.afb[u * P.S * NWG + s2] = 0;
    if (t == 0) P.acnt[u + P.acnt_off] = 0;
}

extern "C" __global__ void __launch_bounds__(NWG * 128, (8 / NWG) > 0 ? (8 / NWG) : 1) narrow_wg(Params P) {
    extern __shared__ __align__(1024) unsigned char smem_raw[];
    unsigned char* sbase = smem_raw + ((1024 - (smem_u32(smem_raw) & 1023)) & 1023);
    DSmem& sm = *reinterpret_cast<DSmem*>(sbase);
    const int c = blockIdx.x;
    const int u = c / P.S, cs = c - u * P.S;
    const int NHP = P.HKV / 2;
    const int b = u / NHP, hp = u - b * NHP;
    const int seq = P.seq_lens[b];                 // first memory access: everything below waits on it
    asm volatile("griddepcontrol.launch_dependents;\n" ::);
    const int tid = threadIdx.x;
    const int wgi = tid >> 7, t = tid & 127, w = t >> 5, lane = t & 31, g = lane >> 2, cq = lane & 3;
    WgSmem& W = sm.wg[wgi];
#if STAG < NWG
    if (tid == 0) {
        mbar_init(&sm.qbar, 128);
        for (int k = 0; k < NWG; ++k) mbar_init(&sm.wg[k].gate, 32 * GATEW);
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    __syncthreads();
#endif
    int lo = 0;
    if (P.window > 0) lo = max(seq - P.window + 1, 0);
    const int n_u = seq - lo;                      // cached tokens attended
    const int t0 = (cs * NWG + wgi) * 64;          // this warpgroup's first window index
    const int nvalid = min(max(n_u + 1 - t0, 0), 64);
    // ---- gather the tile: thread -> rows 16 w + 4 i + (lane >> 3), 16-byte chunk lane & 7 of the pair's K / V rows
    const int ch = lane & 7;
    if (nvalid > 0) {
        const int* ptr = P.page_table + (size_t)b * P.pt_stride;
        int rowid[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int idx = t0 + 16 * w + 4 * i + (lane >> 3);
            const int pos = lo + idx;
            rowid[i] = 0;
            if (idx < n_u) {
#if PAGE1
                rowid[i] = ptr[pos];
#else
                rowid[i] = ptr[pos / P.page] * P.page + pos % P.page;
#endif
            }
        }
#if STAG < NWG
        if (wgi >= STAG) mbar_wait(&W.gate, 0);
#endif
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int rr = 16 * w + 4 * i + (lane >> 3);
            const int idx = t0 + rr;
            const u32 so = rr * 128 + ((ch ^ (rr & 7)) << 4);
            const size_t off = (size_t)rowid[i] * (P.HKV * D) + hp * 2 * D + ch * 16;
            if (idx != n_u) {                      // the new token's row is written below
                cp_async16(smem_u32(W.k) + so, P.k_cache + off, idx < n_u);
            }
        }
        asm volatile("cp.async.commit_group;\n" ::);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int rr = 16 * w + 4 * i + (lane >> 3);
            const int idx = t0 + rr;
            const u32 so = rr * 128 + ((ch ^ (rr & 7)) << 4);
            const size_t off = (size_t)rowid[i] * (P.HKV * D) + hp * 2 * D + ch * 16;
            if (idx != n_u) cp_async16(smem_u32(W.v) + so, P.v_cache + off, idx < n_u);
        }
        asm volatile("cp.async.commit_group;\n" ::);
    }
    const float kscale = *P.k_scale, vscale = *P.v_scale;
    const float f = kscale * P.qscale;             // score scale (log2 domain)
    const int QKVW = (2 * P.HQ + 2 * P.HKV) * D;
    if (wgi == 0) {
        // queries: thread t -> row n = t >> 3 (KV head kh = n >> 3, q head (2 hp + kh) * 8 + (n & 7)), dims 8 j8 .. + 7;
        // normalized, RoPE'd at position seq, E4M3 (the rows' other 64 bytes are never read)
        const int n = t >> 3, j8 = t & 7, kh = n >> 3;
        const uint4 raw = *reinterpret_cast<const uint4*>(P.qkv + (size_t)b * QKVW + (size_t)((2 * hp + kh) * 8 + (n & 7)) * D + 8 * j8);
        const u32 rw[4] = {raw.x, raw.y, raw.z, raw.w};
        float x[8], ss = 0.f;
#pragma unroll
        for (int e = 0; e < 4; ++e) { x[2 * e] = bf16_to_f(rw[e] & 0xffff); x[2 * e + 1] = bf16_to_f(rw[e] >> 16); }
#pragma unroll
        for (int e = 0; e < 8; ++e) ss += x[e] * x[e];
        ss += __shfl_xor_sync(0xffffffff, ss, 1);
        ss += __shfl_xor_sync(0xffffffff, ss, 2);
        ss += __shfl_xor_sync(0xffffffff, ss, 4);
        const float rs = rsqrtf(ss / D + 1e-5f);
#pragma unroll
        for (int e = 0; e < 8; ++e) x[e] *= rs;
        if (P.has_rope) {
            const float4 fr4 = *reinterpret_cast<const float4*>(P.inv_freq + 4 * j8);
            const float fr[4] = {fr4.x, fr4.y, fr4.z, fr4.w};
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                float cs_, sn_; cos_sin((float)seq * fr[e], cs_, sn_);
                const float y0 = x[2 * e] * cs_ - x[2 * e + 1] * sn_, y1 = x[2 * e] * sn_ + x[2 * e + 1] * cs_;
                x[2 * e] = y0; x[2 * e + 1] = y1;
            }
        }
        const uint2 q8 = make_uint2((u32)f2e4m3x2(x[0], x[1]) | ((u32)f2e4m3x2(x[2], x[3]) << 16),
                                    (u32)f2e4m3x2(x[4], x[5]) | ((u32)f2e4m3x2(x[6], x[7]) << 16));
        const int byte = kh * 64 + 8 * j8;
        *reinterpret_cast<uint2*>(sm.q + n * 128 + (((byte >> 4) ^ (n & 7)) << 4) + (byte & 15)) = q8;
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");   // the queries are read by wgmma (async proxy)
#if STAG < NWG
        mbar_arrive(&sm.qbar);
#endif
    }
    if (n_u >= t0 && n_u < t0 + 64 && w == 0) {
        // the new token (window index n_u): lane -> KV head kh = lane >> 4, dims 4 (lane & 15) .. + 3 of its K and V;
        // normalized + RoPE'd (K), E4M3 at the cache scales, into the tile row and the cache row cache_loc[b]
        const int kh = lane >> 4, d4 = 4 * (lane & 15);
        const u16* ksrc = P.qkv + (size_t)b * QKVW + (size_t)(P.HQ + 2 * hp + kh) * D + d4;
        const uint2 kr = *reinterpret_cast<const uint2*>(ksrc);
        const uint2 vr = *reinterpret_cast<const uint2*>(ksrc + P.HKV * D);
        const long long crow = P.cache_loc[b];
        float kx[4] = {bf16_to_f(kr.x & 0xffff), bf16_to_f(kr.x >> 16), bf16_to_f(kr.y & 0xffff), bf16_to_f(kr.y >> 16)};
        float ss = kx[0] * kx[0] + kx[1] * kx[1] + kx[2] * kx[2] + kx[3] * kx[3];
        ss += __shfl_xor_sync(0xffffffff, ss, 1);
        ss += __shfl_xor_sync(0xffffffff, ss, 2);
        ss += __shfl_xor_sync(0xffffffff, ss, 4);
        ss += __shfl_xor_sync(0xffffffff, ss, 8);
        const float rs = rsqrtf(ss / D + 1e-5f);
#pragma unroll
        for (int e = 0; e < 4; ++e) kx[e] *= rs;
        if (P.has_rope) {
            const float2 fr2 = *reinterpret_cast<const float2*>(P.inv_freq + d4 / 2);
            const float fr[2] = {fr2.x, fr2.y};
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                float cs_, sn_; cos_sin((float)seq * fr[e], cs_, sn_);
                const float y0 = kx[2 * e] * cs_ - kx[2 * e + 1] * sn_, y1 = kx[2 * e] * sn_ + kx[2 * e + 1] * cs_;
                kx[2 * e] = y0; kx[2 * e + 1] = y1;
            }
        }
        const float ik = 1.f / kscale, iv = 1.f / vscale;
        const u32 k8 = (u32)f2e4m3x2(kx[0] * ik, kx[1] * ik) | ((u32)f2e4m3x2(kx[2] * ik, kx[3] * ik) << 16);
        const u32 v8 = (u32)f2e4m3x2(bf16_to_f(vr.x & 0xffff) * iv, bf16_to_f(vr.x >> 16) * iv)
                     | ((u32)f2e4m3x2(bf16_to_f(vr.y & 0xffff) * iv, bf16_to_f(vr.y >> 16) * iv) << 16);
        const int rr = n_u - t0, byte = kh * 64 + d4;
        const u32 so = rr * 128 + (((byte >> 4) ^ (rr & 7)) << 4) + (byte & 15);
        *reinterpret_cast<u32*>(W.k + so) = k8;
        *reinterpret_cast<u32*>(W.v + so) = v8;
        *reinterpret_cast<u32*>(P.k_cache + crow * (P.HKV * D) + hp * 2 * D + byte) = k8;
        *reinterpret_cast<u32*>(P.v_cache + crow * (P.HKV * D) + hp * 2 * D + byte) = v8;
    }
#if STAG < NWG
    asm volatile("cp.async.wait_group 1;\n" ::: "memory");
    if (wgi + STAG < NWG && w < GATEW) mbar_arrive(&sm.wg[wgi + STAG].gate);   // the tile landed: release warpgroup wgi + STAG
    if (nvalid > 0) mbar_wait(&sm.qbar, 0);
#else
    __syncthreads();                               // Qbd ready
#endif
    float o[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    if (nvalid > 0) {
        asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        wg_bar(1 + wgi);
        u32 va[2][2][4];
        // S^T = K Q^T per KV head h: K dims 64 h .. 64 h + 63 (k-steps 2h, 2h+1) against Q rows 8h .. 8h + 7
        float s[8];
        const u64 kd = desc_sw128(smem_u32(W.k)), qd = desc_sw128(smem_u32(sm.q)), qd1 = desc_sw128(smem_u32(sm.q) + 1024);
        wgmma_fence();
        wgmma_s8(s[0], s[1], s[2], s[3], kd, qd, 0);
        wgmma_s8(s[4], s[5], s[6], s[7], kd + 4, qd1 + 4, 0);
        wgmma_s8(s[0], s[1], s[2], s[3], kd + 2, qd + 2, 1);
        wgmma_s8(s[4], s[5], s[6], s[7], kd + 6, qd1 + 6, 1);
        wgmma_commit();
        wgmma_wait<0>();
        // tokens rA = 16 w + g (s[0, 1, 4, 5]) and rB = rA + 8 (s[2, 3, 6, 7]); query rows 2cq, 2cq+1, 8+2cq, 9+2cq
        const int rA = 16 * w + g;
        if (nvalid < 64) {
            if (rA >= nvalid) { s[0] = s[1] = s[4] = s[5] = -INFINITY; }
            if (rA + 8 >= nvalid) { s[2] = s[3] = s[6] = s[7] = -INFINITY; }
        }
        float mq[4] = {fmaxf(s[0], s[2]), fmaxf(s[1], s[3]), fmaxf(s[4], s[6]), fmaxf(s[5], s[7])};
#pragma unroll
        for (int x = 4; x < 32; x <<= 1)
#pragma unroll
            for (int i = 0; i < 4; ++i) mq[i] = fmaxf(mq[i], __shfl_xor_sync(0xffffffff, mq[i], x));
        if (g == 0) { W.mx[w][2 * cq] = mq[0]; W.mx[w][2 * cq + 1] = mq[1]; W.mx[w][8 + 2 * cq] = mq[2]; W.mx[w][9 + 2 * cq] = mq[3]; }
        wg_bar(1 + wgi);
        float m4[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int qr = (i >> 1) * 8 + 2 * cq + (i & 1);
            m4[i] = f * fmaxf(fmaxf(W.mx[0][qr], W.mx[1][qr]), fmaxf(W.mx[2][qr], W.mx[3][qr]));
        }
        float p[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) p[e] = ex2(fmaf(s[e], f, PSH - m4[(e >> 2) * 2 + (e & 1)]));
        unsigned char* pb = W.pt + (w >> 1) * 256 + (w & 1) * 128 + 2 * g;
        *reinterpret_cast<u16*>(pb + (2 * cq) * 16) = f2e4m3x2(p[0], p[2]);
        *reinterpret_cast<u16*>(pb + (2 * cq + 1) * 16) = f2e4m3x2(p[1], p[3]);
        *reinterpret_cast<u16*>(pb + 512 + (2 * cq) * 16) = f2e4m3x2(p[4], p[6]);
        *reinterpret_cast<u16*>(pb + 512 + (2 * cq + 1) * 16) = f2e4m3x2(p[5], p[7]);
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        wg_bar(1 + wgi);
        // V^T fragments (A of the P V wgmmas): warp w takes dims 16 w .. 16 w + 15 of head h; A row g <-> dim 2 g,
        // row g + 8 <-> dim 2 g + 1; k position 16 j + 2 r + e (k-step-local) <-> token 16 j + r + 8 e
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int rr = 32 * ks + 8 * (lane >> 3) + (lane & 7);
                u32 x0, x1, x2, x3;
                ldsm_x4_t(x0, x1, x2, x3, smem_u32(W.v) + rr * 128 + (((4 * h + w) ^ (rr & 7)) << 4));
                va[h][ks][0] = prmt(x0, x1, 0x6240); va[h][ks][1] = prmt(x0, x1, 0x7351);
                va[h][ks][2] = prmt(x2, x3, 0x6240); va[h][ks][3] = prmt(x2, x3, 0x7351);
            }
        const u32 ptb = smem_u32(W.pt);
        wgmma_fence();
        wgmma_o8(o[0], va[0][0], desc_noswz(ptb, 128, 256), 0);
        wgmma_o8(o[0], va[0][1], desc_noswz(ptb + 256, 128, 256), 1);
        wgmma_o8(o[1], va[1][0], desc_noswz(ptb + 512, 128, 256), 0);
        wgmma_o8(o[1], va[1][1], desc_noswz(ptb + 768, 128, 256), 1);
        wgmma_commit();
        float lq[4] = {p[0] + p[2], p[1] + p[3], p[4] + p[6], p[5] + p[7]};
#pragma unroll
        for (int x = 4; x < 32; x <<= 1)
#pragma unroll
            for (int i = 0; i < 4; ++i) lq[i] += __shfl_xor_sync(0xffffffff, lq[i], x);
        wgmma_wait<0>();
        // o[h][0] = (dim 16w+2g, row 8h+2cq), o[h][1] = (16w+2g, 8h+2cq+1), o[h][2] = (16w+2g+1, 8h+2cq),
        // o[h][3] = (16w+2g+1, 8h+2cq+1); m4 / lq index i = 2h + (row & 1)
        int oor;
        {
            const bool bad = !(m4[0] >= -AM_LIM && m4[0] <= AM_LIM && m4[1] >= -AM_LIM && m4[1] <= AM_LIM &&
                               m4[2] >= -AM_LIM && m4[2] <= AM_LIM && m4[3] >= -AM_LIM && m4[3] <= AM_LIM);
            oor = __any_sync(0xffffffff, bad);   // each warp holds all 16 rows' maxima (lanes cq = 0..3): warpgroup-uniform
        }
        if (!oor) {
            // fixed reference: O and l scaled by 2^(m - PSH) (exact powers of two), into this warpgroup's buffer
            float cf[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) cf[i] = ex2(m4[i] - PSH);
            float* mb = reinterpret_cast<float*>(W.k);
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const float c0 = cf[2 * h] * vscale, c1 = cf[2 * h + 1] * vscale;
                *reinterpret_cast<float2*>(mb + (8 * h + 2 * cq) * 64 + 16 * w + 2 * g) = make_float2(o[h][0] * c0, o[h][2] * c0);
                *reinterpret_cast<float2*>(mb + (8 * h + 2 * cq + 1) * 64 + 16 * w + 2 * g) = make_float2(o[h][1] * c1, o[h][3] * c1);
            }
            if (g == 0) {
                W.lw[w][2 * cq] = lq[0] * cf[0]; W.lw[w][2 * cq + 1] = lq[1] * cf[1];
                W.lw[w][8 + 2 * cq] = lq[2] * cf[2]; W.lw[w][9 + 2 * cq] = lq[3] * cf[3];
            }
            if (t == 0) W.contrib = 1;
        } else {
            // exact partial of this warpgroup's tile: slot c * NWG + wgi (normalized O, LSE), merged by the epilogue
            if (g == 0) { W.lw[w][2 * cq] = lq[0]; W.lw[w][2 * cq + 1] = lq[1]; W.lw[w][8 + 2 * cq] = lq[2]; W.lw[w][9 + 2 * cq] = lq[3]; }
            wg_bar(1 + wgi);
            const int slot = c * NWG + wgi;
            float Lr[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int qr = (i >> 1) * 8 + 2 * cq + (i & 1);
                Lr[i] = W.lw[0][qr] + W.lw[1][qr] + W.lw[2][qr] + W.lw[3][qr];
            }
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const float i0 = vscale / Lr[2 * h], i1 = vscale / Lr[2 * h + 1];
                float* d0p = P.po + ((size_t)slot * 16 + 8 * h + 2 * cq) * D + 16 * w + 2 * g;
                *reinterpret_cast<float2*>(d0p) = make_float2(o[h][0] * i0, o[h][2] * i0);
                *reinterpret_cast<float2*>(d0p + D) = make_float2(o[h][1] * i1, o[h][3] * i1);
            }
            if (w == 0 && g == 0) {
#pragma unroll
                for (int i = 0; i < 4; ++i) P.plse[(size_t)slot * 16 + (i >> 1) * 8 + 2 * cq + (i & 1)] = m4[i] - PSH + log2f(Lr[i]);
            }
            if (t == 0) { P.afb[slot] = 1; atomicAdd(&P.acnt[P.acnt_off + u], 1); W.contrib = 0; }
        }
    } else if (t == 0) {
        W.contrib = 0;
    }
    __syncthreads();
    // ---- the CTA's accumulator into the unit's (L2 reductions): thread e < 256 -> row e >> 4, dims 4 (e & 15) .. + 3
    for (int e = tid; e < 256; e += NWG * 128) {
        const int qr = e >> 4, d0 = 4 * (e & 15);
        float4 x = make_float4(0.f, 0.f, 0.f, 0.f);
        float lsum = 0.f;
        int any = 0;
#pragma unroll
        for (int k = 0; k < NWG; ++k) {
            if (sm.wg[k].contrib) {
                const float4 y = *reinterpret_cast<const float4*>(reinterpret_cast<const float*>(sm.wg[k].k) + qr * 64 + d0);
                x.x += y.x; x.y += y.y; x.z += y.z; x.w += y.w;
                if ((e & 15) == 0) lsum += sm.wg[k].lw[0][qr] + sm.wg[k].lw[1][qr] + sm.wg[k].lw[2][qr] + sm.wg[k].lw[3][qr];
                any = 1;
            }
        }
        if (any) {
            red_add_v4(P.acc + ((size_t)u * 16 + qr) * 64 + d0, x.x, x.y, x.z, x.w);
            if ((e & 15) == 0) red_add_f(P.accl + u * 16 + qr, lsum);
        }
    }
}

// Epilogue (PDL-launched after narrow_wg): unit u = blockIdx.x, thread t -> row t / 8, dims 8 (t % 8) .. + 7:
// accumulator / l (+ the rare fallback slots, LSE-merged), RMSNorm, gate, BF16 out; resets the unit's accumulator,
// flags and fallback count for the next call.
extern "C" __global__ void __launch_bounds__(128) dwg_epilogue(Params P) {
    const int u = blockIdx.x, t = threadIdx.x, row = t >> 3, d0 = (t & 7) * 8;
    const int G = 8, NHP = P.HKV / 2, QKVW = (2 * P.HQ + 2 * P.HKV) * D;
    const int b = u / NHP, hp = u % NHP;
    const int head = hp * 2 * G + row;
    const uint4 graw = *reinterpret_cast<const uint4*>(P.qkv + (size_t)b * QKVW + (size_t)(P.HQ + 2 * P.HKV) * D + (size_t)head * D + d0);
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
    dwg_epi(P, u, t, graw);
}
'''


# ---------------- decode sliding layers, batch >= 3: one-shot FP8-wgmma tiles, staggered gathers ----------------
DWG_ON = 1
DWG_MIN_BATCH = 3
DWG_MAX_UNITS = 64     # (request, KV pair) units; beyond: the generic path
DWG_NWG = 0            # experiments: warpgroups per CTA (0: _dwg_plan)
DWG_STAG = 16          # experiments (with DWG_NWG): stagger distance; >= DWG_NWG: off


def _dwg_plan(units, window):
    """(warpgroups per CTA, CTAs per unit, stagger distance) from shapes only, or None (generic path)."""
    nt = -(-window // 64)
    if units > DWG_MAX_UNITS and not DWG_NWG:
        return None
    nwg, stag = DWG_NWG, DWG_STAG
    if not nwg:
        # (H100 judge-style A/B, decode sliding batch 3-40) one 64-token tile per CTA while the tiles fit about one per SM;
        # otherwise warpgroup k issues its gathers once warpgroup k - stag's K rows landed (the SM's tiles land in two
        # waves; the first wave's compute overlaps the second's transfer): 4 warpgroups x stag 2 for 9-16 units (one CTA
        # per SM at batch 16), else 2 x stag 1 (up to four CTAs per SM at batch 32)
        if units * nt <= 128:
            nwg, stag = 1, 16
        elif 8 < units <= 16:
            nwg, stag = 4, 2
        else:
            nwg, stag = 2, 1
    return nwg, -(-nt // nwg), stag


def _dwg_ws(units, nslot, device):
    """Reduction accumulator, row sums and fallback counters (zero; every call's epilogue leaves them zeroed) and the
    fallback slots (nslot = warpgroup slots per unit)."""
    key = ("dwg", units, nslot, device)
    ws = _CACHE.get(key)
    if ws is None:
        ws = _CACHE[key] = (torch.zeros((units, 16, 64), dtype=torch.float32, device=device),
                            torch.zeros((units, 16), dtype=torch.float32, device=device),
                            torch.zeros((units,), dtype=torch.int32, device=device),
                            torch.zeros((units * nslot,), dtype=torch.int32, device=device),
                            torch.empty((units * nslot, 16, 64), dtype=torch.float32, device=device),
                            torch.empty((units * nslot, 16), dtype=torch.float32, device=device))
    return ws


def _cudwg(data, cfg, out, invf):
    batch, hq, hkv = cfg["batch"], cfg["num_q_heads"], cfg["num_kv_heads"]
    qkv = data["qkv"]
    pt = data["page_table"]
    device = qkv.device
    units = batch * hkv // 2
    nwg, s, stag = _dwg_plan(units, cfg["window"])
    acc, accl, acnt, afb, po, plse = _dwg_ws(units, s * nwg, device)
    defs = (f"NWG={nwg}", f"PAGE1={1 if cfg['page_size'] == 1 else 0}") + ((f"STAG={stag}",) if stag < nwg else ())
    spec = _struct_spec(cfg) + (("S", s), ("pt_stride", pt.stride(0)))
    defs = defs + ("STRUCT_" + "_".join(str(int(x)) for _, x in spec),)
    fn = _cu_function(CUDA_DWG_SRC, "narrow_wg", defs, spec)
    smem = nwg * 18432 + 2048 + 1024 + 64
    key = ("smemattr_dwg",) + defs
    if key not in _CU:
        _ck(_cu.cuFuncSetAttribute(fn, _cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem))
        _CU[key] = True
    pr = _NarrowParams(qkv.data_ptr(), data["seq_lens"].data_ptr(), data["cache_loc"].data_ptr(), pt.data_ptr(),
                       data["k_cache"].data_ptr(), data["v_cache"].data_ptr(), data["k_scale"].data_ptr(),
                       data["v_scale"].data_ptr(), invf.data_ptr(), po.data_ptr(), plse.data_ptr(), pt.stride(0),
                       cfg["qk_scale_factor"] * cfg["sm_scale"] * LOG2E, 1, hq, hkv, cfg["page_size"], cfg["window"],
                       1 if cfg["rope_theta"] else 0, s, 0)
    pr.acc, pr.accl, pr.acnt, pr.afb, pr.aout = acc.data_ptr(), accl.data_ptr(), acnt.data_ptr(), afb.data_ptr(), out.data_ptr()
    pr.acnt_off = 0
    stream = torch.cuda.current_stream().cuda_stream
    _launch(fn, units * s, nwg * 128, smem, pr, stream)
    efn = _cu_function(CUDA_DWG_SRC, "dwg_epilogue", defs, spec)
    _launch_pdl(efn, units, 128, 0, pr, stream)
    return out


_DWG_ORIG = kernel_fn


def kernel_fn(data):
    cfg = data["config"]
    if (DWG_ON and cfg["q_len"] == 1 and cfg["window"] > 0 and cfg["batch"] >= DWG_MIN_BATCH
            and cfg["num_q_heads"] == 8 * cfg["num_kv_heads"] and cfg["head_dim"] == 64 and cfg["num_kv_heads"] % 2 == 0
            and _dwg_plan(cfg["batch"] * cfg["num_kv_heads"] // 2, cfg["window"]) is not None):
        out = torch.empty((cfg["batch"], 1, cfg["num_q_heads"] * 64), dtype=torch.bfloat16, device=data["qkv"].device)
        theta = cfg["rope_theta"]
        invf = _inv_freq(theta if theta else 10000.0, 64, data["qkv"].device)
        return _cudwg(data, cfg, out, invf)
    return _DWG_ORIG(data)
