# okc: problem=muse_decode_layer
"""One Muse Spark Open decoder layer (TP8/EP8, one GPU) for H200.

The big operators reuse the component agents' kernels (sections below, copied from /peers with a few top-level names
prefixed): attention with the QK-norm, RoPE and cache write fused in (section attn), the routed experts as one
persistent NVFP4 W4A16 kernel (section moe), and the dense projections and router (section proj). The layer code at
the end adds the glue between them: the post-attention boundary (post-norm, residual gate, pre-FFN norm), the routing
(sigmoid, biased top-8, renormalized weights) with the pre-expert norm, and the post-FFN boundary with the next
layer's pre-attention norm.
"""

from typing import TypedDict

import torch
import triton
import triton.language as tl


class Weights(TypedDict):
    qkv_gate: torch.Tensor            # bfloat16 [2304, 8192]: q 16x64, k 2x64, v 2x64, output gate 16x64
    o: torch.Tensor                   # bfloat16 [8192, 1024]
    attn_residual_gate: torch.Tensor  # bfloat16 [8192], the post-attention residual gate's weight
    pre_ffn_norm: torch.Tensor        # bfloat16 [8192] (applied as 1 + w)
    router: torch.Tensor              # float32 [256, 8192]
    router_bias: torch.Tensor         # float32 [256], added to the scores only to choose experts
    pooler: torch.Tensor              # bfloat16 [4096, 8192]
    pre_expert_norm: torch.Tensor     # bfloat16 [4096] (applied as 1 + w)
    w13: torch.Tensor                 # uint8 [32, 8192, 2048]: this GPU's experts, gate then up rows, packed E2M1
    w13_sf: torch.Tensor              # float8_e4m3fn [32, 8192, 256]
    w13_gs: torch.Tensor              # float32 [32]
    w2: torch.Tensor                  # uint8 [32, 4096, 2048]
    w2_sf: torch.Tensor               # float8_e4m3fn [32, 4096, 256]
    w2_gs: torch.Tensor               # float32 [32]
    post_expert_norm: torch.Tensor    # bfloat16 [4096] (applied as 1 + w, before normalizing)
    unpooler: torch.Tensor            # bfloat16 [8192, 4096]; up to 8 tokens only rows 0-1023 (this GPU's slice)
    post_ffn_norm: torch.Tensor       # bfloat16 [8192] (applied as 1 + w, before normalizing)
    ffn_residual_gate: torch.Tensor   # bfloat16 [8192]
    next_pre_attn_norm: torch.Tensor  # bfloat16 [8192], the next layer's input norm (applied as 1 + w)


class Config(TypedDict):
    batch: int            # B sequences
    q_len: int            # L: 1 for decode, 8 for a verify block (causal inside it)
    tokens: int           # T = B * L, request-major
    hidden: int           # 8192
    num_q_heads: int      # 16 per GPU under TP8
    num_kv_heads: int     # 2
    head_dim: int         # 64
    page_size: int        # 1 in the scored cases, 64 in some tests
    window: int           # 2048 on sliding-window layers; 0 = all
    rope_theta: float     # 500000 on sliding-window layers (interleaved RoPE); 0 = no RoPE
    qk_scale_factor: float
    sm_scale: float       # 1/8
    kv_scale: float       # the cache scales' value
    n_experts: int        # 256
    top_k: int            # 8
    local_experts: int    # 32


class Inputs(TypedDict):
    stream: torch.Tensor      # float32 [T, 8192], the residual stream
    attn_input: torch.Tensor  # bfloat16 [T, 8192], the normalized stream
    k_cache: torch.Tensor     # float8_e4m3fn [pages, page_size, 2, 64], written in place
    v_cache: torch.Tensor     # float8_e4m3fn [pages, page_size, 2, 64], written in place
    positions: torch.Tensor   # int64 [T]
    cache_loc: torch.Tensor   # int64 [T]
    cache_seqlens: torch.Tensor  # int32 [B], seq_lens + L
    cu_seqlens_q: torch.Tensor   # int32 [B+1]
    scheduler_metadata: torch.Tensor | None
    k_scale: torch.Tensor     # float32 []
    v_scale: torch.Tensor     # float32 []
    page_table: torch.Tensor  # int32 [B, max_pages]
    seq_lens: torch.Tensor    # int32 [B]
    local_start: torch.Tensor # int32 [1]
    config: Config


# ====================================================================================================
# section attn (from /peers, names ['Config', 'Inputs', 'PLAN', 'Weights', '_forward', 'kernel_fn', 'prepare'] prefixed _A_)
# comments stripped to fit the 1,000,000-byte limit; commented original: /peers snapshot (/peers/muse_attention_decode/submission.py)
# ====================================================================================================
""

import ctypes
from typing import TypedDict

import torch
import triton
import triton.language as tl
from cuda.bindings import driver as _cu, nvrtc as _nvrtc
from triton.language.extra.cuda import libdevice


class _A_Config(TypedDict):
    batch: int
    q_len: int
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    page_size: int
    window: int
    rope_theta: float
    qk_scale_factor: float
    sm_scale: float
    kv_scale: float


class _A_Inputs(TypedDict):
    qkv: torch.Tensor
    positions: torch.Tensor
    cache_loc: torch.Tensor
    cache_seqlens: torch.Tensor
    cu_seqlens_q: torch.Tensor
    scheduler_metadata: torch.Tensor | None
    k_cache: torch.Tensor
    v_cache: torch.Tensor
    k_scale: torch.Tensor
    v_scale: torch.Tensor
    page_table: torch.Tensor
    seq_lens: torch.Tensor
    config: _A_Config


LOG2E = 1.4426950408889634


@triton.jit
def _cos_sin(ang):
    ""
    k = libdevice.rint(ang * 0.15915494309189535)
    r = tl.fma(k, -6.28125, ang)
    r = tl.fma(k, -0.0019353071693331003, r)
    r = tl.fma(k, -1.0253131677018246e-11, r)
    return libdevice.fast_cosf(r), libdevice.fast_sinf(r)


@triton.jit
def _merge_rows(po_ptr, plse_ptr, slot0, nslot, rows, MP: tl.constexpr, D: tl.constexpr, SB: tl.constexpr):
    ""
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
    ""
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
def _merge_and_gate(po_ptr, plse_ptr, qkv_ptr, out_ptr, slot0, nslot, b, hp, rows, gate,
                    L: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr,
                    M: tl.constexpr, SB: tl.constexpr):
    ""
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
    ""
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
           NEWW: tl.constexpr = 1):
    ""
    uidx = tl.arange(0, UB)
    umask = uidx < U
    seqv = tl.load(seq_lens_ptr + uidx // NHP, mask=umask, other=0)
    if WINDOW > 0:
        lov = tl.maximum(seqv - WINDOW + 1, 0)
    else:
        lov = seqv * 0
    nv = tl.where(umask, seqv - lov + NEWW, 0)
    cum = tl.cumsum(nv, 0)
    total = tl.sum(nv, 0)
    per = tl.cdiv(total, P)
    return uidx, seqv, lov, nv, cum - nv, per, total


@triton.jit
def _ex2h(x):
    ""
    return tl.inline_asm_elementwise("ex2.approx.f16x2 $0, $1;", "=r,r", [x], dtype=tl.float16, is_pure=True, pack=2)


@triton.jit
def _softmax_tile(s, ks, m_i, l_i, MASKED: tl.constexpr, EX2H: tl.constexpr):
    ""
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
        l_new = l_i * alpha + tl.sum(p, 1).to(tl.float32)
    else:
        pf = tl.exp2(x)
        l_new = l_i * alpha + tl.sum(pf, 1)
        p = pf.to(tl.float16)
    return p, m_new, alpha, l_new


@triton.jit
def _nunits(seq_lens_ptr, U: tl.constexpr, UB: tl.constexpr, L: tl.constexpr, NHP: tl.constexpr,
            WINDOW: tl.constexpr, P: tl.constexpr, NEWW: tl.constexpr = 1):
    ""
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
    ""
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
    ""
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
        tl.extra.cuda.gdc_launch_dependents()
    _merge_narrow(po_ptr, plse_ptr, qkv_ptr, out_ptr, u + first, nslot, u // (L * NHP), (u // NHP) % L, u % NHP,
                  rows, gate, L, HQ, HKV, D, SB)


@triton.jit
def _wide_q(qkv_ptr, invf_ptr, b, seq, head0, qscale,
            L: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr, M: tl.constexpr,
            HAS_ROPE: tl.constexpr, QFP8: tl.constexpr):
    ""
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
    ""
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
    ""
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
        end = tl.minimum(lo + (seg_end - u_start), seq)
        q0 = _wide_q(qkv_ptr, invf_ptr, b, seq, hp * 2 * G, qscale, L, HQ, HKV, D, M, HAS_ROPE, QFP8)
        q1 = _wide_q(qkv_ptr, invf_ptr, b, seq, (hp * 2 + 1) * G, qscale, L, HQ, HKV, D, M, HAS_ROPE, QFP8)
        m0 = tl.full([M], float("-inf"), tl.float32)
        l0 = tl.zeros([M], tl.float32)
        a0 = tl.zeros([M, D], tl.float32)
        m1 = tl.full([M], float("-inf"), tl.float32)
        l1 = tl.zeros([M], tl.float32)
        a1 = tl.zeros([M, D], tl.float32)
        col0 = hp * 2 * D + d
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
                       MR: tl.constexpr, SB: tl.constexpr, PDL: tl.constexpr, NEWW: tl.constexpr = 1):
    NHP: tl.constexpr = HKV // 2
    M: tl.constexpr = (HQ // HKV) * L
    u = tl.program_id(0)
    uidx, seqv, lov, nv, startv, per, total = _units(seq_lens_ptr, U, UB, NHP, WINDOW, P, NEWW)
    u_start = tl.sum(tl.where(uidx == u, startv, 0), 0)
    u_n = tl.sum(tl.where(uidx == u, nv, 0), 0)
    first = u_start // per
    nslot = (u_start + u_n - 1) // per - first + 1
    rows = tl.program_id(1) * MR + tl.arange(0, MR)
    gate = _wide_gate(qkv_ptr, u // NHP, u % NHP, rows, L, HQ, HKV, D, M)
    if PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    _merge_and_gate(po_ptr, plse_ptr, qkv_ptr, out_ptr, u + first, nslot, u // NHP, u % NHP, rows, gate,
                    L, HQ, HKV, D, M, SB)


@triton.jit
def _kv_tile(pt_ptr, kc_ptr, vc_ptr, b, pt_stride, t, tmask, col0, HKV: tl.constexpr, D: tl.constexpr,
             PAGE: tl.constexpr, MASKED: tl.constexpr):
    ""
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
    ""
    G: tl.constexpr = HQ // HKV
    M: tl.constexpr = 2 * G
    C: tl.constexpr = 2 * D
    NHP: tl.constexpr = HKV // 2
    QKVW: tl.constexpr = (2 * HQ + 2 * HKV) * D
    if PDL:
        tl.extra.cuda.gdc_launch_dependents()
    c = tl.program_id(0)
    SN: tl.constexpr = S + SEPNEW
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
    seq = tl.load(seq_lens_ptr + b)
    qmask = r_kv[:, None] == c_kv[None, :]
    q_off = (b * L + j) * QKVW + (hp * M + rows)[:, None] * D + c_d[None, :]
    qf = tl.load(qkv_ptr + q_off, mask=qmask, other=0.0).to(tl.float32)
    if HAS_ROPE:
        invf2 = tl.load(invf_ptr + tl.arange(0, D // 2))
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
                kn3 = tl.reshape(kn.to(tl.float32), [NB_NEW, 2, D])
                krs = tl.rsqrt(tl.sum(kn3 * kn3, 2) / D + 1e-5)
                knf = tl.reshape(kn3 * krs[:, :, None], [NB_NEW, C])
                if HAS_ROPE:
                    csn, snn = _cos_sin((seq + i).to(tl.float32)[:, None] * invf2[None, :])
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
                kn3 = tl.reshape(kn.to(tl.float32), [NB_NEW, 2, D])
                krs = tl.rsqrt(tl.sum(kn3 * kn3, 2) / D + 1e-5)
                knf = tl.reshape(kn3 * krs[:, :, None], [NB_NEW, C])
                if HAS_ROPE:
                    csn, snn = _cos_sin((seq + i).to(tl.float32)[:, None] * invf2[None, :])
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
        tl.extra.cuda.gdc_launch_dependents()
    o = _merge_rows(po_ptr, plse_ptr, u * (S + SEPNEW), nslot, rows, M, D, SB)
    o = o * tl.rsqrt(tl.sum(o * o, 1) / D + 1e-5)[:, None]
    o = o * tl.sigmoid(gate)
    tl.store(out_ptr + tok * (HQ * D) + head[:, None] * D + d[None, :], o.to(tl.bfloat16))


CUDA_WS2_SRC = r'''
#define INFINITY __int_as_float(0x7f800000)
typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;

#ifndef NST
#define NST 4
#endif
#define BN 64
#define NPW 4
#ifndef NCW
#define NCW 2
#endif
#define VDB 1
#ifndef FP8PV
#define FP8PV (NCW == 2)
#endif
#define NACC (FP8PV ? 36 : 32)
#if FP8PV
#define PSH 8.f
#else
#define PSH 0.f
#endif
#ifndef HOIST
#define HOIST 0
#endif
#ifndef CREG
#define CREG 104
#endif
#ifndef PREG
#define PREG 32
#endif
#define D 64

struct Params {
	const u16* qkv;
	const int* seq_lens;
	const long long* cache_loc;
	const int* page_table;
	unsigned char* k_cache;
	unsigned char* v_cache;
	const float* k_scale;
	const float* v_scale;
	const float* inv_freq;
	float* po;
	float* plse;
	int pt_stride;
	float qscale;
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

__device__ __forceinline__ u64 desc_encode(u32 x) { return (u64)((x & 0x3FFFF) >> 4); }
__device__ __forceinline__ u64 make_desc_sw128(u32 addr) {
	return desc_encode(addr) | (desc_encode(16) << 16) | (desc_encode(1024) << 32) | (1ull << 62);
}

__device__ __forceinline__ void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void wgmma_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory"); }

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
__device__ __forceinline__ void wgmma_qk16(float (&d)[8], const u32 (&a)[4], u64 desc, int scale_d) {
	asm volatile(
	"{\n.reg .pred p;\nsetp.ne.b32 p, %13, 0;\n"
	"wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 "
	"{%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, p, 1, 1;\n}\n"
	: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
	: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
}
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

#define KH 4096
#define VH (BN * 64 + 64)
#if FP8PV
#define VTB (72 * 64)
struct WGSmem {
	alignas(1024) unsigned char q[64 * 64];
	alignas(1024) unsigned char vt[VTB];
};
#else
struct WGSmem {
	alignas(1024) u16 v16[VDB][BN * 64];
};
#endif


__device__ __forceinline__ u32 ksw_off(int r, int chunk) { return r * 64 + ((chunk ^ ((r >> 1) & 3)) << 4); }
__device__ __forceinline__ u64 make_desc_sw64(u32 addr) {
	return desc_encode(addr) | (desc_encode(16) << 16) | (desc_encode(512) << 32) | (2ull << 62);
}
__device__ __forceinline__ u32 v16_off(int tok, int chunk) { return tok * 128 + ((chunk ^ (tok & 7)) << 4); }

struct Soft { float m[2]; float l[2]; };

__device__ __forceinline__ void softmax_tile(float (&s)[32], Soft& st, float (&o)[NACC], float f, u32 (&pa)[4][4]) {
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
		pa[j >> 1][(j & 1) * 2 + 0] = f2_to_f16x2(p0, p1);
		pa[j >> 1][(j & 1) * 2 + 1] = f2_to_f16x2(p2, p3);
	}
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
	uint2 q_raw[2][2][2];
	uint4 nk_raw = make_uint4(0, 0, 0, 0), nv_raw = make_uint4(0, 0, 0, 0);
	long long n_row = 0;
	float ifq[2][2][2], ifn[4];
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

	const int wgi = tid >> 7, wg = wgi & 1, par = wgi >> 1;
	if (wg == 1) wpp_arrive(par, 1);
	const int t = tid & 127;
	const int warp = t >> 5, lane = t & 31;
	WGSmem& W = sm.wg[wgi];
	const int kvh = hp * 2 + wg;
	const float ks = *P.k_scale, vs = *P.v_scale;
	const float f = ks * P.qscale;
	const int r0 = warp * 16 + (lane >> 2), r1 = r0 + 8;
	const int cq = (lane & 3) * 4;
#if FP8PV
	{
		u32 qa[2][4];
#else
	u32 qa[2][4];
	{
#endif

		float qv[2][16];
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
		wg_bar(1 + wgi);
#endif
	}
#if FP8PV
	const u64 qd = ((u64)((512u >> 4) | (2u << 30)) << 32) | ((smem_u32(W.q) & 0x3FFFF) >> 4 | (1u << 16));
#endif

	float o[NACC];
#pragma unroll
	for (int i = 0; i < NACC; ++i) o[i] = 0.f;
	Soft st; st.m[0] = st.m[1] = -INFINITY; st.l[0] = st.l[1] = 0.f;
	const int j0 = r0 / G, j1 = r1 / G;
	const int cc = (lane & 3) * 2;

	if (sl == 0 && par == 0) {
#if FP8PV
		unsigned char* vn16 = W.vt;
#else
		unsigned char* vn16 = reinterpret_cast<unsigned char*>(W.v16[VDB - 1]);
#endif

		unsigned char* kn = vn16 + 2048;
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
#if FP8PV
		wgmma_qk16_ss(s16, qd, make_desc_sw64(kb), 0);
		wgmma_qk16_ss(s16, qd + 2, make_desc_sw64(kb + 32), 1);
#else
		wgmma_qk16(s16, qa[0], make_desc_sw64(kb), 0);
		wgmma_qk16(s16, qa[1], make_desc_sw64(kb + 32), 1);
#endif

		wgmma_commit();
		wgmma_wait<0>();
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
		wg_bar(1 + wgi);
	}

	const u32 kd_lo0 = ((smem_u32(sm.k[0]) + wg * KH) & 0x3FFFF) >> 4 | (1u << 16);
	const u32 kd_hi = (512u >> 4) | (2u << 30);
#if FP8PV
	const u64 vtd = ((u64)kd_hi << 32) | ((smem_u32(W.vt) & 0x3FFFF) >> 4 | (1u << 16));
	const int lm = lane >> 3, lr = lane & 7;
	const int vrow = (8 * lm + lr) ^ wg;
	const u32 vt_src0 = smem_u32(sm.v[0]) + wg * VH + vrow * 64 + ((warp ^ ((vrow >> 1) & 3)) << 4);
	const int vtdim = 16 * warp + 2 * lr + ((lm & 1) ? (lr < 4) : (lr >= 4));
	const u32 vt_dst0 = smem_u32(W.vt) + vtdim * 64 + (((lm >> 1) ^ ((vtdim >> 1) & 3)) << 4);
	const u32 selA = (lane >> 2) < 4 ? 0x6420u : 0x7531u, selB = selA ^ 0x1111u;
#else
	const u32 vd_lo0 = (smem_u32(W.v16[0]) & 0x3FFFF) >> 4 | (1u << 16);
	const u32 vd_hi = (1024u >> 4) | (1u << 30);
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
			const u32 vsrc = vsrc0 + stg * (2 * VH), vdst = vdst0 + (it % VDB) * (BN * 64 * 2);
#pragma unroll
			for (int q = 0; q < 2; ++q) {
				uint4 raw;
				asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];\n"
							 : "=r"(raw.x), "=r"(raw.y), "=r"(raw.z), "=r"(raw.w) : "r"(vsrc + q * 32 * 64));
				uint4 h0, h1;
				e4m3x4_to_f16x4(raw.x, h0.x, h0.y); e4m3x4_to_f16x4(raw.y, h0.z, h0.w);
				e4m3x4_to_f16x4(raw.z, h1.x, h1.y); e4m3x4_to_f16x4(raw.w, h1.z, h1.w);
				asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};\n"
							 :: "r"(vdst + q * 32 * 128 + voff0), "r"(h0.x), "r"(h0.y), "r"(h0.z), "r"(h0.w) : "memory");
				asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};\n"
							 :: "r"(vdst + q * 32 * 128 + voff1), "r"(h1.x), "r"(h1.y), "r"(h1.z), "r"(h1.w) : "memory");
			}
		}
#endif

		wgmma_wait<0>();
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
	const int M = 8 * L;
	float l0 = st.l[0] + __shfl_xor_sync(0xffffffff, st.l[0], 1);
	l0 += __shfl_xor_sync(0xffffffff, l0, 2);
	float l1 = st.l[1] + __shfl_xor_sync(0xffffffff, st.l[1], 1);
	l1 += __shfl_xor_sync(0xffffffff, l1, 2);
#if FP8PV
	l0 += o[32]; l1 += o[34];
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
#define INFINITY __int_as_float(0x7f800000)
typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;

#ifndef NST
#define NST 4
#endif
#ifndef MINB
#define MINB 2
#endif
#ifndef CREG
#define CREG 104
#endif
#ifndef PREG
#define PREG 32
#endif
#ifndef PSH
#define PSH 8.f
#endif
#define BN 64
#define D 64

struct Params {
	const u16* qkv;
	const int* seq_lens;
	const long long* cache_loc;
	const int* page_table;
	unsigned char* k_cache;
	unsigned char* v_cache;
	const float* k_scale;
	const float* v_scale;
	const float* inv_freq;
	float* po;
	float* plse;
	int pt_stride;
	float qscale;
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

#ifndef EXPSEQ
#define EXPSEQ 0
#endif
__device__ __forceinline__ u32 e4m3_quad(u16 lo, u16 hi) {
	u32 r; asm("mov.b32 %0, {%1, %2};" : "=r"(r) : "h"(lo), "h"(hi)); return r;
}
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
__device__ float4* g_dx;
__device__ uint2* g_dp;
__device__ unsigned int* g_dcnt;
__device__ unsigned int g_dmax;
__device__ unsigned int g_dstride;
#endif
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

__device__ __forceinline__ u64 desc_encode(u32 x) { return (u64)((x & 0x3FFFF) >> 4); }
__device__ __forceinline__ u64 make_desc_sw128(u32 addr) {
	return desc_encode(addr) | (desc_encode(16) << 16) | (desc_encode(1024) << 32) | (1ull << 62);
}

__device__ __forceinline__ void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void wgmma_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory"); }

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
__device__ __forceinline__ void wgmma_qk16(float (&d)[8], const u32 (&a)[4], u64 desc, int scale_d) {
	asm volatile(
	"{\n.reg .pred p;\nsetp.ne.b32 p, %13, 0;\n"
	"wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 "
	"{%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, p, 1, 1;\n}\n"
	: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
	: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
}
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

#define KH 4096
#ifndef NEWW
#define NEWW 1
#endif
#define VH (BN * 64 + 64)
#define VTB (72 * 64)
__device__ __forceinline__ u32 ksw_off(int r, int chunk) { return r * 64 + ((chunk ^ ((r >> 1) & 3)) << 4); }
__device__ __forceinline__ u64 make_desc_sw64(u32 addr) {
	return desc_encode(addr) | (desc_encode(16) << 16) | (desc_encode(512) << 32) | (2ull << 62);
}
__device__ __forceinline__ u32 v16_off(int tok, int chunk) { return tok * 128 + ((chunk ^ (tok & 7)) << 4); }

struct Soft { float m[2]; float l[2]; };

__device__ __forceinline__ void softmax_tile(float (&s)[32], Soft& st, float (&o)[36], float f, u32 (&pa)[4][4]) {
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
		pa[j >> 1][(j & 1) * 2 + 0] = f2_to_f16x2(p0, p1);
		pa[j >> 1][(j & 1) * 2 + 1] = f2_to_f16x2(p2, p3);
	}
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

__device__ __forceinline__ u32 h2_to_e4m3x4(u32 a, u32 b) {
	unsigned short x, y;
	asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(x) : "r"(a));
	asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(y) : "r"(b));
	return (u32)x | ((u32)y << 16);
}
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

__device__ __forceinline__ int unit_seq(const Params& P, int u) { return P.seq_lens[u / (P.HKV / 2)]; }
__device__ __forceinline__ int unit_lo(const Params& P, int seq) { return P.window > 0 ? max(seq - P.window + 1, 0) : 0; }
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
	alignas(1024) unsigned char q[2][64 * 64];
	alignas(1024) unsigned char vt[2][2][VTB];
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
		const int pt_i = tid - 256, pw = pt_i >> 5, l = tid & 31;
		const int rsub = l >> 3, ch = l & 7, hsw = ch >> 2;
		const u32 rowb = P.HKV * D;
		auto bar_prod = [&]() { asm volatile("bar.sync 3, 128;\n" ::: "memory"); };
		int it = 0;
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

	const int wg = tid >> 7;
	if (wg == 1) pp_arrive(1);
	const int t = tid & 127;
	const int warp = t >> 5, lane = t & 31;
	const float ks = *P.k_scale, vs = *P.v_scale;
	const float f = ks * P.qscale;
	const int r0 = warp * 16 + (lane >> 2), r1 = r0 + 8;
	const int j0 = r0 / G, j1 = r1 / G;
	const int cq = (lane & 3) * 4, cc = (lane & 3) * 2;
	const int M = 8 * L;
	const u32 kd_lo0 = ((smem_u32(sm.k[0]) + wg * KH) & 0x3FFFF) >> 4 | (1u << 16);
	const u32 kd_hi = (512u >> 4) | (2u << 30);
	const u64 qd = ((u64)kd_hi << 32) | ((smem_u32(sm.q[wg]) & 0x3FFFF) >> 4 | (1u << 16));
	u16* v16 = reinterpret_cast<u16*>(sm.vt[wg][0]);
	const u64 vtd = ((u64)kd_hi << 32) | ((smem_u32(sm.vt[wg][0]) & 0x3FFFF) >> 4 | (1u << 16));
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
		{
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
		float o[36];
#pragma unroll
		for (int i = 0; i < 36; ++i) o[i] = 0.f;
		Soft st; st.m[0] = st.m[1] = -INFINITY; st.l[0] = st.l[1] = 0.f;

		if (seg_end == ustart + n) {
			unsigned char* vn16 = reinterpret_cast<unsigned char*>(v16);
			unsigned char* kn = vn16 + 2048;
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
			wg_bar(1 + wg);
		}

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

		float l0 = st.l[0] + __shfl_xor_sync(0xffffffff, st.l[0], 1);
		l0 += __shfl_xor_sync(0xffffffff, l0, 2);
		float l1 = st.l[1] + __shfl_xor_sync(0xffffffff, st.l[1], 1);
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
		g = seg_end; ustart += n; ++u;
	}
	if (wg == 0) pp_sync(0);
}
'''

CUDA_WC_SRC = r'''

#define INFINITY __int_as_float(0x7f800000)
typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;

#ifndef NST
#define NST 4
#endif
#ifndef MINB
#define MINB 2
#endif
#ifndef CREG
#define CREG 104
#endif
#ifndef TP2
#define TP2 0
#endif
#ifndef PREG
#define PREG 32
#endif
#ifndef PSH
#define PSH 8.f
#endif
#define BN 64
#define D 64

struct Params {
	const u16* qkv;
	const int* seq_lens;
	const long long* cache_loc;
	const int* page_table;
	unsigned char* k_cache;
	unsigned char* v_cache;
	const float* k_scale;
	const float* v_scale;
	const float* inv_freq;
	float* po;
	float* plse;
	int pt_stride;
	float qscale;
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

#ifndef EXPSEQ
#define EXPSEQ 0
#endif
__device__ __forceinline__ u32 e4m3_quad(u16 lo, u16 hi) {
	u32 r; asm("mov.b32 %0, {%1, %2};" : "=r"(r) : "h"(lo), "h"(hi)); return r;
}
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
__device__ float4* g_dx;
__device__ uint2* g_dp;
__device__ unsigned int* g_dcnt;
__device__ unsigned int g_dmax;
__device__ unsigned int g_dstride;
#endif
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

__device__ __forceinline__ u64 desc_encode(u32 x) { return (u64)((x & 0x3FFFF) >> 4); }
__device__ __forceinline__ u64 make_desc_sw128(u32 addr) {
	return desc_encode(addr) | (desc_encode(16) << 16) | (desc_encode(1024) << 32) | (1ull << 62);
}

__device__ __forceinline__ void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void wgmma_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory"); }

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
__device__ __forceinline__ void wgmma_qk16(float (&d)[8], const u32 (&a)[4], u64 desc, int scale_d) {
	asm volatile(
	"{\n.reg .pred p;\nsetp.ne.b32 p, %13, 0;\n"
	"wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 "
	"{%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, p, 1, 1;\n}\n"
	: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
	: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
}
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

#define KH 4096
#ifndef NEWW
#define NEWW 1
#endif
#define VH (BN * 64 + 64)
#define VTB (72 * 64)
__device__ __forceinline__ u32 ksw_off(int r, int chunk) { return r * 64 + ((chunk ^ ((r >> 1) & 3)) << 4); }
__device__ __forceinline__ u64 make_desc_sw64(u32 addr) {
	return desc_encode(addr) | (desc_encode(16) << 16) | (desc_encode(512) << 32) | (2ull << 62);
}
__device__ __forceinline__ u32 v16_off(int tok, int chunk) { return tok * 128 + ((chunk ^ (tok & 7)) << 4); }

struct Soft { float m[2]; float l[2]; };

__device__ __forceinline__ void softmax_tile(float (&s)[32], Soft& st, float (&o)[36], float f, u32 (&pa)[4][4]) {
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
		pa[j >> 1][(j & 1) * 2 + 0] = f2_to_f16x2(p0, p1);
		pa[j >> 1][(j & 1) * 2 + 1] = f2_to_f16x2(p2, p3);
	}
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

__device__ __forceinline__ u32 h2_to_e4m3x4(u32 a, u32 b) {
	unsigned short x, y;
	asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(x) : "r"(a));
	asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(y) : "r"(b));
	return (u32)x | ((u32)y << 16);
}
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
#pragma unroll
	for (int k = 0; k < 2; ++k)
#pragma unroll
		for (int r = 0; r < 4; ++r) {
			const int j = 4 * k + 2 * (r >> 1), e = (r & 1) * 2;
			p8[k][r] = (u32)f2e4m3x2(s[j * 4 + e], s[j * 4 + e + 1]) | ((u32)f2e4m3x2(s[(j + 1) * 4 + e], s[(j + 1) * 4 + e + 1]) << 16);
		}
}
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

__device__ __forceinline__ int unit_seq(const Params& P, int u) { return P.seq_lens[u / (P.HKV / 2)]; }
__device__ __forceinline__ int unit_lo(const Params& P, int seq) { return P.window > 0 ? max(seq - P.window + 1, 0) : 0; }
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


__device__ __forceinline__ void softexp8x2v(float (&sa)[32], float (&sb)[32], Soft& st, float (&o)[36], float f, u32 (&p8)[4][4], float mx0, float mx1) {
	const float mn0 = fmaxf(st.m[0], mx0 * f), mn1 = fmaxf(st.m[1], mx1 * f);
	if (!__all_sync(0xffffffff, (mn0 == st.m[0]) & (mn1 == st.m[1]))) {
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
	for (int k = 0; k < 2; ++k)
#pragma unroll
		for (int r = 0; r < 4; ++r) {
			const int j = 4 * k + 2 * (r >> 1), e = (r & 1) * 2;
			const float mu = e ? mu1 : mu0;
			p8[k][r] = pexp4((EMASK_WC >> (k * 4 + r)) & 1, sa[j * 4 + e], sa[j * 4 + e + 1], sa[(j + 1) * 4 + e], sa[(j + 1) * 4 + e + 1], f, mu);
			p8[2 + k][r] = pexp4((EMASK_WC >> (8 + k * 4 + r)) & 1, sb[j * 4 + e], sb[j * 4 + e + 1], sb[(j + 1) * 4 + e], sb[(j + 1) * 4 + e + 1], f, mu);
		}
}

#ifndef SEGMAX
#define SEGMAX 64
#endif
struct SegE { int k0; int u; int start; int end; };
struct CSmem {
	u64 full[2];
	u64 empty[2];
	u64 ptfull[4];
	int nseg, ntot;
	alignas(16) SegE seg[SEGMAX + 1];
	alignas(16) int ptb[4][2 * BN];
	alignas(1024) unsigned char k[4][2 * KH];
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

	const int wg = __shfl_sync(0xffffffff, tid >> 7, 0);
	const int t = tid & 127;
	const int lr = t >> 3, lch = t & 7;
	int lhint = 0, phint = 0;
	const u32 ldst = lr * 128 + ((lch ^ (lr & 7)) << 4);
	auto stage_pair = [&](int q) {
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
	auto issue = [&](int q) {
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

	if (wg == 1) pp_arrive(1);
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
	u32 vt_src_t, vt_dst_t, selA;
	asm volatile("mov.b32 %0, %1;\n" : "=r"(vt_src_t) : "r"(vrow * 128 + (((4 * wg + warp) ^ (vrow & 7)) << 4)));
	const int vtdim = 16 * warp + 2 * lrr + ((lm & 1) ? (lrr < 4) : (lrr >= 4));
	asm volatile("mov.b32 %0, %1;\n" : "=r"(vt_dst_t) : "r"(vtdim * 64 + (((lm >> 1) ^ ((vtdim >> 1) & 3)) << 4)));
	asm volatile("mov.b32 %0, %1;\n" : "=r"(selA) : "r"((lane >> 2) < 4 ? 0x6420u : 0x7531u));
	const u32 vt_src0 = smem_u32(sm.v[0]) + vt_src_t, vt_dst0 = smem_u32(sm.vt[wg][0]) + vt_dst_t;
	if (t < 64) *reinterpret_cast<uint4*>(sm.vt[wg][t >> 5] + 64 * 64 + (t & 31) * 16) = make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u);
	int gp = 0;
	for (int si = 0; si < nseg; ++si) {
		const int nt = sm.seg[si + 1].k0 - sm.seg[si].k0;
		const int u = sm.seg[si].u & 0x7fffffff;
		const bool ends_unit = sm.seg[si].u < 0;
		const int start = sm.seg[si].start, end = sm.seg[si].end;
		const int seq = unit_seq(P, u), lo = unit_lo(P, seq);
		const int b = u / NHP, hp = u % NHP;
		const int kvh = hp * 2 + wg;
		{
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
		float o[36];
#pragma unroll
		for (int i = 0; i < 36; ++i) o[i] = 0.f;
		Soft st; st.m[0] = st.m[1] = -INFINITY; st.l[0] = st.l[1] = 0.f;

		if (ends_unit) {
			unsigned char* vn16 = reinterpret_cast<unsigned char*>(v16);
			unsigned char* kn = vn16 + 2048;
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
			wg_bar(1 + wg);
			o[33] += st.l[0]; o[35] += st.l[1];
		}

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
				float mx0, mx1;
				VCONV(2 * sl, 0)
				rowmax8x2(sa, sb, mx0, mx1);
				VCONV(2 * sl + 1, VTB)
				mbar_arrive(&sm.empty[sl]);
				if (wg == 0) { if (gp + 4 < NP) stage_pair(gp + 4); }
				else if (gp + 2 < NP) issue(gp + 2);
				softexp8x2v(sa, sb, st, o, f, pa, mx0, mx1);
				asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
				if (NOPP) wg_bar(1 + wg);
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
	cp_wait<0>();
	if (wg == 0) pp_sync(0);
}
'''


CUDA_WS4_SRC = r'''

#define INFINITY __int_as_float(0x7f800000)
typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;

#ifndef NST
#define NST 4
#endif
#ifndef MINB
#define MINB 2
#endif
#ifndef CREG
#define CREG 104
#endif
#ifndef TP2
#define TP2 0
#endif
#ifndef PREG
#define PREG 32
#endif
#ifndef PSH
#define PSH 8.f
#endif
#define BN 64
#define D 64

struct Params {
	const u16* qkv;
	const int* seq_lens;
	const long long* cache_loc;
	const int* page_table;
	unsigned char* k_cache;
	unsigned char* v_cache;
	const float* k_scale;
	const float* v_scale;
	const float* inv_freq;
	float* po;
	float* plse;
	int pt_stride;
	float qscale;
	int L, HQ, HKV, page, window, has_rope, P, U;
	unsigned* sync;
	u16* out;
	unsigned long long kvb;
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

#ifndef EXPSEQ
#define EXPSEQ 0
#endif
__device__ __forceinline__ u32 e4m3_quad(u16 lo, u16 hi) {
	u32 r; asm("mov.b32 %0, {%1, %2};" : "=r"(r) : "h"(lo), "h"(hi)); return r;
}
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
__device__ float4* g_dx;
__device__ uint2* g_dp;
__device__ unsigned int* g_dcnt;
__device__ unsigned int g_dmax;
__device__ unsigned int g_dstride;
#endif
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

__device__ __forceinline__ u64 desc_encode(u32 x) { return (u64)((x & 0x3FFFF) >> 4); }
__device__ __forceinline__ u64 make_desc_sw128(u32 addr) {
	return desc_encode(addr) | (desc_encode(16) << 16) | (desc_encode(1024) << 32) | (1ull << 62);
}

__device__ __forceinline__ void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void wgmma_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory"); }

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
__device__ __forceinline__ void wgmma_qk16(float (&d)[8], const u32 (&a)[4], u64 desc, int scale_d) {
	asm volatile(
	"{\n.reg .pred p;\nsetp.ne.b32 p, %13, 0;\n"
	"wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 "
	"{%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, p, 1, 1;\n}\n"
	: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
	: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
}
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

#define KH 4096
#ifndef NEWW
#define NEWW 1
#endif
#define VH (BN * 64 + 64)
#define VTB (72 * 64)
__device__ __forceinline__ u32 ksw_off(int r, int chunk) { return r * 64 + ((chunk ^ ((r >> 1) & 3)) << 4); }
__device__ __forceinline__ u64 make_desc_sw64(u32 addr) {
	return desc_encode(addr) | (desc_encode(16) << 16) | (desc_encode(512) << 32) | (2ull << 62);
}
__device__ __forceinline__ u32 v16_off(int tok, int chunk) { return tok * 128 + ((chunk ^ (tok & 7)) << 4); }

struct Soft { float m[2]; float l[2]; };

__device__ __forceinline__ void softmax_tile(float (&s)[32], Soft& st, float (&o)[36], float f, u32 (&pa)[4][4]) {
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
		pa[j >> 1][(j & 1) * 2 + 0] = f2_to_f16x2(p0, p1);
		pa[j >> 1][(j & 1) * 2 + 1] = f2_to_f16x2(p2, p3);
	}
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

__device__ __forceinline__ u32 h2_to_e4m3x4(u32 a, u32 b) {
	unsigned short x, y;
	asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(x) : "r"(a));
	asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(y) : "r"(b));
	return (u32)x | ((u32)y << 16);
}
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
#pragma unroll
	for (int k = 0; k < 2; ++k)
#pragma unroll
		for (int r = 0; r < 4; ++r) {
			const int j = 4 * k + 2 * (r >> 1), e = (r & 1) * 2;
			p8[k][r] = (u32)f2e4m3x2(s[j * 4 + e], s[j * 4 + e + 1]) | ((u32)f2e4m3x2(s[(j + 1) * 4 + e], s[(j + 1) * 4 + e + 1]) << 16);
		}
}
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

__device__ __forceinline__ int unit_seq(const Params& P, int u) { return P.seq_lens[u / (P.HKV / 2)]; }
__device__ __forceinline__ int unit_lo(const Params& P, int seq) { return P.window > 0 ? max(seq - P.window + 1, 0) : 0; }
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


__device__ __forceinline__ void softexp8x2v(float (&sa)[32], float (&sb)[32], Soft& st, float (&o)[36], float f, u32 (&p8)[4][4], float mx0, float mx1) {
	const float mn0 = fmaxf(st.m[0], mx0 * f), mn1 = fmaxf(st.m[1], mx1 * f);
	if (!__all_sync(0xffffffff, (mn0 == st.m[0]) & (mn1 == st.m[1]))) {
		const float a0 = ex2(st.m[0] - mn0), a1 = ex2(st.m[1] - mn1);
#pragma unroll
		for (int j = 0; j < 9; ++j) {
			o[j * 4 + 0] *= a0; o[j * 4 + 1] *= a0;
			o[j * 4 + 2] *= a1; o[j * 4 + 3] *= a1;
		}
		st.m[0] = mn0; st.m[1] = mn1;
	}
	const float mu0 = (st.m[0] == -INFINITY ? 0.f : st.m[0]) - PSH, mu1 = (st.m[1] == -INFINITY ? 0.f : st.m[1]) - PSH;
#if EMASK_W4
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


#ifndef AHEAD
#define AHEAD 1
#endif
#ifndef STAG
#define STAG 0
#endif
#ifndef FMERGE
#define FMERGE 1
#endif
#ifndef FMK
#define FMK 5
#endif
#ifndef FMR
#define FMR 1
#endif
#ifndef FMW
#define FMW 5
#endif
#ifndef FMB
#define FMB 4
#endif
#ifndef FMNS
#define FMNS 64
#endif
#ifndef FMACQ
#define FMACQ 1
#endif
#ifndef FMNW
#define FMNW 16
#endif
#ifndef TLBW
#define TLBW 0
#endif
#ifndef FMST
#define FMST 32
#endif
#ifndef SW
#define SW 512
#endif
struct C4Smem {
	u64 full[2][2];
	u64 empty[2][2];
	u64 ptfull[2][4];
	u64 go;
	alignas(16) int ptb[2][4][2 * BN];
	alignas(1024) unsigned char k[2][4][2 * KH];
	alignas(1024) unsigned char v[2][4][2 * KH];
	alignas(1024) unsigned char q[2][2][64 * 64];
	alignas(1024) unsigned char vt[2][2][2][VTB];
	alignas(16) float x[2][38][128];
};
#ifdef SMEMSZ
static_assert(sizeof(C4Smem) + 1024 <= SMEMSZ, "wide_i4 / wide_s4 shared memory");
#endif
__device__ __forceinline__ void pp4_sync(int wg) { asm volatile("bar.sync %0, 256;\n" :: "r"(4 + wg) : "memory"); }
__device__ __forceinline__ void pp4_arrive(int wg) { asm volatile("bar.arrive %0, 256;\n" :: "r"((4 + wg) ^ 1) : "memory"); }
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
	const int seq = P.seq_lens[0];
	const int ptlen = P.pt_stride * P.page;
	if (TLBW && tid < 2 * 32) {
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
	auto stage_pair = [&](int j) {
		const int q = c + P.P * (2 * j + team);
		const int tok = 128 * q + t;
		const bool ok = tok < ptlen;
		const int* ptr = P.page_table;
		if (P.page == 1 && ok) {
			asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n"
						 :: "r"(smem_u32(&sm.ptb[team][j & 3][t])), "l"(ptr + tok));
			cp_arrive_noinc(&sm.ptfull[team][j & 3]);
		} else {
			sm.ptb[team][j & 3][t] = ok ? ptr[tok / P.page] * P.page + tok % P.page : -1;
			mbar_arrive(&sm.ptfull[team][j & 3]);
		}
	};
	auto issue = [&](int j) {
		const int q = c + P.P * (2 * j + team);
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
				const size_t off = (size_t)rows[rr] * (NHP * 128) + hoff;
				cp_async16(kdst + 8192 * h + 2048 * rr, P.k_cache + off, 128 * q + 64 * h + 16 * rr + lr < seq);
				cp_async16(vdst + 8192 * h + 2048 * rr, P.v_cache + off, 128 * q + 64 * h + 16 * rr + lr < seq);
			}
		}
		cp_arrive_noinc(&sm.full[team][stg]);
	};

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
	unsigned char* vn16 = reinterpret_cast<unsigned char*>(sm.vt[team][hw][0]);
	unsigned char* kn = vn16 + 2048;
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
	if (hw == 0) for (int j = 0; j < 4; ++j) stage_pair(j);
	const int NQ = (seq + 2 * BN - 1) / (2 * BN);
	const int KC = c < NQ ? (NQ - 1 - c) / P.P + 1 : 0;
	const int NPT = (KC - team + 1) >> 1, NPO = (KC - (team ^ 1) + 1) >> 1;
	const int end = seq;
	const bool early = hw == 1 && (team == 0 || !STAG);
	if (early) for (int j = 0; j < min(AHEAD == 2 ? 2 : 1, NPT); ++j) issue(j);
	prep_q(0, seq);
	if (team == 1 && c == P.P - 1) prep_new(0, seq);
	if (hw == 1 && !early) {
		if (NPO > 0 && NPT > 0) mbar_wait(&sm.go, 0);
		for (int j = 0; j < min(AHEAD == 2 ? 2 : 1, NPT); ++j) issue(j);
	}
	if (hw == 1) pp4_arrive(wg);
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
			wg_bar(8 + wg);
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

		if (team == 1) {
#pragma unroll
			for (int i = 0; i < 36; ++i) sm.x[hw][i][t] = o[i];
			sm.x[hw][36][t] = st.m[0]; sm.x[hw][37][t] = st.m[1];
			asm volatile("bar.arrive %0, 256;\n" :: "r"(12 + hw) : "memory");
			asm volatile("bar.sync %0, 256;\n" :: "r"(14 + hw) : "memory");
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
	{
		const int M2 = 16 * L;
		const int row = c, kvl = row / (M2 / 2), rin = row % (M2 / 2);
		const int dl = tid & 15, sl = tid >> 4;
		const int head = kvl * G + rin % G, tokq = rin / G;
		__syncthreads();
		if (tid == 0) {
			asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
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
			float* sx = &sm.x[0][0][0];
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
		__syncthreads();
		if (tid == 0) {
			unsigned old;
			asm volatile("atom.relaxed.gpu.global.add.u32 %0, [%1], 1;\n" : "=r"(old) : "l"(P.sync + 1) : "memory");
			if (old == (unsigned)P.P - 1) {
				asm volatile("st.relaxed.gpu.global.u32 [%0], 0;\n" :: "l"(P.sync) : "memory");
				asm volatile("st.relaxed.gpu.global.u32 [%0], 0;\n" :: "l"(P.sync + 1) : "memory");
			}
		}
	}
#endif
}

#ifndef SW
#define SW 512
#endif
#ifndef HSPLIT
#define HSPLIT 0
#endif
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
	if (!__all_sync(0xffffffff, (mn0 == st.m[0]) & (mn1 == st.m[1]))) {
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
	int u = 0, cs = 0, Cu = P.P, seq = 0;
	if (P.U == 1) {
		seq = P.seq_lens[0];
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
	const int ptlen = P.pt_stride * P.page;
	if (TLBW && tid < 2 * 32) {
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
	int KC = 0, NPF = 0, HALF = 0;
	auto pairq = [&](int j) { return (HSPLIT && HALF && j == NPF) ? cl + Cu * (KC - 1) : cl + Cu * (2 * j + team); };
	auto stage_pair = [&](int j) {
		const int q = cl + Cu * (2 * j + team);
		const int tok = 128 * q + t;
		const bool ok = tok < ptlen;
		const int* ptr = P.page_table + (size_t)b * P.pt_stride;
		if (P.page == 1 && ok) {
			asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n"
						 :: "r"(smem_u32(&sm.ptb[team][j & 3][t])), "l"(ptr + tok));
			cp_arrive_noinc(&sm.ptfull[team][j & 3]);
		} else {
			sm.ptb[team][j & 3][t] = ok ? ptr[tok / P.page] * P.page + tok % P.page : -1;
			mbar_arrive(&sm.ptfull[team][j & 3]);
		}
	};
	auto issue = [&](int j) {
		const int q = pairq(j);
		const bool half = HSPLIT && HALF && j == NPF;
		const int ptt = half ? 0 : team;
		mbar_wait(&sm.ptfull[ptt][j & 3], (j >> 2) & 1);
		const int stg = j & 1;
		if (j >= 2) mbar_wait(&sm.empty[team][stg], ((j >> 1) - 1) & 1);
		const size_t hoff = lch * 16 + (size_t)hp * 128;
		const int* pb = sm.ptb[ptt][j & 3] + lr;
		const u32 kdst = smem_u32(sm.k[team][2 * stg]) + ldst, vdst = smem_u32(sm.v[team][2 * stg]) + ldst;
#pragma unroll
		for (int h = 0; h < 2; ++h) {
			if (half && h) break;
			const int hs = half ? team : h;
			u32 rows[4];
#pragma unroll
			for (int rr = 0; rr < 4; ++rr) rows[rr] = (u32)pb[64 * hs + 16 * rr];
#pragma unroll
			for (int rr = 0; rr < 4; ++rr) {
				const size_t off = (size_t)rows[rr] * (NHP * 128) + hoff;
				cp_async16(kdst + 8192 * h + 2048 * rr, P.k_cache + off, 128 * q + 64 * hs + 16 * rr + lr < seq);
				cp_async16(vdst + 8192 * h + 2048 * rr, P.v_cache + off, 128 * q + 64 * hs + 16 * rr + lr < seq);
			}
		}
		cp_arrive_noinc(&sm.full[team][stg]);
	};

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
	unsigned char* vn16 = reinterpret_cast<unsigned char*>(sm.vt[team][hw][0]);
	unsigned char* kn = vn16 + 2048;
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
	if (hw == 0) for (int j = 0; j < 4; ++j) stage_pair(j);
	const int NQ = (seq + 2 * BN - 1) / (2 * BN);
	KC = cl < NQ ? (NQ - 1 - cl) / Cu + 1 : 0;
	NPF = HSPLIT ? KC >> 1 : (KC - team + 1) >> 1;
	HALF = HSPLIT ? KC & 1 : 0;
	const int NPT = NPF + HALF, NPO = HSPLIT ? NPT : (KC - (team ^ 1) + 1) >> 1;
	const int end = seq;
	const bool early = hw == 1 && (team == 0 || !STAG);
	if (early) for (int j = 0; j < min(AHEAD == 2 ? 2 : 1, NPT); ++j) issue(j);
	prep_q(u, seq);
	if (team == 1 && cl == Cu - 1) prep_new(u, seq);
	if (hw == 1 && !early) {
		if (NPO > 0 && NPT > 0) mbar_wait(&sm.go, 0);
		for (int j = 0; j < min(AHEAD == 2 ? 2 : 1, NPT); ++j) issue(j);
	}
	if (hw == 1) pp4_arrive(wg);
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
			wg_bar(8 + wg);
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
			if (HSPLIT && HALF) {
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

		if (team == 1) {
#pragma unroll
			for (int i = 0; i < 36; ++i) sm.x[hw][i][t] = o[i];
			sm.x[hw][36][t] = st.m[0]; sm.x[hw][37][t] = st.m[1];
			asm volatile("bar.arrive %0, 256;\n" :: "r"(12 + hw) : "memory");
			asm volatile("bar.sync %0, 256;\n" :: "r"(14 + hw) : "memory");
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
	{
		const int M2 = 16 * L;
		unsigned* flags = P.sync + 32;
		__syncthreads();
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
		const int NWP = NW < FMNW ? NW : FMNW;
		const int spw = (uC + NWP - 1) / NWP;
		const int c0 = wq * spw, nmine = (live && wq < NWP) ? max(0, min(spw, uC - c0)) : 0;
		float m = -INFINITY, den = 0.f;
		float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
		for (int cb = 0; cb < nmine; cb += 32) {
		const int ncb = min(32, nmine - cb);
		const float* pob = P.po + ((size_t)(ucs + c0 + cb) * M2 + r) * D + dl * 4;
		const float* plb = P.plse + (size_t)(ucs + c0 + cb) * M2 + r;
		unsigned seen = 0u;
		const unsigned all = ncb >= 32 ? 0xffffffffu : ((1u << ncb) - 1u);
		while (seen != all) {
			unsigned f = 0;
			if (ln < ncb && !((seen >> ln) & 1u)) {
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
		{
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
		__syncthreads();
		__shared__ unsigned s_lastout;
		if (tid == 0) {
			unsigned old;
			asm volatile("atom.relaxed.gpu.global.add.u32 %0, [%1], 1;\n" : "=r"(old) : "l"(P.sync) : "memory");
			s_lastout = old == (unsigned)P.P - 1;
		}
		__syncthreads();
		if (s_lastout) {
			for (int s = tid; s < P.P; s += 512) asm volatile("st.relaxed.gpu.global.u32 [%0], 0;\n" :: "l"(flags + FMST * s) : "memory");
			if (tid == 0) asm volatile("st.relaxed.gpu.global.u32 [%0], 0;\n" :: "l"(P.sync) : "memory");
		}
	}
#elif FMERGE
	{
		const int M2 = 16 * L;
		const int TPR = 512 / FMR, SLR = TPR / 16;
		const int g = tid / TPR, gl = tid % TPR, dl = gl & 15, sl = gl >> 4;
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
		__syncthreads();
		if (tid == 0) {
			asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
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
		float* sx = &sm.x[0][0][0];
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
		{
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
		__syncthreads();
		if (tid == 0) {
			unsigned old;
			asm volatile("atom.relaxed.gpu.global.add.u32 %0, [%1], 1;\n" : "=r"(old) : "l"(P.sync + 1) : "memory");
			if (old == (unsigned)P.P - 1) {
				asm volatile("st.relaxed.gpu.global.u32 [%0], 0;\n" :: "l"(P.sync) : "memory");
				asm volatile("st.relaxed.gpu.global.u32 [%0], 0;\n" :: "l"(P.sync + 1) : "memory");
			}
		}
	}
#endif
}
'''





CUDA_NARROW_SRC = r'''
#define INFINITY __int_as_float(0x7f800000)
typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;
#define D 64
#define NBN 64
#ifndef FASTP
#define FASTP 0
#endif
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
	float* acc; float* accl; int* acnt; int* afb; u16* out;
	int acnt_off;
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
__device__ __forceinline__ void qh_make(const u32 (&qa)[2][2][2], u32 (&qh)[2][2][4]) {
#pragma unroll
	for (int kh = 0; kh < 2; ++kh)
#pragma unroll
		for (int st = 0; st < 2; ++st) {
			e4m3x4_to_f16x4(qa[kh][st][0], qh[kh][st][0], qh[kh][st][2]);
			e4m3x4_to_f16x4(qa[kh][st][1], qh[kh][st][1], qh[kh][st][3]);
		}
}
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
	int ptb[2][512];
	alignas(128) unsigned char k[NST][NBN * 128];
	alignas(128) unsigned char v[NST][NBN * 128];
};

#ifndef AM_REP
#define AM_REP 1
#endif
#ifndef AM_LIM
#define AM_LIM 90.f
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
__device__ __forceinline__ void os_arrive(const Params& P, int u, int tid, int gbar, int row, int d0, int half,
										  uint4 graw, size_t out_off, int* s_flag, float* s_ss) {
	__threadfence();
	gbar_sync(gbar);
	if (tid == 0) *s_flag = (atomicAdd(&P.acnt[u], 1) == P.S);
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
	const int nfb = ldcg_i(P.acnt + gridDim.x + u);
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
#pragma unroll
	for (int r = 0; r < AM_REP; ++r) {
		float* aw = P.acc + ((size_t)u * AM_REP + r) * 1024 + row * 64 + d0;
		*reinterpret_cast<float4*>(aw) = make_float4(0.f, 0.f, 0.f, 0.f);
		*reinterpret_cast<float4*>(aw + 4) = make_float4(0.f, 0.f, 0.f, 0.f);
		if (half == 0 && (tid & 3) == 0) P.accl[(u * AM_REP + r) * 16 + row] = 0.f;
	}
	if (nfb > 0)
		for (int s2 = tid; s2 < P.S + P.sepnew; s2 += 128) P.afb[u * (P.S + P.sepnew) + s2] = 0;
	if (tid == 0) { P.acnt[u] = 0; P.acnt[gridDim.x + u] = 0; }
}
#endif
#ifndef ILV
#define ILV 0
#endif
extern "C" __global__ void __launch_bounds__(256, NMINB) narrow_ws(Params P) {
	extern __shared__ __align__(128) unsigned char smem_raw[];
	NSmem& sm = *reinterpret_cast<NSmem*>(smem_raw);
	const int tid = threadIdx.x;
	const int G = 8;
	const int NHP = P.HKV / 2;
	const int QKVW = (2 * P.HQ + 2 * P.HKV) * D;
	const int c = blockIdx.x;
	const int SN = P.S + P.sepnew;
	const int u = c / SN, sl = c % SN;
	const int b = u / NHP, hp = u % NHP;
	const int w = tid >> 5, lane = tid & 31;
	const int g = lane >> 2, cq = lane & 3;
	uint2 q_raw[2][4];
	uint2 nk_raw[2][4]; uint4 nv_raw[4]; long long crow = 0;
	const bool do_new = (sl == 0 && w == 0);
#if ILV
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
	const int csl = sl - P.sepnew;
#if ILV
	const int start = lo, end = (csl < 0) ? lo : seq;
	const int ntot = (n_u + NBN - 1) / NBN;
	const int ntiles = (csl >= 0 && csl < ntot) ? (ntot - csl + P.S - 1) / P.S : 0;
	if (!(ntiles > 0 || sl == 0)) return;
#define TILE0(it) (start + (csl + (it) * P.S) * NBN)   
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

#if NMINB == 2
	asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(NREG_C));
#endif
	asm volatile("griddepcontrol.wait;" ::: "memory");
	asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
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
	const float kscale = *P.k_scale, vscale = *P.v_scale;
	const float f = kscale * P.qscale;
	u32 qa[2][2][2];
	float qv[2][4][4];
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
	u32 kofs[2][2];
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
				const u32 q8 = qa[kh][kk >> 1][kk & 1];
				const float q0 = e4m3_to_f(q8), q1 = e4m3_to_f(q8 >> 8), q2 = e4m3_to_f(q8 >> 16), q3 = e4m3_to_f(q8 >> 24);
				dot += q0 * e4m3_to_f(k8) + q1 * e4m3_to_f(k8 >> 8) + q2 * e4m3_to_f(k8 >> 16) + q3 * e4m3_to_f(k8 >> 24);
			}
			dot += __shfl_xor_sync(0xffffffff, dot, 1);
			dot += __shfl_xor_sync(0xffffffff, dot, 2);
			sn2[kh] = dot * f;
		}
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
		float mx0 = fmaxf(fmaxf(s[0][0], s[0][1]), fmaxf(s[1][0], s[1][1]));
		float mx1 = fmaxf(fmaxf(s[0][2], s[0][3]), fmaxf(s[1][2], s[1][3]));
		mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 1));
		mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 2));
		mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 1));
		mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 2));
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

	asm volatile("bar.sync 1, 128;\n" ::: "memory");
	float* obuf = reinterpret_cast<float*>(&sm.k[0][0]);
	float* mbuf = obuf + 4 * 16 * 64;
	float* lbuf = mbuf + 4 * 16;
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
			const int dd = 32 * (mm & 1) + 8 * cq + e;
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
#ifndef AMERGE
#define AMERGE 0
#endif
#ifndef OS_UPC
#define OS_UPC 1
#endif
extern "C" __global__ void __launch_bounds__(128 * OS_UPC) narrow_os(Params P) {
	__shared__ __align__(128) unsigned char tile[2 * NBN * 128];
#if OS_UPC > 1
	__shared__ __align__(16) u16 pbuf_all[OS_UPC][16 * 72];
	__shared__ float mbuf_all[OS_UPC][4 * 16], lbuf_all[OS_UPC][4 * 16];
	const int gi = threadIdx.x >> 7;
	u16* pbuf = pbuf_all[gi];
	float* mbuf = mbuf_all[gi];
	float* lbuf = lbuf_all[gi];
#else
	__shared__ __align__(16) u16 pbuf[16 * 72];
	__shared__ float mbuf[4 * 16], lbuf[4 * 16];
#endif
	unsigned char* kt = tile;
	unsigned char* vt = tile + NBN * 128;
#if AMERGE
	__shared__ int s_last[OS_UPC];
	__shared__ float s_ssq[OS_UPC][32];
#endif
#if OS_UPC > 1
	asm volatile("griddepcontrol.launch_dependents;\n" ::);
#endif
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
	const int c = ((b * L + j) * NHP + hp) * (P.S + 1) + sl;
#else
	const int c = blockIdx.x;
	const int u = c / (P.S + 1), sl = c % (P.S + 1);
	const int b = u / (L * NHP), j = (u / NHP) % L, hp = u % NHP;
	const int j0 = j, gi = 0;
#endif
	const bool new_cta = (sl == 0);
#if AMERGE
	const int am_row = (w >> 1) * 8 + g, am_d0 = 32 * (w & 1) + 8 * cq;
	const int am_u = (b * L + j) * NHP + hp;
	const size_t am_out = (size_t)(b * L + j) * (P.HQ * D) + (size_t)((2 * hp + (w >> 1)) * G + g) * D + am_d0;
#if AMERGE == 2
	const uint4 am_gate = make_uint4(0u, 0u, 0u, 0u);
#else
	const uint4 am_gate = *reinterpret_cast<const uint4*>(P.qkv + (size_t)(b * L + j) * QKVW + (size_t)(P.HQ + 2 * P.HKV) * D
														   + (size_t)((2 * hp + (w >> 1)) * G + g) * D + am_d0);
#endif
#if OS_UPC > 1
	const int am_bar = 1 + gi;
#else
	const int am_bar = 0;
#endif
#endif
	const int seq = P.seq_lens[b];
	uint2 q_raw[2][4];
	float ifq[4][2];
#if OS_UPC > 1
#pragma unroll
	for (int kh = 0; kh < 2; ++kh) {
		const u16* src = P.qkv + (size_t)(b * L + j) * QKVW + (size_t)((2 * hp + kh) * G + g) * D;
#pragma unroll
		for (int kk = 0; kk < 4; ++kk) q_raw[kh][kk] = *reinterpret_cast<const uint2*>(src + 16 * kk + 4 * cq);
	}
#endif
#pragma unroll
	for (int kk = 0; kk < 4; ++kk)
#pragma unroll
		for (int e2 = 0; e2 < 2; ++e2) ifq[kk][e2] = P.has_rope ? P.inv_freq[8 * kk + 2 * cq + e2] : 0.f;
	const int ni = tid >> 4, nkh = (tid >> 3) & 1, part = tid & 7;
	uint4 nk_raw = make_uint4(0, 0, 0, 0), nv_raw = make_uint4(0, 0, 0, 0);
	float4 ifn = make_float4(0.f, 0.f, 0.f, 0.f);
	long long n_row = 0;
	if (new_cta && gi == 0 && ni < L) {
#if OS_UPC > 1
		const u16* src = P.qkv + (size_t)(b * L + ni) * QKVW + (size_t)(P.HQ + 2 * hp + nkh) * D + 8 * part;
		nk_raw = *reinterpret_cast<const uint4*>(src);
		nv_raw = *reinterpret_cast<const uint4*>(src + P.HKV * D);
#endif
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
	const int nval = new_cta ? j + 1 : end - start;
#if OS_UPC > 1
	const int r_lo = (new_cta || P.window <= 0) ? 0 : max(max(seq + j - P.window + 1, 0) - start, 0);
#endif
	if (!new_cta) {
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
#if OS_UPC == 1
	asm volatile("griddepcontrol.wait;" ::: "memory");
	asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#pragma unroll
	for (int kh = 0; kh < 2; ++kh) {
		const u16* src = P.qkv + (size_t)(b * L + j) * QKVW + (size_t)((2 * hp + kh) * G + g) * D;
#pragma unroll
		for (int kk = 0; kk < 4; ++kk) q_raw[kh][kk] = *reinterpret_cast<const uint2*>(src + 16 * kk + 4 * cq);
	}
	if (new_cta && gi == 0 && ni < L) {
		const u16* src = P.qkv + (size_t)(b * L + ni) * QKVW + (size_t)(P.HQ + 2 * hp + nkh) * D + 8 * part;
		nk_raw = *reinterpret_cast<const uint4*>(src);
		nv_raw = *reinterpret_cast<const uint4*>(src + P.HKV * D);
	}
#endif
	const float f = kscale * P.qscale;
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

__device__ __forceinline__ int nunit_seq(const Params& P, int u) { return P.seq_lens[u / (P.HKV / 2)]; }
__device__ __forceinline__ int nunit_lo(const Params& P, int seq) { return P.window > 0 ? max(seq - P.window + 1, 0) : 0; }
#ifndef NEWW
#define NEWW 1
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
	float* obuf = reinterpret_cast<float*>(smem_raw + sizeof(NSmem));
	float* mbuf = obuf + 4 * 16 * 64;
	float* lbuf = mbuf + 4 * 16;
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
				bar_prod();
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

	asm volatile("griddepcontrol.wait;" ::: "memory");
	asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#if NMINB == 2
	asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(NREG_C));
#endif
	const int w = tid >> 5, lane = tid & 31;
	const int g = lane >> 2, cq = lane & 3;
	const float kscale = *P.k_scale, vscale = *P.v_scale;
	const float f = kscale * P.qscale;
	u32 kofs[2][2];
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
		u32 qa[2][2][2];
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
					const u32 q8 = qa[kh][kk >> 1][kk & 1];
					const float q0 = e4m3_to_f(q8), q1 = e4m3_to_f(q8 >> 8), q2 = e4m3_to_f(q8 >> 16), q3 = e4m3_to_f(q8 >> 24);
					dot += q0 * e4m3_to_f(k8) + q1 * e4m3_to_f(k8 >> 8) + q2 * e4m3_to_f(k8 >> 16) + q3 * e4m3_to_f(k8 >> 24);
				}
				dot += __shfl_xor_sync(0xffffffff, dot, 1);
				dot += __shfl_xor_sync(0xffffffff, dot, 2);
				sn2[kh] = dot * f;
			}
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
			float mx0 = fmaxf(fmaxf(s[0][0], s[0][1]), fmaxf(s[1][0], s[1][1]));
			float mx1 = fmaxf(fmaxf(s[0][2], s[0][3]), fmaxf(s[1][2], s[1][3]));
			mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 1));
			mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 2));
			mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 1));
			mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 2));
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
				const int dd = 32 * (mm & 1) + 8 * cq + e;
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
			if ((tid & 7) == 0) P.plse[(size_t)(u + c) * 16 + row] = (Lsum > 0.f) ? Mu + log2f(Lsum) : -INFINITY;
		}
		gg = seg_end; ustart += n; ++u;
	}
}

#if AMERGE == 2
extern "C" __global__ void __launch_bounds__(128) os_epilogue(Params P) {
	const int u = blockIdx.x, t = threadIdx.x, row = t >> 3, d0 = (t & 7) * 8;
	const int G = 8, NHP = P.HKV / 2, L = P.L, QKVW = (2 * P.HQ + 2 * P.HKV) * D;
	const int b = u / (L * NHP), j = (u / NHP) % L, hp = u % NHP;
	const size_t tok = (size_t)b * L + j;
	const int head = hp * 2 * G + row;
	const uint4 graw = *reinterpret_cast<const uint4*>(P.qkv + tok * QKVW + (size_t)(P.HQ + 2 * P.HKV) * D + (size_t)head * D + d0);
	asm volatile("griddepcontrol.wait;\n" ::: "memory");
	asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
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
    ""
    return (("L", cfg["q_len"]), ("HQ", cfg["num_q_heads"]), ("HKV", cfg["num_kv_heads"]), ("page", cfg["page_size"]),
            ("window", cfg["window"]), ("has_rope", 1 if cfg["rope_theta"] else 0))


SPEC_PLAN = 1
NARROW_SPEC = {"narrow_bal"}


def _spec_defs(name, defs, cfg):
    ""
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
    ""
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
    ""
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
    tl.extra.cuda.gdc_launch_dependents()
    _merge_and_gate(po_ptr, plse_ptr, qkv_ptr, out_ptr, u * S, nslot, u // NHP, u % NHP, rows, gate,
                    L, HQ, HKV, D, M, SB)


def _cuwide2(data, cfg, out, invf, s_slices, nst=4, mr=4, msb=0, mwarps=4, ncw=2, hoist=0):
    ""
    batch, length = cfg["batch"], cfg["q_len"]
    hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    qkv = data["qkv"]
    device = qkv.device
    nunits = batch * hkv // 2
    m = (hq // hkv) * length
    p = nunits * s_slices
    po, plse, cnt = _workspace(p, 2 * m, d, nunits, device)
    defs = (f"NST={nst}", f"NCW={ncw}", f"HOIST={hoist}") + (("MINB=1", "CREG=112") if ncw == 4 else ("MINB=2",))
    spec = _struct_spec(cfg) + ((("S", s_slices), ("pt_stride", data["page_table"].stride(0))) if SPEC_PLAN else ())
    defs = defs + ("STRUCT_" + "_".join(str(int(x)) for _, x in spec),)
    fn = _cu_function(CUDA_WS2_SRC, "wide_ws2", defs, spec)
    off_v = (16 * nst + 1023) // 1024 * 1024 + nst * 2 * 4096
    smem = (off_v + nst * 2 * (64 * 64 + 64) + 1023) // 1024 * 1024 + ncw * (9216 if ncw == 2 else 8192) + 1024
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
    ""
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



def _cuwc(data, cfg, out, invf, p, nst=5, mr=4, mwarps=4, neww=1):
    ""
    batch, length = cfg["batch"], cfg["q_len"]
    hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    qkv = data["qkv"]
    device = qkv.device
    nunits = batch * hkv // 2
    m = (hq // hkv) * length
    po, plse, cnt = _workspace(nunits + p, 2 * m, d, nunits, device)
    defs = (f"NST={nst}", f"SEGMAX={nunits}") + ((f"NEWW={neww}",) if neww != 1 else ())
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


class _C4Params(ctypes.Structure):
    _fields_ = _WvParams._fields_ + [("sync", ctypes.c_void_p), ("out", ctypes.c_void_p), ("kvb", ctypes.c_ulonglong)]


def _sync_buf(device):
    ""
    key = ("sync", device)
    t = _CACHE.get(key)
    if t is None:
        t = _CACHE[key] = torch.zeros(32 + 32 * 1024, dtype=torch.int32, device=device)
    return t


def _num_sms(device):
    key = ("sms", device)
    n = _CACHE.get(key)
    if n is None:
        n = _CACHE[key] = torch.cuda.get_device_properties(device).multi_processor_count
    return n


def _launch_coop(fn, grid, block, smem, params, stream):
    ""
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


WS4_XDEFS = {1: (), 2: ("FMERGE=4", "FMB=6"), 3: ("FMERGE=4", "FMB=6"), 4: ("FMERGE=4", "FMB=6")}


EMASK_W4_UNITS = {1: 0x5252, 2: 0x2104, 3: 0x2104, 4: 0x2104}


def _cuws4(data, cfg, out, invf, xdefs=None):
    ""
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
    stream_merge = any(x in xdefs for x in ("FMERGE=4", "HSPLIT=1"))
    name = "wide_i4" if nunits == 1 and p >= 2 * m and not stream_merge else "wide_s4"
    defs = (f"SMEMSZ={smem}", f"FMR={fmr}", f"FMK={fmk}", f"FMW={triton.cdiv(p, 32)}") + tuple(xdefs)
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
        global WS4_UNITS
        WS4_UNITS = 0
        return _A_kernel_fn(data)
    return out


def _cunarrow_bal(data, cfg, out, invf, p, nst=4, mr=1, minb=2, mwarps=4, neww=1):
    ""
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
    _launch_pdl(fn, p, 256, smem, pr, torch.cuda.current_stream().cuda_stream)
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
    nw_defs = (f"NST={nst}", f"NMINB={minb}", f"FASTP={fastp}") + (("ILV=1",) if ilv else ())\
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
        _launch_pdl(fn, p, 256, smem, pr, torch.cuda.current_stream().cuda_stream)
        efn = _cu_function(CUDA_NARROW_SRC, "os_epilogue", nw_defs, nw_spec)
        _launch_pdl(efn, nunits, 128, 0, pr, torch.cuda.current_stream().cuda_stream)
        return out
    _launch_pdl(fn, p, 256, smem, pr, torch.cuda.current_stream().cuda_stream)
    _merge_static_kernel[(nunits, m // mr)](
        po, plse, qkv, data["seq_lens"], out,
        L=1, HQ=hq, HKV=hkv, D=d, WINDOW=cfg["window"], S=s_slices, SEPNEW=sepnew, MR=mr,
        SB=msb or min(triton.next_power_of_2(s_slices + sepnew), max(1, 8192 // (mr * d))), PDL=True,
        num_warps=mwarps, ILV=ilv, launch_pdl=True)
    return out

AM_REP = 1


def _amerge_ws(nunits, nslots, device):
    ""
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
        (_launch_pdl if upc == 1 else _launch)(fn, p // upc, 128 * upc, 0, pr, torch.cuda.current_stream().cuda_stream)
        if amerge == 2:
            efn = _cu_function(CUDA_NARROW_SRC, "os_epilogue", os_defs, os_spec)
            _launch_pdl(efn, nunits, 128, 0, pr, torch.cuda.current_stream().cuda_stream)
        return out
    (_launch_pdl if upc == 1 else _launch)(fn, p // upc, 128 * upc, 0, pr, torch.cuda.current_stream().cuda_stream)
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


_A_PLAN = {}


NEWW_DEFAULT = 256
AM_REP_WS = 2
AMERGE_WS = 0
AMERGE_OS = 2
NEWW_NARROW = 128

WS4_ONE = False
WS4_UNITS = 4


def _plan(batch, length, hkv, attend_max, window):
    ""
    key = (batch, length, hkv, window)
    if key in _A_PLAN:
        return _A_PLAN[key]
    nhp = hkv // 2
    if length == 1 or batch <= 2:
        units = batch * length * nhp
        if length == 1 and not window and units > 2:
            return dict(cunb=True, p=264, nst=4, mr=1, neww=NEWW_NARROW)
        if window and units <= 16:
            return dict(cuos=True, s=max(32, triton.cdiv(window, 64)), mr=2 if units >= 8 else 1, upc=2 if length > 1 else 1)
        if length == 1 and window:
            return dict(cunarrow=True, s=max(2, 128 // units), nst=4, mr=2 if units >= 32 else 1)
        if length == 1 and not window:
            s = max(1, 132 // units)
            return dict(cunarrow=True, s=s, nst=4, mr=1, msb=triton.next_power_of_2(s), mwarps=8, ilv=1, amerge=1)
        if window:
            s, stages = (32, 3) if units <= 8 else ((16, 3) if units <= 16 else (4, 5))
            sepnew = triton.cdiv(units * (s + 1), 132) == triton.cdiv(units * s, 132)
            oneshot = triton.cdiv(window, s) <= 64
            return dict(static=True, narrow=True, s=s, bn=64, oneshot=oneshot, newfirst=True, sepnew=sepnew,
                        warps=4, stages=stages, fused=False, mr=1, ex2h=False, pdl=True)
        if attend_max >= 4096 and length == 8 and batch * nhp <= WS4_UNITS and (batch * nhp > 1 or (WS4_ONE and attend_max >= 3 * 128 * 132)):
            return dict(cuws4=True)
        if attend_max >= 4096 and batch * nhp <= 2:
            return dict(cuwv=True, p=132, nst=4, mr=1, sb=256, mwarps=4, neww=NEWW_DEFAULT)
        s = max(1, 132 // (batch * nhp))
        return dict(cuwide2=True, s=s, nst=8, ncw=4, mr=1, msb=triton.next_power_of_2(s), mwarps=8)
    if window:
        return dict(cuwide2=True, s=max(2, 1 << ((128 // (batch * nhp)).bit_length() - 1)), nst=4,
                    mr=16 if batch * nhp <= 16 else 8, hoist=1)
    if length == 8 and batch * nhp <= WS4_UNITS and attend_max >= 4096 and (batch * nhp > 1 or (WS4_ONE and attend_max >= 3 * 128 * 132)):
        return dict(cuws4=True)
    if length == 8 and batch * nhp <= 256:
        return dict(cuwc=True, p=264, nst=5, mr=8 if batch * nhp >= 32 else 4, neww=NEWW_DEFAULT)
    return dict(cuwv=True, p=264, nst=4, mr=8 if batch * nhp >= 32 else 4, neww=NEWW_DEFAULT)


def _A_kernel_fn(data: _A_Inputs) -> torch.Tensor:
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
        pl = dict(static=True, narrow=True, s=16, bn=64, oneshot=False, newfirst=True, sepnew=False, warps=4,
                  stages=5, fused=False, mr=1, ex2h=False, pdl=True)
    if (pl.get("cuwide2") or pl.get("cuwv") or pl.get("cuwc") or pl.get("cuws4")) and not (length == 8 and hq // hkv == 8 and d == 64 and hkv % 2 == 0):
        pl = dict(narrow=False, p=264, bn=64, fused=False, warps=4, stages=5 if not window else 3, qfp8=True,
                  ex2h=True, pdl=True, mr=4, il=True)
        p = 264
    if pl.get("cuws4"):
        return _cuws4(data, cfg, out, invf, pl.get("xdefs"))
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


CUDA_WOS_SRC = r'''

#define INFINITY __int_as_float(0x7f800000)
typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;

#ifndef NST
#define NST 4
#endif
#define BN 64
#define NPW 4
#ifndef NCW
#define NCW 2
#endif
#define VDB 1
#ifndef HOIST
#define HOIST 0
#endif
#ifndef CREG
#define CREG 104
#endif
#ifndef PREG
#define PREG 32
#endif
#define D 64

struct Params {
	const u16* qkv;
	const int* seq_lens;
	const long long* cache_loc;
	const int* page_table;
	unsigned char* k_cache;
	unsigned char* v_cache;
	const float* k_scale;
	const float* v_scale;
	const float* inv_freq;
	float* po;
	float* plse;
	int pt_stride;
	float qscale;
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

__device__ __forceinline__ u64 desc_encode(u32 x) { return (u64)((x & 0x3FFFF) >> 4); }
__device__ __forceinline__ u64 make_desc_sw128(u32 addr) {
	return desc_encode(addr) | (desc_encode(16) << 16) | (desc_encode(1024) << 32) | (1ull << 62);
}

__device__ __forceinline__ void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void wgmma_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory"); }

__device__ __forceinline__ void wgmma_qk(float (&d)[16], const u32 (&a)[4], u64 desc, int scale_d) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\nwgmma.mma_async.sync.aligned.m64n32k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16,%17,%18,%19}, %20, p, 1, 1;\n}\n"
  : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
"+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
"+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]),
"+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
  : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(desc),"r"(scale_d));
}
__device__ __forceinline__ void wgmma_qk16(float (&d)[8], const u32 (&a)[4], u64 desc, int scale_d) {
	asm volatile(
	"{\n.reg .pred p;\nsetp.ne.b32 p, %13, 0;\n"
	"wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 "
	"{%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, p, 1, 1;\n}\n"
	: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
	: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
}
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

#define KH 4096
#define VH (BN * 64 + 64)
struct WGSmem {
	alignas(1024) u16 v16[VDB][BN * 64];
};

__device__ __forceinline__ u32 ksw_off(int r, int chunk) { return r * 64 + ((chunk ^ ((r >> 1) & 3)) << 4); }
__device__ __forceinline__ u64 make_desc_sw64(u32 addr) {
	return desc_encode(addr) | (desc_encode(16) << 16) | (desc_encode(512) << 32) | (2ull << 62);
}
__device__ __forceinline__ u32 v16_off(int tok, int chunk) { return tok * 128 + ((chunk ^ (tok & 7)) << 4); }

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
	const int r0 = warp * 16 + (lane >> 2), r1 = r0 + 8;
	const int cq = (lane & 3) * 4;
	u32 qa[2][4];
	{
		float qv[2][16];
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
			*reinterpret_cast<uint2*>(kn + ksw_off(i, d0 >> 4) + (d0 & 8)) = make_uint2(k8[0], k8[1]);
			*reinterpret_cast<uint2*>(vt + i * 64 + d0) = make_uint2(v8[0], v8[1]);
		}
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
	const int M = 8 * L;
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
_WOS_ORIG = _A_kernel_fn
WOS_S=64
WOS_MR=1
def _A_kernel_fn(data):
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
#define RTH_X10 0
#endif
#if RTH_X10 > 0
#define PSH 7.f
#else
#define PSH 8.f
#endif
#define WPP 0
#define D 64
#ifndef NT
#define NT 8
#endif
#ifndef NWG
#define NWG 4
#endif
#ifndef SMAX
#define SMAX 8
#endif
#ifndef TIMELINE
#define TIMELINE 0
#endif
#ifndef XSLEEP
#define XSLEEP 32
#endif
#ifndef PREF_ML
#define PREF_ML 1
#endif
#ifndef WEAKST
#define WEAKST 0
#endif
#ifndef NOPOLL
#define NOPOLL 0
#endif
#ifndef PROD
#define PROD 0
#endif
#ifndef PREG
#define PREG 32
#endif
#ifndef CREG
#define CREG 112
#endif
#ifndef PHB_CG
#define PHB_CG 0
#endif
#ifndef RING
#define RING 0
#endif
#ifndef PWIN
#define PWIN 0
#endif
#ifndef TAILV
#define TAILV 1
#endif
#ifndef OWNL
#define OWNL 0
#endif
#ifndef NEWPAR
#define NEWPAR -1
#endif
#ifndef COMPONLY
#define COMPONLY 0
#endif
#ifndef QSH
#define QSH 0
#endif
#ifndef MRG2
#define MRG2 0
#endif
#ifndef NEWSM
#define NEWSM 0
#endif
#ifndef SL2K
#define SL2K 0
#endif
#ifndef EXPOLY
#define EXPOLY 0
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

__device__ __forceinline__ u64 desc_encode(u32 x) { return (u64)((x & 0x3FFFF) >> 4); }
__device__ __forceinline__ u64 make_desc_sw128(u32 addr) {
	return desc_encode(addr) | (desc_encode(16) << 16) | (desc_encode(1024) << 32) | (1ull << 62);
}

__device__ __forceinline__ void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void wgmma_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory"); }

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
__device__ __forceinline__ void wgmma_qk16(float (&d)[8], const u32 (&a)[4], u64 desc, int scale_d) {
	asm volatile(
	"{\n.reg .pred p;\nsetp.ne.b32 p, %13, 0;\n"
	"wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 "
	"{%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, p, 1, 1;\n}\n"
	: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
	: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
}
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

#define KH 4096
#define VH (BN * 64 + 64)
#if FP8PV
#define VTB (72 * 64)
struct WGSmem {
	alignas(1024) unsigned char q[64 * 64];
	alignas(1024) unsigned char vt[VTB];
};
#else
struct WGSmem {
	alignas(1024) u16 v16[VDB][BN * 64];
};
#endif


__device__ __forceinline__ u32 ksw_off(int r, int chunk) { return r * 64 + ((chunk ^ ((r >> 1) & 3)) << 4); }
__device__ __forceinline__ u64 make_desc_sw64(u32 addr) {
	return desc_encode(addr) | (desc_encode(16) << 16) | (desc_encode(512) << 32) | (2ull << 62);
}
__device__ __forceinline__ u32 v16_off(int tok, int chunk) { return tok * 128 + ((chunk ^ (tok & 7)) << 4); }

struct Soft { float m[2]; float l[2]; };

__device__ __forceinline__ void softmax_tile(float (&s)[32], Soft& st, float (&o)[NACC], float f, u32 (&pa)[4][4]) {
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
		pa[j >> 1][(j & 1) * 2 + 0] = f2_to_f16x2(p0, p1);
		pa[j >> 1][(j & 1) * 2 + 1] = f2_to_f16x2(p2, p3);
	}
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
	const u16* qkv;
	const int* seq_lens;
	const long long* cache_loc;
	const int* page_table;
	unsigned char* k_cache;
	unsigned char* v_cache;
	const float* k_scale;
	const float* v_scale;
	const float* inv_freq;
	float* xo;
	float* xml;
	u16* out;
	int pt_stride;
	float qscale;
	int L, HQ, HKV, page, window, has_rope, S;
};

struct VSmem {
	u64 full[NT];
#if NT <= 4
	u64 vfull[NT];
#endif
	float ringz[4][2];
	alignas(1024) unsigned char k[NT][2 * KH];
	alignas(128) unsigned char v[NT][2 * VH];
	alignas(1024) WGSmem wg[NWG];
#if NWG == 4
	float xb[2][36][128];
#endif
	float2 cstab[8][32];
	float own[32][64];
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

__device__ __forceinline__ float ex2_poly(float x) {
	x = fmaxf(x, -127.f);
	const float t = x + 12582912.f;
	const float r = t - 12582912.f;
	const float fr = x - r;
	const float p = fmaf(fmaf(fmaf(0.05504163f, fr, 0.24221884f), fr, 0.69327729f), fr, 1.0f);
	return __int_as_float(__float_as_int(p) + (__float_as_int(t) << 23));
}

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
	const int w16 = tid >> 5;
	const int kvh = hp * 2 + wg;
	if (TIMELINE && tid == 0) STAMP(0);
	const int seq = ld_nc_s32(P.seq_lens + b);
	const int r0 = warp * 16 + (lane >> 2), r1 = r0 + 8;
	const int cq = (lane & 3) * 4;
#if QSH
	const int qrow = 32 * par + (t >> 2);
	uint2 q_rawh[2][2];
	if (!PROD || tid < 128 * NWG) {
		const u16* src = P.qkv + (size_t)(b * L + qrow / G) * QKVW + (size_t)(kvh * G + qrow % G) * D;
#pragma unroll
		for (int ksx = 0; ksx < 2; ++ksx)
#pragma unroll
			for (int h = 0; h < 2; ++h) q_rawh[ksx][h] = *reinterpret_cast<const uint2*>(src + ksx * 32 + h * 16 + cq);
	}
	const float ifr = (P.has_rope && tid < 256) ? P.inv_freq[tid & 31] : 0.f;
#endif
	uint2 q_raw[2][2][2];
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
	const bool newwg = (sl == 0) && (par == (NEWPAR < 0 ? NWG / 2 - 1 : NEWPAR)) && (!PROD || tid < 128 * NWG);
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
	const int R = 128 / P.S;
	const bool mrow = tid < 16 * R;
	const int mr_ = tid >> 4, mq = tid & 15;
	const int mrow_u = sl * R + mr_;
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
	const int lo_s = (SL2K && P.window > 0) ? max(seq - P.window, 0) : lo;
	const int n_u = seq - lo_s;
	const int per = max((n_u + P.S - 1) / P.S, 1);
	const int start = lo_s + sl * per;
	const int end = min(start + per, seq);
	const bool active = (start < end) || (sl == 0);
	const int ntiles = (end > start) ? (end - start + BN - 1) / BN : 0;
	int pv = 0;
	if (!PROD) {
		const int tt = lane >> 2;
		const int tok = start + tt * BN + 4 * w16 + (lane & 3);
		if (tt < ntiles && tok < end) pv = ld_nc_s32(P.page_table + (size_t)b * P.pt_stride + tok / P.page);
	}
	if (TIMELINE && tid == 0) { asm volatile("" :: "r"(seq)); STAMP(1); }
	__syncthreads();
#if PROD
	if (tid >= 128 * NWG) {
		asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(PREG));
		if (active) {
			const int pw = (tid - 128 * NWG) >> 5;
			int pe[(NT + 1) / 2];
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
					cp_arrive_noinc(&sm.full[tt]);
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
		unsigned char* qbuf = sm.wg[wg].q;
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
			asm volatile("bar.sync %0, 256;\n" :: "r"(5 + wg) : "memory");
		}
		const u64 qd = ((u64)((512u >> 4) | (2u << 30)) << 32) | ((smem_u32(qbuf) & 0x3FFFF) >> 4 | (1u << 16));
#else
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

		if (newwg) {
			unsigned char* vn16 = W.vt;
			unsigned char* kn = vn16 + 2048;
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
			wg_bar(1 + wgi);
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
		if (wgi == 3 && turns > 0) asm volatile("bar.arrive %0, 256;\n" :: "r"(7) : "memory");
#elif RING == 2
		const int ring_w = 7 + wgi, ring_n = 7 + (wgi ^ 1);
		const int myturns = (ntiles - par + 1) >> 1;
		const u32 ring_z = smem_u32(&sm.ringz[wgi][0]);
		if ((wgi & 1) && myturns > 0) asm volatile("bar.arrive %0, 256;\n" :: "r"(ring_n) : "memory");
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
		if (par + 2 * (turns - 1) >= ntiles && turns > 0) {
			asm volatile("bar.sync %0, 256;\n" :: "r"(ring_w) : "memory");
			asm volatile("bar.arrive %0, 256;\n" :: "r"(ring_n) : "memory");
		}
		if (wgi == 0 && turns > 0) asm volatile("bar.sync %0, 256;\n" :: "r"(7) : "memory");
#elif RING == 2
		if (!(wgi & 1) && myturns > 0) asm volatile("bar.sync %0, 256;\n" :: "r"(ring_w) : "memory");
#endif
		if (TIMELINE && t == 0) STAMP(5 + wgi);
		float l0 = st.l[0] + __shfl_xor_sync(0xffffffff, st.l[0], 1);
		l0 += __shfl_xor_sync(0xffffffff, l0, 2);
		float l1 = st.l[1] + __shfl_xor_sync(0xffffffff, st.l[1], 1);
		l1 += __shfl_xor_sync(0xffffffff, l1, 2);
		l0 += o[32]; l1 += o[34];
		float m0 = st.m[0], m1 = st.m[1];
#if NWG == 4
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


class _Vs3Params(ctypes.Structure):
    _fields_ = [("qkv", ctypes.c_void_p), ("seq_lens", ctypes.c_void_p), ("cache_loc", ctypes.c_void_p),
                ("page_table", ctypes.c_void_p), ("k_cache", ctypes.c_void_p), ("v_cache", ctypes.c_void_p),
                ("k_scale", ctypes.c_void_p), ("v_scale", ctypes.c_void_p), ("inv_freq", ctypes.c_void_p),
                ("xo", ctypes.c_void_p), ("xml", ctypes.c_void_p), ("out", ctypes.c_void_p), ("pt_stride", ctypes.c_int),
                ("qscale", ctypes.c_float), ("L", ctypes.c_int), ("HQ", ctypes.c_int), ("HKV", ctypes.c_int),
                ("page", ctypes.c_int), ("window", ctypes.c_int), ("has_rope", ctypes.c_int), ("S", ctypes.c_int)]


VS3_ON = True
VS3_NWG = 4
VS3_SLICES = (4, 8)
VS3_DEFS = ("PWIN=2","OWNL=1","QSH=1","MRG2=1","NEWSM=1","SL2K=1","TAILV=2")
VS3_PROD = 1


def _vs3_smem(nt, nwg):
    off = 1024 + nt * 8192
    off = (off + 127) // 128 * 128 + nt * 2 * (64 * 64 + 64)
    off = (off + 1023) // 1024 * 1024 + nwg * 9216
    off += 2 * 36 * 128 * 4 if nwg == 4 else 0
    off += 32 * 66 * 4 + 8 * 32 * 8
    return off + 1024


def _vs3_slices(cfg, device):
    ""
    batch, length, hq, hkv, d, window = (cfg["batch"], cfg["q_len"], cfg["num_q_heads"], cfg["num_kv_heads"],
                                         cfg["head_dim"], cfg["window"])
    if not (VS3_ON and length == 8 and batch >= 3 and hq // hkv == 8 and hq % hkv == 0 and d == 64 and hkv % 2 == 0
            and window > 1 and cfg["rope_theta"]):
        return 0
    nunits = batch * hkv // 2
    if nunits > 128: return 0
    s = max(2, 1 << ((128 // nunits).bit_length() - 1))
    nt = triton.cdiv(triton.cdiv(window, s), 64)
    if s not in VS3_SLICES or nt > 8:
        return 0
    key = ("vs3sms", device)
    if key not in _CACHE:
        _CACHE[key] = torch.cuda.get_device_properties(device).multi_processor_count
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


_VS3_PREV = _A_kernel_fn


def _A_kernel_fn(data):
    cfg = data["config"]
    device = data["qkv"].device
    s = _vs3_slices(cfg, device)
    if not s:
        return _VS3_PREV(data)
    out = torch.empty((cfg["batch"], cfg["q_len"], cfg["num_q_heads"] * cfg["head_dim"]), dtype=torch.bfloat16,
                      device=device)
    invf = _inv_freq(cfg["rope_theta"], cfg["head_dim"], device)
    return _cuvs3(data, cfg, out, invf, s)

CUDA_DWG_SRC = r'''
#define INFINITY __int_as_float(0x7f800000)
typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;
#define D 64
#ifndef NWG
#define NWG 4
#endif
#ifndef PAGE1
#define PAGE1 0
#endif
#ifndef AM_LIM
#define AM_LIM 90.f
#endif
#define PSH 8.f
#ifndef STAG
#define STAG 16
#endif
#ifndef GATEW
#define GATEW 4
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
__device__ __forceinline__ u64 desc_sw128(u32 addr) {
	return (u64)((addr & 0x3FFFF) >> 4) | (1ull << 16) | (64ull << 32) | (1ull << 62);
}
__device__ __forceinline__ u64 desc_noswz(u32 addr, u32 lbo, u32 sbo) {
	return (u64)((addr & 0x3FFFF) >> 4) | ((u64)(lbo >> 4) << 16) | ((u64)(sbo >> 4) << 32);
}
__device__ __forceinline__ void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void wgmma_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory"); }
__device__ __forceinline__ void wgmma_s8(float& d0, float& d1, float& d2, float& d3, u64 adesc, u64 bdesc, int scale_d) {
	asm volatile(
	"{\n.reg .pred p;\nsetp.ne.b32 p, %6, 0;\n"
	"wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 "
	"{%0, %1, %2, %3}, %4, %5, p, 1, 1;\n}\n"
	: "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
	: "l"(adesc), "l"(bdesc), "r"(scale_d));
}
__device__ __forceinline__ void wgmma_o8(float (&d)[4], const u32 (&a)[4], u64 bdesc, int scale_d) {
	asm volatile(
	"{\n.reg .pred p;\nsetp.ne.b32 p, %9, 0;\n"
	"wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 "
	"{%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, p, 1, 1;\n}\n"
	: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
	: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(bdesc), "r"(scale_d));
}

struct alignas(1024) WgSmem {
	unsigned char k[64 * 128];
	unsigned char v[64 * 128];
	unsigned char pt[2 * 512];
	float mx[4][16];
	float lw[4][16];
	u64 gate;
	int contrib;
};
struct DSmem {
	WgSmem wg[NWG];
	alignas(1024) unsigned char q[16 * 128];
	u64 qbar;
};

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
	const int seq = P.seq_lens[b];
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
	const int n_u = seq - lo;
	const int t0 = (cs * NWG + wgi) * 64;
	const int nvalid = min(max(n_u + 1 - t0, 0), 64);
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
			if (idx != n_u) {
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
	asm volatile("griddepcontrol.wait;" ::: "memory");
	asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
	const float kscale = *P.k_scale, vscale = *P.v_scale;
	const float f = kscale * P.qscale;
	const int QKVW = (2 * P.HQ + 2 * P.HKV) * D;
	if (wgi == 0) {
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
		asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
#if STAG < NWG
		mbar_arrive(&sm.qbar);
#endif
	}
	if (n_u >= t0 && n_u < t0 + 64 && w == 0) {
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
	if (wgi + STAG < NWG && w < GATEW) mbar_arrive(&sm.wg[wgi + STAG].gate);
	if (nvalid > 0) mbar_wait(&sm.qbar, 0);
#else
	__syncthreads();
#endif
	float o[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
	if (nvalid > 0) {
		asm volatile("cp.async.wait_group 1;\n" ::: "memory");
		asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
		wg_bar(1 + wgi);
		u32 va[2][2][4];
		float s[8];
		const u64 kd = desc_sw128(smem_u32(W.k)), qd = desc_sw128(smem_u32(sm.q)), qd1 = desc_sw128(smem_u32(sm.q) + 1024);
		wgmma_fence();
		wgmma_s8(s[0], s[1], s[2], s[3], kd, qd, 0);
		wgmma_s8(s[4], s[5], s[6], s[7], kd + 4, qd1 + 4, 0);
		wgmma_s8(s[0], s[1], s[2], s[3], kd + 2, qd + 2, 1);
		wgmma_s8(s[4], s[5], s[6], s[7], kd + 6, qd1 + 6, 1);
		wgmma_commit();
		wgmma_wait<0>();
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
		int oor;
		{
			const bool bad = !(m4[0] >= -AM_LIM && m4[0] <= AM_LIM && m4[1] >= -AM_LIM && m4[1] <= AM_LIM &&
							   m4[2] >= -AM_LIM && m4[2] <= AM_LIM && m4[3] >= -AM_LIM && m4[3] <= AM_LIM);
			oor = __any_sync(0xffffffff, bad);
		}
		if (!oor) {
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

extern "C" __global__ void __launch_bounds__(128) dwg_epilogue(Params P) {
	const int u = blockIdx.x, t = threadIdx.x, row = t >> 3, d0 = (t & 7) * 8;
	const int G = 8, NHP = P.HKV / 2, QKVW = (2 * P.HQ + 2 * P.HKV) * D;
	const int b = u / NHP, hp = u % NHP;
	const int head = hp * 2 * G + row;
	const uint4 graw = *reinterpret_cast<const uint4*>(P.qkv + (size_t)b * QKVW + (size_t)(P.HQ + 2 * P.HKV) * D + (size_t)head * D + d0);
	asm volatile("griddepcontrol.wait;\n" ::: "memory");
	asm volatile("griddepcontrol.launch_dependents;" ::: "memory");  // o's CTAs launch now and prefetch its weights
	dwg_epi(P, u, t, graw);
}
'''


DWG_ON = 1
DWG_MIN_BATCH = 3
DWG_MAX_UNITS = 64
DWG_NWG = 0
DWG_STAG = 16


def _dwg_plan(units, window):
    ""
    nt = -(-window // 64)
    if units > DWG_MAX_UNITS and not DWG_NWG:
        return None
    nwg, stag = DWG_NWG, DWG_STAG
    if not nwg:
        if units * nt <= 128:
            nwg, stag = 1, 16
        elif 8 < units <= 16:
            nwg, stag = 4, 2
        else:
            nwg, stag = 2, 1
    return nwg, -(-nt // nwg), stag


def _dwg_ws(units, nslot, device):
    ""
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
    _launch_pdl(fn, units * s, nwg * 128, smem, pr, stream)
    efn = _cu_function(CUDA_DWG_SRC, "dwg_epilogue", defs, spec)
    _launch_pdl(efn, units, 128, 0, pr, stream)
    return out


_DWG_ORIG = _A_kernel_fn


def _A_kernel_fn(data):
    cfg = data["config"]
    if (DWG_ON and cfg["q_len"] == 1 and cfg["window"] > 0 and cfg["batch"] >= DWG_MIN_BATCH
            and cfg["num_q_heads"] == 8 * cfg["num_kv_heads"] and cfg["head_dim"] == 64 and cfg["num_kv_heads"] % 2 == 0
            and _dwg_plan(cfg["batch"] * cfg["num_kv_heads"] // 2, cfg["window"]) is not None):
        out = torch.empty((cfg["batch"], 1, cfg["num_q_heads"] * 64), dtype=torch.bfloat16, device=data["qkv"].device)
        theta = cfg["rope_theta"]
        invf = _inv_freq(theta if theta else 10000.0, 64, data["qkv"].device)
        return _cudwg(data, cfg, out, invf)
    return _DWG_ORIG(data)

# ====================================================================================================
# section moe (from /peers, names ['Config', 'Inputs', 'PLAN', 'Weights', '_forward', 'kernel_fn', 'prepare'] prefixed _M_)
# comments stripped to fit the 1,000,000-byte limit; commented original: /peers snapshot (/peers/muse_moe_w4a16/submission.py)
# ====================================================================================================
""

import torch
from torch.utils.cpp_extension import load_inline

_SRC = r'''
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

#define DEV __device__ __forceinline__

namespace moe_w62b_lyrpdltr {


constexpr int H = 4096;
constexpr int NCW = 16;
constexpr int NCT = NCW * 32;
constexpr int WARP_PROD = NCW, WARP_EPI = NCW + 1;
constexpr int NEPI = 2;
constexpr int SMALL_W8 = 10;
constexpr int SMALL_W16 = 15;
constexpr int SMALL_FAST_START = 1;
constexpr int NTHREADS = (NCW + 1 + NEPI) * 32;
constexpr int UNIT_BYTES = 36864;
constexpr int SLICE_BYTES = 4608;
constexpr int XS = 8192 + 16;
constexpr int U1E = 512;
constexpr int U2E = 256;
constexpr int MMAX = 512;
constexpr int NCHUNK = MMAX / 32;
constexpr int LPREFX = 1;
constexpr int SYNC_BANK = 8192;
constexpr int SYNC_CNT2 = 1024;
constexpr int SYNC_WORK = 1025;
constexpr int SYNC_XT = 1026;
constexpr int SYNC_ZERO = 1032;
constexpr int SYNC_RFLAG = 1028;
constexpr int SYNC_TICKET = 16382;
constexpr int SS_BANK = 4096;

DEV int ld_ri(const int* p) { int v; asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
DEV float ld_rf(const float* p) { float v; asm volatile("ld.relaxed.gpu.global.f32 %0, [%1];" : "=f"(v) : "l"(p) : "memory"); return v; }
DEV int4 ld_ri4(const int4* p) {
  int4 v;
  asm volatile("ld.relaxed.gpu.global.v4.s32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
  return v;
}

struct Params {
  const __nv_bfloat16* x;
  const int* ids;
  const float* tw;
  const uint8_t* w13;
  const uint8_t* w2;
  const float* gs13;
  const float* gs2;
  const __nv_bfloat16* nw;
  __nv_bfloat16* inter;
  __nv_bfloat16* y;
  __nv_bfloat16* out;
  int* sync;
  float* ss;
  int M;
  int local_start;
  float scale_fix;
  int rflag;
};


DEV uint32_t smem_u32(const void* ptr) { return (uint32_t)__cvta_generic_to_shared(ptr); }
DEV void mbar_init(uint32_t a, int count) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(a), "r"(count) : "memory"); }
DEV void mbar_expect_tx(uint32_t a, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(a), "r"(bytes) : "memory");
}
DEV void mbar_arrive(uint32_t a) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(a) : "memory"); }
DEV void mbar_wait(uint32_t a, uint32_t parity) {
  asm volatile(
	  "{\n.reg .pred p;\nWAIT_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1, %2;\n@!p bra WAIT_%=;\n}\n" ::"r"(a),
	  "r"(parity), "r"(0x989680)
	  : "memory");
}
template <int NSV> DEV void ring_next(int& s, uint32_t& ph) {
  asm("{\n.reg .pred p;\nadd.s32 %0, %0, 1;\nsetp.eq.s32 p, %0, %2;\n@p mov.u32 %0, 0;\n@p xor.b32 %1, %1, 1;\n}\n"
	  : "+r"(s), "+r"(ph) : "n"(NSV));
}
DEV bool mbar_test(uint32_t a, uint32_t parity) {
  uint32_t ok;
  asm volatile("{\n.reg .pred p;\nmbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
			   : "=r"(ok) : "r"(a), "r"(parity) : "memory");
  return ok != 0;
}
DEV void prefetch_l2(const void* src, uint32_t bytes) {
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(src), "r"(bytes) : "memory");
}
DEV void tma_load(uint32_t dst, const void* src, uint32_t bytes, uint32_t mbar, uint64_t policy) {
  asm volatile(
	  "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;" ::"r"(dst),
	  "l"(src), "r"(bytes), "r"(mbar), "l"(policy)
	  : "memory");
}
DEV uint64_t policy_evict_first() { uint64_t r; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(r)); return r; }
DEV uint64_t policy_evict_last() { uint64_t r; asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(r)); return r; }
DEV void fence_proxy_async_smem() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
DEV void fence_proxy_async() { asm volatile("fence.proxy.async;" ::: "memory"); }
DEV void bar_consumers() { asm volatile("bar.sync 1, %0;" ::"n"(NCT) : "memory"); }
DEV void red_release_add(int* ptr, int v) {
  asm volatile("red.release.gpu.global.add.s32 [%0], %1;" ::"l"(ptr), "r"(v) : "memory");
}
DEV int ld_acquire(const int* ptr) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
  return v;
}
DEV uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t r;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
  return r;
}
DEV void ldsm_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
			   : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
			   : "r"(addr));
}
DEV void mma_bf16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile(
	  "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
	  : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
	  : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
DEV uint32_t opaque_u32(uint32_t x) { uint32_t r; asm volatile("mov.b32 %0, %1;" : "=r"(r) : "r"(x)); return r; }
DEV uint32_t bit_transpose32(uint32_t v, int lane) {
  uint32_t mk = 0x0000FFFFu;
#pragma unroll
  for (int j = 16; j; j >>= 1, mk ^= mk << j) {
	const uint32_t x = __shfl_xor_sync(0xffffffffu, v, j);
	v = (lane & j) ? (v & ~mk) | ((x >> j) & mk) : (v & mk) | ((x << j) & ~mk);
  }
  return v;
}
DEV void lds128(uint32_t& a, uint32_t& b, uint32_t& c, uint32_t& d, uint32_t addr) {
  asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "r"(addr));
}
DEV void lds64(uint32_t& a, uint32_t& b, uint32_t addr) {
  asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];" : "=r"(a), "=r"(b) : "r"(addr));
}
DEV void sts128(uint32_t addr, uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
  asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" ::"r"(addr), "r"(a), "r"(b), "r"(c), "r"(d) : "memory");
}
DEV __nv_bfloat162 asb(uint32_t x) { return *reinterpret_cast<__nv_bfloat162*>(&x); }
DEV uint32_t asu(__nv_bfloat162 x) { return *reinterpret_cast<uint32_t*>(&x); }

#define SH(x, s) ((x) << (s))
template <bool FAST>
DEV void dequant_mw(int WHICH, uint32_t q0, uint32_t q1, uint32_t sp, uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
  const uint32_t M = 0x81C081C0u;
  uint32_t t0, t1, t2, t3;
  if (WHICH == 0) {
	t0 = SH(q0, 6) & M;
	t1 = SH(__funnelshift_r(q0, q0, 6), 2) & M;
	t2 = q0 & M;
	t3 = prmt(__funnelshift_r(q0, q0, 6), q1, 0x6341) & M;
  } else {
	t0 = SH(__funnelshift_r(q1, q1, 6), 4) & M;
	t1 = SH(q1, 4) & M;
	t2 = __funnelshift_r(q1, q1, 6) & M;
	t3 = (__funnelshift_r(q0, q0, 6) & 0x01800180u) | (q1 & 0x80408040u);
  }
  __nv_bfloat162 s = asb(sp);
  __nv_bfloat162 slo = __low2bfloat162(s), shi = __high2bfloat162(s);
  if (!FAST) {
	const __nv_bfloat162 c100 = asb(0x71807180u);
	a0 = asu(__hmul2(__hmul2(asb(t0), c100), slo));
	a1 = asu(__hmul2(__hmul2(asb(t1), c100), shi));
	a2 = asu(__hmul2(__hmul2(asb(t2), c100), slo));
	a3 = asu(__hmul2(__hmul2(asb(t3), c100), shi));
  } else {
	a0 = asu(__hmul2(asb(t0), slo));
	a1 = asu(__hmul2(asb(t1), shi));
	a2 = asu(__hmul2(asb(t2), slo));
	a3 = asu(__hmul2(asb(t3), shi));
  }
}

template <bool FAST>
DEV uint32_t scale_pair(uint32_t s0, uint32_t s1, int kb) {
  const uint32_t sel = (uint32_t)kb | ((8u | kb) << 4) | ((4u + kb) << 8) | ((8u | kb) << 12);
  const uint32_t pr = prmt(s0, s1, sel);
  if (FAST) return pr * 16u + 0x77007700u;
  const uint32_t v = ((pr & 0x007F007Fu) << 4) | ((pr & 0x00800080u) << 8);
  return asu(__hmul2(asb(v), asb(0x7F007F00u)));
}

template <int NTH>
DEV int phase_d_chunks(int M, int G) {
  int chunks = 1;
  while (chunks < 8 && M * chunks * 2 <= G) chunks *= 2;
  return chunks;
}
DEV void phase_d_tables(const Params& p, const int* off, const int* cpre, const uint32_t* cbal, int* dpk, float* dgk,
						int lane, int G, int cta) {
  const int M = p.M, ls = p.local_start;
  const int chunks = phase_d_chunks<0>(M, G);
  for (int idx = lane; idx < 64; idx += 32) {
	const int i = idx >> 3, k = idx & 7;
	const int item = cta + i * G;
	int pk = -1;
	float gk = 0.f;
	if (item < M * chunks) {
	  const int t = item / chunks;
	  const unsigned le = (unsigned)(ld_ri(p.ids + t * 8 + k) - ls);
	  if (le < 32u) {
		const int c = t >> 5;
		pk = off[le] + cpre[c * 32 + le] + __popc(cbal[c * 32 + le] & ((1u << (t & 31)) - 1u));
		gk = ld_rf(p.tw + t * 8 + k);
	  }
	}
	dpk[idx] = pk;
	dgk[idx] = gk;
  }
}

template <int NTH>
DEV void phase_d(const Params& p, const int* off, const int* cpre, const uint32_t* cbal, const int* dpk,
				 const float* dgk, int tid, int G, int cta, float* scf, const float* ssb) {
  const int M = p.M, ls = p.local_start;
  const int chunks = phase_d_chunks<0>(M, G);
  const int cols = H / chunks;
  const int nitems = M * chunks;
  if (cta >= nitems) return;
  constexpr int NJ = H / (NTH * 4);
  for (int item = cta, ii = 0; item < nitems; item += G, ++ii) {
	const int t = item / chunks, c0 = (item - t * chunks) * cols;
	int pk[8];
	float gk[8];
	if (ii < 8) {
#pragma unroll
	  for (int k = 0; k < 8; ++k) {
		pk[k] = dpk[ii * 8 + k];
		gk[k] = pk[k] >= 0 ? dgk[ii * 8 + k] : 0.f;
	  }
	} else {
	  const int c = t >> 5;
	  const uint32_t below = (1u << (t & 31)) - 1u;
#pragma unroll
	  for (int k = 0; k < 8; ++k) {
		const unsigned le = (unsigned)(ld_ri(p.ids + t * 8 + k) - ls);
		pk[k] = -1;
		gk[k] = 0.f;
		if (le < 32u) {
		  pk[k] = off[le] + cpre[c * 32 + le] + __popc(cbal[c * 32 + le] & below);
		  gk[k] = ld_rf(p.tw + t * 8 + k);
		}
	  }
	}
	uint2 yr[NJ][8], wr[NJ];
#pragma unroll
	for (int jj = 0; jj < NJ; ++jj) {
	  const int j = c0 + tid * 4 + jj * NTH * 4;
	  const bool ok = j < c0 + cols;
#pragma unroll
	  for (int k = 0; k < 8; ++k)
		yr[jj][k] = ok && pk[k] >= 0 ? __ldcg(reinterpret_cast<const uint2*>(p.y + (size_t)pk[k] * H + j)) : make_uint2(0u, 0u);
	  wr[jj] = ok ? __ldg(reinterpret_cast<const uint2*>(p.nw + j)) : make_uint2(0u, 0u);
	}
	if (ii == 0) {
	  if (tid < 32) {
		const int item0 = cta + (tid >> 3) * G, pkk = dpk[tid];
		float cf0 = 0.f;
		if (item0 < nitems && pkk >= 0) cf0 = dgk[tid] * rsqrtf(__ldcg(ssb + pkk) * (1.f / H) + 1e-8f);
		scf[tid] = cf0;
	  }
	  asm volatile("bar.sync 1, %0;" ::"n"(NTH) : "memory");
	}
	float cf[8];
#pragma unroll
	for (int k = 0; k < 8; ++k) {
	  if (ii < 4) cf[k] = scf[ii * 8 + k];
	  else cf[k] = pk[k] >= 0 ? gk[k] * rsqrtf(__ldcg(ssb + pk[k]) * (1.f / H) + 1e-8f) : 0.f;
	}
#pragma unroll
	for (int jj = 0; jj < NJ; ++jj) {
	  const int j = c0 + tid * 4 + jj * NTH * 4;
	  if (j >= c0 + cols) continue;
	  float4 o = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
	  for (int k = 0; k < 8; ++k) {
		const float2 lo = __bfloat1622float2(asb(yr[jj][k].x)), hi = __bfloat1622float2(asb(yr[jj][k].y));
		o.x += cf[k] * lo.x; o.y += cf[k] * lo.y; o.z += cf[k] * hi.x; o.w += cf[k] * hi.y;
	  }
	  const float2 wa = __bfloat1622float2(asb(wr[jj].x)), wb = __bfloat1622float2(asb(wr[jj].y));
	  o.x *= 1.f + wa.x; o.y *= 1.f + wa.y; o.z *= 1.f + wb.x; o.w *= 1.f + wb.y;
	  uint2 pk2;
	  pk2.x = asu(__floats2bfloat162_rn(o.x, o.y));
	  pk2.y = asu(__floats2bfloat162_rn(o.z, o.w));
	  *reinterpret_cast<uint2*>(p.out + (size_t)t * H + j) = pk2;
	}
  }
}

template <int NTH>
DEV void phase_d_s(const Params& p, const int* dpk, const float* dgk, int tid, int G, int cta, float* scf, const float* ssb) {
  const int M = p.M, chunks = phase_d_chunks<0>(M, G), cols = H / chunks;
  if (cta >= M * chunks) return;
  const int t = cta / chunks, j = (cta - t * chunks) * cols + tid * 4;
  const bool ok = tid * 4 < cols;
  uint2 yv[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) {
	const int pk = dpk[k];
	yv[k] = ok && pk >= 0 ? __ldcg(reinterpret_cast<const uint2*>(p.y + (size_t)pk * H + j)) : make_uint2(0u, 0u);
  }
  const uint2 wv = ok ? __ldg(reinterpret_cast<const uint2*>(p.nw + j)) : make_uint2(0u, 0u);
  if (tid < 8) {
	const int pkk = dpk[tid];
	scf[tid] = pkk >= 0 ? dgk[tid] * rsqrtf(__ldcg(ssb + pkk) * (1.f / H) + 1e-8f) : 0.f;
  }
  asm volatile("bar.sync 1, %0;" ::"n"(NTH) : "memory");
  if (!ok) return;
  float4 o = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
  for (int k = 0; k < 8; ++k) {
	const float cf = scf[k];
	const float2 lo = __bfloat1622float2(asb(yv[k].x)), hi = __bfloat1622float2(asb(yv[k].y));
	o.x += cf * lo.x; o.y += cf * lo.y; o.z += cf * hi.x; o.w += cf * hi.y;
  }
  const float2 wa = __bfloat1622float2(asb(wv.x)), wb = __bfloat1622float2(asb(wv.y));
  *reinterpret_cast<uint2*>(p.out + (size_t)t * H + j) =
	  make_uint2(asu(__floats2bfloat162_rn(o.x * (1.f + wa.x), o.y * (1.f + wa.y))), asu(__floats2bfloat162_rn(o.z * (1.f + wb.x), o.w * (1.f + wb.y))));
}

template <int NTH>
DEV void phase_d_l(const Params& p, const int* dpk, const float* dgk, int tid, int G, int cta, float* scf, const float* ssb) {
  static_assert(NTH * 8 == H, "8 columns per thread");
  const int M = p.M, j = tid * 8;
  const uint4 wv = __ldg(reinterpret_cast<const uint4*>(p.nw + j));
  for (int t = cta, ii = 0; t < M; t += G, ++ii) {
	uint4 yv[8];
#pragma unroll
	for (int k = 0; k < 8; ++k) {
	  const int pk = dpk[ii * 8 + k];
	  yv[k] = pk >= 0 ? __ldcg(reinterpret_cast<const uint4*>(p.y + (size_t)pk * H + j)) : make_uint4(0u, 0u, 0u, 0u);
	}
	if (ii == 0) {
	  if (tid < 32) {
		const int pkk = dpk[tid];
		float cf0 = 0.f;
		if (cta + (tid >> 3) * G < M && pkk >= 0) cf0 = dgk[tid] * rsqrtf(__ldcg(ssb + pkk) * (1.f / H) + 1e-8f);
		scf[tid] = cf0;
	  }
	  asm volatile("bar.sync 1, %0;" ::"n"(NTH) : "memory");
	}
	float o[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
	for (int k = 0; k < 8; ++k) {
	  const float cf = scf[ii * 8 + k];
	  const uint32_t w4[4] = {yv[k].x, yv[k].y, yv[k].z, yv[k].w};
#pragma unroll
	  for (int q = 0; q < 4; ++q) {
		const float2 f = __bfloat1622float2(asb(w4[q]));
		o[2 * q] += cf * f.x;
		o[2 * q + 1] += cf * f.y;
	  }
	}
	const uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w};
	uint32_t r[4];
#pragma unroll
	for (int q = 0; q < 4; ++q) {
	  const float2 f = __bfloat1622float2(asb(ww[q]));
	  r[q] = asu(__floats2bfloat162_rn(o[2 * q] * (1.f + f.x), o[2 * q + 1] * (1.f + f.y)));
	}
	*reinterpret_cast<uint4*>(p.out + (size_t)t * H + j) = make_uint4(r[0], r[1], r[2], r[3]);
  }
}

DEV void phase_d_one(const Params& p, const int* off, int tid, int cta, const float* ssb) {
  constexpr int CHUNKS = 8;
  constexpr int COLS = H / CHUNKS;
  if (cta >= CHUNKS || tid * 4 >= COLS) return;
  const int lane = tid & 31, j = cta * COLS + tid * 4;
  int pk[8];
  uint2 yr[8];
  float cf[8];
#pragma unroll
  for (int k=0;k<8;++k) {
	const unsigned e=(unsigned)(ld_ri(p.ids+k)-p.local_start);
	pk[k]=e<32u?off[e]:-1;
	yr[k]=pk[k]>=0?__ldcg(reinterpret_cast<const uint2*>(p.y+(size_t)pk[k]*H+j)):make_uint2(0u,0u);
  }
  const uint2 wr=__ldg(reinterpret_cast<const uint2*>(p.nw+j));
  float cf0=0.f;
  if (lane<8) {
	const unsigned e=(unsigned)(ld_ri(p.ids+lane)-p.local_start);
	if(e<32u) cf0=ld_rf(p.tw+lane)*rsqrtf(__ldcg(ssb+off[e])*(1.f/H)+1e-8f);
  }
#pragma unroll
  for (int k=0;k<8;++k) cf[k]=__shfl_sync(0xffffffffu,cf0,k);
  float4 o=make_float4(0.f,0.f,0.f,0.f);
#pragma unroll
  for (int k=0;k<8;++k) {
	const float2 lo=__bfloat1622float2(asb(yr[k].x)),hi=__bfloat1622float2(asb(yr[k].y));
	o.x+=cf[k]*lo.x;o.y+=cf[k]*lo.y;o.z+=cf[k]*hi.x;o.w+=cf[k]*hi.y;
  }
  const float2 wa=__bfloat1622float2(asb(wr.x)),wb=__bfloat1622float2(asb(wr.y));
  o.x*=1.f+wa.x;o.y*=1.f+wa.y;o.z*=1.f+wb.x;o.w*=1.f+wb.y;
  *reinterpret_cast<uint2*>(p.out+j)=make_uint2(asu(__floats2bfloat162_rn(o.x,o.y)),asu(__floats2bfloat162_rn(o.z,o.w)));
}

constexpr int SMALL_SW1 = 2;
constexpr int SMALL_SWD1 = 20;
constexpr int SMALL_SWD2 = 30;
constexpr int SMALL_SW2 = 3;
DEV int rsplit(int c, int NGv, int UE, int S, int G) {
  const unsigned C = ((unsigned)c * (unsigned)(NGv * (UE + S))) / (unsigned)G;
  const int g = (int)(C / (unsigned)(UE + S)), o = (int)(C - (unsigned)g * (UE + S)) - S;
  return g * UE + max(o, 0);
}

template <int TOKG, bool ONE = false>
struct Smem {
  static constexpr int NS = 3;
  static constexpr int OFF_STAGE = 0;
  static constexpr int OFF_X = OFF_STAGE + NS * UNIT_BYTES;
  static constexpr int OFF_X2 = OFF_X + (ONE ? 1 : TOKG) * XS;
  static constexpr int OFF_RED = OFF_X2 + (ONE ? 8 : 0) * XS;
  static constexpr int RED_BYTES = NCW * 16 * (ONE ? 1 : TOKG) * 4;
  static constexpr int OFF_PAIRS = OFF_RED + 2 * RED_BYTES;
  static constexpr int OFF_TOKMASK = OFF_PAIRS + NCW * 512;
  static constexpr int OFF_CBAL = OFF_TOKMASK + MMAX * 4;
  static constexpr int OFF_CPRE = OFF_CBAL + NCHUNK * 32 * 4;
  static constexpr int OFF_MISC = OFF_CPRE + NCHUNK * 32 * 4;
  static constexpr int OFF_NW = OFF_MISC + 4 * (32 + 33 + 33 + 16 + 8 + 128 + 6 + 72);
  static constexpr int OFF_BAR = OFF_NW + H * 2;
  static constexpr int NBAR = 2 * NS + 5 + (ONE ? 8 : 0);
  static constexpr int TOTAL = OFF_BAR + 8 * NBAR;
};

struct UnitIter {
  int e;
  DEV UnitIter() : e(0) {}
  DEV int expert(const int* gbase, int g) {
	if (gbase[e + 1] <= g) {
	  int lo = e, hi = 32;
	  while (hi - lo > 1) {
		const int mid = (lo + hi) >> 1;
		if (gbase[mid] <= g) lo = mid; else hi = mid;
	  }
	  e = lo;
	}
	return e;
  }
};

template <int TOKG, bool FAST, bool DUAL, bool ONE = false>
__global__ void __launch_bounds__(NTHREADS + (ONE ? 32 : 0), 1) moe_kernel(Params p) {
  constexpr int NTH_ = NTHREADS + (ONE ? 32 : 0);
  if constexpr (ONE) p.M = 1;
  using L = Smem<TOKG, ONE>;
  constexpr int GT = DUAL ? 2 * TOKG : TOKG;
  static_assert(SMALL_W16 != SMALL_W8, "16-token groups are told apart by their cost weight");
  constexpr int NS = L::NS;
  constexpr int NT = TOKG / 8;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint32_t* tokmask = reinterpret_cast<uint32_t*>(smem + L::OFF_TOKMASK);
  uint32_t* cbal = reinterpret_cast<uint32_t*>(smem + L::OFF_CBAL);
  int* cpre = reinterpret_cast<int*>(smem + L::OFF_CPRE);
  int* cnt = reinterpret_cast<int*>(smem + L::OFF_MISC);
  int* off = cnt + 32;
  int* gbase = off + 33;
  int* toklist = gbase + 33;
  int* flag = toklist + 16;
  volatile int* xissued = flag + 1;
  int* dpk = flag + 8;
  float* dgk = reinterpret_cast<float*>(dpk + 64);
  int* gcost = reinterpret_cast<int*>(dgk + 64) + 6;
  float* redbase = reinterpret_cast<float*>(smem + L::OFF_RED);
  constexpr int RED_BYTES_F = L::RED_BYTES / 4;
  const uint32_t bar_full = smem_u32(smem + L::OFF_BAR);
  const uint32_t bar_empty = bar_full + 8 * NS;
  const uint32_t bar_redfull = bar_empty + 8 * NS;
  const uint32_t bar_redfree = bar_redfull + 16;
  const uint32_t bar_x = bar_redfree + 16;
  const uint32_t bar_x2 = bar_x + 8;
  static_assert((L::OFF_BAR + 16 * NS) % 16 == 0, "partial-sum barriers 16-byte aligned");
  const uint32_t stage0 = smem_u32(smem + L::OFF_STAGE);
  const uint32_t xbuf = smem_u32(smem + L::OFF_X);

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int M = p.M, ls = p.local_start;
  const int nchunks = (M + 31) >> 5;

  const int G = gridDim.x, cta = blockIdx.x;
  bool pre = false;
  unsigned long long tk = 0;
  if (tid == WARP_EPI * 32) tk = atomicAdd(reinterpret_cast<unsigned long long*>(p.sync + SYNC_TICKET), 1ull);
  if (warp == WARP_PROD && lane == 0) {
	for (int s = 0; s < NS; ++s) {
	  mbar_init(bar_full + 8 * s, 1);
	  mbar_init(bar_empty + 8 * s, NCW);
	}
	mbar_init(bar_x, 1);
	if (ONE)
	  for (int b = 0; b < 8; ++b) mbar_init(bar_x2 + 8 * b, 1);
	for (int b = 0; b < 2; ++b) {
	  mbar_init(bar_redfull + 8 * b, NCT);
	  mbar_init(bar_redfree + 8 * b, 32);
	}
	xissued[0] = 0;
	asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  if (p.rflag) {
	if (tid == WARP_EPI * 32) {
	  const int* rf = p.sync + (int)((tk / (unsigned long long)gridDim.x) & 1ull) * SYNC_BANK + SYNC_RFLAG;
	  while (ld_acquire(rf) < M) __nanosleep(16);
	}
	__syncthreads();
  } else {
	asm volatile("griddepcontrol.wait;" ::: "memory");
	asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
	if (tid == WARP_EPI * 32 + 32 && LPREFX)
	  for (int r = blockIdx.x; r < M; r += gridDim.x) prefetch_l2(p.x + (size_t)r * H, H * 2);
  }
  if (SMALL_FAST_START && warp == WARP_PROD && nchunks == 1) {
	uint32_t m = 0;
	if (lane < M) {
	  const int4* r = reinterpret_cast<const int4*>(p.ids + lane * 8);
	  const int4 v0 = ld_ri4(r), v1 = ld_ri4(r + 1);
	  const int ev[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
#pragma unroll
	  for (int k = 0; k < 8; ++k) {
		const unsigned le = (unsigned)(ev[k] - ls);
		if (le < 32u) m |= 1u << le;
	  }
	}
	uint32_t mine = 0;
	if constexpr (ONE) {
	  m = __shfl_sync(0xffffffffu, m, 0);
	  mine = (m >> lane) & 1u;
	} else {
	mine = bit_transpose32(m, lane);
	}
	if (DUAL) {
	  const int run = __popc(mine);
	  const int ng = (run + GT - 1) / GT;
	  const int nd = ng > 0 ? ng - 1 + (run - (ng - 1) * GT > TOKG ? 1 : 0) : 0;
	  const int cost = nd * SMALL_W16 + (ng - nd) * SMALL_W8;
	  int cs = cost, sgp = ng;
#pragma unroll
	  for (int d = 1; d < 32; d <<= 1) {
		const int b = __shfl_up_sync(0xffffffffu, cs, d), b2 = __shfl_up_sync(0xffffffffu, sgp, d);
		if (lane >= d) { cs += b; sgp += b2; }
	  }
	  constexpr int SP = SMALL_W16 * U1E + SMALL_SWD1;
	  const unsigned CT = (unsigned)__shfl_sync(0xffffffffu, cs, 31) * U1E + (unsigned)__shfl_sync(0xffffffffu, sgp, 31) * SMALL_SWD1;
	  const int C = (int)(((unsigned)cta * CT + G - 1) / G), C1 = (int)(((unsigned)(cta + 1) * CT + G - 1) / G);
	  const uint32_t hit = __ballot_sync(0xffffffffu, ng > 0 && cs * U1E + sgp * SMALL_SWD1 - (nd == ng ? SMALL_W16 : SMALL_W8) >= C);
	  if (hit) {
		const int e = __ffs(hit) - 1;
		const int e0c = (cs - cost) * U1E + (sgp - ng) * SMALL_SWD1, rel = C - e0c;
		int j = 0, t = 0;
		if (rel > 0) {
		  j = min(rel / SP, ng - 1);
		  const int w = j < nd ? SMALL_W16 : SMALL_W8;
		  t = (max(rel - j * SP - SMALL_SWD1, 0) + w - 1) / w;
		  if (t >= U1E) { ++j; t = 0; }
		}
		const bool go = __shfl_sync(0xffffffffu, e0c + j * SP + SMALL_SWD1 + t * (j < nd ? SMALL_W16 : SMALL_W8) < C1, e);
		t = __shfl_sync(0xffffffffu, t, e);
		if (go && lane == 0) {
		  mbar_expect_tx(bar_full, UNIT_BYTES);
		  tma_load(stage0, p.w13 + ((size_t)(ls + e) * U1E + t) * UNIT_BYTES, UNIT_BYTES, bar_full,
				   policy_evict_first());
		}
		pre = go;
	  }
	} else {
	const int ng = (__popc(mine) + TOKG - 1) / TOKG;
	int sg = ng;
#pragma unroll
	for (int d = 1; d < 32; d <<= 1) {
	  const int b = __shfl_up_sync(0xffffffffu, sg, d);
	  if (lane >= d) sg += b;
	}
	const int NG0 = __shfl_sync(0xffffffffu, sg, 31), U10 = NG0 * U1E;
	const int b0 = ONE ? cta : rsplit(cta, NG0, U1E, SMALL_SW1, G);
	const int e0 = ONE ? (cta < U10 ? cta + 1 : cta) : rsplit(cta + 1, NG0, U1E, SMALL_SW1, G);
	if (e0 > b0) {
	  const int g = b0 >> 9;
	  const uint32_t hit = __ballot_sync(0xffffffffu, sg - ng <= g && g < sg);
	  const int e = __ffs(hit) - 1;
	  if (lane == 0) {
		mbar_expect_tx(bar_full, UNIT_BYTES);
		tma_load(stage0, p.w13 + ((size_t)(ls + e) * U1E + (b0 & (U1E - 1))) * UNIT_BYTES, UNIT_BYTES,
				 bar_full, policy_evict_first());
	  }
	  pre = true;
	}
	}
  }
  for (int i = tid; i < H / 8; i += NTH_)
	reinterpret_cast<uint4*>(smem + L::OFF_NW)[i] = __ldg(reinterpret_cast<const uint4*>(p.nw) + i);
  if constexpr (ONE) {
	if (warp == 0) {
	  const int4 v0 = ld_ri4(reinterpret_cast<const int4*>(p.ids));
	  const int4 v1 = ld_ri4(reinterpret_cast<const int4*>(p.ids) + 1);
	  const int ev[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
	  uint32_t m = 0;
#pragma unroll
	  for (int k = 0; k < 8; ++k) {
		const unsigned le = (unsigned)(ev[k] - ls);
		if (le < 32u) m |= 1u << le;
	  }
	  const int n = (m >> lane) & 1u;
	  const int o = __popc(m & ((1u << lane) - 1u));
	  cnt[lane] = n;
	  off[lane] = gbase[lane] = o;
	  cbal[lane] = n;
	  cpre[lane] = 0;
	  if (lane == 31) { off[32] = gbase[32] = __popc(m); }
	}
  } else {
  for (int t = tid; t < nchunks * 32; t += NTH_) {
	uint32_t m = 0;
	if (t < M) {
	  const int4* r = reinterpret_cast<const int4*>(p.ids + t * 8);
	  const int4 v0 = ld_ri4(r), v1 = ld_ri4(r + 1);
	  const int e[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
#pragma unroll
	  for (int k = 0; k < 8; ++k) {
		const unsigned le = (unsigned)(e[k] - ls);
		if (le < 32u) m |= 1u << le;
	  }
	}
	tokmask[t] = m;
  }
  if (warp < nchunks) asm volatile("bar.sync 3, %0;" ::"r"(nchunks * 32) : "memory");
  if (warp < nchunks) {
	const uint32_t m = tokmask[warp * 32 + lane];
	cbal[warp * 32 + lane] = bit_transpose32(m, lane);
  }
  if (warp < nchunks) asm volatile("bar.sync 3, %0;" ::"r"(nchunks * 32) : "memory");
  if (warp == 0) {
	int run = 0;
	for (int c = 0; c < nchunks; ++c) {
	  cpre[c * 32 + lane] = run;
	  run += __popc(cbal[c * 32 + lane]);
	}
	const int ng = (run + GT - 1) / GT;
	const int nd = DUAL && ng > 0 ? ng - 1 + (run - (ng - 1) * GT > TOKG ? 1 : 0) : 0;
	const int cost = nd * SMALL_W16 + (ng - nd) * SMALL_W8;
	int so = run, sg = ng, cs = cost, ds = nd;
#pragma unroll
	for (int d = 1; d < 32; d <<= 1) {
	  const int a = __shfl_up_sync(0xffffffffu, so, d), b = __shfl_up_sync(0xffffffffu, sg, d);
	  int a2 = 0, b2 = 0;
	  if (DUAL) { a2 = __shfl_up_sync(0xffffffffu, cs, d); b2 = __shfl_up_sync(0xffffffffu, ds, d); }
	  if (lane >= d) { so += a; sg += b; cs += a2; ds += b2; }
	}
	cnt[lane] = run;
	off[lane] = so - run;
	gbase[lane] = sg - ng;
	if (lane == 31) { off[32] = so; gbase[32] = sg; }
	if (DUAL) {
	  for (int j = 0; j < ng; ++j) gcost[sg - ng + j] = cs - cost + j * SMALL_W16;
	  if (lane == 31) { gcost[sg] = cs; gcost[66] = ds; }
	  const int NGt = __shfl_sync(0xffffffffu, sg, 31), CS = __shfl_sync(0xffffffffu, cs, 31);
	  const int wl = nd == ng ? SMALL_W16 : SMALL_W8;
	  auto first_unit = [&](int c, auto UEc) -> int {
		constexpr int UE = decltype(UEc)::value;
		constexpr int S = UE == U1E ? SMALL_SWD1 : SMALL_SWD2, SP = SMALL_W16 * UE + S;
		const int C = (int)(((unsigned)c * (CS * UE + NGt * S) + G - 1) / G);
		const uint32_t hit = __ballot_sync(0xffffffffu, ng > 0 && cs * UE + sg * S - wl >= C);
		const int rel = max(C - ((cs - cost) * UE + (sg - ng) * S), 0);
		int j = max(min(rel / SP, ng - 1), 0);
		const int r2 = max(rel - j * SP - S, 0);
		int t = j < nd ? (r2 + SMALL_W16 - 1) / SMALL_W16 : (r2 + SMALL_W8 - 1) / SMALL_W8;
		j = t >= UE ? j + 1 : j;
		t = t >= UE ? 0 : t;
		const int v = __shfl_sync(0xffffffffu, (sg - ng + j) * UE + t, (__ffs(hit) - 1) & 31);
		return hit ? v : NGt * UE;
	  };
	  const int r0 = first_unit(cta, std::integral_constant<int, U1E>());
	  const int r1 = first_unit(cta + 1, std::integral_constant<int, U1E>());
	  const int r2 = first_unit(cta, std::integral_constant<int, U2E>());
	  const int r3 = first_unit(cta + 1, std::integral_constant<int, U2E>());
	  if (lane == 0) { gcost[67] = r0; gcost[68] = r1; gcost[69] = r2; gcost[70] = r3; }
	}
  }
  }
  if (tid == WARP_EPI * 32) flag[2] = (int)((tk / (unsigned long long)G) & 1ull);
  __syncthreads();
  if (p.rflag) {
	asm volatile("griddepcontrol.wait;" ::: "memory");
	asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
	if (tid == WARP_EPI * 32 + 32 && LPREFX)
	  for (int r = blockIdx.x; r < M; r += gridDim.x) prefetch_l2(p.x + (size_t)r * H, H * 2);
  }
  if (!ONE && warp == 1) phase_d_tables(p, off, cpre, cbal, dpk, dgk, lane, gridDim.x, blockIdx.x);

  const int NG = gbase[32];
  const int U1 = NG * U1E, U2 = NG * U2E;
  const int bank = flag[2];
  int* const sy = p.sync + bank * SYNC_BANK;
  float* const ssb = p.ss + bank * SS_BANK;
  auto rstart = [&](int c, int UE) -> int { return rsplit(c, NG, UE, UE == U1E ? SMALL_SW1 : SMALL_SW2, G); };
  const int u1b = DUAL ? gcost[67] : rstart(cta, U1E), u1e = DUAL ? gcost[68] : rstart(cta + 1, U1E);
  const int u2b = DUAL ? gcost[69] : rstart(cta, U2E), u2e = DUAL ? gcost[70] : rstart(cta + 1, U2E);
  const int U2V = DUAL ? (NG + gcost[66]) * U2E : U2;
  const int ust = ONE ? G : 1;
  const int v1b = ONE ? cta : u1b, v1e = ONE ? U1 : u1e, v2b = ONE ? cta : u2b, v2e = ONE ? U2 : u2e;

  if (warp == WARP_PROD) {
	if (lane == 0) {
	  const uint64_t pol = policy_evict_first();
	  int it = 0, ps = 0, pph = 0;
	  for (int ph = 0; ph < 2; ++ph) {
		UnitIter ui;
		const int ub = ph ? v2b : v1b, ue = ph ? v2e : v1e, UE = ph ? U2E : U1E, sh = ph ? 8 : 9;
		const uint8_t* base = ph ? p.w2 : p.w13;
		for (int u = ub; u < ue; u += ust, ++it) {
		  const int g = u >> sh, tile = u & (UE - 1);
		  const int e = ui.expert(gbase, g);
		  if (it == 0 && pre) {
			++ps;
			continue;
		  }
		  mbar_wait(bar_empty + 8 * ps, pph ^ 1);
		  if (it == 1 && v1e > v1b) while (xissued[0] == 0) {}
		  const int s = ps;
		  if (++ps == NS) { ps = 0; pph ^= 1; }
		  mbar_expect_tx(bar_full + 8 * s, UNIT_BYTES);
		  tma_load(stage0 + s * UNIT_BYTES, base + ((size_t)(ls + e) * UE + tile) * UNIT_BYTES, UNIT_BYTES,
				   bar_full + 8 * s, pol);
		}
	  }
	}
	return;
  }
  if (ONE && warp == WARP_EPI + NEPI) {
	if (lane == 0) {
	  UnitIter ui;
	  const uint64_t polk = policy_evict_last();
	  const uint32_t xbuf2 = smem_u32(smem + L::OFF_X2);
	  int lastg = -1;
	  for (int u = v2b; u < v2e; u += ust) {
		const int g = u >> 8;
		if (g == lastg) continue;
		lastg = g;
		const int e = ui.expert(gbase, g);
		while (ld_acquire(sy + g) < U1E) __nanosleep(64);
		fence_proxy_async();
		mbar_expect_tx(bar_x2 + 8 * g, 8192);
		tma_load(xbuf2 + g * XS, p.inter + (size_t)off[e] * H, 8192, bar_x2 + 8 * g, polk);
	  }
	}
	return;
  }

  if (warp >= WARP_EPI && warp < WARP_EPI + NEPI) {
	const int epi = warp - WARP_EPI;
	if (epi == 0) {
	  int* const osy = p.sync + (bank ^ 1) * SYNC_BANK;
	  float* const oss = p.ss + (bank ^ 1) * SS_BANK;
	  for (int i = cta + lane * G; i < SYNC_ZERO; i += 32 * G) osy[i] = 0;
	  for (int i = cta + lane * G; i < SS_BANK; i += 32 * G) oss[i] = 0.f;
	}
	uint32_t it = 0;
	for (int ph = 0; ph < 2; ++ph) {
	  UnitIter ui;
	  const int ub = ph ? v2b : v1b, ue = ph ? v2e : v1e, UE = ph ? U2E : U1E, sh = ph ? 8 : 9;
	  int curg = -1, ndone = 0, n = 0, p0 = 0;
	  float sc = 0.f;
	  constexpr int NJ2 = ONE ? 1 : TOKG / 4;
	  float ssacc[NJ2];
#pragma unroll
	  for (int j = 0; j < NJ2; ++j) ssacc[j] = 0.f;
	  auto flush_ss = [&]() {
#pragma unroll
		for (int j = 0; j < NJ2; ++j) {
		  const int tn = ONE ? (lane >> 4) + 2 * j : 2 * (lane & 3) + j;
		  if ((ONE ? (lane & 15) : (lane >> 2)) == 0 && tn < n) atomicAdd(ssb + p0 + tn, ssacc[j]);
		  ssacc[j] = 0.f;
		}
	  };
	  int curk = -1;
	  for (int u = ub; u < ue; u += ust) {
		const int g = u >> sh, tile = u & (UE - 1);
		const int halves = DUAL && gcost[g + 1] - gcost[g] == SMALL_W16 ? 2 : 1;
		for (int hh = 0; hh < halves; ++hh, ++it) {
		if (NEPI > 1 && it % NEPI != epi) continue;
		if (g * 2 + hh != curk) {
		  if (ph == 0 && curg >= 0 && g != curg) {
			asm volatile("fence.acq_rel.gpu;" ::: "memory");
			__syncwarp();
			if (lane == 0) atomicAdd(sy + curg, ndone);
			ndone = 0;
		  }
		  if (ph == 1 && curk >= 0) flush_ss();
		  const int e = ui.expert(gbase, g);
		  const int lo = (g - gbase[e]) * GT + hh * TOKG;
		  n = min(TOKG, cnt[e] - lo);
		  p0 = off[e] + lo;
		  sc = (ph ? p.gs2[ls + e] : p.gs13[ls + e]) * p.scale_fix;
		  curg = g;
		  curk = g * 2 + hh;
		}
		const int rb2 = it % NEPI;
		const float* red = redbase + rb2 * RED_BYTES_F;
		mbar_wait(bar_redfull + 8 * rb2, (it / NEPI) & 1);
		if (ph == 0 && !ONE) {
		  const int r = lane >> 2, tp = 2 * (lane & 3);
		  float2 a = make_float2(0.f, 0.f), b = make_float2(0.f, 0.f);
#pragma unroll
		  for (int w = 0; w < NCW; ++w) {
			const float4 x = *reinterpret_cast<const float4*>(red + (w * 32 + lane) * 4);
			a.x += x.x; a.y += x.y; b.x += x.z; b.y += x.w;
		  }
		  mbar_arrive(bar_redfree + 8 * rb2);
		  const float gs[2] = {a.x * sc, a.y * sc}, us[2] = {b.x * sc, b.y * sc};
#pragma unroll
		  for (int j = 0; j < 2; ++j) {
			const int tn = tp + j;
			if (tn < n) {
			  const float gt = gs[j];
			  p.inter[(size_t)(p0 + tn) * H + tile * 8 + r] = __float2bfloat16_rn(gt / (1.f + __expf(-gt)) * us[j]);
			}
		  }
		} else if (ph == 1 && !ONE) {
		  const int r = lane >> 2, tp = 2 * (lane & 3);
		  float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll 8
		  for (int w = 0; w < NCW; ++w) {
			const float4 x = *reinterpret_cast<const float4*>(red + (w * 32 + lane) * 4);
			a.x += x.x; a.y += x.y; a.z += x.z; a.w += x.w;
		  }
		  mbar_arrive(bar_redfree + 8 * rb2);
		  const float v[4] = {a.x * sc, a.y * sc, a.z * sc, a.w * sc};
		  const __nv_bfloat16* nwr = reinterpret_cast<const __nv_bfloat16*>(smem + L::OFF_NW) + tile * 16 + r;
		  const float w1a = 1.f + __bfloat162float(nwr[0]), w1b = 1.f + __bfloat162float(nwr[8]);
#pragma unroll
		  for (int j = 0; j < 2; ++j) {
			const int tn = tp + j;
			if (tn < n) {
			  __nv_bfloat16* yr = p.y + (size_t)(p0 + tn) * H + tile * 16 + r;
			  yr[0] = __float2bfloat16_rn(v[j]);
			  yr[8] = __float2bfloat16_rn(v[2 + j]);
			}
			float qa = v[j] * w1a, qb = v[2 + j] * w1b;
			qa *= qa;
			qb *= qb;
			float q2 = __fadd_rn(qa, qb);
#pragma unroll
			for (int d = 16; d > 2; d >>= 1) q2 += __shfl_xor_sync(0xffffffffu, q2, d);
			ssacc[j] += q2;
		  }
		} else if (ph == 0) {
		  constexpr int NJ = ONE ? 1 : TOKG / 4;
		  float gsum[NJ], usum[NJ];
		  const int r = lane & 7, nb = lane >> 3;
#pragma unroll
		  for (int j = 0; j < NJ; ++j) {
			const int tn = nb + 4 * j;
			float a = 0.f, b = 0.f;
#pragma unroll
			for (int w = 0; w < NCW; ++w) {
			  a += red[(w * 16 + r) * (ONE ? 1 : TOKG) + (ONE ? 0 : tn)];
			  b += red[(w * 16 + r + 8) * (ONE ? 1 : TOKG) + (ONE ? 0 : tn)];
			}
			gsum[j] = a * sc;
			usum[j] = b * sc;
		  }
		  mbar_arrive(bar_redfree + 8 * rb2);
#pragma unroll
		  for (int j = 0; j < NJ; ++j) {
			const int tn = nb + 4 * j;
			if (tn < n) {
			  const float gt = gsum[j];
			  const float h = gt / (1.f + __expf(-gt)) * usum[j];
			  p.inter[(size_t)(p0 + tn) * H + tile * 8 + r] = __float2bfloat16_rn(h);
			}
		  }
		} else {
		  constexpr int NJ = ONE ? 1 : TOKG / 2;
		  float v[NJ];
		  const int r = lane & 15, nb = lane >> 4;
#pragma unroll
		  for (int j = 0; j < NJ; ++j) {
			const int tn = nb + 2 * j;
			float a = 0.f;
#pragma unroll
			for (int w = 0; w < NCW; ++w) a += red[(w * 16 + r) * (ONE ? 1 : TOKG) + (ONE ? 0 : tn)];
			v[j] = a * sc;
		  }
		  mbar_arrive(bar_redfree + 8 * rb2);
		  const float w1 = 1.f + __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(smem + L::OFF_NW)[tile * 16 + r]);
#pragma unroll
		  for (int j = 0; j < NJ; ++j) {
			const int tn = nb + 2 * j;
			if (tn < n) p.y[(size_t)(p0 + tn) * H + tile * 16 + r] = __float2bfloat16_rn(v[j]);
			float q2 = v[j] * w1;
			q2 *= q2;
#pragma unroll
			for (int d = 8; d; d >>= 1) q2 += __shfl_xor_sync(0xffffffffu, q2, d);
			ssacc[j] += q2;
		  }
		}
		++ndone;
		}
	  }
	  if (ph == 1 && curg >= 0) flush_ss();
	  asm volatile("fence.acq_rel.gpu;" ::: "memory");
	  __syncwarp();
	  if (lane == 0) {
		if (ph == 0 && curg >= 0) atomicAdd(sy + curg, ndone);
		if (ph == 1 && ndone > 0) atomicAdd(sy + SYNC_CNT2, ndone);
	  }
	}
	return;
  }

  static_assert(TOKG == 8, "consumer loop: 8-token groups");
  const int g8 = lane >> 2, t4 = lane & 3;
  const uint64_t pol_keep = policy_evict_last();
  uint32_t it = 0;
  uint32_t xphase = 0;
  const int slice = warp >> 1, kg0 = (warp & 1) * 4;
  const uint32_t xlane = opaque_u32(xbuf + (ONE ? 0 : (lane & 7) * XS) + (256 * warp + 8 * (lane >> 3)) * 2);
  const uint32_t qaddr = opaque_u32(stage0 + slice * SLICE_BYTES + kg0 * 512 + lane * 16);
  const uint32_t saddr = opaque_u32(stage0 + slice * SLICE_BYTES + 4096 + (kg0 + (lane >> 3)) * 64 + (lane & 7) * 8);
  const uint32_t pbase = smem_u32(smem + L::OFF_PAIRS + warp * 512);
  const uint32_t pst = opaque_u32(pbase + lane * 16);
  const uint32_t pld = opaque_u32(pbase + g8 * 16);
  const uint32_t raddr = opaque_u32(smem_u32(redbase) + (ONE ? (warp * 16 + g8) * 4 : (warp * 32 + lane) * 16));
  static_assert(NEPI == 2, "consumer loops: two partial-sum buffers");
  const uint32_t dxs = opaque_u32(raddr ^ (raddr + L::RED_BYTES));
  uint32_t rf = bar_redfree, st = raddr, pr = 1, rb = 0;
  const uint32_t t4z = ONE ? opaque_u32(t4) : 0u;
  uint32_t bfr[4][8];
  int s = 0;
  uint32_t cph = 0;

  for (int ph = 0; ph < 2; ++ph) {
	UnitIter ui;
	const int ub = ph ? v2b : v1b, ue = ph ? v2e : v1e, sh = ph ? 8 : 9;
	for (int u0 = ub; u0 < ue;) {
	  const int g = u0 >> sh;
	  const int u1 = (int)opaque_u32((uint32_t)(ONE ? min(ue, u0 + ((((g + 1) << sh) - u0 + ust - 1) / ust) * ust)
													: min(ue, (g + 1) << sh)));
	  const uint32_t itend = it + (uint32_t)(u1 - u0);
	  bool dual = false;
	  if (ONE && ph == 1) {
		mbar_wait(bar_x2 + 8 * g, 0);
		const uint32_t xl = xlane + (uint32_t)(L::OFF_X2 - L::OFF_X) + (uint32_t)g * XS;
#pragma unroll
		for (int kg = 0; kg < 4; ++kg) {
		  ldsm_x4(bfr[kg][0], bfr[kg][1], bfr[kg][2], bfr[kg][3], xl + kg * 128);
		  ldsm_x4(bfr[kg][4], bfr[kg][5], bfr[kg][6], bfr[kg][7], xl + kg * 128 + 64);
		}
	  } else if (!ONE || it == 0) {
		if (it > 0) bar_consumers();
		const int e = ui.expert(gbase, g);
		const int lo = (g - gbase[e]) * GT;
		const int n = min(GT, cnt[e] - lo);
		const int p0 = off[e] + lo;
		dual = DUAL && n > TOKG;
		const int n0 = min(n, TOKG);
		if (warp == 0) {
		  if (ph == 0) {
			for (int c = 0; c < nchunks; ++c) {
			  const uint32_t b = cbal[c * 32 + e];
			  if ((b >> lane) & 1u) {
				const int r = cpre[c * 32 + e] + __popc(b & ((1u << lane) - 1u)) - lo;
				if (r >= 0 && r < n) toklist[r] = c * 32 + lane;
			  }
			}
			__syncwarp();
			if (lane == 0) {
			  if (it > 0) fence_proxy_async_smem();
			  mbar_expect_tx(bar_x, n0 * 8192);
			}
			__syncwarp();
			if (lane < n0) tma_load(xbuf + lane * XS, p.x + (size_t)toklist[lane] * H, 8192, bar_x, pol_keep);
			__syncwarp();
			if (lane == 0) xissued[0] = 1;
		  } else {
			if (lane == 0) {
			  while (ld_acquire(sy + g) < U1E * (dual ? 2 : 1)) __nanosleep(32);
			  fence_proxy_async();
			  fence_proxy_async_smem();
			  mbar_expect_tx(bar_x, n0 * 8192);
			}
			__syncwarp();
			if (lane < n0) tma_load(xbuf + lane * XS, p.inter + (size_t)(p0 + lane) * H, 8192, bar_x, pol_keep);
		  }
		}
		mbar_wait(bar_x, xphase);
		xphase ^= 1;
#pragma unroll
		for (int kg = 0; kg < 4; ++kg) {
		  ldsm_x4(bfr[kg][0], bfr[kg][1], bfr[kg][2], bfr[kg][3], xlane + kg * 128);
		  ldsm_x4(bfr[kg][4], bfr[kg][5], bfr[kg][6], bfr[kg][7], xlane + kg * 128 + 64);
		}
		if (dual) {
		  bar_consumers();
		  if (warp == 0) {
			if (lane == 0) {
			  fence_proxy_async_smem();
			  mbar_expect_tx(bar_x, (n - TOKG) * 8192);
			}
			__syncwarp();
			if (lane < n - TOKG)
			  tma_load(xbuf + lane * XS, ph ? p.inter + (size_t)(p0 + TOKG + lane) * H : p.x + (size_t)toklist[TOKG + lane] * H,
					   8192, bar_x, pol_keep);
		  }
		  mbar_wait(bar_x, xphase);
		  xphase ^= 1;
		}
	  }
	  if (DUAL && dual) {
		const uint32_t frb = opaque_u32(rf ^ 8u), srb = opaque_u32(st ^ dxs);
		uint32_t pa = pr, pb = pr ^ rb;
		const uint32_t itend2 = it + 2u * (uint32_t)(u1 - u0);
		for (; it != itend2; it += 2) {
		  mbar_wait(bar_full + 8 * s, cph);
		  const uint32_t soff = (uint32_t)s * UNIT_BYTES;
		  {
			uint32_t s0, s1;
			lds64(s0, s1, saddr + soff);
			sts128(pst, scale_pair<FAST>(s0, s1, 0), scale_pair<FAST>(s0, s1, 1), scale_pair<FAST>(s0, s1, 2),
				   scale_pair<FAST>(s0, s1, 3));
		  }
		  __syncwarp();
		  float acc[4] = {0.f, 0.f, 0.f, 0.f}, acc2[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
		  for (int kg = 0; kg < 4; ++kg) {
			uint32_t q[4], sp[4], b2[8];
			lds128(q[0], q[1], q[2], q[3], qaddr + soff + kg * 512);
			lds128(sp[0], sp[1], sp[2], sp[3], pld + kg * 128);
			ldsm_x4(b2[0], b2[1], b2[2], b2[3], xlane + kg * 128);
			ldsm_x4(b2[4], b2[5], b2[6], b2[7], xlane + kg * 128 + 64);
#pragma unroll
			for (int kb = 0; kb < 4; ++kb) {
			  uint32_t a0, a1, a2, a3;
			  dequant_mw<FAST>(kb & 1, q[kb & ~1], q[kb | 1], sp[kb], a0, a1, a2, a3);
			  mma_bf16(acc, a0, a1, a2, a3, bfr[kg][2 * kb], bfr[kg][2 * kb + 1]);
			  mma_bf16(acc2, a0, a1, a2, a3, b2[2 * kb], b2[2 * kb + 1]);
			}
		  }
		  fence_proxy_async_smem();
		  __syncwarp();
		  if (lane == 0) mbar_arrive(bar_empty + 8 * s);
		  if (++s == NS) { s = 0; cph ^= 1; }
		  mbar_wait(rf, pa);
		  sts128(st, __float_as_uint(acc[0]), __float_as_uint(acc[1]), __float_as_uint(acc[2]), __float_as_uint(acc[3]));
		  mbar_arrive(rf - 16);
		  mbar_wait(frb, pb);
		  sts128(srb, __float_as_uint(acc2[0]), __float_as_uint(acc2[1]), __float_as_uint(acc2[2]), __float_as_uint(acc2[3]));
		  mbar_arrive(frb - 16);
		  pa ^= 1u;
		  pb ^= 1u;
		}
		pr = pa;
		u0 = u1;
		continue;
	  }
	  for (int u = u0; ONE || DUAL ? u < u1 : it != itend; u += ust) {
		mbar_wait(bar_full + 8 * s, cph);
		const uint32_t soff = (uint32_t)s * UNIT_BYTES;
		{
		  uint32_t s0, s1;
		  lds64(s0, s1, saddr + soff);
		  sts128(pst, scale_pair<FAST>(s0, s1, 0), scale_pair<FAST>(s0, s1, 1), scale_pair<FAST>(s0, s1, 2),
				 scale_pair<FAST>(s0, s1, 3));
		}
		__syncwarp();
		float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
		for (int kg = 0; kg < 4; ++kg) {
		  uint32_t q[4], sp[4];
		  lds128(q[0], q[1], q[2], q[3], qaddr + soff + kg * 512);
		  lds128(sp[0], sp[1], sp[2], sp[3], pld + kg * 128);
#pragma unroll
		  for (int kb = 0; kb < 4; ++kb) {
			uint32_t a0, a1, a2, a3;
			dequant_mw<FAST>(kb & 1, q[kb & ~1], q[kb | 1], sp[kb], a0, a1, a2, a3);
			mma_bf16(acc, a0, a1, a2, a3, bfr[kg][2 * kb], bfr[kg][2 * kb + 1]);
		  }
		}
		fence_proxy_async_smem();
		__syncwarp();
		if (lane == 0) mbar_arrive(bar_empty + 8 * s);
		if constexpr (DUAL) {
		  if (++s == NS) { s = 0; cph ^= 1; }
		} else {
		  ring_next<NS>(s, cph);
		}

		mbar_wait(rf, pr);
		if constexpr (ONE) {
		  if (t4z == 0) {
			asm volatile("st.shared.f32 [%0], %1;" :: "r"(st), "f"(acc[0]) : "memory");
			asm volatile("st.shared.f32 [%0], %1;" :: "r"(st + 8 * 4), "f"(acc[2]) : "memory");
		  }
		} else {
		sts128(st, __float_as_uint(acc[0]), __float_as_uint(acc[1]), __float_as_uint(acc[2]), __float_as_uint(acc[3]));
		}
		mbar_arrive(rf - 16);
		if constexpr (!ONE && !DUAL) {
		  pr ^= it & 1u;
		  ++it;
		} else {
		  pr ^= rb;
		  rb ^= 1u;
		}
		rf ^= 8u;
		st ^= dxs;
	  }
	  if constexpr (ONE || DUAL) it += ONE ? 1u : (uint32_t)(u1 - u0);
	  u0 = u1;
	}
  }

  if constexpr (ONE) {
	if (cta >= 8 || tid * 4 >= H/8) return;
	if (lane == 0) while (ld_acquire(sy + SYNC_CNT2) < U2V) __nanosleep(32);
	__syncwarp();
  } else {
  if (tid == 0) {
	while (ld_acquire(sy + SYNC_CNT2) < U2V) __nanosleep(32);
  }
  bar_consumers();
  }
  if constexpr (ONE) phase_d_one(p,off,tid,cta,ssb);
  else if (M * phase_d_chunks<0>(M, G) <= G && H / phase_d_chunks<0>(M, G) <= NCT * 4)
	phase_d_s<NCT>(p, dpk, dgk, tid, G, cta, redbase, ssb);
  else phase_d<NCT>(p, off, cpre, cbal, dpk, dgk, tid, G, cta, redbase, ssb);

}



template <typename K>
static void pdl_launch_1(K kern, int grid, int block, int smem, cudaStream_t st, const Params& p) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid);
  cfg.blockDim = dim3(block);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = st;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, kern, p);
}

template <int TOKG, bool FAST, bool DUAL, bool ONE = false>
static void launch_t(const Params& p, int grid, cudaStream_t st) {
  constexpr int smem = Smem<TOKG, ONE>::TOTAL;
  static bool init = false;
  if (!init) {
	cudaFuncSetAttribute(moe_kernel<TOKG, FAST, DUAL, ONE>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
	init = true;
  }
  pdl_launch_1(moe_kernel<TOKG, FAST, DUAL, ONE>, grid, NTHREADS + (ONE ? 32 : 0), smem, st, p);
}

constexpr int LSTART = 1;
constexpr int LKC = 64;
constexpr int LNMAX = 128;
constexpr int LW_BYTES = 16 * 576;
constexpr int LX_BYTES = 16640;
DEV constexpr int lxrs(int n) { return (n <= 8 ? 16 : 8) * 128 + 16; }
constexpr int LWE = 8;
constexpr int LNWS = 2;
constexpr int LNXS = 4;
constexpr int LNCW = 16;
constexpr int LTHREADS = (LNCW + 4) * 32;
constexpr int L1RB = 32, L2RB = 16;

template <int N> DEV void wgmma_x4(float* d, const uint32_t (&a)[4][4], uint64_t d0, uint64_t d1, uint64_t d2, uint64_t d3);
template <> DEV void wgmma_x4<32>(float* d, const uint32_t (&a)[4][4], uint64_t d0, uint64_t d1, uint64_t d2, uint64_t d3) {
  asm volatile("wgmma.fence.sync.aligned;\n"
	"wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %32, 1, 1, 1, 0;\n"
	"wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%20,%21,%22,%23}, %33, 1, 1, 1, 0;\n"
	"wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%24,%25,%26,%27}, %34, 1, 1, 1, 0;\n"
	"wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%28,%29,%30,%31}, %35, 1, 1, 1, 0;\n"
	"wgmma.commit_group.sync.aligned;\n"
	: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
	: "r"(a[0][0]), "r"(a[0][1]), "r"(a[0][2]), "r"(a[0][3]), "r"(a[1][0]), "r"(a[1][1]), "r"(a[1][2]), "r"(a[1][3]), "r"(a[2][0]), "r"(a[2][1]), "r"(a[2][2]), "r"(a[2][3]), "r"(a[3][0]), "r"(a[3][1]), "r"(a[3][2]), "r"(a[3][3]), "l"(d0), "l"(d1), "l"(d2), "l"(d3) : "memory");
}

template <> DEV void wgmma_x4<64>(float* d, const uint32_t (&a)[4][4], uint64_t d0, uint64_t d1, uint64_t d2, uint64_t d3) {
  asm volatile("wgmma.fence.sync.aligned;\n"
	"wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %48, 1, 1, 1, 0;\n"
	"wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%36,%37,%38,%39}, %49, 1, 1, 1, 0;\n"
	"wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%40,%41,%42,%43}, %50, 1, 1, 1, 0;\n"
	"wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%44,%45,%46,%47}, %51, 1, 1, 1, 0;\n"
	"wgmma.commit_group.sync.aligned;\n"
	: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
	: "r"(a[0][0]), "r"(a[0][1]), "r"(a[0][2]), "r"(a[0][3]), "r"(a[1][0]), "r"(a[1][1]), "r"(a[1][2]), "r"(a[1][3]), "r"(a[2][0]), "r"(a[2][1]), "r"(a[2][2]), "r"(a[2][3]), "r"(a[3][0]), "r"(a[3][1]), "r"(a[3][2]), "r"(a[3][3]), "l"(d0), "l"(d1), "l"(d2), "l"(d3) : "memory");
}

template <> DEV void wgmma_x4<96>(float* d, const uint32_t (&a)[4][4], uint64_t d0, uint64_t d1, uint64_t d2, uint64_t d3) {
  asm volatile("wgmma.fence.sync.aligned;\n"
	"wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47}, {%48,%49,%50,%51}, %64, 1, 1, 1, 0;\n"
	"wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47}, {%52,%53,%54,%55}, %65, 1, 1, 1, 0;\n"
	"wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47}, {%56,%57,%58,%59}, %66, 1, 1, 1, 0;\n"
	"wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47}, {%60,%61,%62,%63}, %67, 1, 1, 1, 0;\n"
	"wgmma.commit_group.sync.aligned;\n"
	: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47])
	: "r"(a[0][0]), "r"(a[0][1]), "r"(a[0][2]), "r"(a[0][3]), "r"(a[1][0]), "r"(a[1][1]), "r"(a[1][2]), "r"(a[1][3]), "r"(a[2][0]), "r"(a[2][1]), "r"(a[2][2]), "r"(a[2][3]), "r"(a[3][0]), "r"(a[3][1]), "r"(a[3][2]), "r"(a[3][3]), "l"(d0), "l"(d1), "l"(d2), "l"(d3) : "memory");
}

template <> DEV void wgmma_x4<128>(float* d, const uint32_t (&a)[4][4], uint64_t d0, uint64_t d1, uint64_t d2, uint64_t d3) {
  asm volatile("wgmma.fence.sync.aligned;\n"
	"wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, {%64,%65,%66,%67}, %80, 1, 1, 1, 0;\n"
	"wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, {%68,%69,%70,%71}, %81, 1, 1, 1, 0;\n"
	"wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, {%72,%73,%74,%75}, %82, 1, 1, 1, 0;\n"
	"wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, {%76,%77,%78,%79}, %83, 1, 1, 1, 0;\n"
	"wgmma.commit_group.sync.aligned;\n"
	: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
	: "r"(a[0][0]), "r"(a[0][1]), "r"(a[0][2]), "r"(a[0][3]), "r"(a[1][0]), "r"(a[1][1]), "r"(a[1][2]), "r"(a[1][3]), "r"(a[2][0]), "r"(a[2][1]), "r"(a[2][2]), "r"(a[2][3]), "r"(a[3][0]), "r"(a[3][1]), "r"(a[3][2]), "r"(a[3][3]), "l"(d0), "l"(d1), "l"(d2), "l"(d3) : "memory");
}

template <> DEV void wgmma_x4<48>(float* d, const uint32_t (&a)[4][4], uint64_t d0, uint64_t d1, uint64_t d2, uint64_t d3) {
  asm volatile("wgmma.fence.sync.aligned;\n"
	"wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23}, {%24,%25,%26,%27}, %40, 1, 1, 1, 0;\n"
	"wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23}, {%28,%29,%30,%31}, %41, 1, 1, 1, 0;\n"
	"wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23}, {%32,%33,%34,%35}, %42, 1, 1, 1, 0;\n"
	"wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23}, {%36,%37,%38,%39}, %43, 1, 1, 1, 0;\n"
	"wgmma.commit_group.sync.aligned;\n"
	: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23])
	: "r"(a[0][0]), "r"(a[0][1]), "r"(a[0][2]), "r"(a[0][3]), "r"(a[1][0]), "r"(a[1][1]), "r"(a[1][2]), "r"(a[1][3]), "r"(a[2][0]), "r"(a[2][1]), "r"(a[2][2]), "r"(a[2][3]), "r"(a[3][0]), "r"(a[3][1]), "r"(a[3][2]), "r"(a[3][3]), "l"(d0), "l"(d1), "l"(d2), "l"(d3) : "memory");
}
template <> DEV void wgmma_x4<80>(float* d, const uint32_t (&a)[4][4], uint64_t d0, uint64_t d1, uint64_t d2, uint64_t d3) {
  asm volatile("wgmma.fence.sync.aligned;\n"
	"wgmma.mma_async.sync.aligned.m64n80k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39}, {%40,%41,%42,%43}, %56, 1, 1, 1, 0;\n"
	"wgmma.mma_async.sync.aligned.m64n80k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39}, {%44,%45,%46,%47}, %57, 1, 1, 1, 0;\n"
	"wgmma.mma_async.sync.aligned.m64n80k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39}, {%48,%49,%50,%51}, %58, 1, 1, 1, 0;\n"
	"wgmma.mma_async.sync.aligned.m64n80k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39}, {%52,%53,%54,%55}, %59, 1, 1, 1, 0;\n"
	"wgmma.commit_group.sync.aligned;\n"
	: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39])
	: "r"(a[0][0]), "r"(a[0][1]), "r"(a[0][2]), "r"(a[0][3]), "r"(a[1][0]), "r"(a[1][1]), "r"(a[1][2]), "r"(a[1][3]), "r"(a[2][0]), "r"(a[2][1]), "r"(a[2][2]), "r"(a[2][3]), "r"(a[3][0]), "r"(a[3][1]), "r"(a[3][2]), "r"(a[3][3]), "l"(d0), "l"(d1), "l"(d2), "l"(d3) : "memory");
}
template <> DEV void wgmma_x4<112>(float* d, const uint32_t (&a)[4][4], uint64_t d0, uint64_t d1, uint64_t d2, uint64_t d3) {
  asm volatile("wgmma.fence.sync.aligned;\n"
	"wgmma.mma_async.sync.aligned.m64n112k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55}, {%56,%57,%58,%59}, %72, 1, 1, 1, 0;\n"
	"wgmma.mma_async.sync.aligned.m64n112k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55}, {%60,%61,%62,%63}, %73, 1, 1, 1, 0;\n"
	"wgmma.mma_async.sync.aligned.m64n112k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55}, {%64,%65,%66,%67}, %74, 1, 1, 1, 0;\n"
	"wgmma.mma_async.sync.aligned.m64n112k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55}, {%68,%69,%70,%71}, %75, 1, 1, 1, 0;\n"
	"wgmma.commit_group.sync.aligned;\n"
	: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55])
	: "r"(a[0][0]), "r"(a[0][1]), "r"(a[0][2]), "r"(a[0][3]), "r"(a[1][0]), "r"(a[1][1]), "r"(a[1][2]), "r"(a[1][3]), "r"(a[2][0]), "r"(a[2][1]), "r"(a[2][2]), "r"(a[2][3]), "r"(a[3][0]), "r"(a[3][1]), "r"(a[3][2]), "r"(a[3][3]), "l"(d0), "l"(d1), "l"(d2), "l"(d3) : "memory");
}

DEV void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DEV void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> DEV void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(N) : "memory"); }
DEV void bar_lcons() { asm volatile("bar.sync 1, %0;" ::"n"(LNCW * 32) : "memory"); }
DEV void red_relaxed_add(int* ptr, int v) {
  asm volatile("red.relaxed.gpu.global.add.s32 [%0], %1;" ::"l"(ptr), "r"(v) : "memory");
}
DEV void fence_acq_rel_gpu() { asm volatile("fence.acq_rel.gpu;" ::: "memory"); }

struct LSmem {
  static constexpr int OFF_W = 0;
  static constexpr int OFF_X = OFF_W + LNWS * LWE * LW_BYTES;
  static constexpr int OFF_PAIRS = OFF_X + LNXS * LX_BYTES;
  static constexpr int OFF_TOKL = OFF_PAIRS + LNCW * 512;
  static constexpr int OFF_TOKMASK = OFF_TOKL + LNMAX * 4;
  static constexpr int OFF_CBAL = OFF_TOKMASK + MMAX * 4;
  static constexpr int OFF_CPRE = OFF_CBAL + NCHUNK * 32 * 4;
  static constexpr int OFF_MISC = OFF_CPRE + NCHUNK * 32 * 4;
  static constexpr int OFF_BAR = OFF_MISC + 4 * 512;
  static constexpr int TOTAL = OFF_BAR + 8 * (2 * LNWS + 2 * LNXS + 4 + 4);
};

DEV int lbucket(int n) {
  return n <= 8 ? 8 : n <= 16 ? 16 : n <= 32 ? 32 : n <= 48 ? 48 : n <= 64 ? 64 : n <= 80 ? 80 : n <= 96 ? 96 : n <= 112 ? 112 : 128;
}

struct LRing {
  int we, wph, xs, xph;
};
constexpr int LSTATIC_N = 48;
DEV uint64_t lxdesc0(uint32_t smem_base) {
  const uint32_t lo = (((smem_base + LSmem::OFF_X) & 0x3FFFF) >> 4) | ((128 >> 4) << 16);
  const uint32_t hi = (1024 >> 4) | (smem_base >> 24);
  return ((uint64_t)hi << 32) | lo;
}

DEV constexpr int lxc(int n) { return n <= 8 ? 16 : n <= 16 ? 8 : n <= 32 ? 4 : n <= 64 ? 2 : 1; }
constexpr int LDBL = 32;
static_assert(LDBL <= 64, "double GEMM1 units: consumer cases 33 / 49 / 65 only");
DEV bool ldbl(bool on, bool g2, int n) { return on && !g2 && n > 16 && n <= LDBL; }
DEV int lrot(int rb, int xc, bool dbl) { return dbl ? ((rb >> 1) * LWE) & 63 : (rb * max(LWE, xc)) & 63; }
static_assert(L1RB % 2 == 0 && LWE % 2 == 0 && (LWE / 2) % 4 == 0, "rowblock pairs; half entries hold whole token slots");

template <int N, bool FAST>
DEV void lunit_mma_ring(float* acc, LRing& R, uint32_t wfull, uint32_t wempty, uint32_t xfull,
				   uint32_t xempty, const uint8_t* smem, uint32_t smem_base, int warp, int lane) {
  constexpr int XC = lxc(N);
  const int g8 = lane >> 2;
#pragma unroll
  for (int i = 0; i < N / 2; ++i) acc[i] = 0.f;
#pragma unroll 1
  for (int e4 = 0; e4 < 64 / LWE; ++e4) {
	mbar_wait(wfull + 8 * R.we, R.wph);
	const uint8_t* wq = smem + LSmem::OFF_W + R.we * (LWE * LW_BYTES) + warp * 512 + lane * 16;
	const uint8_t* ws = smem + LSmem::OFF_W + R.we * (LWE * LW_BYTES) + 8192 + warp * 64 + g8 * 8;
#pragma unroll
	for (int sub = 0; sub < LWE; ++sub) {
	  const int j = (e4 * LWE + sub) % XC;
	  const uint4 q = *reinterpret_cast<const uint4*>(wq + sub * LW_BYTES);
	  const uint2 sw = *reinterpret_cast<const uint2*>(ws + sub * LW_BYTES);
	  if (sub == LWE - 1) {
		fence_proxy_async_smem();
		__syncwarp();
		if (lane == 0) mbar_arrive(wempty + 8 * R.we);
	  }
	  if (j == 0) {
		mbar_wait(xfull + 8 * R.xs, R.xph);
	  }
	  const uint32_t xs = smem_base + LSmem::OFF_X + R.xs * LX_BYTES + j * (N * 128);
	  const uint64_t dbase = (uint64_t)((xs & 0x3FFFF) >> 4) | ((uint64_t)(128 >> 4) << 16) | ((uint64_t)(1024 >> 4) << 32);
	  const uint32_t qq[4] = {q.x, q.y, q.z, q.w};
	  uint32_t a[4][4];
#pragma unroll
	  for (int kk = 0; kk < 4; ++kk)
		dequant_mw<FAST>(kk & 1, qq[kk & ~1], qq[kk | 1], scale_pair<FAST>(sw.x, sw.y, kk), a[kk][0], a[kk][1], a[kk][2], a[kk][3]);
	  wgmma_x4<N>(acc, a, dbase, dbase + 16, dbase + 32, dbase + 48);
	  wg_wait<0>();
	  if (j == XC - 1) {
		__syncwarp();
		if (lane == 0) mbar_arrive(xempty + 8 * R.xs);
		if (++R.xs == LNXS) { R.xs = 0; R.xph ^= 1; }
	  }
	}
	if (++R.we == LNWS) { R.we = 0; R.wph ^= 1; }
  }
}

template <int N, bool FAST>
DEV void lunit_mma(float* acc, LRing& R, uint32_t wfull, uint32_t wempty, uint32_t xfull,
				   uint32_t xempty, const uint8_t* smem, uint32_t smem_base, int warp, int lane) {
  constexpr int XC = lxc(N);
  constexpr int SPE = LWE / XC;
  static_assert(LNWS == 2 && LWE % XC == 0 && (64 / LWE) % (2 * LNWS) == 0 && (64 / XC) % (2 * LNXS) == 0,
				"whole ring laps per unit, an even number of token laps (the token phase is unchanged)");
  static_assert(SPE % LNXS == 0 || LNXS % SPE == 0, "an entry's token slots never wrap mid-entry unless it starts at slot 0");
  if constexpr (N < LSTATIC_N) {
	lunit_mma_ring<N, FAST>(acc, R, wfull, wempty, xfull, xempty, smem, smem_base, warp, lane);
	return;
  }
  const int g8 = lane >> 2;
  const uint64_t xd0 = lxdesc0(smem_base);
#pragma unroll
  for (int i = 0; i < N / 2; ++i) acc[i] = 0.f;
#pragma unroll 1
  for (int e4 = 0; e4 < 64 / LWE; ++e4) {
	const int we = e4 & 1;
	mbar_wait(wfull + 8 * we, (e4 >> 1) & 1);
	const uint8_t* wq = smem + LSmem::OFF_W + we * (LWE * LW_BYTES) + warp * 512 + lane * 16;
	const uint8_t* ws = smem + LSmem::OFF_W + we * (LWE * LW_BYTES) + 8192 + warp * 64 + g8 * 8;
	const int x0 = (e4 * SPE) % LNXS;
	const uint32_t xp0 = R.xph ^ ((e4 * SPE / LNXS) & 1);
#pragma unroll
	for (int sub = 0; sub < LWE; ++sub) {
	  const int j = sub % XC;
	  const int sl = sub / XC;
	  const int xs = SPE >= LNXS ? sl % LNXS : x0 + sl;
	  const uint32_t xph = xp0 ^ (SPE >= LNXS ? (sl / LNXS) & 1 : 0);
	  const uint4 q = *reinterpret_cast<const uint4*>(wq + sub * LW_BYTES);
	  const uint2 sw = *reinterpret_cast<const uint2*>(ws + sub * LW_BYTES);
	  if (sub == LWE - 1) {
		fence_proxy_async_smem();
		__syncwarp();
		if (lane == 0) mbar_arrive(wempty + 8 * we);
	  }
	  if (j == 0) {
		mbar_wait(xfull + 8 * xs, xph);
	  }
	  const uint64_t dbase = xd0 + (uint32_t)(xs * (LX_BYTES / 16) + j * (N * 128 / 16));
	  const uint32_t qq[4] = {q.x, q.y, q.z, q.w};
	  uint32_t a[4][4];
#pragma unroll
	  for (int kk = 0; kk < 4; ++kk)
		dequant_mw<FAST>(kk & 1, qq[kk & ~1], qq[kk | 1], scale_pair<FAST>(sw.x, sw.y, kk), a[kk][0], a[kk][1], a[kk][2], a[kk][3]);
	  wgmma_x4<N>(acc, a, dbase, dbase + 16, dbase + 32, dbase + 48);
	  wg_wait<0>();
	  if (j == XC - 1) {
		__syncwarp();
		if (lane == 0) mbar_arrive(xempty + 8 * xs);
	  }
	}
  }
}

template <int N, bool FAST>
DEV void lunit_mma2(float* acc, float* acc1, LRing& R, uint32_t wfull, uint32_t wempty, uint32_t xfull, uint32_t xempty,
					const uint8_t* smem, uint32_t smem_base, int warp, int lane) {
  constexpr int XC = lxc(N);
  constexpr int HC = LWE / 2;
  static_assert(HC % XC == 0 && (64 / HC) % (2 * LNWS) == 0, "token slots inside a weight entry, whole ring rounds");
  const int g8 = lane >> 2;
#pragma unroll
  for (int i = 0; i < N / 2; ++i) acc[i] = acc1[i] = 0.f;
#pragma unroll 1
  for (int e4 = 0; e4 < 64 / HC; ++e4) {
	mbar_wait(wfull + 8 * R.we, R.wph);
	const uint8_t* wq = smem + LSmem::OFF_W + R.we * (LWE * LW_BYTES) + warp * 512 + lane * 16;
	const uint8_t* ws = smem + LSmem::OFF_W + R.we * (LWE * LW_BYTES) + 8192 + warp * 64 + g8 * 8;
#pragma unroll
	for (int sub = 0; sub < HC; ++sub) {
	  const int j = sub % XC;
	  const uint4 q0 = *reinterpret_cast<const uint4*>(wq + sub * LW_BYTES);
	  const uint2 s0 = *reinterpret_cast<const uint2*>(ws + sub * LW_BYTES);
	  const uint4 q1 = *reinterpret_cast<const uint4*>(wq + (HC + sub) * LW_BYTES);
	  const uint2 s1 = *reinterpret_cast<const uint2*>(ws + (HC + sub) * LW_BYTES);
	  if (sub == HC - 1) {
		fence_proxy_async_smem();
		__syncwarp();
		if (lane == 0) mbar_arrive(wempty + 8 * R.we);
	  }
	  if (j == 0) {
		mbar_wait(xfull + 8 * R.xs, R.xph);
	  }
	  const uint32_t xs = smem_base + LSmem::OFF_X + R.xs * LX_BYTES + j * (N * 128);
	  const uint64_t dbase = (uint64_t)((xs & 0x3FFFF) >> 4) | ((uint64_t)(128 >> 4) << 16) | ((uint64_t)(1024 >> 4) << 32);
	  {
		const uint32_t qq[4] = {q0.x, q0.y, q0.z, q0.w};
		uint32_t a[4][4];
#pragma unroll
		for (int kk = 0; kk < 4; ++kk)
		  dequant_mw<FAST>(kk & 1, qq[kk & ~1], qq[kk | 1], scale_pair<FAST>(s0.x, s0.y, kk), a[kk][0], a[kk][1], a[kk][2], a[kk][3]);
		wgmma_x4<N>(acc, a, dbase, dbase + 16, dbase + 32, dbase + 48);
		wg_wait<0>();
	  }
	  {
		const uint32_t qq[4] = {q1.x, q1.y, q1.z, q1.w};
		uint32_t a[4][4];
#pragma unroll
		for (int kk = 0; kk < 4; ++kk)
		  dequant_mw<FAST>(kk & 1, qq[kk & ~1], qq[kk | 1], scale_pair<FAST>(s1.x, s1.y, kk), a[kk][0], a[kk][1], a[kk][2], a[kk][3]);
		wgmma_x4<N>(acc1, a, dbase, dbase + 16, dbase + 32, dbase + 48);
		wg_wait<0>();
	  }
	  if (j == XC - 1) {
		__syncwarp();
		if (lane == 0) mbar_arrive(xempty + 8 * R.xs);
		if (++R.xs == LNXS) { R.xs = 0; R.xph ^= 1; }
	  }
	}
	if (++R.we == LNWS) { R.we = 0; R.wph ^= 1; }
  }
}

DEV size_t ltile_base(const Params& p, int g, int p0) { return ((size_t)p.M * 8 + p0 + 8 * g) * H; }
DEV size_t ltile_x(const Params& p, int g, int p0) { return ((size_t)p.M * 16 + 512 + p0 + 8 * g) * H; }
template <int NB>
DEV void lunit_epi(const float* acc, const Params& p, bool g2, int p0, int rb, int warp, int g8, int t4, int n, float gsv,
				   __nv_bfloat16 nw0, __nv_bfloat16 nw8, float* ssb, int g, float* colp, int tid) {
  const float sc = gsv * p.scale_fix;
  if (!g2 && NB >= 32) {
	const int ch = rb * 128 + warp * 8 + g8, n8 = (n + 7) & ~7;
	__nv_bfloat16* dt = p.inter + ltile_base(p, g, p0) + (size_t)(ch >> 6) * n8 * 64 + ((ch & 63) >> 3) * 64 + (ch & 7);
#pragma unroll
	for (int j = 0; j < NB / 8; ++j) {
#pragma unroll
	  for (int h = 0; h < 2; ++h) {
		const int col = 8 * j + 2 * t4 + h;
		if (col < n) {
		  const float gt = acc[4 * j + h] * sc, up = acc[4 * j + 2 + h] * sc;
		  const __nv_bfloat16 v = __float2bfloat16_rn(gt / (1.f + __expf(-gt)) * up);
		  dt[(col >> 3) * 512 + (col & 7) * 8] = v;
		}
	  }
	}
  } else if (!g2) {
	__nv_bfloat16* dst = p.inter + (size_t)p0 * H + rb * 128 + warp * 8 + g8;
#pragma unroll
	for (int j = 0; j < NB / 8; ++j) {
#pragma unroll
	  for (int h = 0; h < 2; ++h) {
		const int col = 8 * j + 2 * t4 + h;
		if (col < n) {
		  const float gt = acc[4 * j + h] * sc, up = acc[4 * j + 2 + h] * sc;
		  dst[(size_t)col * H] = __float2bfloat16_rn(gt / (1.f + __expf(-gt)) * up);
		}
	  }
	}
  } else {
	constexpr int CS = NB <= 32 ? 32 : 128;
	float* const cp = NB <= 32 ? colp - (LSmem::OFF_PAIRS - LSmem::OFF_TOKMASK) / 4 : colp;
	const int row = rb * 256 + warp * 16 + g8;
	__nv_bfloat16* dst = p.y + (size_t)p0 * H + row;
	const float w0 = 1.f + __bfloat162float(nw0), w8 = 1.f + __bfloat162float(nw8);
#pragma unroll
	for (int j = 0; j < NB / 8; ++j) {
#pragma unroll
	  for (int h = 0; h < 2; ++h) {
		const int col = 8 * j + 2 * t4 + h;
		const float y0 = acc[4 * j + h] * sc, y8 = acc[4 * j + 2 + h] * sc;
		if (col < n) {
		  dst[(size_t)col * H] = __float2bfloat16_rn(y0);
		  dst[(size_t)col * H + 8] = __float2bfloat16_rn(y8);
		}
		float q2 = y0 * w0 * y0 * w0 + y8 * w8 * y8 * w8;
		q2 += __shfl_xor_sync(0xffffffffu, q2, 4);
		q2 += __shfl_xor_sync(0xffffffffu, q2, 8);
		q2 += __shfl_xor_sync(0xffffffffu, q2, 16);
		if (g8 == 0) cp[warp * CS + col] = q2;
	  }
	}
	bar_lcons();
	if (tid < n) {
	  float sacc = 0.f;
#pragma unroll
	  for (int w = 0; w < LNCW; ++w) sacc += cp[w * CS + tid];
	  atomicAdd(ssb + p0 + tid, sacc);
	}
	if (NB > 32) bar_lcons();
  }
}

template <int NT, bool FAST>
DEV void lunit_mma_lean(float* acc, LRing& R, uint32_t wfull, uint32_t wempty, uint32_t xfull, uint32_t xempty,
						uint32_t smem_base, int warp, int lane, uint8_t* pairs) {
  constexpr int N = NT * 8;
  constexpr int XC = lxc(N);
  static_assert(XC % LWE == 0 && XC / LWE <= 2 && LWE == 8, "token slots hold one or two whole weight entries");
  const int g8 = lane >> 2, kg = warp & 1, mt0 = warp & ~1;
  float c[2][NT][4];
#pragma unroll
  for (int i = 0; i < 2; ++i)
#pragma unroll
	for (int jn = 0; jn < NT; ++jn) c[i][jn][0] = c[i][jn][1] = c[i][jn][2] = c[i][jn][3] = 0.f;
  const uint32_t pu = smem_u32(pairs);
  const uint32_t wq0 = opaque_u32(smem_base + LSmem::OFF_W + kg * 4 * LW_BYTES + mt0 * 512 + lane * 16);
  const uint32_t ws0 = opaque_u32(smem_base + LSmem::OFF_W + (kg * 4 + ((lane >> 3) & 1)) * LW_BYTES + 8192 +
								  (mt0 + (lane >> 4)) * 64 + (lane & 7) * 8);
  const uint32_t pst = opaque_u32(pu + lane * 16), pld = opaque_u32(pu + g8 * 16);
  constexpr int RS = lxrs(N);
  const uint32_t x0 = opaque_u32(smem_base + LSmem::OFF_X + (lane & 7) * RS + (lane >> 3) * 16 + kg * 4 * 128);
  static_assert(LNWS == 2 && (64 / LWE) % (2 * LNWS) == 0 && (64 / 16) % LNXS == 0, "ring positions repeat per unit");
  uint32_t wo = 0, wb = 0, wp = 0, xo = 0, xb = 0, xp = R.xph;
#pragma unroll 1
  for (int sl = 0; sl < 64 / XC; ++sl) {
	mbar_wait(xfull + xb, xp);
	const uint32_t tb = x0 + xo;
#pragma unroll 1
	do {
	  mbar_wait(wfull + wb, wp);
	  const uint32_t te = tb + (XC / LWE == 2 ? wb * (LWE * 128 / 8) : 0);
#pragma unroll
	  for (int s = 0; s < 4; ++s) {
		if (s % 2 == 0) {
		  if (s) __syncwarp();
		  uint32_t s0, s1;
		  lds64(s0, s1, ws0 + wo + s * LW_BYTES);
		  sts128(pst, scale_pair<FAST>(s0, s1, 0), scale_pair<FAST>(s0, s1, 1), scale_pair<FAST>(s0, s1, 2),
				 scale_pair<FAST>(s0, s1, 3));
		  __syncwarp();
		}
		uint32_t q[2][4], sp[2][4];
#pragma unroll
		for (int i = 0; i < 2; ++i) {
		  lds128(q[i][0], q[i][1], q[i][2], q[i][3], wq0 + wo + s * LW_BYTES + i * 512);
		  lds128(sp[i][0], sp[i][1], sp[i][2], sp[i][3], pld + i * 256 + (s % 2) * 128);
		}
		uint32_t bl[2][NT][4];
		if (s == 3) {
#pragma unroll
		  for (int kp = 0; kp < 2; ++kp)
#pragma unroll
			for (int jn = 0; jn < NT; ++jn)
			  ldsm_x4(bl[kp][jn][0], bl[kp][jn][1], bl[kp][jn][2], bl[kp][jn][3], te + s * 128 + jn * (8 * RS) + kp * 64);
		  const bool xlast = XC / LWE == 1 || wb != 0;
		  fence_proxy_async_smem();
		  __syncwarp();
		  if (lane == 0) mbar_arrive(wempty + wb);
		  if (lane == 0 && xlast) mbar_arrive(xempty + xb);
		}
#pragma unroll
		for (int kp = 0; kp < 2; ++kp) {
		  uint32_t a0[2][4], a1[2][4];
#pragma unroll
		  for (int i = 0; i < 2; ++i) {
			dequant_mw<FAST>(0, q[i][2 * kp], q[i][2 * kp + 1], sp[i][2 * kp], a0[i][0], a0[i][1], a0[i][2], a0[i][3]);
			dequant_mw<FAST>(1, q[i][2 * kp], q[i][2 * kp + 1], sp[i][2 * kp + 1], a1[i][0], a1[i][1], a1[i][2], a1[i][3]);
		  }
#pragma unroll
		  for (int jn = 0; jn < NT; ++jn) {
			uint32_t b0, b1, b2, b3;
			if (s == 3) {
			  b0 = bl[kp][jn][0]; b1 = bl[kp][jn][1]; b2 = bl[kp][jn][2]; b3 = bl[kp][jn][3];
			} else {
			  ldsm_x4(b0, b1, b2, b3, te + s * 128 + jn * (8 * RS) + kp * 64);
			}
#pragma unroll
			for (int i = 0; i < 2; ++i) {
			  mma_bf16(c[i][jn], a0[i][0], a0[i][1], a0[i][2], a0[i][3], b0, b1);
			  mma_bf16(c[i][jn], a1[i][0], a1[i][1], a1[i][2], a1[i][3], b2, b3);
			}
		  }
		}
	  }
	  wo ^= LWE * LW_BYTES;
	  wb ^= 8;
	  wp ^= (wb >> 3) ^ 1;
	} while (XC / LWE == 2 && wb != 0);
	xo += LX_BYTES;
	xb += 8;
	if (xb == 8 * LNXS) { xo = 0; xb = 0; xp ^= 1; }
  }
  R.xph = xp;
  const uint32_t ppart = pu + (kg ? -512 : 512) + lane * 16;
  const int bid = 4 + (warp >> 1);
#pragma unroll
  for (int jn = 0; jn < NT; ++jn) {
	float o[4], k[4];
#pragma unroll
	for (int z = 0; z < 4; ++z) { o[z] = kg ? c[0][jn][z] : c[1][jn][z]; k[z] = kg ? c[1][jn][z] : c[0][jn][z]; }
	if (jn) asm volatile("bar.sync %0, 64;" ::"r"(bid) : "memory");
	sts128(pst, __float_as_uint(o[0]), __float_as_uint(o[1]), __float_as_uint(o[2]), __float_as_uint(o[3]));
	asm volatile("bar.sync %0, 64;" ::"r"(bid) : "memory");
	uint32_t v0, v1, v2, v3;
	lds128(v0, v1, v2, v3, ppart);
	acc[4 * jn + 0] = k[0] + __uint_as_float(v0); acc[4 * jn + 1] = k[1] + __uint_as_float(v1);
	acc[4 * jn + 2] = k[2] + __uint_as_float(v2); acc[4 * jn + 3] = k[3] + __uint_as_float(v3);
  }
  asm volatile("bar.sync %0, 64;" ::"r"(bid) : "memory");
}

constexpr int L1ORD = 2;
DEV void ldecode(int d, int U1, int P, int B, const int* gord, bool& g2, int& g, int& rb) {
  int j = d, v = -1;
  if (d >= P) {
	if (d < P + B) v = d - P;
	else if (d < U1 + B) j = d - B;
	else v = d - U1;
  }
  g2 = v >= 0;
  if (!g2) {
	g = L1ORD == 0 ? j / L1RB : gord[64 + j / L1RB];
	rb = j % L1RB;
  } else {
	g = gord[v / L2RB];
	rb = v % L2RB;
  }
}

DEV int lnsplit(int ng, int G, const int* gsz, int lane) {
  const int nhot = __popc(__ballot_sync(0xffffffffu, gsz[lane] > 64)) + __popc(__ballot_sync(0xffffffffu, gsz[lane + 32] > 64));
  return (L1RB + L2RB) * ng + L2RB * nhot < 4 * G && nhot <= 6 ? nhot : 0;
}
DEV void lhalf(int n, int hs, int& toff, int& ns) {
  const int n1 = ((n + 1) / 2 + 7) & ~7;
  toff = hs == 1 ? n1 : 0;
  ns = hs < 0 ? n : hs == 0 ? n1 : n - n1;
}
DEV void ldecode_ts(int d, int U1, int P, int B, const int* gord, bool& g2, int& g, int& rb, int& hs) {
  int j = d, v = -1;
  if (d >= P) {
	if (d < P + B) v = d - P;
	else if (d < U1 + B) j = d - B;
	else v = d - U1;
  }
  g2 = v >= 0;
  hs = -1;
  if (!g2) {
	g = L1ORD == 0 ? j / L1RB : gord[64 + j / L1RB];
	rb = j % L1RB;
  } else {
	const int ve = v / L2RB, code = gord[ve];
	g = code & 255;
	if (code & 512) {
	  const int loc = v - (ve - ((code >> 8) & 1)) * L2RB;
	  hs = loc & 1;
	  rb = loc >> 1;
	} else {
	  rb = v % L2RB;
	}
  }
}

template <bool FAST, bool TS>
__global__ void __launch_bounds__(LTHREADS, 1) moe_kernel_l(Params p) {
  extern __shared__ __align__(1024) uint8_t smem[];
  uint32_t* tokmask = reinterpret_cast<uint32_t*>(smem + LSmem::OFF_TOKMASK);
  uint32_t* cbal = reinterpret_cast<uint32_t*>(smem + LSmem::OFF_CBAL);
  int* cpre = reinterpret_cast<int*>(smem + LSmem::OFF_CPRE);
  int* cnt = reinterpret_cast<int*>(smem + LSmem::OFF_MISC);
  int* off = cnt + 32;
  int* gbase = off + 33;
  int* flag = gbase + 33;
  int* dpk = flag + 8;
  float* dgk = reinterpret_cast<float*>(dpk + 64);
  int* uq = reinterpret_cast<int*>(dgk + 64);
  int* gexp = uq + 4;
  int* gsz = gexp + 64;
  int* gord = gsz + 64;
  int* pubg = gord + 128;
  volatile int* xstart = pubg + 4;
  volatile int* const k1sh = pubg + 6;
  volatile int* const k1pub = pubg + 7;
  int* const xd0 = pubg + 5;
  int* tokl = reinterpret_cast<int*>(smem + LSmem::OFF_TOKL);
  const uint32_t wfull = smem_u32(smem + LSmem::OFF_BAR);
  const uint32_t wempty = wfull + 8 * LNWS;
  const uint32_t xfull = wempty + 8 * LNWS;
  const uint32_t xempty = xfull + 8 * LNXS;
  const uint32_t uqfull = xempty + 8 * LNXS;
  const uint32_t pubbar = uqfull + 8 * 4;
  const uint32_t smem_base = smem_u32(smem);

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int M = p.M, ls = p.local_start;
  const int nchunks = (M + 31) >> 5;

  if (tid == 0) {
	for (int s = 0; s < LNWS; ++s) {
	  mbar_init(wfull + 8 * s, 1);
	  mbar_init(wempty + 8 * s, LNCW);
	}
	for (int s = 0; s < LNXS; ++s) {
	  mbar_init(xfull + 8 * s, 1);
	  mbar_init(xempty + 8 * s, LNCW);
	}
	for (int s = 0; s < 4; ++s) mbar_init(uqfull + 8 * s, 1);
	for (int s = 0; s < 4; ++s) mbar_init(pubbar + 8 * s, LNCW);
	xstart[0] = 0;
	k1sh[0] = 0;
	k1pub[0] = 0;
	asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  unsigned long long tk = 0;
  if (tid == LNCW * 32) tk = atomicAdd(reinterpret_cast<unsigned long long*>(p.sync + SYNC_TICKET), 1ull);
  if (p.rflag) {
	if (tid == LNCW * 32) {
	  const int* rf = p.sync + (int)((tk / (unsigned long long)gridDim.x) & 1ull) * SYNC_BANK + SYNC_RFLAG;
	  while (ld_acquire(rf) < M) __nanosleep(16);
	}
	__syncthreads();
  } else {
	asm volatile("griddepcontrol.wait;" ::: "memory");
	asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
	if (tid == LNCW * 32 + 32 && LPREFX)
	  for (int r = blockIdx.x; r < M; r += gridDim.x) prefetch_l2(p.x + (size_t)r * H, H * 2);
  }
  for (int t = tid; t < nchunks * 32; t += LTHREADS) {
	uint32_t m = 0;
	if (t < M) {
	  const int4* r = reinterpret_cast<const int4*>(p.ids + t * 8);
	  const int4 v0 = ld_ri4(r), v1 = ld_ri4(r + 1);
	  const int e[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
#pragma unroll
	  for (int k = 0; k < 8; ++k) {
		const unsigned le = (unsigned)(e[k] - ls);
		if (le < 32u) m |= 1u << le;
	  }
	}
	tokmask[t] = m;
  }
  __syncthreads();
  for (int c = warp; c < nchunks; c += LNCW + 4) {
	const uint32_t m = tokmask[c * 32 + lane];
	uint32_t mine = 0;
#pragma unroll
	for (int e = 0; e < 32; ++e) {
	  const uint32_t b = __ballot_sync(0xffffffffu, (m >> e) & 1u);
	  if (lane == e) mine = b;
	}
	cbal[c * 32 + lane] = mine;
  }
  __syncthreads();
  if (warp == 0) {
	int run = 0;
	for (int c = 0; c < nchunks; ++c) {
	  cpre[c * 32 + lane] = run;
	  run += __popc(cbal[c * 32 + lane]);
	}
	const int ng = (run + LNMAX - 1) / LNMAX;
	int so = run, sg = ng;
#pragma unroll
	for (int d = 1; d < 32; d <<= 1) {
	  const int a = __shfl_up_sync(0xffffffffu, so, d), b = __shfl_up_sync(0xffffffffu, sg, d);
	  if (lane >= d) { so += a; sg += b; }
	}
	cnt[lane] = run;
	off[lane] = so - run;
	gbase[lane] = sg - ng;
	if (lane == 31) { off[32] = so; gbase[32] = sg; }
	gsz[lane] = 0;
	gsz[lane + 32] = 0;
	__syncwarp();
	for (int j = 0; j < ng; ++j) {
	  gexp[sg - ng + j] = lane;
	  gsz[sg - ng + j] = min(LNMAX, run - j * LNMAX);
	}
	__syncwarp();
	const int NGw = __shfl_sync(0xffffffffu, sg, 31);
	const int s0 = gsz[lane], s1 = gsz[lane + 32];
	int r0 = 0, r1 = 0;
#pragma unroll 4
	for (int h = 0; h < 32; ++h) {
	  const int a = __shfl_sync(0xffffffffu, s0, h), b = __shfl_sync(0xffffffffu, s1, h);
	  r0 += (a > s0 || (a == s0 && h < lane)) + (b > s0);
	  r1 += (a >= s1) + (b > s1 || (b == s1 && h < lane));
	}
	auto pos1 = [&](int r) { return L1ORD == 1 ? r : r < (NGw + 1) / 2 ? 2 * r : 2 * (NGw - 1 - r) + 1; };
	const int nb2 = __popc(__ballot_sync(0xffffffffu, s0 > 48)) + __popc(__ballot_sync(0xffffffffu, s1 > 48));
	const int n8 = __popc(__ballot_sync(0xffffffffu, s0 > 8)) + __popc(__ballot_sync(0xffffffffu, s1 > 8));
	const int KG = min(n8 - nb2, 4), SG = min(NGw - n8, max(0, ((int)gridDim.x - 16 * KG + (8)) >> 4));
	auto pos2 = [&](int r) {
	  if (r < nb2) return r;
	  if (r < nb2 + KG) return NGw - SG - KG + (r - nb2);
	  if (r < n8) return r - KG;
	  const int k = NGw - 1 - r;
	  return n8 + k - (k < NGw - n8 - SG ? KG : 0);
	};
	if constexpr (TS) {
	  const bool tsm = lnsplit(NGw, (int)gridDim.x, gsz, lane) > 0;
	  const bool sp = tsm && lane < NGw && s0 > 64;
	  const int q0 = pos2(r0);
	  const uint32_t spm = __reduce_or_sync(0xffffffffu, sp ? 1u << q0 : 0u);
	  const int x0 = tsm ? q0 + __popc(spm & ((1u << q0) - 1u)) : q0;
	  if (lane < NGw) {
		gord[x0] = lane | (sp ? 512 : 0);
		if (sp) gord[x0 + 1] = lane | 768;
		gord[64 + pos1(r0)] = lane;
	  }
	} else {
	  if (lane < NGw) { gord[pos2(r0)] = lane; gord[64 + pos1(r0)] = lane; }
	}
	if (lane + 32 < NGw) { gord[pos2(r1)] = lane + 32; gord[64 + pos1(r1)] = lane + 32; }
  }
  if (tid == LNCW * 32) flag[2] = (int)((tk / (unsigned long long)gridDim.x) & 1ull);
  __syncthreads();
  if (p.rflag) {
	asm volatile("griddepcontrol.wait;" ::: "memory");
	asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
	if (tid == LNCW * 32 + 32 && LPREFX)
	  for (int r = blockIdx.x; r < M; r += gridDim.x) prefetch_l2(p.x + (size_t)r * H, H * 2);
  }

  const int NG = gbase[32];
  const int G = gridDim.x, cta = blockIdx.x;
  const int nsp = TS ? lnsplit(NG, G, gsz, lane) : 0;
  const int U1 = NG * L1RB, U2 = (NG + nsp) * L2RB;
  const int bank = flag[2];
  int* const sy = p.sync + bank * SYNC_BANK;
  float* const ssb = p.ss + bank * SS_BANK;
  const int UT = U1 + U2;
  static_assert(L1ORD == 2, "closed-form last1 below");
  const int nbig = __popc(__ballot_sync(0xffffffffu, gsz[lane] > 48)) + __popc(__ballot_sync(0xffffffffu, gsz[lane + 32] > 48));
  const int H1 = (NG + 1) / 2;
  const int last1 = nbig == 0 ? 0 : nbig <= H1 ? 2 * (nbig - 1) : max(2 * (H1 - 1), 2 * (NG - 1 - H1) + 1);
  const int B2 = (nbig + nsp) * L2RB;
  const int P2 = TS && (L1RB + L2RB) * NG < 4 * G ? U1 : max((2 * U1) / 3, (last1 + 1) * L1RB);
  const int ndbl = __popc(__ballot_sync(0xffffffffu, gsz[lane] > 16 && gsz[lane] <= LDBL)) +
				   __popc(__ballot_sync(0xffffffffu, gsz[lane + 32] > 16 && gsz[lane + 32] <= LDBL));
  const bool dblon = U1 - (L1RB / 2) * ndbl >= 3 * G;
  const int xtn = 16 * __reduce_add_sync(0xffffffffu, (gsz[lane] > 16 ? gsz[lane] : 0) + (gsz[lane + 32] > 16 ? gsz[lane + 32] : 0));
  bool pre1 = false;
  if (tid == LNCW * 32) xd0[0] = cta;
  if (tid == LNCW * 32 && cta < UT) {
	bool g2;
	int g, rb, hs, d0 = cta;
	if constexpr (TS) ldecode_ts(cta, U1, P2, B2, gord, g2, g, rb, hs); else ldecode(cta, U1, P2, B2, gord, g2, g, rb);
	if (ldbl(dblon, g2, gsz[g]) && (rb & 1)) {
	  d0 = G + atomicAdd(sy + SYNC_WORK, 1);
	  xd0[0] = d0;
	  g2 = true;
	  if (d0 < UT) {
		if constexpr (TS) ldecode_ts(d0, U1, P2, B2, gord, g2, g, rb, hs); else ldecode(d0, U1, P2, B2, gord, g2, g, rb);
	  }
	}
	const bool dbl0 = ldbl(dblon, g2, gsz[g]);
	if (!g2 && !(dbl0 && (rb & 1))) {
	  pubg[0] = g | (dbl0 ? 256 : 0);
	  uq[0] = d0;
	  mbar_arrive(uqfull);
	  const uint8_t* wsrc = p.w13 + ((size_t)(ls + gexp[g]) * L1RB + rb) * 64 * LW_BYTES;
	  const int rot = lrot(rb, lxc(lbucket(gsz[g])), dbl0);
	  mbar_expect_tx(wfull, LWE * LW_BYTES);
	  if (dbl0) {
		tma_load(smem_base + LSmem::OFF_W, wsrc + (size_t)rot * LW_BYTES, (LWE / 2) * LW_BYTES, wfull, policy_evict_first());
		tma_load(smem_base + LSmem::OFF_W + (LWE / 2) * LW_BYTES, wsrc + (size_t)(64 + rot) * LW_BYTES, (LWE / 2) * LW_BYTES,
				 wfull, policy_evict_first());
	  } else {
		tma_load(smem_base + LSmem::OFF_W, wsrc + (size_t)rot * LW_BYTES, LWE * LW_BYTES, wfull, policy_evict_first());
	  }
	  pre1 = true;
	}
  }

  if (warp >= LNCW) {
	asm volatile("setmaxnreg.dec.sync.aligned.u32 32;" ::: "memory");
	if (warp == LNCW) {
	  if (lane == 0) {
		const uint64_t pol = policy_evict_first();
		int it = 0;
		int k1i = 0;
		auto wait_poll = [&](uint32_t bar, uint32_t par) { mbar_wait(bar, par); };
		for (int i = 0;; ++i) {
		  int dn = xd0[0];
		  bool g2 = false;
		  int g = 0, rb = 0, hs = -1;
		  for (bool grab = i != 0;; grab = true) {
			if (grab) dn = G + atomicAdd(sy + SYNC_WORK, 1);
			if (dn >= UT) break;
			if constexpr (TS) ldecode_ts(dn, U1, P2, B2, gord, g2, g, rb, hs); else ldecode(dn, U1, P2, B2, gord, g2, g, rb);
			if (!(ldbl(dblon, g2, gsz[g]) && (rb & 1))) break;
		  }
		  const int d = dn < UT ? dn : -1;
		  if (d >= 0) {
			if (!g2) {
			  while (k1i - k1pub[0] >= 4) __nanosleep(32);
			  __threadfence_block();
			  pubg[k1i & 3] = g | (ldbl(dblon, g2, gsz[g]) ? 256 : 0);
			  ++k1i;
			  __threadfence_block();
			  k1sh[0] = k1i;
			}
		  }
		  if (!(pre1 && i == 0)) {
			uq[i & 3] = d;
			mbar_arrive(uqfull + 8 * (i & 3));
		  }
		  if (d < 0) break;
		  const int RBN = g2 ? L2RB : L1RB;
		  const int e = gexp[g];
		  const uint8_t* wsrc = (g2 ? p.w2 : p.w13) + ((size_t)(ls + e) * RBN + rb) * 64 * LW_BYTES;
		  int nbk;
		  if constexpr (TS) {
			int toff, ns;
			lhalf(gsz[g], hs, toff, ns);
			nbk = lbucket(ns);
		  } else {
			nbk = lbucket(gsz[g]);
		  }
		  const bool dbl = ldbl(dblon, g2, gsz[g]);
		  const int rot = lrot(rb, lxc(nbk), dbl);
		  for (int kc = 0; kc < 64; kc += dbl ? LWE / 2 : LWE, ++it) {
			if (pre1 && it == 0) continue;
			const int s = it % LNWS;
			wait_poll(wempty + 8 * s, ((it / LNWS) & 1) ^ 1);
			if (it == 1 && LSTART) while (xstart[0] < 1) __nanosleep(32);
			mbar_expect_tx(wfull + 8 * s, LWE * LW_BYTES);
			if (dbl) {
			  tma_load(smem_base + LSmem::OFF_W + s * LWE * LW_BYTES, wsrc + (size_t)((kc + rot) & 63) * LW_BYTES,
					   (LWE / 2) * LW_BYTES, wfull + 8 * s, pol);
			  tma_load(smem_base + LSmem::OFF_W + s * LWE * LW_BYTES + (LWE / 2) * LW_BYTES,
					   wsrc + (size_t)(64 + ((kc + rot) & 63)) * LW_BYTES, (LWE / 2) * LW_BYTES, wfull + 8 * s, pol);
			} else {
			  tma_load(smem_base + LSmem::OFF_W + s * LWE * LW_BYTES, wsrc + (size_t)((kc + rot) & 63) * LW_BYTES,
					   LWE * LW_BYTES, wfull + 8 * s, pol);
			}
		  }
		  if (nbk >= 64) {
			const int t = it - 2;
			wait_poll(wempty + 8 * (t % LNWS), (t / LNWS) & 1);
		  }
		}
		k1sh[0] = k1i | (1 << 30);
	  }
	} else if (warp == LNCW + 3) {
	  if (lane == 0) {
		for (int k = 0;;) {
		  const int v = k1sh[0];
		  __threadfence_block();
		  const int n = v & ((1 << 30) - 1);
		  if (k < n) {
			mbar_wait(pubbar + 8 * (k & 3), (k >> 2) & 1);
			int k2 = k + 1;
			while (k2 < n && mbar_test(pubbar + 8 * (k2 & 3), (k2 >> 2) & 1)) ++k2;
			fence_acq_rel_gpu();
			for (; k < k2; ++k) {
			  const int pg = pubg[k & 3];
			  red_relaxed_add(sy + (pg & 255), (pg >> 8) ? 2 * LNCW : LNCW);
			}
			__threadfence_block();
			k1pub[0] = k;
		  } else if (v >> 30) {
			break;
		  } else {
			__nanosleep(128);
		  }
		}
	  }
	} else if (warp == LNCW + 1) {
	  const uint64_t polx = policy_evict_last();
	  int it = 0;
	  bool xtok = false;
	  for (int i = 0;; ++i) {
		mbar_wait(uqfull + 8 * (i & 3), (i >> 2) & 1);
		const int d = uq[i & 3];
		if (d < 0) break;
		bool g2;
		int g, rb, hs = -1, toff = 0, n, ngrp;
		if constexpr (TS) ldecode_ts(d, U1, P2, B2, gord, g2, g, rb, hs); else ldecode(d, U1, P2, B2, gord, g2, g, rb);
		const int e = gexp[g];
		const int lo = (g - gbase[e]) * LNMAX;
		if constexpr (TS) {
		  ngrp = min(LNMAX, cnt[e] - lo);
		  lhalf(ngrp, hs, toff, n);
		} else {
		  n = ngrp = min(LNMAX, cnt[e] - lo);
		}
		const int p0 = off[e] + lo;
		__syncwarp();
		if (!g2 && n <= 16) {
		  for (int c = 0; c < nchunks; ++c) {
			const uint32_t b = cbal[c * 32 + e];
			if ((b >> lane) & 1u) {
			  const int r = cpre[c * 32 + e] + __popc(b & ((1u << lane) - 1u)) - lo;
			  if (r >= 0 && r < n) tokl[r] = c * 32 + lane;
			}
		  }
		} else if (g2) {
		  for (int r = lane; r < n; r += 32) tokl[r] = TS ? p0 + toff + r : p0 + r;
		}
		if (g2) {
		  while (ld_acquire(sy + g) < L1RB * LNCW) __nanosleep(64);
		  fence_proxy_async();
		} else if (n > 16 && !xtok) {
		  while (ld_acquire(sy + SYNC_XT) < (int)gridDim.x) __nanosleep(64);
		  fence_proxy_async();
		  xtok = true;
		}
		__syncwarp();
		const __nv_bfloat16* base = g2 ? p.inter : p.x;
		const int nbk = lbucket(n), xc = lxc(nbk);
		const int rot = lrot(rb, xc, ldbl(dblon, g2, n));
		for (int kcs = 0; kcs < 64; kcs += xc, ++it) {
		  const int s = it % LNXS;
		  mbar_wait(xempty + 8 * s, ((it / LNXS) & 1) ^ 1);
		  const uint32_t xs = smem_base + LSmem::OFF_X + s * LX_BYTES;
		  if (nbk <= 16) {
			const uint32_t rl = xc * 128;
			if (lane == 0) mbar_expect_tx(xfull + 8 * s, n * rl);
			__syncwarp();
			if (lane < n)
			  tma_load(xs + lane * lxrs(nbk), base + (size_t)tokl[lane] * H + ((kcs + rot) & 63) * LKC, rl, xfull + 8 * s, polx);
			if (it == 0) {
			  __syncwarp();
			  if (lane == 0) xstart[0] = 1;
			}
			continue;
		  }
		  const uint32_t cb = ((n + 7) & ~7) * 128;
		  if (lane == 0) mbar_expect_tx(xfull + 8 * s, xc * cb);
		  __syncwarp();
		  if (lane < xc) {
			if constexpr (TS)
			  tma_load(xs + lane * (nbk * 128),
					   p.inter + (g2 ? ltile_base(p, g, p0) : ltile_x(p, g, p0)) +
						   (size_t)(((kcs + rot) & 63) + lane) * (((ngrp + 7) & ~7) * 64) + toff * 64,
					   cb, xfull + 8 * s, polx);
			else
			  tma_load(xs + lane * (nbk * 128),
					   p.inter + (g2 ? ltile_base(p, g, p0) : ltile_x(p, g, p0)) + (size_t)(((kcs + rot) & 63) + lane) * (cb / 2),
					   cb, xfull + 8 * s, polx);
		  }
		  if (it == 0) {
			__syncwarp();
			if (lane == 0) xstart[0] = 1;
		  }
		}
	  }
	}
	return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 112;" ::: "memory");
  if (xtn) {
	for (int s = (int)(((long long)cta * xtn) / G) + warp, s1 = (int)(((long long)(cta + 1) * xtn) / G); s < s1; s += LNCW) {
	  int g = 0, sb = s;
	  for (;; ++g) {
		const int ns = gsz[g] > 16 ? gsz[g] * 16 : 0;
		if (sb < ns) break;
		sb -= ns;
	  }
	  const int e = gexp[g], lo = (g - gbase[e]) * LNMAX, r = sb >> 4, rank = lo + r;
	  int c = 0;
	  while (c + 1 < nchunks && cpre[(c + 1) * 32 + e] <= rank) ++c;
	  const int tok = c * 32 + (int)__fns(cbal[c * 32 + e], 0, rank - cpre[c * 32 + e] + 1);
	  const int ch = 4 * (sb & 15) + (lane >> 3), k8 = lane & 7, n8 = (gsz[g] + 7) & ~7;
	  const uint4 v = __ldg(reinterpret_cast<const uint4*>(p.x + (size_t)tok * H + ch * LKC + k8 * 8));
	  *reinterpret_cast<uint4*>(p.inter + ltile_x(p, g, off[e] + lo) + (size_t)ch * n8 * 64 + (r >> 3) * 512 + k8 * 64 +
								(r & 7) * 8) = v;
	}
	bar_lcons();
	if (tid == 0) {
	  __threadfence();
	  red_release_add(sy + SYNC_XT, 1);
	}
  }
  const int g8 = lane >> 2, t4 = lane & 3;
  uint8_t* lpairs = smem + LSmem::OFF_PAIRS + warp * 512;
  float* const colp = reinterpret_cast<float*>(smem + LSmem::OFF_PAIRS);
  LRing R = {0, 0, 0, 0};
  int n2done = 0, k1c = 0;
  for (int i = 0;; ++i) {
	mbar_wait(uqfull + 8 * (i & 3), (i >> 2) & 1);
	const int d = uq[i & 3];
	if (d < 0) break;
	bool g2;
	int g, rb, hs, toff = 0, n;
	if constexpr (TS) ldecode_ts(d, U1, P2, B2, gord, g2, g, rb, hs); else ldecode(d, U1, P2, B2, gord, g2, g, rb);
	const int e = gexp[g];
	const int lo = (g - gbase[e]) * LNMAX;
	if constexpr (TS) lhalf(min(LNMAX, cnt[e] - lo), hs, toff, n); else n = min(LNMAX, cnt[e] - lo);
	const int p0 = off[e] + lo + toff;
	const int lz = (int)(opaque_u32((uint32_t)lane) >> 5);
	const float gsv = g2 ? p.gs2[ls + e + lz] : p.gs13[ls + e + lz];
	const int nb = lbucket(n);
	__nv_bfloat16 nw0 = __ushort_as_bfloat16(0), nw8 = nw0;
	if (g2) {
	  const int row = rb * 256 + warp * 16 + g8;
	  nw0 = __ldg(p.nw + row);
	  nw8 = __ldg(p.nw + row + 8);
	}
#define LCASE(NB, CALL)                                                                       \
	  {                                                                                       \
		float acc[NB / 2];                                                                    \
		CALL;                                                                                 \
		lunit_epi<NB>(acc, p, g2, p0, rb, warp, g8, t4, n, gsv, nw0, nw8, ssb, g, colp, tid); \
	  }                                                                                       \
	  break;
#define LCASE2(NB)                                                                                              \
	  {                                                                                                         \
		float acc[NB / 2], acc1[NB / 2];                                                                        \
		lunit_mma2<NB, FAST>(acc, acc1, R, wfull, wempty, xfull, xempty, smem, smem_base, warp, lane); \
		lunit_epi<NB>(acc, p, false, p0, rb, warp, g8, t4, n, gsv, nw0, nw8, ssb, g, colp, tid);                \
		lunit_epi<NB>(acc1, p, false, p0, rb + 1, warp, g8, t4, n, gsv, nw0, nw8, ssb, g, colp, tid);           \
	  }                                                                                                         \
	  break;
	switch (ldbl(dblon, g2, n) ? nb + 1 : nb) {
	  case 33: LCASE2(32)
	  case 8: LCASE(8, (lunit_mma_lean<1, FAST>(acc, R, wfull, wempty, xfull, xempty, smem_base, warp, lane, lpairs)))
	  case 16: LCASE(16, (lunit_mma_lean<2, FAST>(acc, R, wfull, wempty, xfull, xempty, smem_base, warp, lane, lpairs)))
	  case 32: LCASE(32, (lunit_mma<32, FAST>(acc, R, wfull, wempty, xfull, xempty, smem, smem_base, warp, lane)))
	  case 64: LCASE(64, (lunit_mma<64, FAST>(acc, R, wfull, wempty, xfull, xempty, smem, smem_base, warp, lane)))
	  case 48: LCASE(48, (lunit_mma<48, FAST>(acc, R, wfull, wempty, xfull, xempty, smem, smem_base, warp, lane)))
	  case 80: LCASE(80, (lunit_mma<80, FAST>(acc, R, wfull, wempty, xfull, xempty, smem, smem_base, warp, lane)))
	  case 96: LCASE(96, (lunit_mma<96, FAST>(acc, R, wfull, wempty, xfull, xempty, smem, smem_base, warp, lane)))
	  case 112: LCASE(112, (lunit_mma<112, FAST>(acc, R, wfull, wempty, xfull, xempty, smem, smem_base, warp, lane)))
	  default: LCASE(128, (lunit_mma<128, FAST>(acc, R, wfull, wempty, xfull, xempty, smem, smem_base, warp, lane)))
	}
#undef LCASE
#undef LCASE2
	{
	  if (g2) {
		++n2done;
	  } else {
		__syncwarp();
		if (lane == 0) mbar_arrive(pubbar + 8 * (k1c & 3));
		++k1c;
	  }
	}
  }
  __syncwarp();
  if (lane == 0 && n2done > 0) red_release_add(sy + SYNC_CNT2, n2done);
  {
	int* const osy = p.sync + (bank ^ 1) * SYNC_BANK;
	float* const oss = p.ss + (bank ^ 1) * SS_BANK;
	for (int i = cta + tid * G; i < SYNC_ZERO; i += LNCW * 32 * G) osy[i] = 0;
	for (int i = cta + tid * G; i < SS_BANK; i += LNCW * 32 * G) oss[i] = 0.f;
  }

  if (warp == 1) phase_d_tables(p, off, cpre, cbal, dpk, dgk, lane, gridDim.x, blockIdx.x);
  if (tid == 0) {
	while (ld_acquire(sy + SYNC_CNT2) < U2 * LNCW) __nanosleep(32);
  }
  bar_lcons();
  constexpr int NCT_L = LNCW * 32;
  if (2 * M > G && M <= 4 * G) phase_d_l<NCT_L>(p, dpk, dgk, tid, G, cta, reinterpret_cast<float*>(smem + LSmem::OFF_PAIRS), ssb);
  else phase_d<NCT_L>(p, off, cpre, cbal, dpk, dgk, tid, G, cta, reinterpret_cast<float*>(smem + LSmem::OFF_PAIRS), ssb);
}

template <bool FAST, bool TS>
static void launch_lk(const Params& p, int grid, cudaStream_t st) {
  constexpr int smem = LSmem::TOTAL;
  static bool init = false;
  if (!init) {
	cudaFuncSetAttribute(moe_kernel_l<FAST, TS>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
	init = true;
  }
  pdl_launch_1(moe_kernel_l<FAST, TS>, grid, LTHREADS, smem, st, p);
}
template <bool FAST>
static void launch_l(const Params& p, int grid, cudaStream_t st) {
  if (p.M > 64) launch_lk<FAST, true>(p, grid, st);
  else launch_lk<FAST, false>(p, grid, st);
}

}

void moe_forward(torch::Tensor x, torch::Tensor ids, torch::Tensor tw, torch::Tensor w13, torch::Tensor w2,
				 torch::Tensor gs13, torch::Tensor gs2, torch::Tensor nw, torch::Tensor inter, torch::Tensor y,
				 torch::Tensor out, torch::Tensor sync, torch::Tensor ss, int64_t local_start,
				 int64_t path, bool fast, int64_t grid, int64_t rflag) {
  moe_w62b_lyrpdltr::Params p;
  p.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  p.ids = ids.data_ptr<int>();
  p.tw = tw.data_ptr<float>();
  p.w13 = w13.data_ptr<uint8_t>();
  p.w2 = w2.data_ptr<uint8_t>();
  p.gs13 = gs13.data_ptr<float>();
  p.gs2 = gs2.data_ptr<float>();
  p.nw = reinterpret_cast<const __nv_bfloat16*>(nw.data_ptr());
  p.inter = reinterpret_cast<__nv_bfloat16*>(inter.data_ptr());
  p.y = reinterpret_cast<__nv_bfloat16*>(y.data_ptr());
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.sync = sync.data_ptr<int>();
  p.ss = ss.data_ptr<float>();
  p.M = (int)x.size(0);
  p.local_start = (int)local_start;
  p.scale_fix = fast ? 256.f : 524288.f;
  p.rflag = (int)rflag;
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  const int g = (int)grid;
  using namespace moe_w62b_lyrpdltr;
  switch (path * 2 + (fast ? 1 : 0)) {
	case 0: launch_t<8, false, false, true>(p, g, st); break;
	case 1: launch_t<8, true, false, true>(p, g, st); break;
	case 2: launch_t<8, false, false>(p, g, st); break;
	case 3: launch_t<8, true, false>(p, g, st); break;
	case 4: launch_t<8, false, true>(p, g, st); break;
	case 5: launch_t<8, true, true>(p, g, st); break;
	case 6: launch_l<false>(p, g, st); break;
	default: launch_l<true>(p, g, st); break;
  }
}
'''
_CPP = ("void moe_forward(torch::Tensor x, torch::Tensor ids, torch::Tensor tw, torch::Tensor w13, torch::Tensor w2,"
        " torch::Tensor gs13, torch::Tensor gs2, torch::Tensor nw, torch::Tensor inter, torch::Tensor y,"
        " torch::Tensor out, torch::Tensor sync, torch::Tensor ss, int64_t local_start, int64_t path, bool fast,"
        " int64_t grid, int64_t rflag);")
_ext = None


def _load():
    global _ext
    if _ext is None:
        _ext = load_inline(
            name="moe_ext_w62b_pdltr", cpp_sources=_CPP, cuda_sources=_SRC, functions=["moe_forward"],
            extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math",
                               "-lineinfo"],
            verbose=False)
    return _ext


_POSW = [[0, 1, 2, 9, 16, 17, 18, 25], [10, 11, 12, 19, 26, 27, 28, 3], [6, 7, 8, 15, 22, 23, 24, 31],
         [20, 21, 32, 39, 4, 5, 48, 55], [40, 41, 42, 49, 56, 57, 58, 33], [34, 35, 36, 43, 50, 51, 52, 59],
         [44, 45, 46, 53, 60, 61, 62, 37], [38, 13, 14, 47, 54, 29, 30, 63]]


def _unpack(packed):
    lo = packed & 0x0F
    hi = packed >> 4
    return torch.stack((lo, hi), dim=-1).flatten(-2)


def _pack_units(w, sf, rows):
    ""
    U = rows.shape[0]
    dev = w.device
    codes = _unpack(w[rows.flatten()]).view(U, 16, 8, 8, 4, 16)
    g = torch.arange(8, device=dev).view(8, 1, 1, 1)
    t = torch.arange(4, device=dev).view(1, 4, 1, 1)
    j = torch.arange(4, device=dev).view(1, 1, 4, 1)
    h = torch.arange(2, device=dev).view(1, 1, 1, 2)
    row = (g + 8 * (j & 1)).expand(8, 4, 4, 2)
    kin = (2 * t + 8 * (j >> 1) + h).expand(8, 4, 4, 2)
    c = codes.permute(0, 2, 3, 4, 1, 5)
    elem = c[:, :, :, :, row, kin]
    elem = elem.permute(0, 1, 2, 4, 5, 3, 6, 7).to(torch.int64)
    elem = elem.reshape(*elem.shape[:-3], 2, 2, 4, 2)
    qpair = torch.zeros(elem.shape[:-3], dtype=torch.int64, device=dev)
    for kk in range(2):
        for jj in range(4):
            for hh in range(2):
                e = elem[..., kk, jj, hh]
                for b in range(4):
                    qpair |= ((e >> b) & 1) << _POSW[kk * 4 + jj][b + 4 * hh]
    q = torch.stack((qpair & 0xffffffff, (qpair >> 32) & 0xffffffff), dim=-1)
    q = q.view(U, 8, 8, 32, 4)
    qb = q.to(torch.int32).view(torch.uint8).view(U, 8, 4096)
    s = sf[rows.flatten()].view(U, 16, 8, 8, 4)
    s = s.view(U, 2, 8, 8, 8, 4).permute(0, 3, 4, 2, 1, 5).reshape(U, 8, 512)
    return torch.cat((qb, s), dim=-1).reshape(U, 36864).contiguous()


def _to_l(sp, rbn):
    E = sp.shape[0]
    out = torch.empty((E, rbn, 64, 9216), dtype=torch.uint8, device=sp.device)
    for e in range(E):
        u = sp[e].view(rbn * 16, 8, 4608)
        codes = u[:, :, :4096].reshape(rbn, 16, 64, 512).permute(0, 2, 1, 3).reshape(rbn, 64, 8192)
        scales = u[:, :, 4096:].reshape(rbn, 16, 64, 64).permute(0, 2, 1, 3).reshape(rbn, 64, 1024)
        out[e] = torch.cat((codes, scales), dim=-1)
    return out


def _M_prepare(weights):
    ""
    dev = weights["w13"].device
    E, R13, _ = weights["w13"].shape
    I = R13 // 2
    H = weights["w2"].shape[1]
    assert I == 4096 and H == 4096
    u = torch.arange(512, device=dev).view(512, 1)
    i = torch.arange(16, device=dev).view(1, 16)
    rows13 = torch.where(i < 8, 8 * u + i, I + 8 * u + (i - 8))
    rows2 = (16 * torch.arange(256, device=dev).view(256, 1) + i)
    w13p = torch.empty((E, 512, 36864), dtype=torch.uint8, device=dev)
    w2p = torch.empty((E, 256, 36864), dtype=torch.uint8, device=dev)
    sf13 = weights["w13_sf"].view(torch.uint8)
    sf2 = weights["w2_sf"].view(torch.uint8)
    fast = True
    for e in range(E):
        w13p[e] = _pack_units(weights["w13"][e], sf13[e], rows13)
        w2p[e] = _pack_units(weights["w2"][e], sf2[e], rows2)
    l13 = _to_l(w13p, 32)
    l2 = _to_l(w2p, 16)
    for sf in (sf13, sf2):
        if bool(((sf & 0x80) != 0).any()) or bool(((sf & 0x78) == 0).any()):
            fast = False
    torch.cuda.synchronize()
    nsm = torch.cuda.get_device_properties(dev).multi_processor_count
    st = {
        "w13": w13p, "w2": w2p, "l13": l13, "l2": l2,
        "gs13": weights["w13_gs"].float().contiguous(), "gs2": weights["w2_gs"].float().contiguous(),
        "nw": weights["post_norm_w"].contiguous(),
        "sync": torch.zeros(16384, dtype=torch.int32, device=dev),
        "ss": torch.zeros(8192, dtype=torch.float32, device=dev),
        "fast": fast, "nsm": nsm,
        "ext": _load(),
    }
    return st


MMAX = 512
PATH_ONE, PATH_SMALL, PATH_DUAL, PATH_LARGE = 0, 1, 2, 3
_PATHS = (
    (1, PATH_ONE),
    (8, PATH_SMALL),
    (56, PATH_DUAL),
    (MMAX, PATH_LARGE),
)


def _M__forward(x, ids, tw, state, local_start, out, rflag=0):
    ""
    M = x.shape[0]
    dev = x.device
    for c0 in range(0, M, MMAX):
        c1 = min(M, c0 + MMAX)
        m = c1 - c0
        path = next(p for lim, p in _PATHS if m <= lim)
        large = path == PATH_LARGE
        maxp = m * 8
        inter = torch.empty((3 * maxp + 1024 if large else maxp, 4096), dtype=torch.bfloat16, device=dev)
        y = torch.empty((maxp, 4096), dtype=torch.bfloat16, device=dev)
        w13, w2 = (state["l13"], state["l2"]) if large else (state["w13"], state["w2"])
        state["ext"].moe_forward(x[c0:c1], ids[c0:c1], tw[c0:c1], w13, w2, state["gs13"],
                                 state["gs2"], state["nw"], inter, y, out[c0:c1], state["sync"], state["ss"],
                                 local_start, path, state["fast"], state["nsm"], rflag)
    return out


def _M_kernel_fn(data, state):
    ""
    cfg = data["config"]
    x = data["hidden_states"]
    ids, tw = data["topk_ids"], data["topk_weights"]
    M = x.shape[0]
    out = torch.empty((M, 4096), dtype=torch.bfloat16, device=x.device)
    ls, lc = cfg["local_start"], cfg.get("local_count", 32)
    if lc == 32:
        return _M__forward(x, ids, tw, state, ls, out)
    acc = torch.zeros((M, 4096), dtype=torch.float32, device=x.device)
    for w0 in range(ls, ls + lc, 32):
        ids_w = ids if w0 + 32 <= ls + lc else torch.where(ids < ls + lc, ids, torch.full_like(ids, -1)).contiguous()
        acc += _M__forward(x, ids_w, tw, state, w0, out).float()
    return acc.to(torch.bfloat16)

# ====================================================================================================
# section proj (from /peers, names ['Config', 'Inputs', 'PLAN', 'Weights', '_forward', 'kernel_fn', 'prepare'] prefixed _P_)
# comments stripped to fit the 1,000,000-byte limit; commented original: /peers snapshot (/peers/muse_bf16_proj/submission.py)
# ====================================================================================================
""

from typing import TypedDict

import torch
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline


class _P_Weights(TypedDict):
    qkv_gate: torch.Tensor
    o: torch.Tensor
    pooler: torch.Tensor
    unpooler: torch.Tensor
    router: torch.Tensor


class _P_Config(TypedDict):
    m: int
    n: int
    k: int
    layer: str


class _P_Inputs(TypedDict):
    x: torch.Tensor
    config: _P_Config


CUDA_SRC = r"""
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <string.h>
#include <stdio.h>

#define DEVI __device__ __forceinline__

DEVI uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

DEVI void mbar_init(uint32_t bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count));
}
DEVI void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
DEVI void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory");
}
DEVI void mbar_arrive_cluster(uint32_t bar_cluster_addr) {
  asm volatile("mbarrier.arrive.shared::cluster.b64 _, [%0];" :: "r"(bar_cluster_addr) : "memory");
}
DEVI void st_async_v2(uint32_t addr, float a, float b, uint32_t bar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];"
			   :: "r"(addr), "f"(a), "f"(b), "r"(bar) : "memory");
}
DEVI void bulk_s2c(uint32_t dst_cluster, uint32_t src_cta, uint32_t bytes, uint32_t bar_cluster) {
  asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
			   :: "r"(dst_cluster), "r"(src_cta), "r"(bytes), "r"(bar_cluster) : "memory");
}
DEVI void bulk_load(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
			   :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
DEVI void mbar_wait(uint32_t bar, uint32_t phase) {
  asm volatile("{\n.reg .pred P1;\nLAB_WAIT:\n"
			   "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
			   "@P1 bra DONE;\nbra LAB_WAIT;\nDONE:\n}\n" :: "r"(bar), "r"(phase) : "memory");
}
DEVI void mbar_wait_cluster(uint32_t bar, uint32_t phase) {
  asm volatile("{\n.reg .pred P1;\nLAB_WAIT:\n"
			   "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P1, [%0], %1;\n"
			   "@P1 bra DONE;\nbra LAB_WAIT;\nDONE:\n}\n" :: "r"(bar), "r"(phase) : "memory");
}

DEVI uint64_t policy_evict_first() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
  return p;
}
DEVI uint64_t policy_evict_last() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p));
  return p;
}
DEVI void prefetch_tmap(const CUtensorMap* tm) {
  asm volatile("prefetch.tensormap [%0];" :: "l"(tm) : "memory");
}

DEVI void tma_load_2d(uint32_t dst, const CUtensorMap* tm, uint32_t bar, int c0, int c1, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
			   " [%0], [%1, {%3, %4}], [%2], %5;"
			   :: "r"(dst), "l"(tm), "r"(bar), "r"(c0), "r"(c1), "l"(pol) : "memory");
}
DEVI void tma_load_2d_mc(uint32_t dst, const CUtensorMap* tm, uint32_t bar, int c0, int c1, uint16_t mask,
						 uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster"
			   ".L2::cache_hint [%0], [%1, {%3, %4}], [%2], %5, %6;"
			   :: "r"(dst), "l"(tm), "r"(bar), "r"(c0), "r"(c1), "h"(mask), "l"(pol) : "memory");
}
DEVI void tma_load_3d(uint32_t dst, const CUtensorMap* tm, uint32_t bar, int c0, int c1, int c2, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
			   " [%0], [%1, {%3, %4, %5}], [%2], %6;"
			   :: "r"(dst), "l"(tm), "r"(bar), "r"(c0), "r"(c1), "r"(c2), "l"(pol) : "memory");
}
DEVI void tma_load_3d_mc(uint32_t dst, const CUtensorMap* tm, uint32_t bar, int c0, int c1, int c2, uint16_t mask,
						 uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster"
			   ".L2::cache_hint [%0], [%1, {%3, %4, %5}], [%2], %6, %7;"
			   :: "r"(dst), "l"(tm), "r"(bar), "r"(c0), "r"(c1), "r"(c2), "h"(mask), "l"(pol) : "memory");
}
DEVI void tma_load_4d(uint32_t dst, const CUtensorMap* tm, uint32_t bar, int c0, int c1, int c2, int c3,
					  uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
			   " [%0], [%1, {%3, %4, %5, %6}], [%2], %7;"
			   :: "r"(dst), "l"(tm), "r"(bar), "r"(c0), "r"(c1), "r"(c2), "r"(c3), "l"(pol) : "memory");
}

DEVI uint64_t make_desc(uint32_t addr) {
  uint64_t d = 0;
  d |= (uint64_t)((addr & 0x3FFFF) >> 4);
  d |= (uint64_t)1 << 16;
  d |= (uint64_t)(1024 >> 4) << 32;
  d |= (uint64_t)1 << 62;
  return d;
}

DEVI void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DEVI void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> DEVI void wgmma_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
template <int N> DEVI void fence_regs(float (&d)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(d[i]) :: "memory");
}

template <int N> DEVI void wgmma_bf16(float (&d)[N / 2], uint64_t da, uint64_t db);

DEVI void cluster_arrive() { asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory"); }
DEVI void cluster_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory"); }
DEVI void cluster_sync() { cluster_arrive(); cluster_wait(); }
DEVI void cluster_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
DEVI uint32_t mapa(uint32_t addr, uint32_t rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(addr), "r"(rank));
  return r;
}
DEVI uint32_t cluster_rank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
}
DEVI float4 ld_dsmem_v4(uint32_t addr) {
  float4 v;
  asm volatile("ld.shared::cluster.v4.f32 {%0, %1, %2, %3}, [%4];"
			   : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(addr) : "memory");
  return v;
}
DEVI void named_bar(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }

template <> __device__ __forceinline__ void wgmma_bf16<8>(float (&d)[4], uint64_t da, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %6, 0;\n"
	"wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 "
	"{%0, %1, %2, %3}, %4, %5, p, 1, 1, 0, 0;\n}\n"
	: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
	: "l"(da), "l"(db), "r"(1));
}

template <> __device__ __forceinline__ void wgmma_bf16<16>(float (&d)[8], uint64_t da, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %10, 0;\n"
	"wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 "
	"{%0, %1, %2, %3, %4, %5, %6, %7}, %8, %9, p, 1, 1, 0, 0;\n}\n"
	: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
	: "l"(da), "l"(db), "r"(1));
}

template <> __device__ __forceinline__ void wgmma_bf16<32>(float (&d)[16], uint64_t da, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %18, 0;\n"
	"wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "
	"{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, %16, %17, p, 1, 1, 0, 0;\n}\n"
	: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
	: "l"(da), "l"(db), "r"(1));
}

template <> __device__ __forceinline__ void wgmma_bf16<64>(float (&d)[32], uint64_t da, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
	"wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
	"{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, %33, p, 1, 1, 0, 0;\n}\n"
	: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
	: "l"(da), "l"(db), "r"(1));
}

template <> __device__ __forceinline__ void wgmma_bf16<128>(float (&d)[64], uint64_t da, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\n"
	"wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "
	"{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, p, 1, 1, 0, 0;\n}\n"
	: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
	: "l"(da), "l"(db), "r"(1));
}

DEVI uint64_t gtimer() { uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }

template <bool OUTF32>
DEVI void store4(void* out, size_t o, float4 v) {
  if (OUTF32) {
	*reinterpret_cast<float4*>(reinterpret_cast<float*>(out) + o) = v;
  } else {
	__nv_bfloat162 lo = __floats2bfloat162_rn(v.x, v.y), hi = __floats2bfloat162_rn(v.z, v.w);
	uint2 pk;
	pk.x = *reinterpret_cast<uint32_t*>(&lo);
	pk.y = *reinterpret_cast<uint32_t*>(&hi);
	*reinterpret_cast<uint2*>(reinterpret_cast<__nv_bfloat16*>(out) + o) = pk;
  }
}
template <bool OUTF32>
DEVI void store1(void* out, size_t o, float v) {
  if (OUTF32) reinterpret_cast<float*>(out)[o] = v;
  else reinterpret_cast<__nv_bfloat16*>(out)[o] = __float2bfloat16_rn(v);
}

template <int MT, int NWG, int RT, int CPS, int STAGES, bool HILO, bool OUTF32, bool WBULK, bool KS, int NACC_, bool CLU, bool XTHR, bool ATOM, bool FIN>
__global__ void __launch_bounds__((NWG + 1) * 128, 1)
skinny_gemm(const CUtensorMap* __restrict__ tmWp, const CUtensorMap* __restrict__ tmXp,
			const uint8_t* __restrict__ wsw, const __nv_bfloat16* __restrict__ xg, void* __restrict__ out, int M, int N, int KC,
			int R, int S, unsigned long long* __restrict__ ctr, float* __restrict__ wsf,
			unsigned long long* dbg, int diag) {
  dbg = nullptr;
  const int S_k = S;
  if (ATOM || FIN) { R = 1; }
  if (!CLU) { R = 1; if (!ATOM && !FIN) S = 1; }
  if (XTHR) R = 1;
  const CUtensorMap& tmW = *tmWp;
  const CUtensorMap& tmX = *tmXp;
  constexpr int NH = HILO ? 2 : 1;
  constexpr int RTB = KS ? RT : RT * NWG;
  constexpr int BN = 64 * RTB;
  constexpr int CPSW = CPS * NH;
  constexpr int W_BYTES = RTB * CPSW * 8192;
  constexpr int X_BYTES = CPS * MT * 128;
  constexpr int STAGE_BYTES = W_BYTES + X_BYTES;
  constexpr int PITCH = BN + 4;
  constexpr int TP = MT + 4;
  constexpr int NT = (NWG + 1) * 128;
  constexpr bool BPUSH = MT >= 64;
  constexpr int RED_BYTES = (MT * PITCH > BN * TP ? MT * PITCH : BN * TP) * 4;
  constexpr int XCH_BYTES = KS ? (NWG - 1) * 128 * RT * (MT / 2) * 4 : 0;
  constexpr int MAIN_BYTES = STAGES * STAGE_BYTES > RED_BYTES + XCH_BYTES ? STAGES * STAGE_BYTES : RED_BYTES + XCH_BYTES;
  const int SLICE = (BN + S - 1) / S;
  const int SLOT = SLICE * TP * 4;

  extern __shared__ uint8_t smem_raw[];
  const uint32_t base = (smem_u32(smem_raw) + 1023) & ~1023u;
  uint8_t* base_ptr = smem_raw + (base - smem_u32(smem_raw));
  const uint32_t bar_full = base + MAIN_BYTES;
  const uint32_t bar_empty = bar_full + STAGES * 8;
  const uint32_t bar_recv = bar_empty + STAGES * 8;
  const uint32_t recv = (bar_recv + 16 + 127) & ~127u;
  unsigned long long* atom_slot = reinterpret_cast<unsigned long long*>(base_ptr + (bar_recv + 8 - base));
  float* recv_ptr = reinterpret_cast<float*>(base_ptr + (recv - base));
  float* red = reinterpret_cast<float*>(base_ptr);

  const int tid = threadIdx.x;
  const int wg = tid / 128;
  const int kz = blockIdx.z;
  const int rx = blockIdx.x % R;
  const int tile0 = blockIdx.x * RTB;
  const int row0 = tile0 * 64;
  const int tok0 = blockIdx.y * MT;
  const int nst = KC / CPS;
  const int st_begin = (int)(((long long)kz * nst) / S);
  const int nk = (int)(((long long)(kz + 1) * nst) / S) - st_begin;
  if (ATOM || FIN) S = 1;
  const int bid = blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z);
  if (dbg && tid == 0) dbg[bid * 8 + 0] = gtimer();
  if (diag & 64) return;

  if (tid == 0) {
	if (!(diag & 8)) {
	  if (!WBULK) prefetch_tmap(&tmW);
	  if (!XTHR) prefetch_tmap(&tmX);
	}
	for (int s = 0; s < STAGES; ++s) {
	  mbar_init(bar_full + 8 * s, XTHR ? 129 : 1);
	  mbar_init(bar_empty + 8 * s, (KS ? 1 : NWG) * R);
	}
	mbar_init(bar_recv, 1);
	if (S > 1) {
	  const int q0 = (kz * BN + S - 1) / S, q1 = ((kz + 1) * BN + S - 1) / S;
	  mbar_expect_tx(bar_recv, (uint32_t)((S - 1) * (q1 - q0) * (BPUSH ? TP : MT) * 4));
	}
	asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
	if ((diag & 16) && WBULK && R == 1) {
	  const uint64_t pw = policy_evict_first();
	  const int n0 = nk < STAGES ? nk : STAGES;
	  for (int it = 0; it < n0; ++it) {
		const uint32_t fb = bar_full + 8 * it;
		mbar_expect_tx(fb, (diag & 1) ? W_BYTES : STAGE_BYTES);
		const int kc = (st_begin + it) * CPS;
#pragma unroll
		for (int t = 0; t < RTB; ++t)
		  bulk_load(base + it * STAGE_BYTES + t * CPSW * 8192, wsw + ((size_t)(tile0 + t) * (KC * NH) + kc * NH) * 8192,
					CPSW * 8192, fb, pw);
	  }
	  if (dbg) dbg[bid * 8 + 3] = gtimer();
	}
  }
  if (CLU && R > 1) {
	cluster_sync();
  } else {
	if (CLU && S > 1) {
	  if (diag & 256) cluster_arrive();
	  else cluster_arrive_relaxed();
	}
	__syncthreads();
  }

  if (wg == 0) {
	if (XTHR || tid == 0) {
	  const uint64_t pw = policy_evict_first();
	  const uint64_t px = policy_evict_last();
	  const int xrows = MT / R;
	  const uint16_t mask = (uint16_t)(((1u << R) - 1u) << (R * kz));
	  const bool early = (diag & 16) && WBULK && R == 1;
	  for (int it = 0; it < nk; ++it) {
		const int s = it % STAGES;
		if (it >= STAGES) {
		  if (R > 1) mbar_wait_cluster(bar_empty + 8 * s, ((it / STAGES) - 1) & 1);
		  else mbar_wait(bar_empty + 8 * s, ((it / STAGES) - 1) & 1);
		}
		const uint32_t fb = bar_full + 8 * s;
		const uint32_t sw = base + s * STAGE_BYTES;
		const int kc = (st_begin + it) * CPS;
		if (dbg && it == 0 && !early && tid == 0) dbg[bid * 8 + 3] = gtimer();
		if (tid == 0 && !(early && it < STAGES)) mbar_expect_tx(fb, ((diag & 1) || XTHR) ? W_BYTES : STAGE_BYTES);
		if (tid == 0) {
		if (early && it < STAGES) {
		} else if (WBULK && (diag & 32)) {
#pragma unroll
		  for (int t = 0; t < RTB; ++t)
			asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
						 :: "r"(sw + t * CPSW * 8192), "l"(wsw + ((size_t)(tile0 + t) * (KC * NH) + kc * NH) * 8192),
							"r"(CPSW * 8192), "r"(fb) : "memory");
		} else if (WBULK) {
#pragma unroll
		  for (int t = 0; t < RTB; ++t)
			bulk_load(sw + t * CPSW * 8192, wsw + ((size_t)(tile0 + t) * (KC * NH) + kc * NH) * 8192, CPSW * 8192,
					  fb, pw);
		} else {
		  tma_load_4d(sw, &tmW, fb, 0, 0, kc * NH, tile0, pw);
		}
		if ((diag & 1) || XTHR) {
		} else if (R > 1) {
#pragma unroll
		  for (int j = 0; j < CPS; ++j)
			tma_load_3d_mc(sw + W_BYTES + j * MT * 128 + rx * xrows * 128, &tmX, fb, 0, tok0 + rx * xrows, kc + j,
						   mask, px);
		} else {
		  tma_load_3d(sw + W_BYTES, &tmX, fb, 0, tok0, kc, px);
		}
		}
		if (XTHR) {
		  const uint32_t sxs = sw + W_BYTES;
		  for (int e = tid; e < CPS * MT * 8; e += 128) {
			const int j = e / (MT * 8), rem = e % (MT * 8), row = rem / 8, c16 = rem % 8;
			const int tok = tok0 + row;
			const __nv_bfloat16* src = xg + (size_t)(tok < M ? tok : 0) * (KC * 64) + (kc + j) * 64 + c16 * 8;
			const uint32_t dst = sxs + j * MT * 128 + row * 128 + ((c16 ^ (row & 7)) << 4);
			asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(tok < M ? 16 : 0) : "memory");
		  }
		  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(fb) : "memory");
		}
	  }
	}
  } else {
	const int c = wg - 1;
	if (ATOM) {
	  const int ct = tid - 128, NC = NWG * 128;
	  unsigned int* cnt = reinterpret_cast<unsigned int*>(ctr);
	  if (ct == 0) {
		unsigned int g0;
		asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(g0) : "l"(cnt + 1) : "memory");
		*atom_slot = g0;
	  }
	  const unsigned G = gridDim.x * gridDim.y * gridDim.z;
	  const size_t total4 = (size_t)M * N / 4;
	  const size_t per = (total4 + G - 1) / G;
	  const size_t z0 = (size_t)bid * per, z1 = z0 + per < total4 ? z0 + per : total4;
	  float4* o4 = reinterpret_cast<float4*>(out);
	  for (size_t i = z0 + ct; i < z1; i += NC) o4[i] = make_float4(0.f, 0.f, 0.f, 0.f);
	  named_bar(3, NC);
	  if (ct == 0) {
		__threadfence();
		if (atomicAdd(cnt, 1u) == G - 1) {
		  cnt[0] = 0;
		  __threadfence();
		  atomicAdd(cnt + 1, 1u);
		}
	  }
	}

	constexpr int NACC = NACC_ > 0 ? NACC_ : (MT <= 32 ? 4 : (MT <= 64 ? 2 : 1));
	float acc[RT][MT / 2];
	float acc2[NACC > 1 ? NACC - 1 : 1][RT][MT / 2];
#pragma unroll
	for (int t = 0; t < RT; ++t)
#pragma unroll
	  for (int i = 0; i < MT / 2; ++i) {
		acc[t][i] = 0.f;
#pragma unroll
		for (int a = 0; a < NACC - 1; ++a) acc2[a][t][i] = 0.f;
	  }
	const uint32_t grp0 = CLU ? cluster_rank() - rx : 0;
	int prev_s = -1;
	for (int it = KS ? c : 0; it < nk; it += KS ? NWG : 1) {
	  const int s = it % STAGES;
	  mbar_wait(bar_full + 8 * s, (it / STAGES) & 1);
	  if (S > 1 && R == 1 && it == (KS ? c : 0)) cluster_wait();
	  if (dbg && tid == 128 && it == 0) dbg[bid * 8 + 1] = gtimer();
	  const uint32_t sw = base + s * STAGE_BYTES;
	  const uint32_t sx = sw + W_BYTES;
	  wgmma_fence();
	  if (!(diag & 2))
#pragma unroll
	  for (int j = 0; j < CPS; ++j) {
#pragma unroll
		for (int kk = 0; kk < 4; ++kk) {
		  const uint64_t db = make_desc(sx + j * MT * 128 + kk * 32);
#pragma unroll
		  for (int h = 0; h < NH; ++h)
#pragma unroll
			for (int t = 0; t < RT; ++t) {
			  const uint64_t da = make_desc(sw + (((KS ? 0 : c * RT) + t) * CPSW + j * NH + h) * 8192 + kk * 32);
			  const int a = ((j * 4 + kk) * NH + h) % NACC;
			  if (a == 0) wgmma_bf16<MT>(acc[t], da, db);
			  else wgmma_bf16<MT>(acc2[a > 0 ? a - 1 : 0][t], da, db);
			}
		}
	  }
	  wgmma_commit();
	  if (KS || (diag & 128)) {
		wgmma_wait<0>();
		prev_s = s;
	  } else {
		wgmma_wait<1>();
	  }
	  if (prev_s >= 0 && (tid & 127) == 0) {
		if (R > 1) {
		  for (int q = 0; q < R; ++q) mbar_arrive_cluster(mapa(bar_empty + 8 * prev_s, grp0 + q));
		} else {
		  mbar_arrive(bar_empty + 8 * prev_s);
		}
	  }
	  prev_s = s;
	}
	if (S > 1 && R == 1 && (KS ? c : 0) >= nk) cluster_wait();
	wgmma_wait<0>();
#pragma unroll
	for (int t = 0; t < RT; ++t) {
	  fence_regs(acc[t]);
#pragma unroll
	  for (int a = 0; a < NACC - 1; ++a) {
		fence_regs(acc2[a][t]);
#pragma unroll
		for (int i = 0; i < MT / 2; ++i) acc[t][i] += acc2[a][t][i];
	  }
	}
	if (dbg && tid == 128) dbg[bid * 8 + 2] = gtimer();
	const int w = (tid & 127) / 32, l = tid & 31;
	named_bar(1, NWG * 128);
	const int rbase = KS ? 0 : c * RT;
	bool active = true;
	if (KS && NWG > 1) {
	  float* xch = reinterpret_cast<float*>(base_ptr + RED_BYTES);
	  if (c > 0) {
#pragma unroll
		for (int t = 0; t < RT; ++t)
#pragma unroll
		  for (int i = 0; i < MT / 2; ++i) xch[(((c - 1) * RT + t) * (MT / 2) + i) * 128 + (tid & 127)] = acc[t][i];
	  }
	  named_bar(1, NWG * 128);
	  if (c == 0) {
		for (int c2 = 1; c2 < NWG; ++c2)
#pragma unroll
		  for (int t = 0; t < RT; ++t)
#pragma unroll
			for (int i = 0; i < MT / 2; ++i) acc[t][i] += xch[(((c2 - 1) * RT + t) * (MT / 2) + i) * 128 + (tid & 127)];
	  } else {
		active = false;
	  }
	}
	if (!active) {
	} else if (S == 1) {
#pragma unroll
	  for (int t = 0; t < RT; ++t) {
		const int r = (rbase + t) * 64 + w * 16 + l / 4;
#pragma unroll
		for (int i = 0; i < MT / 8; ++i) {
		  const int tk = i * 8 + (l % 4) * 2;
		  red[tk * PITCH + r] = acc[t][4 * i + 0];
		  red[(tk + 1) * PITCH + r] = acc[t][4 * i + 1];
		  red[tk * PITCH + r + 8] = acc[t][4 * i + 2];
		  red[(tk + 1) * PITCH + r + 8] = acc[t][4 * i + 3];
		}
	  }
	} else if (BPUSH) {
#pragma unroll
	  for (int t = 0; t < RT; ++t) {
		const int r = (rbase + t) * 64 + w * 16 + l / 4;
#pragma unroll
		for (int i = 0; i < MT / 8; ++i) {
		  const int tk = i * 8 + (l % 4) * 2;
		  *reinterpret_cast<float2*>(red + r * TP + tk) = make_float2(acc[t][4 * i + 0], acc[t][4 * i + 1]);
		  *reinterpret_cast<float2*>(red + (r + 8) * TP + tk) = make_float2(acc[t][4 * i + 2], acc[t][4 * i + 3]);
		}
	  }
	  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
	  constexpr int WRITERS = KS ? 128 : NWG * 128;
	  named_bar(2, WRITERS);
	  if (tid == 128) {
		if (dbg) dbg[bid * 8 + 4] = gtimer();
		const uint32_t col0 = cluster_rank() - R * kz;
		for (int q = 0; q < S; ++q) {
		  if (q == kz) continue;
		  const int q0 = (q * BN + S - 1) / S, q1 = ((q + 1) * BN + S - 1) / S;
		  const int slot = kz < q ? kz : kz - 1;
		  bulk_s2c(mapa(recv + slot * SLOT, col0 + R * q), base + q0 * TP * 4, (q1 - q0) * TP * 4,
				   mapa(bar_recv, col0 + R * q));
		}
	  }
	} else {
	  if (dbg && tid == 128) dbg[bid * 8 + 4] = gtimer();
	  const uint32_t col0 = cluster_rank() - R * kz;
#pragma unroll
	  for (int t = 0; t < RT; ++t) {
#pragma unroll
		for (int h8 = 0; h8 < 2; ++h8) {
		  const int r = (rbase + t) * 64 + w * 16 + l / 4 + 8 * h8;
		  const int q = (r * S) / BN;
		  if (q == kz) {
#pragma unroll
			for (int i = 0; i < MT / 8; ++i) {
			  const int tk = i * 8 + (l % 4) * 2;
			  *reinterpret_cast<float2*>(red + r * TP + tk) = make_float2(acc[t][4 * i + 2 * h8], acc[t][4 * i + 2 * h8 + 1]);
			}
		  } else {
			const int q0 = (q * BN + S - 1) / S;
			const int slot = kz < q ? kz : kz - 1;
			const uint32_t dst = mapa(recv + slot * SLOT + (r - q0) * TP * 4, col0 + R * q);
			const uint32_t rbar = mapa(bar_recv, col0 + R * q);
#pragma unroll
			for (int i = 0; i < MT / 8; ++i) {
			  const int tk = i * 8 + (l % 4) * 2;
			  st_async_v2(dst + tk * 4, acc[t][4 * i + 2 * h8], acc[t][4 * i + 2 * h8 + 1], rbar);
			}
		  }
		}
	  }
	}
  }

  const int mvalid = min(MT, M - tok0);
  if (S == 1) {
	__syncthreads();
	if (ATOM) {
	  if (tid == 0) {
		const unsigned int g0 = (unsigned int)*atom_slot;
		unsigned int g;
		do {
		  asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(g) : "l"(reinterpret_cast<unsigned int*>(ctr) + 1) : "memory");
		} while (g == g0);
	  }
	  __syncthreads();
	}
	const int items = mvalid * (BN / 4);
	for (int i = tid; i < items; i += NT) {
	  const int t = i / (BN / 4), r4 = (i % (BN / 4)) * 4;
	  const float4 v = *reinterpret_cast<const float4*>(red + t * PITCH + r4);
	  if (ATOM || FIN) {
		float* p = (FIN ? wsf : reinterpret_cast<float*>(out)) + (size_t)(tok0 + t) * N + row0 + r4;
		asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};"
					 :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
	  } else if (!(diag & 4)) {
		store4<OUTF32>(out, (size_t)(tok0 + t) * N + row0 + r4, v);
	  }
	}
	if (FIN) {
	  __threadfence();
	  __syncthreads();
	  volatile unsigned int* flag = reinterpret_cast<volatile unsigned int*>(atom_slot);
	  if (tid == 0) {
		unsigned int* cnt = reinterpret_cast<unsigned int*>(ctr) + blockIdx.x + gridDim.x * blockIdx.y;
		const unsigned int old = atomicAdd(cnt, 1u);
		const unsigned int last = old == (unsigned int)(S_k - 1);
		if (last) *cnt = 0u;
		*flag = last;
	  }
	  __syncthreads();
	  if (*flag) {
		__threadfence();
		for (int i = tid; i < items; i += NT) {
		  const int t = i / (BN / 4), r4 = (i % (BN / 4)) * 4;
		  float4* p = reinterpret_cast<float4*>(wsf + (size_t)(tok0 + t) * N + row0 + r4);
		  const float4 v = __ldcg(p);
		  __stcg(p, make_float4(0.f, 0.f, 0.f, 0.f));
		  store4<false>(out, (size_t)(tok0 + t) * N + row0 + r4, v);
		}
	  }
	}
  } else {
	if (R == 1 && wg == 0) cluster_wait();
	__syncthreads();
	mbar_wait(bar_recv, 0);
	if (BPUSH && R == 1) cluster_arrive();
	if (dbg && tid == 0) dbg[bid * 8 + 5] = gtimer();
	const int q0 = (kz * BN + S - 1) / S, q1 = ((kz + 1) * BN + S - 1) / S;
	const int rows = q1 - q0;
	const int tg = (mvalid + 3) / 4;
	const int items = rows * tg;
	for (int i = tid; i < items; i += NT) {
	  const int rr = i % rows, t4 = (i / rows) * 4, r = q0 + rr;
	  float4 v = *reinterpret_cast<const float4*>(red + r * TP + t4);
	  for (int p = 0; p < S - 1; ++p) {
		const float4 u = *reinterpret_cast<const float4*>(recv_ptr + p * (SLOT / 4) + rr * TP + t4);
		v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w;
	  }
	  const size_t o = (size_t)(tok0 + t4) * N + row0 + r;
	  if (diag & 4) continue;
	  store1<OUTF32>(out, o, v.x);
	  if (t4 + 1 < mvalid) store1<OUTF32>(out, o + N, v.y);
	  if (t4 + 2 < mvalid) store1<OUTF32>(out, o + 2 * (size_t)N, v.z);
	  if (t4 + 3 < mvalid) store1<OUTF32>(out, o + 3 * (size_t)N, v.w);
	}
  }
  if (dbg && tid == 0) dbg[bid * 8 + 6] = gtimer();
  if (BPUSH && S > 1 && R == 1) cluster_wait();
  if (R > 1) cluster_sync();
  if (dbg && tid == 0) dbg[bid * 8 + 7] = gtimer();
}

static PFN_cuTensorMapEncodeTiled_v12000 get_encode() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
	cudaDriverEntryPointQueryResult q;
	void* p = nullptr;
	cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q);
	fn = (PFN_cuTensorMapEncodeTiled_v12000)p;
  }
  return fn;
}

static int encode(CUtensorMap* tm, const void* ptr, int rank, const long long* dims, const long long* strides_bytes,
				  const int* box) {
  cuuint64_t gd[5], gs[4];
  cuuint32_t bx[5], es[5];
  for (int i = 0; i < rank; ++i) { gd[i] = dims[i]; bx[i] = box[i]; es[i] = 1; }
  for (int i = 0; i < rank - 1; ++i) gs[i] = strides_bytes[i];
  CUresult r = get_encode()(tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, rank, const_cast<void*>(ptr), gd, gs, bx, es,
							CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
							CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  return (int)r;
}

int sk_make_xmap(void* tm_out, const void* x, int M, int K, int rows, int cps) {
  long long xd[3] = {64, M, K / 64};
  long long xs[2] = {(long long)K * 2, 128};
  int xb[3] = {64, rows, cps};
  return encode((CUtensorMap*)tm_out, x, 3, xd, xs, xb);
}
int sk_make_map(void* tm_out, const void* ptr, int rank, const long long* dims, const long long* strides,
				const long long* box) {
  int b[5];
  for (int i = 0; i < rank; ++i) b[i] = (int)box[i];
  return encode((CUtensorMap*)tm_out, ptr, rank, dims, strides, b);
}

template <int MT, int NWG, int RT, int CPS, int STAGES, bool HILO, bool OUTF32, bool WBULK, bool KS, int NACC_, bool CLU, bool XTHR, bool ATOM, bool FIN>
static int launch_t(const CUtensorMap* tmWd, const CUtensorMap* tmXd, const void* wsw, const void* x, void* out, int M,
					int N, int K, int R, int S, unsigned long long* ctr, float* wsf, unsigned long long* dbg, int query,
					int diag, cudaStream_t st) {
  constexpr int NH = HILO ? 2 : 1;
  constexpr int RTB = KS ? RT : RT * NWG;
  constexpr int BN = 64 * RTB;
  constexpr int STAGE_BYTES = RTB * CPS * NH * 8192 + CPS * MT * 128;
  constexpr int PITCH = BN + 4, TP = MT + 4;
  constexpr int RED_BYTES = (MT * PITCH > BN * TP ? MT * PITCH : BN * TP) * 4;
  constexpr int XCH_BYTES = KS ? (NWG - 1) * 128 * RT * (MT / 2) * 4 : 0;
  constexpr int MAIN_BYTES = STAGES * STAGE_BYTES > RED_BYTES + XCH_BYTES ? STAGES * STAGE_BYTES : RED_BYTES + XCH_BYTES;
  const int SLOT = ((BN + S - 1) / S) * TP * 4;
  const int Sr = (ATOM || FIN) ? 1 : S;
  const int smem = 1024 + MAIN_BYTES + STAGES * 16 + 16 + 128 + (Sr > 1 ? (Sr - 1) * SLOT : 0);
  auto kern = skinny_gemm<MT, NWG, RT, CPS, STAGES, HILO, OUTF32, WBULK, KS, NACC_, CLU, XTHR, ATOM, FIN>;
  static bool init = false;
  if (!init) {
	if (cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, 227 * 1024) != cudaSuccess) return -1;
	if (CLU) cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
	init = true;
  }
  if (smem > 227 * 1024) return -4;
  if (!CLU && R * ((ATOM || FIN) ? 1 : S) != 1) return -5;
  if (FIN && (OUTF32 || ATOM || CLU || R != 1 || ((ctr == nullptr || wsf == nullptr) && !query))) return -9;
  if (XTHR && R != 1) return -6;
  if (ATOM && (!OUTF32 || R != 1 || (ctr == nullptr && !query))) return -7;
  if ((K / 64) % CPS != 0 || N % BN != 0 || MT % R != 0 || (MT / R) % 8 != 0) return -3;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(N / BN, (M + MT - 1) / MT, S);
  cfg.blockDim = dim3((NWG + 1) * 128);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = st;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = R;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = (ATOM || FIN) ? 1 : S;
  cfg.attrs = attr;
  cfg.numAttrs = (R * Sr > 1) ? 1 : 0;
  int KC = K / 64;
  if (ATOM) {
	int per_sm = 0, dev = 0, nsm = 0;
	cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kern, (NWG + 1) * 128, smem);
	cudaGetDevice(&dev);
	cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
	const long long G = (long long)cfg.gridDim.x * cfg.gridDim.y * cfg.gridDim.z;
	if (G > (long long)per_sm * nsm) return query ? 0 : -8;
	if (query) return 1 << 20;
  }
  if (FIN && query) return 1 << 20;
  if (query) {
	int nc = 0;
	cudaError_t e = cudaOccupancyMaxActiveClusters(&nc, kern, &cfg);
	return e == cudaSuccess ? nc : -1000 - (int)e;
  }
  cudaError_t e = cudaLaunchKernelEx(&cfg, kern, tmWd, tmXd, (const uint8_t*)wsw, (const __nv_bfloat16*)x, out, M, N, KC, R, S, ctr, wsf, dbg, diag);
  return e == cudaSuccess ? 0 : 1000 + (int)e;
}

int sk_run(int cfg_id, const void* wmap, const void* wsw, const void* x, void* out, int M, int N, int K, int R,
		   int S, unsigned long long* ctr, float* wsf, unsigned long long* dbg, int query, int diag, cudaStream_t st) {
  const CUtensorMap* tmWd = (const CUtensorMap*)wmap;
  const CUtensorMap* tmXd = tmWd + 1;
  switch (cfg_id) {
	case 0: return launch_t<8, 1, 1, 4, 4, false, false, true, false, 0, true, true, false, false>(tmWd, tmXd, wsw, x, out, M, N, K, R, S, ctr, wsf, dbg, query, diag, st);
	case 1: return launch_t<8, 2, 1, 4, 4, false, false, true, true, 0, false, true, false, false>(tmWd, tmXd, wsw, x, out, M, N, K, R, S, ctr, wsf, dbg, query, diag, st);
	case 2: return launch_t<8, 1, 1, 4, 4, false, false, true, false, 0, false, true, false, false>(tmWd, tmXd, wsw, x, out, M, N, K, R, S, ctr, wsf, dbg, query, diag, st);
	case 3: return launch_t<8, 1, 1, 1, 4, true, true, true, false, 0, false, true, true, false>(tmWd, tmXd, wsw, x, out, M, N, K, R, S, ctr, wsf, dbg, query, diag, st);
	case 4: return launch_t<16, 1, 1, 4, 4, false, false, true, false, 0, true, true, false, false>(tmWd, tmXd, wsw, x, out, M, N, K, R, S, ctr, wsf, dbg, query, diag, st);
	case 5: return launch_t<16, 2, 1, 4, 4, false, false, true, true, 0, false, true, false, false>(tmWd, tmXd, wsw, x, out, M, N, K, R, S, ctr, wsf, dbg, query, diag, st);
	case 6: return launch_t<16, 1, 1, 4, 4, false, false, true, false, 0, false, true, false, false>(tmWd, tmXd, wsw, x, out, M, N, K, R, S, ctr, wsf, dbg, query, diag, st);
	case 7: return launch_t<16, 1, 1, 1, 4, true, true, true, false, 0, false, true, true, false>(tmWd, tmXd, wsw, x, out, M, N, K, R, S, ctr, wsf, dbg, query, diag, st);
	case 8: return launch_t<32, 1, 1, 4, 4, false, false, true, false, 0, true, true, false, false>(tmWd, tmXd, wsw, x, out, M, N, K, R, S, ctr, wsf, dbg, query, diag, st);
	case 9: return launch_t<32, 1, 1, 4, 4, false, false, true, false, 0, false, true, false, false>(tmWd, tmXd, wsw, x, out, M, N, K, R, S, ctr, wsf, dbg, query, diag, st);
	case 10: return launch_t<32, 1, 1, 1, 8, true, true, true, false, 0, false, true, true, false>(tmWd, tmXd, wsw, x, out, M, N, K, R, S, ctr, wsf, dbg, query, diag, st);
	case 11: return launch_t<32, 1, 1, 1, 4, true, true, true, false, 0, false, true, true, false>(tmWd, tmXd, wsw, x, out, M, N, K, R, S, ctr, wsf, dbg, query, diag, st);
	case 12: return launch_t<64, 2, 1, 1, 6, true, true, true, true, 0, false, true, true, false>(tmWd, tmXd, wsw, x, out, M, N, K, R, S, ctr, wsf, dbg, query, diag, st);
	case 13: return launch_t<128, 2, 1, 1, 6, true, true, true, true, 0, false, true, true, false>(tmWd, tmXd, wsw, x, out, M, N, K, R, S, ctr, wsf, dbg, query, diag, st);
	case 14: return launch_t<128, 2, 1, 1, 4, true, true, true, true, 0, false, true, true, false>(tmWd, tmXd, wsw, x, out, M, N, K, R, S, ctr, wsf, dbg, query, diag, st);
	default: return -100;
  }
}

DEVI void ldsm_x4(uint32_t (&r)[4], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
			   : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
DEVI void ldsm_x2(uint32_t (&r)[2], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];" : "=r"(r[0]), "=r"(r[1]) : "r"(addr));
}
DEVI void mma16816(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
			   "{%0, %1, %2, %3};"
			   : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
			   : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

DEVI uint64_t gtimer_m() { uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
template <int MT, int RB, int CPS, int STAGES, int NW>
__global__ void __launch_bounds__(32 * (NW + 1))
mms_gemm(const uint8_t* __restrict__ wsw, const __nv_bfloat16* __restrict__ xg, __nv_bfloat16* __restrict__ out,
		 int M, int N, int KC, unsigned long long* dbg) {
  dbg = nullptr;
  constexpr int RT = RB / 16;
  constexpr int NTT = MT / 8;
  constexpr int W_BYTES = RB * CPS * 128;
  constexpr int XP = CPS * 128 + 16;
  constexpr int X_BYTES = MT * XP;
  constexpr int STAGE_BYTES = W_BYTES + X_BYTES;
  constexpr int STEPS = CPS * 4;
  constexpr int RP = MT + 1;
  constexpr int RED_BYTES = NW * RB * RP * 4;
  constexpr int MAIN_BYTES = STAGES * STAGE_BYTES > RED_BYTES ? STAGES * STAGE_BYTES : RED_BYTES;

  extern __shared__ uint8_t smem_raw[];
  const uint32_t base = (smem_u32(smem_raw) + 1023) & ~1023u;
  uint8_t* base_ptr = smem_raw + (base - smem_u32(smem_raw));
  const uint32_t bar_full = base + MAIN_BYTES;
  const uint32_t bar_empty = bar_full + STAGES * 8;
  const int tid = threadIdx.x, warp = tid / 32, l = tid & 31;
  const int row0 = blockIdx.x * RB;
  const int nk = KC / CPS;
  const int K = KC * 64;

  if (dbg && tid == 0) dbg[blockIdx.x * 8] = gtimer_m();
  if (tid == 0) {
	for (int s = 0; s < STAGES; ++s) {
	  mbar_init(bar_full + 8 * s, 1);
	  mbar_init(bar_empty + 8 * s, NW);
	}
	asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();

  if (warp == NW) {
	const uint64_t pw = policy_evict_first();
	const uint64_t px = policy_evict_last();
	const uint8_t* wbase = wsw + (size_t)blockIdx.x * KC * RB * 128;
	for (int it = 0; it < nk; ++it) {
	  const int s = it % STAGES;
	  if (it >= STAGES) mbar_wait(bar_empty + 8 * s, ((it / STAGES) - 1) & 1);
	  const uint32_t fb = bar_full + 8 * s;
	  const uint32_t sw = base + s * STAGE_BYTES;
	  const int kc = it * CPS;
	  if (dbg && l == 0 && it == 0) dbg[blockIdx.x * 8 + 3] = gtimer_m();
	  if (l == 0) {
		mbar_expect_tx(fb, W_BYTES + M * CPS * 128);
		bulk_load(sw, wbase + (size_t)it * W_BYTES, W_BYTES, fb, pw);
	  }
	  __syncwarp();
	  for (int row = l; row < M; row += 32)
		bulk_load(sw + W_BYTES + row * XP, xg + (size_t)row * K + kc * 64, CPS * 128, fb, px);
	}
  } else {
	float acc[RT][NTT][4];
#pragma unroll
	for (int r = 0; r < RT; ++r)
#pragma unroll
	  for (int t = 0; t < NTT; ++t)
#pragma unroll
		for (int i = 0; i < 4; ++i) acc[r][t][i] = 0.f;
	const int arow = l & 15, ahalf = l >> 4;
	const int btok = l & 7, bhalf = (l >> 3) & 1;
	const bool tok_ok[2] = {true, true};
	(void)tok_ok;
	for (int it = 0; it < nk; ++it) {
	  const int s = it % STAGES;
	  mbar_wait(bar_full + 8 * s, (it / STAGES) & 1);
	  if (dbg && it == 0 && tid == 0) dbg[blockIdx.x * 8 + 1] = gtimer_m();
	  const uint32_t sw = base + s * STAGE_BYTES;
	  const uint32_t sx = sw + W_BYTES;
#pragma unroll
	  for (int st = warp; st < STEPS; st += NW) {
		const int j = st / 4, kk = st % 4;
		uint32_t b[NTT][2];
#pragma unroll
		for (int t = 0; t < NTT; ++t) {
		  const int tok = t * 8 + btok;
		  ldsm_x2(b[t], sx + tok * XP + j * 128 + (2 * kk + bhalf) * 16);
		  if (t * 8 + l / 4 >= M) { b[t][0] = 0u; b[t][1] = 0u; }
		}
#pragma unroll
		for (int r = 0; r < RT; ++r) {
		  uint32_t a[4];
		  const int row = r * 16 + arow;
		  ldsm_x4(a, sw + j * RB * 128 + row * 128 + (((2 * kk + ahalf) ^ (row & 7)) << 4));
#pragma unroll
		  for (int t = 0; t < NTT; ++t) mma16816(acc[r][t], a, b[t]);
		}
	  }
	  __syncwarp();
	  if (l == 0) mbar_arrive(bar_empty + 8 * s);
	}
	if (dbg && tid == 0) dbg[blockIdx.x * 8 + 2] = gtimer_m();
	float* red = reinterpret_cast<float*>(base_ptr);
	asm volatile("bar.sync 1, %0;" :: "r"(32 * NW) : "memory");
#pragma unroll
	for (int r = 0; r < RT; ++r)
#pragma unroll
	  for (int t = 0; t < NTT; ++t) {
		const int rr = r * 16 + l / 4, tt = t * 8 + 2 * (l % 4);
		float* p = red + (warp * RB + rr) * RP + tt;
		p[0] = acc[r][t][0];
		p[1] = acc[r][t][1];
		p[8 * RP] = acc[r][t][2];
		p[8 * RP + 1] = acc[r][t][3];
	  }
	asm volatile("bar.sync 1, %0;" :: "r"(32 * NW) : "memory");
	for (int i = tid; i < RB * M; i += 32 * NW) {
	  const int rr = i % RB, tt = i / RB;
	  float v = 0.f;
#pragma unroll
	  for (int w = 0; w < NW; ++w) v += red[(w * RB + rr) * RP + tt];
	  out[(size_t)tt * N + row0 + rr] = __float2bfloat16_rn(v);
	}
	if (dbg && tid == 0) dbg[blockIdx.x * 8 + 6] = gtimer_m();
  }
}

template <int MT, int RB, int CPS, int STAGES, int NW>
static int mms_launch_t(const void* wsw, const void* x, void* out, int M, int N, int K, cudaStream_t st,
						unsigned long long* dbg) {
  constexpr int STAGE_BYTES = RB * CPS * 128 + MT * (CPS * 128 + 16);
  constexpr int RED_BYTES = NW * RB * (MT + 1) * 4;
  constexpr int MAIN_BYTES = STAGES * STAGE_BYTES > RED_BYTES ? STAGES * STAGE_BYTES : RED_BYTES;
  constexpr int SMEM = 1024 + MAIN_BYTES + STAGES * 16;
  auto kern = mms_gemm<MT, RB, CPS, STAGES, NW>;
  static bool init = false;
  if (!init) {
	if (SMEM > 227 * 1024 || cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM) != cudaSuccess) {
	  cudaGetLastError();
	  return -1;
	}
	init = true;
  }
  if (M > MT || N % RB != 0 || (K / 64) % CPS != 0) return -3;
  kern<<<N / RB, 32 * (NW + 1), SMEM, st>>>((const uint8_t*)wsw, (const __nv_bfloat16*)x, (__nv_bfloat16*)out, M, N,
										   K / 64, dbg);
  cudaError_t e = cudaGetLastError();
  return e == cudaSuccess ? 0 : 1000 + (int)e;
}

int mms_run(int cfg_id, const void* wsw, const void* x, void* out, int M, int N, int K, cudaStream_t st,
			unsigned long long* dbg) {
  switch (cfg_id) {
	case 0: return mms_launch_t<8, 32, 8, 3, 8>(wsw, x, out, M, N, K, st, dbg);
	case 1: return mms_launch_t<8, 64, 2, 6, 8>(wsw, x, out, M, N, K, st, dbg);
	case 2: return mms_launch_t<8, 16, 16, 3, 8>(wsw, x, out, M, N, K, st, dbg);
	default: return -100;
  }
}

template <> __device__ __forceinline__ void wgmma_bf16<96>(float (&d)[48], uint64_t da, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %50, 0;\n"
	"wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 "
	"{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47}, %48, %49, p, 1, 1, 0, 0;\n}\n"
	: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47])
	: "l"(da), "l"(db), "r"(1));
}

template <> __device__ __forceinline__ void wgmma_bf16<192>(float (&d)[96], uint64_t da, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %98, 0;\n"
	"wgmma.mma_async.sync.aligned.m64n192k16.f32.bf16.bf16 "
	"{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95}, %96, %97, p, 1, 1, 0, 0;\n}\n"
	: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95])
	: "l"(da), "l"(db), "r"(1));
}

template <> __device__ __forceinline__ void wgmma_bf16<256>(float (&d)[128], uint64_t da, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %130, 0;\n"
	"wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 "
	"{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111, %112, %113, %114, %115, %116, %117, %118, %119, %120, %121, %122, %123, %124, %125, %126, %127}, %128, %129, p, 1, 1, 0, 0;\n}\n"
	: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]), "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]), "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]), "+f"(d[124]), "+f"(d[125]), "+f"(d[126]), "+f"(d[127])
	: "l"(da), "l"(db), "r"(1));
}

DEVI uint64_t gtimer_b() { uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
DEVI void stmatrix_x4_trans(uint32_t addr, uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"
			   :: "r"(addr), "r"(a), "r"(b), "r"(c), "r"(d) : "memory");
}
DEVI uint32_t pack_bf16(float lo, float hi) {
  __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&v);
}

template <int MT, int NWG, int STAGES>
__global__ void __launch_bounds__((NWG + 1) * 128, 1)
big_gemm(const __grid_constant__ CUtensorMap tmX, const uint8_t* __restrict__ wsw, __nv_bfloat16* __restrict__ out,
		 float4* __restrict__ ws, unsigned int* __restrict__ ctr, int M, int N, int KC, int S, int E,
		 unsigned long long* dbg) {
  dbg = nullptr;
  constexpr int BN = 64 * NWG;
  constexpr int W_BYTES = NWG * 8192;
  constexpr int X_BYTES = MT * 128;
  constexpr int STAGE_BYTES = W_BYTES + X_BYTES;
  constexpr int OP = BN * 2 + 16;
  constexpr int OUT_BYTES = MT * OP;
  constexpr int MAIN_BYTES = STAGES * STAGE_BYTES > OUT_BYTES ? STAGES * STAGE_BYTES : OUT_BYTES;
  constexpr int NJ = MT / 8;
  constexpr int NC = NWG * 128;
  constexpr int NJP = (NJ * NC * 16 <= STAGE_BYTES) ? NJ : ((NJ / 2) * NC * 16 <= STAGE_BYTES ? NJ / 2 : NJ / 4);
  constexpr int NPC = NJ / NJP;
  constexpr int PIECE = NJP * NC * 16;
  static_assert(PIECE <= STAGE_BYTES, "piece larger than a stage");

  extern __shared__ uint8_t smem_raw[];
  const uint32_t base = (smem_u32(smem_raw) + 1023) & ~1023u;
  const uint32_t bar_full = base + MAIN_BYTES;
  const uint32_t bar_empty = bar_full + STAGES * 8;

  const int tid = threadIdx.x;
  const int wg = tid / 128;
  const int kz = (S - 1) - (int)blockIdx.z;
  const int tile0 = blockIdx.x * NWG;
  const int row0 = tile0 * 64;
  const int tok0 = blockIdx.y * MT;
  const int tl = blockIdx.x + gridDim.x * blockIdx.y;
  const int nk0 = S > 1 ? KC / S + E : KC;
  const int it0 = kz == 0 ? 0 : nk0 + ((kz - 1) * (KC - nk0)) / (S - 1);
  const int nk = kz == 0 ? nk0 : nk0 + (kz * (KC - nk0)) / (S - 1) - it0;
  const int npieces = kz == 0 ? (S - 1) * NPC : 0;
  const int xrows = M < MT ? M : MT;

  if (tid == 0) {
	prefetch_tmap(&tmX);
	for (int s = 0; s < STAGES; ++s) {
	  mbar_init(bar_full + 8 * s, 1);
	  mbar_init(bar_empty + 8 * s, NWG);
	}
	asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  const int bid = blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z);
  if (dbg && tid == 0) dbg[bid * 8] = gtimer_b();

  if (wg == 0) {
	if (tid == 0) {
	  unsigned int target = 0;
	  if (npieces) target = (atomicAdd(ctr + tl, 1u) / S + 1) * S;
	  uint64_t pw;
	  if (gridDim.y > 1) asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pw));
	  else pw = policy_evict_first();
	  const uint64_t px = policy_evict_last();
	  for (int it = 0; it < nk + npieces; ++it) {
		const int s = it % STAGES;
		if (it >= STAGES) mbar_wait(bar_empty + 8 * s, ((it / STAGES) - 1) & 1);
		const uint32_t fb = bar_full + 8 * s;
		const uint32_t sw = base + s * STAGE_BYTES;
		if (it < nk) {
		  const int kc = it0 + it;
		  mbar_expect_tx(fb, W_BYTES + xrows * 128);
#pragma unroll
		  for (int t = 0; t < NWG; ++t)
			bulk_load(sw + t * 8192, wsw + ((size_t)(tile0 + t) * KC + kc) * 8192, 8192, fb, pw);
		  tma_load_3d(sw + W_BYTES, &tmX, fb, 0, tok0, kc, px);
		} else {
		  if (it == nk) {
			unsigned int v;
			do {
			  asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(ctr + tl) : "memory");
			} while ((int)(v - target) < 0);
			asm volatile("fence.proxy.async.global;" ::: "memory");
			if (dbg) dbg[bid * 8 + 4] = gtimer_b();
		  }
		  const int pi = it - nk, p = 1 + pi / NPC, jp = pi % NPC;
		  mbar_expect_tx(fb, PIECE);
		  bulk_load(sw, ws + ((size_t)(tl * S + p) * NJ + jp * NJP) * NC, PIECE, fb, pw);
		}
	  }
	}
	return;
  }

  const int c = wg - 1, ct = tid - 128;
  float acc[MT / 2];
#pragma unroll
  for (int i = 0; i < MT / 2; ++i) acc[i] = 0.f;
  int prev_s = -1;
  for (int it = 0; it < nk; ++it) {
	const int s = it % STAGES;
	mbar_wait(bar_full + 8 * s, (it / STAGES) & 1);
	const uint32_t sw = base + s * STAGE_BYTES;
	wgmma_fence();
#pragma unroll
	for (int kk = 0; kk < 4; ++kk)
	  wgmma_bf16<MT>(acc, make_desc(sw + c * 8192 + kk * 32), make_desc(sw + W_BYTES + kk * 32));
	wgmma_commit();
	wgmma_wait<1>();
	if (prev_s >= 0 && (tid & 127) == 0) mbar_arrive(bar_empty + 8 * prev_s);
	prev_s = s;
  }
  wgmma_wait<0>();
  fence_regs(acc);
  if (prev_s >= 0 && (tid & 127) == 0) mbar_arrive(bar_empty + 8 * prev_s);
  if (dbg && ct == 0) dbg[bid * 8 + 1] = gtimer_b();

  if (kz > 0) {
	float4* mine = ws + (size_t)(tl * S + kz) * NJ * NC + ct;
#pragma unroll
	for (int j = 0; j < NJ; ++j) mine[j * NC] = make_float4(acc[4 * j], acc[4 * j + 1], acc[4 * j + 2], acc[4 * j + 3]);
	if (dbg && ct == 0) dbg[bid * 8 + 5] = gtimer_b();
	named_bar(1, NC);
	if (ct == 0) {
	  __threadfence();
	  if (dbg) dbg[bid * 8 + 6] = gtimer_b();
	  atomicAdd(ctr + tl, 1u);
	  if (dbg) dbg[bid * 8 + 3] = gtimer_b();
	}
	return;
  }

  for (int it = nk; it < nk + npieces; ++it) {
	const int s = it % STAGES;
	mbar_wait(bar_full + 8 * s, (it / STAGES) & 1);
	const float4* src = reinterpret_cast<const float4*>(smem_raw + (base + s * STAGE_BYTES - smem_u32(smem_raw))) + ct;
	const int jp = (it - nk) % NPC;
#pragma unroll
	for (int q = 0; q < NPC; ++q)
	  if (q == jp) {
#pragma unroll
		for (int jj = 0; jj < NJP; ++jj) {
		  const float4 u = src[jj * NC];
		  const int j = q * NJP + jj;
		  acc[4 * j] += u.x; acc[4 * j + 1] += u.y; acc[4 * j + 2] += u.z; acc[4 * j + 3] += u.w;
		}
	  }
	if ((tid & 127) == 0) mbar_arrive(bar_empty + 8 * s);
  }
  if (dbg && ct == 0) dbg[bid * 8 + 2] = gtimer_b();

  const int w = (tid & 127) / 32, l = tid & 31;
  named_bar(1, NC);
  {
	const int q = l >> 3, i8 = l & 7;
#pragma unroll
	for (int j = 0; j < NJ; j += 2) {
	  const uint32_t addr = base + (8 * (j + (q >> 1)) + i8) * OP + (c * 64 + w * 16 + 8 * (q & 1)) * 2;
	  stmatrix_x4_trans(addr, pack_bf16(acc[4 * j], acc[4 * j + 1]), pack_bf16(acc[4 * j + 2], acc[4 * j + 3]),
						pack_bf16(acc[4 * j + 4], acc[4 * j + 5]), pack_bf16(acc[4 * j + 6], acc[4 * j + 7]));
	}
  }
  named_bar(1, NC);
  if (dbg && ct == 0) dbg[bid * 8 + 5] = gtimer_b();
  const int nt = min(MT, M - tok0);
  constexpr int CPR = BN * 2 / 16;
  const uint8_t* tile = smem_raw + (base - smem_u32(smem_raw));
#pragma unroll 8
  for (int i = ct; i < MT * CPR; i += NC) {
	const int t = i / CPR, c16 = i % CPR;
	if (t < nt) {
	  const uint4 v = *reinterpret_cast<const uint4*>(tile + t * OP + c16 * 16);
	  *reinterpret_cast<uint4*>(out + (size_t)(tok0 + t) * N + row0 + c16 * 8) = v;
	}
  }
  if (dbg && ct == 0) dbg[bid * 8 + 3] = gtimer_b();
}

static PFN_cuTensorMapEncodeTiled_v12000 big_get_encode() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
	cudaDriverEntryPointQueryResult q;
	void* p = nullptr;
	cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q);
	fn = (PFN_cuTensorMapEncodeTiled_v12000)p;
  }
  return fn;
}

template <int MT, int NWG, int STAGES>
static int big_launch_t(const void* wsw, const void* x, void* out, void* ws, size_t ws_bytes, unsigned int* ctr, int M,
						int N, int K, int S, int E, int query, cudaStream_t st, unsigned long long* dbg) {
  constexpr int BN = 64 * NWG;
  constexpr int STAGE_BYTES = NWG * 8192 + MT * 128;
  constexpr int OUT_BYTES = MT * (BN * 2 + 16);
  constexpr int MAIN_BYTES = STAGES * STAGE_BYTES > OUT_BYTES ? STAGES * STAGE_BYTES : OUT_BYTES;
  constexpr int SMEM = 1024 + MAIN_BYTES + STAGES * 16;
  auto kern = big_gemm<MT, NWG, STAGES>;
  static bool init = false;
  if (!init) {
	if (SMEM > 227 * 1024 || cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM) != cudaSuccess) {
	  cudaGetLastError();
	  return -1;
	}
	init = true;
  }
  const int KC = K / 64;
  if (N % BN != 0 || K % 64 != 0 || S < 1 || S > 8) return -3;
  if (S > 1 && (E < 0 || KC / S + E >= KC || (KC - KC / S - E) / (S - 1) < 1)) return -4;
  dim3 grid(N / BN, (M + MT - 1) / MT, S);
  if (S > 1) {
	const long long G = (long long)grid.x * grid.y * grid.z;
	if (G * (MT / 2) * NWG * 128 * 4 > (long long)ws_bytes && !query) return -7;
	int per_sm = 0, dev = 0, nsm = 0;
	cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kern, (NWG + 1) * 128, SMEM);
	cudaGetDevice(&dev);
	cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
	if (G > (long long)per_sm * nsm) return query ? 0 : -8;
  }
  if (query) return 1;
  CUtensorMap tm;
  cuuint64_t gd[3] = {64, (cuuint64_t)M, (cuuint64_t)KC};
  cuuint64_t gs[2] = {(cuuint64_t)K * 2, 128};
  cuuint32_t bx[3] = {64, (cuuint32_t)(M < MT ? M : MT), 1}, es[3] = {1, 1, 1};
  CUresult cr = big_get_encode()(&tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, const_cast<void*>(x), gd, gs, bx, es,
								 CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
								 CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (cr != CUDA_SUCCESS) return 2000 + (int)cr;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid;
  cfg.blockDim = dim3((NWG + 1) * 128);
  cfg.dynamicSmemBytes = SMEM;
  cfg.stream = st;
  cudaError_t e = cudaLaunchKernelEx(&cfg, kern, tm, (const uint8_t*)wsw, (__nv_bfloat16*)out, (float4*)ws, ctr, M, N,
									 KC, S, E, dbg);
  return e == cudaSuccess ? 0 : 1000 + (int)e;
}

template <int CW, int STAGES>
__global__ void __launch_bounds__((CW + 1) * 128, 1)
norm_gemm(const __grid_constant__ CUtensorMap tmX, const __grid_constant__ CUtensorMap tmX1,
		  const uint8_t* __restrict__ wsw, __nv_bfloat16* __restrict__ out, int M, int N, int KC, int flags) {
  constexpr int TM = CW * 64;
  constexpr int W_BYTES = 2 * 8192;
  constexpr int X_BYTES = TM * 128;
  constexpr int STAGE_BYTES = W_BYTES + X_BYTES;
  constexpr int OP = 128 * 2 + 16;
  constexpr int OUT_BYTES = TM * OP;
  constexpr int MAIN_BYTES = STAGES * STAGE_BYTES > OUT_BYTES ? STAGES * STAGE_BYTES : OUT_BYTES;
  extern __shared__ uint8_t smem_raw[];
  const uint32_t base = (smem_u32(smem_raw) + 1023) & ~1023u;
  const uint32_t bar_full = base + MAIN_BYTES;
  const uint32_t bar_empty = bar_full + STAGES * 8;
  const int tid = threadIdx.x, wg = tid / 128;
  const int bxw = (flags & 1) ? blockIdx.y : blockIdx.x, byt = (flags & 1) ? blockIdx.x : blockIdx.y;
  const int ntt = (flags & 1) ? gridDim.x : gridDim.y;
  const int tile0 = bxw * 2;
  const int row0 = tile0 * 64;
  const bool last = byt == ntt - 1;
  const int tok0 = byt * TM;
  const int xrows = last ? M - tok0 : TM;
  const CUtensorMap* tx = last ? &tmX1 : &tmX;
  const int xtok = last ? 0 : tok0;
  if (tid == 0) {
	prefetch_tmap(tx);
	for (int s = 0; s < STAGES; ++s) {
	  mbar_init(bar_full + 8 * s, 1);
	  mbar_init(bar_empty + 8 * s, CW);
	}
	asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (wg == 0) {
	if (tid == 0) {
	  uint64_t pw;
	  if (flags & 2) pw = policy_evict_last();
	  else if (ntt > 1) asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pw));
	  else pw = policy_evict_first();
	  const uint64_t px = policy_evict_last();
	  for (int it = 0; it < KC; ++it) {
		const int s = it % STAGES;
		if (it >= STAGES) mbar_wait(bar_empty + 8 * s, ((it / STAGES) - 1) & 1);
		const uint32_t fb = bar_full + 8 * s;
		const uint32_t sw = base + s * STAGE_BYTES;
		mbar_expect_tx(fb, W_BYTES + xrows * 128);
#pragma unroll
		for (int t = 0; t < 2; ++t) {
		  if (flags & 4)
			asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
						 :: "r"(sw + t * 8192), "l"(wsw + ((size_t)(tile0 + t) * KC + it) * 8192), "r"(8192), "r"(fb) : "memory");
		  else
			bulk_load(sw + t * 8192, wsw + ((size_t)(tile0 + t) * KC + it) * 8192, 8192, fb, pw);
		}
		tma_load_3d(sw + W_BYTES, tx, fb, 0, xtok, it, px);
	  }
	}
	return;
  }
  const int c = wg - 1;
  float acc[64];
#pragma unroll
  for (int i = 0; i < 64; ++i) acc[i] = 0.f;
  int prev_s = -1;
  for (int it = 0; it < KC; ++it) {
	const int s = it % STAGES;
	mbar_wait(bar_full + 8 * s, (it / STAGES) & 1);
	const uint32_t sw = base + s * STAGE_BYTES;
	wgmma_fence();
#pragma unroll
	for (int kk = 0; kk < 4; ++kk)
	  wgmma_bf16<128>(acc, make_desc(sw + W_BYTES + c * 64 * 128 + kk * 32), make_desc(sw + kk * 32));
	wgmma_commit();
	wgmma_wait<1>();
	if (prev_s >= 0 && (tid & 127) == 0) mbar_arrive(bar_empty + 8 * prev_s);
	prev_s = s;
  }
  wgmma_wait<0>();
  fence_regs(acc);
  const int w = (tid & 127) / 32, l = tid & 31;
  asm volatile("bar.sync 1, %0;" :: "r"(CW * 128) : "memory");
  const uint32_t tb = base + c * 64 * OP;
  {
	const int q = l >> 3, i8 = l & 7;
#pragma unroll
	for (int j = 0; j < 16; j += 2) {
	  const uint32_t addr = tb + (w * 16 + 8 * (q & 1) + i8) * OP + (8 * (j + (q >> 1))) * 2;
	  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};"
				   :: "r"(addr), "r"(pack_bf16(acc[4 * j], acc[4 * j + 1])), "r"(pack_bf16(acc[4 * j + 2], acc[4 * j + 3])),
					  "r"(pack_bf16(acc[4 * j + 4], acc[4 * j + 5])), "r"(pack_bf16(acc[4 * j + 6], acc[4 * j + 7]))
				   : "memory");
	}
  }
  asm volatile("bar.sync %0, 128;" :: "r"(2 + c) : "memory");
  const int nt = min(64, xrows - c * 64);
  const uint8_t* tile = smem_raw + (tb - smem_u32(smem_raw));
#pragma unroll 4
  for (int i = tid & 127; i < 64 * 16; i += 128) {
	const int t = i / 16, c16 = i % 16;
	if (t < nt) {
	  const uint4 v = *reinterpret_cast<const uint4*>(tile + t * OP + c16 * 16);
	  *reinterpret_cast<uint4*>(out + (size_t)(tok0 + c * 64 + t) * N + row0 + c16 * 8) = v;
	}
  }
}

template <int CW, int STAGES>
static int norm_launch_t(const void* wsw, const void* x, void* out, int M, int N, int K, int query, cudaStream_t st,
						 int flags) {
  constexpr int TM = CW * 64;
  constexpr int STAGE_BYTES = 2 * 8192 + TM * 128;
  constexpr int OUT_BYTES = TM * (128 * 2 + 16);
  constexpr int MAIN_BYTES = STAGES * STAGE_BYTES > OUT_BYTES ? STAGES * STAGE_BYTES : OUT_BYTES;
  constexpr int SMEM = 1024 + MAIN_BYTES + STAGES * 16;
  auto kern = norm_gemm<CW, STAGES>;
  static bool init = false;
  if (!init) {
	if (SMEM > 227 * 1024 || cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM) != cudaSuccess) {
	  cudaGetLastError();
	  return -1;
	}
	init = true;
  }
  const int KC = K / 64;
  if (N % 128 != 0 || K % 64 != 0) return -3;
  dim3 grid(N / 128, (M + TM - 1) / TM, 1);
  const int ntt = grid.y;
  if (flags & 1) grid = dim3(ntt, N / 128, 1);
  if (query) return 1;
  cuuint64_t gs[2] = {(cuuint64_t)K * 2, 128};
  cuuint32_t es[3] = {1, 1, 1};
  const int full = M / TM, rem = M - (ntt - 1) * TM;
  CUtensorMap tm, tm1;
  {
	cuuint64_t gd[3] = {64, (cuuint64_t)(full > 0 ? full * TM : M), (cuuint64_t)KC};
	cuuint32_t bx[3] = {64, (cuuint32_t)(full > 0 ? TM : M), 1};
	CUresult cr = big_get_encode()(&tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, const_cast<void*>(x), gd, gs, bx, es,
								   CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
								   CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
	if (cr != CUDA_SUCCESS) return 2000 + (int)cr;
  }
  {
	const __nv_bfloat16* xl = (const __nv_bfloat16*)x + (size_t)(ntt - 1) * TM * K;
	cuuint64_t gd[3] = {64, (cuuint64_t)rem, (cuuint64_t)KC};
	cuuint32_t bx[3] = {64, (cuuint32_t)rem, 1};
	CUresult cr = big_get_encode()(&tm1, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, const_cast<__nv_bfloat16*>(xl), gd, gs, bx, es,
								   CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
								   CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
	if (cr != CUDA_SUCCESS) return 3000 + (int)cr;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid;
  cfg.blockDim = dim3((CW + 1) * 128);
  cfg.dynamicSmemBytes = SMEM;
  cfg.stream = st;
  cudaError_t e = cudaLaunchKernelEx(&cfg, kern, tm, tm1, (const uint8_t*)wsw, (__nv_bfloat16*)out, M, N, KC, flags);
  return e == cudaSuccess ? 0 : 1000 + (int)e;
}

int norm_run(int cfg_id, const void* wsw, const void* x, void* out, int M, int N, int K, int query, cudaStream_t st,
			 int flags) {
  switch (cfg_id) {

	default: return -100;
  }
}

int big_run(int cfg_id, const void* wsw, const void* x, void* out, void* ws, size_t ws_bytes, unsigned int* ctr, int M,
			int N, int K, int S, int E, int query, cudaStream_t st, unsigned long long* dbg) {
  switch (cfg_id) {
	case 0: return big_launch_t<64, 1, 12>(wsw, x, out, ws, ws_bytes, ctr, M, N, K, S, E, query, st, dbg);
	case 1: return big_launch_t<96, 1, 10>(wsw, x, out, ws, ws_bytes, ctr, M, N, K, S, E, query, st, dbg);
	case 2: return big_launch_t<128, 1, 8>(wsw, x, out, ws, ws_bytes, ctr, M, N, K, S, E, query, st, dbg);
	case 3: return big_launch_t<192, 1, 6>(wsw, x, out, ws, ws_bytes, ctr, M, N, K, S, E, query, st, dbg);
	case 4: return big_launch_t<256, 1, 5>(wsw, x, out, ws, ws_bytes, ctr, M, N, K, S, E, query, st, dbg);
	default: return -100;
  }
}

template <typename WT> struct WVec;
template <> struct WVec<__nv_bfloat16> {
  static constexpr int E = 8;
  DEVI static void unpack(const uint4& v, float (&f)[8]) {
	const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
	for (int i = 0; i < 4; ++i) {
	  const float2 t = __bfloat1622float2(p[i]);
	  f[2 * i] = t.x; f[2 * i + 1] = t.y;
	}
  }
};
template <> struct WVec<float> {
  static constexpr int E = 4;
  DEVI static void unpack(const uint4& v, float (&f)[4]) {
	f[0] = __uint_as_float(v.x); f[1] = __uint_as_float(v.y); f[2] = __uint_as_float(v.z); f[3] = __uint_as_float(v.w);
  }
};

DEVI uint4 ldg_stream(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];"
			   : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}

template <typename WT, typename OT, int MTOK, int RPC, int NW, int BATCH>
__global__ void __launch_bounds__(NW * 32)
gemv_k(const WT* __restrict__ w, const __nv_bfloat16* __restrict__ x, OT* __restrict__ out, int M, int N, int K) {
  constexpr int E = WVec<WT>::E;
  const int tid = threadIdx.x, warp = tid / 32, lane = tid & 31;
  const int row0 = blockIdx.x * RPC;
  const int NB = K / E;
  const int JB = NB / (NW * 32);
  __shared__ float red[NW][RPC][MTOK];
  float acc[RPC][MTOK];
#pragma unroll
  for (int r = 0; r < RPC; ++r)
#pragma unroll
	for (int t = 0; t < MTOK; ++t) acc[r][t] = 0.f;
  const uint4* wv = reinterpret_cast<const uint4*>(w + (size_t)row0 * K);
  for (int j = 0; j < JB; ++j) {
	const int blk = (j * NW + warp) * 32 + lane;
	float xf[MTOK][E];
#pragma unroll
	for (int t = 0; t < MTOK; ++t) {
	  if (t < M) {
		const __nv_bfloat16* xp = x + (size_t)t * K + blk * E;
		if (E == 8) {
		  const uint4 xv = *reinterpret_cast<const uint4*>(xp);
		  const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&xv);
#pragma unroll
		  for (int i = 0; i < E / 2; ++i) { const float2 f = __bfloat1622float2(p[i]); xf[t][2 * i] = f.x; xf[t][2 * i + 1] = f.y; }
		} else {
		  const uint2 xv = *reinterpret_cast<const uint2*>(xp);
		  const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&xv);
#pragma unroll
		  for (int i = 0; i < E / 2; ++i) { const float2 f = __bfloat1622float2(p[i]); xf[t][2 * i] = f.x; xf[t][2 * i + 1] = f.y; }
		}
	  } else {
#pragma unroll
		for (int i = 0; i < E; ++i) xf[t][i] = 0.f;
	  }
	}
#pragma unroll
	for (int rb = 0; rb < RPC; rb += BATCH) {
	  uint4 v[BATCH];
#pragma unroll
	  for (int b = 0; b < BATCH; ++b)
		if (rb + b < RPC) v[b] = ldg_stream(wv + (size_t)(rb + b) * NB + blk);
#pragma unroll
	  for (int b = 0; b < BATCH; ++b)
		if (rb + b < RPC) {
		  float f[E];
		  WVec<WT>::unpack(v[b], f);
#pragma unroll
		  for (int t = 0; t < MTOK; ++t)
#pragma unroll
			for (int i = 0; i < E; ++i) acc[rb + b][t] = fmaf(f[i], xf[t][i], acc[rb + b][t]);
		}
	}
  }
#pragma unroll
  for (int r = 0; r < RPC; ++r)
#pragma unroll
	for (int t = 0; t < MTOK; ++t) {
	  float v = acc[r][t];
#pragma unroll
	  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
	  if (lane == 0) red[warp][r][t] = v;
	}
  __syncthreads();
  for (int i = tid; i < RPC * MTOK; i += NW * 32) {
	const int r = i % RPC, t = i / RPC;
	if (t >= M) continue;
	float v = 0.f;
#pragma unroll
	for (int q = 0; q < NW; ++q) v += red[q][r][t];
	if (sizeof(OT) == 4) reinterpret_cast<float*>(out)[(size_t)t * N + row0 + r] = v;
	else reinterpret_cast<__nv_bfloat16*>(out)[(size_t)t * N + row0 + r] = __float2bfloat16_rn(v);
  }
}

template <typename WT, typename OT, int MTOK, int RPC, int NW, int BATCH>
static int gemv_launch_t(const void* w, const void* x, void* out, int M, int N, int K, cudaStream_t st) {
  constexpr int E = 16 / sizeof(WT);
  if (M > MTOK || N % RPC != 0 || K % (NW * 32 * E) != 0) return -3;
  gemv_k<WT, OT, MTOK, RPC, NW, BATCH><<<N / RPC, NW * 32, 0, st>>>((const WT*)w, (const __nv_bfloat16*)x, (OT*)out, M, N, K);
  cudaError_t e = cudaGetLastError();
  return e == cudaSuccess ? 0 : 1000 + (int)e;
}



template <typename... Args, typename... Act>
static cudaError_t pdl_launch(void (*kern)(Args...), dim3 grid, dim3 block, size_t smem, cudaStream_t st,
							  Act&&... args) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid;
  cfg.blockDim = block;
  cfg.dynamicSmemBytes = smem;
  cfg.stream = st;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  return cudaLaunchKernelEx(&cfg, kern, std::forward<Act>(args)...);
}
DEVI uint4 ldg_stream_c(const void* p) {
  uint4 v;
  asm volatile("ld.global.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];"
			   : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
DEVI uint4 ldx_c4(const void* p) {
  uint4 v;
  asm volatile("ld.global.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
DEVI uint2 ldx_c2(const void* p) {
  uint2 v;
  asm volatile("ld.global.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
  return v;
}
template <typename WT, typename OT, int MTOK, int RPC, int NW, int KT>
__global__ void __launch_bounds__(NW * 32)
gemv2_k(const WT* __restrict__ w, const __nv_bfloat16* __restrict__ x, OT* __restrict__ out, int M, int N) {
  constexpr int E = WVec<WT>::E;
  constexpr int NB = KT / E;
  constexpr int JB = NB / (NW * 32);
  static_assert(JB * NW * 32 == NB, "K must split evenly over the lanes");
  const int tid = threadIdx.x, warp = tid / 32, lane = tid & 31;
  const int row0 = blockIdx.x * RPC;
  __shared__ float red[NW][RPC][MTOK];
  const uint4* wv = reinterpret_cast<const uint4*>(w + (size_t)row0 * KT);
  uint4 v[JB][RPC];
#pragma unroll
  for (int j = 0; j < JB; ++j)
#pragma unroll
	for (int r = 0; r < RPC; ++r) v[j][r] = ldg_stream_c(wv + (size_t)r * NB + (j * NW + warp) * 32 + lane);
  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  float acc[RPC][MTOK];
#pragma unroll
  for (int r = 0; r < RPC; ++r)
#pragma unroll
	for (int t = 0; t < MTOK; ++t) acc[r][t] = 0.f;
#pragma unroll
  for (int j = 0; j < JB; ++j) {
	const int blk = (j * NW + warp) * 32 + lane;
#pragma unroll
	for (int t = 0; t < MTOK; ++t) {
	  float xf[E];
	  if (t < M) {
		const __nv_bfloat16* xp = x + (size_t)t * KT + blk * E;
		if (E == 8) {
		  const uint4 xv = ldx_c4(xp);
		  const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&xv);
#pragma unroll
		  for (int i = 0; i < E / 2; ++i) { const float2 f = __bfloat1622float2(p[i]); xf[2 * i] = f.x; xf[2 * i + 1] = f.y; }
		} else {
		  const uint2 xv = ldx_c2(xp);
		  const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&xv);
#pragma unroll
		  for (int i = 0; i < E / 2; ++i) { const float2 f = __bfloat1622float2(p[i]); xf[2 * i] = f.x; xf[2 * i + 1] = f.y; }
		}
	  } else {
#pragma unroll
		for (int i = 0; i < E; ++i) xf[i] = 0.f;
	  }
#pragma unroll
	  for (int r = 0; r < RPC; ++r) {
		float f[E];
		WVec<WT>::unpack(v[j][r], f);
#pragma unroll
		for (int i = 0; i < E; ++i) acc[r][t] = fmaf(f[i], xf[i], acc[r][t]);
	  }
	}
  }
#pragma unroll
  for (int r = 0; r < RPC; ++r)
#pragma unroll
	for (int t = 0; t < MTOK; ++t) {
	  float s = acc[r][t];
#pragma unroll
	  for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
	  if (lane == 0) red[warp][r][t] = s;
	}
  __syncthreads();
  for (int i = tid; i < RPC * MTOK; i += NW * 32) {
	const int r = i % RPC, t = i / RPC;
	if (t >= M) continue;
	float s = 0.f;
#pragma unroll
	for (int q = 0; q < NW; ++q) s += red[q][r][t];
	if (sizeof(OT) == 4) reinterpret_cast<float*>(out)[(size_t)t * N + row0 + r] = s;
	else reinterpret_cast<__nv_bfloat16*>(out)[(size_t)t * N + row0 + r] = __float2bfloat16_rn(s);
  }
}

template <typename WT, typename OT, int MTOK, int RPC, int NW, int KT>
static int gemv2_launch_t(const void* w, const void* x, void* out, int M, int N, int K, cudaStream_t st) {
  if (M > MTOK || N % RPC != 0 || K != KT) return -3;
  pdl_launch(gemv2_k<WT, OT, MTOK, RPC, NW, KT>, dim3(N / RPC), dim3(NW * 32), 0, st, (const WT*)w, (const __nv_bfloat16*)x, (OT*)out, M, N);
  cudaError_t e = cudaGetLastError();
  return e == cudaSuccess ? 0 : 1000 + (int)e;
}

int gemv_run(int cfg_id, const void* w, const void* x, void* out, int M, int N, int K, cudaStream_t st) {
  switch (cfg_id) {
	case 0: return gemv2_launch_t<float, float, 1, 1, 16, 8192>(w, x, out, M, N, K, st);
	case 1: return gemv2_launch_t<__nv_bfloat16, __nv_bfloat16, 1, 4, 16, 4096>(w, x, out, M, N, K, st);
	default: return -100;
  }
}

DEVI void mma16816_d(float (&d)[4], const uint4& a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
			   "{%0, %1, %2, %3};"
			   : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
			   : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}
DEVI uint4 ldg_nc16(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];"
			   : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}

template <bool HILO, int MTOK, int RT, int NW, int CH, int KT, bool XSM>
__global__ void __launch_bounds__(NW * 32)
dmma_k(const uint4* __restrict__ wf, const __nv_bfloat16* __restrict__ x, void* __restrict__ out, int M, int N, int S,
	   unsigned int* __restrict__ ctr) {
  constexpr int NH = HILO ? 2 : 1;
  constexpr int NT = MTOK / 8;
  constexpr int STEPS = KT / 16;
  const int tid = threadIdx.x, warp = tid / 32, l = tid & 31;
  const int kz = blockIdx.y;
  const int g0 = blockIdx.x * RT;
  const int sps = STEPS / S;
  const int s0 = kz * sps;
  const int spw = sps / NW;
  const int nch = spw / CH;
  __shared__ float red[NW][RT * 16][MTOK + 1];
  __shared__ unsigned int gen0;

  float acc[RT][NT][4];
#pragma unroll
  for (int r = 0; r < RT; ++r)
#pragma unroll
	for (int t = 0; t < NT; ++t)
#pragma unroll
	  for (int i = 0; i < 4; ++i) acc[r][t][i] = 0.f;

  const int bt = l >> 2, bk = (l & 3) * 2;
  extern __shared__ __align__(16) uint8_t xs_raw[];
  const int XP = sps * 32 + 16;
  auto load_chunk = [&](int c, uint4 (&a)[CH][RT][NH], uint32_t (&b)[CH][NT][2]) {
#pragma unroll
	for (int i = 0; i < CH; ++i) {
	  const int s = s0 + (c * CH + i) * NW + warp;
#pragma unroll
	  for (int r = 0; r < RT; ++r)
#pragma unroll
		for (int h = 0; h < NH; ++h) a[i][r][h] = ldg_nc16(wf + (((size_t)(g0 + r) * STEPS + s) * NH + h) * 32 + l);
	  if (XSM) continue;
#pragma unroll
	  for (int t = 0; t < NT; ++t) {
		const int tok = t * 8 + bt;
		if (tok < M) {
		  const __nv_bfloat16* xp = x + (size_t)tok * KT + s * 16 + bk;
		  b[i][t][0] = *reinterpret_cast<const uint32_t*>(xp);
		  b[i][t][1] = *reinterpret_cast<const uint32_t*>(xp + 8);
		} else {
		  b[i][t][0] = 0u; b[i][t][1] = 0u;
		}
	  }
	}
  };
  auto smem_b = [&](int c, uint32_t (&b)[CH][NT][2]) {
#pragma unroll
	for (int i = 0; i < CH; ++i) {
	  const int sl = (c * CH + i) * NW + warp;
#pragma unroll
	  for (int t = 0; t < NT; ++t) {
		const uint8_t* p = xs_raw + (t * 8 + bt) * XP + sl * 32 + bk * 2;
		b[i][t][0] = *reinterpret_cast<const uint32_t*>(p);
		b[i][t][1] = *reinterpret_cast<const uint32_t*>(p + 16);
	  }
	}
  };
  uint4 a0[CH][RT][NH], a1[CH][RT][NH];
  uint32_t b0[CH][NT][2], b1[CH][NT][2];
  if (nch > 0) load_chunk(0, a0, b0);
  if (XSM) {
	const int cpr = sps * 2;
	for (int i = tid; i < MTOK * cpr; i += NW * 32) {
	  const int t = i / cpr, c = i % cpr;
	  uint4 v = make_uint4(0u, 0u, 0u, 0u);
	  if (t < M) v = *reinterpret_cast<const uint4*>(x + (size_t)t * KT + s0 * 16 + c * 8);
	  *reinterpret_cast<uint4*>(xs_raw + t * XP + c * 16) = v;
	}
	__syncthreads();
  }

  if (S > 1) {
	unsigned int* cnt = ctr;
	if (tid == 0) {
	  unsigned int g;
	  asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(g) : "l"(cnt + 1) : "memory");
	  gen0 = g;
	}
	const unsigned G = gridDim.x * gridDim.y;
	const int bid = blockIdx.x + gridDim.x * blockIdx.y;
	const size_t total = (size_t)M * N;
	const size_t per = (total + G - 1) / G;
	const size_t z0 = (size_t)bid * per, z1 = z0 + per < total ? z0 + per : total;
	for (size_t i = z0 + tid; i < z1; i += NW * 32) reinterpret_cast<float*>(out)[i] = 0.f;
	__syncthreads();
	if (tid == 0) {
	  __threadfence();
	  if (atomicAdd(cnt, 1u) == G - 1) {
		cnt[0] = 0;
		__threadfence();
		atomicAdd(cnt + 1, 1u);
	  }
	}
  }

  for (int c = 0; c < nch; c += 2) {
	if (c + 1 < nch) load_chunk(c + 1, a1, b1);
	if (XSM) smem_b(c, b0);
#pragma unroll
	for (int i = 0; i < CH; ++i)
#pragma unroll
	  for (int r = 0; r < RT; ++r)
#pragma unroll
		for (int t = 0; t < NT; ++t)
#pragma unroll
		  for (int h = 0; h < NH; ++h) mma16816_d(acc[r][t], a0[i][r][h], b0[i][t][0], b0[i][t][1]);
	if (c + 1 >= nch) break;
	if (c + 2 < nch) load_chunk(c + 2, a0, b0);
	if (XSM) smem_b(c + 1, b1);
#pragma unroll
	for (int i = 0; i < CH; ++i)
#pragma unroll
	  for (int r = 0; r < RT; ++r)
#pragma unroll
		for (int t = 0; t < NT; ++t)
#pragma unroll
		  for (int h = 0; h < NH; ++h) mma16816_d(acc[r][t], a1[i][r][h], b1[i][t][0], b1[i][t][1]);
  }

#pragma unroll
  for (int r = 0; r < RT; ++r)
#pragma unroll
	for (int t = 0; t < NT; ++t) {
	  const int row = r * 16 + (l >> 2), tok = t * 8 + (l & 3) * 2;
	  red[warp][row][tok] = acc[r][t][0];
	  red[warp][row][tok + 1] = acc[r][t][1];
	  red[warp][row + 8][tok] = acc[r][t][2];
	  red[warp][row + 8][tok + 1] = acc[r][t][3];
	}
  __syncthreads();
  if (S > 1 && tid == 0) {
	unsigned int g;
	do {
	  asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(g) : "l"(ctr + 1) : "memory");
	} while (g == gen0);
  }
  if (S > 1) __syncthreads();
  const int row0 = g0 * 16;
  for (int i = tid; i < RT * 16 * MTOK; i += NW * 32) {
	const int row = i % (RT * 16), tok = i / (RT * 16);
	if (tok >= M) continue;
	float v = 0.f;
#pragma unroll
	for (int w = 0; w < NW; ++w) v += red[w][row][tok];
	const size_t o = (size_t)tok * N + row0 + row;
	if (S > 1) {
	  asm volatile("red.relaxed.gpu.global.add.f32 [%0], %1;" :: "l"(reinterpret_cast<float*>(out) + o), "f"(v) : "memory");
	} else if (HILO) {
	  reinterpret_cast<float*>(out)[o] = v;
	} else {
	  reinterpret_cast<__nv_bfloat16*>(out)[o] = __float2bfloat16_rn(v);
	}
  }
}

template <bool HILO, int MTOK, int RT, int NW, int CH, int KT, bool XSM>
static int dmma_launch_t(const void* wf, const void* x, void* out, int M, int N, int K, int S, unsigned int* ctr,
						 int query, cudaStream_t st) {
  auto kern = dmma_k<HILO, MTOK, RT, NW, CH, KT, XSM>;
  constexpr int STEPS = KT / 16;
  const int smem = XSM ? MTOK * ((STEPS / (S > 0 ? S : 1)) * 32 + 16) : 0;
  if (XSM) {
	static int set = 0;
	if (smem > set) {
	  if (cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) != cudaSuccess) {
		cudaGetLastError();
		return -1;
	  }
	  set = smem;
	}
  }
  if (M > MTOK || K != KT || N % (16 * RT) != 0 || S < 1 || STEPS % S != 0 || (STEPS / S) % (NW * CH) != 0) return -3;
  if (S > 1 && !HILO) return -4;
  dim3 grid(N / (16 * RT), S);
  if (S > 1) {
	int per_sm = 0, dev = 0, nsm = 0;
	cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kern, NW * 32, smem);
	cudaGetDevice(&dev);
	cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
	if ((long long)grid.x * grid.y > (long long)per_sm * nsm) return query ? 0 : -8;
	if (!query && ctr == nullptr) return -7;
  }
  if (query) return 1;
  kern<<<grid, NW * 32, smem, st>>>((const uint4*)wf, (const __nv_bfloat16*)x, out, M, N, S, ctr);
  cudaError_t e = cudaGetLastError();
  return e == cudaSuccess ? 0 : 1000 + (int)e;
}

int dmma_run(int cfg_id, const void* wf, const void* x, void* out, int M, int N, int K, int S, unsigned int* ctr,
			 int query, cudaStream_t st) {
  switch (cfg_id) {
	case 0: return dmma_launch_t<true, 8, 1, 16, 2, 8192, false>(wf, x, out, M, N, K, S, ctr, query, st);
	default: return -100;
  }
}

DEVI uint64_t gtimer_s2() { uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
DEVI void stmatrix_x4_trans_s2(uint32_t addr, uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"
			   :: "r"(addr), "r"(a), "r"(b), "r"(c), "r"(d) : "memory");
}
DEVI uint32_t pack_bf16_s2(float lo, float hi) {
  __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&v);
}

template <int MT, int DW, int DX, int R>
__global__ void __launch_bounds__(256, 1)
mcs_gemm(const __grid_constant__ CUtensorMap tmX, const uint8_t* __restrict__ wsw, __nv_bfloat16* __restrict__ out,
		 float4* __restrict__ ws, unsigned int* __restrict__ ctr, int M, int N, int KC, int S, int E,
		 unsigned long long* dbg) {
  dbg = nullptr;
  constexpr int X_BYTES = MT * 128;
  constexpr int WRING = DW * 8192;
  constexpr int OP = 64 * 2 + 16;
  constexpr int OUT_BYTES = MT * OP;
  constexpr int RING = WRING + DX * X_BYTES;
  constexpr int MAIN_BYTES = RING > OUT_BYTES ? RING : OUT_BYTES;
  constexpr int NJ = MT / 8;
  constexpr int NC = 128;
  constexpr int NJP = (NJ * NC * 16 <= X_BYTES) ? NJ : ((NJ / 2) * NC * 16 <= X_BYTES ? NJ / 2 : NJ / 4);
  constexpr int NPC = NJ / NJP;
  constexpr int PIECE = NJP * NC * 16;
  static_assert(PIECE <= X_BYTES, "piece larger than an x slot");

  extern __shared__ uint8_t smem_raw[];
  const uint32_t base = (smem_u32(smem_raw) + 1023) & ~1023u;
  const uint32_t xbase = base + WRING;
  const uint32_t fullW = base + MAIN_BYTES;
  const uint32_t emptyW = fullW + DW * 8;
  const uint32_t fullX = emptyW + DW * 8;
  const uint32_t emptyX = fullX + DX * 8;

  const int tid = threadIdx.x;
  const int wg = tid / 128;
  const int kz = (S - 1) - (int)blockIdx.z;
  const int tile0 = blockIdx.x;
  const int row0 = tile0 * 64;
  const int tok0 = blockIdx.y * MT;
  const int tl = blockIdx.x + gridDim.x * blockIdx.y;
  const int nk0 = S > 1 ? KC / S + E : KC;
  const int it0 = kz == 0 ? 0 : nk0 + ((kz - 1) * (KC - nk0)) / (S - 1);
  const int nk = kz == 0 ? nk0 : nk0 + (kz * (KC - nk0)) / (S - 1) - it0;
  const int npieces = kz == 0 ? (S - 1) * NPC : 0;
  const int xrows = M < MT ? M : MT;
  const int rank = R > 1 ? (int)(blockIdx.x % R) : 0;

  if (tid == 0) {
	prefetch_tmap(&tmX);
	for (int s = 0; s < DW; ++s) {
	  mbar_init(fullW + 8 * s, 1);
	  mbar_init(emptyW + 8 * s, 1);
	}
	for (int s = 0; s < DX; ++s) {
	  mbar_init(fullX + 8 * s, 1);
	  mbar_init(emptyX + 8 * s, R);
	}
	asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (R > 1) {
	cluster_arrive_relaxed();
	cluster_wait();
  }
  const int bid = blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z);
  if (dbg && tid == 0) dbg[bid * 8] = gtimer_s2();

  if (wg == 0) {
	if (tid == 0) {
	  uint64_t pw;
	  if (gridDim.y > 1) asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pw));
	  else pw = policy_evict_first();
	  for (int it = 0; it < nk; ++it) {
		const int s = it % DW;
		if (it >= DW) mbar_wait(emptyW + 8 * s, ((it / DW) - 1) & 1);
		mbar_expect_tx(fullW + 8 * s, 8192);
		bulk_load(base + s * 8192, wsw + ((size_t)tile0 * KC + it0 + it) * 8192, 8192, fullW + 8 * s, pw);
	  }
	} else if (tid == 32) {
	  unsigned int target = 0;
	  if (npieces) target = (atomicAdd(ctr + tl, 1u) / S + 1) * S;
	  const uint64_t px = policy_evict_last();
	  const uint64_t pf = policy_evict_first();
	  const int pr = xrows / R;
	  const uint16_t mask = (uint16_t)((1u << R) - 1u);
	  for (int it = 0; it < nk + npieces; ++it) {
		const int s = it % DX;
		if (it >= DX) mbar_wait(emptyX + 8 * s, ((it / DX) - 1) & 1);
		const uint32_t fb = fullX + 8 * s;
		const uint32_t sx = xbase + s * X_BYTES;
		if (it < nk) {
		  const int kc = it0 + it;
		  mbar_expect_tx(fb, xrows * 128);
		  if (R > 1) tma_load_3d_mc(sx + rank * pr * 128, &tmX, fb, 0, tok0 + rank * pr, kc, mask, px);
		  else tma_load_3d(sx, &tmX, fb, 0, tok0, kc, px);
		} else {
		  if (it == nk) {
			if (dbg) dbg[bid * 8 + 6] = gtimer_s2();
			unsigned int v;
			do {
			  asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(ctr + tl) : "memory");
			} while ((int)(v - target) < 0);
			asm volatile("fence.proxy.async.global;" ::: "memory");
			if (dbg) dbg[bid * 8 + 4] = gtimer_s2();
		  }
		  const int pi = it - nk, p = 1 + pi / NPC, jp = pi % NPC;
		  mbar_expect_tx(fb, PIECE);
		  bulk_load(sx, ws + ((size_t)(tl * S + p) * NJ + jp * NJP) * NC, PIECE, fb, pf);
		}
	  }
	}
  } else {
	const int ct = tid - 128;
	float acc[MT / 2];
#pragma unroll
	for (int i = 0; i < MT / 2; ++i) acc[i] = 0.f;
	int prev_w = -1, prev_x = -1;
	for (int it = 0; it < nk; ++it) {
	  const int sw = it % DW, sx = it % DX;
	  mbar_wait(fullW + 8 * sw, (it / DW) & 1);
	  mbar_wait(fullX + 8 * sx, (it / DX) & 1);
	  wgmma_fence();
#pragma unroll
	  for (int kk = 0; kk < 4; ++kk)
		wgmma_bf16<MT>(acc, make_desc(base + sw * 8192 + kk * 32), make_desc(xbase + sx * X_BYTES + kk * 32));
	  wgmma_commit();
	  wgmma_wait<1>();
	  if (prev_w >= 0 && ct == 0) {
		mbar_arrive(emptyW + 8 * prev_w);
		if (R > 1) {
#pragma unroll
		  for (int q = 0; q < R; ++q) mbar_arrive_cluster(mapa(emptyX + 8 * prev_x, q));
		} else {
		  mbar_arrive(emptyX + 8 * prev_x);
		}
	  }
	  prev_w = sw; prev_x = sx;
	}
	wgmma_wait<0>();
	fence_regs(acc);
	if (prev_w >= 0 && ct == 0) {
	  mbar_arrive(emptyW + 8 * prev_w);
	  if (R > 1) {
#pragma unroll
		for (int q = 0; q < R; ++q) mbar_arrive_cluster(mapa(emptyX + 8 * prev_x, q));
	  } else {
		mbar_arrive(emptyX + 8 * prev_x);
	  }
	}
	if (dbg && ct == 0) dbg[bid * 8 + 1] = gtimer_s2();

	if (kz > 0) {
	  float4* mine = ws + (size_t)(tl * S + kz) * NJ * NC + ct;
#pragma unroll
	  for (int j = 0; j < NJ; ++j) mine[j * NC] = make_float4(acc[4 * j], acc[4 * j + 1], acc[4 * j + 2], acc[4 * j + 3]);
	  named_bar(1, NC);
	  if (ct == 0) {
		__threadfence();
		atomicAdd(ctr + tl, 1u);
		if (dbg) dbg[bid * 8 + 5] = gtimer_s2();
	  }
	} else {
	  for (int it = nk; it < nk + npieces; ++it) {
		const int s = it % DX;
		mbar_wait(fullX + 8 * s, (it / DX) & 1);
		const float4* src = reinterpret_cast<const float4*>(smem_raw + (xbase + s * X_BYTES - smem_u32(smem_raw))) + ct;
		const int jp = (it - nk) % NPC;
#pragma unroll
		for (int q = 0; q < NPC; ++q)
		  if (q == jp) {
#pragma unroll
			for (int jj = 0; jj < NJP; ++jj) {
			  const float4 u = src[jj * NC];
			  const int j = q * NJP + jj;
			  acc[4 * j] += u.x; acc[4 * j + 1] += u.y; acc[4 * j + 2] += u.z; acc[4 * j + 3] += u.w;
			}
		  }
		if (ct == 0) {
		  if (R > 1) {
#pragma unroll
			for (int q = 0; q < R; ++q) mbar_arrive_cluster(mapa(emptyX + 8 * s, q));
		  } else {
			mbar_arrive(emptyX + 8 * s);
		  }
		}
	  }
	  if (dbg && ct == 0) dbg[bid * 8 + 2] = gtimer_s2();
	  const int w = ct / 32, l = tid & 31;
	  named_bar(1, NC);
	  {
		const int q = l >> 3, i8 = l & 7;
#pragma unroll
		for (int j = 0; j < NJ; j += 2) {
		  const uint32_t addr = base + (8 * (j + (q >> 1)) + i8) * OP + (w * 16 + 8 * (q & 1)) * 2;
		  stmatrix_x4_trans_s2(addr, pack_bf16_s2(acc[4 * j], acc[4 * j + 1]), pack_bf16_s2(acc[4 * j + 2], acc[4 * j + 3]),
							   pack_bf16_s2(acc[4 * j + 4], acc[4 * j + 5]), pack_bf16_s2(acc[4 * j + 6], acc[4 * j + 7]));
		}
	  }
	  named_bar(1, NC);
	  const int nt = min(MT, M - tok0);
	  const uint8_t* tile = smem_raw + (base - smem_u32(smem_raw));
#pragma unroll 8
	  for (int i = ct; i < MT * 8; i += NC) {
		const int t = i / 8, c16 = i % 8;
		if (t < nt) {
		  const uint4 v = *reinterpret_cast<const uint4*>(tile + t * OP + c16 * 16);
		  *reinterpret_cast<uint4*>(out + (size_t)(tok0 + t) * N + row0 + c16 * 8) = v;
		}
	  }
	  if (dbg && ct == 0) dbg[bid * 8 + 3] = gtimer_s2();
	}
  }
  if (R > 1) {
	__syncwarp();
	cluster_arrive();
	cluster_wait();
  }
}

static PFN_cuTensorMapEncodeTiled_v12000 mcs_get_encode() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
	cudaDriverEntryPointQueryResult q;
	void* p = nullptr;
	cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q);
	fn = (PFN_cuTensorMapEncodeTiled_v12000)p;
  }
  return fn;
}

template <int MT, int DW, int DX, int R>
static int mcs_launch_t(const void* wsw, const void* x, void* out, void* ws, size_t ws_bytes, unsigned int* ctr, int M,
						int N, int K, int S, int E, int query, cudaStream_t st, unsigned long long* dbg) {
  constexpr int RING = DW * 8192 + DX * MT * 128;
  constexpr int OUT_BYTES = MT * (64 * 2 + 16);
  constexpr int MAIN_BYTES = RING > OUT_BYTES ? RING : OUT_BYTES;
  constexpr int SMEM = 1024 + MAIN_BYTES + (DW + DX) * 16;
  auto kern = mcs_gemm<MT, DW, DX, R>;
  static bool init = false;
  if (!init) {
	if (SMEM > 227 * 1024 || cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM) != cudaSuccess) {
	  cudaGetLastError();
	  return -1;
	}
	if (R > 1) cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
	init = true;
  }
  const int KC = K / 64;
  if (N % (64 * R) != 0 || K % 64 != 0 || S < 1 || S > 8) return -3;
  if (S > 1 && (E < 0 || KC / S + E >= KC || (KC - KC / S - E) / (S - 1) < 1)) return -4;
  const int xrows = M < MT ? M : MT;
  if (R > 1 && xrows % (8 * R) != 0) return -5;
  dim3 grid(N / 64, (M + MT - 1) / MT, S);
  cudaLaunchConfig_t cfg = {};
  cudaLaunchAttribute attr[1];
  cfg.gridDim = grid;
  cfg.blockDim = dim3(256);
  cfg.dynamicSmemBytes = SMEM;
  cfg.stream = st;
  if (R > 1) {
	attr[0].id = cudaLaunchAttributeClusterDimension;
	attr[0].val.clusterDim.x = R;
	attr[0].val.clusterDim.y = 1;
	attr[0].val.clusterDim.z = 1;
	cfg.attrs = attr;
	cfg.numAttrs = 1;
  }
  if (S > 1) {
	const long long G = (long long)grid.x * grid.y * grid.z;
	if (G * MT * 64 * 4 > (long long)ws_bytes && !query) return -7;
	if (R > 1) {
	  int ncl = 0;
	  if (cudaOccupancyMaxActiveClusters(&ncl, (void*)kern, &cfg) != cudaSuccess) { cudaGetLastError(); return query ? 0 : -9; }
	  if ((long long)ncl * R < G) return query ? 0 : -8;
	} else {
	  int per_sm = 0, dev = 0, nsm = 0;
	  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kern, 256, SMEM);
	  cudaGetDevice(&dev);
	  cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
	  if (G > (long long)per_sm * nsm) return query ? 0 : -8;
	}
  }
  if (query) return 1;
  CUtensorMap tm;
  cuuint64_t gd[3] = {64, (cuuint64_t)M, (cuuint64_t)KC};
  cuuint64_t gs[2] = {(cuuint64_t)K * 2, 128};
  cuuint32_t bx[3] = {64, (cuuint32_t)(xrows / R), 1}, es[3] = {1, 1, 1};
  CUresult cr = mcs_get_encode()(&tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, const_cast<void*>(x), gd, gs, bx, es,
								 CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
								 CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (cr != CUDA_SUCCESS) return 2000 + (int)cr;
  cudaError_t e = cudaLaunchKernelEx(&cfg, kern, tm, (const uint8_t*)wsw, (__nv_bfloat16*)out, (float4*)ws, ctr, M, N,
									 KC, S, E, dbg);
  return e == cudaSuccess ? 0 : 1000 + (int)e;
}

int mcs_run(int cfg_id, const void* wsw, const void* x, void* out, void* ws, size_t ws_bytes, unsigned int* ctr, int M,
			int N, int K, int S, int E, int query, cudaStream_t st, unsigned long long* dbg) {
  switch (cfg_id) {
	case 0: return mcs_launch_t<128, 8, 8, 1>(wsw, x, out, ws, ws_bytes, ctr, M, N, K, S, E, query, st, dbg);
	case 1: return mcs_launch_t<192, 8, 6, 1>(wsw, x, out, ws, ws_bytes, ctr, M, N, K, S, E, query, st, dbg);
	default: return -100;
  }
}
"""

CPP_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
int sk_make_map(void* tm_out, const void* ptr, int rank, const long long* dims, const long long* strides,
				const long long* box);
int sk_make_xmap(void* tm_out, const void* x, int M, int K, int rows, int cps);
torch::Tensor make_xmap(torch::Tensor x, int64_t rows, int64_t cps) {
  auto t = torch::empty({128}, torch::dtype(torch::kUInt8));
  int r = sk_make_xmap(t.data_ptr(), x.data_ptr(), (int)x.size(0), (int)x.size(1), (int)rows, (int)cps);
  TORCH_CHECK(r == 0, "x map failed: ", r);
  return t;
}
int sk_run(int cfg_id, const void* wmap, const void* wsw, const void* x, void* out, int M, int N, int K, int R,
		   int S, unsigned long long* ctr, float* wsf, unsigned long long* dbg, int query, int diag, cudaStream_t st);

torch::Tensor make_wmap(torch::Tensor w, std::vector<int64_t> dims, std::vector<int64_t> strides,
						std::vector<int64_t> box) {
  auto t = torch::empty({128}, torch::dtype(torch::kUInt8));
  std::vector<long long> d(dims.begin(), dims.end()), s(strides.begin(), strides.end()), b(box.begin(), box.end());
  int r = sk_make_map(t.data_ptr(), w.data_ptr(), (int)dims.size(), d.data(), s.data(), b.data());
  TORCH_CHECK(r == 0, "cuTensorMapEncodeTiled failed: ", r);
  return t;
}

void run(int64_t cfg_id, torch::Tensor wmap, torch::Tensor wsw, torch::Tensor x, torch::Tensor out, int64_t M,
		 int64_t N, int64_t K, int64_t R, int64_t S, std::optional<torch::Tensor> ctr, std::optional<torch::Tensor> dbg,
		 int64_t diag, std::optional<torch::Tensor> ws) {
  unsigned long long* d = dbg.has_value() ? (unsigned long long*)dbg->data_ptr() : nullptr;
  unsigned long long* c = ctr.has_value() ? (unsigned long long*)ctr->data_ptr() : nullptr;
  float* w = ws.has_value() ? (float*)ws->data_ptr() : nullptr;
  int r = sk_run((int)cfg_id, wmap.data_ptr(), wsw.data_ptr(), x.data_ptr(), out.data_ptr(), (int)M, (int)N, (int)K,
				 (int)R, (int)S, c, w, d, 0, (int)diag, at::cuda::getCurrentCUDAStream());
  TORCH_CHECK(r == 0, "skinny gemm launch failed: ", r);
}
int64_t max_clusters(int64_t cfg_id, torch::Tensor wmap, torch::Tensor x, torch::Tensor out, int64_t M, int64_t N,
					 int64_t K, int64_t R, int64_t S) {
  return sk_run((int)cfg_id, wmap.data_ptr(), nullptr, x.data_ptr(), out.data_ptr(), (int)M, (int)N, (int)K, (int)R,
				(int)S, nullptr, nullptr, nullptr, 1, 0, at::cuda::getCurrentCUDAStream());
}

int mms_run(int cfg_id, const void* wsw, const void* x, void* out, int M, int N, int K, cudaStream_t st,
			unsigned long long* dbg);
void mrun(int64_t cfg_id, torch::Tensor wsw, torch::Tensor x, torch::Tensor out, int64_t M, int64_t N, int64_t K,
		  std::optional<torch::Tensor> dbg) {
  int r = mms_run((int)cfg_id, wsw.data_ptr(), x.data_ptr(), out.data_ptr(), (int)M, (int)N, (int)K,
				  at::cuda::getCurrentCUDAStream(), dbg.has_value() ? (unsigned long long*)dbg->data_ptr() : nullptr);
  TORCH_CHECK(r == 0, "mms gemm launch failed: ", r);
}

int norm_run(int cfg_id, const void* wsw, const void* x, void* out, int M, int N, int K, int query, cudaStream_t st,
			 int flags);
int64_t nrun(int64_t cfg_id, torch::Tensor wsw, torch::Tensor x, torch::Tensor out, int64_t M, int64_t N, int64_t K,
			 int64_t query, int64_t flags) {
  int r = norm_run((int)cfg_id, wsw.data_ptr(), x.data_ptr(), out.data_ptr(), (int)M, (int)N, (int)K, (int)query,
				   at::cuda::getCurrentCUDAStream(), (int)flags);
  TORCH_CHECK(query || r == 0, "norm gemm launch failed: ", r);
  return r;
}
int big_run(int cfg_id, const void* wsw, const void* x, void* out, void* ws, size_t ws_bytes, unsigned int* ctr, int M,
			int N, int K, int S, int E, int query, cudaStream_t st, unsigned long long* dbg);
int64_t brun(int64_t cfg_id, torch::Tensor wsw, torch::Tensor x, torch::Tensor out, torch::Tensor ws, torch::Tensor ctr,
			 int64_t M, int64_t N, int64_t K, int64_t S, int64_t E, int64_t query, std::optional<torch::Tensor> dbg) {
  unsigned long long* d = dbg.has_value() ? (unsigned long long*)dbg->data_ptr() : nullptr;
  int r = big_run((int)cfg_id, wsw.data_ptr(), x.data_ptr(), out.data_ptr(), ws.data_ptr(), (size_t)ws.numel() * ws.element_size(),
				  (unsigned int*)ctr.data_ptr(), (int)M, (int)N, (int)K, (int)S, (int)E, (int)query,
				  at::cuda::getCurrentCUDAStream(), d);
  TORCH_CHECK(query || r == 0, "big gemm launch failed: ", r);
  return r;
}


int gemv_run(int cfg_id, const void* w, const void* x, void* out, int M, int N, int K, cudaStream_t st);
void grun(int64_t cfg_id, torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t M, int64_t N, int64_t K) {
  int r = gemv_run((int)cfg_id, w.data_ptr(), x.data_ptr(), out.data_ptr(), (int)M, (int)N, (int)K,
				   at::cuda::getCurrentCUDAStream());
  TORCH_CHECK(r == 0, "gemv launch failed: ", r);
}

int dmma_run(int cfg_id, const void* wf, const void* x, void* out, int M, int N, int K, int S, unsigned int* ctr,
			 int query, cudaStream_t st);
int64_t drun(int64_t cfg_id, torch::Tensor wf, torch::Tensor x, torch::Tensor out, int64_t M, int64_t N, int64_t K,
			 int64_t S, std::optional<torch::Tensor> ctr, int64_t query) {
  int r = dmma_run((int)cfg_id, wf.data_ptr(), x.data_ptr(), out.data_ptr(), (int)M, (int)N, (int)K, (int)S,
				   ctr.has_value() ? (unsigned int*)ctr->data_ptr() : nullptr, (int)query, at::cuda::getCurrentCUDAStream());
  TORCH_CHECK(query || r == 0, "dmma launch failed: ", r);
  return r;
}

int mcs_run(int cfg_id, const void* wsw, const void* x, void* out, void* ws, size_t ws_bytes, unsigned int* ctr, int M,
			int N, int K, int S, int E, int query, cudaStream_t st, unsigned long long* dbg);
int64_t mcsrun(int64_t cfg_id, torch::Tensor wsw, torch::Tensor x, torch::Tensor out, torch::Tensor ws, torch::Tensor ctr,
			   int64_t M, int64_t N, int64_t K, int64_t S, int64_t E, int64_t query, std::optional<torch::Tensor> dbg) {
  unsigned long long* d = dbg.has_value() ? (unsigned long long*)dbg->data_ptr() : nullptr;
  int r = mcs_run((int)cfg_id, wsw.data_ptr(), x.data_ptr(), out.data_ptr(), ws.data_ptr(),
				  (size_t)ws.numel() * ws.element_size(), (unsigned int*)ctr.data_ptr(), (int)M, (int)N, (int)K, (int)S,
				  (int)E, (int)query, at::cuda::getCurrentCUDAStream(), d);
  TORCH_CHECK(query || r == 0, "mcs gemm launch failed: ", r);
  return r;
}
"""

CUTLASS_CU = r"""
#include <cuda_runtime.h>
#include "cutlass/cutlass.h"
#include "cute/tensor.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/util/packed_stride.hpp"
#include "cutlass/kernel_hardware_info.h"

using namespace cute;

template <int TM, int TN, int CM, int CN, bool COOP, bool STREAMK, bool SWAP, int TK = 64>
struct Cfg {
  using EA = cutlass::bfloat16_t;
  using LA = cutlass::layout::RowMajor;
  using LB = cutlass::layout::ColumnMajor;
  using LC = std::conditional_t<SWAP, cutlass::layout::ColumnMajor, cutlass::layout::RowMajor>;
  using Tile = Shape<Int<TM>, Int<TN>, Int<TK>>;
  using Cluster = Shape<Int<CM>, Int<CN>, _1>;
  using KSched = std::conditional_t<COOP, cutlass::gemm::KernelTmaWarpSpecializedCooperative,
									cutlass::gemm::KernelTmaWarpSpecializedPingpong>;
  using ESched = std::conditional_t<COOP, cutlass::epilogue::TmaWarpSpecializedCooperative,
									cutlass::epilogue::TmaWarpSpecialized>;
  using Epi = typename cutlass::epilogue::collective::CollectiveBuilder<
	  cutlass::arch::Sm90, cutlass::arch::OpClassTensorOp, Tile, Cluster,
	  cutlass::epilogue::collective::EpilogueTileAuto, float, float,
	  EA, LC, 8, EA, LC, 8, ESched>::CollectiveOp;
  using Main = typename cutlass::gemm::collective::CollectiveBuilder<
	  cutlass::arch::Sm90, cutlass::arch::OpClassTensorOp, EA, LA, 8, EA, LB, 8, float, Tile, Cluster,
	  cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(sizeof(typename Epi::SharedStorage))>,
	  KSched>::CollectiveOp;
  using Sched = std::conditional_t<STREAMK, cutlass::gemm::StreamKScheduler, cutlass::gemm::PersistentScheduler>;
  using Kernel = cutlass::gemm::kernel::GemmUniversal<Shape<int, int, int, int>, Main, Epi, Sched>;
  using Gemm = cutlass::gemm::device::GemmUniversalAdapter<Kernel>;
};

static int sm_count() {
  static int n = 0;
  if (!n) { int d; cudaGetDevice(&d); cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, d); }
  return n;
}

template <class C>
static int run_t(const void* x, const void* w, void* out, int M, int N, int K, void* ws, size_t ws_bytes, int query,
				 cudaStream_t st, bool swap) {
  using Gemm = typename C::Gemm;
  using K_ = typename C::Kernel;
  int PM = swap ? N : M, PN = swap ? M : N;
  const void* A = swap ? w : x;
  const void* B = swap ? x : w;
  auto sA = cutlass::make_cute_packed_stride(typename K_::StrideA{}, cute::make_shape(PM, K, 1));
  auto sB = cutlass::make_cute_packed_stride(typename K_::StrideB{}, cute::make_shape(PN, K, 1));
  auto sC = cutlass::make_cute_packed_stride(typename K_::StrideC{}, cute::make_shape(PM, PN, 1));
  auto sD = cutlass::make_cute_packed_stride(typename K_::StrideD{}, cute::make_shape(PM, PN, 1));
  cutlass::KernelHardwareInfo hw;
  hw.device_id = 0;
  hw.sm_count = sm_count();
  typename Gemm::Arguments args{cutlass::gemm::GemmUniversalMode::kGemm, {PM, PN, K, 1},
								{(const cutlass::bfloat16_t*)A, sA, (const cutlass::bfloat16_t*)B, sB},
								{{1.f, 0.f}, (const cutlass::bfloat16_t*)out, sC, (cutlass::bfloat16_t*)out, sD}, hw};
  Gemm gemm;
  if (query) return (int)Gemm::get_workspace_size(args);
  if (gemm.can_implement(args) != cutlass::Status::kSuccess) return -2;
  if (Gemm::get_workspace_size(args) > ws_bytes) return -3;
  if (gemm.initialize(args, ws, st) != cutlass::Status::kSuccess) return -4;
  if (gemm.run(st) != cutlass::Status::kSuccess) return -5;
  return 0;
}

int cl_run(int id, const void* x, const void* w, void* out, int M, int N, int K, void* ws, size_t ws_bytes, int query,
		   cudaStream_t st) {
  switch (id) {
	case 0: return run_t<Cfg<64, 128, 1, 1, false, false, false, 64>>(x, w, out, M, N, K, ws, ws_bytes, query, st, false);
	default: return -100;
  }
}
"""

CUTLASS_CPP = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
int cl_run(int id, const void* x, const void* w, void* out, int M, int N, int K, void* ws, size_t ws_bytes, int query,
		   cudaStream_t st);
int64_t crun(int64_t id, torch::Tensor x, torch::Tensor w, torch::Tensor out, torch::Tensor ws, int64_t query) {
  int r = cl_run((int)id, x.data_ptr(), w.data_ptr(), out.data_ptr(), (int)x.size(0), (int)w.size(0), (int)x.size(1),
				 ws.data_ptr(), (size_t)ws.numel(), (int)query, at::cuda::getCurrentCUDAStream());
  TORCH_CHECK(query || r == 0, "cutlass gemm failed: ", r);
  return r;
}
"""

CONFIGS = {
    (8, 1, 1, 4, 4, False, False, True, False, 0, True, True, False): 0,
    (8, 2, 1, 4, 4, False, False, True, True, 0, False, True, False): 1,
    (8, 1, 1, 4, 4, False, False, True, False, 0, False, True, False): 2,
    (8, 1, 1, 1, 4, True, True, True, False, 0, False, True, True): 3,
    (16, 1, 1, 4, 4, False, False, True, False, 0, True, True, False): 4,
    (16, 2, 1, 4, 4, False, False, True, True, 0, False, True, False): 5,
    (16, 1, 1, 4, 4, False, False, True, False, 0, False, True, False): 6,
    (16, 1, 1, 1, 4, True, True, True, False, 0, False, True, True): 7,
    (32, 1, 1, 4, 4, False, False, True, False, 0, True, True, False): 8,
    (32, 1, 1, 4, 4, False, False, True, False, 0, False, True, False): 9,
    (32, 1, 1, 1, 8, True, True, True, False, 0, False, True, True): 10,
    (32, 1, 1, 1, 4, True, True, True, False, 0, False, True, True): 11,
    (64, 2, 1, 1, 6, True, True, True, True, 0, False, True, True): 12,
    (128, 2, 1, 1, 6, True, True, True, True, 0, False, True, True): 13,
    (128, 2, 1, 1, 4, True, True, True, True, 0, False, True, True): 14,
}
MCONFIGS = {
    (8, 32, 8, 3, 8): 0,
    (8, 64, 2, 6, 8): 1,
    (8, 16, 16, 3, 8): 2,
}
BCONFIGS = {
    (64, 1, 12): 0,
    (96, 1, 10): 1,
    (128, 1, 8): 2,
    (192, 1, 6): 3,
    (256, 1, 5): 4,
}
GCONFIGS = {
    (True, 1, 1, 16, 0, 8192): 0,
    (False, 1, 4, 16, 0, 4096): 1,
}
DCONFIGS = {
    (True, 8, 1, 16, 2, 8192): 0,
}
UCONFIGS = {
    (64, 128, 1, 1, False, False, False, 64): 0,
}
SCONFIGS = {
    (128, 8, 8, 1): 0,
    (192, 8, 6, 1): 1,
}
_P_PLAN = {
    ('qkv_gate', 1): [('mms', (8, 32, 8, 3, 8)), ('swap', (8, 1, 1, 4, 4, False, False, True, False, 0, True, True, False), 1, 3), ('swap', (8, 1, 1, 4, 4, False, False, True, False, 0, True, True, False), 1, 2)],
    ('o', 1): [('mms', (8, 64, 2, 6, 8))],
    ('pooler', 1): [('mms', (8, 32, 8, 3, 8))],
    ('router', 1): [('gemv', (True, 1, 1, 16, 0, 8192))],
    ('unpooler', 1): [('gemv', (False, 1, 4, 16, 0, 4096))],
    ('qkv_gate', 8): [('mms', (8, 32, 8, 3, 8)), ('swap', (8, 1, 1, 4, 4, False, False, True, False, 0, True, True, False), 1, 3), ('swap', (8, 1, 1, 4, 4, False, False, True, False, 0, True, True, False), 1, 2)],
    ('pooler', 8): [('swap', (8, 2, 1, 4, 4, False, False, True, True, 0, False, True, False), 1, 1), ('swap', (8, 1, 1, 4, 4, False, False, True, False, 0, False, True, False), 1, 1)],
    ('router', 8): [('dmma', (True, 8, 1, 16, 2, 8192), 8), ('swap', (8, 1, 1, 1, 4, True, True, True, False, 0, False, True, True), 1, 64), ('swap', (8, 1, 1, 1, 4, True, True, True, False, 0, False, True, True), 1, 32), ('swap', (8, 1, 1, 1, 4, True, True, True, False, 0, False, True, True), 1, 16)],
    ('unpooler', 8): [('mms', (8, 16, 16, 3, 8)), ('swap', (8, 1, 1, 4, 4, False, False, True, False, 0, True, True, False), 1, 4)],
    ('qkv_gate', 16): [('swap', (16, 1, 1, 4, 4, False, False, True, False, 0, True, True, False), 1, 3), ('swap', (16, 1, 1, 4, 4, False, False, True, False, 0, True, True, False), 1, 2)],
    ('pooler', 16): [('swap', (16, 2, 1, 4, 4, False, False, True, True, 0, False, True, False), 1, 1), ('swap', (16, 1, 1, 4, 4, False, False, True, False, 0, False, True, False), 1, 1)],
    ('router', 16): [('swap', (16, 1, 1, 1, 4, True, True, True, False, 0, False, True, True), 1, 64), ('swap', (16, 1, 1, 1, 4, True, True, True, False, 0, False, True, True), 1, 32), ('swap', (16, 1, 1, 1, 4, True, True, True, False, 0, False, True, True), 1, 16)],
    ('unpooler', 16): [('swap', (16, 1, 1, 4, 4, False, False, True, False, 0, False, True, False), 1, 1)],
    ('qkv_gate', 32): [('swap', (32, 1, 1, 4, 4, False, False, True, False, 0, True, True, False), 1, 3), ('swap', (32, 1, 1, 4, 4, False, False, True, False, 0, True, True, False), 1, 2)],
    ('pooler', 32): [('swap', (32, 1, 1, 4, 4, False, False, True, False, 0, True, True, False), 1, 2), ('swap', (32, 1, 1, 4, 4, False, False, True, False, 0, False, True, False), 1, 1)],
    ('router', 32): [('swap', (32, 1, 1, 1, 8, True, True, True, False, 0, False, True, True), 1, 32), ('swap', (32, 1, 1, 1, 4, True, True, True, False, 0, False, True, True), 1, 32), ('swap', (32, 1, 1, 1, 4, True, True, True, False, 0, False, True, True), 1, 16)],
    ('unpooler', 32): [('swap', (32, 1, 1, 4, 4, False, False, True, False, 0, False, True, False), 1, 1)],
    ('router', 64): [('swap', (64, 2, 1, 1, 6, True, True, True, True, 0, False, True, True), 1, 16), ('swap', (64, 2, 1, 1, 6, True, True, True, True, 0, False, True, True), 1, 8)],
    ('router', 128): [('swap', (64, 2, 1, 1, 6, True, True, True, True, 0, False, True, True), 1, 16), ('swap', (64, 2, 1, 1, 6, True, True, True, True, 0, False, True, True), 1, 8)],
    ('router', 256): [('swap', (128, 2, 1, 1, 6, True, True, True, True, 0, False, True, True), 1, 16), ('swap', (128, 2, 1, 1, 4, True, True, True, True, 0, False, True, True), 1, 16), ('swap', (64, 2, 1, 1, 6, True, True, True, True, 0, False, True, True), 1, 8)],
    ('router', 96): [('swap', (64, 2, 1, 1, 6, True, True, True, True, 0, False, True, True), 1, 16), ('swap', (64, 2, 1, 1, 6, True, True, True, True, 0, False, True, True), 1, 8)],
    ('router', 192): [('swap', (128, 2, 1, 1, 6, True, True, True, True, 0, False, True, True), 1, 16), ('swap', (128, 2, 1, 1, 4, True, True, True, True, 0, False, True, True), 1, 16), ('swap', (64, 2, 1, 1, 6, True, True, True, True, 0, False, True, True), 1, 8)],
    ('qkv_gate', 64): [('big', (64, 1, 12), 3, 4)],
    ('pooler', 64): [('big', (64, 1, 12), 2, 4)],
    ('qkv_gate', 96): [('big', (96, 1, 10), 3, 4)],
    ('qkv_gate', 128): [('mcs', (128, 8, 8, 1), 3, 4), ('big', (128, 1, 8), 3, 4)],
    ('qkv_gate', 192): [('mcs', (192, 8, 6, 1), 3, 4), ('big', (192, 1, 6), 3, 4)],
    ('pooler', 128): [('big', (128, 1, 8), 2, 2)],
    ('pooler', 192): [('big', (192, 1, 6), 2, 2)],
    ('pooler', 224): [('big', (256, 1, 5), 2, 2)],
    ('pooler', 256): [('cutlass', (64, 128, 1, 1, False, False, False, 64)), ('big', (256, 1, 5), 2, 2)],
    ('router', 224): [('swap', (128, 2, 1, 1, 6, True, True, True, True, 0, False, True, True), 1, 16), ('swap', (128, 2, 1, 1, 4, True, True, True, True, 0, False, True, True), 1, 16), ('swap', (64, 2, 1, 1, 6, True, True, True, True, 0, False, True, True), 1, 8)],
}
BUCKETS = (1, 8, 16, 32, 64, 96, 128, 192, 224, 256)

_mod = None
_cut = None


NKK_CU = r"""
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <string.h>
#include <stdio.h>

#define DEVI __device__ __forceinline__

DEVI uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

DEVI void mbar_init(uint32_t bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count));
}
DEVI void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
DEVI void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory");
}
DEVI void mbar_arrive_cluster(uint32_t bar_cluster_addr) {
  asm volatile("mbarrier.arrive.shared::cluster.b64 _, [%0];" :: "r"(bar_cluster_addr) : "memory");
}
DEVI void st_async_v2(uint32_t addr, float a, float b, uint32_t bar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];"
			   :: "r"(addr), "f"(a), "f"(b), "r"(bar) : "memory");
}
DEVI void bulk_s2c(uint32_t dst_cluster, uint32_t src_cta, uint32_t bytes, uint32_t bar_cluster) {
  asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
			   :: "r"(dst_cluster), "r"(src_cta), "r"(bytes), "r"(bar_cluster) : "memory");
}
DEVI void bulk_load(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
			   :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
DEVI void mbar_wait(uint32_t bar, uint32_t phase) {
  asm volatile("{\n.reg .pred P1;\nLAB_WAIT:\n"
			   "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
			   "@P1 bra DONE;\nbra LAB_WAIT;\nDONE:\n}\n" :: "r"(bar), "r"(phase) : "memory");
}
DEVI void mbar_wait_cluster(uint32_t bar, uint32_t phase) {
  asm volatile("{\n.reg .pred P1;\nLAB_WAIT:\n"
			   "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P1, [%0], %1;\n"
			   "@P1 bra DONE;\nbra LAB_WAIT;\nDONE:\n}\n" :: "r"(bar), "r"(phase) : "memory");
}

DEVI uint64_t policy_evict_first() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
  return p;
}
DEVI uint64_t policy_evict_last() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p));
  return p;
}
DEVI void prefetch_tmap(const CUtensorMap* tm) {
  asm volatile("prefetch.tensormap [%0];" :: "l"(tm) : "memory");
}

DEVI void tma_load_2d(uint32_t dst, const CUtensorMap* tm, uint32_t bar, int c0, int c1, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
			   " [%0], [%1, {%3, %4}], [%2], %5;"
			   :: "r"(dst), "l"(tm), "r"(bar), "r"(c0), "r"(c1), "l"(pol) : "memory");
}
DEVI void tma_load_2d_mc(uint32_t dst, const CUtensorMap* tm, uint32_t bar, int c0, int c1, uint16_t mask,
						 uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster"
			   ".L2::cache_hint [%0], [%1, {%3, %4}], [%2], %5, %6;"
			   :: "r"(dst), "l"(tm), "r"(bar), "r"(c0), "r"(c1), "h"(mask), "l"(pol) : "memory");
}
DEVI void tma_load_3d(uint32_t dst, const CUtensorMap* tm, uint32_t bar, int c0, int c1, int c2, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
			   " [%0], [%1, {%3, %4, %5}], [%2], %6;"
			   :: "r"(dst), "l"(tm), "r"(bar), "r"(c0), "r"(c1), "r"(c2), "l"(pol) : "memory");
}
DEVI void tma_load_3d_mc(uint32_t dst, const CUtensorMap* tm, uint32_t bar, int c0, int c1, int c2, uint16_t mask,
						 uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster"
			   ".L2::cache_hint [%0], [%1, {%3, %4, %5}], [%2], %6, %7;"
			   :: "r"(dst), "l"(tm), "r"(bar), "r"(c0), "r"(c1), "r"(c2), "h"(mask), "l"(pol) : "memory");
}
DEVI void tma_load_4d(uint32_t dst, const CUtensorMap* tm, uint32_t bar, int c0, int c1, int c2, int c3,
					  uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
			   " [%0], [%1, {%3, %4, %5, %6}], [%2], %7;"
			   :: "r"(dst), "l"(tm), "r"(bar), "r"(c0), "r"(c1), "r"(c2), "r"(c3), "l"(pol) : "memory");
}

DEVI uint64_t make_desc(uint32_t addr) {
  uint64_t d = 0;
  d |= (uint64_t)((addr & 0x3FFFF) >> 4);
  d |= (uint64_t)1 << 16;
  d |= (uint64_t)(1024 >> 4) << 32;
  d |= (uint64_t)1 << 62;
  return d;
}

DEVI void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DEVI void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> DEVI void wgmma_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
template <int N> DEVI void fence_regs(float (&d)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(d[i]) :: "memory");
}

template <int N> DEVI void wgmma_bf16(float (&d)[N / 2], uint64_t da, uint64_t db);

DEVI void cluster_arrive() { asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory"); }
DEVI void cluster_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory"); }
DEVI void cluster_sync() { cluster_arrive(); cluster_wait(); }
DEVI void cluster_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
DEVI uint32_t mapa(uint32_t addr, uint32_t rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(addr), "r"(rank));
  return r;
}
DEVI uint32_t cluster_rank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
}
DEVI float4 ld_dsmem_v4(uint32_t addr) {
  float4 v;
  asm volatile("ld.shared::cluster.v4.f32 {%0, %1, %2, %3}, [%4];"
			   : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(addr) : "memory");
  return v;
}
DEVI void named_bar(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }

template <> __device__ __forceinline__ void wgmma_bf16<128>(float (&d)[64], uint64_t da, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\n"
	"wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "
	"{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, p, 1, 1, 0, 0;\n}\n"
	: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
	: "l"(da), "l"(db), "r"(1));
}

DEVI uint32_t nkk_pack_bf16(float lo, float hi) {
  __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&v);
}

template <int NM> struct NkkMaps { CUtensorMap m[NM]; };

template <int CW, int BNT, int STAGES, int KS, int REL0, int NM>
__global__ void __launch_bounds__((CW * KS + 1) * 128, 1)
nkk_gemm(const __grid_constant__ NkkMaps<NM> maps, const uint8_t* __restrict__ wsw, __nv_bfloat16* __restrict__ out,
		 int M, int N, int KC, int flags) {
  constexpr int TM = CW * 64;
  constexpr int BN = BNT * 64;
  constexpr int NCW = CW * KS;
  constexpr int W_BYTES = BNT * 8192;
  constexpr int X_BYTES = TM * 128;
  constexpr int STAGE_BYTES = W_BYTES + X_BYTES;
  constexpr int OP = BN * 2 + 16;
  constexpr int OUT_BYTES = TM * OP;
  constexpr int RED_BYTES = (KS - 1) * CW * 128 * (BN / 2) * 4;
  constexpr int RED_OFF = (OUT_BYTES + 1023) / 1024 * 1024;
  constexpr int NEED = RED_OFF + RED_BYTES;
  constexpr int MAIN_BYTES = STAGES * STAGE_BYTES > NEED ? STAGES * STAGE_BYTES : NEED;
  extern __shared__ uint8_t smem_raw[];
  const uint32_t base = (smem_u32(smem_raw) + 1023) & ~1023u;
  const uint32_t bar_full = base + MAIN_BYTES;
  const uint32_t bar_empty = bar_full + STAGES * 8;
  const int tid = threadIdx.x, wg = tid / 128;
  const int byt = blockIdx.x, bxw = blockIdx.y;
  const int ntt = gridDim.x;
  const int tile0 = bxw * BNT;
  const int row0 = tile0 * 64;
  const bool last = byt == ntt - 1;
  const int tok0 = byt * TM;
  const int xrows = NM == 1 ? TM : (last ? M - tok0 : TM);
  const CUtensorMap* tx = (NM == 1 || !last) ? &maps.m[0] : &maps.m[NM - 1];
  const int xtok = (NM == 1 || !last) ? tok0 : 0;
  if (tid == 0) {
	prefetch_tmap(tx);
	for (int s = 0; s < STAGES; ++s) {
	  mbar_init(bar_full + 8 * s, 1);
	  mbar_init(bar_empty + 8 * s, CW);
	}
	asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (wg == 0) {
	if (tid == 0) {
	  uint64_t pw;
	  if (flags & 2) pw = last ? policy_evict_first() : policy_evict_last();
	  else if (flags & 1) pw = policy_evict_last();
	  else if (ntt > 1) asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pw));
	  else pw = policy_evict_first();
	  uint64_t px;
	  if (flags & 4) asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(px));
	  else px = policy_evict_last();
	  const uint32_t txb = W_BYTES + xrows * 128;
	  const uint8_t* wp = wsw + (size_t)tile0 * KC * 8192;
	  const int pre = KC < STAGES ? KC : STAGES;
	  for (int it = 0; it < pre; ++it) {
		const uint32_t fb = bar_full + 8 * it;
		const uint32_t sw = base + it * STAGE_BYTES;
		mbar_expect_tx(fb, txb);
		if constexpr (REL0 & 2) {
		  bulk_load(sw, wp + (size_t)it * W_BYTES, W_BYTES, fb, pw);
		} else {
#pragma unroll
		  for (int t = 0; t < BNT; ++t)
			bulk_load(sw + t * 8192, wp + ((size_t)t * KC + it) * 8192, 8192, fb, pw);
		}
	  }
	  asm volatile("griddepcontrol.wait;" ::: "memory");
	  asm volatile("fence.proxy.async.global;" ::: "memory");
	  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
	  for (int it = 0; it < pre; ++it) tma_load_3d(base + it * STAGE_BYTES + W_BYTES, tx, bar_full + 8 * it, 0, xtok, it, px);
	  for (int it = pre; it < KC; ++it) {
		const int s = it % STAGES;
		if (it >= STAGES) mbar_wait(bar_empty + 8 * s, ((it / STAGES) - 1) & 1);
		const uint32_t fb = bar_full + 8 * s;
		const uint32_t sw = base + s * STAGE_BYTES;
		mbar_expect_tx(fb, txb);
		if constexpr (REL0 & 2) {
		  bulk_load(sw, wp + (size_t)it * W_BYTES, W_BYTES, fb, pw);
		} else {
#pragma unroll
		  for (int t = 0; t < BNT; ++t)
			bulk_load(sw + t * 8192, wp + ((size_t)t * KC + it) * 8192, 8192, fb, pw);
		}
		tma_load_3d(sw + W_BYTES, tx, fb, 0, xtok, it, px);
	  }
	}
	return;
  }
  const int c = wg - 1;
  const int tg = c % CW, kp = c / CW;
  float acc[BN / 2];
#pragma unroll
  for (int i = 0; i < BN / 2; ++i) acc[i] = 0.f;
  int prev_s = -1;
  for (int it = kp; it < KC; it += KS) {
	const int s = it % STAGES;
	mbar_wait(bar_full + 8 * s, (it / STAGES) & 1);
	const uint32_t sw = base + s * STAGE_BYTES;
	wgmma_fence();
#pragma unroll
	for (int kk = 0; kk < 4; ++kk)
	  wgmma_bf16<BN>(acc, make_desc(sw + W_BYTES + tg * 64 * 128 + kk * 32), make_desc(sw + kk * 32));
	wgmma_commit();
	if constexpr (KS > 1 || (REL0 & 1)) {
	  wgmma_wait<0>();
	  if ((tid & 127) == 0) mbar_arrive(bar_empty + 8 * s);
	} else {
	  wgmma_wait<1>();
	  if (prev_s >= 0 && (tid & 127) == 0) mbar_arrive(bar_empty + 8 * prev_s);
	  prev_s = s;
	}
  }
  wgmma_wait<0>();
  fence_regs(acc);
  const int t128 = tid & 127;
  asm volatile("bar.sync 1, %0;" :: "r"(NCW * 128) : "memory");
  if constexpr (KS > 1) {
	float4* red = reinterpret_cast<float4*>(smem_raw + (base + RED_OFF - smem_u32(smem_raw)));
	if (kp > 0) {
	  float4* mine = red + (size_t)((kp - 1) * CW + tg) * (BN / 8) * 128 + t128;
#pragma unroll
	  for (int j = 0; j < BN / 8; ++j)
		mine[j * 128] = make_float4(acc[4 * j], acc[4 * j + 1], acc[4 * j + 2], acc[4 * j + 3]);
	  asm volatile("bar.arrive 2, %0;" :: "r"(NCW * 128) : "memory");
	  return;
	}
	asm volatile("bar.sync 2, %0;" :: "r"(NCW * 128) : "memory");
#pragma unroll
	for (int q = 1; q < KS; ++q) {
	  const float4* src = red + (size_t)((q - 1) * CW + tg) * (BN / 8) * 128 + t128;
#pragma unroll
	  for (int j = 0; j < BN / 8; ++j) {
		const float4 u = src[j * 128];
		acc[4 * j] += u.x; acc[4 * j + 1] += u.y; acc[4 * j + 2] += u.z; acc[4 * j + 3] += u.w;
	  }
	}
  }
  const int w = t128 / 32, l = tid & 31;
  const uint32_t tb = base + tg * 64 * OP;
  {
	const int q = l >> 3, i8 = l & 7;
#pragma unroll
	for (int j = 0; j < BN / 8; j += 2) {
	  const uint32_t addr = tb + (w * 16 + 8 * (q & 1) + i8) * OP + (8 * (j + (q >> 1))) * 2;
	  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};"
				   :: "r"(addr), "r"(nkk_pack_bf16(acc[4 * j], acc[4 * j + 1])), "r"(nkk_pack_bf16(acc[4 * j + 2], acc[4 * j + 3])),
					  "r"(nkk_pack_bf16(acc[4 * j + 4], acc[4 * j + 5])), "r"(nkk_pack_bf16(acc[4 * j + 6], acc[4 * j + 7]))
				   : "memory");
	}
  }
  asm volatile("bar.sync %0, 128;" :: "r"(3 + tg) : "memory");
  const int nt = min(64, xrows - tg * 64);
  const uint8_t* tile = smem_raw + (tb - smem_u32(smem_raw));
  constexpr int CPR = BN / 8;
#pragma unroll 4
  for (int i = t128; i < 64 * CPR; i += 128) {
	const int t = i / CPR, c16 = i % CPR;
	if (t < nt) {
	  const uint4 v = *reinterpret_cast<const uint4*>(tile + t * OP + c16 * 16);
	  *reinterpret_cast<uint4*>(out + (size_t)(tok0 + tg * 64 + t) * N + row0 + c16 * 8) = v;
	}
  }
}

static PFN_cuTensorMapEncodeTiled_v12000 nkk_get_encode() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
	cudaDriverEntryPointQueryResult q;
	void* p = nullptr;
	cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q);
	fn = (PFN_cuTensorMapEncodeTiled_v12000)p;
  }
  return fn;
}

template <int CW, int BNT, int STAGES, int KS, int REL0, int NM>
static int nkk_launch_nm(const void* wsw, const void* x, void* out, int M, int N, int K, int query, cudaStream_t st,
						int flags) {
  constexpr int TM = CW * 64;
  constexpr int BN = BNT * 64;
  constexpr int STAGE_BYTES = BNT * 8192 + TM * 128;
  constexpr int OUT_BYTES = TM * (BN * 2 + 16);
  constexpr int RED_BYTES = (KS - 1) * CW * 128 * (BN / 2) * 4;
  constexpr int NEED = (OUT_BYTES + 1023) / 1024 * 1024 + RED_BYTES;
  constexpr int MAIN_BYTES = STAGES * STAGE_BYTES > NEED ? STAGES * STAGE_BYTES : NEED;
  constexpr int SMEM = 1024 + MAIN_BYTES + STAGES * 16;
  auto kern = nkk_gemm<CW, BNT, STAGES, KS, REL0, NM>;
  static bool init = false;
  if (!init) {
	if (SMEM > 227 * 1024 || cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM) != cudaSuccess) {
	  cudaGetLastError();
	  return -1;
	}
	init = true;
  }
  const int KC = K / 64;
  if (N % BN != 0 || K % 64 != 0 || M < 1) return -3;
  const int ntt = (M + TM - 1) / TM;
  dim3 grid(ntt, N / BN, 1);
  if (query) return 1;
  cuuint64_t gs[2] = {(cuuint64_t)K * 2, 128};
  cuuint32_t es[3] = {1, 1, 1};
  const int full = M / TM, rem = M - (ntt - 1) * TM;
  NkkMaps<NM> maps;
  {
	cuuint64_t gd[3] = {64, (cuuint64_t)(full > 0 ? full * TM : M), (cuuint64_t)KC};
	cuuint32_t bx[3] = {64, (cuuint32_t)(full > 0 ? TM : M), 1};
	CUresult cr = nkk_get_encode()(&maps.m[0], CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, const_cast<void*>(x), gd, gs, bx, es,
								   CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
								   CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
	if (cr != CUDA_SUCCESS) return 2000 + (int)cr;
  }
  if (NM > 1) {
	const __nv_bfloat16* xl = (const __nv_bfloat16*)x + (size_t)(ntt - 1) * TM * K;
	cuuint64_t gd[3] = {64, (cuuint64_t)rem, (cuuint64_t)KC};
	cuuint32_t bx[3] = {64, (cuuint32_t)rem, 1};
	CUresult cr = nkk_get_encode()(&maps.m[NM - 1], CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, const_cast<__nv_bfloat16*>(xl), gd, gs,
								   bx, es, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
								   CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
	if (cr != CUDA_SUCCESS) return 3000 + (int)cr;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid;
  cfg.blockDim = dim3((CW * KS + 1) * 128);
  cfg.dynamicSmemBytes = SMEM;
  cfg.stream = st;
  {
	static cudaLaunchAttribute pat[4];
	unsigned na = 0;
	for (unsigned i = 0; i < cfg.numAttrs; ++i) pat[na++] = cfg.attrs[i];
	pat[na].id = cudaLaunchAttributeProgrammaticStreamSerialization;
	pat[na].val.programmaticStreamSerializationAllowed = 1;
	cfg.attrs = pat;
	cfg.numAttrs = na + 1;
  }
  cudaError_t e = cudaLaunchKernelEx(&cfg, kern, maps, (const uint8_t*)wsw, (__nv_bfloat16*)out, M, N, KC, flags);
  return e == cudaSuccess ? 0 : 1000 + (int)e;
}

template <int CW, int BNT, int STAGES, int KS, int REL0>
static int nkk_launch_t(const void* wsw, const void* x, void* out, int M, int N, int K, int query, cudaStream_t st,
						int flags) {
  if (M % (CW * 64) == 0) return nkk_launch_nm<CW, BNT, STAGES, KS, REL0, 1>(wsw, x, out, M, N, K, query, st, flags);
  return nkk_launch_nm<CW, BNT, STAGES, KS, REL0, 2>(wsw, x, out, M, N, K, query, st, flags);
}

int nkk_run(int cfg_id, const void* wsw, const void* x, void* out, int M, int N, int K, int query, cudaStream_t st,
			int flags) {
  switch (cfg_id) {
	case 0: return nkk_launch_t<1, 2, 8, 1, 0>(wsw, x, out, M, N, K, query, st, flags);
	case 1: return nkk_launch_t<1, 2, 8, 1, 2>(wsw, x, out, M, N, K, query, st, flags);
	default: return -100;
  }
}
"""

NKK_CPP = r"""#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

int nkk_run(int cfg_id, const void* wsw, const void* x, void* out, int M, int N, int K, int query, cudaStream_t st,
			int flags);
int64_t nkkrun(int64_t cfg_id, torch::Tensor wsw, torch::Tensor x, torch::Tensor out, int64_t M, int64_t N, int64_t K,
			   int64_t query, int64_t flags) {
  int r = nkk_run((int)cfg_id, wsw.data_ptr(), x.data_ptr(), out.data_ptr(), (int)M, (int)N, (int)K, (int)query,
				  at::cuda::getCurrentCUDAStream(), (int)flags);
  TORCH_CHECK(query || r == 0, "nkk gemm launch failed: ", r);
  return r;
}
"""
NKK_PLAN = {'unpooler': (0, (1, 2, 8, 1, 0), 2), 'o': (1, (1, 2, 8, 1, 2), 2)}
NKK_LO = 32
_nkk = None


def _build_nkk():
    global _nkk
    if _nkk is None:
        _nkk = load_inline(name="wf_unpo_nkk_a812ddf80d_pdl", cpp_sources=NKK_CPP, cuda_sources=NKK_CU, functions=["nkkrun"],
                           extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-std=c++20",
                                              "--expt-relaxed-constexpr"])
    return _nkk
_DIAG = 0


def _build():
    global _mod
    if _mod is None:
        _mod = load_inline(name="muse_proj_e1ca07df2a_pdlcow", cpp_sources=CPP_SRC, cuda_sources=CUDA_SRC,
                           functions=["make_wmap", "make_xmap", "run", "max_clusters", "mrun", "brun", "grun", "drun", "mcsrun"],
                           extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-std=c++20",
                                              "--expt-relaxed-constexpr"])
    return _mod


def _build_cutlass():
    global _cut
    if _cut is None and UCONFIGS:
        import importlib.util
        import os
        spec = importlib.util.find_spec("flashinfer")
        root = os.path.join(os.path.dirname(spec.origin), "data", "cutlass")
        _cut = load_inline(name="muse_cutlass_bbb7716246", cpp_sources=CUTLASS_CPP, cuda_sources=CUTLASS_CU,
                           functions=["crun"], extra_include_paths=[root + "/include", root + "/tools/util/include"],
                           extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-std=c++20",
                                              "--expt-relaxed-constexpr", "-DNDEBUG"])
    return _cut


FLAT_CU = r"""
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <string.h>
#include <stdio.h>

#define DEVI __device__ __forceinline__

DEVI uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

DEVI void mbar_init(uint32_t bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count));
}
DEVI void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
DEVI void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory");
}
DEVI void mbar_arrive_cluster(uint32_t bar_cluster_addr) {
  asm volatile("mbarrier.arrive.shared::cluster.b64 _, [%0];" :: "r"(bar_cluster_addr) : "memory");
}
DEVI void st_async_v2(uint32_t addr, float a, float b, uint32_t bar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];"
			   :: "r"(addr), "f"(a), "f"(b), "r"(bar) : "memory");
}
DEVI void bulk_s2c(uint32_t dst_cluster, uint32_t src_cta, uint32_t bytes, uint32_t bar_cluster) {
  asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
			   :: "r"(dst_cluster), "r"(src_cta), "r"(bytes), "r"(bar_cluster) : "memory");
}
DEVI void bulk_load(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
			   :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
DEVI void mbar_wait(uint32_t bar, uint32_t phase) {
  asm volatile("{\n.reg .pred P1;\nLAB_WAIT:\n"
			   "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
			   "@P1 bra DONE;\nbra LAB_WAIT;\nDONE:\n}\n" :: "r"(bar), "r"(phase) : "memory");
}
DEVI void mbar_wait_cluster(uint32_t bar, uint32_t phase) {
  asm volatile("{\n.reg .pred P1;\nLAB_WAIT:\n"
			   "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P1, [%0], %1;\n"
			   "@P1 bra DONE;\nbra LAB_WAIT;\nDONE:\n}\n" :: "r"(bar), "r"(phase) : "memory");
}

DEVI uint64_t policy_evict_first() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
  return p;
}
DEVI uint64_t policy_evict_last() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p));
  return p;
}
DEVI void prefetch_tmap(const CUtensorMap* tm) {
  asm volatile("prefetch.tensormap [%0];" :: "l"(tm) : "memory");
}

DEVI void tma_load_2d(uint32_t dst, const CUtensorMap* tm, uint32_t bar, int c0, int c1, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
			   " [%0], [%1, {%3, %4}], [%2], %5;"
			   :: "r"(dst), "l"(tm), "r"(bar), "r"(c0), "r"(c1), "l"(pol) : "memory");
}
DEVI void tma_load_2d_mc(uint32_t dst, const CUtensorMap* tm, uint32_t bar, int c0, int c1, uint16_t mask,
						 uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster"
			   ".L2::cache_hint [%0], [%1, {%3, %4}], [%2], %5, %6;"
			   :: "r"(dst), "l"(tm), "r"(bar), "r"(c0), "r"(c1), "h"(mask), "l"(pol) : "memory");
}
DEVI void tma_load_3d(uint32_t dst, const CUtensorMap* tm, uint32_t bar, int c0, int c1, int c2, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
			   " [%0], [%1, {%3, %4, %5}], [%2], %6;"
			   :: "r"(dst), "l"(tm), "r"(bar), "r"(c0), "r"(c1), "r"(c2), "l"(pol) : "memory");
}
DEVI void tma_load_3d_mc(uint32_t dst, const CUtensorMap* tm, uint32_t bar, int c0, int c1, int c2, uint16_t mask,
						 uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster"
			   ".L2::cache_hint [%0], [%1, {%3, %4, %5}], [%2], %6, %7;"
			   :: "r"(dst), "l"(tm), "r"(bar), "r"(c0), "r"(c1), "r"(c2), "h"(mask), "l"(pol) : "memory");
}
DEVI void tma_load_4d(uint32_t dst, const CUtensorMap* tm, uint32_t bar, int c0, int c1, int c2, int c3,
					  uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
			   " [%0], [%1, {%3, %4, %5, %6}], [%2], %7;"
			   :: "r"(dst), "l"(tm), "r"(bar), "r"(c0), "r"(c1), "r"(c2), "r"(c3), "l"(pol) : "memory");
}

DEVI uint64_t make_desc(uint32_t addr) {
  uint64_t d = 0;
  d |= (uint64_t)((addr & 0x3FFFF) >> 4);
  d |= (uint64_t)1 << 16;
  d |= (uint64_t)(1024 >> 4) << 32;
  d |= (uint64_t)1 << 62;
  return d;
}

DEVI void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DEVI void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> DEVI void wgmma_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
template <int N> DEVI void fence_regs(float (&d)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(d[i]) :: "memory");
}

template <int N> DEVI void wgmma_bf16(float (&d)[N / 2], uint64_t da, uint64_t db);

DEVI void cluster_arrive() { asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory"); }
DEVI void cluster_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory"); }
DEVI void cluster_sync() { cluster_arrive(); cluster_wait(); }
DEVI void cluster_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
DEVI uint32_t mapa(uint32_t addr, uint32_t rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(addr), "r"(rank));
  return r;
}
DEVI uint32_t cluster_rank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
}
DEVI float4 ld_dsmem_v4(uint32_t addr) {
  float4 v;
  asm volatile("ld.shared::cluster.v4.f32 {%0, %1, %2, %3}, [%4];"
			   : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(addr) : "memory");
  return v;
}
DEVI void named_bar(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }

template <> __device__ __forceinline__ void wgmma_bf16<8>(float (&d)[4], uint64_t da, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %6, 0;\n"
	"wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 "
	"{%0, %1, %2, %3}, %4, %5, p, 1, 1, 0, 0;\n}\n"
	: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
	: "l"(da), "l"(db), "r"(1));
}

template <> __device__ __forceinline__ void wgmma_bf16<16>(float (&d)[8], uint64_t da, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %10, 0;\n"
	"wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 "
	"{%0, %1, %2, %3, %4, %5, %6, %7}, %8, %9, p, 1, 1, 0, 0;\n}\n"
	: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
	: "l"(da), "l"(db), "r"(1));
}

template <> __device__ __forceinline__ void wgmma_bf16<32>(float (&d)[16], uint64_t da, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %18, 0;\n"
	"wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "
	"{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, %16, %17, p, 1, 1, 0, 0;\n}\n"
	: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
	: "l"(da), "l"(db), "r"(1));
}

#ifdef FL_CREATEPOLICY
#define FL_POLICY_W() policy_evict_first()
#else
#define FL_POLICY_W() 0x12F0000000000000ull
#endif
DEVI uint64_t fl_gtimer() { uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
DEVI float4 fl_ld_relaxed_v4(const float* p) {
  float4 v;
  asm volatile("ld.relaxed.gpu.global.v4.f32 {%0, %1, %2, %3}, [%4];"
			   : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p) : "memory");
  return v;
}
DEVI void fl_st_relaxed_v4(float* p, float4 v) {
  asm volatile("st.relaxed.gpu.global.v4.f32 [%0], {%1, %2, %3, %4};"
			   :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
}
DEVI bool fl_pending(const float4& v) {
  return (__float_as_uint(v.x) == 0xFFFFFFFFu) | (__float_as_uint(v.y) == 0xFFFFFFFFu) |
		 (__float_as_uint(v.z) == 0xFFFFFFFFu) | (__float_as_uint(v.w) == 0xFFFFFFFFu);
}

template <int MT, int CPS, int STAGES, int NACC, bool EARLY, int HB, bool POLLW, bool WAIT0>
__global__ void __launch_bounds__(256, 1)
flat_gemm(const uint8_t* __restrict__ wsw, const __nv_bfloat16* __restrict__ xg, __nv_bfloat16* __restrict__ out,
		  float* __restrict__ ws, int M, int N, int LKC, int S, int H, int Q, int R, unsigned long long* dbg) {
  dbg = nullptr;
  constexpr int W_BYTES = CPS * 8192;
  constexpr int X_BYTES = CPS * MT * 128;
  constexpr int STAGE_BYTES = W_BYTES + X_BYTES;
  constexpr int PITCH = 64 + 4;
  constexpr int RED_BYTES = MT * PITCH * 4;
  constexpr int PSUM_BYTES = 64 * MT * 4;
  constexpr int F4 = MT / 8;
  constexpr int XT = POLLW ? 64 : 128;
  constexpr int NPT = POLLW ? 64 : 128;
  constexpr int QP = 128 / NPT;
  extern __shared__ uint8_t smem_raw[];
  const uint32_t base = (smem_u32(smem_raw) + 1023) & ~1023u;
  uint8_t* base_ptr = smem_raw + (base - smem_u32(smem_raw));
  float* red = reinterpret_cast<float*>(base_ptr + STAGES * STAGE_BYTES);
  float4* psum = reinterpret_cast<float4*>(base_ptr + STAGES * STAGE_BYTES + RED_BYTES);
  constexpr int ZB_OFF = ((STAGES * STAGE_BYTES + RED_BYTES + PSUM_BYTES + 1023) / 1024) * 1024;
  const uint32_t zb = base + ZB_OFF;
  const uint32_t bar_full = base + ZB_OFF + MT * 128;
  const uint32_t bar_empty = bar_full + STAGES * 8;

  const int tid = threadIdx.x, wg = tid >> 7;
  const int KC = 1 << LKC;
  int c, u0, u1;
  if (S == 0) {
	c = blockIdx.x;
	u0 = c * Q + min(c, R);
	u1 = u0 + Q + (c < R ? 1 : 0);
  } else {
	const int t = blockIdx.x, kz = blockIdx.y;
	c = t * S + kz;
	u0 = (t << LKC) + (kz == 0 ? 0 : KC - (S - kz) * H);
	u1 = (t << LKC) + KC - (S - 1 - kz) * H;
  }
  if (dbg && tid == 0) dbg[c * 8 + 0] = fl_gtimer();
  const int K = KC * 64;

  if (tid == 0) {
	for (int s = 0; s < STAGES; ++s) {
	  mbar_init(bar_full + 8 * s, XT + 1);
	  mbar_init(bar_empty + 8 * s, 1);
	}
	asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
	if (EARLY) {
	  const uint64_t pw = FL_POLICY_W();
	  int u = u0;
	  for (int it = 0; it < STAGES && u < u1; ++it) {
		const int t = u >> LKC, kc = u & (KC - 1);
		const int n = min(min(CPS, KC - kc), u1 - u);
		const uint32_t fb = bar_full + 8 * it;
		mbar_expect_tx(fb, n * 8192);
		bulk_load(base + it * STAGE_BYTES, wsw + ((size_t)u << 13), n * 8192, fb, pw);
		u += n;
		(void)t;
	  }
	}
  }
  __syncthreads();
  if (dbg && tid == 0) dbg[c * 8 + 5] = fl_gtimer();

  if (wg == 0) {
	const uint64_t pw = FL_POLICY_W();
	int u = u0, kc = u0 & (KC - 1);
	int s = 0, ph = 0, it = 0;
	while (u < u1 && tid < XT) {
	  const int n = min(min(CPS, KC - kc), u1 - u);
	  if (it >= STAGES) mbar_wait(bar_empty + 8 * s, ph ^ 1);
	  const uint32_t fb = bar_full + 8 * s;
	  const uint32_t sw = base + s * STAGE_BYTES;
	  if (tid == 0 && !(EARLY && it < STAGES)) {
		if (dbg && it == 0) dbg[c * 8 + 3] = fl_gtimer();
		mbar_expect_tx(fb, n * 8192);
		bulk_load(sw, wsw + ((size_t)u << 13), n * 8192, fb, pw);
	  }
	  const uint32_t sxs = sw + W_BYTES;
	  for (int e = tid; e < n * MT * 8; e += XT) {
		const int j = e / (MT * 8), rem = e - j * (MT * 8), row = rem >> 3, c16 = rem & 7;
		const __nv_bfloat16* src = xg + (size_t)(row < M ? row : 0) * K + (kc + j) * 64 + c16 * 8;
		const uint32_t dst = sxs + j * MT * 128 + row * 128 + ((c16 ^ (row & 7)) << 4);
		asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(row < M ? 16 : 0) : "memory");
	  }
	  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(fb) : "memory");
	  u += n;
	  kc += n;
	  if (kc == KC) kc = 0;
	  ++it;
	  if (++s == STAGES) { s = 0; ph ^= 1; }
	}
	const int tl = (u1 - 1) >> LKC;
	int nh = 0;
	if ((tl << LKC) >= u0) {
	  if (S > 0) {
		nh = S - 1;
	  } else {
		const int ue = (tl << LKC) + KC - 1, b = R * (Q + 1);
		nh = (ue < b ? ue / (Q + 1) : R + (ue - b) / Q) - c;
	  }
	}
	if (nh > 0 && (!POLLW || tid >= 64)) {
	  const int pt = POLLW ? tid - 64 : tid;
	  float4 sum[QP][F4];
#pragma unroll
	  for (int q = 0; q < QP; ++q)
#pragma unroll
		for (int i = 0; i < F4; ++i) sum[q][i] = make_float4(0.f, 0.f, 0.f, 0.f);
	  const float4 sent = make_float4(__uint_as_float(0xFFFFFFFFu), __uint_as_float(0xFFFFFFFFu),
									  __uint_as_float(0xFFFFFFFFu), __uint_as_float(0xFFFFFFFFu));
	  for (int h0 = 1; h0 <= nh; h0 += HB) {
		float4 v[HB][QP][F4];
		uint32_t need = 0;
#pragma unroll
		for (int hb = 0; hb < HB; ++hb)
		  if (h0 + hb <= nh) need |= ((1u << (QP * F4)) - 1u) << (hb * QP * F4);
		bool first = true;
		while (need) {
		  if (POLLW && !first) __nanosleep(256);
		  first = false;
#pragma unroll
		  for (int hb = 0; hb < HB; ++hb)
#pragma unroll
			for (int q = 0; q < QP; ++q)
#pragma unroll
			  for (int i = 0; i < F4; ++i)
				if (need & (1u << ((hb * QP + q) * F4 + i)))
				  v[hb][q][i] = fl_ld_relaxed_v4(ws + (size_t)(c + h0 + hb) * (64 * MT) + (i * 128 + q * NPT + pt) * 4);
#pragma unroll
		  for (int hb = 0; hb < HB; ++hb)
#pragma unroll
			for (int q = 0; q < QP; ++q)
#pragma unroll
			  for (int i = 0; i < F4; ++i) {
				const uint32_t bit = 1u << ((hb * QP + q) * F4 + i);
				if ((need & bit) && !fl_pending(v[hb][q][i])) {
				  need &= ~bit;
				  sum[q][i].x += v[hb][q][i].x; sum[q][i].y += v[hb][q][i].y;
				  sum[q][i].z += v[hb][q][i].z; sum[q][i].w += v[hb][q][i].w;
				  fl_st_relaxed_v4(ws + (size_t)(c + h0 + hb) * (64 * MT) + (i * 128 + q * NPT + pt) * 4, sent);
				}
			  }
		}
	  }
#pragma unroll
	  for (int q = 0; q < QP; ++q)
#pragma unroll
		for (int i = 0; i < F4; ++i) psum[i * 128 + q * NPT + pt] = sum[q][i];
	  if (dbg && pt == 0) dbg[c * 8 + 4] = fl_gtimer();
	  named_bar(2, 128 + NPT);
	}
  } else {
	const int ct = tid - 128, w = ct >> 5, l = ct & 31;
	for (int i = ct; i < MT * 8; i += 128) *reinterpret_cast<uint4*>(base_ptr + ZB_OFF + i * 16) = make_uint4(0u, 0u, 0u, 0u);
	asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
	named_bar(1, 128);
	int nh_last = 0;
	{
	  const int tl = (u1 - 1) >> LKC;
	  if ((tl << LKC) >= u0) {
		if (S > 0) {
		  nh_last = S - 1;
		} else {
		  const int ue = (tl << LKC) + KC - 1, b = R * (Q + 1);
		  nh_last = (ue < b ? ue / (Q + 1) : R + (ue - b) / Q) - c;
		}
	  }
	}
	float acc[NACC][MT / 2];
	int u = u0;
	int s = 0, ph = 0, it = 0;
	while (u < u1) {
	  const int t = u >> LKC;
	  const int seg0 = u;
	  const int send = min(u1, (t + 1) << LKC);
#pragma unroll
	  for (int a = 0; a < NACC; ++a)
#pragma unroll
		for (int i = 0; i < MT / 2; ++i) acc[a][i] = 0.f;
	  int prev_s = -1;
	  while (u < send) {
		const int n = min(CPS, send - u);
		mbar_wait(bar_full + 8 * s, ph);
		if (dbg && ct == 0 && it == 0) dbg[c * 8 + 1] = fl_gtimer();
		const uint32_t sw = base + s * STAGE_BYTES;
		const uint32_t sx = sw + W_BYTES;
		wgmma_fence();
#pragma unroll
		for (int j = 0; j < CPS; ++j) {
#pragma unroll
		  for (int kk = 0; kk < 4; ++kk) {
			const uint64_t da = make_desc(sw + (j < n ? j : 0) * 8192 + kk * 32);
			const uint64_t db = make_desc((j < n ? sx + j * MT * 128 : zb) + kk * 32);
			wgmma_bf16<MT>(acc[(j * 4 + kk) % NACC], da, db);
		  }
		}
		wgmma_commit();
		if (WAIT0) {
		  wgmma_wait<0>();
		  if (ct == 0) mbar_arrive(bar_empty + 8 * s);
		} else {
		  wgmma_wait<1>();
		  if (prev_s >= 0 && ct == 0) mbar_arrive(bar_empty + 8 * prev_s);
		  prev_s = s;
		}
		u += n;
		++it;
		if (++s == STAGES) { s = 0; ph ^= 1; }
	  }
	  wgmma_wait<0>();
	  if (prev_s >= 0 && ct == 0) mbar_arrive(bar_empty + 8 * prev_s);
#pragma unroll
	  for (int a = 0; a < NACC; ++a) fence_regs(acc[a]);
#pragma unroll
	  for (int a = 1; a < NACC; ++a)
#pragma unroll
		for (int i = 0; i < MT / 2; ++i) acc[0][i] += acc[a][i];
	  if (dbg && ct == 0) dbg[c * 8 + 2] = fl_gtimer();
	  if ((seg0 & (KC - 1)) != 0) {
		float* slot = ws + (size_t)c * (64 * MT);
#pragma unroll
		for (int i = 0; i < F4; ++i)
		  fl_st_relaxed_v4(slot + (i * 128 + ct) * 4, make_float4(acc[0][4 * i], acc[0][4 * i + 1], acc[0][4 * i + 2], acc[0][4 * i + 3]));
	  } else {
		if (u == u1 && nh_last > 0) {
		  named_bar(2, 128 + NPT);
#pragma unroll
		  for (int i = 0; i < F4; ++i) {
			const float4 p = psum[i * 128 + ct];
			acc[0][4 * i] += p.x; acc[0][4 * i + 1] += p.y; acc[0][4 * i + 2] += p.z; acc[0][4 * i + 3] += p.w;
		  }
		}
		const int r = w * 16 + l / 4;
#pragma unroll
		for (int i = 0; i < MT / 8; ++i) {
		  const int tk = i * 8 + (l % 4) * 2;
		  red[tk * PITCH + r] = acc[0][4 * i + 0];
		  red[(tk + 1) * PITCH + r] = acc[0][4 * i + 1];
		  red[tk * PITCH + r + 8] = acc[0][4 * i + 2];
		  red[(tk + 1) * PITCH + r + 8] = acc[0][4 * i + 3];
		}
		named_bar(1, 128);
		const int mvalid = M < MT ? M : MT;
		for (int i = ct; i < mvalid * 16; i += 128) {
		  const int tt = i >> 4, r4 = (i & 15) * 4;
		  const float4 v = *reinterpret_cast<const float4*>(red + tt * PITCH + r4);
		  __nv_bfloat162 lo = __floats2bfloat162_rn(v.x, v.y), hi = __floats2bfloat162_rn(v.z, v.w);
		  uint2 pk;
		  pk.x = *reinterpret_cast<uint32_t*>(&lo);
		  pk.y = *reinterpret_cast<uint32_t*>(&hi);
		  *reinterpret_cast<uint2*>(out + (size_t)tt * N + t * 64 + r4) = pk;
		}
		named_bar(1, 128);
	  }
	}
	if (dbg && ct == 0) dbg[c * 8 + 6] = fl_gtimer();
  }
}

template <int MT, int CPS, int STAGES, int NACC, bool EARLY, int HB, bool POLLW, bool WAIT0>
static int flat_launch_t(const void* wsw, const void* x, void* out, float* ws, int M, int N, int K, int G, int S, int H,
						 unsigned long long* dbg, int query, cudaStream_t st) {
  constexpr int STAGE_BYTES = CPS * 8192 + CPS * MT * 128;
  constexpr int SMEM = 1024 + ((STAGES * STAGE_BYTES + MT * 68 * 4 + 64 * MT * 4 + 1023) / 1024) * 1024 + MT * 128 + STAGES * 16;
  auto kern = flat_gemm<MT, CPS, STAGES, NACC, EARLY, HB, POLLW, WAIT0>;
  static int per_sm = -1;
  if (per_sm < 0) {
	if (SMEM > 227 * 1024 || cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM) != cudaSuccess) {
	  cudaGetLastError();
	  return -1;
	}
	int dev = 0, nsm = 0, b = 0;
	cudaGetDevice(&dev);
	cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
	cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b, kern, 256, SMEM);
	per_sm = b * nsm;
  }
  if (M < 1 || M > MT || N % 64 != 0 || K % 64 != 0) return -3;
  const int KC = K / 64;
  int LKC = 0;
  while ((1 << LKC) < KC) ++LKC;
  if ((1 << LKC) != KC) return -2;
  const int NT = N / 64, U = NT * KC;
  int Q = 0, R = 0;
  dim3 grid;
  if (S > 0) {
	if (H < 1 || (S - 1) * H >= KC) return -4;
	G = NT * S;
	grid = dim3(NT, S);
  } else {
	if (G < 1 || G > U) return -5;
	Q = U / G;
	R = U % G;
	grid = dim3(G);
  }
  if ((long long)U * 2 >= (1ll << 31)) return -6;
  if (G > per_sm) return query ? 0 : -8;
  if (query) return G;
  kern<<<grid, 256, SMEM, st>>>((const uint8_t*)wsw, (const __nv_bfloat16*)x, (__nv_bfloat16*)out, ws, M, N, LKC, S, H,
								Q, R, dbg);
  cudaError_t e = cudaGetLastError();
  return e == cudaSuccess ? 0 : 1000 + (int)e;
}

__global__ void fl_stamp_k(unsigned long long* d) { if (threadIdx.x == 0) d[0] = fl_gtimer(); }
void fl_stamp(unsigned long long* d, cudaStream_t st) { fl_stamp_k<<<1, 32, 0, st>>>(d); }

int flat_run(int cfg_id, const void* wsw, const void* x, void* out, float* ws, int M, int N, int K, int G, int S, int H,
			 unsigned long long* dbg, int query, cudaStream_t st) {
  switch (cfg_id) {
	case 0: return flat_launch_t<8, 4, 6, 4, false, 4, false, false>(wsw, x, out, ws, M, N, K, G, S, H, dbg, query, st);
	case 1: return flat_launch_t<16, 3, 6, 4, false, 4, false, false>(wsw, x, out, ws, M, N, K, G, S, H, dbg, query, st);
	case 2: return flat_launch_t<16, 4, 5, 4, false, 4, false, false>(wsw, x, out, ws, M, N, K, G, S, H, dbg, query, st);
	case 3: return flat_launch_t<16, 4, 4, 4, false, 4, false, false>(wsw, x, out, ws, M, N, K, G, S, H, dbg, query, st);
	case 4: return flat_launch_t<32, 4, 4, 4, false, 4, false, false>(wsw, x, out, ws, M, N, K, G, S, H, dbg, query, st);
	case 5: return flat_launch_t<8, 2, 10, 4, false, 4, false, false>(wsw, x, out, ws, M, N, K, G, S, H, dbg, query, st);
	case 6: return flat_launch_t<16, 2, 10, 4, false, 4, false, false>(wsw, x, out, ws, M, N, K, G, S, H, dbg, query, st);
	case 7: return flat_launch_t<32, 2, 8, 4, false, 4, false, false>(wsw, x, out, ws, M, N, K, G, S, H, dbg, query, st);
	default: return -100;
  }
}
"""

FLAT_CPP = r"""#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

int flat_run(int cfg_id, const void* wsw, const void* x, void* out, float* ws, int M, int N, int K, int G, int S, int H,
			 unsigned long long* dbg, int query, cudaStream_t st);
int64_t frun(int64_t cfg_id, torch::Tensor wsw, torch::Tensor x, torch::Tensor out, torch::Tensor ws, int64_t M,
			 int64_t N, int64_t K, int64_t G, int64_t S, int64_t H, std::optional<torch::Tensor> dbg, int64_t query) {
  int r = flat_run((int)cfg_id, wsw.data_ptr(), x.data_ptr(), out.data_ptr(), (float*)ws.data_ptr(), (int)M, (int)N,
				   (int)K, (int)G, (int)S, (int)H, dbg.has_value() ? (unsigned long long*)dbg->data_ptr() : nullptr,
				   (int)query, at::cuda::getCurrentCUDAStream());
  TORCH_CHECK(query || r == 0, "flat gemm launch failed: ", r);
  return r;
}
void fl_stamp(unsigned long long* d, cudaStream_t st);
void stamp(torch::Tensor d) { fl_stamp((unsigned long long*)d.data_ptr(), at::cuda::getCurrentCUDAStream()); }
"""

FLAT_CONFIGS = {
    (8, 4, 6, 4, False, 4, False, False): 0,
    (16, 3, 6, 4, False, 4, False, False): 1,
    (16, 4, 5, 4, False, 4, False, False): 2,
    (16, 4, 4, 4, False, 4, False, False): 3,
    (32, 4, 4, 4, False, 4, False, False): 4,
    (8, 2, 10, 4, False, 4, False, False): 5,
    (16, 2, 10, 4, False, 4, False, False): 6,
    (32, 2, 8, 4, False, 4, False, False): 7,
}
FLAT_PLAN = {
    ('qkv_gate', 1): ((8, 4, 6, 4, False, 4, False, False), 2, 60),
    ('qkv_gate', 8): ((8, 4, 6, 4, False, 4, False, False), 2, 60),
    ('qkv_gate', 16): ((16, 3, 6, 4, False, 4, False, False), 2, 60),
    ('pooler', 16): ((16, 4, 5, 4, False, 4, False, False), 1, 1),
    ('unpooler', 16): ((16, 4, 4, 4, False, 4, False, False), 1, 1),
    ('unpooler', 32): ((32, 4, 4, 4, False, 4, False, False), 1, 1),
    ('o', 8): ((8, 2, 10, 4, False, 4, False, False), 1, 1),
    ('o', 16): ((16, 2, 10, 4, False, 4, False, False), 1, 1),
    ('o', 32): ((32, 2, 8, 4, False, 4, False, False), 1, 1),
}
_flat = None


def _build_flat():
    global _flat
    if _flat is None:
        _flat = load_inline(name="muse_flat_caf99d6813", cpp_sources=FLAT_CPP, cuda_sources=FLAT_CU,
                            functions=["frun"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a",
                                                                   "-std=c++20", "--expt-relaxed-constexpr"])
    return _flat


def _prepare_flat(weights, state):
    ""
    state["flat"] = {}
    try:
        _build_flat()
    except Exception:
        return
    state["flat_ws"] = torch.full((264 * 64 * 32,), -1, dtype=torch.int32, device="cuda").view(torch.float32)
    for (layer, b), (c, s, h) in FLAT_PLAN.items():
        k = weights[layer].shape[1]
        n = 1024 if (layer == "unpooler" and b <= 8) else weights[layer].shape[0]
        x = torch.empty((c[0], k), dtype=torch.bfloat16, device="cuda")
        o = torch.empty((c[0], n), dtype=torch.bfloat16, device="cuda")
        if _flat.frun(FLAT_CONFIGS[c], state["packed"][layer], x, o, state["flat_ws"], c[0], n, k, 0, s, h, None, 1) > 0:
            state["flat"][(layer, b)] = (FLAT_CONFIGS[c], c[0], s, h)


def _tile_major(w):
    n, k = w.shape
    return w.view(n // 64, 64, k // 64, 64).permute(0, 2, 1, 3).contiguous()


def _swizzle128(t):
    ""
    v = t.reshape(-1, 64, 8, 8)
    r = torch.arange(64, device=t.device).view(64, 1).expand(64, 8)
    j = torch.arange(8, device=t.device).view(1, 8).expand(64, 8)
    out = torch.empty_like(v)
    out[:, r, j ^ (r % 8)] = v[:, r, j]
    return out.reshape(t.shape).contiguous()


def _frag_pack(w):
    ""
    n, k = w.shape
    l = torch.arange(32, device=w.device)
    r0, kp = l // 4, (l % 4) * 2
    ri = torch.stack([r0, r0, r0 + 8, r0 + 8, r0, r0, r0 + 8, r0 + 8], 1)
    ki = torch.stack([kp, kp + 1, kp, kp + 1, kp + 8, kp + 9, kp + 8, kp + 9], 1)

    def frag(t):
        return t.view(n // 16, 16, k // 16, 16).permute(0, 2, 1, 3)[:, :, ri, ki].contiguous()
    if w.dtype == torch.float32:
        hi = w.to(torch.bfloat16)
        lo = (w - hi.float()).to(torch.bfloat16)
        return torch.stack([frag(hi), frag(lo)], 2).contiguous()
    return frag(w.to(torch.bfloat16))


def _mms_pack(w, rb):
    ""
    n, k = w.shape
    t = w.view(n // rb, rb, k // 64, 64).permute(0, 2, 1, 3).contiguous()
    return _swizzle128(t)


def _fits(c, r, s, m, n, k, maps):
    ""
    atom = len(c) > 12 and c[12]
    if r * s == 1 and not atom:
        return True
    rtb = c[2] * (1 if (len(c) > 8 and c[8]) else c[1])
    grid = (n // (64 * rtb)) * (-(-m // c[0])) * s
    x = torch.empty((m, k), dtype=torch.bfloat16, device="cuda")
    out = torch.empty((m, n), dtype=torch.float32 if c[6] else torch.bfloat16, device="cuda")
    have = _mod.max_clusters(CONFIGS[c], maps, x, out, m, n, k, r, s)
    return have >= (1 if atom else grid // (r * s))


def _fits_mcs(c, s, e, m, n, k, state):
    ""
    x = torch.empty((m, k), dtype=torch.bfloat16, device="cuda")
    out = torch.empty((m, n), dtype=torch.bfloat16, device="cuda")
    return _mod.mcsrun(SCONFIGS[c], state["packed"]["qkv_gate"], x, out, state["ws"], state["bctr"], m, n, k, s, e, 1, None) == 1


def _fits_big(c, s, e, m, n, k, state):
    ""
    x = torch.empty((m, k), dtype=torch.bfloat16, device="cuda")
    out = torch.empty((m, n), dtype=torch.bfloat16, device="cuda")
    return _mod.brun(BCONFIGS[c], state["packed"]["pooler"], x, out, state["ws"], state["bctr"], m, n, k, s, e, 1, None) == 1


def _P_prepare(weights):
    _build()
    try:
        _build_nkk()
    except Exception:
        pass
    try:
        _build_cutlass()
    except Exception:
        pass
    state = {"dense": {}, "packed": {}}
    for name, w in weights.items():
        if name == "router":
            state["router_f32"] = w.contiguous()
            hi = w.to(torch.bfloat16)
            lo = (w - hi.float()).to(torch.bfloat16)
            state["router_hi_t"] = hi.t().contiguous()
            state["router_lo_t"] = lo.t().contiguous()
            n, k = w.shape
            t = torch.stack([_tile_major(hi), _tile_major(lo)], dim=2).reshape(n // 64, 2 * (k // 64), 64, 64)
            state["packed"][name] = _swizzle128(t)
        else:
            state["dense"][name] = w.contiguous()
            state["packed"][name] = _swizzle128(_tile_major(w))
    state["maps"] = torch.zeros(256, dtype=torch.uint8, device="cuda")
    state["ctr"] = torch.zeros(len(_P_PLAN), dtype=torch.int64, device="cuda")
    state["ws"] = torch.empty(16 << 20, dtype=torch.uint8, device="cuda")
    state["bctr"] = torch.zeros(1024, dtype=torch.int32, device="cuda")
    state["nsm"] = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
    state["cws"] = torch.empty(1 << 20, dtype=torch.uint8, device="cuda")
    state["fws"] = torch.zeros(64 * 8192, dtype=torch.float32, device="cuda")
    state["fctr"] = torch.zeros(2048, dtype=torch.int64, device="cuda")
    chosen = {}
    state["mpacked"] = {}
    state["dpacked"] = {}
    for i, ((layer, b), alts) in enumerate(_P_PLAN.items()):
        k = weights[layer].shape[1]
        n = 1024 if (layer == "unpooler" and b <= 8) else weights[layer].shape[0]
        def ok(a):
            if a[0] in ("mms", "gemv"):
                return True
            if a[0] == "cutlass":
                return _cut is not None
            if a[0] == "dmma":
                x = torch.empty((b, k), dtype=torch.bfloat16, device="cuda")
                o = torch.empty((b, n), dtype=torch.float32, device="cuda")
                return _mod.drun(DCONFIGS[a[1]], o, x, o, b, n, k, a[2], None, 1) == 1
            if a[0] == "big":
                return _fits_big(*a[1:], b, n, k, state)
            if a[0] == "mcs":
                return _fits_mcs(*a[1:], b, n, k, state)
            return _fits(*a[1:], b, n, k, state["maps"])
        a = next((a for a in alts if ok(a)), None)
        if a is not None and a[0] == "mms":
            rb = a[1][1]
            if (layer, rb) not in state["mpacked"]:
                state["mpacked"][(layer, rb)] = _mms_pack(weights[layer].contiguous(), rb)
        if a is not None and a[0] == "dmma":
            if layer not in state["dpacked"]:
                state["dpacked"][layer] = _frag_pack(weights[layer].contiguous())
            chosen[(layer, b)] = a + (torch.zeros(2, dtype=torch.int32, device="cuda"),)
        elif a is not None and a[0] in ("big", "mcs"):
            chosen[(layer, b)] = a + (torch.zeros(256, dtype=torch.int32, device="cuda"),)
        elif a is not None and a[0] == "swap" and len(a[1]) > 13 and a[1][13]:
            chosen[(layer, b)] = a + (state["fctr"],)
        else:
            chosen[(layer, b)] = None if a is None else a + (state["ctr"][i:i + 1],)
    state["plan"] = chosen
    state["nkk_w"] = {}
    if _nkk is not None:
        for layer, (_, c, _) in NKK_PLAN.items():
            p = state["packed"][layer]
            state["nkk_w"][layer] = p.view(p.shape[0] // c[1], c[1], p.shape[1], 64, 64).permute(
                0, 2, 1, 3, 4).contiguous() if c[4] & 2 else p
    _prepare_flat(weights, state)
    torch.cuda.synchronize()
    return state


def _bucket(m):
    for b in BUCKETS:
        if m <= b:
            return b
    return BUCKETS[-1]


def _P_kernel_fn(data, state):
    x, cfg = data["x"], data["config"]
    layer, m, n, k = cfg["layer"], x.shape[0], cfg["n"], cfg["k"]
    if NKK_LO < m <= 128 and layer in state["nkk_w"] and x.is_contiguous() and x.data_ptr() % 16 == 0:
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        cid, _, fl = NKK_PLAN[layer]
        _nkk.nkkrun(cid, state["nkk_w"][layer], x, out, m, n, k, 0, fl)
        return out
    fp = state["flat"].get((layer, _bucket(m))) if "flat" in state else None
    if fp is not None and m <= fp[1]:
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        _flat.frun(fp[0], state["packed"][layer], x, out, state["flat_ws"], m, n, k, 0, fp[2], fp[3], None, 0)
        return out
    if layer == "router" and m > BUCKETS[-1]:
        acc = torch.mm(x, state["router_hi_t"], out_dtype=torch.float32)
        acc += torch.mm(x, state["router_lo_t"], out_dtype=torch.float32)
        return acc
    plan = state["plan"].get((layer, _bucket(m)))
    if plan is None:
        if layer == "router":
            acc = torch.mm(x, state["router_hi_t"], out_dtype=torch.float32)
            acc += torch.mm(x, state["router_lo_t"], out_dtype=torch.float32)
            return acc
        return F.linear(x, state["dense"][layer][:n])
    if plan[0] == "cutlass":
        if m > BUCKETS[-1]:
            return F.linear(x, state["dense"][layer][:n])
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        _cut.crun(UCONFIGS[plan[1]], x, state["dense"][layer][:n], out, state["cws"], 0)
        return out
    if plan[0] == "dmma":
        _, c, s, ctr = plan
        if m > c[1]:
            return F.linear(x, state["dense"][layer][:n])
        out = torch.empty((m, n), dtype=torch.float32 if c[0] else torch.bfloat16, device=x.device)
        _mod.drun(DCONFIGS[c], state["dpacked"][layer], x, out, m, n, k, s, ctr, 0)
        return out
    if plan[0] == "gemv":
        c = plan[1]
        if m > c[1]:
            return F.linear(x, state["dense"][layer][:n])
        out = torch.empty((m, n), dtype=torch.float32 if c[0] else torch.bfloat16, device=x.device)
        w = state["router_f32"] if layer == "router" else state["dense"][layer][:n]
        _mod.grun(GCONFIGS[c], w, x, out, m, n, k)
        return out
    if plan[0] == "big":
        _, c, s, e, ctr = plan
        if (-(-m // c[0])) * (n // (64 * c[1])) * s > state["nsm"] or (-(-m // c[0])) * (n // (64 * c[1])) > 256:
            return F.linear(x, state["dense"][layer][:n])
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        _mod.brun(BCONFIGS[c], state["packed"][layer], x, out, state["ws"], ctr, m, n, k, s, e, 0, None)
        return out
    if plan[0] == "mcs":
        _, c, s, e, ctr = plan
        if (-(-m // c[0])) * (n // 64) * s > state["nsm"]:
            return F.linear(x, state["dense"][layer][:n])
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        _mod.mcsrun(SCONFIGS[c], state["packed"][layer], x, out, state["ws"], ctr, m, n, k, s, e, 0, None)
        return out
    if plan[0] == "mms":
        c = plan[1]
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        _mod.mrun(MCONFIGS[c], state["mpacked"][(layer, c[1])], x, out, m, n, k, None)
        return out
    _, c, r, s, ctr = plan
    out = torch.empty((m, n), dtype=torch.float32 if c[6] else torch.bfloat16, device=x.device)
    _mod.run(CONFIGS[c], state["maps"], state["packed"][layer], x, out, m, n, k, r, s, ctr, None, _DIAG, state["fws"])
    return out


ROUTER_CU = r"""
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <string.h>
#include <stdio.h>

#define DEVI __device__ __forceinline__

DEVI uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

DEVI void mbar_init(uint32_t bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count));
}
DEVI void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
DEVI void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory");
}
DEVI void mbar_arrive_cluster(uint32_t bar_cluster_addr) {
  asm volatile("mbarrier.arrive.shared::cluster.b64 _, [%0];" :: "r"(bar_cluster_addr) : "memory");
}
DEVI void st_async_v2(uint32_t addr, float a, float b, uint32_t bar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];"
			   :: "r"(addr), "f"(a), "f"(b), "r"(bar) : "memory");
}
DEVI void bulk_s2c(uint32_t dst_cluster, uint32_t src_cta, uint32_t bytes, uint32_t bar_cluster) {
  asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
			   :: "r"(dst_cluster), "r"(src_cta), "r"(bytes), "r"(bar_cluster) : "memory");
}
DEVI void bulk_load(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
			   :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
DEVI void mbar_wait(uint32_t bar, uint32_t phase) {
  asm volatile("{\n.reg .pred P1;\nLAB_WAIT:\n"
			   "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
			   "@P1 bra DONE;\nbra LAB_WAIT;\nDONE:\n}\n" :: "r"(bar), "r"(phase) : "memory");
}
DEVI void mbar_wait_cluster(uint32_t bar, uint32_t phase) {
  asm volatile("{\n.reg .pred P1;\nLAB_WAIT:\n"
			   "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P1, [%0], %1;\n"
			   "@P1 bra DONE;\nbra LAB_WAIT;\nDONE:\n}\n" :: "r"(bar), "r"(phase) : "memory");
}

DEVI uint64_t policy_evict_first() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
  return p;
}
DEVI uint64_t policy_evict_last() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p));
  return p;
}
DEVI void prefetch_tmap(const CUtensorMap* tm) {
  asm volatile("prefetch.tensormap [%0];" :: "l"(tm) : "memory");
}

DEVI void tma_load_2d(uint32_t dst, const CUtensorMap* tm, uint32_t bar, int c0, int c1, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
			   " [%0], [%1, {%3, %4}], [%2], %5;"
			   :: "r"(dst), "l"(tm), "r"(bar), "r"(c0), "r"(c1), "l"(pol) : "memory");
}
DEVI void tma_load_2d_mc(uint32_t dst, const CUtensorMap* tm, uint32_t bar, int c0, int c1, uint16_t mask,
						 uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster"
			   ".L2::cache_hint [%0], [%1, {%3, %4}], [%2], %5, %6;"
			   :: "r"(dst), "l"(tm), "r"(bar), "r"(c0), "r"(c1), "h"(mask), "l"(pol) : "memory");
}
DEVI void tma_load_3d(uint32_t dst, const CUtensorMap* tm, uint32_t bar, int c0, int c1, int c2, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
			   " [%0], [%1, {%3, %4, %5}], [%2], %6;"
			   :: "r"(dst), "l"(tm), "r"(bar), "r"(c0), "r"(c1), "r"(c2), "l"(pol) : "memory");
}
DEVI void tma_load_3d_mc(uint32_t dst, const CUtensorMap* tm, uint32_t bar, int c0, int c1, int c2, uint16_t mask,
						 uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster"
			   ".L2::cache_hint [%0], [%1, {%3, %4, %5}], [%2], %6, %7;"
			   :: "r"(dst), "l"(tm), "r"(bar), "r"(c0), "r"(c1), "r"(c2), "h"(mask), "l"(pol) : "memory");
}
DEVI void tma_load_4d(uint32_t dst, const CUtensorMap* tm, uint32_t bar, int c0, int c1, int c2, int c3,
					  uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
			   " [%0], [%1, {%3, %4, %5, %6}], [%2], %7;"
			   :: "r"(dst), "l"(tm), "r"(bar), "r"(c0), "r"(c1), "r"(c2), "r"(c3), "l"(pol) : "memory");
}

DEVI uint64_t make_desc(uint32_t addr) {
  uint64_t d = 0;
  d |= (uint64_t)((addr & 0x3FFFF) >> 4);
  d |= (uint64_t)1 << 16;
  d |= (uint64_t)(1024 >> 4) << 32;
  d |= (uint64_t)1 << 62;
  return d;
}

DEVI void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DEVI void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> DEVI void wgmma_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
template <int N> DEVI void fence_regs(float (&d)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(d[i]) :: "memory");
}

template <int N> DEVI void wgmma_bf16(float (&d)[N / 2], uint64_t da, uint64_t db);

DEVI void cluster_arrive() { asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory"); }
DEVI void cluster_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory"); }
DEVI void cluster_sync() { cluster_arrive(); cluster_wait(); }
DEVI void cluster_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
DEVI uint32_t mapa(uint32_t addr, uint32_t rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(addr), "r"(rank));
  return r;
}
DEVI uint32_t cluster_rank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
}
DEVI float4 ld_dsmem_v4(uint32_t addr) {
  float4 v;
  asm volatile("ld.shared::cluster.v4.f32 {%0, %1, %2, %3}, [%4];"
			   : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(addr) : "memory");
  return v;
}
DEVI void named_bar(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }

template <> __device__ __forceinline__ void wgmma_bf16<64>(float (&d)[32], uint64_t da, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
	"wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
	"{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, %33, p, 1, 1, 0, 0;\n}\n"
	: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
	: "l"(da), "l"(db), "r"(1));
}

template <> __device__ __forceinline__ void wgmma_bf16<128>(float (&d)[64], uint64_t da, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\n"
	"wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "
	"{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, p, 1, 1, 0, 0;\n}\n"
	: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
	: "l"(da), "l"(db), "r"(1));
}

DEVI uint64_t rsw_timer() { uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
DEVI unsigned long long rsw_ld_relaxed64(const unsigned long long* p) {
  unsigned long long v;
  asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
  return v;
}
DEVI unsigned long long rsw_atom_add64(unsigned long long* p, unsigned long long v) {
  unsigned long long o;
  asm volatile("atom.add.relaxed.gpu.global.u64 %0, [%1], %2;" : "=l"(o) : "l"(p), "l"(v) : "memory");
  return o;
}


template <typename... Args, typename... Act>
static cudaError_t pdl_launch(void (*kern)(Args...), dim3 grid, dim3 block, size_t smem, cudaStream_t st,
							  Act&&... args) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid;
  cfg.blockDim = block;
  cfg.dynamicSmemBytes = smem;
  cfg.stream = st;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  return cudaLaunchKernelEx(&cfg, kern, std::forward<Act>(args)...);
}
template <int MT, int NWG, bool KS, int STAGES, int ZM>
__global__ void __launch_bounds__((NWG + 1) * 128 + (ZM == 5 ? 32 : 0), 1)
rsw_k(const uint8_t* __restrict__ wsw, const __nv_bfloat16* __restrict__ xg, float* __restrict__ out, int M, int N,
	  int KC, int S, int GX, int GY, int H, unsigned long long* __restrict__ ctr, unsigned long long* dbg) {
  dbg = nullptr;
  constexpr int NH = 2;
  constexpr int RTB = KS ? 1 : NWG;
  constexpr int BN = 64 * RTB;
  constexpr int CPSW = NH;
  constexpr int W_BYTES = RTB * CPSW * 8192;
  constexpr int X_BYTES = MT * 128;
  constexpr int STAGE_BYTES = W_BYTES + X_BYTES;
  constexpr int PITCH = BN + 4;
  constexpr int NTC = (NWG + 1) * 128;
  constexpr int NT = NTC + (ZM == 5 ? 32 : 0);
  constexpr int RED_BYTES = MT * PITCH * 4;
  constexpr int XCH_BYTES = KS ? (NWG - 1) * 128 * (MT / 2) * 4 : 0;
  constexpr int MAIN_BYTES = STAGES * STAGE_BYTES > RED_BYTES + XCH_BYTES ? STAGES * STAGE_BYTES : RED_BYTES + XCH_BYTES;

  extern __shared__ uint8_t smem_raw[];
  const uint32_t base = (smem_u32(smem_raw) + 1023) & ~1023u;
  uint8_t* base_ptr = smem_raw + (base - smem_u32(smem_raw));
  const uint32_t bar_full = base + MAIN_BYTES;
  const uint32_t bar_empty = bar_full + STAGES * 8;
  unsigned long long* gslot = reinterpret_cast<unsigned long long*>(base_ptr + (bar_empty + STAGES * 8 - base));
  float* red = reinterpret_cast<float*>(base_ptr);

  const int tid = threadIdx.x;
  const int wg = tid / 128;
  const int bid = (ZM == 5) ? (int)blockIdx.x - H : (int)blockIdx.x;
  const int GC = GX * GY * S;
  if (dbg && tid == 0) dbg[blockIdx.x * 8 + 0] = rsw_timer();
  if (ZM == 5 && bid < 0) {
	const int hb = blockIdx.x;
	const int total4 = M * N / 4;
	float4* o4 = reinterpret_cast<float4*>(out);
	for (int i = hb * NT + tid; i < total4; i += H * NT) o4[i] = make_float4(0.f, 0.f, 0.f, 0.f);
	__syncthreads();
	if (tid == 0) {
	  asm volatile("fence.acq_rel.gpu;" ::: "memory");
	  asm volatile("red.relaxed.gpu.global.add.u64 [%0], 1;" :: "l"(ctr + 3) : "memory");
	  if (dbg) dbg[blockIdx.x * 8 + 4] = rsw_timer();
	}
	return;
  }
  const int bx = bid % GX, by = (bid / GX) % GY, kz = bid / (GX * GY);
  const int tile0 = bx * RTB;
  const int row0 = tile0 * 64;
  const int tok0 = by * MT;
  const int st_begin = (int)(((long long)kz * KC) / S);
  const int nk = (int)(((long long)(kz + 1) * KC) / S) - st_begin;

  if (tid == 0) {
	for (int s = 0; s < STAGES; ++s) {
	  mbar_init(bar_full + 8 * s, 129);
	  mbar_init(bar_empty + 8 * s, KS ? 1 : NWG);
	}
	asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();

  if (wg == 0) {
	const uint64_t pw = policy_evict_first();
	for (int it = 0; it < nk; ++it) {
	  const int s = it % STAGES;
	  if (it >= STAGES) mbar_wait(bar_empty + 8 * s, ((it / STAGES) - 1) & 1);
	  const uint32_t fb = bar_full + 8 * s;
	  const uint32_t sw = base + s * STAGE_BYTES;
	  const int kc = st_begin + it;
	  if (tid == 0) {
		if (dbg && it == 0) dbg[blockIdx.x * 8 + 3] = rsw_timer();
		mbar_expect_tx(fb, W_BYTES);
#pragma unroll
		for (int t = 0; t < RTB; ++t)
		  bulk_load(sw + t * CPSW * 8192, wsw + ((size_t)(tile0 + t) * (KC * NH) + kc * NH) * 8192, CPSW * 8192, fb, pw);
	  }
	  const uint32_t sxs = sw + W_BYTES;
	  for (int e = tid; e < MT * 8; e += 128) {
		const int row = e / 8, c16 = e % 8;
		const int tok = tok0 + row;
		const __nv_bfloat16* src = xg + (size_t)(tok < M ? tok : 0) * (KC * 64) + kc * 64 + c16 * 8;
		const uint32_t dst = sxs + row * 128 + ((c16 ^ (row & 7)) << 4);
		asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(tok < M ? 16 : 0) : "memory");
	  }
	  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(fb) : "memory");
	}
  } else if (wg <= NWG) {
	const int c = wg - 1;
	if (ZM == 0) {
	  const int ct = tid - 128, NC = NWG * 128;
	  unsigned int* cnt = reinterpret_cast<unsigned int*>(ctr);
	  if (ct == 0) {
		unsigned int g0;
		asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(g0) : "l"(cnt + 2) : "memory");
		*gslot = g0;
	  }
	  const unsigned G = GC;
	  const size_t total4 = (size_t)M * N / 4;
	  const size_t per = (total4 + G - 1) / G;
	  const size_t z0 = (size_t)bid * per, z1 = z0 + per < total4 ? z0 + per : total4;
	  float4* o4 = reinterpret_cast<float4*>(out);
	  for (size_t i = z0 + ct; i < z1; i += NC) o4[i] = make_float4(0.f, 0.f, 0.f, 0.f);
	  named_bar(3, NC);
	  if (ct == 0) {
		__threadfence();
		if (dbg) dbg[blockIdx.x * 8 + 4] = rsw_timer();
		if (atomicAdd(cnt, 1u) == G - 1) {
		  cnt[0] = 0;
		  __threadfence();
		  atomicAdd(cnt + 2, 1u);
		}
	  }
	}
	constexpr int NACC = MT <= 32 ? 4 : (MT <= 64 ? 2 : 1);
	float acc[MT / 2];
	float acc2[NACC > 1 ? NACC - 1 : 1][MT / 2];
#pragma unroll
	for (int i = 0; i < MT / 2; ++i) {
	  acc[i] = 0.f;
#pragma unroll
	  for (int a = 0; a < NACC - 1; ++a) acc2[a][i] = 0.f;
	}
	int prev_s = -1;
	for (int it = KS ? c : 0; it < nk; it += KS ? NWG : 1) {
	  const int s = it % STAGES;
	  mbar_wait(bar_full + 8 * s, (it / STAGES) & 1);
	  if (dbg && tid == 128 && it == 0) dbg[blockIdx.x * 8 + 1] = rsw_timer();
	  const uint32_t sw = base + s * STAGE_BYTES;
	  const uint32_t sx = sw + W_BYTES;
	  wgmma_fence();
#pragma unroll
	  for (int kk = 0; kk < 4; ++kk) {
		const uint64_t db = make_desc(sx + kk * 32);
#pragma unroll
		for (int h = 0; h < NH; ++h) {
		  const uint64_t da = make_desc(sw + ((KS ? 0 : c) * CPSW + h) * 8192 + kk * 32);
		  const int a = (kk * NH + h) % NACC;
		  if (a == 0) wgmma_bf16<MT>(acc, da, db);
		  else wgmma_bf16<MT>(acc2[a > 0 ? a - 1 : 0], da, db);
		}
	  }
	  wgmma_commit();
	  if (KS) {
		wgmma_wait<0>();
		prev_s = s;
	  } else {
		wgmma_wait<1>();
	  }
	  if (prev_s >= 0 && (tid & 127) == 0) mbar_arrive(bar_empty + 8 * prev_s);
	  prev_s = s;
	}
	wgmma_wait<0>();
	fence_regs(acc);
#pragma unroll
	for (int a = 0; a < NACC - 1; ++a) {
	  fence_regs(acc2[a]);
#pragma unroll
	  for (int i = 0; i < MT / 2; ++i) acc[i] += acc2[a][i];
	}
	if (dbg && tid == 128) dbg[blockIdx.x * 8 + 2] = rsw_timer();
	const int w = (tid & 127) / 32, l = tid & 31;
	named_bar(1, NWG * 128);
	const int rbase = KS ? 0 : c;
	bool active = true;
	if (KS && NWG > 1) {
	  float* xch = reinterpret_cast<float*>(base_ptr + RED_BYTES);
	  if (c > 0) {
#pragma unroll
		for (int i = 0; i < MT / 2; ++i) xch[((c - 1) * (MT / 2) + i) * 128 + (tid & 127)] = acc[i];
	  }
	  named_bar(1, NWG * 128);
	  if (c == 0) {
		for (int c2 = 1; c2 < NWG; ++c2)
#pragma unroll
		  for (int i = 0; i < MT / 2; ++i) acc[i] += xch[((c2 - 1) * (MT / 2) + i) * 128 + (tid & 127)];
	  } else {
		active = false;
	  }
	}
	if (active) {
	  const int r = rbase * 64 + w * 16 + l / 4;
#pragma unroll
	  for (int i = 0; i < MT / 8; ++i) {
		const int tk = i * 8 + (l % 4) * 2;
		red[tk * PITCH + r] = acc[4 * i + 0];
		red[(tk + 1) * PITCH + r] = acc[4 * i + 1];
		red[tk * PITCH + r + 8] = acc[4 * i + 2];
		red[(tk + 1) * PITCH + r + 8] = acc[4 * i + 3];
	  }
	}
  } else if (ZM == 5) {
	if ((tid & 31) == 0) {
	  const unsigned long long t = rsw_atom_add64(ctr + 2, (1ull << 20) / (unsigned long long)GC);
	  const unsigned long long target = ((t >> 20) + 1) * (unsigned long long)H;
	  unsigned long long h;
	  do { h = rsw_ld_relaxed64(ctr + 3); } while (h < target);
	  asm volatile("fence.acq_rel.gpu;" ::: "memory");
	  if (dbg) dbg[blockIdx.x * 8 + 5] = rsw_timer();
	}
	__syncwarp();
  }

  const int mvalid = min(MT, M - tok0);
  __syncthreads();
  if (ZM == 0) {
	if (tid == 0) {
	  const unsigned int g0 = (unsigned int)*gslot;
	  unsigned int g;
	  do {
		asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(g) : "l"(reinterpret_cast<unsigned int*>(ctr) + 2) : "memory");
	  } while (g == g0);
	  if (dbg) dbg[blockIdx.x * 8 + 5] = rsw_timer();
	}
	__syncthreads();
  }
  const int items = mvalid * (BN / 4);
  for (int i = tid; i < items; i += NT) {
	const int t = i / (BN / 4), r4 = (i % (BN / 4)) * 4;
	const float4 v = *reinterpret_cast<const float4*>(red + t * PITCH + r4);
	float* p = out + (size_t)(tok0 + t) * N + row0 + r4;
	asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};"
				 :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
  }
  if (dbg && tid == 0) dbg[blockIdx.x * 8 + 6] = rsw_timer();
}

__global__ void rsw_stamp_k(unsigned long long* d) { if (threadIdx.x == 0) d[0] = rsw_timer(); }
void rsw_stamp(unsigned long long* d, cudaStream_t st) { rsw_stamp_k<<<1, 32, 0, st>>>(d); }

template <int MT, int NWG, bool KS, int STAGES, int ZM>
static int rsw_launch_t(const void* wsw, const void* x, void* out, int M, int N, int K, int S, int H,
						unsigned long long* ctr, unsigned long long* dbg, int query, cudaStream_t st) {
  constexpr int RTB = KS ? 1 : NWG;
  constexpr int BN = 64 * RTB;
  constexpr int STAGE_BYTES = RTB * 2 * 8192 + MT * 128;
  constexpr int PITCH = BN + 4;
  constexpr int RED_BYTES = MT * PITCH * 4;
  constexpr int XCH_BYTES = KS ? (NWG - 1) * 128 * (MT / 2) * 4 : 0;
  constexpr int MAIN_BYTES = STAGES * STAGE_BYTES > RED_BYTES + XCH_BYTES ? STAGES * STAGE_BYTES : RED_BYTES + XCH_BYTES;
  constexpr int NT = (NWG + 1) * 128 + (ZM == 5 ? 32 : 0);
  const int smem = 1024 + MAIN_BYTES + STAGES * 16 + 64;
  auto kern = rsw_k<MT, NWG, KS, STAGES, ZM>;
  static bool init = false;
  if (!init) {
	if (cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, 227 * 1024) != cudaSuccess) return -1;
	init = true;
  }
  if (smem > 227 * 1024) return -4;
  if ((K / 64) % S != 0 && false) return -3;
  if (N % BN != 0 || K % 64 != 0) return -3;
  if (ZM != 5) H = 0;
  if (ZM == 5 && H < 1) return -5;
  if (ZM == 5 && ((N / BN) * ((M + MT - 1) / MT) * S & ((N / BN) * ((M + MT - 1) / MT) * S - 1)) != 0) return -6;
  const int GX = N / BN, GY = (M + MT - 1) / MT;
  const long long GC = (long long)GX * GY * S;
  int per_sm = 0, dev = 0, nsm = 0;
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kern, NT, smem);
  cudaGetDevice(&dev);
  cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
  if (ZM != 5 && GC > (long long)per_sm * nsm) return query ? 0 : -8;
  if (ZM == 5 && GC + H > (long long)per_sm * nsm) return query ? 0 : -9;
  if (!query && ctr == nullptr) return -7;
  if (query) return 1;
  kern<<<(unsigned)(GC + H), NT, smem, st>>>((const uint8_t*)wsw, (const __nv_bfloat16*)x, (float*)out, M, N, K / 64, S,
											 GX, GY, H, ctr, dbg);
  cudaError_t e = cudaGetLastError();
  return e == cudaSuccess ? 0 : 1000 + (int)e;
}

int rsw_run(int cfg_id, const void* wsw, const void* x, void* out, int M, int N, int K, int S, int H,
			unsigned long long* ctr, unsigned long long* dbg, int query, cudaStream_t st) {
  switch (cfg_id) {
	case 0: return rsw_launch_t<64, 2, true, 6, 5>(wsw, x, out, M, N, K, S, H, ctr, dbg, query, st);
	case 1: return rsw_launch_t<128, 2, true, 6, 5>(wsw, x, out, M, N, K, S, H, ctr, dbg, query, st);
	default: return -100;
  }
}

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>


DEVI void r2_mma(float (&d)[4], const uint4& a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
			   "{%0, %1, %2, %3};"
			   : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
			   : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}
DEVI uint4 r2_ldw(const void* p) {
  uint4 v;
  asm volatile("ld.global.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];"
			   : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
DEVI uint4 r2_ldx(const void* p) {
  uint4 v;
  asm volatile("ld.global.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
DEVI uint64_t r2_timer() { uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
DEVI unsigned long long r2_ld_relaxed64(const unsigned long long* p) {
  unsigned long long v;
  asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
  return v;
}
DEVI unsigned long long r2_atom_add64(unsigned long long* p, unsigned long long v) {
  unsigned long long o;
  asm volatile("atom.add.relaxed.gpu.global.u64 %0, [%1], %2;" : "=l"(o) : "l"(p), "l"(v) : "memory");
  return o;
}

template <int MTOK, int RT, int WPT, int S, int ZM>
__global__ void __launch_bounds__((RT * WPT + 1) * 32, 1)
rdl2_k(const uint4* __restrict__ wf, const __nv_bfloat16* __restrict__ x, float* __restrict__ out, int M,
	   unsigned long long* __restrict__ ctr, unsigned long long* __restrict__ dbg, int H) {
  dbg = nullptr;
  constexpr int NT = MTOK / 8;
  constexpr int NW = RT * WPT;
  constexpr int STEPS = 512;
  constexpr int SPS = STEPS / S;
  constexpr int SPW = SPS / WPT;
  static_assert(SPW * WPT * S == STEPS && SPW % 2 == 0, "steps must split evenly into pairs");
  constexpr int KT = 8192, N = 256, TILES = 16 / RT, GC = TILES * S;
  static_assert((GC & (GC - 1)) == 0, "ticket weights need a power-of-two grid");
  const int tid = threadIdx.x, warp = tid >> 5, l = tid & 31;
  const int bid = (ZM == 5) ? (int)blockIdx.x - H : (int)blockIdx.x;
  __shared__ float red[NW][16][MTOK + 1];
  __shared__ volatile int ready_s;
  if (dbg && tid == 0) dbg[blockIdx.x * 8 + 0] = r2_timer();
  if (ZM == 5 && bid < 0) {
	asm volatile("griddepcontrol.wait;" ::: "memory");
	const int hb = blockIdx.x;
	const int total4 = M * (N / 4);
	float4* o4 = reinterpret_cast<float4*>(out);
	for (int i = hb * blockDim.x + tid; i < total4; i += H * blockDim.x) o4[i] = make_float4(0.f, 0.f, 0.f, 0.f);
	__syncthreads();
	if (tid == 0) {
	  asm volatile("fence.acq_rel.gpu;" ::: "memory");
	  if (dbg) dbg[blockIdx.x * 8 + 4] = r2_timer();
	  asm volatile("red.relaxed.gpu.global.add.u64 [%0], 1;" :: "l"(ctr + 3) : "memory");
	}
	return;
  }
  const int tile_blk = bid % TILES, kz = bid / TILES;
  if (warp < NW) {
	const int rt = warp / WPT, wk = warp % WPT;
	const int tile = tile_blk * RT + rt;
	const int s0 = kz * SPS + wk * SPW;
	uint4 a[SPW][2];
	uint4 b[SPW / 2][NT];
	const uint4* wp = wf + ((size_t)tile * STEPS + s0) * 64 + l;
#pragma unroll
	for (int i = 0; i < SPW; ++i) {
	  a[i][0] = r2_ldw(wp + i * 64);
	  a[i][1] = r2_ldw(wp + i * 64 + 32);
	}
	asm volatile("griddepcontrol.wait;" ::: "memory");
	if (tid == 0) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
	const int q = l & 3, tr = l >> 2;
#pragma unroll
	for (int t = 0; t < NT; ++t) {
	  const int tok = t * 8 + tr;
#pragma unroll
	  for (int p = 0; p < SPW / 2; ++p)
		b[p][t] = tok < M ? r2_ldx(x + (size_t)tok * KT + (s0 + 2 * p) * 16 + q * 8) : make_uint4(0u, 0u, 0u, 0u);
	}
	float acc[NT][4];
#pragma unroll
	for (int t = 0; t < NT; ++t)
#pragma unroll
	  for (int i = 0; i < 4; ++i) acc[t][i] = 0.f;
#pragma unroll
	for (int i = 0; i < SPW; ++i)
#pragma unroll
	  for (int h = 0; h < 2; ++h)
#pragma unroll
		for (int t = 0; t < NT; ++t) {
		  const uint4& bv = b[i / 2][t];
		  r2_mma(acc[t], a[i][h], (i & 1) ? bv.z : bv.x, (i & 1) ? bv.w : bv.y);
		}
	if (dbg && l == 0 && warp == 0) dbg[blockIdx.x * 8 + 1] = r2_timer();
#pragma unroll
	for (int t = 0; t < NT; ++t) {
	  const int row = l >> 2, tok = t * 8 + (l & 3) * 2;
	  red[warp][row][tok] = acc[t][0];
	  red[warp][row][tok + 1] = acc[t][1];
	  red[warp][row + 8][tok] = acc[t][2];
	  red[warp][row + 8][tok + 1] = acc[t][3];
	}
  } else if (S > 1 && ZM != 7) {
	if (ZM == 0 || ZM == 6) {
	  unsigned long long g0 = 0;
	  if (ZM == 0 && l == 0) g0 = r2_ld_relaxed64(ctr + 1);
	  const int total4 = M * (N / 4);
	  const int per = (total4 + GC - 1) / GC;
	  const int z0 = bid * per, z1 = min(z0 + per, total4);
	  float4* o4 = reinterpret_cast<float4*>(out);
	  for (int i = z0 + l; i < z1; i += 32) o4[i] = make_float4(0.f, 0.f, 0.f, 0.f);
	  __syncwarp();
	  if (l == 0) {
		asm volatile("fence.acq_rel.gpu;" ::: "memory");
		if (dbg) dbg[blockIdx.x * 8 + 4] = r2_timer();
		if (ZM == 0) {
		  const unsigned long long old = r2_atom_add64(ctr, 1ull);
		  if (old == GC - 1) {
			ctr[0] = 0;
			asm volatile("red.release.gpu.global.add.u64 [%0], 1;" :: "l"(ctr + 1) : "memory");
		  }
		  if (dbg) dbg[blockIdx.x * 8 + 5] = r2_timer();
		  unsigned long long g;
		  do { g = r2_ld_relaxed64(ctr + 1); } while (g == g0);
		} else {
		  const unsigned long long t = r2_atom_add64(ctr + 4, 1ull);
		  if (dbg) dbg[blockIdx.x * 8 + 5] = r2_timer();
		  const unsigned long long target = (t / GC + 1) * GC;
		  unsigned long long c;
		  do { c = r2_ld_relaxed64(ctr + 4); } while (c < target);
		}
		asm volatile("fence.acq_rel.gpu;" ::: "memory");
		if (dbg) dbg[blockIdx.x * 8 + 6] = r2_timer();
	  }
	} else if (ZM == 5) {
	  if (l == 0) {
		const unsigned long long t = r2_atom_add64(ctr + 2, (1ull << 20) / GC);
		if (dbg) dbg[blockIdx.x * 8 + 5] = r2_timer();
		const unsigned long long target = ((t >> 20) + 1) * (unsigned long long)H;
		unsigned long long c;
		do { c = r2_ld_relaxed64(ctr + 3); } while (c < target);
		asm volatile("fence.acq_rel.gpu;" ::: "memory");
		if (dbg) dbg[blockIdx.x * 8 + 6] = r2_timer();
	  }
	}
	__syncwarp();
  }
  __syncthreads();
  if (dbg && tid == 0) dbg[blockIdx.x * 8 + 2] = r2_timer();
  const int row0 = tile_blk * RT * 16;
  for (int i = tid; i < RT * 16 * MTOK; i += (NW + 1) * 32) {
	const int row = i % (RT * 16), tok = i / (RT * 16);
	if (tok >= M) continue;
	const int rt = row / 16, r = row % 16;
	float v = 0.f;
#pragma unroll
	for (int w = 0; w < WPT; ++w) v += red[rt * WPT + w][r][tok];
	float* p = out + (size_t)tok * N + row0 + row;
	if (S > 1) asm volatile("red.relaxed.gpu.global.add.f32 [%0], %1;" :: "l"(p), "f"(v) : "memory");
	else *p = v;
  }
  if (dbg && tid == 0) dbg[blockIdx.x * 8 + 3] = r2_timer();
}

__global__ void rdl2_stamp_k(unsigned long long* d) { if (threadIdx.x == 0) d[0] = r2_timer(); }
void rdl2_stamp(unsigned long long* d, cudaStream_t st) { rdl2_stamp_k<<<1, 32, 0, st>>>(d); }

template <int MTOK, int RT, int WPT, int S, int ZM>
static int rdl2_launch_t(const void* wf, const void* x, void* out, int M, int N, int K, unsigned long long* ctr,
						 unsigned long long* dbg, int H, int query, cudaStream_t st) {
  auto kern = rdl2_k<MTOK, RT, WPT, S, ZM>;
  constexpr int NTH = (RT * WPT + 1) * 32;
  constexpr int GC = (16 / RT) * S;
  if (M > MTOK || M < 1 || K != 8192 || N != 256) return -3;
  if (ZM != 5) H = 0;
  if (ZM == 5 && H < 1) return -4;
  const int smem = ZM == 5 ? 120 * 1024 : 0;
  static bool init = false;
  if (!init) {
	if (cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) != cudaSuccess) return -1;
	init = true;
  }
  if (S > 1 && ZM != 7) {
	int per_sm = 0, dev = 0, nsm = 0;
	cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kern, NTH, smem);
	cudaGetDevice(&dev);
	cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
	if (ZM != 5 && (long long)GC > (long long)per_sm * nsm) return query ? 0 : -8;
	if (ZM == 5 && (long long)GC + H > (long long)per_sm * nsm) return query ? 0 : -9;
	if (!query && ctr == nullptr) return -7;
  }
  if (query) return 1;
  pdl_launch(kern, dim3(GC + H), dim3(NTH), smem, st, (const uint4*)wf, (const __nv_bfloat16*)x, (float*)out, M, ctr, dbg, H);
  cudaError_t e = cudaGetLastError();
  return e == cudaSuccess ? 0 : 1000 + (int)e;
}

int rdl2_run(int cfg_id, const void* wf, const void* x, void* out, int M, int N, int K, unsigned long long* ctr,
			 unsigned long long* dbg, int H, int query, cudaStream_t st) {
  switch (cfg_id) {
	case 0: return rdl2_launch_t<8, 1, 16, 8, 5>(wf, x, out, M, N, K, ctr, dbg, H, query, st);
	case 1: return rdl2_launch_t<16, 1, 8, 8, 5>(wf, x, out, M, N, K, ctr, dbg, H, query, st);
	case 2: return rdl2_launch_t<32, 2, 4, 16, 5>(wf, x, out, M, N, K, ctr, dbg, H, query, st);
	default: return -100;
  }
}
"""

ROUTER_CPP = r"""#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

int rdl2_run(int cfg_id, const void* wf, const void* x, void* out, int M, int N, int K, unsigned long long* ctr,
			 unsigned long long* dbg, int H, int query, cudaStream_t st);
void rdl2_stamp(unsigned long long* d, cudaStream_t st);
void r2stamp(torch::Tensor d) { rdl2_stamp((unsigned long long*)d.data_ptr(), at::cuda::getCurrentCUDAStream()); }
int64_t r2run(int64_t cfg_id, torch::Tensor wf, torch::Tensor x, torch::Tensor out, int64_t M, int64_t N, int64_t K,
			  std::optional<torch::Tensor> ctr, std::optional<torch::Tensor> dbg, int64_t H, int64_t query) {
  int r = rdl2_run((int)cfg_id, wf.data_ptr(), x.data_ptr(), out.data_ptr(), (int)M, (int)N, (int)K,
				   ctr.has_value() ? (unsigned long long*)ctr->data_ptr() : nullptr,
				   dbg.has_value() ? (unsigned long long*)dbg->data_ptr() : nullptr, (int)H, (int)query,
				   at::cuda::getCurrentCUDAStream());
  TORCH_CHECK(query || r == 0, "rdl2 launch failed: ", r);
  return r;
}

int rsw_run(int cfg_id, const void* wsw, const void* x, void* out, int M, int N, int K, int S, int H,
			unsigned long long* ctr, unsigned long long* dbg, int query, cudaStream_t st);
void rsw_stamp(unsigned long long* d, cudaStream_t st);
void rsstamp(torch::Tensor d) { rsw_stamp((unsigned long long*)d.data_ptr(), at::cuda::getCurrentCUDAStream()); }
int64_t rsrun(int64_t cfg_id, torch::Tensor wsw, torch::Tensor x, torch::Tensor out, int64_t M, int64_t N, int64_t K,
			  int64_t S, int64_t H, std::optional<torch::Tensor> ctr, std::optional<torch::Tensor> dbg, int64_t query) {
  int r = rsw_run((int)cfg_id, wsw.data_ptr(), x.data_ptr(), out.data_ptr(), (int)M, (int)N, (int)K, (int)S, (int)H,
				  ctr.has_value() ? (unsigned long long*)ctr->data_ptr() : nullptr,
				  dbg.has_value() ? (unsigned long long*)dbg->data_ptr() : nullptr, (int)query,
				  at::cuda::getCurrentCUDAStream());
  TORCH_CHECK(query || r == 0, "rsw launch failed: ", r);
  return r;
}
"""

ROUTER_RDL = {8: (8, 1, 16, 8, 5), 16: (16, 1, 8, 8, 5), 32: (32, 2, 4, 16, 5)}
ROUTER_RSW = {64: ((64, 2, True, 6, 5), 16), 128: ((64, 2, True, 6, 5), 16), 256: ((128, 2, True, 6, 5), 16)}
ROUTER_RIDS = {(8, 1, 16, 8, 5): 0, (16, 1, 8, 8, 5): 1, (32, 2, 4, 16, 5): 2}
ROUTER_SIDS = {(64, 2, True, 6, 5): 0, (128, 2, True, 6, 5): 1}
ROUTER_H = 4
_rmod = None


def _build_router():
    global _rmod
    if _rmod is None:
        _rmod = load_inline(name="muse_router_552b6a8fd9_pdlcow", cpp_sources=ROUTER_CPP, cuda_sources=ROUTER_CU,
                            functions=["r2run", "rsrun"],
                            extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-std=c++20",
                                               "--expt-relaxed-constexpr"])
    return _rmod


def _router_pack_rdl(w):
    ""
    n, k = w.shape
    hi = w.to(torch.bfloat16)
    lo = (w - hi.float()).to(torch.bfloat16)
    j = torch.arange(16)
    phys = torch.stack([8 * ((j % 8) // 2) + 4 * p + 2 * (j // 8) + j % 2 for p in (0, 1)])
    perm = torch.cat([phys[0], phys[1]])
    idx = (torch.arange(k // 32).view(-1, 1) * 32 + perm.view(1, 32)).reshape(-1).to(w.device)
    l = torch.arange(32, device=w.device)
    r0, kp = l // 4, (l % 4) * 2
    ri = torch.stack([r0, r0, r0 + 8, r0 + 8, r0, r0, r0 + 8, r0 + 8], 1)
    ki = torch.stack([kp, kp + 1, kp, kp + 1, kp + 8, kp + 9, kp + 8, kp + 9], 1)

    def frag(t):
        t = t[:, idx]
        return t.view(n // 16, 16, k // 16, 16).permute(0, 2, 1, 3)[:, :, ri, ki].contiguous()
    return torch.stack([frag(hi), frag(lo)], 2).contiguous()


_prepare_base = _P_prepare
_kernel_fn_base = _P_kernel_fn


def _P_prepare(weights):
    state = _prepare_base(weights)
    state["rc"] = None
    try:
        mod = _build_router()
    except Exception as e:
        print("router module unavailable:", repr(e)[:300])
        return state
    w = weights["router"].contiguous()
    rc = {"wf": _router_pack_rdl(w), "wsw": state["packed"]["router"], "plan": {}}
    for b, c in ROUTER_RDL.items():
        x = torch.zeros((b, 8192), dtype=torch.bfloat16, device="cuda")
        o = torch.zeros((b, 256), dtype=torch.float32, device="cuda")
        if mod.r2run(ROUTER_RIDS[c], rc["wf"], x, o, b, 256, 8192, None, None, ROUTER_H, 1) == 1:
            rc["plan"][b] = ("r", ROUTER_RIDS[c], 0, torch.zeros(8, dtype=torch.int64, device="cuda"))
    for b, (c, s) in ROUTER_RSW.items():
        x = torch.zeros((b, 8192), dtype=torch.bfloat16, device="cuda")
        o = torch.zeros((b, 256), dtype=torch.float32, device="cuda")
        if mod.rsrun(ROUTER_SIDS[c], rc["wsw"], x, o, b, 256, 8192, s, ROUTER_H, None, None, 1) == 1:
            rc["plan"][b] = ("s", ROUTER_SIDS[c], s, torch.zeros(8, dtype=torch.int64, device="cuda"))
    state["rc"] = rc
    torch.cuda.synchronize()
    return state


def _P_kernel_fn(data, state):
    rc = state.get("rc")
    x = data["x"]
    m = x.shape[0]
    if rc is not None and data["config"]["layer"] == "router" and 2 <= m <= 256:
        b = next(b for b in (8, 16, 32, 64, 128, 256) if m <= b)
        p = rc["plan"].get(b)
        if p is not None:
            out = torch.empty((m, 256), dtype=torch.float32, device=x.device)
            if p[0] == "r":
                _rmod.r2run(p[1], rc["wf"], x, out, m, 256, 8192, p[3], None, ROUTER_H, 0)
            else:
                _rmod.rsrun(p[1], rc["wsw"], x, out, m, 256, 8192, p[2], ROUTER_H, p[3], None, 0)
            return out
    return _kernel_fn_base(data, state)



C12_CU = r"""
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <string.h>
#include <stdio.h>

#define DEVI __device__ __forceinline__

DEVI uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

DEVI void mbar_init(uint32_t bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count));
}
DEVI void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
DEVI void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory");
}
DEVI void mbar_arrive_cluster(uint32_t bar_cluster_addr) {
  asm volatile("mbarrier.arrive.shared::cluster.b64 _, [%0];" :: "r"(bar_cluster_addr) : "memory");
}
DEVI void st_async_v2(uint32_t addr, float a, float b, uint32_t bar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];"
			   :: "r"(addr), "f"(a), "f"(b), "r"(bar) : "memory");
}
DEVI void bulk_s2c(uint32_t dst_cluster, uint32_t src_cta, uint32_t bytes, uint32_t bar_cluster) {
  asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
			   :: "r"(dst_cluster), "r"(src_cta), "r"(bytes), "r"(bar_cluster) : "memory");
}
DEVI void bulk_load(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
			   :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
DEVI void mbar_wait(uint32_t bar, uint32_t phase) {
  asm volatile("{\n.reg .pred P1;\nLAB_WAIT:\n"
			   "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
			   "@P1 bra DONE;\nbra LAB_WAIT;\nDONE:\n}\n" :: "r"(bar), "r"(phase) : "memory");
}
DEVI void mbar_wait_cluster(uint32_t bar, uint32_t phase) {
  asm volatile("{\n.reg .pred P1;\nLAB_WAIT:\n"
			   "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P1, [%0], %1;\n"
			   "@P1 bra DONE;\nbra LAB_WAIT;\nDONE:\n}\n" :: "r"(bar), "r"(phase) : "memory");
}

DEVI uint64_t policy_evict_first() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
  return p;
}
DEVI uint64_t policy_evict_last() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p));
  return p;
}
DEVI void prefetch_tmap(const CUtensorMap* tm) {
  asm volatile("prefetch.tensormap [%0];" :: "l"(tm) : "memory");
}

DEVI void tma_load_2d(uint32_t dst, const CUtensorMap* tm, uint32_t bar, int c0, int c1, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
			   " [%0], [%1, {%3, %4}], [%2], %5;"
			   :: "r"(dst), "l"(tm), "r"(bar), "r"(c0), "r"(c1), "l"(pol) : "memory");
}
DEVI void tma_load_2d_mc(uint32_t dst, const CUtensorMap* tm, uint32_t bar, int c0, int c1, uint16_t mask,
						 uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster"
			   ".L2::cache_hint [%0], [%1, {%3, %4}], [%2], %5, %6;"
			   :: "r"(dst), "l"(tm), "r"(bar), "r"(c0), "r"(c1), "h"(mask), "l"(pol) : "memory");
}
DEVI void tma_load_3d(uint32_t dst, const CUtensorMap* tm, uint32_t bar, int c0, int c1, int c2, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
			   " [%0], [%1, {%3, %4, %5}], [%2], %6;"
			   :: "r"(dst), "l"(tm), "r"(bar), "r"(c0), "r"(c1), "r"(c2), "l"(pol) : "memory");
}
DEVI void tma_load_3d_mc(uint32_t dst, const CUtensorMap* tm, uint32_t bar, int c0, int c1, int c2, uint16_t mask,
						 uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster"
			   ".L2::cache_hint [%0], [%1, {%3, %4, %5}], [%2], %6, %7;"
			   :: "r"(dst), "l"(tm), "r"(bar), "r"(c0), "r"(c1), "r"(c2), "h"(mask), "l"(pol) : "memory");
}
DEVI void tma_load_4d(uint32_t dst, const CUtensorMap* tm, uint32_t bar, int c0, int c1, int c2, int c3,
					  uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
			   " [%0], [%1, {%3, %4, %5, %6}], [%2], %7;"
			   :: "r"(dst), "l"(tm), "r"(bar), "r"(c0), "r"(c1), "r"(c2), "r"(c3), "l"(pol) : "memory");
}

DEVI uint64_t make_desc(uint32_t addr) {
  uint64_t d = 0;
  d |= (uint64_t)((addr & 0x3FFFF) >> 4);
  d |= (uint64_t)1 << 16;
  d |= (uint64_t)(1024 >> 4) << 32;
  d |= (uint64_t)1 << 62;
  return d;
}

DEVI void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DEVI void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> DEVI void wgmma_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
template <int N> DEVI void fence_regs(float (&d)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(d[i]) :: "memory");
}

template <int N> DEVI void wgmma_bf16(float (&d)[N / 2], uint64_t da, uint64_t db);

DEVI void cluster_arrive() { asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory"); }
DEVI void cluster_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory"); }
DEVI void cluster_sync() { cluster_arrive(); cluster_wait(); }
DEVI void cluster_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
DEVI uint32_t mapa(uint32_t addr, uint32_t rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(addr), "r"(rank));
  return r;
}
DEVI uint32_t cluster_rank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
}
DEVI float4 ld_dsmem_v4(uint32_t addr) {
  float4 v;
  asm volatile("ld.shared::cluster.v4.f32 {%0, %1, %2, %3}, [%4];"
			   : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(addr) : "memory");
  return v;
}
DEVI void named_bar(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }

#include <cudaTypedefs.h>
#ifndef C12_TRE
#define C12_TRE 3
#endif
#define C12_BLK (1536 + (C12_TRE > 3 ? 32 : 16))
#ifndef C12_DBG
#define C12_DBG 0
#endif
static PFN_cuTensorMapEncodeTiled_v12000 cf_get_encode() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
	cudaDriverEntryPointQueryResult q;
	void* p = nullptr;
	cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q);
	fn = (PFN_cuTensorMapEncodeTiled_v12000)p;
  }
  return fn;
}
static int cf_xmap(CUtensorMap* tm, const void* x, int M, int K) {
  cuuint64_t gd[3] = {64, (cuuint64_t)M, (cuuint64_t)(K / 64)}, gs[2] = {(cuuint64_t)K * 2, 128};
  cuuint32_t bx[3] = {64, (cuuint32_t)M, 1}, es[3] = {1, 1, 1};
  return (int)cf_get_encode()(tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, const_cast<void*>(x), gd, gs, bx, es,
							  CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
							  CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}
template <int N> __device__ __forceinline__ void wgmma_rs(float (&d)[N / 2], const uint32_t (&a)[4], uint64_t db);

template <> __device__ __forceinline__ void wgmma_rs<8>(float (&d)[4], const uint32_t (&a)[4], uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %9, 0;\n"
	"wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 "
	"{%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, p, 1, 1, 0;\n}\n"
	: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
	: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));
}

template <> __device__ __forceinline__ void wgmma_rs<16>(float (&d)[8], const uint32_t (&a)[4], uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %13, 0;\n"
	"wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 "
	"{%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, p, 1, 1, 0;\n}\n"
	: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
	: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));
}

template <> __device__ __forceinline__ void wgmma_rs<32>(float (&d)[16], const uint32_t (&a)[4], uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\n"
	"wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "
	"{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, p, 1, 1, 0;\n}\n"
	: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
	: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));
}

DEVI uint64_t cf_gtimer() { uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
DEVI float4 cf_ld_relaxed_v4(const float* p) {
  float4 v;
  asm volatile("ld.relaxed.gpu.global.v4.f32 {%0, %1, %2, %3}, [%4];"
			   : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p) : "memory");
  return v;
}
DEVI void cf_st_relaxed_v4(float* p, float4 v) {
  asm volatile("st.relaxed.gpu.global.v4.f32 [%0], {%1, %2, %3, %4};"
			   :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
}
DEVI bool cf_pending(const float4& v) {
  return (__float_as_uint(v.x) == 0xFFFFFFFFu) | (__float_as_uint(v.y) == 0xFFFFFFFFu) |
		 (__float_as_uint(v.z) == 0xFFFFFFFFu) | (__float_as_uint(v.w) == 0xFFFFFFFFu);
}
DEVI uint4 cf_lds128(uint32_t a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
  return v;
}

DEVI uint32_t c12_pair(uint32_t m, uint32_t sel, uint32_t er) { return __byte_perm(m, 0x40404040u, sel) | (er & 0x87008700u); }
DEVI void c12_step(uint32_t (&a)[4], uint32_t m0, uint32_t m1, uint32_t e) {
  a[0] = c12_pair(m0, 0x4140, e);
  a[1] = c12_pair(m0, 0x4342, e << 4);
  a[2] = c12_pair(m1, 0x4140, e << 8);
  a[3] = c12_pair(m1, 0x4342, __funnelshift_l(e, e, 12));
}
DEVI void c12_patch(uint32_t (&a)[4][4], uint32_t v, int l) {
  const uint32_t idx = (((v >> 5) & 31u) == (uint32_t)l) ? ((v >> 1) & 15u) : 16u, sh = (v & 1u) * 16u;
  const uint32_t keep = ~(0xFFFFu << sh), val = (v >> 16) << sh;
#pragma unroll
  for (int kk = 0; kk < 4; ++kk)
#pragma unroll
	for (int j = 0; j < 4; ++j)
	  a[kk][j] = idx == (uint32_t)(kk * 4 + j) ? (a[kk][j] & keep) | val : a[kk][j];
}
DEVI uint4 c12_block_raw(uint32_t (&a)[4][4], uint32_t blk, int l) {
  const uint4 ml = cf_lds128(blk + l * 16), mh = cf_lds128(blk + 512 + l * 16), ev = cf_lds128(blk + 1024 + l * 16);
  const uint4 tr = cf_lds128(blk + 1536);
  c12_step(a[0], ml.x, ml.y, ev.x);
  c12_step(a[1], ml.z, ml.w, ev.y);
  c12_step(a[2], mh.x, mh.y, ev.z);
  c12_step(a[3], mh.z, mh.w, ev.w);
  return tr;
}
DEVI void c12_block(uint32_t (&a)[4][4], uint32_t blk, int l, bool valid = true) {
  const uint4 ml = cf_lds128(blk + l * 16), mh = cf_lds128(blk + 512 + l * 16), ev = cf_lds128(blk + 1024 + l * 16);
#ifdef CF_NOPATCH
  const uint4 tr = make_uint4(0u, 0u, 0u, 0u);
#else
  const uint4 tr = cf_lds128(blk + 1536);
#endif
  c12_step(a[0], ml.x, ml.y, ev.x);
  c12_step(a[1], ml.z, ml.w, ev.y);
  c12_step(a[2], mh.x, mh.y, ev.z);
  c12_step(a[3], mh.z, mh.w, ev.w);
  if (__any_sync(0xFFFFFFFFu, valid && tr.x != 0u)) {
	c12_patch(a, tr.y, l);
	if (tr.x > 1) c12_patch(a, tr.z, l);
	if (tr.x > 2) c12_patch(a, tr.w, l);
#if C12_TRE > 3
	if (tr.x > 3) {
	  const uint4 t2 = cf_lds128(blk + 1552);
	  c12_patch(a, t2.x, l);
	  if (tr.x > 4) c12_patch(a, t2.y, l);
	  if (tr.x > 5) c12_patch(a, t2.z, l);
	  if (tr.x > 6) c12_patch(a, t2.w, l);
	}
#endif
  }
}

__global__ void c12_decode_k(const uint8_t* __restrict__ cw, const float* __restrict__ scl, __nv_bfloat16* __restrict__ out,
							 int KC, int RB) {
  const int u = blockIdx.x, t = u / KC, kc = u % KC;
  const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
  const uint8_t* blk = cw + ((size_t)u * (RB / 16) + w) * C12_BLK;
  uint32_t a[4][4];
  {
	const uint4 ml = *reinterpret_cast<const uint4*>(blk + l * 16), mh = *reinterpret_cast<const uint4*>(blk + 512 + l * 16),
				ev = *reinterpret_cast<const uint4*>(blk + 1024 + l * 16), tr = *reinterpret_cast<const uint4*>(blk + 1536);
	c12_step(a[0], ml.x, ml.y, ev.x);
	c12_step(a[1], ml.z, ml.w, ev.y);
	c12_step(a[2], mh.x, mh.y, ev.z);
	c12_step(a[3], mh.z, mh.w, ev.w);
	if (tr.x) {
	  c12_patch(a, tr.y, l);
	  if (tr.x > 1) c12_patch(a, tr.z, l);
	  if (tr.x > 2) c12_patch(a, tr.w, l);
#if C12_TRE > 3
	  const uint4 t2 = *reinterpret_cast<const uint4*>(blk + 1552);
	  if (tr.x > 3) c12_patch(a, t2.x, l);
	  if (tr.x > 4) c12_patch(a, t2.y, l);
	  if (tr.x > 5) c12_patch(a, t2.z, l);
	  if (tr.x > 6) c12_patch(a, t2.w, l);
#endif
	}
  }
  const int K = KC * 64;
  const int r0 = t * RB + w * 16 + l / 4;
  const float s0 = scl[r0], s1 = scl[r0 + 8];
  for (int kk = 0; kk < 4; ++kk) {
	const int k0 = kc * 64 + kk * 16 + (l % 4) * 2;
	for (int j = 0; j < 4; ++j) {
	  const int r = r0 + (j & 1) * 8, k = k0 + (j >> 1) * 8;
	  const float sc = (j & 1) ? s1 : s0;
	  __nv_bfloat162 v = *reinterpret_cast<__nv_bfloat162*>(&a[kk][j]);
	  out[(size_t)r * K + k] = __float2bfloat16_rn(__bfloat162float(v.x) * sc);
	  out[(size_t)r * K + k + 1] = __float2bfloat16_rn(__bfloat162float(v.y) * sc);
	}
  }
}


template <typename... Args, typename... Act>
static cudaError_t pdl_launch(void (*kern)(Args...), dim3 grid, dim3 block, size_t smem, cudaStream_t st,
							  Act&&... args) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid;
  cfg.blockDim = block;
  cfg.dynamicSmemBytes = smem;
  cfg.stream = st;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  return cudaLaunchKernelEx(&cfg, kern, std::forward<Act>(args)...);
}
template <int MT, int CPS, int STAGES, int NACC, int HB, int NCW, bool XT>
__global__ void __launch_bounds__(128 * (1 + NCW), 1)
cflat_gemm(const uint8_t* __restrict__ cw, const __nv_bfloat16* __restrict__ xg, __nv_bfloat16* __restrict__ out,
		   float* __restrict__ ws, const float* __restrict__ scl, int M, int N, int LKC, int S, int H,
		   unsigned long long* dbg, const __grid_constant__ CUtensorMap tmx) {
#if !C12_DBG
  dbg = nullptr;
#endif
  static_assert(STAGES % NCW == 0, "STAGES must be a multiple of NCW");
  constexpr int UB = 4 * C12_BLK;
  constexpr int X_BYTES = CPS * MT * 128;
  constexpr int W_BYTES = CPS * UB;
  constexpr int STAGE_BYTES = (X_BYTES + W_BYTES + 1023) / 1024 * 1024;
  constexpr int PITCH = 64 + 4;
  constexpr int RED_BYTES = MT * PITCH * 4;
  constexpr int PSUM_BYTES = 64 * MT * 4;
  constexpr int F4 = MT / 8;
  extern __shared__ uint8_t smem_raw[];
  const uint32_t base = (smem_u32(smem_raw) + 1023) & ~1023u;
  uint8_t* base_ptr = smem_raw + (base - smem_u32(smem_raw));
  float* red = reinterpret_cast<float*>(base_ptr + STAGES * STAGE_BYTES);
  float4* psum = reinterpret_cast<float4*>(base_ptr + STAGES * STAGE_BYTES + RED_BYTES);
  constexpr int CMB_OFF = STAGES * STAGE_BYTES + RED_BYTES + PSUM_BYTES;
  constexpr int ZB_OFF = ((CMB_OFF + (NCW > 1 ? PSUM_BYTES : 0) + 1023) / 1024) * 1024;
  const uint32_t zb = base + ZB_OFF;
  const uint32_t bar_full = base + ZB_OFF + MT * 128;
  const uint32_t bar_empty = bar_full + STAGES * 8;

  const int tid = threadIdx.x, wg = tid >> 7;
  const int KC = 1 << LKC;
  const int t = blockIdx.x, kz = blockIdx.y;
  const int c = t * S + kz;
  const int u0 = (t << LKC) + (kz == 0 ? 0 : KC - (S - kz) * H);
  const int u1 = (t << LKC) + KC - (S - 1 - kz) * H;
  if (dbg && tid == 0) dbg[c * 8 + 0] = cf_gtimer();
  const int K = KC * 64;

  if (tid == 0) {
	for (int s = 0; s < STAGES; ++s) {
	  mbar_init(bar_full + 8 * s, XT ? 1 : 128 + 1);
	  mbar_init(bar_empty + 8 * s, 1);
	}
	asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
#ifdef CF_EARLY
	{
	  int u = u0, kc = u0 & (KC - 1);
	  for (int it = 0; it < STAGES && u < u1; ++it) {
		const int n = min(min(CPS, KC - kc), u1 - u);
		const uint32_t fb = bar_full + 8 * it, sx = base + it * STAGE_BYTES;
		if constexpr (XT) {
		  mbar_expect_tx(fb, n * (UB + M * 128));
		  bulk_load(sx + X_BYTES, cw + (size_t)u * UB, n * UB, fb, 0x12F0000000000000ull);
		  for (int j = 0; j < n; ++j) tma_load_3d(sx + j * MT * 128, &tmx, fb, 0, 0, kc + j, 0x14F0000000000000ull);
		} else {
		  mbar_expect_tx(fb, n * UB);
		  bulk_load(sx + X_BYTES, cw + (size_t)u * UB, n * UB, fb, 0x12F0000000000000ull);
		}
		u += n;
		kc += n;
		if (kc == KC) kc = 0;
	  }
	}
#endif
  }
  __syncthreads();

  if (wg == 0) {
	const uint64_t pw = 0x12F0000000000000ull;
	int u = u0, kc = u0 & (KC - 1);
	int s = 0, ph = 0, it = 0;
	if (tid == 0 && u < u1) {
	  const int n0 = min(min(CPS, KC - kc), u1 - u);
	  mbar_expect_tx(bar_full, XT ? n0 * (UB + M * 128) : n0 * UB);
	  bulk_load(base + X_BYTES, cw + (size_t)u * UB, n0 * UB, bar_full, pw);
	}
	asm volatile("griddepcontrol.wait;" ::: "memory");
	while (u < u1) {
	  const int n = min(min(CPS, KC - kc), u1 - u);
	  if (it >= STAGES) mbar_wait(bar_empty + 8 * s, ph ^ 1);
	  const uint32_t fb = bar_full + 8 * s;
	  const uint32_t sx = base + s * STAGE_BYTES;
#ifdef CF_EARLY
	  if (tid == 0 && it >= STAGES) {
#else
	  if (tid == 0) {
#endif
		if (dbg && it == 0) dbg[c * 8 + 3] = cf_gtimer();
		if constexpr (XT) {
		  if (it > 0) {
			mbar_expect_tx(fb, n * (UB + M * 128));
			bulk_load(sx + X_BYTES, cw + (size_t)u * UB, n * UB, fb, pw);
		  }
		  for (int j = 0; j < n; ++j) tma_load_3d(sx + j * MT * 128, &tmx, fb, 0, 0, kc + j, 0x14F0000000000000ull);
		} else if (it > 0) {
		  mbar_expect_tx(fb, n * UB);
		  bulk_load(sx + X_BYTES, cw + (size_t)u * UB, n * UB, fb, pw);
		}
	  }
	  if constexpr (!XT) {
		for (int e = tid; e < n * MT * 8; e += 128) {
		  const int j = e / (MT * 8), rem = e - j * (MT * 8), row = rem >> 3, c16 = rem & 7;
		  const __nv_bfloat16* src = xg + (size_t)(row < M ? row : 0) * K + (kc + j) * 64 + c16 * 8;
		  const uint32_t dst = sx + j * MT * 128 + row * 128 + ((c16 ^ (row & 7)) << 4);
		  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(row < M ? 16 : 0) : "memory");
		}
		asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(fb) : "memory");
	  }
	  u += n;
	  kc += n;
	  if (kc == KC) kc = 0;
	  ++it;
	  if (++s == STAGES) { s = 0; ph ^= 1; }
	}
	if (tid == 0) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
	if (kz == 0 && S > 1) {
	  const int nh = S - 1;
	  float4 sum[F4];
#pragma unroll
	  for (int i = 0; i < F4; ++i) sum[i] = make_float4(0.f, 0.f, 0.f, 0.f);
	  const float4 sent = make_float4(__uint_as_float(0xFFFFFFFFu), __uint_as_float(0xFFFFFFFFu),
									  __uint_as_float(0xFFFFFFFFu), __uint_as_float(0xFFFFFFFFu));
	  for (int h0 = 1; h0 <= nh; h0 += HB) {
		float4 v[HB][F4];
		uint32_t need = 0;
#pragma unroll
		for (int hb = 0; hb < HB; ++hb)
		  if (h0 + hb <= nh) need |= ((1u << F4) - 1u) << (hb * F4);
		while (need) {
#pragma unroll
		  for (int hb = 0; hb < HB; ++hb)
#pragma unroll
			for (int i = 0; i < F4; ++i)
			  if (need & (1u << (hb * F4 + i)))
				v[hb][i] = cf_ld_relaxed_v4(ws + (size_t)(c + h0 + hb) * (64 * MT) + (i * 128 + tid) * 4);
#pragma unroll
		  for (int hb = 0; hb < HB; ++hb)
#pragma unroll
			for (int i = 0; i < F4; ++i) {
			  const uint32_t bit = 1u << (hb * F4 + i);
			  if ((need & bit) && !cf_pending(v[hb][i])) {
				need &= ~bit;
				sum[i].x += v[hb][i].x; sum[i].y += v[hb][i].y; sum[i].z += v[hb][i].z; sum[i].w += v[hb][i].w;
				cf_st_relaxed_v4(ws + (size_t)(c + h0 + hb) * (64 * MT) + (i * 128 + tid) * 4, sent);
			  }
			}
		}
	  }
#pragma unroll
	  for (int i = 0; i < F4; ++i) psum[i * 128 + tid] = sum[i];
	  if (dbg && tid == 0) dbg[c * 8 + 4] = cf_gtimer();
	  named_bar(2, 256);
	}
  } else {
	const int cw_id = wg - 1;
	const int ct = tid - 128 * wg, w = ct >> 5, l = ct & 31;
	const int r = w * 16 + l / 4;
	float s0 = 0.f, s1 = 0.f;
	if (cw_id == 0 && kz == 0) { s0 = scl[t * 64 + r]; s1 = scl[t * 64 + r + 8]; }
	for (int i = tid - 128; i < MT * 8; i += 128 * NCW) *reinterpret_cast<uint4*>(base_ptr + ZB_OFF + i * 16) = make_uint4(0u, 0u, 0u, 0u);
	if constexpr (XT) {
	  for (int i = tid - 128; i < STAGES * CPS * (MT - M) * 8; i += 128 * NCW) {
		const int sj = i / ((MT - M) * 8), rem = i - sj * ((MT - M) * 8);
		const int ss = sj / CPS, j = sj - ss * CPS;
		*reinterpret_cast<uint4*>(base_ptr + ss * STAGE_BYTES + j * MT * 128 + M * 128 + rem * 16) = make_uint4(0u, 0u, 0u, 0u);
	  }
	}
	asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
	named_bar(1, 128 * NCW);
	float acc[NACC][MT / 2];
#pragma unroll
	for (int a = 0; a < NACC; ++a)
#pragma unroll
	  for (int i = 0; i < MT / 2; ++i) acc[a][i] = 0.f;
	const int nit = (u1 - u0 + CPS - 1) / CPS;
	for (int it = cw_id; it < nit; it += NCW) {
	  const int s = it % STAGES, ph = (it / STAGES) & 1;
	  const int n = min(CPS, u1 - u0 - it * CPS);
	  mbar_wait(bar_full + 8 * s, ph);
	  if (dbg && tid == 128 && it == 0) dbg[c * 8 + 1] = cf_gtimer();
	  const uint32_t sx = base + s * STAGE_BYTES;
	  const uint32_t sw = sx + X_BYTES;
#pragma unroll
	  for (int j = 0; j < CPS; ++j) {
		uint32_t a[4][4];
		c12_block(a, sw + j * UB + w * C12_BLK, l, j < n);
		wgmma_fence();
#pragma unroll
		for (int kk = 0; kk < 4; ++kk) {
		  const uint64_t db = make_desc((j < n ? sx + j * MT * 128 : zb) + kk * 32);
		  wgmma_rs<MT>(acc[(j * 4 + kk) % NACC], a[kk], db);
		}
	  }
	  wgmma_commit();
	  wgmma_wait<0>();
	  if (ct == 0) mbar_arrive(bar_empty + 8 * s);
	}
#pragma unroll
	for (int a = 0; a < NACC; ++a) fence_regs(acc[a]);
#pragma unroll
	for (int a = 1; a < NACC; ++a)
#pragma unroll
	  for (int i = 0; i < MT / 2; ++i) acc[0][i] += acc[a][i];
	if (NCW > 1) {
	  float4* cmb = reinterpret_cast<float4*>(base_ptr + CMB_OFF);
	  if (cw_id == 1) {
#pragma unroll
		for (int i = 0; i < F4; ++i) cmb[i * 128 + ct] = make_float4(acc[0][4 * i], acc[0][4 * i + 1], acc[0][4 * i + 2], acc[0][4 * i + 3]);
	  }
	  named_bar(4, 256);
	  if (cw_id == 0) {
#pragma unroll
		for (int i = 0; i < F4; ++i) {
		  const float4 p = cmb[i * 128 + ct];
		  acc[0][4 * i] += p.x; acc[0][4 * i + 1] += p.y; acc[0][4 * i + 2] += p.z; acc[0][4 * i + 3] += p.w;
		}
	  }
	}
	if (dbg && tid == 128) dbg[c * 8 + 2] = cf_gtimer();
	if (cw_id != 0) {
	} else if (kz != 0) {
	  float* slot = ws + (size_t)c * (64 * MT);
#pragma unroll
	  for (int i = 0; i < F4; ++i)
		cf_st_relaxed_v4(slot + (i * 128 + ct) * 4, make_float4(acc[0][4 * i], acc[0][4 * i + 1], acc[0][4 * i + 2], acc[0][4 * i + 3]));
	} else {
	  if (S > 1) {
		named_bar(2, 256);
#pragma unroll
		for (int i = 0; i < F4; ++i) {
		  const float4 p = psum[i * 128 + ct];
		  acc[0][4 * i] += p.x; acc[0][4 * i + 1] += p.y; acc[0][4 * i + 2] += p.z; acc[0][4 * i + 3] += p.w;
		}
	  }
#pragma unroll
	  for (int i = 0; i < MT / 8; ++i) {
		const int tk = i * 8 + (l % 4) * 2;
		red[tk * PITCH + r] = acc[0][4 * i + 0] * s0;
		red[(tk + 1) * PITCH + r] = acc[0][4 * i + 1] * s0;
		red[tk * PITCH + r + 8] = acc[0][4 * i + 2] * s1;
		red[(tk + 1) * PITCH + r + 8] = acc[0][4 * i + 3] * s1;
	  }
	  named_bar(5, 128);
	  const int mvalid = M < MT ? M : MT;
	  for (int i = ct; i < mvalid * 16; i += 128) {
		const int tt = i >> 4, r4 = (i & 15) * 4;
		const float4 v = *reinterpret_cast<const float4*>(red + tt * PITCH + r4);
		__nv_bfloat162 lo = __floats2bfloat162_rn(v.x, v.y), hi = __floats2bfloat162_rn(v.z, v.w);
		uint2 pk;
		pk.x = *reinterpret_cast<uint32_t*>(&lo);
		pk.y = *reinterpret_cast<uint32_t*>(&hi);
		*reinterpret_cast<uint2*>(out + (size_t)tt * N + t * 64 + r4) = pk;
	  }
	}
	if (dbg && tid == 128) dbg[c * 8 + 6] = cf_gtimer();
  }
}

template <int MT, int CPS, int STAGES, int NACC, int HB, int NCW, bool XT>
static int cflat_launch_t(const void* cw, const void* x, void* out, float* ws, const float* scl, int M, int N, int K,
						  int S, int H, unsigned long long* dbg, int query, cudaStream_t st) {
  constexpr int STAGE_BYTES = (CPS * MT * 128 + CPS * 4 * C12_BLK + 1023) / 1024 * 1024;
  constexpr int SMEM = 1024 + ((STAGES * STAGE_BYTES + MT * 68 * 4 + 64 * MT * 4 * (NCW > 1 ? 2 : 1) + 1023) / 1024) * 1024 +
					   MT * 128 + STAGES * 16;
  auto kern = cflat_gemm<MT, CPS, STAGES, NACC, HB, NCW, XT>;
  static int per_sm = -1;
  if (per_sm < 0) {
	if (SMEM > 227 * 1024 || cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM) != cudaSuccess) {
	  cudaGetLastError();
	  return -1;
	}
	int dev = 0, nsm = 0, b = 0;
	cudaGetDevice(&dev);
	cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
	cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b, kern, 128 * (1 + NCW), SMEM);
	per_sm = b * nsm;
  }
  if (M < 1 || M > MT || N % 64 != 0 || K % 64 != 0) return -3;
  const int KC = K / 64;
  int LKC = 0;
  while ((1 << LKC) < KC) ++LKC;
  if ((1 << LKC) != KC) return -2;
  if (S < 1 || (S - 1) * H >= KC || (S > 1 && H < 1)) return -4;
  const int G = (N / 64) * S;
  if (G > per_sm) return query ? 0 : -8;
  if (query) return G;
  CUtensorMap tmx;
  memset(&tmx, 0, sizeof(tmx));
  if (XT && cf_xmap(&tmx, x, M, K) != 0) return -9;
  pdl_launch(kern, dim3(N / 64, S), dim3(128 * (1 + NCW)), SMEM, st, (const uint8_t*)cw, (const __nv_bfloat16*)x,
			 (__nv_bfloat16*)out, ws, scl, M, N, LKC, S, H, dbg, tmx);
  cudaError_t e = cudaGetLastError();
  return e == cudaSuccess ? 0 : 1000 + (int)e;
}

#define CMMS_PRE 1
#define CMMS_PF 0
#define CMMS_MINSMEM (116 * 1024)

#ifndef RTR_EARLY
#define RTR_EARLY 1
#endif
#ifndef CMMS_ETRIG
#define CMMS_ETRIG 1
#endif
#define CMMS_EARLY_TRIG (RTR ? RTR_EARLY : CMMS_ETRIG)
struct CmRtr { const float* x; const float* w; float* part; int* cnt; };
template <int MT, int RB, int CPS, int STAGES, int NW, bool RTR>
struct CmLay {
  static constexpr int STAGE_BYTES = (CPS * MT * 128 + CPS * (RB / 16) * C12_BLK + 1023) / 1024 * 1024;
  static constexpr int RED_BYTES = NW * 16 * (MT + 1) * 4;
  static constexpr int MAIN_BYTES = STAGES * STAGE_BYTES > RED_BYTES ? STAGES * STAGE_BYTES : RED_BYTES;
  static constexpr int BAR_OFF = ((MAIN_BYTES + 15) / 16 * 16 + RB * 4 + 15) / 16 * 16;
  static constexpr int RBAR_OFF = BAR_OFF + STAGES * 16;
  static constexpr int EX_OFF = (RBAR_OFF + 24 + 127) / 128 * 128;
  static constexpr int R_OFF = (EX_OFF + 1024 + 1023) / 1024 * 1024;
  static constexpr int END = RTR ? R_OFF + 81920 : RBAR_OFF;
  static constexpr int SMEM = 1024 + END > CMMS_MINSMEM ? 1024 + END : CMMS_MINSMEM;
};
template <class L>
DEVI void cm_router(uint8_t* bp, uint32_t bar_rw, uint32_t bar_rx, const CmRtr& rr, int M, int rb, int warp, int l) {
  mbar_wait(bar_rw, 0);
  mbar_wait(bar_rx, 0);
  const float4* ws = reinterpret_cast<const float4*>(bp + L::R_OFF);
  const float4* xs = ws + 32 * 128;
  const int wig = warp & 1, g = warp >> 1;
  float v[64];
#pragma unroll
  for (int i = 0; i < 64; ++i) v[i] = 0.f;
#pragma unroll
  for (int c = 0; c < 2; ++c) {
	const int q = c * 64 + wig * 32 + l;
	float4 xv[8];
#pragma unroll
	for (int t = 0; t < 8; ++t) xv[t] = xs[t * 128 + q];
#pragma unroll
	for (int e = 0; e < 8; ++e) {
	  const float4 wv = ws[(g * 8 + e) * 128 + q];
#pragma unroll
	  for (int t = 0; t < 8; ++t) v[e * 8 + t] += wv.x * xv[t].x + wv.y * xv[t].y + wv.z * xv[t].z + wv.w * xv[t].w;
	}
  }
#pragma unroll
  for (int o = 16, n = 32; o; o >>= 1, n >>= 1) {
	const bool up = l & o;
#pragma unroll
	for (int i = 0; i < 32; ++i) {
	  if (i < n) {
		const float send = up ? v[i] : v[i + n];
		const float keep = up ? v[i + n] : v[i];
		v[i] = keep + __shfl_xor_sync(0xffffffffu, send, o);
	  }
	}
  }
  float* ex = reinterpret_cast<float*>(bp + L::EX_OFF) + g * 64 + 2 * l;
  if (wig) {
	ex[0] = v[0];
	ex[1] = v[1];
	asm volatile("bar.arrive 4, 256;" ::: "memory");
	return;
  }
  named_bar(4, 256);
  const int e = (rb >> 4) * 32 + g * 8 + (l >> 2), t = 2 * (l & 3), s = rb & 15;
  if (t < M) rr.part[((size_t)s * M + t) * 256 + e] = v[0] + ex[0];
  if (t + 1 < M) rr.part[((size_t)s * M + t + 1) * 256 + e] = v[1] + ex[1];
#if RTR_EARLY
  __syncwarp();
  if (l == 0) {
	__threadfence();
	atomicAdd(rr.cnt, 1);
  }
#else
  __syncwarp();
  if (l == 0) mbar_arrive(bar_rx + 8);
#endif
}
DEVI void cm_ldsm_x2(uint32_t (&r)[2], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];" : "=r"(r[0]), "=r"(r[1]) : "r"(addr));
}
DEVI void cm_mma(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
			   "{%0, %1, %2, %3};"
			   : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
			   : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
template <int MT, int RB, int CPS, int STAGES, int NW, bool XT, bool RTR = false>
__global__ void __launch_bounds__(RTR ? 512 : 32 * (NW + 4), 1)
cmms_gemm(const uint8_t* __restrict__ cw, const __nv_bfloat16* __restrict__ xg, __nv_bfloat16* __restrict__ out,
		  const float* __restrict__ scl, int M, int N, int KC, unsigned long long* dbg,
		  const __grid_constant__ CUtensorMap tmx, const CmRtr rr) {
  using L = CmLay<MT, RB, CPS, STAGES, NW, RTR>;
  static_assert(!RTR || (MT == 8 && RB == 32 && NW == 8 && !XT), "router instance");
#if !C12_DBG
  dbg = nullptr;
#endif
  constexpr int RT = RB / 16;
  constexpr int NTT = MT / 8;
  constexpr int X_BYTES = CPS * MT * 128;
  constexpr int W_BYTES = CPS * RT * C12_BLK;
  constexpr int STAGE_BYTES = (X_BYTES + W_BYTES + 1023) / 1024 * 1024;
  constexpr int NB = CPS * RT;
  constexpr int NT = 32 * (NW + 4);
  static_assert(NW % RT == 0 && NB % NW == 0, "warps must split the stage's blocks evenly, one row block each");
  constexpr int BPW = NB / NW;
  constexpr int JS = NW / RT;
  constexpr int RP = MT + 1;
  constexpr int RED_BYTES = NW * 16 * RP * 4;
  constexpr int MAIN_BYTES = STAGES * STAGE_BYTES > RED_BYTES ? STAGES * STAGE_BYTES : RED_BYTES;
  constexpr int SCS_OFF = (MAIN_BYTES + 15) / 16 * 16;
  constexpr int BAR_OFF = (SCS_OFF + RB * 4 + 15) / 16 * 16;

  extern __shared__ uint8_t smem_raw[];
  const uint32_t base = (smem_u32(smem_raw) + 1023) & ~1023u;
  uint8_t* base_ptr = smem_raw + (base - smem_u32(smem_raw));
  const uint32_t bar_full = base + BAR_OFF;
  const uint32_t bar_empty = bar_full + STAGES * 8;
  const uint32_t bar_rw = bar_empty + STAGES * 8, bar_rx = bar_rw + 8;
  float* scs = reinterpret_cast<float*>(base_ptr + SCS_OFF);
  const int tid = threadIdx.x, warp = tid / 32, l = tid & 31;
  const int rb = blockIdx.x, row0 = rb * RB;
  const int nk = KC / CPS;
  const int K = KC * 64;

  if (dbg && tid == 0) dbg[rb * 8] = cf_gtimer();
  if (tid == 0) {
	for (int s = 0; s < STAGES; ++s) {
	  mbar_init(bar_full + 8 * s, XT ? 1 : 128 + 1);
	  mbar_init(bar_empty + 8 * s, NW);
	}
	if (RTR) {
	  mbar_init(bar_rw, 1);
	  mbar_init(bar_rx, 1);
	  mbar_init(bar_rx + 8, 4);
	}
	asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();

  if (warp >= NW) {
	const int pt = tid - 32 * NW;
	const uint64_t pw = 0x12F0000000000000ull;
	const uint8_t* wbase = cw + (size_t)rb * KC * RT * C12_BLK;
	const float sc = (pt < RB) ? scl[row0 + pt] : 0.f;
	const int pre = min(nk, min(STAGES, CMMS_PRE));
	if (pt == 0) {
	  if (RTR) {
		mbar_expect_tx(bar_rw, 32 * 2048);
		for (int e = 0; e < 32; ++e)
		  bulk_load(base + L::R_OFF + e * 2048, rr.w + (size_t)((rb >> 4) * 32 + e) * 8192 + (rb & 15) * 512, 2048, bar_rw, pw);
	  }
	  for (int it = 0; it < pre; ++it) {
		const uint32_t fb = bar_full + 8 * it;
		mbar_expect_tx(fb, XT ? W_BYTES + CPS * M * 128 : W_BYTES);
		bulk_load(base + it * STAGE_BYTES + X_BYTES, wbase + (size_t)it * W_BYTES, W_BYTES, fb, pw);
	  }
	  for (int it = pre; it < min(nk, pre + CMMS_PF); ++it)
		asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(wbase + (size_t)it * W_BYTES), "r"((unsigned)W_BYTES) : "memory");
	}
	asm volatile("griddepcontrol.wait;" ::: "memory");
	if (CMMS_EARLY_TRIG && pt == 0) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
	if (RTR && pt == 0) {
	  mbar_expect_tx(bar_rx, M * 2048);
	  for (int t = 0; t < M; ++t)
		bulk_load(base + L::R_OFF + 65536 + t * 2048, rr.x + (size_t)t * 8192 + (rb & 15) * 512, 2048, bar_rx, 0x1000000000000000ull);
	}
	for (int it = 0; it < nk; ++it) {
	  const int s = it % STAGES;
	  if (it >= STAGES) mbar_wait(bar_empty + 8 * s, ((it / STAGES) - 1) & 1);
	  const uint32_t fb = bar_full + 8 * s;
	  const uint32_t sx = base + s * STAGE_BYTES;
	  const int kc = it * CPS;
	  if (pt == 0) {
		if (dbg && it == 0) dbg[rb * 8 + 3] = cf_gtimer();
		if constexpr (XT) {
		  if (it >= pre) {
			mbar_expect_tx(fb, W_BYTES + CPS * M * 128);
			bulk_load(sx + X_BYTES, wbase + (size_t)it * W_BYTES, W_BYTES, fb, pw);
		  }
		  for (int j = 0; j < CPS; ++j) tma_load_3d(sx + j * MT * 128, &tmx, fb, 0, 0, kc + j, 0x14F0000000000000ull);
		} else if (it >= pre) {
		  mbar_expect_tx(fb, W_BYTES);
		  bulk_load(sx + X_BYTES, wbase + (size_t)it * W_BYTES, W_BYTES, fb, pw);
		}
	  }
	  if constexpr (!XT) {
		for (int e = pt; e < CPS * MT * 8; e += 128) {
		  const int j = e / (MT * 8), rem = e - j * (MT * 8), row = rem >> 3, c16 = rem & 7;
		  const __nv_bfloat16* src = xg + (size_t)(row < M ? row : 0) * K + (kc + j) * 64 + c16 * 8;
		  const uint32_t dst = sx + j * MT * 128 + row * 128 + ((c16 ^ (row & 7)) << 4);
		  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(row < M ? 16 : 0) : "memory");
		}
		asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(fb) : "memory");
	  }
	}
	if (RTR && !RTR_EARLY && pt == 0) {
	  mbar_wait(bar_rx + 8, 0);
	  __threadfence();
	  atomicAdd(rr.cnt, 1);
	}
	if (pt == 0 && !CMMS_EARLY_TRIG) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
	if (pt < RB) scs[pt] = sc;
	named_bar(1, NT);
	named_bar(2, NT);
  } else {
	float acc[NTT][4];
#pragma unroll
	for (int t = 0; t < NTT; ++t)
#pragma unroll
	  for (int i = 0; i < 4; ++i) acc[t][i] = 0.f;
	const int rt = warp % RT, jw = warp / RT;
	const int btok = l & 7, bhalf = (l >> 3) & 1;
	if constexpr (XT) {
	  for (int i = tid; i < STAGES * CPS * (MT - M) * 8; i += 32 * NW) {
		const int sj = i / ((MT - M) * 8), rem = i - sj * ((MT - M) * 8);
		const int ss = sj / CPS, j = sj - ss * CPS;
		*reinterpret_cast<uint4*>(base_ptr + ss * STAGE_BYTES + j * MT * 128 + M * 128 + rem * 16) = make_uint4(0u, 0u, 0u, 0u);
	  }
	  named_bar(3, 32 * NW);
	}
	for (int it = 0; it < nk; ++it) {
	  const int s = it % STAGES;
	  if constexpr (RTR) if (it == 0) cm_router<L>(base_ptr, bar_rw, bar_rx, rr, M, rb, warp, l);
	  mbar_wait(bar_full + 8 * s, (it / STAGES) & 1);
	  if (dbg && it == 0 && tid == 0) dbg[rb * 8 + 1] = cf_gtimer();
	  const uint32_t sx = base + s * STAGE_BYTES;
	  const uint32_t sw = sx + X_BYTES;
#pragma unroll
	  for (int i = 0; i < BPW; ++i) {
		const int j = jw + i * JS;
		uint32_t b[4][NTT][2];
#pragma unroll
		for (int kk = 0; kk < 4; ++kk)
#pragma unroll
		  for (int t = 0; t < NTT; ++t)
			cm_ldsm_x2(b[kk][t], sx + j * MT * 128 + (t * 8 + btok) * 128 + (((2 * kk + bhalf) ^ btok) << 4));
		uint32_t a[4][4];
#if C12_TRE > 3
		const uint32_t blk = sw + (j * RT + rt) * C12_BLK;
		const uint4 tr = c12_block_raw(a, blk, l);
#else
		const uint4 tr = c12_block_raw(a, sw + (j * RT + rt) * C12_BLK, l);
#endif
#pragma unroll
		for (int kk = 0; kk < 4; ++kk)
#pragma unroll
		  for (int t = 0; t < NTT; ++t) cm_mma(acc[t], a[kk], b[kk][t]);
		if (__any_sync(0xFFFFFFFFu, tr.x != 0u)) {
#if C12_TRE > 3
		  const uint4 t2 = cf_lds128(blk + 1552);
		  for (int q = 0; q < (int)tr.x && q < C12_TRE; ++q) {
			const uint32_t v = q == 0 ? tr.y : q == 1 ? tr.z : q == 2 ? tr.w : q == 3 ? t2.x : q == 4 ? t2.y : q == 5 ? t2.z : t2.w;
#else
		  for (int q = 0; q < (int)tr.x; ++q) {
			const uint32_t v = q == 0 ? tr.y : (q == 1 ? tr.z : tr.w);
#endif
			const bool mine = ((v >> 5) & 31u) == (uint32_t)l;
			const uint32_t kq = (v >> 3) & 3u, jq = (v >> 1) & 3u, sh = (v & 1u) * 16u;
#pragma unroll
			for (int kk = 0; kk < 4; ++kk) {
			  if (kq != (uint32_t)kk) continue;
			  uint32_t an[4], ap[4];
#pragma unroll
			  for (int jj = 0; jj < 4; ++jj) {
				const bool hit = mine && jq == (uint32_t)jj;
				an[jj] = hit ? (0xC000u << sh) : 0u;
				ap[jj] = hit ? ((v >> 16) << sh) : 0u;
			  }
#pragma unroll
			  for (int t = 0; t < NTT; ++t) {
				cm_mma(acc[t], an, b[kk][t]);
				cm_mma(acc[t], ap, b[kk][t]);
			  }
			}
		  }
		}
	  }
	  __syncwarp();
	  if (l == 0) mbar_arrive(bar_empty + 8 * s);
	}
	if (dbg && tid == 0) dbg[rb * 8 + 2] = cf_gtimer();
	float* red = reinterpret_cast<float*>(base_ptr);
	named_bar(1, NT);
#pragma unroll
	for (int t = 0; t < NTT; ++t) {
	  const int rr = l / 4, tt = t * 8 + 2 * (l % 4);
	  float* p = red + (warp * 16 + rr) * RP + tt;
	  p[0] = acc[t][0];
	  p[1] = acc[t][1];
	  p[8 * RP] = acc[t][2];
	  p[8 * RP + 1] = acc[t][3];
	}
	named_bar(2, NT);
  }
  {
	const float* red = reinterpret_cast<const float*>(base_ptr);
	for (int i = tid; i < RB * M; i += NT) {
	  const int rr = i % RB, tt = i / RB, r16 = rr & 15, rtt = rr >> 4;
	  float v = 0.f;
#pragma unroll
	  for (int q = 0; q < JS; ++q) v += red[((q * RT + rtt) * 16 + r16) * RP + tt];
	  out[(size_t)tt * N + row0 + rr] = __float2bfloat16_rn(v * scs[rr]);
	}
  }
  if (dbg && tid == 0) dbg[rb * 8 + 6] = cf_gtimer();
}

template <int MT, int RB, int CPS, int STAGES, int NW, bool XT, bool RTR = false>
static int cmms_launch_t(const void* cw, const void* x, void* out, const float* scl, int M, int N, int K,
						 unsigned long long* dbg, int query, cudaStream_t st, CmRtr rr = CmRtr{}) {
  constexpr int RT = RB / 16;
  constexpr int STAGE_BYTES = (CPS * MT * 128 + CPS * RT * C12_BLK + 1023) / 1024 * 1024;
  constexpr int RED_BYTES = NW * 16 * (MT + 1) * 4;
  constexpr int MAIN_BYTES = STAGES * STAGE_BYTES > RED_BYTES ? STAGES * STAGE_BYTES : RED_BYTES;
  constexpr int SMEM0 = 1024 + ((MAIN_BYTES + 15) / 16 * 16 + RB * 4 + 15) / 16 * 16 + STAGES * 16;
  constexpr int SMEM = CmLay<MT, RB, CPS, STAGES, NW, RTR>::SMEM;
  static_assert(RTR || SMEM == (SMEM0 > CMMS_MINSMEM ? SMEM0 : CMMS_MINSMEM), "layout");
  auto kern = cmms_gemm<MT, RB, CPS, STAGES, NW, XT, RTR>;
  static bool init = false;
  if (!init) {
	if (SMEM > 227 * 1024 || cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM) != cudaSuccess) {
	  cudaGetLastError();
	  return -1;
	}
	init = true;
  }
  if (M < 1 || M > MT || N % RB != 0 || K % 64 != 0 || (K / 64) % CPS != 0) return -3;
  if (query) return N / RB;
  CUtensorMap tmx;
  memset(&tmx, 0, sizeof(tmx));
  if (XT && cf_xmap(&tmx, x, M, K) != 0) return -9;
  pdl_launch(kern, dim3(N / RB), dim3(32 * (NW + 4)), SMEM, st, (const uint8_t*)cw, (const __nv_bfloat16*)x,
			 (__nv_bfloat16*)out, scl, M, N, K / 64, dbg, tmx, rr);
  cudaError_t e = cudaGetLastError();
  return e == cudaSuccess ? 0 : 1000 + (int)e;
}

void c12_decode(const void* cw, const float* scl, void* out, int N, int K, int RB, cudaStream_t st) {
  const int KC = K / 64;
  c12_decode_k<<<(N / RB) * KC, 2 * RB, 0, st>>>((const uint8_t*)cw, scl, (__nv_bfloat16*)out, KC, RB);
}
int cflat_run(int cfg_id, const void* cw, const void* x, void* out, float* ws, const float* scl, int M, int N, int K,
			  int S, int H, unsigned long long* dbg, int query, cudaStream_t st) {
  switch (cfg_id) {
	case 0: return cflat_launch_t<8, 4, 4, 4, 4, 2, false>(cw, x, out, ws, scl, M, N, K, S, H, dbg, query, st);
	case 1: return cflat_launch_t<8, 4, 4, 4, 4, 2, true>(cw, x, out, ws, scl, M, N, K, S, H, dbg, query, st);
	case 2: return cflat_launch_t<16, 4, 4, 4, 4, 2, true>(cw, x, out, ws, scl, M, N, K, S, H, dbg, query, st);
	case 3: return cflat_launch_t<32, 2, 8, 2, 4, 2, true>(cw, x, out, ws, scl, M, N, K, S, H, dbg, query, st);
	case 4: return cflat_launch_t<32, 4, 4, 2, 4, 2, true>(cw, x, out, ws, scl, M, N, K, S, H, dbg, query, st);
	case 5: return cflat_launch_t<16, 2, 8, 4, 4, 2, true>(cw, x, out, ws, scl, M, N, K, S, H, dbg, query, st);
	default: return -100;
  }
}
int cmms_run(int cfg_id, const void* cw, const void* x, void* out, const float* scl, int M, int N, int K,
			 unsigned long long* dbg, int query, cudaStream_t st) {
  switch (cfg_id) {
	case 0: return cmms_launch_t<8, 32, 4, 6, 8, false>(cw, x, out, scl, M, N, K, dbg, query, st);
	case 1: return cmms_launch_t<16, 32, 8, 3, 16, true>(cw, x, out, scl, M, N, K, dbg, query, st);
	case 2: return cmms_launch_t<16, 32, 4, 6, 8, true>(cw, x, out, scl, M, N, K, dbg, query, st);
	default: return -100;
  }
}

template <int MT, int CPS, int STAGES>
__global__ void __launch_bounds__(384, 1)
cbig_gemm(const uint8_t* __restrict__ cw, __nv_bfloat16* __restrict__ out, float* __restrict__ ws,
		  const float* __restrict__ scl, int M, int N, int KC, int S, unsigned long long* dbg,
		  const __grid_constant__ CUtensorMap tmx) {
  constexpr int UB = 4 * C12_BLK;
  constexpr int X_BYTES = CPS * MT * 128;
  constexpr int W_BYTES = 2 * CPS * UB;
  constexpr int STAGE_BYTES = (X_BYTES + W_BYTES + 1023) / 1024 * 1024;
  constexpr int F4 = MT / 8;
  constexpr int RP = 17;
  constexpr int ZB_OFF = STAGES * STAGE_BYTES;
  constexpr int BAR_OFF = ZB_OFF + MT * 128;
  static_assert(MT * 68 * 4 + 8 * F4 * 32 * 16 <= STAGES * STAGE_BYTES, "epilogue buffers reuse the stages");
  extern __shared__ uint8_t smem_raw[];
  const uint32_t base = (smem_u32(smem_raw) + 1023) & ~1023u;
  uint8_t* base_ptr = smem_raw + (base - smem_u32(smem_raw));
  const uint32_t zb = base + ZB_OFF;
  const uint32_t bar_full = base + BAR_OFF;
  const uint32_t bar_empty = bar_full + STAGES * 8;
  const int tid = threadIdx.x, wg = tid >> 7;
  const int T = blockIdx.x, kz = blockIdx.y, c = T * S + kz;
  const int k0 = (kz * KC) / S, k1 = ((kz + 1) * KC) / S;
  const int nit = (k1 - k0 + CPS - 1) / CPS;
  if (dbg && tid == 0) dbg[c * 8 + 0] = cf_gtimer();
  if (tid == 0) {
	for (int s = 0; s < STAGES; ++s) {
	  mbar_init(bar_full + 8 * s, 1);
	  mbar_init(bar_empty + 8 * s, 2);
	}
	asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  float acc[MT / 2];
#pragma unroll
  for (int i = 0; i < MT / 2; ++i) acc[i] = 0.f;
  const int ct = tid - 128 * wg, w = ct >> 5, l = ct & 31;
  const int gw = wg >= 1 ? (wg - 1) * 4 + w : -1;
  float s0 = 0.f, s1 = 0.f;
  if (wg == 0) {
	if (tid == 0) {
	  const uint64_t pw = 0x12F0000000000000ull;
	  for (int it = 0; it < nit; ++it) {
		const int s = it % STAGES;
		if (it >= STAGES) mbar_wait(bar_empty + 8 * s, ((it / STAGES) - 1) & 1);
		const uint32_t fb = bar_full + 8 * s;
		const uint32_t sx = base + s * STAGE_BYTES;
		const int kc = k0 + it * CPS, n = min(CPS, k1 - kc);
		if (dbg && it == 0) dbg[c * 8 + 3] = cf_gtimer();
		mbar_expect_tx(fb, n * (2 * UB + M * 128));
		bulk_load(sx + X_BYTES, cw + ((size_t)(2 * T) * KC + kc) * UB, n * UB, fb, pw);
		bulk_load(sx + X_BYTES + CPS * UB, cw + ((size_t)(2 * T + 1) * KC + kc) * UB, n * UB, fb, pw);
		for (int j = 0; j < n; ++j) tma_load_3d(sx + j * MT * 128, &tmx, fb, 0, 0, kc + j, 0x14F0000000000000ull);
	  }
	}
  } else {
	const int h = wg - 1;
	const int r = gw * 16 + l / 4;
	s0 = scl[T * 128 + r];
	s1 = scl[T * 128 + r + 8];
	for (int i = tid - 128; i < MT * 8; i += 256) *reinterpret_cast<uint4*>(base_ptr + ZB_OFF + i * 16) = make_uint4(0u, 0u, 0u, 0u);
	for (int i = tid - 128; i < STAGES * CPS * (MT - M) * 8; i += 256) {
	  const int sj = i / ((MT - M) * 8), rem = i - sj * ((MT - M) * 8);
	  const int ss = sj / CPS, j = sj - ss * CPS;
	  *reinterpret_cast<uint4*>(base_ptr + ss * STAGE_BYTES + j * MT * 128 + M * 128 + rem * 16) = make_uint4(0u, 0u, 0u, 0u);
	}
	asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
	named_bar(1, 256);
	auto wsrc = [&](int it) { return base + (it % STAGES) * STAGE_BYTES + X_BYTES + h * CPS * UB + w * C12_BLK; };
	auto nof = [&](int it) { return min(CPS, k1 - k0 - it * CPS); };
	auto body = [&](int it, uint32_t (&ac)[4][4], uint32_t (&anx)[4][4]) {
	  const int s = it % STAGES, n = nof(it);
	  const uint32_t sx = base + s * STAGE_BYTES;
	  wgmma_fence();
#pragma unroll
	  for (int kk = 0; kk < 4; ++kk) wgmma_rs<MT>(acc, ac[kk], make_desc(sx + kk * 32));
#pragma unroll
	  for (int j = 1; j < CPS; ++j) {
		uint32_t a[4][4];
		c12_block(a, wsrc(it) + j * UB, l, j < n);
		wgmma_fence();
#pragma unroll
		for (int kk = 0; kk < 4; ++kk) wgmma_rs<MT>(acc, a[kk], make_desc((j < n ? sx + j * MT * 128 : zb) + kk * 32));
	  }
	  wgmma_commit();
	  if (it + 1 < nit) {
		mbar_wait(bar_full + 8 * ((it + 1) % STAGES), ((it + 1) / STAGES) & 1);
		c12_block(anx, wsrc(it + 1), l, true);
	  }
	  wgmma_wait<0>();
	  if (ct == 0) mbar_arrive(bar_empty + 8 * s);
	};
	uint32_t ae[4][4], ao[4][4];
	mbar_wait(bar_full, 0);
	if (dbg && tid == 128) dbg[c * 8 + 1] = cf_gtimer();
	c12_block(ae, wsrc(0), l, true);
	for (int it = 0; it < nit; it += 2) {
	  body(it, ae, ao);
	  if (it + 1 < nit) body(it + 1, ao, ae);
	}
	fence_regs(acc);
	if (dbg && tid == 128) dbg[c * 8 + 2] = cf_gtimer();
  }
  const int spw = 8 / S;
  const bool mine = gw >= 0 && gw / spw == kz;
  __syncthreads();
  if (dbg && tid == 128) dbg[c * 8 + 4] = cf_gtimer();
  float4* part = reinterpret_cast<float4*>(base_ptr);
  float* red = reinterpret_cast<float*>(base_ptr + 8 * F4 * 32 * 16);
  if (gw >= 0 && S > 1) {
#pragma unroll
	for (int i = 0; i < F4; ++i) part[(gw * F4 + i) * 32 + l] = make_float4(acc[4 * i], acc[4 * i + 1], acc[4 * i + 2], acc[4 * i + 3]);
  }
  if (S > 1) {
	cluster_sync();
	if (dbg && tid == 128) dbg[c * 8 + 5] = cf_gtimer();
	if (mine) {
	  const uint32_t mine_addr = smem_u32(part + gw * F4 * 32 + l);
	  for (int zz = 0; zz < S; ++zz) {
		if (zz == kz) continue;
		const uint32_t pa = mapa(mine_addr, (uint32_t)zz);
		float4 v[F4];
#pragma unroll
		for (int i = 0; i < F4; ++i) v[i] = ld_dsmem_v4(pa + i * 32 * 16);
#pragma unroll
		for (int i = 0; i < F4; ++i) {
		  acc[4 * i] += v[i].x; acc[4 * i + 1] += v[i].y; acc[4 * i + 2] += v[i].z; acc[4 * i + 3] += v[i].w;
		}
	  }
	}
	cluster_sync();
	if (dbg && tid == 128) dbg[c * 8 + 7] = cf_gtimer();
  }
  uint32_t* ot = reinterpret_cast<uint32_t*>(red);
  if (mine) {
	const int g = l / 4, q2 = (l % 4) * 2;
#pragma unroll
	for (int i = 0; i < F4; ++i) {
	  const int tk = i * 8 + q2;
	  __nv_bfloat162 v0 = __floats2bfloat162_rn(acc[4 * i] * s0, acc[4 * i + 2] * s1);
	  __nv_bfloat162 v1 = __floats2bfloat162_rn(acc[4 * i + 1] * s0, acc[4 * i + 3] * s1);
	  ot[tk * 68 + gw * 8 + g] = *reinterpret_cast<uint32_t*>(&v0);
	  ot[(tk + 1) * 68 + gw * 8 + g] = *reinterpret_cast<uint32_t*>(&v1);
	}
  }
  __syncthreads();
  {
	const int lpt = 32 / S;
	for (int it = tid; it < M * lpt; it += 384) {
	  const int tk = it / lpt, li = it - tk * lpt;
	  const int rr4 = kz * lpt + li;
	  const int gwq = rr4 >> 2, sub = rr4 & 3;
	  const uint4 v = *reinterpret_cast<const uint4*>(ot + tk * 68 + gwq * 8 + (sub & 1) * 4);
	  const uint32_t sel = (sub >> 1) ? 0x7632u : 0x5410u;
	  uint2 pk;
	  pk.x = __byte_perm(v.x, v.y, sel);
	  pk.y = __byte_perm(v.z, v.w, sel);
	  *reinterpret_cast<uint2*>(out + (size_t)tk * N + T * 128 + rr4 * 4) = pk;
	}
  }
  if (dbg && tid == 128) dbg[c * 8 + 6] = cf_gtimer();
}

template <int MT, int CPS, int STAGES>
static int cbig_launch_t(const void* cw, const void* x, void* out, float* ws, const float* scl, int M, int N, int K,
						 int S, unsigned long long* dbg, int query, cudaStream_t st) {
  constexpr int STAGE_BYTES = (CPS * MT * 128 + 2 * CPS * 4 * C12_BLK + 1023) / 1024 * 1024;
  constexpr int SMEM = 1024 + STAGES * STAGE_BYTES + MT * 128 + STAGES * 16;
  auto kern = cbig_gemm<MT, CPS, STAGES>;
  static int per_sm = -1;
  if (per_sm < 0) {
	if (SMEM > 227 * 1024 || cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM) != cudaSuccess) {
	  cudaGetLastError();
	  return -1;
	}
	int dev = 0, nsm = 0, b = 0;
	cudaGetDevice(&dev);
	cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
	cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b, kern, 384, SMEM);
	per_sm = b * nsm;
  }
  if (M < 1 || M > MT || N % 128 != 0 || K % 64 != 0) return -3;
  if (S < 1 || S > 8 || 8 % S != 0 || (K / 64) < S) return -4;
  CUtensorMap tmx;
  memset(&tmx, 0, sizeof(tmx));
  if (!query && cf_xmap(&tmx, x, M, K) != 0) return -9;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(N / 128, S);
  cfg.blockDim = dim3(384);
  cfg.dynamicSmemBytes = SMEM;
  cfg.stream = st;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = 1;
  attr[0].val.clusterDim.y = S;
  attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = S > 1 ? 1 : 0;
  if (query) {
	if (S == 1) return N / 128;
	int nc = 0;
	cudaError_t e = cudaOccupancyMaxActiveClusters(&nc, kern, &cfg);
	if (e != cudaSuccess) { cudaGetLastError(); return 0; }
	return nc > 0 ? N / 128 * S : 0;
  }
  (void)per_sm;
  cudaError_t e = cudaLaunchKernelEx(&cfg, kern, (const uint8_t*)cw, (__nv_bfloat16*)out, ws, scl, M, N, K / 64, S, dbg, tmx);
  return e == cudaSuccess ? 0 : 1000 + (int)e;
}
int cbig_run(int cfg_id, const void* cw, const void* x, void* out, float* ws, const float* scl, int M, int N, int K,
			 int S, unsigned long long* dbg, int query, cudaStream_t st) {
  switch (cfg_id) {

	default: return -100;
  }
}

int cmms_run_r(const void* cw, const void* x, void* out, const float* scl, int M, int N, int K, const float* rx,
			   const float* rw, float* rp, int* rc, cudaStream_t st) {
  if (M < 5 || M > 8 || N != 4096 || K != 8192) return -50;
  return cmms_launch_t<8, 32, 4, 6, 8, false, true>(cw, x, out, scl, M, N, K, nullptr, 0, st, CmRtr{rx, rw, rp, rc});
}
"""
C12_CPP = r"""#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

int cflat_run(int cfg_id, const void* cw, const void* x, void* out, float* ws, const float* scl, int M, int N, int K,
			  int S, int H, unsigned long long* dbg, int query, cudaStream_t st);
int cmms_run(int cfg_id, const void* cw, const void* x, void* out, const float* scl, int M, int N, int K,
			 unsigned long long* dbg, int query, cudaStream_t st);
void c12_decode(const void* cw, const float* scl, void* out, int N, int K, int RB, cudaStream_t st);
int64_t cfrun(int64_t cfg_id, torch::Tensor cw, torch::Tensor x, torch::Tensor out, torch::Tensor ws, torch::Tensor scl,
			  int64_t M, int64_t N, int64_t K, int64_t S, int64_t H, std::optional<torch::Tensor> dbg, int64_t query) {
  int r = cflat_run((int)cfg_id, cw.data_ptr(), x.data_ptr(), out.data_ptr(), (float*)ws.data_ptr(),
					(const float*)scl.data_ptr(), (int)M, (int)N, (int)K, (int)S, (int)H,
					dbg.has_value() ? (unsigned long long*)dbg->data_ptr() : nullptr, (int)query,
					at::cuda::getCurrentCUDAStream());
  TORCH_CHECK(query || r == 0, "cflat gemm launch failed: ", r);
  return r;
}
int64_t cmrun(int64_t cfg_id, torch::Tensor cw, torch::Tensor x, torch::Tensor out, torch::Tensor scl, int64_t M,
			  int64_t N, int64_t K, std::optional<torch::Tensor> dbg, int64_t query) {
  int r = cmms_run((int)cfg_id, cw.data_ptr(), x.data_ptr(), out.data_ptr(), (const float*)scl.data_ptr(), (int)M,
				   (int)N, (int)K, dbg.has_value() ? (unsigned long long*)dbg->data_ptr() : nullptr, (int)query,
				   at::cuda::getCurrentCUDAStream());
  TORCH_CHECK(query || r == 0, "cmms gemm launch failed: ", r);
  return r;
}
int cbig_run(int cfg_id, const void* cw, const void* x, void* out, float* ws, const float* scl, int M, int N, int K,
			 int S, unsigned long long* dbg, int query, cudaStream_t st);
int64_t cbrun(int64_t cfg_id, torch::Tensor cw, torch::Tensor x, torch::Tensor out, torch::Tensor ws, torch::Tensor scl,
			  int64_t M, int64_t N, int64_t K, int64_t S, std::optional<torch::Tensor> dbg, int64_t query) {
  int r = cbig_run((int)cfg_id, cw.data_ptr(), x.data_ptr(), out.data_ptr(), (float*)ws.data_ptr(),
				   (const float*)scl.data_ptr(), (int)M, (int)N, (int)K, (int)S,
				   dbg.has_value() ? (unsigned long long*)dbg->data_ptr() : nullptr, (int)query,
				   at::cuda::getCurrentCUDAStream());
  TORCH_CHECK(query || r == 0, "cbig gemm launch failed: ", r);
  return r;
}
void c12dec(torch::Tensor cw, torch::Tensor scl, torch::Tensor out, int64_t N, int64_t K, int64_t RB) {
  c12_decode(cw.data_ptr(), (const float*)scl.data_ptr(), out.data_ptr(), (int)N, (int)K, (int)RB,
			 at::cuda::getCurrentCUDAStream());
}
int cmms_run_r(const void* cw, const void* x, void* out, const float* scl, int M, int N, int K, const float* rx,
			   const float* rw, float* rp, int* rc, cudaStream_t st);
int64_t cmrr(torch::Tensor cw, torch::Tensor x, torch::Tensor out, torch::Tensor scl, int64_t M, int64_t N, int64_t K,
			 torch::Tensor rx, torch::Tensor rw, torch::Tensor rp, torch::Tensor rc) {
  int r = cmms_run_r(cw.data_ptr(), x.data_ptr(), out.data_ptr(), (const float*)scl.data_ptr(), (int)M, (int)N, (int)K,
					 rx.data_ptr<float>(), rw.data_ptr<float>(), rp.data_ptr<float>(), rc.data_ptr<int>(),
					 at::cuda::getCurrentCUDAStream());
  TORCH_CHECK(r == 0, "cmms router launch failed: ", r);
  return r;
}

"""
C12_CF = {(8, 4, 4, 4, 4, 2, 0): 0, (8, 4, 4, 4, 4, 2, 1): 1, (16, 4, 4, 4, 4, 2, 1): 2, (32, 2, 8, 2, 4, 2, 1): 3, (32, 4, 4, 2, 4, 2, 1): 4, (16, 2, 8, 4, 4, 2, 1): 5}
C12_CM = {(8, 32, 4, 6, 8, 0): 0, (16, 32, 8, 3, 16, 1): 1, (16, 32, 4, 6, 8, 1): 2}
C12_PLAN = {('qkv_gate', 1): ('cf', (8, 4, 4, 4, 4, 2, 0), 3, 42), ('qkv_gate', 8): ('cf', (8, 4, 4, 4, 4, 2, 1), 3, 42), ('qkv_gate', 16): ('cf', (16, 4, 4, 4, 4, 2, 1), 3, 42), ('qkv_gate', 32): ('cf', (32, 4, 4, 2, 4, 2, 1), 3, 42), ('pooler', 1): ('cm', (8, 32, 4, 6, 8, 0)), ('pooler', 8): ('cm', (8, 32, 4, 6, 8, 0)), ('pooler', 16): ('cm', (16, 32, 4, 6, 8, 1)), ('pooler', 32): ('cf', (32, 4, 4, 2, 4, 2, 1), 2, 60), ('unpooler', 16): ('cf', (16, 2, 8, 4, 4, 2, 1), 1, 1), ('unpooler', 32): ('cf', (32, 4, 4, 2, 4, 2, 1), 1, 1), ('o', 16): ('cf', (16, 2, 8, 4, 4, 2, 1), 1, 1), ('o', 32): ('cf', (32, 2, 8, 2, 4, 2, 1), 1, 1)}
_C12_INFO_POS = ((15, 10, 9, 8), (31, 26, 25, 24))
_c12 = None
_c12t7 = None
_C12_FLAGS = ["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-std=c++20", "--expt-relaxed-constexpr"]


def _build_c12():
    global _c12
    if _c12 is None:
        _c12 = load_inline(name="muse_c12_ec40e4ec92_pdl1_116pf0crp", cpp_sources=C12_CPP, cuda_sources=C12_CU,
                           functions=["cfrun", "cmrun", "c12dec", "cmrr"], extra_cuda_cflags=_C12_FLAGS)
    return _c12


def _build_c12t7():
    ""
    global _c12t7
    if _c12t7 is None:
        _c12t7 = load_inline(name="muse_c12t7_ec40e4ec92_pdl1_116pf0crp", cpp_sources=C12_CPP,
                             cuda_sources="#define C12_TRE 7\n" + C12_CU, functions=["cfrun", "cmrun", "c12dec", "cmrr"],
                             extra_cuda_cflags=_C12_FLAGS)
    return _c12t7


def _c12_pack(w, rb=64, tre=3):
    ""
    import torch
    n, k = w.shape
    assert n % rb == 0 and k % 64 == 0 and k <= 65536 and rb in (16, 32, 64)
    rt = rb // 16
    w = w.contiguous()
    bits = w.view(torch.int16).to(torch.int32) & 0xFFFF
    s = bits >> 15
    e = (bits >> 7) & 0xFF
    m = bits & 0x7F
    B = e.amax(dim=1).clamp(min=17)
    if int(B.max()) > 142:
        return None
    ep = e - B[:, None] + 15
    esc = ep < 0
    ep = torch.where(esc, torch.zeros_like(ep), ep)
    low = torch.where(esc, torch.zeros_like(m), ((ep & 1) << 7) | m)
    s = torch.where(esc, torch.zeros_like(s), s)
    nt, kc = n // rb, k // 64
    shp = (nt, rt, 2, 8, kc, 2, 2, 2, 4, 2)
    lowv = low.view(shp).permute(0, 4, 1, 5, 3, 8, 6, 7, 2, 9).contiguous().to(torch.uint8).view(nt, kc, rt, 1024)
    sv = s.view(shp).permute(0, 4, 1, 3, 8, 5, 6, 7, 2, 9).reshape(nt, kc, rt, 8, 4, 4, 4, 2).to(torch.int64)
    ev = ep.view(shp).permute(0, 4, 1, 3, 8, 5, 6, 7, 2, 9).reshape(nt, kc, rt, 8, 4, 4, 4, 2).to(torch.int64)
    word = torch.zeros(sv.shape[:6], dtype=torch.int64, device=w.device)
    for j in range(4):
        for p in range(2):
            ps, p3, p2, p1 = _C12_INFO_POS[p]
            info = (sv[..., j, p] << ps) | (((ev[..., j, p] >> 3) & 1) << p3) | (((ev[..., j, p] >> 2) & 1) << p2)\
                | (((ev[..., j, p] >> 1) & 1) << p1)
            r = 4 * j
            info = ((info >> r) | (info << (32 - r))) & 0xFFFFFFFF if r else info
            word |= info
    word = torch.where(word >= 2 ** 31, word - 2 ** 32, word).to(torch.int32).view(nt, kc, rt, 512 // 4)
    eb = word.contiguous().view(torch.uint8).view(nt, kc, rt, 512)
    idx = esc.nonzero()
    rows, cols = idx[:, 0], idx[:, 1]
    nb = nt * kc * rt
    tw = 4 if tre <= 3 else 8
    trailer = torch.zeros((nb, tw), dtype=torch.int64, device=w.device)
    if rows.numel():
        wv = (w[rows, cols].float() * ((143 - B[rows]).to(torch.int32) + 127 << 23).view(torch.float32)).to(torch.bfloat16)
        if not torch.equal(wv.float(), w[rows, cols].float() * ((143 - B[rows]).to(torch.int32) + 127 << 23).view(torch.float32)):
            return None
        vbits = wv.view(torch.int16).to(torch.int64) & 0xFFFF
        blk = ((rows // rb) * kc + cols // 64) * rt + (rows % rb) // 16
        r16, k64 = rows % 16, cols % 64
        g, half = r16 % 8, r16 // 8
        kk, k16 = k64 // 16, k64 % 16
        khalf, q, p = k16 // 8, (k16 % 8) // 2, k16 % 2
        code = (g * 4 + q) << 5 | kk << 3 | (khalf * 2 + half) << 1 | p
        entry = vbits << 16 | code
        order = torch.argsort(blk, stable=True)
        blk, entry = blk[order], entry[order]
        cnt = torch.bincount(blk, minlength=nb)
        if int(cnt.max()) > tre:
            return None
        start = torch.zeros(nb, dtype=torch.int64, device=w.device)
        start[1:] = cnt.cumsum(0)[:-1]
        slot = torch.arange(blk.numel(), device=w.device) - start[blk]
        trailer[:, 0] = cnt
        trailer[blk, 1 + slot] = entry
    trailer = torch.where(trailer >= 2 ** 31, trailer - 2 ** 32, trailer).to(torch.int32).view(nt, kc, rt, tw)
    tb = trailer.contiguous().view(torch.uint8).view(nt, kc, rt, 4 * tw)
    cw = torch.cat([lowv, eb, tb], dim=3).reshape(-1).contiguous()
    scl = ((B - 16).to(torch.int32) << 23).view(torch.float32).contiguous()
    return {"cw": cw, "scl": scl, "rb": rb, "nesc": int(idx.shape[0]), "tre": tre}



def _c12_pack_checked(w, rb, decode, build7):
    ""
    for tre in (3, 7):
        pk = _c12_pack(w, rb, tre)
        if pk is None:
            continue
        try:
            mod = _build_c12() if tre == 3 else build7()
        except Exception as e:
            print("C12 build for", tre, "escapes unavailable:", repr(e)[:300])
            return None, None
        back = torch.empty_like(w)
        decode(mod, pk, back)
        if torch.equal(back.view(torch.int16), w.view(torch.int16)):
            return pk, mod
        return None, None
    return None, None


_prepare_c12_base = _P_prepare
_kernel_fn_c12_base = _P_kernel_fn


def _P_prepare(weights):
    state = _prepare_c12_base(weights)
    state["c12"] = {}
    try:
        _build_c12()
    except Exception as e:
        print("C12 module unavailable:", repr(e)[:300])
        return state
    state["c12_ws"] = torch.full((264 * 64 * 32,), -1, dtype=torch.int32, device="cuda").view(torch.float32)
    packs = {}
    for (layer, b), p in C12_PLAN.items():
        rb = 64 if p[0] == "cf" else p[1][1]
        if (layer, rb) not in packs:
            w = weights[layer].contiguous()
            packs[(layer, rb)] = _c12_pack_checked(
                w, rb, lambda mod, pk, back: mod.c12dec(pk["cw"], pk["scl"], back, w.shape[0], w.shape[1], rb),
                _build_c12t7)
        pk, mod = packs[(layer, rb)]
        if pk is None:
            continue
        k = weights[layer].shape[1]
        n = 1024 if (layer == "unpooler" and b <= 8) else weights[layer].shape[0]
        mt = p[1][0]
        x = torch.zeros((mt, k), dtype=torch.bfloat16, device="cuda")
        o = torch.empty((mt, n), dtype=torch.bfloat16, device="cuda")
        if p[0] == "cf":
            ok = mod.cfrun(C12_CF[p[1]], pk["cw"], x, o, state["c12_ws"], pk["scl"], mt, n, k, p[2], p[3], None, 1) > 0
        else:
            ok = mod.cmrun(C12_CM[p[1]], pk["cw"], x, o, pk["scl"], mt, n, k, None, 1) > 0
        if ok:
            state["c12"][(layer, b)] = (p, pk, mod)
    torch.cuda.synchronize()
    return state


def _P_kernel_fn(data, state):
    x, cfg = data["x"], data["config"]
    m = x.shape[0]
    c12 = state.get("c12")
    if c12 and m <= 32 and x.is_contiguous() and x.data_ptr() % 16 == 0:
        e = c12.get((cfg["layer"], 1 if m == 1 else (8 if m <= 8 else (16 if m <= 16 else 32))))
        if e is not None:
            (p, pk, mod), n, k = e, cfg["n"], cfg["k"]
            out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
            if p[0] == "cf":
                mod.cfrun(C12_CF[p[1]], pk["cw"], x, out, state["c12_ws"], pk["scl"], m, n, k, p[2], p[3], None, 0)
            else:
                mod.cmrun(C12_CM[p[1]], pk["cw"], x, out, pk["scl"], m, n, k, None, 0)
            return out
    return _kernel_fn_c12_base(data, state)


CDL_CU = r"""
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#ifndef C12_TRE
#define C12_TRE 3
#endif
#define C12_BLK (1536 + (C12_TRE > 3 ? 32 : 16))
#define CD_TWM (C12_TRE > 3 ? 7 : 3)
#ifndef C12_DBG
#define C12_DBG 0
#endif
#define DEVI __device__ __forceinline__
#ifndef CD_XFIRST
#define CD_XFIRST 0
#endif
#ifndef CD_BULK
#define CD_BULK 0
#endif
#ifndef CD_NCH
#define CD_NCH 1
#endif
#ifndef CD_MODE
#define CD_MODE 0
#endif

DEVI uint4 cd_ldw(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];"
			   : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
DEVI uint32_t cd_ldw32(const void* p) {
  uint32_t v;
  asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}
DEVI uint4 cd_ldx(const void* p) {
  uint4 v;
  asm volatile("ld.global.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
DEVI uint32_t cd_smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEVI uint4 cd_lds128(uint32_t a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a) : "memory");
  return v;
}

DEVI uint32_t cd_pair(uint32_t m, uint32_t sel, uint32_t er) { return __byte_perm(m, 0x40404040u, sel) | (er & 0x87008700u); }
DEVI void cd_step(uint32_t (&a)[4], uint32_t m0, uint32_t m1, uint32_t e) {
  a[0] = cd_pair(m0, 0x4140, e);
  a[1] = cd_pair(m0, 0x4342, e << 4);
  a[2] = cd_pair(m1, 0x4140, e << 8);
  a[3] = cd_pair(m1, 0x4342, __funnelshift_l(e, e, 12));
}
DEVI void cd_patch(uint32_t (&a)[4][4], uint32_t v, int l) {
  const uint32_t idx = (((v >> 5) & 31u) == (uint32_t)l) ? ((v >> 1) & 15u) : 16u, sh = (v & 1u) * 16u;
  const uint32_t keep = ~(0xFFFFu << sh), val = (v >> 16) << sh;
#pragma unroll
  for (int kk = 0; kk < 4; ++kk)
#pragma unroll
	for (int j = 0; j < 4; ++j)
	  a[kk][j] = idx == (uint32_t)(kk * 4 + j) ? (a[kk][j] & keep) | val : a[kk][j];
}
DEVI void cd_block(uint32_t (&a)[4][4], const uint4& ml, const uint4& mh, const uint4& ev, uint32_t tw, int l) {
  cd_step(a[0], ml.x, ml.y, ev.x);
  cd_step(a[1], ml.z, ml.w, ev.y);
  cd_step(a[2], mh.x, mh.y, ev.z);
  cd_step(a[3], mh.z, mh.w, ev.w);
  if (__any_sync(0xFFFFFFFFu, ((l & CD_TWM) == 0) && tw != 0u)) {
	const uint32_t cnt = __shfl_sync(0xFFFFFFFFu, tw, 0), e0 = __shfl_sync(0xFFFFFFFFu, tw, 1),
				   e1 = __shfl_sync(0xFFFFFFFFu, tw, 2), e2 = __shfl_sync(0xFFFFFFFFu, tw, 3);
	cd_patch(a, e0, l);
	if (cnt > 1) cd_patch(a, e1, l);
	if (cnt > 2) cd_patch(a, e2, l);
#if C12_TRE > 3
	if (cnt > 3) {
	  const uint32_t e3 = __shfl_sync(0xFFFFFFFFu, tw, 4), e4 = __shfl_sync(0xFFFFFFFFu, tw, 5),
					 e5 = __shfl_sync(0xFFFFFFFFu, tw, 6), e6 = __shfl_sync(0xFFFFFFFFu, tw, 7);
	  cd_patch(a, e3, l);
	  if (cnt > 4) cd_patch(a, e4, l);
	  if (cnt > 5) cd_patch(a, e5, l);
	  if (cnt > 6) cd_patch(a, e6, l);
	}
#endif
  }
}
DEVI void cd_mma(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
			   "{%0, %1, %2, %3};"
			   : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
			   : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
DEVI void cd_cluster_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
DEVI void cd_cluster_arrive() { asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory"); }
DEVI void cd_cluster_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory"); }
DEVI uint32_t cd_mapa(uint32_t a, uint32_t rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank));
  return r;
}
DEVI void cd_st_cluster(uint32_t a, float v) { asm volatile("st.shared::cluster.f32 [%0], %1;" :: "r"(a), "f"(v) : "memory"); }

template <int MT, int RT, int RTW, int CW, int NW, int S, int PUSH, int XS>
__global__ void __launch_bounds__(NW * 32, 1)
cdl_gemm(const uint8_t* __restrict__ cw, const __nv_bfloat16* __restrict__ xg, __nv_bfloat16* __restrict__ out,
		 const float* __restrict__ scl, int M, int N, int KC, unsigned long long* dbg) {
#if !C12_DBG
  dbg = nullptr;
#endif
  constexpr int NT = MT / 8;
  constexpr int RG = RT / RTW;
  constexpr int WK = NW / RG;
  static_assert(RG * RTW == RT && RG * WK == NW, "warps must tile the CTA");
  constexpr int ROWS = RT * 16;
  constexpr int RPO = ROWS / S;
  static_assert(RPO * S == ROWS, "rows must split over the cluster");
  constexpr int NTH = NW * 32;
  constexpr bool CL = S > 1 && !(CD_MODE & 32);
  constexpr int FR = CL ? RPO : ROWS;
  static_assert(NTH % FR == 0, "final pass: a thread keeps one row");
  constexpr int P = MT + 1;
  extern __shared__ __align__(16) uint8_t smem_raw[];
  constexpr int WB = CD_BULK ? NW * RTW * CW * C12_BLK : 0;
  constexpr int CPCc = (NW / (RT / RTW)) * CW;
  constexpr int XB = XS ? CPCc * MT * 128 : 0;
  float* smem = reinterpret_cast<float*>(smem_raw + WB + XB);
  float* red = smem;
  float* recv = smem + NW * RTW * 16 * P;
  const uint32_t bar = (cd_smem_u32(recv + S * RPO * MT) + 7u) & ~7u;
  const int tid = threadIdx.x, warp = tid >> 5, l = tid & 31;
  const uint32_t wsm = cd_smem_u32(smem_raw) + warp * (RTW * CW * C12_BLK);
  const uint32_t xsm = cd_smem_u32(smem_raw) + WB;
  const uint32_t wbar = bar + 8 + warp * 8;
  const int kz = S > 1 ? (int)(blockIdx.x % S) : 0;
  const int rgrp = blockIdx.x / S;
  const int K = KC * 64, CPC = KC / S;
  const int rg = warp % RG, kw = warp / RG;
  const int rb0 = rgrp * RT + rg * RTW;
  if (dbg && tid == 0) {
	unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
	uint32_t sm; asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
	dbg[blockIdx.x * 80] = t; dbg[blockIdx.x * 80 + 3] = sm;
  }
  constexpr int OUTS = ROWS * MT;
  constexpr int NP = NTH >= OUTS ? (NTH / OUTS > 32 ? 32 : NTH / OUTS) : 1;
  static_assert(NP == 1 || (OUTS * NP) % NTH == 0 || NTH % (OUTS * NP) == 0, "final pass tiling");
  static_assert((NP & (NP - 1)) == 0 && WK % NP == 0, "parts: a power of two dividing WK");
  static_assert(CL || (NTH / NP) % ROWS == 0, "final pass: a thread keeps one row");
  const int frow = CL ? tid % FR : (tid / NP) % ROWS;
#if CD_MODE & 8
  const float sc = 1.0f;
#else
  const float sc = scl[rgrp * ROWS + (CL ? kz * RPO : 0) + frow];
#endif
  if constexpr (CL && PUSH) {
	if (tid == 0) {
	  asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(bar));
	  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
	  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"((S - 1) * RPO * M * 4) : "memory");
	}
  }
  uint4 wm[CW][RTW][3];
  uint32_t wt[CW][RTW];
  uint4 xb[CW][2][NT];
  auto load_w = [&]() {
#if CD_BULK
  if (l == 0) {
	asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(wbar));
	asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
	asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(wbar), "r"(RTW * CW * C12_BLK) : "memory");
#pragma unroll
	for (int r = 0; r < RTW; ++r)
	  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
				   :: "r"(wsm + r * CW * C12_BLK), "l"(cw + ((size_t)(rb0 + r) * KC + kz * CPC + kw * CW) * C12_BLK),
					  "r"(CW * C12_BLK), "r"(wbar) : "memory");
  }
  __syncwarp();
  return;
#endif
#pragma unroll
  for (int j = 0; j < CW; ++j) {
	const int c = kz * CPC + (CD_BULK ? kw * CW + j : j * WK + kw);
#pragma unroll
	for (int r = 0; r < RTW; ++r) {
	  const uint8_t* b = cw + ((size_t)(rb0 + r) * KC + c) * C12_BLK;
	  wm[j][r][0] = cd_ldw(b + l * 16);
	  wm[j][r][1] = cd_ldw(b + 512 + l * 16);
	  wm[j][r][2] = cd_ldw(b + 1024 + l * 16);
#if CD_MODE & 4
	  wt[j][r] = 0u;
#else
	  wt[j][r] = cd_ldw32(b + 1536 + (l & CD_TWM) * 4);
#endif
	}
  }
  };
  auto load_x = [&]() {
  if constexpr (XS) {
	for (int e = tid; e < CPCc * MT * 8; e += NTH) {
	  const int jc = e / (MT * 8), rem = e % (MT * 8), tok = rem >> 3, u = rem & 7;
	  const __nv_bfloat16* src = xg + (size_t)(tok < M ? tok : 0) * K + (kz * CPCc + jc) * 64 + u * 8;
	  const uint32_t dst = xsm + (jc * MT + tok) * 128 + ((u ^ ((tok & 1) << 2)) << 4);
	  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(tok < M ? 16 : 0) : "memory");
	}
	asm volatile("cp.async.commit_group;" ::: "memory");
	return;
  }
#pragma unroll
  for (int j = 0; j < CW; ++j) {
	const int c = kz * CPC + (CD_BULK ? kw * CW + j : j * WK + kw);
#pragma unroll
	for (int t = 0; t < NT; ++t) {
	  const int tok = t * 8 + (l >> 2);
#pragma unroll
	  for (int p = 0; p < 2; ++p)
#if CD_MODE & 1
		xb[j][p][t] = make_uint4(0x3f803f80u + l, 0x3f803f80u, 0x3f803f80u, 0x3f803f80u + tok);
#else
		xb[j][p][t] = tok < M ? cd_ldx(xg + (size_t)tok * K + c * 64 + p * 32 + (l & 3) * 8) : make_uint4(0u, 0u, 0u, 0u);
#endif
	}
  }
  };
  load_w();
  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  load_x();
  if constexpr (CL) cd_cluster_arrive_relaxed();
  if constexpr (XS) {
	asm volatile("cp.async.wait_all;" ::: "memory");
	__syncthreads();
  }
  constexpr int NCH = CD_NCH;
  float acc[RTW][NT][4];
  float acc_c[RTW][NT][NCH][4];
#pragma unroll
  for (int r = 0; r < RTW; ++r)
#pragma unroll
	for (int t = 0; t < NT; ++t)
#pragma unroll
	  for (int h = 0; h < NCH; ++h)
#pragma unroll
		for (int i = 0; i < 4; ++i) acc_c[r][t][h][i] = 0.f;
#pragma unroll
  for (int j = 0; j < CW; ++j) {
	if constexpr (XS) {
	  const int jc = CD_BULK ? kw * CW + j : j * WK + kw;
#pragma unroll
	  for (int t = 0; t < NT; ++t) {
		const int tok = t * 8 + (l >> 2);
#pragma unroll
		for (int p = 0; p < 2; ++p)
		  xb[j][p][t] = cd_lds128(xsm + (jc * MT + tok) * 128 + (((p * 4 + (l & 3)) ^ ((tok & 1) << 2)) << 4));
	  }
	}
#pragma unroll
	for (int r = 0; r < RTW; ++r) {
#if CD_MODE & 2
	  acc_c[r][0][0][0] += __uint_as_float((wm[j][r][0].x ^ wm[j][r][1].y ^ wm[j][r][2].z ^ wt[j][r] ^ xb[j][0][0].x ^ xb[j][1][0].w) & 0x3fffffffu);
	  continue;
#endif
	  uint32_t a[4][4];
#if CD_BULK
	  if (j == 0 && r == 0)
		asm volatile("{\n.reg .pred P1;\nCBW:\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%0], 0;\n@P1 bra CBD;\n"
					 "bra CBW;\nCBD:\n}\n" :: "r"(wbar) : "memory");
	  {
		const uint32_t blk = wsm + (r * CW + j) * C12_BLK;
		uint32_t tw;
		asm volatile("ld.shared.u32 %0, [%1];" : "=r"(tw) : "r"(blk + 1536 + (l & CD_TWM) * 4));
		cd_block(a, cd_lds128(blk + l * 16), cd_lds128(blk + 512 + l * 16), cd_lds128(blk + 1024 + l * 16), tw, l);
	  }
#else
	  cd_block(a, wm[j][r][0], wm[j][r][1], wm[j][r][2], wt[j][r], l);
#endif
	  if (dbg && j == 0 && r == 0 && l == 0) {
		unsigned long long tt; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(tt) :: "memory");
		atomicMin(dbg + blockIdx.x * 80 + 1, tt + (unsigned long long)(a[0][0] & 0u));
		dbg[blockIdx.x * 80 + 8 + warp] = tt + (unsigned long long)(a[0][0] & 0u);
	  }
#pragma unroll
	  for (int kk = 0; kk < 4; ++kk)
#pragma unroll
		for (int t = 0; t < NT; ++t) {
		  const uint4& bv = xb[j][kk >> 1][t];
		  cd_mma(acc_c[r][t][kk % NCH], a[kk], (kk & 1) ? bv.z : bv.x, (kk & 1) ? bv.w : bv.y);
		}
	}
  }
#pragma unroll
  for (int r = 0; r < RTW; ++r)
#pragma unroll
	for (int t = 0; t < NT; ++t)
#pragma unroll
	  for (int i = 0; i < 4; ++i) {
		float v = acc_c[r][t][0][i];
#pragma unroll
		for (int h = 1; h < NCH; ++h) v += acc_c[r][t][h][i];
		acc[r][t][i] = v;
	  }
  if (dbg && l == 0) {
	unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
	atomicMax(dbg + blockIdx.x * 80 + 2, t);
	dbg[blockIdx.x * 80 + 44 + warp] = t;
  }
#if CD_MODE & 16
  if (l < 4) out[(size_t)(blockIdx.x * NW + warp) * 4 + l] = __float2bfloat16_rn(acc[0][0][l] * sc);
  return;
#endif
#pragma unroll
  for (int r = 0; r < RTW; ++r)
#pragma unroll
	for (int t = 0; t < NT; ++t) {
	  const int row = r * 16 + (l >> 2), tok = t * 8 + (l & 3) * 2;
	  float* p = red + (warp * RTW * 16 + row) * P + tok;
	  p[0] = acc[r][t][0];
	  p[1] = acc[r][t][1];
	  p[8 * P] = acc[r][t][2];
	  p[8 * P + 1] = acc[r][t][3];
	}
  __syncthreads();
  if constexpr (CL) cd_cluster_wait();
  const uint32_t rbase = cd_smem_u32(recv);
  for (int i0 = 0; i0 < OUTS * NP; i0 += NTH) {
	const int i = i0 + tid;
	const int o = i / NP, q = i % NP;
	const int row = o % ROWS, tok = o / ROWS;
	const int rgi = row / (RTW * 16), rr = row % (RTW * 16);
	float v = 0.f;
	if (i < OUTS * NP) {
#pragma unroll
	  for (int w = q; w < WK; w += NP) v += red[((w * RG + rgi) * RTW * 16 + rr) * P + tok];
	}
#pragma unroll
	for (int d = NP / 2; d > 0; d >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, d);
	if (i < OUTS * NP && q == 0 && tok < M) {
	  if constexpr (!CL) out[(size_t)tok * N + rgrp * ROWS + row] = __float2bfloat16_rn(v * sc);
	  else {
		const int owner = row / RPO, slot = (kz * RPO + row % RPO) * MT + tok;
		if (!PUSH) cd_st_cluster(cd_mapa(rbase + slot * 4, owner), v);
		else if (owner == kz) recv[slot] = v;
		else asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.f32 [%0], %1, [%2];"
						  :: "r"(cd_mapa(rbase + slot * 4, owner)), "f"(v), "r"(cd_mapa(bar, owner)) : "memory");
	  }
	}
  }
  if (dbg && tid == 0) { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); dbg[blockIdx.x * 80 + 4] = t; }
  if constexpr (CL) {
	if constexpr (PUSH) {
	  __syncthreads();
	  asm volatile("{\n.reg .pred P1;\nCDW:\n"
				   "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P1, [%0], 0;\n"
				   "@P1 bra CDD;\nbra CDW;\nCDD:\n}\n" :: "r"(bar) : "memory");
	} else {
	  cd_cluster_arrive();
	  cd_cluster_wait();
	}
	if (dbg && tid == 0) { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); dbg[blockIdx.x * 80 + 5] = t; }
	for (int tok = tid / FR; tok < M; tok += NTH / FR) {
	  float v = 0.f;
#pragma unroll
	  for (int s = 0; s < S; ++s) v += recv[(s * RPO + frow) * MT + tok];
	  out[(size_t)tok * N + rgrp * ROWS + kz * RPO + frow] = __float2bfloat16_rn(v * sc);
	}
  }
  if (dbg) {
	__syncthreads();
	if (tid == 0) { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); dbg[blockIdx.x * 80 + 6] = t; }
  }
}

template <int MT, int RT, int RTW, int CW, int NW, int S, int PUSH, int XS>
static int cdl_launch_t(const void* cw, const void* x, void* out, const float* scl, int M, int N, int K, int pad,
						int query, cudaStream_t st, unsigned long long* dbg) {
  constexpr int ROWS = RT * 16;
  constexpr int SMEM = (XS ? (NW / (RT / RTW)) * CW * MT * 128 : 0) + (CD_BULK ? NW * RTW * CW * C12_BLK : 0) + (NW * RTW * 16 * (MT + 1) + S * (ROWS / S) * MT) * 4 + 16 + NW * 8 + 8;
  auto kern = cdl_gemm<MT, RT, RTW, CW, NW, S, PUSH, XS>;
  static bool init = false;
  if (!init) {
	if (cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, 200 * 1024) != cudaSuccess) {
	  cudaGetLastError();
	  return -1;
	}
	init = true;
  }
  const int KC = K / 64;
  if (M < 1 || M > MT || N % ROWS != 0 || K % 64 != 0 || KC % S != 0 || (KC / S) != (NW / (RT / RTW)) * CW) return -3;
  const int smem = SMEM > pad ? SMEM : pad;
  if (smem > 200 * 1024) return -5;
  if (query) return (N / ROWS) * S;
  cudaLaunchConfig_t cfg;
  memset(&cfg, 0, sizeof(cfg));
  cfg.gridDim = dim3((N / ROWS) * S, 1, 1);
  cfg.blockDim = dim3(NW * 32, 1, 1);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = st;
  cudaLaunchAttribute at[2];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  at[1].id = cudaLaunchAttributeClusterDimension;
  at[1].val.clusterDim.x = S;
  at[1].val.clusterDim.y = 1;
  at[1].val.clusterDim.z = 1;
  cfg.attrs = at;
  cfg.numAttrs = (S > 1 && !(CD_MODE & 32)) ? 2 : 1;
  cudaError_t e = cudaLaunchKernelEx(&cfg, kern, (const uint8_t*)cw, (const __nv_bfloat16*)x, (__nv_bfloat16*)out, scl,
									 M, N, KC, dbg);
  return e == cudaSuccess ? 0 : 1000 + (int)e;
}

__global__ void cdl_decode_k(const uint8_t* __restrict__ cw, const float* __restrict__ scl, __nv_bfloat16* __restrict__ out,
							 int KC, int NB) {
  const int u = blockIdx.x * 4 + (threadIdx.x >> 5), l = threadIdx.x & 31;
  if (u >= NB) return;
  const int rb = u / KC, c = u % KC;
  const uint8_t* b = cw + (size_t)u * C12_BLK;
  const uint4 ml = cd_ldw(b + l * 16), mh = cd_ldw(b + 512 + l * 16), ev = cd_ldw(b + 1024 + l * 16);
  const uint32_t tw = cd_ldw32(b + 1536 + (l & CD_TWM) * 4);
  uint32_t a[4][4];
  cd_block(a, ml, mh, ev, tw, l);
  const int K = KC * 64, r0 = rb * 16 + l / 4;
  const float s0 = scl[r0], s1 = scl[r0 + 8];
  for (int kk = 0; kk < 4; ++kk) {
	const int k0 = c * 64 + kk * 16 + (l % 4) * 2;
	for (int j = 0; j < 4; ++j) {
	  const int r = r0 + (j & 1) * 8, k = k0 + (j >> 1) * 8;
	  const float s = (j & 1) ? s1 : s0;
	  __nv_bfloat162 v = *reinterpret_cast<__nv_bfloat162*>(&a[kk][j]);
	  out[(size_t)r * K + k] = __float2bfloat16_rn(__bfloat162float(v.x) * s);
	  out[(size_t)r * K + k + 1] = __float2bfloat16_rn(__bfloat162float(v.y) * s);
	}
  }
}
void cdl_decode(const void* cw, const float* scl, void* out, int N, int K, cudaStream_t st) {
  const int KC = K / 64, NB = (N / 16) * KC;
  cdl_decode_k<<<(NB + 3) / 4, 128, 0, st>>>((const uint8_t*)cw, scl, (__nv_bfloat16*)out, KC, NB);
}

int cdl_run(int cfg_id, const void* cw, const void* x, void* out, const float* scl, int M, int N, int K, int pad,
			int query, cudaStream_t st, unsigned long long* dbg) {
  switch (cfg_id) {
	case 0: return cdl_launch_t<8, 1, 1, 2, 8, 1, 0, 0>(cw, x, out, scl, M, N, K, pad, query, st, dbg);
	case 1: return cdl_launch_t<8, 1, 1, 2, 16, 2, 1, 0>(cw, x, out, scl, M, N, K, pad, query, st, dbg);
	case 2: return cdl_launch_t<8, 1, 1, 4, 4, 1, 0, 0>(cw, x, out, scl, M, N, K, pad, query, st, dbg);
	default: return -100;
  }
}
"""
CDL_CPP = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
int cdl_run(int cfg_id, const void* cw, const void* x, void* out, const float* scl, int M, int N, int K, int pad,
			int query, cudaStream_t st, unsigned long long* dbg);
void cdl_decode(const void* cw, const float* scl, void* out, int N, int K, cudaStream_t st);
int64_t cdrun(int64_t cfg_id, torch::Tensor cw, torch::Tensor x, torch::Tensor out, torch::Tensor scl, int64_t M,
			  int64_t N, int64_t K, int64_t pad, int64_t query, std::optional<torch::Tensor> dbg) {
  int r = cdl_run((int)cfg_id, cw.data_ptr(), x.data_ptr(), out.data_ptr(), (const float*)scl.data_ptr(), (int)M, (int)N,
				  (int)K, (int)pad, (int)query, at::cuda::getCurrentCUDAStream(),
				  dbg.has_value() ? (unsigned long long*)dbg->data_ptr() : nullptr);
  TORCH_CHECK(query || r == 0, "cdl launch failed: ", r);
  return r;
}
void cddec(torch::Tensor cw, torch::Tensor scl, torch::Tensor out, int64_t N, int64_t K) {
  cdl_decode(cw.data_ptr(), (const float*)scl.data_ptr(), out.data_ptr(), (int)N, (int)K, at::cuda::getCurrentCUDAStream());
}
"""
CDL_CFG = {(8, 1, 1, 2, 8, 1): 0, (8, 1, 1, 2, 16, 2, 1): 1, (8, 1, 1, 4, 4, 1): 2}
CDL_PLAN = {('unpooler', 8): (8, 1, 1, 2, 16, 2, 1), ('o', 1): (8, 1, 1, 2, 8, 1), ('o', 8): (8, 1, 1, 2, 8, 1)}
_cdl = None
_cdlt7 = None


def _build_cdl():
    global _cdl
    if _cdl is None:
        _cdl = load_inline(name="muse_cdl_2e4ef6bb12_pdlco", cpp_sources=CDL_CPP, cuda_sources=CDL_CU,
                           functions=["cdrun", "cddec"], extra_cuda_cflags=_C12_FLAGS)
    return _cdl


def _build_cdlt7():
    global _cdlt7
    if _cdlt7 is None:
        _cdlt7 = load_inline(name="muse_cdlt7_2e4ef6bb12_co", cpp_sources=CDL_CPP,
                             cuda_sources="#define C12_TRE 7\n" + CDL_CU, functions=["cdrun", "cddec"],
                             extra_cuda_cflags=_C12_FLAGS)
    return _cdlt7


def _cdl_perm(k):
    ""
    kp = torch.arange(64)
    kk, hh, q, e = kp // 16, (kp // 8) % 2, (kp // 2) % 4, kp % 2
    p64 = (kk // 2) * 32 + q * 8 + (kk % 2) * 4 + hh * 2 + e
    return (torch.arange(k // 64)[:, None] * 64 + p64[None, :]).reshape(-1)


def _cdl_bucket(m):
    return 1 if m == 1 else (8 if m <= 8 else (16 if m <= 16 else 32))


_prepare_cdl_base = _P_prepare
_kernel_fn_cdl_base = _P_kernel_fn


def _P_prepare(weights):
    state = _prepare_cdl_base(weights)
    state["cdl"] = {}
    try:
        _build_cdl()
    except Exception as e:
        print("cdl module unavailable:", repr(e)[:300])
        return state
    packs = {}
    for (layer, b), c in CDL_PLAN.items():
        n = 1024 if (layer == "unpooler" and b <= 8) else weights[layer].shape[0]
        k = weights[layer].shape[1]
        if (layer, n) not in packs:
            wp = weights[layer][:n][:, _cdl_perm(k).to(weights[layer].device)].contiguous()
            pk, mod = None, None
            for tre in (3, 7):
                pk = _c12_pack(wp, 16, tre)
                if pk is None:
                    continue
                try:
                    mod = _build_cdl() if tre == 3 else _build_cdlt7()
                except Exception as e:
                    print("cdl build for", tre, "escapes unavailable:", repr(e)[:300])
                    pk = None
                    break
                back = torch.empty_like(wp)
                mod.cddec(pk["cw"], pk["scl"], back, n, k)
                if not torch.equal(back.view(torch.int16), wp.view(torch.int16)):
                    pk = None
                break
            packs[(layer, n)] = (pk, mod)
        pk, mod = packs[(layer, n)]
        if pk is None:
            continue
        x = torch.zeros((c[0], k), dtype=torch.bfloat16, device="cuda")
        o = torch.empty((c[0], n), dtype=torch.bfloat16, device="cuda")
        if mod.cdrun(CDL_CFG[c], pk["cw"], x, o, pk["scl"], c[0], n, k, 0, 1, None) <= 0:
            continue
        try:
            x.normal_()
            mod.cdrun(CDL_CFG[c], pk["cw"], x, o, pk["scl"], c[0], n, k, 0, 0, None)
            r = x.float() @ weights[layer][:n].float().T
            ok = bool(((o.float() - r).norm() <= 1e-2 * r.norm()).item())
        except Exception as e:
            print("cdl trial launch failed:", repr(e)[:300])
            ok = False
        if ok:
            state["cdl"][(layer, b)] = (c, pk, mod)
    torch.cuda.synchronize()
    return state


def _P_kernel_fn(data, state):
    x, cfg = data["x"], data["config"]
    m = x.shape[0]
    cd = state.get("cdl")
    if cd and m <= 32 and x.is_contiguous() and x.data_ptr() % 16 == 0:
        e = cd.get((cfg["layer"], _cdl_bucket(m)))
        if e is not None and m <= e[0][0]:
            (c, pk, mod), n, k = e, cfg["n"], cfg["k"]
            out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
            mod.cdrun(CDL_CFG[c], pk["cw"], x, out, pk["scl"], m, n, k, 0, 0, None)
            return out
    return _kernel_fn_cdl_base(data, state)



NSW_CU = r"""
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <string.h>
#include <stdio.h>

#define DEVI __device__ __forceinline__

DEVI uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

DEVI void mbar_init(uint32_t bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count));
}
DEVI void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
DEVI void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory");
}
DEVI void mbar_arrive_cluster(uint32_t bar_cluster_addr) {
  asm volatile("mbarrier.arrive.shared::cluster.b64 _, [%0];" :: "r"(bar_cluster_addr) : "memory");
}
DEVI void st_async_v2(uint32_t addr, float a, float b, uint32_t bar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];"
			   :: "r"(addr), "f"(a), "f"(b), "r"(bar) : "memory");
}
DEVI void bulk_s2c(uint32_t dst_cluster, uint32_t src_cta, uint32_t bytes, uint32_t bar_cluster) {
  asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
			   :: "r"(dst_cluster), "r"(src_cta), "r"(bytes), "r"(bar_cluster) : "memory");
}
DEVI void bulk_load(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
			   :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
DEVI void mbar_wait(uint32_t bar, uint32_t phase) {
  asm volatile("{\n.reg .pred P1;\nLAB_WAIT:\n"
			   "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
			   "@P1 bra DONE;\nbra LAB_WAIT;\nDONE:\n}\n" :: "r"(bar), "r"(phase) : "memory");
}
DEVI void mbar_wait_cluster(uint32_t bar, uint32_t phase) {
  asm volatile("{\n.reg .pred P1;\nLAB_WAIT:\n"
			   "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P1, [%0], %1;\n"
			   "@P1 bra DONE;\nbra LAB_WAIT;\nDONE:\n}\n" :: "r"(bar), "r"(phase) : "memory");
}

DEVI uint64_t policy_evict_first() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
  return p;
}
DEVI uint64_t policy_evict_last() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p));
  return p;
}
DEVI void prefetch_tmap(const CUtensorMap* tm) {
  asm volatile("prefetch.tensormap [%0];" :: "l"(tm) : "memory");
}

DEVI void tma_load_2d(uint32_t dst, const CUtensorMap* tm, uint32_t bar, int c0, int c1, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
			   " [%0], [%1, {%3, %4}], [%2], %5;"
			   :: "r"(dst), "l"(tm), "r"(bar), "r"(c0), "r"(c1), "l"(pol) : "memory");
}
DEVI void tma_load_2d_mc(uint32_t dst, const CUtensorMap* tm, uint32_t bar, int c0, int c1, uint16_t mask,
						 uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster"
			   ".L2::cache_hint [%0], [%1, {%3, %4}], [%2], %5, %6;"
			   :: "r"(dst), "l"(tm), "r"(bar), "r"(c0), "r"(c1), "h"(mask), "l"(pol) : "memory");
}
DEVI void tma_load_3d(uint32_t dst, const CUtensorMap* tm, uint32_t bar, int c0, int c1, int c2, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
			   " [%0], [%1, {%3, %4, %5}], [%2], %6;"
			   :: "r"(dst), "l"(tm), "r"(bar), "r"(c0), "r"(c1), "r"(c2), "l"(pol) : "memory");
}
DEVI void tma_load_3d_mc(uint32_t dst, const CUtensorMap* tm, uint32_t bar, int c0, int c1, int c2, uint16_t mask,
						 uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster"
			   ".L2::cache_hint [%0], [%1, {%3, %4, %5}], [%2], %6, %7;"
			   :: "r"(dst), "l"(tm), "r"(bar), "r"(c0), "r"(c1), "r"(c2), "h"(mask), "l"(pol) : "memory");
}
DEVI void tma_load_4d(uint32_t dst, const CUtensorMap* tm, uint32_t bar, int c0, int c1, int c2, int c3,
					  uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
			   " [%0], [%1, {%3, %4, %5, %6}], [%2], %7;"
			   :: "r"(dst), "l"(tm), "r"(bar), "r"(c0), "r"(c1), "r"(c2), "r"(c3), "l"(pol) : "memory");
}

DEVI uint64_t make_desc(uint32_t addr) {
  uint64_t d = 0;
  d |= (uint64_t)((addr & 0x3FFFF) >> 4);
  d |= (uint64_t)1 << 16;
  d |= (uint64_t)(1024 >> 4) << 32;
  d |= (uint64_t)1 << 62;
  return d;
}

DEVI void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DEVI void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> DEVI void wgmma_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
template <int N> DEVI void fence_regs(float (&d)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(d[i]) :: "memory");
}

template <int N> DEVI void wgmma_bf16(float (&d)[N / 2], uint64_t da, uint64_t db);

DEVI void cluster_arrive() { asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory"); }
DEVI void cluster_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory"); }
DEVI void cluster_sync() { cluster_arrive(); cluster_wait(); }
DEVI void cluster_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
DEVI uint32_t mapa(uint32_t addr, uint32_t rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(addr), "r"(rank));
  return r;
}
DEVI uint32_t cluster_rank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
}
DEVI float4 ld_dsmem_v4(uint32_t addr) {
  float4 v;
  asm volatile("ld.shared::cluster.v4.f32 {%0, %1, %2, %3}, [%4];"
			   : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(addr) : "memory");
  return v;
}
DEVI void named_bar(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }

template <> __device__ __forceinline__ void wgmma_bf16<128>(float (&d)[64], uint64_t da, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\n"
	"wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "
	"{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, p, 1, 1, 0, 0;\n}\n"
	: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
	: "l"(da), "l"(db), "r"(1));
}

DEVI uint32_t nsw_pack_bf16(float lo, float hi) {
  __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&v);
}
DEVI void nsw_st_async_v4(uint32_t addr, float a, float b, float c, float d, uint32_t bar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
			   :: "r"(addr), "f"(a), "f"(b), "f"(c), "f"(d), "r"(bar) : "memory");
}
DEVI float4 nsw_lds128(uint32_t a) {
  float4 v;
  asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(a) : "memory");
  return v;
}
DEVI void nsw_sts128(uint32_t a, float x, float y, float z, float w) {
  asm volatile("st.shared.v4.f32 [%0], {%1, %2, %3, %4};" :: "r"(a), "f"(x), "f"(y), "f"(z), "f"(w) : "memory");
}
DEVI uint64_t nsw_gt() { uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
DEVI void nsw_stm_trans(uint32_t addr, uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"
			   :: "r"(addr), "r"(a), "r"(b), "r"(c), "r"(d) : "memory");
}

template <int MT, int STAGES, int SK, int KS>
struct NswCfg {
  static constexpr int X_BYTES = MT * 128, W_BYTES = 8192, STAGE_BYTES = W_BYTES + X_BYTES;
  static constexpr int NJ = MT / 8, JP = NJ / 2;
  static constexpr int num() {
	int m = 0;
	for (int r = 0; r < SK; ++r)
	  if (((r + 1) * JP) / SK - (r * JP) / SK > m) m = ((r + 1) * JP) / SK - (r * JP) / SK;
	return m;
  }
  static constexpr int NUM = num();
  static constexpr int RECV_BYTES = SK > 1 ? (SK - 1) * NUM * 128 * 32 : 0;
  static constexpr int XCH_BYTES = KS > 1 ? 128 * NJ * 16 : 0;
  static constexpr int OP = 64 * 2 + 16;
  static constexpr int TILE_OFF = (XCH_BYTES + 1023) / 1024 * 1024;
  static constexpr int OUT_END = TILE_OFF + MT * OP;
  static constexpr int RING = STAGES * STAGE_BYTES;
  static constexpr int MAIN_BYTES = (RING > OUT_END ? RING : OUT_END + 1023) / 1024 * 1024;
  static constexpr int SMEM = 1024 + MAIN_BYTES + RECV_BYTES + STAGES * 16 + 16;
};

template <int MT, int STAGES, int SK, int KS>
__global__ void __launch_bounds__((KS + 1) * 128, 1)
nsw_gemm(const __grid_constant__ CUtensorMap tmX, const uint8_t* __restrict__ wsw, __nv_bfloat16* __restrict__ out,
		 int M, int N, int KC, int flags, unsigned long long* __restrict__ dbg) {
  using C = NswCfg<MT, STAGES, SK, KS>;
  constexpr int W_BYTES = C::W_BYTES, STAGE_BYTES = C::STAGE_BYTES, NJ = C::NJ, JP = C::JP, NUM = C::NUM, OP = C::OP;
  extern __shared__ uint8_t smem_raw[];
  const uint32_t base = (smem_u32(smem_raw) + 1023) & ~1023u;
  const uint32_t recv = base + C::MAIN_BYTES;
  const uint32_t bar_full = recv + C::RECV_BYTES;
  const uint32_t bar_empty = bar_full + STAGES * 8;
  const uint32_t bar_recv = bar_empty + STAGES * 8;
  const int tid = threadIdx.x, wg = tid / 128;
  const int kz = SK > 1 ? (int)(blockIdx.x % SK) : 0;
  const int tile0 = blockIdx.y;
  const int row0 = tile0 * 64;
  const int xrows = M < MT ? M : MT;
  const int kc0 = (kz * KC) / SK, nkc = ((kz + 1) * KC) / SK - kc0;
  const bool stamp = dbg != nullptr && tid == 128;
  const size_t cta = (size_t)blockIdx.y * gridDim.x + blockIdx.x;
  if (stamp) dbg[cta * 4] = nsw_gt();
  if (tid == 0) {
	prefetch_tmap(&tmX);
	for (int s = 0; s < STAGES; ++s) {
	  mbar_init(bar_full + 8 * s, 1);
	  mbar_init(bar_empty + 8 * s, 1);
	}
	if (SK > 1) mbar_init(bar_recv, 1);
	asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if constexpr (SK > 1) {
	if (tid == 0)
	  mbar_expect_tx(bar_recv, (uint32_t)((SK - 1) * (((kz + 1) * JP) / SK - (kz * JP) / SK) * 128 * 32));
	cluster_arrive_relaxed();
  }
  if (wg == 0) {
	if (tid == 0) {
	  uint64_t pw, px;
	  if (flags & 1) pw = policy_evict_last();
	  else asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pw));
	  if (flags & 4) asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(px));
	  else px = policy_evict_last();
	  const uint32_t wtx = (flags & 8) ? 0 : W_BYTES, xtx = (flags & 16) ? 0 : xrows * 128;
	  const uint8_t* wp = wsw + (size_t)tile0 * KC * 8192;
	  const int pre = nkc < STAGES ? nkc : STAGES;
	  for (int it = 0; it < pre; ++it) {
		const uint32_t fb = bar_full + 8 * it;
		mbar_expect_tx(fb, wtx + xtx);
		if (wtx) bulk_load(base + it * STAGE_BYTES, wp + (size_t)(kc0 + it) * 8192, 8192, fb, pw);
	  }
	  asm volatile("griddepcontrol.wait;" ::: "memory");
	  asm volatile("fence.proxy.async.global;" ::: "memory");
	  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
	  if (xtx)
		for (int it = 0; it < pre; ++it) tma_load_3d(base + it * STAGE_BYTES + W_BYTES, &tmX, bar_full + 8 * it, 0, 0, kc0 + it, px);
	  for (int it = pre; it < nkc; ++it) {
		const int s = it % STAGES;
		if (it >= STAGES) mbar_wait(bar_empty + 8 * s, ((it / STAGES) - 1) & 1);
		const uint32_t fb = bar_full + 8 * s;
		const uint32_t sw = base + s * STAGE_BYTES;
		const int kc = kc0 + it;
		mbar_expect_tx(fb, wtx + xtx);
		if (wtx) bulk_load(sw, wp + (size_t)kc * 8192, 8192, fb, pw);
		if (xtx) tma_load_3d(sw + W_BYTES, &tmX, fb, 0, 0, kc, px);
	  }
	}
	return;
  }
  const int c = wg - 1;
  const int t = tid & 127;
  float acc[MT / 2];
#pragma unroll
  for (int i = 0; i < MT / 2; ++i) acc[i] = 0.f;
  int prev_s = -1;
  for (int it = c; it < nkc; it += KS) {
	const int s = it % STAGES;
	mbar_wait(bar_full + 8 * s, (it / STAGES) & 1);
	const uint32_t sw = base + s * STAGE_BYTES;
	wgmma_fence();
#pragma unroll
	for (int kk = 0; kk < 4; ++kk)
	  wgmma_bf16<MT>(acc, make_desc(sw + kk * 32), make_desc(sw + W_BYTES + kk * 32));
	wgmma_commit();
	wgmma_wait<1>();
	if (prev_s >= 0 && t == 0) mbar_arrive(bar_empty + 8 * prev_s);
	prev_s = s;
  }
  wgmma_wait<0>();
  fence_regs(acc);
  if (stamp) dbg[cta * 4 + 1] = nsw_gt();
  if constexpr (KS > 1) {
	asm volatile("bar.sync 1, 256;" ::: "memory");
#pragma unroll
	for (int jp = 0; jp < JP; ++jp) {
	  if ((jp & 1) != c) {
		const uint32_t a = base + (uint32_t)(((jp * 2) * 128 + t) * 16);
		nsw_sts128(a, acc[8 * jp], acc[8 * jp + 1], acc[8 * jp + 2], acc[8 * jp + 3]);
		nsw_sts128(a + 128 * 16, acc[8 * jp + 4], acc[8 * jp + 5], acc[8 * jp + 6], acc[8 * jp + 7]);
	  }
	}
	asm volatile("bar.sync 1, 256;" ::: "memory");
#pragma unroll
	for (int jp = 0; jp < JP; ++jp) {
	  if ((jp & 1) == c) {
		const uint32_t a = base + (uint32_t)(((jp * 2) * 128 + t) * 16);
		const float4 u = nsw_lds128(a), v = nsw_lds128(a + 128 * 16);
		acc[8 * jp] += u.x; acc[8 * jp + 1] += u.y; acc[8 * jp + 2] += u.z; acc[8 * jp + 3] += u.w;
		acc[8 * jp + 4] += v.x; acc[8 * jp + 5] += v.y; acc[8 * jp + 6] += v.z; acc[8 * jp + 7] += v.w;
	  }
	}
  }
  const int plo = (kz * JP) / SK, phi = ((kz + 1) * JP) / SK;
  if constexpr (SK > 1) {
	cluster_wait();
#pragma unroll
	for (int jp = 0; jp < JP; ++jp) {
	  int d = 0;
#pragma unroll
	  for (int r = 1; r < SK; ++r)
		if (jp >= (r * JP) / SK) d = r;
	  if (d != kz && (KS == 1 || (jp & 1) == c)) {
		const int q = (kz - d + SK) % SK - 1;
		const uint32_t off = (uint32_t)((((q * NUM + (jp - (d * JP) / SK)) * 2) * 128 + t) * 16);
		const uint32_t rb = mapa(bar_recv, d);
		nsw_st_async_v4(mapa(recv + off, d), acc[8 * jp], acc[8 * jp + 1], acc[8 * jp + 2], acc[8 * jp + 3], rb);
		nsw_st_async_v4(mapa(recv + off + 128 * 16, d), acc[8 * jp + 4], acc[8 * jp + 5], acc[8 * jp + 6],
						acc[8 * jp + 7], rb);
	  }
	}
	mbar_wait_cluster(bar_recv, 0);
	if (stamp) dbg[cta * 4 + 2] = nsw_gt();
#pragma unroll
	for (int q = 0; q < SK - 1; ++q) {
#pragma unroll
	  for (int jp = 0; jp < JP; ++jp) {
		if (jp >= plo && jp < phi && (KS == 1 || (jp & 1) == c)) {
		  const uint32_t off = (uint32_t)((((q * NUM + (jp - plo)) * 2) * 128 + t) * 16);
		  const float4 a = nsw_lds128(recv + off), b = nsw_lds128(recv + off + 128 * 16);
		  acc[8 * jp] += a.x; acc[8 * jp + 1] += a.y; acc[8 * jp + 2] += a.z; acc[8 * jp + 3] += a.w;
		  acc[8 * jp + 4] += b.x; acc[8 * jp + 5] += b.y; acc[8 * jp + 6] += b.z; acc[8 * jp + 7] += b.w;
		}
	  }
	}
  }
  const uint32_t tb = base + C::TILE_OFF;
  const int w = t / 32, l = tid & 31;
  {
	const int q = l >> 3, i8 = l & 7;
#pragma unroll
	for (int jp = 0; jp < JP; ++jp) {
	  if (jp >= plo && jp < phi && (KS == 1 || (jp & 1) == c)) {
		const int j = 2 * jp;
		const uint32_t addr = tb + (8 * (j - 2 * plo + (q >> 1)) + i8) * OP + (w * 16 + 8 * (q & 1)) * 2;
		nsw_stm_trans(addr, nsw_pack_bf16(acc[4 * j], acc[4 * j + 1]), nsw_pack_bf16(acc[4 * j + 2], acc[4 * j + 3]),
					  nsw_pack_bf16(acc[4 * j + 4], acc[4 * j + 5]), nsw_pack_bf16(acc[4 * j + 6], acc[4 * j + 7]));
	  }
	}
  }
  asm volatile("bar.sync %0, 128;" :: "r"(3 + c) : "memory");
  const uint8_t* tile = smem_raw + (tb - smem_u32(smem_raw));
#pragma unroll
  for (int jp = 0; jp < JP; ++jp) {
	if (jp >= plo && jp < phi && (KS == 1 || (jp & 1) == c)) {
	  const int tlo = 16 * jp, nt = min(16, M - tlo);
	  const int tr = t >> 3, c16 = t & 7;
	  if (tr < nt) {
		const uint4 v = *reinterpret_cast<const uint4*>(tile + (tlo - 16 * plo + tr) * OP + c16 * 16);
		*reinterpret_cast<uint4*>(out + (size_t)(tlo + tr) * N + row0 + c16 * 8) = v;
	  }
	}
  }
  if (stamp) dbg[cta * 4 + 3] = nsw_gt();
}

static PFN_cuTensorMapEncodeTiled_v12000 nsw_get_encode() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
	cudaDriverEntryPointQueryResult q;
	void* p = nullptr;
	cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q);
	fn = (PFN_cuTensorMapEncodeTiled_v12000)p;
  }
  return fn;
}

template <int MT, int STAGES, int SK, int KS>
static int nsw_launch_t(const void* wsw, const void* x, void* out, int M, int N, int K, int query, cudaStream_t st,
						int flags, unsigned long long* dbg) {
  using C = NswCfg<MT, STAGES, SK, KS>;
  constexpr int SMEM = C::SMEM;
  auto kern = nsw_gemm<MT, STAGES, SK, KS>;
  static bool init = false;
  if (!init) {
	if (SMEM > 227 * 1024 || cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM) != cudaSuccess) {
	  cudaGetLastError();
	  return -1;
	}
	init = true;
  }
  const int KC = K / 64;
  if (N % 64 != 0 || K % 64 != 0 || M < 1 || M > MT || KC < SK * KS) return -3;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(SK, N / 64, 1);
  cfg.blockDim = dim3((KS + 1) * 128);
  cfg.dynamicSmemBytes = SMEM;
  cfg.stream = st;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = SK;
  at[0].val.clusterDim.y = 1;
  at[0].val.clusterDim.z = 1;
  if (SK > 1) {
	cfg.attrs = at;
	cfg.numAttrs = 1;
  }
  if (query) {
	if (SK == 1) return 1;
	int ncl = 0;
	if (cudaOccupancyMaxActiveClusters(&ncl, kern, &cfg) != cudaSuccess) {
	  cudaGetLastError();
	  return -4;
	}
	return ncl;
  }
  CUtensorMap tm;
  cuuint64_t gd[3] = {64, (cuuint64_t)M, (cuuint64_t)KC};
  cuuint64_t gs[2] = {(cuuint64_t)K * 2, 128};
  cuuint32_t bx[3] = {64, (cuuint32_t)M, 1}, es[3] = {1, 1, 1};
  CUresult cr = nsw_get_encode()(&tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, const_cast<void*>(x), gd, gs, bx, es,
								 CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
								 CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (cr != CUDA_SUCCESS) return 2000 + (int)cr;
  {
	static cudaLaunchAttribute pat[4];
	unsigned na = 0;
	for (unsigned i = 0; i < cfg.numAttrs; ++i) pat[na++] = cfg.attrs[i];
	pat[na].id = cudaLaunchAttributeProgrammaticStreamSerialization;
	pat[na].val.programmaticStreamSerializationAllowed = 1;
	cfg.attrs = pat;
	cfg.numAttrs = na + 1;
  }
  cudaError_t e = cudaLaunchKernelEx(&cfg, kern, tm, (const uint8_t*)wsw, (__nv_bfloat16*)out, M, N, KC, flags, dbg);
  return e == cudaSuccess ? 0 : 1000 + (int)e;
}

int nsw_run(int cfg_id, const void* wsw, const void* x, void* out, int M, int N, int K, int query, cudaStream_t st,
			int flags, unsigned long long* dbg) {
  switch (cfg_id) {
	case 0: return nsw_launch_t<128, 8, 2, 1>(wsw, x, out, M, N, K, query, st, flags, dbg);
	case 1: return nsw_launch_t<128, 8, 3, 1>(wsw, x, out, M, N, K, query, st, flags, dbg);
	default: return -100;
  }
}
"""
NSW_CPP = r"""#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

int nsw_run(int cfg_id, const void* wsw, const void* x, void* out, int M, int N, int K, int query, cudaStream_t st,
			int flags, unsigned long long* dbg);
int64_t nswrun(int64_t cfg_id, torch::Tensor wsw, torch::Tensor x, torch::Tensor out, int64_t M, int64_t N, int64_t K,
			   int64_t query, int64_t flags, c10::optional<torch::Tensor> dbg) {
  unsigned long long* d = dbg.has_value() ? (unsigned long long*)dbg->data_ptr() : nullptr;
  int r = nsw_run((int)cfg_id, wsw.data_ptr(), x.data_ptr(), out.data_ptr(), (int)M, (int)N, (int)K, (int)query,
				  at::cuda::getCurrentCUDAStream(), (int)flags, d);
  TORCH_CHECK(query || r == 0, "nsw gemm launch failed: ", r);
  return r;
}
"""
NSW_CFG = {(128, 8, 2, 1): 0, (128, 8, 3, 1): 1}
NSW_PLAN = {'qkv_gate': ((128, 8, 3, 1), 0), 'pooler': ((128, 8, 2, 1), 0)}
NSW_LO = 96
_nsw = None


def _build_nsw():
    global _nsw
    if _nsw is None:
        _nsw = load_inline(name="muse_nsw_6ecaf2e645_pdl", cpp_sources=NSW_CPP, cuda_sources=NSW_CU, functions=["nswrun"],
                           extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-std=c++20",
                                              "--expt-relaxed-constexpr"])
    return _nsw


_prepare_nsw_base = _P_prepare
_kernel_fn_nsw_base = _P_kernel_fn


def _P_prepare(weights):
    state = _prepare_nsw_base(weights)
    state["nsw"] = {}
    try:
        mod = _build_nsw()
    except Exception as e:
        print("nsw module unavailable:", repr(e)[:300])
        return state
    for layer, (c, fl) in NSW_PLAN.items():
        n, k = weights[layer].shape
        p = state["packed"][layer]
        x = torch.zeros((c[0], k), dtype=torch.bfloat16, device="cuda")
        o = torch.empty((c[0], n), dtype=torch.bfloat16, device="cuda")
        try:
            q = mod.nswrun(NSW_CFG[c], p, x, o, c[0], n, k, 1, fl, None)
            if q <= 0 or (c[2] > 1 and q < n // 64):
                continue
            x.normal_()
            mod.nswrun(NSW_CFG[c], p, x, o, c[0], n, k, 0, fl, None)
            r = x.float() @ weights[layer].float().T
            ok = bool(((o.float() - r).norm() <= 1e-2 * r.norm()).item())
        except Exception as e:
            print("nsw trial launch failed:", repr(e)[:300])
            ok = False
        if ok:
            state["nsw"][layer] = (c, fl)
    torch.cuda.synchronize()
    return state


def _P_kernel_fn(data, state):
    x, cfg = data["x"], data["config"]
    m = x.shape[0]
    e = state.get("nsw", {}).get(cfg["layer"]) if NSW_LO < m <= 128 else None
    if e is not None and m <= e[0][0] and x.is_contiguous() and x.data_ptr() % 16 == 0:
        (c, fl), layer, n, k = e, cfg["layer"], cfg["n"], cfg["k"]
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        _nsw.nswrun(NSW_CFG[c], state["packed"][layer], x, out, m, n, k, 0, fl, None)
        return out
    return _kernel_fn_nsw_base(data, state)



CFSK_CU = r"""#define SK_DBG_ON 0

#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <string.h>
#include <stdio.h>

#define DEVI __device__ __forceinline__

DEVI uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

DEVI void mbar_init(uint32_t bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count));
}
DEVI void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
DEVI void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory");
}
DEVI void mbar_arrive_cluster(uint32_t bar_cluster_addr) {
  asm volatile("mbarrier.arrive.shared::cluster.b64 _, [%0];" :: "r"(bar_cluster_addr) : "memory");
}
DEVI void st_async_v2(uint32_t addr, float a, float b, uint32_t bar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];"
			   :: "r"(addr), "f"(a), "f"(b), "r"(bar) : "memory");
}
DEVI void bulk_s2c(uint32_t dst_cluster, uint32_t src_cta, uint32_t bytes, uint32_t bar_cluster) {
  asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
			   :: "r"(dst_cluster), "r"(src_cta), "r"(bytes), "r"(bar_cluster) : "memory");
}
DEVI void bulk_load(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
			   :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
DEVI void mbar_wait(uint32_t bar, uint32_t phase) {
  asm volatile("{\n.reg .pred P1;\nLAB_WAIT:\n"
			   "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
			   "@P1 bra DONE;\nbra LAB_WAIT;\nDONE:\n}\n" :: "r"(bar), "r"(phase) : "memory");
}
DEVI void mbar_wait_cluster(uint32_t bar, uint32_t phase) {
  asm volatile("{\n.reg .pred P1;\nLAB_WAIT:\n"
			   "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P1, [%0], %1;\n"
			   "@P1 bra DONE;\nbra LAB_WAIT;\nDONE:\n}\n" :: "r"(bar), "r"(phase) : "memory");
}

DEVI uint64_t policy_evict_first() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
  return p;
}
DEVI uint64_t policy_evict_last() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p));
  return p;
}
DEVI void prefetch_tmap(const CUtensorMap* tm) {
  asm volatile("prefetch.tensormap [%0];" :: "l"(tm) : "memory");
}

DEVI void tma_load_2d(uint32_t dst, const CUtensorMap* tm, uint32_t bar, int c0, int c1, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
			   " [%0], [%1, {%3, %4}], [%2], %5;"
			   :: "r"(dst), "l"(tm), "r"(bar), "r"(c0), "r"(c1), "l"(pol) : "memory");
}
DEVI void tma_load_2d_mc(uint32_t dst, const CUtensorMap* tm, uint32_t bar, int c0, int c1, uint16_t mask,
						 uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster"
			   ".L2::cache_hint [%0], [%1, {%3, %4}], [%2], %5, %6;"
			   :: "r"(dst), "l"(tm), "r"(bar), "r"(c0), "r"(c1), "h"(mask), "l"(pol) : "memory");
}
DEVI void tma_load_3d(uint32_t dst, const CUtensorMap* tm, uint32_t bar, int c0, int c1, int c2, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
			   " [%0], [%1, {%3, %4, %5}], [%2], %6;"
			   :: "r"(dst), "l"(tm), "r"(bar), "r"(c0), "r"(c1), "r"(c2), "l"(pol) : "memory");
}
DEVI void tma_load_3d_mc(uint32_t dst, const CUtensorMap* tm, uint32_t bar, int c0, int c1, int c2, uint16_t mask,
						 uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster"
			   ".L2::cache_hint [%0], [%1, {%3, %4, %5}], [%2], %6, %7;"
			   :: "r"(dst), "l"(tm), "r"(bar), "r"(c0), "r"(c1), "r"(c2), "h"(mask), "l"(pol) : "memory");
}
DEVI void tma_load_4d(uint32_t dst, const CUtensorMap* tm, uint32_t bar, int c0, int c1, int c2, int c3,
					  uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
			   " [%0], [%1, {%3, %4, %5, %6}], [%2], %7;"
			   :: "r"(dst), "l"(tm), "r"(bar), "r"(c0), "r"(c1), "r"(c2), "r"(c3), "l"(pol) : "memory");
}

DEVI uint64_t make_desc(uint32_t addr) {
  uint64_t d = 0;
  d |= (uint64_t)((addr & 0x3FFFF) >> 4);
  d |= (uint64_t)1 << 16;
  d |= (uint64_t)(1024 >> 4) << 32;
  d |= (uint64_t)1 << 62;
  return d;
}

DEVI void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DEVI void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> DEVI void wgmma_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
template <int N> DEVI void fence_regs(float (&d)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(d[i]) :: "memory");
}

template <int N> DEVI void wgmma_bf16(float (&d)[N / 2], uint64_t da, uint64_t db);

DEVI void cluster_arrive() { asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory"); }
DEVI void cluster_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory"); }
DEVI void cluster_sync() { cluster_arrive(); cluster_wait(); }
DEVI void cluster_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
DEVI uint32_t mapa(uint32_t addr, uint32_t rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(addr), "r"(rank));
  return r;
}
DEVI uint32_t cluster_rank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
}
DEVI float4 ld_dsmem_v4(uint32_t addr) {
  float4 v;
  asm volatile("ld.shared::cluster.v4.f32 {%0, %1, %2, %3}, [%4];"
			   : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(addr) : "memory");
  return v;
}
DEVI void named_bar(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }

#include <cudaTypedefs.h>
#ifndef C12_TRE
#define C12_TRE 3
#endif
#define C12_BLK (1536 + (C12_TRE > 3 ? 32 : 16))
#ifndef C12_DBG
#define C12_DBG 0
#endif
static PFN_cuTensorMapEncodeTiled_v12000 cf_get_encode() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
	cudaDriverEntryPointQueryResult q;
	void* p = nullptr;
	cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q);
	fn = (PFN_cuTensorMapEncodeTiled_v12000)p;
  }
  return fn;
}
static int cf_xmap(CUtensorMap* tm, const void* x, int M, int K) {
  cuuint64_t gd[3] = {64, (cuuint64_t)M, (cuuint64_t)(K / 64)}, gs[2] = {(cuuint64_t)K * 2, 128};
  cuuint32_t bx[3] = {64, (cuuint32_t)M, 1}, es[3] = {1, 1, 1};
  return (int)cf_get_encode()(tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, const_cast<void*>(x), gd, gs, bx, es,
							  CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
							  CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}
template <int N> __device__ __forceinline__ void wgmma_rs(float (&d)[N / 2], const uint32_t (&a)[4], uint64_t db);

template <> __device__ __forceinline__ void wgmma_rs<8>(float (&d)[4], const uint32_t (&a)[4], uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %9, 0;\n"
	"wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 "
	"{%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, p, 1, 1, 0;\n}\n"
	: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
	: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));
}

template <> __device__ __forceinline__ void wgmma_rs<16>(float (&d)[8], const uint32_t (&a)[4], uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %13, 0;\n"
	"wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 "
	"{%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, p, 1, 1, 0;\n}\n"
	: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
	: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));
}

template <> __device__ __forceinline__ void wgmma_rs<32>(float (&d)[16], const uint32_t (&a)[4], uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\n"
	"wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "
	"{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, p, 1, 1, 0;\n}\n"
	: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
	: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));
}

DEVI uint64_t cf_gtimer() { uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
DEVI float4 cf_ld_relaxed_v4(const float* p) {
  float4 v;
  asm volatile("ld.relaxed.gpu.global.v4.f32 {%0, %1, %2, %3}, [%4];"
			   : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p) : "memory");
  return v;
}
DEVI void cf_st_relaxed_v4(float* p, float4 v) {
  asm volatile("st.relaxed.gpu.global.v4.f32 [%0], {%1, %2, %3, %4};"
			   :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
}
DEVI bool cf_pending(const float4& v) {
  return (__float_as_uint(v.x) == 0xFFFFFFFFu) | (__float_as_uint(v.y) == 0xFFFFFFFFu) |
		 (__float_as_uint(v.z) == 0xFFFFFFFFu) | (__float_as_uint(v.w) == 0xFFFFFFFFu);
}
DEVI uint4 cf_lds128(uint32_t a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
  return v;
}

DEVI uint32_t c12_pair(uint32_t m, uint32_t sel, uint32_t er) { return __byte_perm(m, 0x40404040u, sel) | (er & 0x87008700u); }
DEVI void c12_step(uint32_t (&a)[4], uint32_t m0, uint32_t m1, uint32_t e) {
  a[0] = c12_pair(m0, 0x4140, e);
  a[1] = c12_pair(m0, 0x4342, e << 4);
  a[2] = c12_pair(m1, 0x4140, e << 8);
  a[3] = c12_pair(m1, 0x4342, __funnelshift_l(e, e, 12));
}
DEVI void c12_patch(uint32_t (&a)[4][4], uint32_t v, int l) {
  const uint32_t idx = (((v >> 5) & 31u) == (uint32_t)l) ? ((v >> 1) & 15u) : 16u, sh = (v & 1u) * 16u;
  const uint32_t keep = ~(0xFFFFu << sh), val = (v >> 16) << sh;
#pragma unroll
  for (int kk = 0; kk < 4; ++kk)
#pragma unroll
	for (int j = 0; j < 4; ++j)
	  a[kk][j] = idx == (uint32_t)(kk * 4 + j) ? (a[kk][j] & keep) | val : a[kk][j];
}
DEVI uint4 c12_block_raw(uint32_t (&a)[4][4], uint32_t blk, int l) {
  const uint4 ml = cf_lds128(blk + l * 16), mh = cf_lds128(blk + 512 + l * 16), ev = cf_lds128(blk + 1024 + l * 16);
  const uint4 tr = cf_lds128(blk + 1536);
  c12_step(a[0], ml.x, ml.y, ev.x);
  c12_step(a[1], ml.z, ml.w, ev.y);
  c12_step(a[2], mh.x, mh.y, ev.z);
  c12_step(a[3], mh.z, mh.w, ev.w);
  return tr;
}
DEVI void c12_block(uint32_t (&a)[4][4], uint32_t blk, int l, bool valid = true) {
  const uint4 ml = cf_lds128(blk + l * 16), mh = cf_lds128(blk + 512 + l * 16), ev = cf_lds128(blk + 1024 + l * 16);
#ifdef CF_NOPATCH
  const uint4 tr = make_uint4(0u, 0u, 0u, 0u);
#else
  const uint4 tr = cf_lds128(blk + 1536);
#endif
  c12_step(a[0], ml.x, ml.y, ev.x);
  c12_step(a[1], ml.z, ml.w, ev.y);
  c12_step(a[2], mh.x, mh.y, ev.z);
  c12_step(a[3], mh.z, mh.w, ev.w);
  if (__any_sync(0xFFFFFFFFu, valid && tr.x != 0u)) {
	c12_patch(a, tr.y, l);
	if (tr.x > 1) c12_patch(a, tr.z, l);
	if (tr.x > 2) c12_patch(a, tr.w, l);
#if C12_TRE > 3
	if (tr.x > 3) {
	  const uint4 t2 = cf_lds128(blk + 1552);
	  c12_patch(a, t2.x, l);
	  if (tr.x > 4) c12_patch(a, t2.y, l);
	  if (tr.x > 5) c12_patch(a, t2.z, l);
	  if (tr.x > 6) c12_patch(a, t2.w, l);
	}
#endif
  }
}

__global__ void c12_decode_k(const uint8_t* __restrict__ cw, const float* __restrict__ scl, __nv_bfloat16* __restrict__ out,
							 int KC, int RB) {
  const int u = blockIdx.x, t = u / KC, kc = u % KC;
  const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
  const uint8_t* blk = cw + ((size_t)u * (RB / 16) + w) * C12_BLK;
  uint32_t a[4][4];
  {
	const uint4 ml = *reinterpret_cast<const uint4*>(blk + l * 16), mh = *reinterpret_cast<const uint4*>(blk + 512 + l * 16),
				ev = *reinterpret_cast<const uint4*>(blk + 1024 + l * 16), tr = *reinterpret_cast<const uint4*>(blk + 1536);
	c12_step(a[0], ml.x, ml.y, ev.x);
	c12_step(a[1], ml.z, ml.w, ev.y);
	c12_step(a[2], mh.x, mh.y, ev.z);
	c12_step(a[3], mh.z, mh.w, ev.w);
	if (tr.x) {
	  c12_patch(a, tr.y, l);
	  if (tr.x > 1) c12_patch(a, tr.z, l);
	  if (tr.x > 2) c12_patch(a, tr.w, l);
#if C12_TRE > 3
	  const uint4 t2 = *reinterpret_cast<const uint4*>(blk + 1552);
	  if (tr.x > 3) c12_patch(a, t2.x, l);
	  if (tr.x > 4) c12_patch(a, t2.y, l);
	  if (tr.x > 5) c12_patch(a, t2.z, l);
	  if (tr.x > 6) c12_patch(a, t2.w, l);
#endif
	}
  }
  const int K = KC * 64;
  const int r0 = t * RB + w * 16 + l / 4;
  const float s0 = scl[r0], s1 = scl[r0 + 8];
  for (int kk = 0; kk < 4; ++kk) {
	const int k0 = kc * 64 + kk * 16 + (l % 4) * 2;
	for (int j = 0; j < 4; ++j) {
	  const int r = r0 + (j & 1) * 8, k = k0 + (j >> 1) * 8;
	  const float sc = (j & 1) ? s1 : s0;
	  __nv_bfloat162 v = *reinterpret_cast<__nv_bfloat162*>(&a[kk][j]);
	  out[(size_t)r * K + k] = __float2bfloat16_rn(__bfloat162float(v.x) * sc);
	  out[(size_t)r * K + k + 1] = __float2bfloat16_rn(__bfloat162float(v.y) * sc);
	}
  }
}

template <int MT, int CPS, int STAGES, int NACC, int HB, int NCW, bool XT>
__global__ void __launch_bounds__(128 * (1 + NCW), 1)
cflat_gemm(const uint8_t* __restrict__ cw, const __nv_bfloat16* __restrict__ xg, __nv_bfloat16* __restrict__ out,
		   float* __restrict__ ws, const float* __restrict__ scl, int M, int N, int LKC, int S, int H,
		   unsigned long long* dbg, const __grid_constant__ CUtensorMap tmx) {
#if !C12_DBG
  dbg = nullptr;
#endif
  static_assert(STAGES % NCW == 0, "STAGES must be a multiple of NCW");
  constexpr int UB = 4 * C12_BLK;
  constexpr int X_BYTES = CPS * MT * 128;
  constexpr int W_BYTES = CPS * UB;
  constexpr int STAGE_BYTES = (X_BYTES + W_BYTES + 1023) / 1024 * 1024;
  constexpr int PITCH = 64 + 4;
  constexpr int RED_BYTES = MT * PITCH * 4;
  constexpr int PSUM_BYTES = 64 * MT * 4;
  constexpr int F4 = MT / 8;
  extern __shared__ uint8_t smem_raw[];
  const uint32_t base = (smem_u32(smem_raw) + 1023) & ~1023u;
  uint8_t* base_ptr = smem_raw + (base - smem_u32(smem_raw));
  float* red = reinterpret_cast<float*>(base_ptr + STAGES * STAGE_BYTES);
  float4* psum = reinterpret_cast<float4*>(base_ptr + STAGES * STAGE_BYTES + RED_BYTES);
  constexpr int CMB_OFF = STAGES * STAGE_BYTES + RED_BYTES + PSUM_BYTES;
  constexpr int ZB_OFF = ((CMB_OFF + (NCW > 1 ? PSUM_BYTES : 0) + 1023) / 1024) * 1024;
  const uint32_t zb = base + ZB_OFF;
  const uint32_t bar_full = base + ZB_OFF + MT * 128;
  const uint32_t bar_empty = bar_full + STAGES * 8;

  const int tid = threadIdx.x, wg = tid >> 7;
  const int KC = 1 << LKC;
  const int t = blockIdx.x, kz = blockIdx.y;
  const int c = t * S + kz;
  const int u0 = (t << LKC) + (kz == 0 ? 0 : KC - (S - kz) * H);
  const int u1 = (t << LKC) + KC - (S - 1 - kz) * H;
  if (dbg && tid == 0) dbg[c * 8 + 0] = cf_gtimer();
  const int K = KC * 64;

  if (tid == 0) {
	for (int s = 0; s < STAGES; ++s) {
	  mbar_init(bar_full + 8 * s, XT ? 1 : 128 + 1);
	  mbar_init(bar_empty + 8 * s, 1);
	}
	asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
#ifdef CF_EARLY
	{
	  int u = u0, kc = u0 & (KC - 1);
	  for (int it = 0; it < STAGES && u < u1; ++it) {
		const int n = min(min(CPS, KC - kc), u1 - u);
		const uint32_t fb = bar_full + 8 * it, sx = base + it * STAGE_BYTES;
		if constexpr (XT) {
		  mbar_expect_tx(fb, n * (UB + M * 128));
		  bulk_load(sx + X_BYTES, cw + (size_t)u * UB, n * UB, fb, 0x12F0000000000000ull);
		  for (int j = 0; j < n; ++j) tma_load_3d(sx + j * MT * 128, &tmx, fb, 0, 0, kc + j, 0x14F0000000000000ull);
		} else {
		  mbar_expect_tx(fb, n * UB);
		  bulk_load(sx + X_BYTES, cw + (size_t)u * UB, n * UB, fb, 0x12F0000000000000ull);
		}
		u += n;
		kc += n;
		if (kc == KC) kc = 0;
	  }
	}
#endif
  }
  __syncthreads();

  if (wg == 0) {
	const uint64_t pw = 0x12F0000000000000ull;
	int u = u0, kc = u0 & (KC - 1);
	int s = 0, ph = 0, it = 0;
	while (u < u1) {
	  const int n = min(min(CPS, KC - kc), u1 - u);
	  if (it >= STAGES) mbar_wait(bar_empty + 8 * s, ph ^ 1);
	  const uint32_t fb = bar_full + 8 * s;
	  const uint32_t sx = base + s * STAGE_BYTES;
#ifdef CF_EARLY
	  if (tid == 0 && it >= STAGES) {
#else
	  if (tid == 0) {
#endif
		if (dbg && it == 0) dbg[c * 8 + 3] = cf_gtimer();
		if constexpr (XT) {
		  mbar_expect_tx(fb, n * (UB + M * 128));
		  bulk_load(sx + X_BYTES, cw + (size_t)u * UB, n * UB, fb, pw);
		  for (int j = 0; j < n; ++j) tma_load_3d(sx + j * MT * 128, &tmx, fb, 0, 0, kc + j, 0x14F0000000000000ull);
		} else {
		  mbar_expect_tx(fb, n * UB);
		  bulk_load(sx + X_BYTES, cw + (size_t)u * UB, n * UB, fb, pw);
		}
	  }
	  if constexpr (!XT) {
		for (int e = tid; e < n * MT * 8; e += 128) {
		  const int j = e / (MT * 8), rem = e - j * (MT * 8), row = rem >> 3, c16 = rem & 7;
		  const __nv_bfloat16* src = xg + (size_t)(row < M ? row : 0) * K + (kc + j) * 64 + c16 * 8;
		  const uint32_t dst = sx + j * MT * 128 + row * 128 + ((c16 ^ (row & 7)) << 4);
		  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(row < M ? 16 : 0) : "memory");
		}
		asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(fb) : "memory");
	  }
	  u += n;
	  kc += n;
	  if (kc == KC) kc = 0;
	  ++it;
	  if (++s == STAGES) { s = 0; ph ^= 1; }
	}
	if (tid == 0) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
	if (kz == 0 && S > 1) {
	  const int nh = S - 1;
	  float4 sum[F4];
#pragma unroll
	  for (int i = 0; i < F4; ++i) sum[i] = make_float4(0.f, 0.f, 0.f, 0.f);
	  const float4 sent = make_float4(__uint_as_float(0xFFFFFFFFu), __uint_as_float(0xFFFFFFFFu),
									  __uint_as_float(0xFFFFFFFFu), __uint_as_float(0xFFFFFFFFu));
	  for (int h0 = 1; h0 <= nh; h0 += HB) {
		float4 v[HB][F4];
		uint32_t need = 0;
#pragma unroll
		for (int hb = 0; hb < HB; ++hb)
		  if (h0 + hb <= nh) need |= ((1u << F4) - 1u) << (hb * F4);
		while (need) {
#pragma unroll
		  for (int hb = 0; hb < HB; ++hb)
#pragma unroll
			for (int i = 0; i < F4; ++i)
			  if (need & (1u << (hb * F4 + i)))
				v[hb][i] = cf_ld_relaxed_v4(ws + (size_t)(c + h0 + hb) * (64 * MT) + (i * 128 + tid) * 4);
#pragma unroll
		  for (int hb = 0; hb < HB; ++hb)
#pragma unroll
			for (int i = 0; i < F4; ++i) {
			  const uint32_t bit = 1u << (hb * F4 + i);
			  if ((need & bit) && !cf_pending(v[hb][i])) {
				need &= ~bit;
				sum[i].x += v[hb][i].x; sum[i].y += v[hb][i].y; sum[i].z += v[hb][i].z; sum[i].w += v[hb][i].w;
				cf_st_relaxed_v4(ws + (size_t)(c + h0 + hb) * (64 * MT) + (i * 128 + tid) * 4, sent);
			  }
			}
		}
	  }
#pragma unroll
	  for (int i = 0; i < F4; ++i) psum[i * 128 + tid] = sum[i];
	  if (dbg && tid == 0) dbg[c * 8 + 4] = cf_gtimer();
	  named_bar(2, 256);
	}
  } else {
	const int cw_id = wg - 1;
	const int ct = tid - 128 * wg, w = ct >> 5, l = ct & 31;
	const int r = w * 16 + l / 4;
	float s0 = 0.f, s1 = 0.f;
	if (cw_id == 0 && kz == 0) { s0 = scl[t * 64 + r]; s1 = scl[t * 64 + r + 8]; }
	for (int i = tid - 128; i < MT * 8; i += 128 * NCW) *reinterpret_cast<uint4*>(base_ptr + ZB_OFF + i * 16) = make_uint4(0u, 0u, 0u, 0u);
	if constexpr (XT) {
	  for (int i = tid - 128; i < STAGES * CPS * (MT - M) * 8; i += 128 * NCW) {
		const int sj = i / ((MT - M) * 8), rem = i - sj * ((MT - M) * 8);
		const int ss = sj / CPS, j = sj - ss * CPS;
		*reinterpret_cast<uint4*>(base_ptr + ss * STAGE_BYTES + j * MT * 128 + M * 128 + rem * 16) = make_uint4(0u, 0u, 0u, 0u);
	  }
	}
	asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
	named_bar(1, 128 * NCW);
	float acc[NACC][MT / 2];
#pragma unroll
	for (int a = 0; a < NACC; ++a)
#pragma unroll
	  for (int i = 0; i < MT / 2; ++i) acc[a][i] = 0.f;
	const int nit = (u1 - u0 + CPS - 1) / CPS;
	for (int it = cw_id; it < nit; it += NCW) {
	  const int s = it % STAGES, ph = (it / STAGES) & 1;
	  const int n = min(CPS, u1 - u0 - it * CPS);
	  mbar_wait(bar_full + 8 * s, ph);
	  if (dbg && tid == 128 && it == 0) dbg[c * 8 + 1] = cf_gtimer();
	  const uint32_t sx = base + s * STAGE_BYTES;
	  const uint32_t sw = sx + X_BYTES;
#pragma unroll
	  for (int j = 0; j < CPS; ++j) {
		uint32_t a[4][4];
		c12_block(a, sw + j * UB + w * C12_BLK, l, j < n);
		wgmma_fence();
#pragma unroll
		for (int kk = 0; kk < 4; ++kk) {
		  const uint64_t db = make_desc((j < n ? sx + j * MT * 128 : zb) + kk * 32);
		  wgmma_rs<MT>(acc[(j * 4 + kk) % NACC], a[kk], db);
		}
	  }
	  wgmma_commit();
	  wgmma_wait<0>();
	  if (ct == 0) mbar_arrive(bar_empty + 8 * s);
	}
#pragma unroll
	for (int a = 0; a < NACC; ++a) fence_regs(acc[a]);
#pragma unroll
	for (int a = 1; a < NACC; ++a)
#pragma unroll
	  for (int i = 0; i < MT / 2; ++i) acc[0][i] += acc[a][i];
	if (NCW > 1) {
	  float4* cmb = reinterpret_cast<float4*>(base_ptr + CMB_OFF);
	  if (cw_id == 1) {
#pragma unroll
		for (int i = 0; i < F4; ++i) cmb[i * 128 + ct] = make_float4(acc[0][4 * i], acc[0][4 * i + 1], acc[0][4 * i + 2], acc[0][4 * i + 3]);
	  }
	  named_bar(4, 256);
	  if (cw_id == 0) {
#pragma unroll
		for (int i = 0; i < F4; ++i) {
		  const float4 p = cmb[i * 128 + ct];
		  acc[0][4 * i] += p.x; acc[0][4 * i + 1] += p.y; acc[0][4 * i + 2] += p.z; acc[0][4 * i + 3] += p.w;
		}
	  }
	}
	if (dbg && tid == 128) dbg[c * 8 + 2] = cf_gtimer();
	if (cw_id != 0) {
	} else if (kz != 0) {
	  float* slot = ws + (size_t)c * (64 * MT);
#pragma unroll
	  for (int i = 0; i < F4; ++i)
		cf_st_relaxed_v4(slot + (i * 128 + ct) * 4, make_float4(acc[0][4 * i], acc[0][4 * i + 1], acc[0][4 * i + 2], acc[0][4 * i + 3]));
	} else {
	  if (S > 1) {
		named_bar(2, 256);
#pragma unroll
		for (int i = 0; i < F4; ++i) {
		  const float4 p = psum[i * 128 + ct];
		  acc[0][4 * i] += p.x; acc[0][4 * i + 1] += p.y; acc[0][4 * i + 2] += p.z; acc[0][4 * i + 3] += p.w;
		}
	  }
#pragma unroll
	  for (int i = 0; i < MT / 8; ++i) {
		const int tk = i * 8 + (l % 4) * 2;
		red[tk * PITCH + r] = acc[0][4 * i + 0] * s0;
		red[(tk + 1) * PITCH + r] = acc[0][4 * i + 1] * s0;
		red[tk * PITCH + r + 8] = acc[0][4 * i + 2] * s1;
		red[(tk + 1) * PITCH + r + 8] = acc[0][4 * i + 3] * s1;
	  }
	  named_bar(5, 128);
	  const int mvalid = M < MT ? M : MT;
	  for (int i = ct; i < mvalid * 16; i += 128) {
		const int tt = i >> 4, r4 = (i & 15) * 4;
		const float4 v = *reinterpret_cast<const float4*>(red + tt * PITCH + r4);
		__nv_bfloat162 lo = __floats2bfloat162_rn(v.x, v.y), hi = __floats2bfloat162_rn(v.z, v.w);
		uint2 pk;
		pk.x = *reinterpret_cast<uint32_t*>(&lo);
		pk.y = *reinterpret_cast<uint32_t*>(&hi);
		*reinterpret_cast<uint2*>(out + (size_t)tt * N + t * 64 + r4) = pk;
	  }
	}
	if (dbg && tid == 128) dbg[c * 8 + 6] = cf_gtimer();
  }
}

template <int MT, int CPS, int STAGES, int NACC, int HB, int NCW, bool XT>
static int cflat_launch_t(const void* cw, const void* x, void* out, float* ws, const float* scl, int M, int N, int K,
						  int S, int H, unsigned long long* dbg, int query, cudaStream_t st) {
  constexpr int STAGE_BYTES = (CPS * MT * 128 + CPS * 4 * C12_BLK + 1023) / 1024 * 1024;
  constexpr int SMEM = 1024 + ((STAGES * STAGE_BYTES + MT * 68 * 4 + 64 * MT * 4 * (NCW > 1 ? 2 : 1) + 1023) / 1024) * 1024 +
					   MT * 128 + STAGES * 16;
  auto kern = cflat_gemm<MT, CPS, STAGES, NACC, HB, NCW, XT>;
  static int per_sm = -1;
  if (per_sm < 0) {
	if (SMEM > 227 * 1024 || cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM) != cudaSuccess) {
	  cudaGetLastError();
	  return -1;
	}
	int dev = 0, nsm = 0, b = 0;
	cudaGetDevice(&dev);
	cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
	cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b, kern, 128 * (1 + NCW), SMEM);
	per_sm = b * nsm;
  }
  if (M < 1 || M > MT || N % 64 != 0 || K % 64 != 0) return -3;
  const int KC = K / 64;
  int LKC = 0;
  while ((1 << LKC) < KC) ++LKC;
  if ((1 << LKC) != KC) return -2;
  if (S < 1 || (S - 1) * H >= KC || (S > 1 && H < 1)) return -4;
  const int G = (N / 64) * S;
  if (G > per_sm) return query ? 0 : -8;
  if (query) return G;
  CUtensorMap tmx;
  memset(&tmx, 0, sizeof(tmx));
  if (XT && cf_xmap(&tmx, x, M, K) != 0) return -9;
  kern<<<dim3(N / 64, S), 128 * (1 + NCW), SMEM, st>>>((const uint8_t*)cw, (const __nv_bfloat16*)x, (__nv_bfloat16*)out,
													   ws, scl, M, N, LKC, S, H, dbg, tmx);
  cudaError_t e = cudaGetLastError();
  return e == cudaSuccess ? 0 : 1000 + (int)e;
}

DEVI void cm_ldsm_x2(uint32_t (&r)[2], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];" : "=r"(r[0]), "=r"(r[1]) : "r"(addr));
}
DEVI void cm_mma(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
			   "{%0, %1, %2, %3};"
			   : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
			   : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
template <int MT, int RB, int CPS, int STAGES, int NW, bool XT>
__global__ void __launch_bounds__(32 * (NW + 4), 1)
cmms_gemm(const uint8_t* __restrict__ cw, const __nv_bfloat16* __restrict__ xg, __nv_bfloat16* __restrict__ out,
		  const float* __restrict__ scl, int M, int N, int KC, unsigned long long* dbg,
		  const __grid_constant__ CUtensorMap tmx) {
#if !C12_DBG
  dbg = nullptr;
#endif
  constexpr int RT = RB / 16;
  constexpr int NTT = MT / 8;
  constexpr int X_BYTES = CPS * MT * 128;
  constexpr int W_BYTES = CPS * RT * C12_BLK;
  constexpr int STAGE_BYTES = (X_BYTES + W_BYTES + 1023) / 1024 * 1024;
  constexpr int NB = CPS * RT;
  constexpr int NT = 32 * (NW + 4);
  static_assert(NW % RT == 0 && NB % NW == 0, "warps must split the stage's blocks evenly, one row block each");
  constexpr int BPW = NB / NW;
  constexpr int JS = NW / RT;
  constexpr int RP = MT + 1;
  constexpr int RED_BYTES = NW * 16 * RP * 4;
  constexpr int MAIN_BYTES = STAGES * STAGE_BYTES > RED_BYTES ? STAGES * STAGE_BYTES : RED_BYTES;
  constexpr int SCS_OFF = (MAIN_BYTES + 15) / 16 * 16;
  constexpr int BAR_OFF = (SCS_OFF + RB * 4 + 15) / 16 * 16;

  extern __shared__ uint8_t smem_raw[];
  const uint32_t base = (smem_u32(smem_raw) + 1023) & ~1023u;
  uint8_t* base_ptr = smem_raw + (base - smem_u32(smem_raw));
  const uint32_t bar_full = base + BAR_OFF;
  const uint32_t bar_empty = bar_full + STAGES * 8;
  float* scs = reinterpret_cast<float*>(base_ptr + SCS_OFF);
  const int tid = threadIdx.x, warp = tid / 32, l = tid & 31;
  const int rb = blockIdx.x, row0 = rb * RB;
  const int nk = KC / CPS;
  const int K = KC * 64;

  if (dbg && tid == 0) dbg[rb * 8] = cf_gtimer();
  if (tid == 0) {
	for (int s = 0; s < STAGES; ++s) {
	  mbar_init(bar_full + 8 * s, XT ? 1 : 128 + 1);
	  mbar_init(bar_empty + 8 * s, NW);
	}
	asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();

  if (warp >= NW) {
	const int pt = tid - 32 * NW;
	const uint64_t pw = 0x12F0000000000000ull;
	const uint8_t* wbase = cw + (size_t)rb * KC * RT * C12_BLK;
	const float sc = (pt < RB) ? scl[row0 + pt] : 0.f;
	for (int it = 0; it < nk; ++it) {
	  const int s = it % STAGES;
	  if (it >= STAGES) mbar_wait(bar_empty + 8 * s, ((it / STAGES) - 1) & 1);
	  const uint32_t fb = bar_full + 8 * s;
	  const uint32_t sx = base + s * STAGE_BYTES;
	  const int kc = it * CPS;
	  if (pt == 0) {
		if (dbg && it == 0) dbg[rb * 8 + 3] = cf_gtimer();
		if constexpr (XT) {
		  mbar_expect_tx(fb, W_BYTES + CPS * M * 128);
		  bulk_load(sx + X_BYTES, wbase + (size_t)it * W_BYTES, W_BYTES, fb, pw);
		  for (int j = 0; j < CPS; ++j) tma_load_3d(sx + j * MT * 128, &tmx, fb, 0, 0, kc + j, 0x14F0000000000000ull);
		} else {
		  mbar_expect_tx(fb, W_BYTES);
		  bulk_load(sx + X_BYTES, wbase + (size_t)it * W_BYTES, W_BYTES, fb, pw);
		}
	  }
	  if constexpr (!XT) {
		for (int e = pt; e < CPS * MT * 8; e += 128) {
		  const int j = e / (MT * 8), rem = e - j * (MT * 8), row = rem >> 3, c16 = rem & 7;
		  const __nv_bfloat16* src = xg + (size_t)(row < M ? row : 0) * K + (kc + j) * 64 + c16 * 8;
		  const uint32_t dst = sx + j * MT * 128 + row * 128 + ((c16 ^ (row & 7)) << 4);
		  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(row < M ? 16 : 0) : "memory");
		}
		asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(fb) : "memory");
	  }
	}
	if (pt < RB) scs[pt] = sc;
	named_bar(1, NT);
	named_bar(2, NT);
  } else {
	float acc[NTT][4];
#pragma unroll
	for (int t = 0; t < NTT; ++t)
#pragma unroll
	  for (int i = 0; i < 4; ++i) acc[t][i] = 0.f;
	const int rt = warp % RT, jw = warp / RT;
	const int btok = l & 7, bhalf = (l >> 3) & 1;
	if constexpr (XT) {
	  for (int i = tid; i < STAGES * CPS * (MT - M) * 8; i += 32 * NW) {
		const int sj = i / ((MT - M) * 8), rem = i - sj * ((MT - M) * 8);
		const int ss = sj / CPS, j = sj - ss * CPS;
		*reinterpret_cast<uint4*>(base_ptr + ss * STAGE_BYTES + j * MT * 128 + M * 128 + rem * 16) = make_uint4(0u, 0u, 0u, 0u);
	  }
	  named_bar(3, 32 * NW);
	}
	for (int it = 0; it < nk; ++it) {
	  const int s = it % STAGES;
	  mbar_wait(bar_full + 8 * s, (it / STAGES) & 1);
	  if (dbg && it == 0 && tid == 0) dbg[rb * 8 + 1] = cf_gtimer();
	  const uint32_t sx = base + s * STAGE_BYTES;
	  const uint32_t sw = sx + X_BYTES;
#pragma unroll
	  for (int i = 0; i < BPW; ++i) {
		const int j = jw + i * JS;
		uint32_t b[4][NTT][2];
#pragma unroll
		for (int kk = 0; kk < 4; ++kk)
#pragma unroll
		  for (int t = 0; t < NTT; ++t)
			cm_ldsm_x2(b[kk][t], sx + j * MT * 128 + (t * 8 + btok) * 128 + (((2 * kk + bhalf) ^ btok) << 4));
		uint32_t a[4][4];
#if C12_TRE > 3
		const uint32_t blk = sw + (j * RT + rt) * C12_BLK;
		const uint4 tr = c12_block_raw(a, blk, l);
#else
		const uint4 tr = c12_block_raw(a, sw + (j * RT + rt) * C12_BLK, l);
#endif
#pragma unroll
		for (int kk = 0; kk < 4; ++kk)
#pragma unroll
		  for (int t = 0; t < NTT; ++t) cm_mma(acc[t], a[kk], b[kk][t]);
		if (__any_sync(0xFFFFFFFFu, tr.x != 0u)) {
#if C12_TRE > 3
		  const uint4 t2 = cf_lds128(blk + 1552);
		  for (int q = 0; q < (int)tr.x && q < C12_TRE; ++q) {
			const uint32_t v = q == 0 ? tr.y : q == 1 ? tr.z : q == 2 ? tr.w : q == 3 ? t2.x : q == 4 ? t2.y : q == 5 ? t2.z : t2.w;
#else
		  for (int q = 0; q < (int)tr.x; ++q) {
			const uint32_t v = q == 0 ? tr.y : (q == 1 ? tr.z : tr.w);
#endif
			const bool mine = ((v >> 5) & 31u) == (uint32_t)l;
			const uint32_t kq = (v >> 3) & 3u, jq = (v >> 1) & 3u, sh = (v & 1u) * 16u;
#pragma unroll
			for (int kk = 0; kk < 4; ++kk) {
			  if (kq != (uint32_t)kk) continue;
			  uint32_t an[4], ap[4];
#pragma unroll
			  for (int jj = 0; jj < 4; ++jj) {
				const bool hit = mine && jq == (uint32_t)jj;
				an[jj] = hit ? (0xC000u << sh) : 0u;
				ap[jj] = hit ? ((v >> 16) << sh) : 0u;
			  }
#pragma unroll
			  for (int t = 0; t < NTT; ++t) {
				cm_mma(acc[t], an, b[kk][t]);
				cm_mma(acc[t], ap, b[kk][t]);
			  }
			}
		  }
		}
	  }
	  __syncwarp();
	  if (l == 0) mbar_arrive(bar_empty + 8 * s);
	}
	if (dbg && tid == 0) dbg[rb * 8 + 2] = cf_gtimer();
	float* red = reinterpret_cast<float*>(base_ptr);
	named_bar(1, NT);
#pragma unroll
	for (int t = 0; t < NTT; ++t) {
	  const int rr = l / 4, tt = t * 8 + 2 * (l % 4);
	  float* p = red + (warp * 16 + rr) * RP + tt;
	  p[0] = acc[t][0];
	  p[1] = acc[t][1];
	  p[8 * RP] = acc[t][2];
	  p[8 * RP + 1] = acc[t][3];
	}
	named_bar(2, NT);
  }
  {
	const float* red = reinterpret_cast<const float*>(base_ptr);
	for (int i = tid; i < RB * M; i += NT) {
	  const int rr = i % RB, tt = i / RB, r16 = rr & 15, rtt = rr >> 4;
	  float v = 0.f;
#pragma unroll
	  for (int q = 0; q < JS; ++q) v += red[((q * RT + rtt) * 16 + r16) * RP + tt];
	  out[(size_t)tt * N + row0 + rr] = __float2bfloat16_rn(v * scs[rr]);
	}
  }
  if (dbg && tid == 0) dbg[rb * 8 + 6] = cf_gtimer();
}

template <int MT, int RB, int CPS, int STAGES, int NW, bool XT>
static int cmms_launch_t(const void* cw, const void* x, void* out, const float* scl, int M, int N, int K,
						 unsigned long long* dbg, int query, cudaStream_t st) {
  constexpr int RT = RB / 16;
  constexpr int STAGE_BYTES = (CPS * MT * 128 + CPS * RT * C12_BLK + 1023) / 1024 * 1024;
  constexpr int RED_BYTES = NW * 16 * (MT + 1) * 4;
  constexpr int MAIN_BYTES = STAGES * STAGE_BYTES > RED_BYTES ? STAGES * STAGE_BYTES : RED_BYTES;
  constexpr int SMEM = 1024 + ((MAIN_BYTES + 15) / 16 * 16 + RB * 4 + 15) / 16 * 16 + STAGES * 16;
  auto kern = cmms_gemm<MT, RB, CPS, STAGES, NW, XT>;
  static bool init = false;
  if (!init) {
	if (SMEM > 227 * 1024 || cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM) != cudaSuccess) {
	  cudaGetLastError();
	  return -1;
	}
	init = true;
  }
  if (M < 1 || M > MT || N % RB != 0 || K % 64 != 0 || (K / 64) % CPS != 0) return -3;
  if (query) return N / RB;
  CUtensorMap tmx;
  memset(&tmx, 0, sizeof(tmx));
  if (XT && cf_xmap(&tmx, x, M, K) != 0) return -9;
  kern<<<N / RB, 32 * (NW + 4), SMEM, st>>>((const uint8_t*)cw, (const __nv_bfloat16*)x, (__nv_bfloat16*)out, scl, M, N,
										   K / 64, dbg, tmx);
  cudaError_t e = cudaGetLastError();
  return e == cudaSuccess ? 0 : 1000 + (int)e;
}

void c12_decode(const void* cw, const float* scl, void* out, int N, int K, int RB, cudaStream_t st) {
  const int KC = K / 64;
  c12_decode_k<<<(N / RB) * KC, 2 * RB, 0, st>>>((const uint8_t*)cw, scl, (__nv_bfloat16*)out, KC, RB);
}
int cflat_run(int cfg_id, const void* cw, const void* x, void* out, float* ws, const float* scl, int M, int N, int K,
			  int S, int H, unsigned long long* dbg, int query, cudaStream_t st) {
  switch (cfg_id) {

	default: return -100;
  }
}
int cmms_run(int cfg_id, const void* cw, const void* x, void* out, const float* scl, int M, int N, int K,
			 unsigned long long* dbg, int query, cudaStream_t st) {
  switch (cfg_id) {

	default: return -100;
  }
}

template <int MT, int CPS, int STAGES>
__global__ void __launch_bounds__(384, 1)
cbig_gemm(const uint8_t* __restrict__ cw, __nv_bfloat16* __restrict__ out, float* __restrict__ ws,
		  const float* __restrict__ scl, int M, int N, int KC, int S, unsigned long long* dbg,
		  const __grid_constant__ CUtensorMap tmx) {
  constexpr int UB = 4 * C12_BLK;
  constexpr int X_BYTES = CPS * MT * 128;
  constexpr int W_BYTES = 2 * CPS * UB;
  constexpr int STAGE_BYTES = (X_BYTES + W_BYTES + 1023) / 1024 * 1024;
  constexpr int F4 = MT / 8;
  constexpr int RP = 17;
  constexpr int ZB_OFF = STAGES * STAGE_BYTES;
  constexpr int BAR_OFF = ZB_OFF + MT * 128;
  static_assert(MT * 68 * 4 + 8 * F4 * 32 * 16 <= STAGES * STAGE_BYTES, "epilogue buffers reuse the stages");
  extern __shared__ uint8_t smem_raw[];
  const uint32_t base = (smem_u32(smem_raw) + 1023) & ~1023u;
  uint8_t* base_ptr = smem_raw + (base - smem_u32(smem_raw));
  const uint32_t zb = base + ZB_OFF;
  const uint32_t bar_full = base + BAR_OFF;
  const uint32_t bar_empty = bar_full + STAGES * 8;
  const int tid = threadIdx.x, wg = tid >> 7;
  const int T = blockIdx.x, kz = blockIdx.y, c = T * S + kz;
  const int k0 = (kz * KC) / S, k1 = ((kz + 1) * KC) / S;
  const int nit = (k1 - k0 + CPS - 1) / CPS;
  if (dbg && tid == 0) dbg[c * 8 + 0] = cf_gtimer();
  if (tid == 0) {
	for (int s = 0; s < STAGES; ++s) {
	  mbar_init(bar_full + 8 * s, 1);
	  mbar_init(bar_empty + 8 * s, 2);
	}
	asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  float acc[MT / 2];
#pragma unroll
  for (int i = 0; i < MT / 2; ++i) acc[i] = 0.f;
  const int ct = tid - 128 * wg, w = ct >> 5, l = ct & 31;
  const int gw = wg >= 1 ? (wg - 1) * 4 + w : -1;
  float s0 = 0.f, s1 = 0.f;
  if (wg == 0) {
	if (tid == 0) {
	  const uint64_t pw = 0x12F0000000000000ull;
	  for (int it = 0; it < nit; ++it) {
		const int s = it % STAGES;
		if (it >= STAGES) mbar_wait(bar_empty + 8 * s, ((it / STAGES) - 1) & 1);
		const uint32_t fb = bar_full + 8 * s;
		const uint32_t sx = base + s * STAGE_BYTES;
		const int kc = k0 + it * CPS, n = min(CPS, k1 - kc);
		if (dbg && it == 0) dbg[c * 8 + 3] = cf_gtimer();
		mbar_expect_tx(fb, n * (2 * UB + M * 128));
		bulk_load(sx + X_BYTES, cw + ((size_t)(2 * T) * KC + kc) * UB, n * UB, fb, pw);
		bulk_load(sx + X_BYTES + CPS * UB, cw + ((size_t)(2 * T + 1) * KC + kc) * UB, n * UB, fb, pw);
		for (int j = 0; j < n; ++j) tma_load_3d(sx + j * MT * 128, &tmx, fb, 0, 0, kc + j, 0x14F0000000000000ull);
	  }
	}
  } else {
	const int h = wg - 1;
	const int r = gw * 16 + l / 4;
	s0 = scl[T * 128 + r];
	s1 = scl[T * 128 + r + 8];
	for (int i = tid - 128; i < MT * 8; i += 256) *reinterpret_cast<uint4*>(base_ptr + ZB_OFF + i * 16) = make_uint4(0u, 0u, 0u, 0u);
	for (int i = tid - 128; i < STAGES * CPS * (MT - M) * 8; i += 256) {
	  const int sj = i / ((MT - M) * 8), rem = i - sj * ((MT - M) * 8);
	  const int ss = sj / CPS, j = sj - ss * CPS;
	  *reinterpret_cast<uint4*>(base_ptr + ss * STAGE_BYTES + j * MT * 128 + M * 128 + rem * 16) = make_uint4(0u, 0u, 0u, 0u);
	}
	asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
	named_bar(1, 256);
	auto wsrc = [&](int it) { return base + (it % STAGES) * STAGE_BYTES + X_BYTES + h * CPS * UB + w * C12_BLK; };
	auto nof = [&](int it) { return min(CPS, k1 - k0 - it * CPS); };
	auto body = [&](int it, uint32_t (&ac)[4][4], uint32_t (&anx)[4][4]) {
	  const int s = it % STAGES, n = nof(it);
	  const uint32_t sx = base + s * STAGE_BYTES;
	  wgmma_fence();
#pragma unroll
	  for (int kk = 0; kk < 4; ++kk) wgmma_rs<MT>(acc, ac[kk], make_desc(sx + kk * 32));
#pragma unroll
	  for (int j = 1; j < CPS; ++j) {
		uint32_t a[4][4];
		c12_block(a, wsrc(it) + j * UB, l, j < n);
		wgmma_fence();
#pragma unroll
		for (int kk = 0; kk < 4; ++kk) wgmma_rs<MT>(acc, a[kk], make_desc((j < n ? sx + j * MT * 128 : zb) + kk * 32));
	  }
	  wgmma_commit();
	  if (it + 1 < nit) {
		mbar_wait(bar_full + 8 * ((it + 1) % STAGES), ((it + 1) / STAGES) & 1);
		c12_block(anx, wsrc(it + 1), l, true);
	  }
	  wgmma_wait<0>();
	  if (ct == 0) mbar_arrive(bar_empty + 8 * s);
	};
	uint32_t ae[4][4], ao[4][4];
	mbar_wait(bar_full, 0);
	if (dbg && tid == 128) dbg[c * 8 + 1] = cf_gtimer();
	c12_block(ae, wsrc(0), l, true);
	for (int it = 0; it < nit; it += 2) {
	  body(it, ae, ao);
	  if (it + 1 < nit) body(it + 1, ao, ae);
	}
	fence_regs(acc);
	if (dbg && tid == 128) dbg[c * 8 + 2] = cf_gtimer();
  }
  const int spw = 8 / S;
  const bool mine = gw >= 0 && gw / spw == kz;
  __syncthreads();
  if (dbg && tid == 128) dbg[c * 8 + 4] = cf_gtimer();
  float4* part = reinterpret_cast<float4*>(base_ptr);
  float* red = reinterpret_cast<float*>(base_ptr + 8 * F4 * 32 * 16);
  if (gw >= 0 && S > 1) {
#pragma unroll
	for (int i = 0; i < F4; ++i) part[(gw * F4 + i) * 32 + l] = make_float4(acc[4 * i], acc[4 * i + 1], acc[4 * i + 2], acc[4 * i + 3]);
  }
  if (S > 1) {
	cluster_sync();
	if (dbg && tid == 128) dbg[c * 8 + 5] = cf_gtimer();
	if (mine) {
	  const uint32_t mine_addr = smem_u32(part + gw * F4 * 32 + l);
	  for (int zz = 0; zz < S; ++zz) {
		if (zz == kz) continue;
		const uint32_t pa = mapa(mine_addr, (uint32_t)zz);
		float4 v[F4];
#pragma unroll
		for (int i = 0; i < F4; ++i) v[i] = ld_dsmem_v4(pa + i * 32 * 16);
#pragma unroll
		for (int i = 0; i < F4; ++i) {
		  acc[4 * i] += v[i].x; acc[4 * i + 1] += v[i].y; acc[4 * i + 2] += v[i].z; acc[4 * i + 3] += v[i].w;
		}
	  }
	}
	cluster_sync();
	if (dbg && tid == 128) dbg[c * 8 + 7] = cf_gtimer();
  }
  uint32_t* ot = reinterpret_cast<uint32_t*>(red);
  if (mine) {
	const int g = l / 4, q2 = (l % 4) * 2;
#pragma unroll
	for (int i = 0; i < F4; ++i) {
	  const int tk = i * 8 + q2;
	  __nv_bfloat162 v0 = __floats2bfloat162_rn(acc[4 * i] * s0, acc[4 * i + 2] * s1);
	  __nv_bfloat162 v1 = __floats2bfloat162_rn(acc[4 * i + 1] * s0, acc[4 * i + 3] * s1);
	  ot[tk * 68 + gw * 8 + g] = *reinterpret_cast<uint32_t*>(&v0);
	  ot[(tk + 1) * 68 + gw * 8 + g] = *reinterpret_cast<uint32_t*>(&v1);
	}
  }
  __syncthreads();
  {
	const int lpt = 32 / S;
	for (int it = tid; it < M * lpt; it += 384) {
	  const int tk = it / lpt, li = it - tk * lpt;
	  const int rr4 = kz * lpt + li;
	  const int gwq = rr4 >> 2, sub = rr4 & 3;
	  const uint4 v = *reinterpret_cast<const uint4*>(ot + tk * 68 + gwq * 8 + (sub & 1) * 4);
	  const uint32_t sel = (sub >> 1) ? 0x7632u : 0x5410u;
	  uint2 pk;
	  pk.x = __byte_perm(v.x, v.y, sel);
	  pk.y = __byte_perm(v.z, v.w, sel);
	  *reinterpret_cast<uint2*>(out + (size_t)tk * N + T * 128 + rr4 * 4) = pk;
	}
  }
  if (dbg && tid == 128) dbg[c * 8 + 6] = cf_gtimer();
}

template <int MT, int CPS, int STAGES>
static int cbig_launch_t(const void* cw, const void* x, void* out, float* ws, const float* scl, int M, int N, int K,
						 int S, unsigned long long* dbg, int query, cudaStream_t st) {
  constexpr int STAGE_BYTES = (CPS * MT * 128 + 2 * CPS * 4 * C12_BLK + 1023) / 1024 * 1024;
  constexpr int SMEM = 1024 + STAGES * STAGE_BYTES + MT * 128 + STAGES * 16;
  auto kern = cbig_gemm<MT, CPS, STAGES>;
  static int per_sm = -1;
  if (per_sm < 0) {
	if (SMEM > 227 * 1024 || cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM) != cudaSuccess) {
	  cudaGetLastError();
	  return -1;
	}
	int dev = 0, nsm = 0, b = 0;
	cudaGetDevice(&dev);
	cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
	cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b, kern, 384, SMEM);
	per_sm = b * nsm;
  }
  if (M < 1 || M > MT || N % 128 != 0 || K % 64 != 0) return -3;
  if (S < 1 || S > 8 || 8 % S != 0 || (K / 64) < S) return -4;
  CUtensorMap tmx;
  memset(&tmx, 0, sizeof(tmx));
  if (!query && cf_xmap(&tmx, x, M, K) != 0) return -9;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(N / 128, S);
  cfg.blockDim = dim3(384);
  cfg.dynamicSmemBytes = SMEM;
  cfg.stream = st;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = 1;
  attr[0].val.clusterDim.y = S;
  attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = S > 1 ? 1 : 0;
  if (query) {
	if (S == 1) return N / 128;
	int nc = 0;
	cudaError_t e = cudaOccupancyMaxActiveClusters(&nc, kern, &cfg);
	if (e != cudaSuccess) { cudaGetLastError(); return 0; }
	return nc > 0 ? N / 128 * S : 0;
  }
  (void)per_sm;
  cudaError_t e = cudaLaunchKernelEx(&cfg, kern, (const uint8_t*)cw, (__nv_bfloat16*)out, ws, scl, M, N, K / 64, S, dbg, tmx);
  return e == cudaSuccess ? 0 : 1000 + (int)e;
}
int cbig_run(int cfg_id, const void* cw, const void* x, void* out, float* ws, const float* scl, int M, int N, int K,
			 int S, unsigned long long* dbg, int query, cudaStream_t st) {
  switch (cfg_id) {

	default: return -100;
  }
}

#ifndef SK_MAXG
#define SK_MAXG 136
#endif
#ifndef PNS
#define PNS 128
#endif
#ifndef SK_DBG_ON
#define SK_DBG_ON 1
#endif
struct SkPart { uint32_t e[SK_MAXG + 1]; };
DEVI void sk_bar_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;" :: "r"(id), "r"(n) : "memory"); }

template <int MT, int CPS, int STAGES, int NACC, int HB, int NCW, bool XT, int POLL, int MINB>
__global__ void __launch_bounds__(128 * (1 + NCW), MINB)
cfsk_gemm(const uint8_t* __restrict__ cw, const __nv_bfloat16* __restrict__ xg, __nv_bfloat16* __restrict__ out,
		  float* __restrict__ ws, const float* __restrict__ scl, int M, int N, int LKC, unsigned long long* dbg,
		  const __grid_constant__ CUtensorMap tmx, const __grid_constant__ SkPart part) {
  static_assert(STAGES % NCW == 0, "STAGES must be a multiple of NCW");
  static_assert(NCW == 1 || NCW == 2, "one or two consumer warpgroups");
  constexpr int UB = 4 * C12_BLK;
  constexpr int X_BYTES = CPS * MT * 128;
  constexpr int W_BYTES = CPS * UB;
  constexpr int STAGE_BYTES = (X_BYTES + W_BYTES + 1023) / 1024 * 1024;
  constexpr int PITCH = 64 + 4;
  constexpr int RED_BYTES = MT * PITCH * 4;
  constexpr int PSUM_BYTES = 64 * MT * 4;
  constexpr int F4 = MT / 8;
  extern __shared__ uint8_t smem_raw[];
  const uint32_t base = (smem_u32(smem_raw) + 1023) & ~1023u;
  uint8_t* base_ptr = smem_raw + (base - smem_u32(smem_raw));
  float* red = reinterpret_cast<float*>(base_ptr + STAGES * STAGE_BYTES);
  float4* psum = reinterpret_cast<float4*>(base_ptr + STAGES * STAGE_BYTES + RED_BYTES);
  constexpr int CMB_OFF = STAGES * STAGE_BYTES + RED_BYTES + PSUM_BYTES;
  constexpr int CMBH_OFF = CMB_OFF + (NCW > 1 ? PSUM_BYTES : 0);
  constexpr int ZB_OFF = ((CMBH_OFF + (NCW > 1 ? PSUM_BYTES : 0) + 1023) / 1024) * 1024;
  const uint32_t zb = base + ZB_OFF;
  const uint32_t bar_full = base + ZB_OFF + MT * 128;
  const uint32_t bar_empty = bar_full + STAGES * 8;

  const int tid = threadIdx.x, wg = tid >> 7;
  const int KC = 1 << LKC;
  const int c = blockIdx.x;
  const uint32_t e0 = part.e[c], e1 = part.e[c + 1];
  const int u0 = (int)(e0 & 0xFFFFu), u1 = (int)(e1 & 0xFFFFu), nh = (int)(e0 >> 16);
  const int kcA = u0 & (KC - 1), tA = u0 >> LKC;
  const int endA = min(u1, (tA + 1) << LKC);
  const int lenH = kcA ? endA - u0 : 0;
  const bool hasO = (kcA == 0) || (u1 > endA);
  const int tO = kcA == 0 ? tA : tA + 1;
  const int nH = (lenH + CPS - 1) / CPS;
  const int lenO = u1 - u0 - lenH;
  const int nit = nH + (lenO + CPS - 1) / CPS;
  if (SK_DBG_ON && dbg && tid == 0) dbg[c * 16 + 0] = cf_gtimer();
  const int K = KC * 64;

  if (tid == 0) {
	for (int s = 0; s < STAGES; ++s) {
	  mbar_init(bar_full + 8 * s, XT ? 1 : 128 + 1);
	  mbar_init(bar_empty + 8 * s, 1);
	}
	asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();

  if (wg == 0) {
	const uint64_t pw = 0x12F0000000000000ull;
	int u = u0, kc = kcA;
	int s = 0, ph = 0, it = 0;
	while (u < u1) {
	  const int n = min(min(CPS, KC - kc), u1 - u);
	  if (it >= STAGES) mbar_wait(bar_empty + 8 * s, ph ^ 1);
	  const uint32_t fb = bar_full + 8 * s;
	  const uint32_t sx = base + s * STAGE_BYTES;
	  if (tid == 0) {
		if (SK_DBG_ON && dbg && it == 0) dbg[c * 16 + 3] = cf_gtimer();
		if constexpr (XT) {
		  mbar_expect_tx(fb, n * (UB + M * 128));
		  bulk_load(sx + X_BYTES, cw + (size_t)u * UB, n * UB, fb, pw);
		  for (int j = 0; j < n; ++j) tma_load_3d(sx + j * MT * 128, &tmx, fb, 0, 0, kc + j, 0x14F0000000000000ull);
		} else {
		  mbar_expect_tx(fb, n * UB);
		  bulk_load(sx + X_BYTES, cw + (size_t)u * UB, n * UB, fb, pw);
		}
	  }
	  if constexpr (!XT) {
		for (int e = tid; e < n * MT * 8; e += 128) {
		  const int j = e / (MT * 8), rem = e - j * (MT * 8), row = rem >> 3, c16 = rem & 7;
		  const __nv_bfloat16* src = xg + (size_t)(row < M ? row : 0) * K + (kc + j) * 64 + c16 * 8;
		  const uint32_t dst = sx + j * MT * 128 + row * 128 + ((c16 ^ (row & 7)) << 4);
		  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(row < M ? 16 : 0) : "memory");
		}
		asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(fb) : "memory");
	  }
	  u += n;
	  kc += n;
	  if (kc == KC) kc = 0;
	  ++it;
	  if (++s == STAGES) { s = 0; ph ^= 1; }
	}
	if (SK_DBG_ON && dbg && tid == 0) dbg[c * 16 + 7] = cf_gtimer();
	if (tid == 0) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
	if (hasO && nh > 0) {
	  if constexpr (POLL == 2) {
		for (int h = 1; h <= nh; ++h) {
		  const float* p = ws + (size_t)(c + h) * (64 * MT);
		  while (cf_pending(cf_ld_relaxed_v4(p))) __nanosleep(64);
		}
	  }
	  if constexpr (POLL == 3) {
		if (nit >= 2) {
		  const int q = nit - 2;
		  mbar_wait(bar_empty + 8 * (q % STAGES), (q / STAGES) & 1);
		}
	  }
	  float4 sum[F4];
#pragma unroll
	  for (int i = 0; i < F4; ++i) sum[i] = make_float4(0.f, 0.f, 0.f, 0.f);
	  if (SK_DBG_ON && dbg && tid == 0) dbg[c * 16 + 13] = cf_gtimer();
	  int rounds = 0;
	  bool got = false;
	  const float4 sent = make_float4(__uint_as_float(0xFFFFFFFFu), __uint_as_float(0xFFFFFFFFu),
									  __uint_as_float(0xFFFFFFFFu), __uint_as_float(0xFFFFFFFFu));
	  for (int h0 = 1; h0 <= nh; h0 += HB) {
		float4 v[HB][F4];
		uint32_t need = 0;
#pragma unroll
		for (int hb = 0; hb < HB; ++hb)
		  if (h0 + hb <= nh) need |= ((1u << F4) - 1u) << (hb * F4);
		bool first = true;
		while (need) {
		  if (POLL == 1 && !first) __nanosleep(PNS);
		  first = false;
		  if (SK_DBG_ON) ++rounds;
#pragma unroll
		  for (int hb = 0; hb < HB; ++hb)
#pragma unroll
			for (int i = 0; i < F4; ++i)
			  if (need & (1u << (hb * F4 + i)))
				v[hb][i] = cf_ld_relaxed_v4(ws + (size_t)(c + h0 + hb) * (64 * MT) + (i * 128 + tid) * 4);
#pragma unroll
		  for (int hb = 0; hb < HB; ++hb)
#pragma unroll
			for (int i = 0; i < F4; ++i) {
			  const uint32_t bit = 1u << (hb * F4 + i);
			  if ((need & bit) && !cf_pending(v[hb][i])) {
				need &= ~bit;
				sum[i].x += v[hb][i].x; sum[i].y += v[hb][i].y; sum[i].z += v[hb][i].z; sum[i].w += v[hb][i].w;
				cf_st_relaxed_v4(ws + (size_t)(c + h0 + hb) * (64 * MT) + (i * 128 + tid) * 4, sent);
				if (SK_DBG_ON && dbg && tid == 0 && !got) { got = true; dbg[c * 16 + 8] = cf_gtimer(); }
			  }
			}
		}
	  }
	  if (SK_DBG_ON && dbg && tid == 0) dbg[c * 16 + 9] = rounds;
	  (void)got;
#pragma unroll
	  for (int i = 0; i < F4; ++i) psum[i * 128 + tid] = sum[i];
	  if (SK_DBG_ON && dbg && tid == 0) dbg[c * 16 + 4] = cf_gtimer();
	  named_bar(2, 256);
	}
  } else {
	const int cw_id = wg - 1;
	const int ct = tid - 128 * wg, w = ct >> 5, l = ct & 31;
	const int r = w * 16 + l / 4;
	float s0 = 0.f, s1 = 0.f;
	if (cw_id == 0 && hasO) { s0 = scl[tO * 64 + r]; s1 = scl[tO * 64 + r + 8]; }
	for (int i = tid - 128; i < MT * 8; i += 128 * NCW) *reinterpret_cast<uint4*>(base_ptr + ZB_OFF + i * 16) = make_uint4(0u, 0u, 0u, 0u);
	if constexpr (XT) {
	  for (int i = tid - 128; i < STAGES * CPS * (MT - M) * 8; i += 128 * NCW) {
		const int sj = i / ((MT - M) * 8), rem = i - sj * ((MT - M) * 8);
		const int ss = sj / CPS, j = sj - ss * CPS;
		*reinterpret_cast<uint4*>(base_ptr + ss * STAGE_BYTES + j * MT * 128 + M * 128 + rem * 16) = make_uint4(0u, 0u, 0u, 0u);
	  }
	}
	asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
	named_bar(1, 128 * NCW);
	float acc[NACC][MT / 2];
#pragma unroll
	for (int a = 0; a < NACC; ++a)
#pragma unroll
	  for (int i = 0; i < MT / 2; ++i) acc[a][i] = 0.f;
	auto flush_h = [&]() {
#pragma unroll
	  for (int a = 0; a < NACC; ++a) fence_regs(acc[a]);
#pragma unroll
	  for (int a = 1; a < NACC; ++a)
#pragma unroll
		for (int i = 0; i < MT / 2; ++i) acc[0][i] += acc[a][i];
	  const int pub = (nH - 1) % NCW;
	  if (SK_DBG_ON && dbg && ct == 0 && cw_id == pub) dbg[c * 16 + 10] = cf_gtimer();
	  if (NCW > 1 && nH >= 2) {
		float4* cmbh = reinterpret_cast<float4*>(base_ptr + CMBH_OFF);
		if (cw_id != pub) {
#pragma unroll
		  for (int i = 0; i < F4; ++i) cmbh[i * 128 + ct] = make_float4(acc[0][4 * i], acc[0][4 * i + 1], acc[0][4 * i + 2], acc[0][4 * i + 3]);
		  sk_bar_arrive(3, 256);
		} else {
		  named_bar(3, 256);
#pragma unroll
		  for (int i = 0; i < F4; ++i) {
			const float4 p = cmbh[i * 128 + ct];
			acc[0][4 * i] += p.x; acc[0][4 * i + 1] += p.y; acc[0][4 * i + 2] += p.z; acc[0][4 * i + 3] += p.w;
		  }
		}
	  }
	  if (cw_id == pub) {
		float* slot = ws + (size_t)c * (64 * MT);
#pragma unroll
		for (int i = 0; i < F4; ++i)
		  cf_st_relaxed_v4(slot + (i * 128 + ct) * 4, make_float4(acc[0][4 * i], acc[0][4 * i + 1], acc[0][4 * i + 2], acc[0][4 * i + 3]));
		if (SK_DBG_ON && dbg && ct == 0) dbg[c * 16 + 5] = cf_gtimer();
	  }
#pragma unroll
	  for (int a = 0; a < NACC; ++a)
#pragma unroll
		for (int i = 0; i < MT / 2; ++i) acc[a][i] = 0.f;
	};
	bool flushed = nH == 0;
	for (int it = cw_id; it < nit; it += NCW) {
	  if (!flushed && it >= nH) { flush_h(); flushed = true; }
	  const int s = it % STAGES, ph = (it / STAGES) & 1;
	  const int n = it < nH ? min(CPS, lenH - it * CPS) : min(CPS, lenO - (it - nH) * CPS);
	  mbar_wait(bar_full + 8 * s, ph);
	  if (SK_DBG_ON && dbg && tid == 128 && it == 0) dbg[c * 16 + 1] = cf_gtimer();
	  const uint32_t sx = base + s * STAGE_BYTES;
	  const uint32_t sw = sx + X_BYTES;
#pragma unroll
	  for (int j = 0; j < CPS; ++j) {
		uint32_t a[4][4];
		c12_block(a, sw + j * UB + w * C12_BLK, l, j < n);
		wgmma_fence();
#pragma unroll
		for (int kk = 0; kk < 4; ++kk) {
		  const uint64_t db = make_desc((j < n ? sx + j * MT * 128 : zb) + kk * 32);
		  wgmma_rs<MT>(acc[(j * 4 + kk) % NACC], a[kk], db);
		}
	  }
	  wgmma_commit();
	  wgmma_wait<0>();
	  if (ct == 0) mbar_arrive(bar_empty + 8 * s);
	}
	if (!flushed) flush_h();
	if (SK_DBG_ON && dbg && ct == 0 && cw_id == ((nit - 1) % NCW)) dbg[c * 16 + 2] = cf_gtimer();
	if (hasO) {
#pragma unroll
	  for (int a = 0; a < NACC; ++a) fence_regs(acc[a]);
#pragma unroll
	  for (int a = 1; a < NACC; ++a)
#pragma unroll
		for (int i = 0; i < MT / 2; ++i) acc[0][i] += acc[a][i];
	  if (NCW > 1) {
		float4* cmb = reinterpret_cast<float4*>(base_ptr + CMB_OFF);
		if (cw_id == 1) {
#pragma unroll
		  for (int i = 0; i < F4; ++i) cmb[i * 128 + ct] = make_float4(acc[0][4 * i], acc[0][4 * i + 1], acc[0][4 * i + 2], acc[0][4 * i + 3]);
		}
		named_bar(4, 256);
		if (SK_DBG_ON && dbg && tid == 128) dbg[c * 16 + 11] = cf_gtimer();
		if (cw_id == 0) {
#pragma unroll
		  for (int i = 0; i < F4; ++i) {
			const float4 p = cmb[i * 128 + ct];
			acc[0][4 * i] += p.x; acc[0][4 * i + 1] += p.y; acc[0][4 * i + 2] += p.z; acc[0][4 * i + 3] += p.w;
		  }
		}
	  }
	  if (cw_id == 0) {
		if (nh > 0) {
		  named_bar(2, 256);
		  if (SK_DBG_ON && dbg && tid == 128) dbg[c * 16 + 12] = cf_gtimer();
#pragma unroll
		  for (int i = 0; i < F4; ++i) {
			const float4 p = psum[i * 128 + ct];
			acc[0][4 * i] += p.x; acc[0][4 * i + 1] += p.y; acc[0][4 * i + 2] += p.z; acc[0][4 * i + 3] += p.w;
		  }
		}
#pragma unroll
		for (int i = 0; i < MT / 8; ++i) {
		  const int tk = i * 8 + (l % 4) * 2;
		  red[tk * PITCH + r] = acc[0][4 * i + 0] * s0;
		  red[(tk + 1) * PITCH + r] = acc[0][4 * i + 1] * s0;
		  red[tk * PITCH + r + 8] = acc[0][4 * i + 2] * s1;
		  red[(tk + 1) * PITCH + r + 8] = acc[0][4 * i + 3] * s1;
		}
		named_bar(5, 128);
		const int mvalid = M < MT ? M : MT;
		for (int i = ct; i < mvalid * 16; i += 128) {
		  const int tt = i >> 4, r4 = (i & 15) * 4;
		  const float4 v = *reinterpret_cast<const float4*>(red + tt * PITCH + r4);
		  __nv_bfloat162 lo = __floats2bfloat162_rn(v.x, v.y), hi = __floats2bfloat162_rn(v.z, v.w);
		  uint2 pk;
		  pk.x = *reinterpret_cast<uint32_t*>(&lo);
		  pk.y = *reinterpret_cast<uint32_t*>(&hi);
		  *reinterpret_cast<uint2*>(out + (size_t)tt * N + tO * 64 + r4) = pk;
		}
	  }
	}
	if (SK_DBG_ON && dbg && tid == 128) dbg[c * 16 + 6] = cf_gtimer();
  }
}

#include <map>
#include <tuple>
#include <vector>
#include <cmath>
static int sk_partition(int NT, int KC, int G, int d100, SkPart* p, int gr = 1) {
  const int U = NT * KC;
  if (G < 1 || G > SK_MAXG || U >= 65536 || G * gr > U || gr < 1 || KC % gr != 0) return -1;
  std::vector<int> b(G + 1);
  const double d = d100 / 100.0;
  auto walk = [&](double L) {
	double x = 0.0;
	b[0] = 0;
	for (int c = 0; c < G; ++c) {
	  const int bc = b[c];
	  const int nxt = (bc / KC + 1) * KC;
	  const bool own = (bc % KC == 0) || ((long long)llround((x + L) / gr) * gr > nxt);
	  x += own ? L + d : L;
	  b[c + 1] = (int)llround(x / gr) * gr;
	}
	return x;
  };
  double lo = 0.0, hi = (double)KC + 1.0;
  for (int i = 0; i < 200; ++i) {
	const double mid = 0.5 * (lo + hi);
	if (walk(mid) < U - 0.25) lo = mid; else hi = mid;
  }
  walk(hi);
  b[G] = U;
  for (int c = 1; c < G; ++c) b[c] = std::min(b[c], U - (G - c) * gr);
  for (int c = 0; c < G; ++c) {
	const int len = b[c + 1] - b[c];
	if (len < 1 || len > KC) return -2;
  }
  for (int c = 0; c < G; ++c) {
	const int u0 = b[c], u1 = b[c + 1];
	int tO = -1;
	if (u0 % KC == 0) tO = u0 / KC;
	else if ((u1 - 1) / KC > u0 / KC) tO = u0 / KC + 1;
	int nh = 0;
	if (tO >= 0) {
	  const int ue = (tO + 1) * KC - 1;
	  int j = c;
	  while (j + 1 < G && b[j + 1] <= ue) ++j;
	  nh = j - c;
	}
	p->e[c] = (uint32_t)u0 | ((uint32_t)nh << 16);
  }
  p->e[G] = (uint32_t)U;
  return 0;
}
static int sk_partition_reg(int NT, int KC, int S, int H, SkPart* p) {
  const int G = NT * S;
  if (S < 1 || G > SK_MAXG || NT * KC >= 65536 || (S - 1) * H >= KC || (S > 1 && H < 1)) return -1;
  for (int t = 0; t < NT; ++t)
	for (int kz = 0; kz < S; ++kz) {
	  const int u0 = t * KC + (kz == 0 ? 0 : KC - (S - kz) * H);
	  p->e[t * S + kz] = (uint32_t)u0 | ((uint32_t)(kz == 0 ? S - 1 : 0) << 16);
	}
  p->e[G] = (uint32_t)(NT * KC);
  return 0;
}
static int sk_grid(int mode, int NT, int a) { return mode == 1 ? NT * a : a; }
static int sk_make(int NT, int KC, int mode, int a, int b, SkPart* p) {
  return mode == 1 ? sk_partition_reg(NT, KC, a, b, p) : sk_partition(NT, KC, a, b, p, mode >= 2 ? mode : 1);
}
static const SkPart* sk_get_part(int NT, int KC, int mode, int a, int b) {
  static std::map<std::tuple<int, int, int, int, int>, SkPart> cache;
  auto key = std::make_tuple(NT, KC, mode, a, b);
  auto f = cache.find(key);
  if (f != cache.end()) return &f->second;
  SkPart p;
  memset(&p, 0, sizeof(p));
  if (sk_make(NT, KC, mode, a, b, &p) != 0) return nullptr;
  return &(cache[key] = p);
}

template <int MT, int CPS, int STAGES, int NACC, int HB, int NCW, bool XT, int POLL, int MINB>
static int cfsk_launch_t(const void* cw, const void* x, void* out, float* ws, const float* scl, int M, int N, int K,
						 int mode, int a, int b, unsigned long long* dbg, int query, cudaStream_t st) {
  constexpr int STAGE_BYTES = (CPS * MT * 128 + CPS * 4 * C12_BLK + 1023) / 1024 * 1024;
  constexpr int SMEM = 1024 + ((STAGES * STAGE_BYTES + MT * 68 * 4 + 64 * MT * 4 * (NCW > 1 ? 3 : 1) + 1023) / 1024) * 1024 +
					   MT * 128 + STAGES * 16;
  auto kern = cfsk_gemm<MT, CPS, STAGES, NACC, HB, NCW, XT, POLL, MINB>;
  static int per_sm = -1;
  if (per_sm < 0) {
	if (SMEM > 227 * 1024 || cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM) != cudaSuccess) {
	  cudaGetLastError();
	  return -1;
	}
	int dev = 0, nsm = 0, b = 0;
	cudaGetDevice(&dev);
	cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
	cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b, kern, 128 * (1 + NCW), SMEM);
	per_sm = b * nsm;
  }
  if (M < 1 || M > MT || N % 64 != 0 || K % 64 != 0) return -3;
  const int KC = K / 64;
  int LKC = 0;
  while ((1 << LKC) < KC) ++LKC;
  if ((1 << LKC) != KC) return -2;
  const int G = sk_grid(mode, N / 64, a);
  if (G < 1 || G > per_sm) return query ? 0 : -8;
  const SkPart* part = sk_get_part(N / 64, KC, mode, a, b);
  if (!part) return query ? 0 : -4;
  if (query) return G;
  CUtensorMap tmx;
  memset(&tmx, 0, sizeof(tmx));
  if (XT && cf_xmap(&tmx, x, M, K) != 0) return -9;
  kern<<<G, 128 * (1 + NCW), SMEM, st>>>((const uint8_t*)cw, (const __nv_bfloat16*)x, (__nv_bfloat16*)out, ws, scl, M, N,
										 LKC, dbg, tmx, *part);
  cudaError_t e = cudaGetLastError();
  return e == cudaSuccess ? 0 : 1000 + (int)e;
}
int cfsk_run(int cfg_id, const void* cw, const void* x, void* out, float* ws, const float* scl, int M, int N, int K,
			 int mode, int a, int b, unsigned long long* dbg, int query, cudaStream_t st) {
  switch (cfg_id) {
	case 0: return cfsk_launch_t<8, 2, 6, 4, 4, 2, true, 0, 1>(cw, x, out, ws, scl, M, N, K, mode, a, b, dbg, query, st);
	case 1: return cfsk_launch_t<16, 2, 6, 4, 4, 2, true, 0, 1>(cw, x, out, ws, scl, M, N, K, mode, a, b, dbg, query, st);
	case 2: return cfsk_launch_t<32, 4, 4, 2, 4, 2, true, 0, 1>(cw, x, out, ws, scl, M, N, K, mode, a, b, dbg, query, st);
	default: return -100;
  }
}
int sk_table(int NT, int KC, int mode, int a, int b, int* outp) {
  SkPart p;
  memset(&p, 0, sizeof(p));
  const int r = sk_make(NT, KC, mode, a, b, &p);
  if (r) return r;
  for (int i = 0; i <= sk_grid(mode, NT, a); ++i) outp[i] = (int)p.e[i];
  return 0;
}
"""
CFSK_CPP = r"""#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

int cflat_run(int cfg_id, const void* cw, const void* x, void* out, float* ws, const float* scl, int M, int N, int K,
			  int S, int H, unsigned long long* dbg, int query, cudaStream_t st);
int cmms_run(int cfg_id, const void* cw, const void* x, void* out, const float* scl, int M, int N, int K,
			 unsigned long long* dbg, int query, cudaStream_t st);
void c12_decode(const void* cw, const float* scl, void* out, int N, int K, int RB, cudaStream_t st);
int64_t cfrun(int64_t cfg_id, torch::Tensor cw, torch::Tensor x, torch::Tensor out, torch::Tensor ws, torch::Tensor scl,
			  int64_t M, int64_t N, int64_t K, int64_t S, int64_t H, std::optional<torch::Tensor> dbg, int64_t query) {
  int r = cflat_run((int)cfg_id, cw.data_ptr(), x.data_ptr(), out.data_ptr(), (float*)ws.data_ptr(),
					(const float*)scl.data_ptr(), (int)M, (int)N, (int)K, (int)S, (int)H,
					dbg.has_value() ? (unsigned long long*)dbg->data_ptr() : nullptr, (int)query,
					at::cuda::getCurrentCUDAStream());
  TORCH_CHECK(query || r == 0, "cflat gemm launch failed: ", r);
  return r;
}
int64_t cmrun(int64_t cfg_id, torch::Tensor cw, torch::Tensor x, torch::Tensor out, torch::Tensor scl, int64_t M,
			  int64_t N, int64_t K, std::optional<torch::Tensor> dbg, int64_t query) {
  int r = cmms_run((int)cfg_id, cw.data_ptr(), x.data_ptr(), out.data_ptr(), (const float*)scl.data_ptr(), (int)M,
				   (int)N, (int)K, dbg.has_value() ? (unsigned long long*)dbg->data_ptr() : nullptr, (int)query,
				   at::cuda::getCurrentCUDAStream());
  TORCH_CHECK(query || r == 0, "cmms gemm launch failed: ", r);
  return r;
}
int cbig_run(int cfg_id, const void* cw, const void* x, void* out, float* ws, const float* scl, int M, int N, int K,
			 int S, unsigned long long* dbg, int query, cudaStream_t st);
int64_t cbrun(int64_t cfg_id, torch::Tensor cw, torch::Tensor x, torch::Tensor out, torch::Tensor ws, torch::Tensor scl,
			  int64_t M, int64_t N, int64_t K, int64_t S, std::optional<torch::Tensor> dbg, int64_t query) {
  int r = cbig_run((int)cfg_id, cw.data_ptr(), x.data_ptr(), out.data_ptr(), (float*)ws.data_ptr(),
				   (const float*)scl.data_ptr(), (int)M, (int)N, (int)K, (int)S,
				   dbg.has_value() ? (unsigned long long*)dbg->data_ptr() : nullptr, (int)query,
				   at::cuda::getCurrentCUDAStream());
  TORCH_CHECK(query || r == 0, "cbig gemm launch failed: ", r);
  return r;
}
void c12dec(torch::Tensor cw, torch::Tensor scl, torch::Tensor out, int64_t N, int64_t K, int64_t RB) {
  c12_decode(cw.data_ptr(), (const float*)scl.data_ptr(), out.data_ptr(), (int)N, (int)K, (int)RB,
			 at::cuda::getCurrentCUDAStream());
}

int cfsk_run(int cfg_id, const void* cw, const void* x, void* out, float* ws, const float* scl, int M, int N, int K,
			 int mode, int a, int b, unsigned long long* dbg, int query, cudaStream_t st);
int sk_table(int NT, int KC, int mode, int a, int b, int* outp);
int64_t skrun(int64_t cfg_id, torch::Tensor cw, torch::Tensor x, torch::Tensor out, torch::Tensor ws, torch::Tensor scl,
			  int64_t M, int64_t N, int64_t K, int64_t mode, int64_t a, int64_t b, std::optional<torch::Tensor> dbg,
			  int64_t query) {
  int r = cfsk_run((int)cfg_id, cw.data_ptr(), x.data_ptr(), out.data_ptr(), (float*)ws.data_ptr(),
				   (const float*)scl.data_ptr(), (int)M, (int)N, (int)K, (int)mode, (int)a, (int)b,
				   dbg.has_value() ? (unsigned long long*)dbg->data_ptr() : nullptr, (int)query,
				   at::cuda::getCurrentCUDAStream());
  TORCH_CHECK(query || r == 0, "cfsk gemm launch failed: ", r);
  return r;
}
std::vector<int64_t> sktable(int64_t NT, int64_t KC, int64_t mode, int64_t a, int64_t b) {
  std::vector<int> t((mode == 1 ? NT * a : a) + 1);
  int r = sk_table((int)NT, (int)KC, (int)mode, (int)a, (int)b, t.data());
  if (r) return {};
  return std::vector<int64_t>(t.begin(), t.end());
}
"""
CFSK_CFG = {(8, 2, 6, 4, 4, 2, 1, 0): 0, (16, 2, 6, 4, 4, 2, 1, 0): 1, (32, 4, 4, 2, 4, 2, 1, 0): 2}
CFSK_PLAN = {('qkv_gate', 1): ((8, 2, 6, 4, 4, 2, 1, 0), 2, 132, 300), ('qkv_gate', 8): ((8, 2, 6, 4, 4, 2, 1, 0), 2, 132, 300), ('qkv_gate', 16): ((16, 2, 6, 4, 4, 2, 1, 0), 2, 132, 300), ('qkv_gate', 32): ((32, 4, 4, 2, 4, 2, 1, 0), 1, 3, 40)}
_CFSK_FLAGS = ["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-std=c++20", "--expt-relaxed-constexpr"]
_cfsk = None
_cfsk7 = None


def _build_cfsk():
    global _cfsk
    if _cfsk is None and CFSK_PLAN:
        _cfsk = load_inline(name="muse_cfsk_e336b3f19b_trig", cpp_sources=CFSK_CPP, cuda_sources=CFSK_CU,
                            functions=["skrun"], extra_cuda_cflags=_CFSK_FLAGS)
    return _cfsk


def _build_cfsk7():
    global _cfsk7
    if _cfsk7 is None:
        _cfsk7 = load_inline(name="muse_cfsk7_e336b3f19b_trig", cpp_sources=CFSK_CPP,
                             cuda_sources="#define C12_TRE 7\n" + CFSK_CU, functions=["skrun"],
                             extra_cuda_cflags=_CFSK_FLAGS)
    return _cfsk7


_prepare_cfsk_base = _P_prepare
_kernel_fn_cfsk_base = _P_kernel_fn


def _P_prepare(weights):
    state = _prepare_cfsk_base(weights)
    state["cfsk"] = {}
    for (layer, b), (c, mode, a, bb) in CFSK_PLAN.items():
        e = state.get("c12", {}).get((layer, b))
        if e is None or e[0][0] != "cf" or "c12_ws" not in state:
            continue
        pk = e[1]
        try:
            mod = _build_cfsk() if pk.get("tre", 3) == 3 else _build_cfsk7()
        except Exception as ex:
            print("cfsk module unavailable:", repr(ex)[:300])
            continue
        n, k = weights[layer].shape
        x0 = torch.zeros((c[0], k), dtype=torch.bfloat16, device="cuda")
        o0 = torch.empty((c[0], n), dtype=torch.bfloat16, device="cuda")
        if mod.skrun(CFSK_CFG[c], pk["cw"], x0, o0, state["c12_ws"], pk["scl"], c[0], n, k, mode, a, bb, None, 1) <= 0:
            continue
        try:
            x0.normal_()
            mod.skrun(CFSK_CFG[c], pk["cw"], x0, o0, state["c12_ws"], pk["scl"], c[0], n, k, mode, a, bb, None, 0)
            r = x0.float() @ weights[layer].float().T
            ok = bool(((o0.float() - r).norm() <= 1e-2 * r.norm()).item())
        except Exception as ex:
            print("cfsk trial launch failed:", repr(ex)[:300])
            ok = False
        if ok:
            state["cfsk"][(layer, b)] = (c, mode, a, bb, pk, mod)
    torch.cuda.synchronize()
    return state


def _P_kernel_fn(data, state):
    x, cfg = data["x"], data["config"]
    m = x.shape[0]
    skp = state.get("cfsk")
    if skp and m <= 32 and x.is_contiguous() and x.data_ptr() % 16 == 0:
        e = skp.get((cfg["layer"], 1 if m == 1 else (8 if m <= 8 else (16 if m <= 16 else 32))))
        if e is not None and m <= e[0][0]:
            (c, mode, a, bb, pk, mod), n, k = e, cfg["n"], cfg["k"]
            out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
            mod.skrun(CFSK_CFG[c], pk["cw"], x, out, state["c12_ws"], pk["scl"], m, n, k, mode, a, bb, None, 0)
            return out
    return _kernel_fn_cfsk_base(data, state)


R3_CU = r"""
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <string.h>
#include <stdio.h>

#define DEVI __device__ __forceinline__

DEVI uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

DEVI void mbar_init(uint32_t bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count));
}
DEVI void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
DEVI void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory");
}
DEVI void mbar_arrive_cluster(uint32_t bar_cluster_addr) {
  asm volatile("mbarrier.arrive.shared::cluster.b64 _, [%0];" :: "r"(bar_cluster_addr) : "memory");
}
DEVI void st_async_v2(uint32_t addr, float a, float b, uint32_t bar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];"
			   :: "r"(addr), "f"(a), "f"(b), "r"(bar) : "memory");
}
DEVI void bulk_s2c(uint32_t dst_cluster, uint32_t src_cta, uint32_t bytes, uint32_t bar_cluster) {
  asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
			   :: "r"(dst_cluster), "r"(src_cta), "r"(bytes), "r"(bar_cluster) : "memory");
}
DEVI void bulk_load(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
			   :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
DEVI void mbar_wait(uint32_t bar, uint32_t phase) {
  asm volatile("{\n.reg .pred P1;\nLAB_WAIT:\n"
			   "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
			   "@P1 bra DONE;\nbra LAB_WAIT;\nDONE:\n}\n" :: "r"(bar), "r"(phase) : "memory");
}
DEVI void mbar_wait_cluster(uint32_t bar, uint32_t phase) {
  asm volatile("{\n.reg .pred P1;\nLAB_WAIT:\n"
			   "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P1, [%0], %1;\n"
			   "@P1 bra DONE;\nbra LAB_WAIT;\nDONE:\n}\n" :: "r"(bar), "r"(phase) : "memory");
}

DEVI uint64_t policy_evict_first() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
  return p;
}
DEVI uint64_t policy_evict_last() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p));
  return p;
}
DEVI void prefetch_tmap(const CUtensorMap* tm) {
  asm volatile("prefetch.tensormap [%0];" :: "l"(tm) : "memory");
}

DEVI void tma_load_2d(uint32_t dst, const CUtensorMap* tm, uint32_t bar, int c0, int c1, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
			   " [%0], [%1, {%3, %4}], [%2], %5;"
			   :: "r"(dst), "l"(tm), "r"(bar), "r"(c0), "r"(c1), "l"(pol) : "memory");
}
DEVI void tma_load_2d_mc(uint32_t dst, const CUtensorMap* tm, uint32_t bar, int c0, int c1, uint16_t mask,
						 uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster"
			   ".L2::cache_hint [%0], [%1, {%3, %4}], [%2], %5, %6;"
			   :: "r"(dst), "l"(tm), "r"(bar), "r"(c0), "r"(c1), "h"(mask), "l"(pol) : "memory");
}
DEVI void tma_load_3d(uint32_t dst, const CUtensorMap* tm, uint32_t bar, int c0, int c1, int c2, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
			   " [%0], [%1, {%3, %4, %5}], [%2], %6;"
			   :: "r"(dst), "l"(tm), "r"(bar), "r"(c0), "r"(c1), "r"(c2), "l"(pol) : "memory");
}
DEVI void tma_load_3d_mc(uint32_t dst, const CUtensorMap* tm, uint32_t bar, int c0, int c1, int c2, uint16_t mask,
						 uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster"
			   ".L2::cache_hint [%0], [%1, {%3, %4, %5}], [%2], %6, %7;"
			   :: "r"(dst), "l"(tm), "r"(bar), "r"(c0), "r"(c1), "r"(c2), "h"(mask), "l"(pol) : "memory");
}
DEVI void tma_load_4d(uint32_t dst, const CUtensorMap* tm, uint32_t bar, int c0, int c1, int c2, int c3,
					  uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
			   " [%0], [%1, {%3, %4, %5, %6}], [%2], %7;"
			   :: "r"(dst), "l"(tm), "r"(bar), "r"(c0), "r"(c1), "r"(c2), "r"(c3), "l"(pol) : "memory");
}

DEVI uint64_t make_desc(uint32_t addr) {
  uint64_t d = 0;
  d |= (uint64_t)((addr & 0x3FFFF) >> 4);
  d |= (uint64_t)1 << 16;
  d |= (uint64_t)(1024 >> 4) << 32;
  d |= (uint64_t)1 << 62;
  return d;
}

DEVI void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DEVI void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> DEVI void wgmma_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
template <int N> DEVI void fence_regs(float (&d)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(d[i]) :: "memory");
}

template <int N> DEVI void wgmma_bf16(float (&d)[N / 2], uint64_t da, uint64_t db);

DEVI void cluster_arrive() { asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory"); }
DEVI void cluster_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory"); }
DEVI void cluster_sync() { cluster_arrive(); cluster_wait(); }
DEVI void cluster_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
DEVI uint32_t mapa(uint32_t addr, uint32_t rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(addr), "r"(rank));
  return r;
}
DEVI uint32_t cluster_rank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
}
DEVI float4 ld_dsmem_v4(uint32_t addr) {
  float4 v;
  asm volatile("ld.shared::cluster.v4.f32 {%0, %1, %2, %3}, [%4];"
			   : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(addr) : "memory");
  return v;
}
DEVI void named_bar(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }

static PFN_cuTensorMapEncodeTiled_v12000 r3_get_encode() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
	cudaDriverEntryPointQueryResult q;
	void* p = nullptr;
	cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q);
	fn = (PFN_cuTensorMapEncodeTiled_v12000)p;
  }
  return fn;
}
static int r3_xmap(CUtensorMap* tm, const void* x, int M, int K, int MT) {
  cuuint64_t gd[3] = {64, (cuuint64_t)M, (cuuint64_t)(K / 64)}, gs[2] = {(cuuint64_t)K * 2, 128};
  cuuint32_t bx[3] = {64, (cuuint32_t)MT, 1}, es[3] = {1, 1, 1};
  return (int)r3_get_encode()(tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, const_cast<void*>(x), gd, gs, bx, es,
							  CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
							  CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}

template <> __device__ __forceinline__ void wgmma_bf16<64>(float (&d)[32], uint64_t da, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
	"wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
	"{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, %33, p, 1, 1, 0, 0;\n}\n"
	: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
	: "l"(da), "l"(db), "r"(1));
}

template <> __device__ __forceinline__ void wgmma_bf16<128>(float (&d)[64], uint64_t da, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\n"
	"wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "
	"{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, p, 1, 1, 0, 0;\n}\n"
	: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
	: "l"(da), "l"(db), "r"(1));
}

DEVI uint64_t r3_timer() { uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
DEVI unsigned long long r3_ld_relaxed64(const unsigned long long* p) {
  unsigned long long v;
  asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
  return v;
}
DEVI unsigned long long r3_atom_add64(unsigned long long* p, unsigned long long v) {
  unsigned long long o;
  asm volatile("atom.add.relaxed.gpu.global.u64 %0, [%1], %2;" : "=l"(o) : "l"(p), "l"(v) : "memory");
  return o;
}
DEVI float4 r3_lds4(uint32_t a) {
  float4 v;
  asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(a) : "memory");
  return v;
}

template <int MT, int NWG, int CM, int STAGES, bool XT, int CL>
__global__ void __launch_bounds__((NWG + 1) * 128 + 32, 1)
r3_k(const uint8_t* __restrict__ wsw, const __nv_bfloat16* __restrict__ xg, float* __restrict__ out, int M, int N,
	 int KC, int S, int GX, int GY, int gxs, unsigned gym, unsigned smag, int H, unsigned long long* __restrict__ ctr,
	 unsigned long long* dbg, int fl, const __grid_constant__ CUtensorMap tmx) {
  dbg = nullptr;
  constexpr int NH = 2;
  constexpr int W_BYTES = NH * 8192;
  constexpr int X_BYTES = MT * 128;
  constexpr int STAGE_BYTES = W_BYTES + X_BYTES;
  constexpr int MTC = CM == 1 ? MT / NWG : MT;
  constexpr int NBUF = CM == 1 ? 1 : NWG;
  constexpr int PITCH = 64 + 4;
  constexpr int NTC = (NWG + 1) * 128;
  constexpr int NT = NTC + 32;
  constexpr int BUF_FLOATS = MT * PITCH;
  constexpr int RED_BYTES = NBUF * BUF_FLOATS * 4;
  constexpr int MAIN_BYTES = STAGES * STAGE_BYTES > RED_BYTES ? STAGES * STAGE_BYTES : RED_BYTES;
  static_assert(MTC % 8 == 0 && MTC >= 8 && MTC <= 256, "tokens per consumer");

  extern __shared__ uint8_t smem_raw[];
  const uint32_t base = (smem_u32(smem_raw) + 1023) & ~1023u;
  uint8_t* base_ptr = smem_raw + (base - smem_u32(smem_raw));
  const uint32_t bar_full = base + MAIN_BYTES;
  const uint32_t bar_empty = bar_full + STAGES * 8;
  float* red = reinterpret_cast<float*>(base_ptr);

  const int tid = threadIdx.x;
  const int wg = tid / 128;
  const int bid = (int)blockIdx.x - H;
  const int GC = GX * GY * S;
  if (dbg && tid == 0) {
	dbg[blockIdx.x * 8 + 0] = r3_timer();
	if (!(CL > 1 && !(fl & 1))) {
	  unsigned smid;
	  asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
	  dbg[blockIdx.x * 8 + 7] = smid + 1;
	}
  }
  if (bid < 0) {
	asm volatile("griddepcontrol.wait;" ::: "memory");
	const int hb = blockIdx.x;
	const int total4 = M * N / 4;
	float4* o4 = reinterpret_cast<float4*>(out);
	for (int i = hb * NT + tid; i < total4; i += H * NT) o4[i] = make_float4(0.f, 0.f, 0.f, 0.f);
	__syncthreads();
	if (tid == 0) {
	  asm volatile("fence.acq_rel.gpu;" ::: "memory");
	  asm volatile("red.relaxed.gpu.global.add.u64 [%0], 1;" :: "l"(ctr + 1) : "memory");
	  if (dbg) dbg[blockIdx.x * 8 + 4] = r3_timer();
	}
	return;
  }
  const bool dsm = CL > 1 && !(fl & 1);
  static_assert((CL & (CL - 1)) == 0, "CL a power of two");
  const bool pbx = CL == 2 && (fl & 2);
  int wbid = bid;
  if (CL > 1 && (fl & 8)) {
	const int nc8 = (GC / CL) >> 3, c = bid / CL;
	wbid = ((c & 7) * nc8 + (c >> 3)) * CL + (bid & (CL - 1));
  }
  const int q = wbid & (CL - 1);
  const int g = pbx ? wbid : wbid / CL;
  int bx, by, kzh;
  if (CL == 1 && (fl & 2)) {
	const int t1 = gym ? (int)__umulhi((unsigned)g, gym) : g;
	by = g - t1 * GY;
	bx = t1 & (GX - 1);
	kzh = t1 >> gxs;
  } else if (CL == 1 && (fl & 8)) {
	const unsigned t2 = (unsigned)g >> gxs;
	by = smag ? (int)__umulhi(t2, smag) : (int)t2;
	kzh = (int)t2 - by * S;
	bx = g & (GX - 1);
  } else {
	bx = g & (GX - 1);
	const unsigned tq = (unsigned)g >> gxs;
	kzh = gym ? (int)__umulhi(tq, gym) : (int)tq;
	by = (int)tq - kzh * GY;
  }
  const int kz = pbx ? kzh : kzh * CL + q;
  const int row0 = bx * 64;
  const int tok0 = by * MT;
  const int dd = fl >> 8;
  int st_begin, nk;
  {
	const int z0 = dd ? (kz & ~1) : kz, z1 = dd ? z0 + 2 : kz + 1;
	const int p0 = smag ? (int)__umulhi((unsigned)(z0 * KC), smag) : z0 * KC;
	const int p1 = smag ? (int)__umulhi((unsigned)(z1 * KC), smag) : z1 * KC;
	if (dd == 0) {
	  st_begin = p0;
	  nk = p1 - p0;
	} else {
	  const int e = (p1 - p0 - dd) >> 1;
	  st_begin = (kz & 1) ? p0 + e : p0;
	  nk = (kz & 1) ? p1 - p0 - e : e;
	}
  }

  if (tid == 0) {
	if (XT) prefetch_tmap(&tmx);
	for (int s = 0; s < STAGES; ++s) {
	  mbar_init(bar_full + 8 * s, XT ? 1 : 129);
	  mbar_init(bar_empty + 8 * s, CM == 1 ? NWG : 1);
	}
	asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  const bool direct = XT && NBUF == 1 && CL == 1 && H > 0 && (fl & 128);
  int it_early = 0;
  if (XT && (fl & 4) && tid == 0) {
	const uint64_t pw = (fl & 16) ? policy_evict_last() : policy_evict_first();
	const uint64_t px = (fl & 32) ? policy_evict_first() : policy_evict_last();
	it_early = nk < STAGES ? nk : STAGES;
	for (int it = 0; it < it_early; ++it) {
	  const uint32_t fb = bar_full + 8 * it;
	  const uint32_t sw = base + it * STAGE_BYTES;
	  if (dbg && it == 0) dbg[blockIdx.x * 8 + 3] = r3_timer();
	  mbar_expect_tx(fb, W_BYTES + X_BYTES);
	  bulk_load(sw, wsw + ((size_t)bx * (KC * NH) + (st_begin + it) * NH) * 8192, W_BYTES, fb, pw);
	}
	asm volatile("griddepcontrol.wait;" ::: "memory");
	asm volatile("fence.proxy.async.global;" ::: "memory");
	asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
	for (int it = 0; it < it_early; ++it)
	  tma_load_3d(base + it * STAGE_BYTES + W_BYTES, &tmx, bar_full + 8 * it, 0, tok0, st_begin + it, px);
  }
  __syncthreads();

  if (wg == 0) {
	if (XT) {
	  if (tid == 0) {
		const uint64_t pw = (fl & 16) ? policy_evict_last() : policy_evict_first();
		const uint64_t px = (fl & 32) ? policy_evict_first() : policy_evict_last();
		if (it_early == 0) {
		  asm volatile("griddepcontrol.wait;" ::: "memory");
		  asm volatile("fence.proxy.async.global;" ::: "memory");
		  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
		}
		for (int it = it_early; it < nk; ++it) {
		  const int s = it % STAGES;
		  if (it >= STAGES) mbar_wait(bar_empty + 8 * s, ((it / STAGES) - 1) & 1);
		  const uint32_t fb = bar_full + 8 * s;
		  const uint32_t sw = base + s * STAGE_BYTES;
		  const int kc = st_begin + it;
		  if (dbg && it == 0) dbg[blockIdx.x * 8 + 3] = r3_timer();
		  mbar_expect_tx(fb, W_BYTES + X_BYTES);
		  bulk_load(sw, wsw + ((size_t)bx * (KC * NH) + kc * NH) * 8192, W_BYTES, fb, pw);
		  tma_load_3d(sw + W_BYTES, &tmx, fb, 0, tok0, kc, px);
		}
	  }
	  if (direct) return;
	} else {
	  const uint64_t pw = policy_evict_first();
	  asm volatile("griddepcontrol.wait;" ::: "memory");
	  if (tid == 0) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
	  for (int it = 0; it < nk; ++it) {
		const int s = it % STAGES;
		if (it >= STAGES) mbar_wait(bar_empty + 8 * s, ((it / STAGES) - 1) & 1);
		const uint32_t fb = bar_full + 8 * s;
		const uint32_t sw = base + s * STAGE_BYTES;
		const int kc = st_begin + it;
		if (tid == 0) {
		  if (dbg && it == 0) dbg[blockIdx.x * 8 + 3] = r3_timer();
		  mbar_expect_tx(fb, W_BYTES);
		  bulk_load(sw, wsw + ((size_t)bx * (KC * NH) + kc * NH) * 8192, W_BYTES, fb, pw);
		}
		const uint32_t sxs = sw + W_BYTES;
		for (int e = tid; e < MT * 8; e += 128) {
		  const int row = e / 8, c16 = e % 8;
		  const int tok = tok0 + row;
		  const __nv_bfloat16* src = xg + (size_t)(tok < M ? tok : 0) * (KC * 64) + kc * 64 + c16 * 8;
		  const uint32_t dst = sxs + row * 128 + ((c16 ^ (row & 7)) << 4);
		  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(tok < M ? 16 : 0) : "memory");
		}
		asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(fb) : "memory");
	  }
	}
  } else if (wg <= NWG) {
	const int c = wg - 1;
	constexpr int NACC = MTC <= 32 ? 4 : (MTC <= 64 ? 2 : 1);
	float acc[MTC / 2];
	float acc2[NACC > 1 ? NACC - 1 : 1][MTC / 2];
#pragma unroll
	for (int i = 0; i < MTC / 2; ++i) {
	  acc[i] = 0.f;
#pragma unroll
	  for (int a = 0; a < NACC - 1; ++a) acc2[a][i] = 0.f;
	}
	int prev_s = -1;
	const int it0 = CM == 0 ? c : 0;
	constexpr int ITD = CM == 0 ? NWG : 1;
	constexpr bool SOLO = (CM == 0 && NWG > 1);
	for (int it = it0; it < nk; it += ITD) {
	  const int s = it % STAGES;
	  mbar_wait(bar_full + 8 * s, (it / STAGES) & 1);
	  if (dbg && tid == 128 && it == it0) dbg[blockIdx.x * 8 + 1] = r3_timer();
	  const uint32_t sw = base + s * STAGE_BYTES;
	  const uint32_t sx = sw + W_BYTES + (CM == 1 ? c * MTC * 128 : 0);
	  wgmma_fence();
#pragma unroll
	  for (int kk = 0; kk < 4; ++kk) {
		const uint64_t db = make_desc(sx + kk * 32);
#pragma unroll
		for (int h = 0; h < NH; ++h) {
		  const uint64_t da = make_desc(sw + h * 8192 + kk * 32);
		  const int a = (kk * NH + h) % NACC;
		  if (a == 0) wgmma_bf16<MTC>(acc, da, db);
		  else wgmma_bf16<MTC>(acc2[a > 0 ? a - 1 : 0], da, db);
		}
	  }
	  wgmma_commit();
	  if (SOLO) {
		wgmma_wait<0>();
		if ((tid & 127) == 0) mbar_arrive(bar_empty + 8 * s);
	  } else {
		wgmma_wait<1>();
		if (prev_s >= 0 && (tid & 127) == 0) mbar_arrive(bar_empty + 8 * prev_s);
		prev_s = s;
	  }
	}
	wgmma_wait<0>();
	fence_regs(acc);
#pragma unroll
	for (int a = 0; a < NACC - 1; ++a) {
	  fence_regs(acc2[a]);
#pragma unroll
	  for (int i = 0; i < MTC / 2; ++i) acc[i] += acc2[a][i];
	}
	if (dbg && tid == 128) dbg[blockIdx.x * 8 + 2] = r3_timer();
	const int w = (tid & 127) / 32, l = tid & 31;
	if (direct) {
	  named_bar(2, NWG * 128 + 32);
	  const int mvalid = min(MT, M - tok0);
	  const int j = (l >> 2) & 3, b = l & 3, cq = l >> 4;
	  const bool o1 = (j & 1) != 0, o2 = (j & 2) != 0;
	  const int tb = CM == 1 ? c * MTC : 0;
	  const int rr = w * 16 + cq * 4 + (j >> 1) * 8;
#pragma unroll
	  for (int i = 0; i < MTC / 8; ++i) {
		float x0 = acc[4 * i + 0], x1 = acc[4 * i + 1], x2 = acc[4 * i + 2], x3 = acc[4 * i + 3];
		float sa = o1 ? x0 : x1, sb = o1 ? x2 : x3;
		sa = __shfl_xor_sync(0xffffffffu, sa, 4);
		sb = __shfl_xor_sync(0xffffffffu, sb, 4);
		if (o1) { x0 = sa; x2 = sb; } else { x1 = sa; x3 = sb; }
		sa = o2 ? x0 : x2;
		sb = o2 ? x1 : x3;
		sa = __shfl_xor_sync(0xffffffffu, sa, 8);
		sb = __shfl_xor_sync(0xffffffffu, sb, 8);
		if (o2) { x0 = sa; x1 = sb; } else { x2 = sa; x3 = sb; }
		const int tk = tb + i * 8 + b * 2 + (j & 1);
		if (tk < mvalid) {
		  float* p = out + (size_t)(tok0 + tk) * N + row0 + rr;
		  asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};"
					   :: "l"(p), "f"(x0), "f"(x1), "f"(x2), "f"(x3) : "memory");
		}
	  }
	  if (dbg && tid == 128) dbg[blockIdx.x * 8 + 6] = r3_timer();
	  return;
	}
	if (NWG > 1) named_bar(1, NWG * 128);
	const int r = w * 16 + l / 4;
	if (CL > 1 && NBUF > 1) {
	  if (c > 0) {
		float* rb = red + (c - 1) * BUF_FLOATS;
#pragma unroll
		for (int i = 0; i < MTC / 2; ++i) rb[i * 128 + (tid & 127)] = acc[i];
	  }
	  named_bar(1, NWG * 128);
	  if (c == 0) {
#pragma unroll
		for (int c2 = 1; c2 < NWG; ++c2)
#pragma unroll
		  for (int i = 0; i < MTC / 2; ++i) acc[i] += red[(c2 - 1) * BUF_FLOATS + i * 128 + (tid & 127)];
	  }
	  if (c == 0) {
		float* rb = red + (NBUF - 1) * BUF_FLOATS;
#pragma unroll
		for (int i = 0; i < MTC / 8; ++i) {
		  const int tk = i * 8 + (l % 4) * 2;
		  rb[tk * PITCH + r] = acc[4 * i + 0];
		  rb[(tk + 1) * PITCH + r] = acc[4 * i + 1];
		  rb[tk * PITCH + r + 8] = acc[4 * i + 2];
		  rb[(tk + 1) * PITCH + r + 8] = acc[4 * i + 3];
		}
	  }
	} else {
	  float* rb = red + (CM == 0 ? c : 0) * BUF_FLOATS;
	  const int tb = CM == 1 ? c * MTC : 0;
#pragma unroll
	  for (int i = 0; i < MTC / 8; ++i) {
		const int tk = tb + i * 8 + (l % 4) * 2;
		rb[tk * PITCH + r] = acc[4 * i + 0];
		rb[(tk + 1) * PITCH + r] = acc[4 * i + 1];
		rb[tk * PITCH + r + 8] = acc[4 * i + 2];
		rb[(tk + 1) * PITCH + r + 8] = acc[4 * i + 3];
	  }
	}
  } else if (H > 0) {
	if ((tid & 31) == 0) {
	  const unsigned long long t = r3_atom_add64(ctr, 1ull);
	  const unsigned long long target = (t / (unsigned long long)GC + 1) * (unsigned long long)H;
	  unsigned long long h;
	  do { h = r3_ld_relaxed64(ctr + 1); } while (h < target);
	  asm volatile("fence.acq_rel.gpu;" ::: "memory");
	  if (dbg) dbg[blockIdx.x * 8 + 5] = r3_timer();
	}
	__syncwarp();
	if (direct) {
	  named_bar(2, NWG * 128 + 32);
	  return;
	}
  }

  const int mvalid = min(MT, M - tok0);
  const bool bulk = NBUF == 1 && CL == 1 && H > 0 && (fl & 64);
  if (bulk) asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  __syncthreads();
  if (dbg && tid == 0) dbg[blockIdx.x * 8 + 4] = r3_timer();
  if (bulk) {
	if (tid < mvalid) {
	  asm volatile("fence.proxy.async.global;" ::: "memory");
	  const uint32_t src = smem_u32(red + tid * PITCH);
	  float* p = out + (size_t)(tok0 + tid) * N + row0;
	  asm volatile("cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32 [%0], [%1], 256;" :: "l"(p), "r"(src) : "memory");
	  asm volatile("cp.async.bulk.commit_group;" ::: "memory");
	  asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
	}
	if (dbg && tid == 0) dbg[blockIdx.x * 8 + 6] = r3_timer();
	return;
  }
  constexpr int RB0 = (CL > 1 && NBUF > 1) ? NBUF - 1 : 0;
  if (dsm) {
	cluster_sync();
	if (dbg && tid == 0) dbg[blockIdx.x * 8 + 7] = r3_timer();
  }
  const int items = mvalid * 16;
  int i0 = 0, i1 = items;
  if (dsm) {
	const int per = (items + CL - 1) / CL;
	i0 = q * per;
	i1 = min(items, i0 + per);
  }
  const uint32_t red_s = smem_u32(red);
  for (int i = i0 + tid; i < i1; i += NT) {
	const int t = i >> 4, r4 = (i & 15) * 4;
	const uint32_t off = (uint32_t)(t * PITCH + r4) * 4u;
	float4 v;
	if (dsm) {
	  v = r3_lds4(red_s + RB0 * BUF_FLOATS * 4 + off);
#pragma unroll
	  for (int p = 1; p < CL; ++p) {
		const float4 u = ld_dsmem_v4(mapa(red_s + RB0 * BUF_FLOATS * 4 + off, (uint32_t)((q + p) % CL)));
		v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w;
	  }
	} else if (CL > 1) {
	  v = r3_lds4(red_s + RB0 * BUF_FLOATS * 4 + off);
	} else {
	  v = r3_lds4(red_s + off);
#pragma unroll
	  for (int b = 1; b < NBUF; ++b) {
		const float4 u = r3_lds4(red_s + b * BUF_FLOATS * 4 + off);
		v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w;
	  }
	}
	float* p = out + (size_t)(tok0 + t) * N + row0 + r4;
	if (H > 0)
	  asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};"
				   :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
	else
	  *reinterpret_cast<float4*>(p) = v;
  }
  if (dbg && tid == 0) dbg[blockIdx.x * 8 + 6] = r3_timer();
  if (dsm) cluster_sync();
}

__global__ void r3_stamp_k(unsigned long long* d) { if (threadIdx.x == 0) d[0] = r3_timer(); }
void r3_stamp(unsigned long long* d, cudaStream_t st) { r3_stamp_k<<<1, 32, 0, st>>>(d); }

template <int MT, int NWG, int CM, int STAGES, bool XT, int CL>
static int r3_launch_t(const void* wsw, const void* x, void* out, int M, int N, int K, int S, int H, int fl,
					   unsigned long long* ctr, unsigned long long* dbg, int query, cudaStream_t st) {
  constexpr int STAGE_BYTES = 2 * 8192 + MT * 128;
  constexpr int NBUF = CM == 1 ? 1 : NWG;
  constexpr int RED_BYTES = NBUF * MT * 68 * 4;
  constexpr int MAIN_BYTES = STAGES * STAGE_BYTES > RED_BYTES ? STAGES * STAGE_BYTES : RED_BYTES;
  constexpr int NT = (NWG + 1) * 128 + 32;
  constexpr int SMEM = 1024 + MAIN_BYTES + STAGES * 16 + 64;
  auto kern = r3_k<MT, NWG, CM, STAGES, XT, CL>;
  static int state = 0;
  if (SMEM > 227 * 1024) return -4;
  if (state == 0) {
	state = -1;
	if (cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM) != cudaSuccess) { cudaGetLastError(); return -1; }
	if (CL > 8 && cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1) != cudaSuccess) { cudaGetLastError(); return -2; }
	state = 1;
  }
  if (state < 0) return -1;
  if (N % 64 != 0 || K % 64 != 0 || M < 1) return -3;
  if (S < 1 || S % CL != 0 || (K / 64) < S) return -5;
  if ((fl & 1) && H == 0) return -10;
  if ((fl & 2) && CL > 1 && (CL != 2 || !(fl & 1))) return -11;
  if ((fl >> 8) > 0 && (S % 2 != 0 || (fl >> 8) >= 2 * (K / 64) / S - 1)) return -13;
  const int GX = N / 64, GY = (M + MT - 1) / MT;
  if ((GX & (GX - 1)) != 0) return -14;
  int gxs = 0;
  while ((1 << gxs) < GX) ++gxs;
  const unsigned gym = GY == 1 ? 0u : (unsigned)((0x100000000ull + GY - 1) / GY);
  const unsigned smag = S == 1 ? 0u : (unsigned)((0x100000000ull + S - 1) / S);
  const long long GC = (long long)GX * GY * S;
  if ((fl & 8) && CL > 1 && (GC / CL) % 8 != 0) return -11;
  if (H > 0) {
	if (GY > 15) return -6;
	if (H % CL != 0) return -7;
	if (!query && ctr == nullptr) return -8;
  } else if (CL != S) {
	return -9;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)(GC + H));
  cfg.blockDim = dim3(NT);
  cfg.dynamicSmemBytes = SMEM;
  cfg.stream = st;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = CL;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = CL > 1 ? 1 : 0;
  if (query) {
	int dev = 0, nsm = 0;
	cudaGetDevice(&dev);
	cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
	if (CL == 1) {
	  int per_sm = 0;
	  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kern, NT, SMEM);
	  if (query == 2) return per_sm * nsm;
	  return (long long)per_sm * nsm >= GC + H ? 1 : 0;
	}
	int nc = 0;
	cudaError_t e = cudaOccupancyMaxActiveClusters(&nc, kern, &cfg);
	if (e != cudaSuccess) { cudaGetLastError(); return 0; }
	if (query == 2) return nc * CL;
	return (long long)nc * CL >= GC + H ? 1 : 0;
  }
  CUtensorMap tmx;
  memset(&tmx, 0, sizeof(tmx));
  if (XT && r3_xmap(&tmx, x, M, K, MT) != 0) return -20;
  {
	static cudaLaunchAttribute pat[4];
	unsigned na = 0;
	for (unsigned i = 0; i < cfg.numAttrs; ++i) pat[na++] = cfg.attrs[i];
	pat[na].id = cudaLaunchAttributeProgrammaticStreamSerialization;
	pat[na].val.programmaticStreamSerializationAllowed = 1;
	cfg.attrs = pat;
	cfg.numAttrs = na + 1;
  }
  cudaError_t e = cudaLaunchKernelEx(&cfg, kern, (const uint8_t*)wsw, (const __nv_bfloat16*)x, (float*)out, M, N, K / 64,
									 S, GX, GY, gxs, gym, smag, H, H > 0 ? ctr + 2 * GY : nullptr, dbg, fl, tmx);
  return e == cudaSuccess ? 0 : 1000 + (int)e;
}

int r3_run(int cfg_id, const void* wsw, const void* x, void* out, int M, int N, int K, int S, int H, int fl,
		   unsigned long long* ctr, unsigned long long* dbg, int query, cudaStream_t st) {
  switch (cfg_id) {
	case 0: return r3_launch_t<64, 1, 0, 8, true, 1>(wsw, x, out, M, N, K, S, H, fl, ctr, dbg, query, st);
	case 1: return r3_launch_t<128, 1, 0, 5, true, 1>(wsw, x, out, M, N, K, S, H, fl, ctr, dbg, query, st);
	default: return -100;
  }
}
"""
R3_CPP = r"""#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

int r3_run(int cfg_id, const void* wsw, const void* x, void* out, int M, int N, int K, int S, int H, int fl,
		   unsigned long long* ctr, unsigned long long* dbg, int query, cudaStream_t st);
void r3_stamp(unsigned long long* d, cudaStream_t st);
void r3stamp(torch::Tensor d) { r3_stamp((unsigned long long*)d.data_ptr(), at::cuda::getCurrentCUDAStream()); }
int64_t r3run(int64_t cfg_id, torch::Tensor wsw, torch::Tensor x, torch::Tensor out, int64_t M, int64_t N, int64_t K,
			  int64_t S, int64_t H, int64_t fl, std::optional<torch::Tensor> ctr, std::optional<torch::Tensor> dbg, int64_t query) {
  int r = r3_run((int)cfg_id, wsw.data_ptr(), x.data_ptr(), out.data_ptr(), (int)M, (int)N, (int)K, (int)S, (int)H, (int)fl,
				 ctr.has_value() ? (unsigned long long*)ctr->data_ptr() : nullptr,
				 dbg.has_value() ? (unsigned long long*)dbg->data_ptr() : nullptr, (int)query,
				 at::cuda::getCurrentCUDAStream());
  TORCH_CHECK(query || r == 0, "r3 launch failed: ", r);
  return r;
}
"""
R3_IDS = {(64, 1, 0, 8, True, 1): 0, (128, 1, 0, 5, True, 1): 1}
R3_PLAN = {64: ((64, 1, 0, 8, True, 1), 24, 20), 128: ((64, 1, 0, 8, True, 1), 16, 532), 256: ((128, 1, 0, 5, True, 1), 16, 532)}
R3_H = 4
_r3mod = None


def _build_r3():
    global _r3mod
    if _r3mod is None:
        _r3mod = load_inline(name="muse_r3_f4d2e94b54_pdl", cpp_sources=R3_CPP, cuda_sources=R3_CU, functions=["r3run"],
                             extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-std=c++20",
                                                "--expt-relaxed-constexpr"])
    return _r3mod


_prepare_r3_base = _P_prepare
_kernel_fn_r3_base = _P_kernel_fn


def _P_prepare(weights):
    state = _prepare_r3_base(weights)
    state["r3"] = None
    try:
        mod = _build_r3()
    except Exception as e:
        print("r3 router module unavailable:", repr(e)[:300])
        return state
    wsw = state["packed"]["router"]
    plan = {}
    for b, (c, s, fl) in R3_PLAN.items():
        x = torch.zeros((b, 8192), dtype=torch.bfloat16, device="cuda")
        o = torch.zeros((b, 256), dtype=torch.float32, device="cuda")
        if mod.r3run(R3_IDS[c], wsw, x, o, b, 256, 8192, s, R3_H, fl, None, None, 1) == 1:
            plan[b] = (R3_IDS[c], s, fl, torch.zeros(32, dtype=torch.int64, device="cuda"))
    state["r3"] = {"wsw": wsw, "plan": plan}
    torch.cuda.synchronize()
    return state


def _P_kernel_fn(data, state):
    r3 = state.get("r3")
    x = data["x"]
    m = x.shape[0]
    if (r3 is not None and data["config"]["layer"] == "router" and 33 <= m <= 256 and x.is_contiguous()
            and x.data_ptr() % 16 == 0):
        p = r3["plan"].get(64 if m <= 64 else (128 if m <= 128 else 256))
        if p is not None:
            out = torch.empty((m, 256), dtype=torch.float32, device=x.device)
            _r3mod.r3run(p[0], r3["wsw"], x, out, m, 256, 8192, p[1], R3_H, p[2], p[3], None, 0)
            return out
    return _kernel_fn_r3_base(data, state)


_prepare_seq = _P_prepare


def _P_prepare(weights):
    import concurrent.futures
    builders = [_build_cfsk, _build, _build_cutlass, _build_flat, _build_nkk, _build_router, _build_c12, _build_cdl, _build_nsw, _build_r3]
    with concurrent.futures.ThreadPoolExecutor(len(builders)) as ex:
        for f in [ex.submit(b) for b in builders]:
            try:
                f.result()
            except Exception:
                pass
    return _prepare_seq(weights)



LT_CPP = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cublasLt.h>
#include <cstring>
#include <vector>

namespace {
struct LtPlan {
  cublasLtMatmulDesc_t op;
  cublasLtMatrixLayout_t a, b, c;
  cublasLtMatmulAlgo_t algo;
  size_t ws;
};
cublasLtHandle_t g_lt = nullptr;
std::vector<LtPlan> g_plans;
}

int64_t ltmake(int64_t M, int64_t N, int64_t K, int64_t tile, int64_t pref_ws, int64_t max_ws, int64_t cdt,
			   int64_t clu, int64_t cust) {
  if (!g_lt && cublasLtCreate(&g_lt) != CUBLAS_STATUS_SUCCESS) return -1;
  LtPlan p;
  if (cublasLtMatmulDescCreate(&p.op, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) return -2;
  cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
  cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta));
  cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb));
  cublasLtMatrixLayoutCreate(&p.a, CUDA_R_16BF, K, N, K);
  cublasLtMatrixLayoutCreate(&p.b, CUDA_R_16BF, K, M, K);
  cublasLtMatrixLayoutCreate(&p.c, cdt ? CUDA_R_32F : CUDA_R_16BF, N, M, N);
  cublasLtMatmulPreference_t pref;
  cublasLtMatmulPreferenceCreate(&pref);
  uint64_t ws = (uint64_t)pref_ws;
  cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws));
  cublasLtMatmulHeuristicResult_t res;
  memset(&res, 0, sizeof(res));
  int got = 0;
  cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(g_lt, p.op, p.a, p.b, p.c, p.c, pref, 1, &res, &got);
  cublasLtMatmulPreferenceDestroy(pref);
  if (st != CUBLAS_STATUS_SUCCESS || got < 1) return -3;
  p.algo = res.algo;
  uint32_t t = (uint32_t)tile, cl = 0, sk = 1, rs = CUBLASLT_REDUCTION_SCHEME_NONE;
  cublasLtMatmulAlgoConfigSetAttribute(&p.algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &t, sizeof(t));
  cublasLtMatmulAlgoConfigSetAttribute(&p.algo, CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID, &cl, sizeof(cl));
  cublasLtMatmulAlgoConfigSetAttribute(&p.algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &sk, sizeof(sk));
  cublasLtMatmulAlgoConfigSetAttribute(&p.algo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &rs, sizeof(rs));
  uint16_t c16 = (uint16_t)clu;
  uint32_t c32 = (uint32_t)cust;
  if (clu >= 0) cublasLtMatmulAlgoConfigSetAttribute(&p.algo, CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID, &c16, sizeof(c16));
  if (cust >= 0) cublasLtMatmulAlgoConfigSetAttribute(&p.algo, CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION, &c32, sizeof(c32));
  if (clu >= 0) {
	uint32_t t2 = 0;
	uint16_t c2 = 0;
	size_t w = 0;
	cublasLtMatmulAlgoConfigGetAttribute(&p.algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &t2, sizeof(t2), &w);
	cublasLtMatmulAlgoConfigGetAttribute(&p.algo, CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID, &c2, sizeof(c2), &w);
	if (t2 != t || c2 != c16) return -6;
  }
  cublasLtMatmulHeuristicResult_t chk;
  memset(&chk, 0, sizeof(chk));
  if (cublasLtMatmulAlgoCheck(g_lt, p.op, p.a, p.b, p.c, p.c, &p.algo, &chk) != CUBLAS_STATUS_SUCCESS) return -4;
  if (chk.workspaceSize > (size_t)max_ws) return -5;
  p.ws = chk.workspaceSize;
  g_plans.push_back(p);
  return (int64_t)g_plans.size() - 1;
}

void ltrun(int64_t pid, torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor ws) {
  const LtPlan& p = g_plans[pid];
  const float alpha = 1.f, beta = 0.f;
  cublasStatus_t st = cublasLtMatmul(g_lt, p.op, &alpha, w.data_ptr(), p.a, x.data_ptr(), p.b, &beta, out.data_ptr(), p.c,
									 out.data_ptr(), p.c, &p.algo, ws.data_ptr(), (size_t)ws.numel(),
									 at::cuda::getCurrentCUDAStream());
  TORCH_CHECK(st == CUBLAS_STATUS_SUCCESS, "cublasLtMatmul failed: ", (int)st);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("ltmake", &ltmake);
  m.def("ltrun", &ltrun);
}
"""
LT_TABLE = {('pooler', 193): 398, ('pooler', 194): 398, ('pooler', 195): 398, ('pooler', 196): 398, ('pooler', 197): 398, ('pooler', 198): 398, ('pooler', 199): 398, ('pooler', 200): 398, ('pooler', 201): 398, ('pooler', 202): 398, ('pooler', 203): 398, ('pooler', 204): 398, ('pooler', 205): 398, ('pooler', 206): 398, ('pooler', 207): 398, ('pooler', 208): 398, ('pooler', 209): 398, ('pooler', 210): 398, ('pooler', 211): 398, ('pooler', 212): 398, ('pooler', 213): 398, ('pooler', 214): 398, ('pooler', 215): 398, ('pooler', 216): 398, ('pooler', 217): 398, ('pooler', 218): 398, ('pooler', 219): 398, ('pooler', 220): 398, ('pooler', 221): 398, ('pooler', 222): 398, ('pooler', 223): 398, ('pooler', 224): 321, ('pooler', 225): 18, ('pooler', 226): 18, ('pooler', 227): 18, ('pooler', 228): 18, ('pooler', 229): 18, ('pooler', 230): 18, ('pooler', 231): 18, ('pooler', 232): 18, ('pooler', 233): 18, ('pooler', 234): 18, ('pooler', 235): 18, ('pooler', 236): 18, ('pooler', 237): 18, ('pooler', 238): 18, ('pooler', 239): 18, ('pooler', 240): 322, ('pooler', 241): 18, ('pooler', 242): 18, ('pooler', 243): 18, ('pooler', 244): 18, ('pooler', 245): 18, ('pooler', 246): 18, ('pooler', 247): 18, ('pooler', 248): 17, ('pooler', 249): 18, ('pooler', 250): 18, ('pooler', 251): 18, ('pooler', 252): 18, ('pooler', 253): 18, ('pooler', 254): 18, ('pooler', 255): 18, ('pooler', 256): 17, ('qkv_gate', 193): 320, ('qkv_gate', 194): 320, ('qkv_gate', 195): 320, ('qkv_gate', 196): 320, ('qkv_gate', 197): 320, ('qkv_gate', 198): 320, ('qkv_gate', 199): 320, ('qkv_gate', 200): 320, ('qkv_gate', 208): 320, ('qkv_gate', 241): 134, ('qkv_gate', 242): 134, ('qkv_gate', 243): 134, ('qkv_gate', 244): 134, ('qkv_gate', 245): 134, ('qkv_gate', 246): 134, ('qkv_gate', 247): 134, ('qkv_gate', 248): 134, ('qkv_gate', 249): 134, ('qkv_gate', 250): 134, ('qkv_gate', 251): 134, ('qkv_gate', 252): 134, ('qkv_gate', 253): 134, ('qkv_gate', 254): 134, ('qkv_gate', 255): 134, ('qkv_gate', 256): 134}
_lt = None


def _build_lt():
    global _lt
    if _lt is None:
        _lt = load_inline(name="muse_lt_611aa4955b_c32", cpp_sources=LT_CPP, extra_ldflags=["-lcublasLt"], with_cuda=True)
    return _lt


_prepare_lt_base = _P_prepare
_kernel_fn_lt_base = _P_kernel_fn


def _P_prepare(weights):
    import concurrent.futures
    with concurrent.futures.ThreadPoolExecutor(1) as ex:
        fut = ex.submit(_build_lt)
        state = _prepare_lt_base(weights)
        try:
            fut.result()
        except Exception as e:
            print("lt module unavailable:", repr(e)[:300])
    state["lt"] = {}
    if _lt is None:
        return state
    state["lt_ws"] = torch.empty(4 << 20, dtype=torch.uint8, device="cuda")
    for (layer, m), tile in LT_TABLE.items():
        if layer not in state["dense"]:
            continue
        w = state["dense"][layer]
        n, k = w.shape
        pid = _lt.ltmake(m, n, k, tile, 64 << 20, state["lt_ws"].numel(), 0, -1, -1)
        if pid < 0:
            continue
        try:
            x = torch.randn((m, k), device="cuda").to(torch.bfloat16)
            o = torch.empty((m, n), dtype=torch.bfloat16, device="cuda")
            _lt.ltrun(pid, w, x, o, state["lt_ws"])
            r = F.linear(x, w).float()
            ok = bool(((o.float() - r).norm() <= 5e-3 * r.norm()).item())
        except Exception as e:
            print("lt trial failed:", repr(e)[:300])
            ok = False
        if ok:
            state["lt"][(layer, m)] = pid
    torch.cuda.synchronize()
    return state


def _P_kernel_fn(data, state):
    x, cfg = data["x"], data["config"]
    lt = state.get("lt")
    if lt:
        pid = lt.get((cfg["layer"], x.shape[0]))
        if pid is not None and x.is_contiguous() and x.data_ptr() % 16 == 0:
            out = torch.empty((x.shape[0], cfg["n"]), dtype=torch.bfloat16, device=x.device)
            _lt.ltrun(pid, state["dense"][cfg["layer"]], x, out, state["lt_ws"])
            return out
    return _kernel_fn_lt_base(data, state)

# ====================================================================================================
# the layer
# ====================================================================================================

HIDDEN = 8192
D_EXPERT = 4096
UNPOOL_SLICE = 1024
ROUTER_MULT = 0.1767766952966369
B1_EARLY_TRIGGER = 0  # up to 8 tokens the post-attention boundary lets the FP32 router launch at its entry
CLUSTER_MAX_ROWS = 64  # boundary rows split over clusters of 8 CTAs up to this many tokens, else one CTA per row
BOUNDARY_MODE = 0  # dev bits: 8 = no clusters, 16 = plain launches, 32 = 512 threads per row above 64 rows
ROUTE_EARLY_TRIG = True  # with the published routing: route triggers right after publishing, before its wait
# the post-attention boundary with the max smem carveout (a per-launch attribute: the pooler's early CTAs fit beside
# its CTAs): 1 at every token count; 2 only on the router-in-pooler path (5..8 tokens: its 185 KB CTAs must start beside
# the boundary's; elsewhere it measured -0.2..-0.7% at T = 16 / 128 / 256 on H100)
BOUNDARY_CARVE = 2
B1_ROUTER_FUSED = True  # one token: the post-attention boundary and the FP32 router in one kernel (b1r)
# 5..8 tokens: no router32b launch; the pooler kernel (cmms, RTR instance: patches/proj_rtr.py) bulk-copies its FP32
# router tiles before its wait, its consumer warps compute the 16 partials (bit-identical to router32b's) before their
# pooler loop, and its producer thread publishes them (release counter) before its trigger; route acquires the counter
# before its own wait. False: router32b + the plain pooler (T <= 4, T = 1 and T > 8 never take this path)
ROUTER_IN_POOLER = True
RIP_PUB = 4  # partial publications per pooler CTA (patches/proj_rtr.py RTR_EARLY: one per storing warp; 1 = late mode)
RIP_ROUTE_TRIG = True  # router-in-pooler path: route lets the MoE launch at its publish (True) or after its wait

# 256 tokens: the router folded into the pooler GEMM (one cuBLASLt GEMM over [pooler; router hi; router lo], FP32
# output; route sums the two logit blocks after its wait): candidate (tile id, cluster shape id, custom option), the
# first that passes cuBLASLt's check and a trial against the FP64 product is used; none: r3 + the pooler as before
MERGE_T = 256
MERGE_PLANS = ((125, 5, 0), (135, 5, 6), (135, 7, 2))


def _lyr_residual(gate):
    w = gate.float() / 0.3
    beta = torch.sigmoid(w)
    alpha = torch.sqrt(torch.clamp(torch.sigmoid(-w) * (1.0 + beta), min=1e-3))
    return alpha.contiguous(), beta.contiguous()


_LYR_CU = r"""
// Glue kernels between the big operators, each launched with programmatic dependent launch (PDL): a kernel loads what
// does not depend on its predecessor (weights, parameters, the step's inputs) before griddepcontrol.wait, and lets
// its successor launch right after the wait (so a kernel's pre-wait loads only read outputs of kernels at least two
// launches back).
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#ifndef ROUTER_LATE_TRIG
#define ROUTER_LATE_TRIG 0  // FP32 router: let the pooler launch only once this CTA has stored its partials
#endif
#ifndef ROUTER_PRE
#define ROUTER_PRE 8  // FP32 router: weight float4s per thread loaded before griddepcontrol.wait (of 8)
#endif

namespace lyr27 {  // versioned with the module name: same-named namespaces of different builds collide

__device__ __forceinline__ void gdc_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void gdc_launch() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

// block-wide sum (every thread gets it); red holds NT / 32 floats used once per call site
template <int NT>
__device__ __forceinline__ float block_sum(float v, float* red) {
  v = warp_sum(v);
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
  __syncthreads();
  float s = (threadIdx.x & 31) < NT / 32 ? red[threadIdx.x & 31] : 0.f;
  return warp_sum(s);
}

__device__ __forceinline__ void unpack8(const uint4& u, float* f) {
  const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&u);
#pragma unroll
  for (int i = 0; i < 4; i++) {
    float2 t = __bfloat1622float2(b[i]);
    f[2 * i] = t.x;
    f[2 * i + 1] = t.y;
  }
}

__device__ __forceinline__ uint4 pack8(const float* f) {
  uint4 u;
  __nv_bfloat162* b = reinterpret_cast<__nv_bfloat162*>(&u);
#pragma unroll
  for (int i = 0; i < 4; i++) b[i] = __floats2bfloat162_rn(f[2 * i], f[2 * i + 1]);
  return u;
}

// Global loads in the PDL kernels are coherent ld.global through volatile asm, never ld.global.nc (__ldg / const
// __restrict__ pointers): ptxas moves .nc loads across griddepcontrol.wait in both directions (seen in SASS: weights
// "loaded before the wait" issued after it, and a post-wait .nc load of the predecessor's output hoisted above it;
// .nc also promises data that stays read-only for the kernel's lifetime, which a PDL predecessor's output is not).
// Coherent loads keep their place on either side of the wait.
__device__ __forceinline__ float4 ld4(const float* p) {
  float4 v;
  asm volatile("ld.global.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p));
  return v;
}
__device__ __forceinline__ uint2 ldu2(const void* p) {
  uint2 v;
  asm volatile("ld.global.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
  return v;
}
__device__ __forceinline__ uint4 ldu4(const void* p) {
  uint4 v;
  asm volatile("ld.global.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
__device__ __forceinline__ float ldf(const float* p) {
  float v;
  asm volatile("ld.global.f32 %0, [%1];" : "=f"(v) : "l"(p));
  return v;
}
__device__ __forceinline__ int ldi(const int* p) {
  int v;
  asm volatile("ld.global.s32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}

// read-only data (weights, or rows final before this kernel launched) read after the wait: .nc is valid there and
// lets the compiler merge repeated loads
__device__ __forceinline__ float4 ldn4(const float* __restrict__ p) { return __ldg(reinterpret_cast<const float4*>(p)); }

__device__ __forceinline__ void ld8(const float* p, float* f) {
  float4 a = ld4(p), b = ld4(p + 4);
  f[0] = a.x; f[1] = a.y; f[2] = a.z; f[3] = a.w; f[4] = b.x; f[5] = b.y; f[6] = b.z; f[7] = b.w;
}

__device__ __forceinline__ void st8(float* p, const float* f) {
  *reinterpret_cast<float4*>(p) = make_float4(f[0], f[1], f[2], f[3]);
  *reinterpret_cast<float4*>(p + 4) = make_float4(f[4], f[5], f[6], f[7]);
}

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void st_cluster_f4(uint32_t local_addr, uint32_t rank, float4 v) {
  uint32_t remote;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(remote) : "r"(local_addr), "r"(rank));
  asm volatile("st.shared::cluster.v4.f32 [%0], {%1, %2, %3, %4};" :: "r"(remote), "f"(v.x), "f"(v.y), "f"(v.z),
               "f"(v.w) : "memory");
}

__device__ __forceinline__ void cluster_sync() {
  asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");
}

__device__ __forceinline__ void st4(float* p, float4 v) { *reinterpret_cast<float4*>(p) = v; }

__device__ __forceinline__ float4 ld4bf(const __nv_bfloat16* p) {
  const uint2 u = ldu2(p);
  const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
  const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
  return make_float4(a.x, a.y, b.x, b.y);
}

__device__ __forceinline__ float4 bf4(uint2 u) {
  const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
  const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
  return make_float4(a.x, a.y, b.x, b.y);
}

__device__ __forceinline__ void st4bf(__nv_bfloat16* p, float4 v) {
  __nv_bfloat162 a = __floats2bfloat162_rn(v.x, v.y), b = __floats2bfloat162_rn(v.z, v.w);
  uint2 u;
  u.x = *reinterpret_cast<uint32_t*>(&a);
  u.y = *reinterpret_cast<uint32_t*>(&b);
  *reinterpret_cast<uint2*>(p) = u;
}

__device__ __forceinline__ float4 mul4(float4 a, float4 b) { return make_float4(a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w); }

// Norm-preserving residual boundary for rows of N = 8192, each row split over S CTAs (a cluster when S > 1), NT
// threads each taking 4-column chunks (a warp instruction covers 128 consecutive columns):
//   x' = x (* xg if XG), zero past FN columns;  s' = alpha * s + beta * x' * rsqrt(mean(x'^2) + 1e-8);
//   h = s' * rsqrt(mean(s'^2) + 1e-5) * g.  Writes s' (fp32), h (bf16) and, if H32, h (fp32).
// Both norms come from one reduction of A = sum x'^2, B = sum (alpha s)^2, C = sum alpha beta s x', D = sum (beta x')^2:
// rx = rsqrt(A / N + 1e-8), sum s'^2 = B + 2 rx C + rx^2 D. With a cluster, each CTA pushes its partial into every
// CTA's shared memory, one cluster barrier, each sums its own copy. PRE: the parameters load before the wait and stay
// in registers (latency-bound small batches); else they load after it and again for the output pass.
template <int NT, int S, int FN, bool XG, bool H32, bool PRE, bool ETRIG = false>
__global__ void __launch_bounds__(NT) boundary_kernel(const float* __restrict__ s, const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ xg, const float* __restrict__ alpha, const float* __restrict__ beta,
    const float* __restrict__ g, float* __restrict__ s_out, __nv_bfloat16* __restrict__ h_out,
    float* __restrict__ h32) {
  constexpr int N = 8192, CPC = N / S, Q = CPC / (4 * NT);
  static_assert(Q >= 1 && CPC % (4 * NT) == 0, "chunking");
  __shared__ float4 red[NT / 32];
  __shared__ float4 part[S];
  const int rank = S > 1 ? blockIdx.x : 0;
  const size_t row = S > 1 ? blockIdx.y : blockIdx.x;
  const int col0 = rank * CPC + threadIdx.x * 4;
  // ETRIG: the successor (the FP32 router, whose pre-wait part reads only its weights) may launch right away
  if constexpr (ETRIG) gdc_launch();
  float4 sv[Q], xv[Q], av[PRE ? Q : 1], bv[PRE ? Q : 1], gv[PRE ? Q : 1], xgv[PRE && XG ? Q : 1];
  // PRE (small row counts): the stream rows and the parameters before the wait; else (one CTA per row, many rows)
  // everything after it: streaming those rows from HBM beside the predecessor GEMM slowed it (H200, 128 rows)
#pragma unroll
  for (int q = 0; q < Q; q++) {
    const int col = col0 + q * 4 * NT;
    if constexpr (PRE) {
      sv[q] = ld4(s + row * N + col);
      av[q] = ld4(alpha + col);
      bv[q] = ld4(beta + col);
      gv[q] = ld4(g + col);
      if constexpr (XG) xgv[q] = col < FN ? ld4(xg + col) : make_float4(0.f, 0.f, 0.f, 0.f);
    }
  }
  gdc_wait();
  if constexpr (!ETRIG) gdc_launch();
#pragma unroll
  for (int q = 0; q < Q; q++) {
    const int col = col0 + q * 4 * NT;
    if constexpr (!PRE) sv[q] = ldn4(s + row * N + col);
    xv[q] = col < FN ? ld4bf(x + row * FN + col) : make_float4(0.f, 0.f, 0.f, 0.f);
  }
  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
  for (int q = 0; q < Q; q++) {
    const int col = col0 + q * 4 * NT;
    float4 a4, b4;
    if constexpr (PRE) {
      a4 = av[q];
      b4 = bv[q];
      if constexpr (XG) xv[q] = mul4(xv[q], xgv[q]);
    } else {
      a4 = ldn4(alpha + col);
      b4 = ldn4(beta + col);
      if constexpr (XG) {
        if (col < FN) xv[q] = mul4(xv[q], ldn4(xg + col));
      }
    }
    const float4 as = mul4(a4, sv[q]), bx = mul4(b4, xv[q]);
    acc.x += xv[q].x * xv[q].x + xv[q].y * xv[q].y + xv[q].z * xv[q].z + xv[q].w * xv[q].w;
    acc.y += as.x * as.x + as.y * as.y + as.z * as.z + as.w * as.w;
    acc.z += as.x * bx.x + as.y * bx.y + as.z * bx.z + as.w * bx.w;
    acc.w += bx.x * bx.x + bx.y * bx.y + bx.z * bx.z + bx.w * bx.w;
  }
  acc.x = warp_sum(acc.x);
  acc.y = warp_sum(acc.y);
  acc.z = warp_sum(acc.z);
  acc.w = warp_sum(acc.w);
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = acc;
  __syncthreads();
  float4 tot;
  if constexpr (S > 1) {
    if (threadIdx.x < S) {
      float4 t = red[0];
#pragma unroll
      for (int w = 1; w < NT / 32; w++) {
        t.x += red[w].x; t.y += red[w].y; t.z += red[w].z; t.w += red[w].w;
      }
      st_cluster_f4(smem_u32(&part[rank]), threadIdx.x, t);
    }
    cluster_sync();
    tot = part[0];
#pragma unroll
    for (int r = 1; r < S; r++) {
      tot.x += part[r].x; tot.y += part[r].y; tot.z += part[r].z; tot.w += part[r].w;
    }
  } else {
    tot = red[0];
#pragma unroll
    for (int w = 1; w < NT / 32; w++) {
      tot.x += red[w].x; tot.y += red[w].y; tot.z += red[w].z; tot.w += red[w].w;
    }
  }
  const float rx = rsqrtf(tot.x / N + 1e-8f);
  const float rs = rsqrtf(fmaxf(tot.y + 2.f * rx * tot.z + rx * rx * tot.w, 0.f) / N + 1e-5f);
#pragma unroll
  for (int q = 0; q < Q; q++) {
    const int col = col0 + q * 4 * NT;
    float4 a4, b4, g4;
    if constexpr (PRE) {
      a4 = av[q]; b4 = bv[q]; g4 = gv[q];
    } else {
      a4 = ldn4(alpha + col); b4 = ldn4(beta + col); g4 = ldn4(g + col);
    }
    float4 o;
    o.x = a4.x * sv[q].x + b4.x * (xv[q].x * rx);
    o.y = a4.y * sv[q].y + b4.y * (xv[q].y * rx);
    o.z = a4.z * sv[q].z + b4.z * (xv[q].z * rx);
    o.w = a4.w * sv[q].w + b4.w * (xv[q].w * rx);
    st4(s_out + row * N + col, o);
    const float4 h = make_float4(o.x * rs * g4.x, o.y * rs * g4.y, o.z * rs * g4.z, o.w * rs * g4.w);
    st4bf(h_out + row * N + col, h);
    if constexpr (H32) st4(h32 + row * N + col, h);
  }
}

// Up to 8 tokens: the post-attention boundary fused with the FP32 router. Grid: clusters of 8 CTAs (rank c owns
// columns [1024 c, 1024 c + 1024)) x 256 / EB expert blocks of EB experts. Every cluster computes the boundary of all
// T rows (one reduction as above, through DSMEM), writes its share of the columns of s' (fp32) and h (bf16), stages
// its FP32 h slice in shared memory and multiplies it with its EB experts' FP32 router weights (in registers, loaded
// before the wait): part[c][t][e] = the sum over the CTA's 1024 columns. Warp w takes experts EB y + EPW w + i.
// SS: the stream rows go to shared memory by cp.async before the wait (fewer registers) instead of registers.
template <int T, int EB, bool SS>
__global__ void __launch_bounds__(256, 1) b1r_kernel(const float* __restrict__ s, const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ alpha, const float* __restrict__ beta, const float* __restrict__ g,
    const float* __restrict__ w, float* __restrict__ s_out, __nv_bfloat16* __restrict__ h_out,
    float* __restrict__ part) {
  constexpr int N = 8192, S = 8, CPC = N / S, NW = 8, EPW = EB / NW, NCL = 256 / EB, WPT = 256 / NCL;
  static_assert(EPW >= 1 && EB % NW == 0, "experts per warp");
  __shared__ float4 hs[T][CPC / 4];
  __shared__ float4 red[NW][T];
  __shared__ float4 pp[S][T];
  __shared__ float2 fin[T];
  const int rank = blockIdx.x, eb = blockIdx.y, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int col = rank * CPC + threadIdx.x * 4;
  // the boundary's inputs first: issued behind the 64 KB of router weights per CTA they would arrive last (they
  // are needed right after the wait, the weights only for the router after the boundary)
  const float4 a4 = ld4(alpha + col), b4 = ld4(beta + col), g4 = ld4(g + col);
  float4 sv[SS ? 1 : T];
  if constexpr (SS) {
#pragma unroll
    for (int t = 0; t < T; t++)
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(smem_u32(&hs[t][threadIdx.x])),
                   "l"(s + (size_t)t * N + col) : "memory");
    asm volatile("cp.async.commit_group;" ::: "memory");
  } else {
#pragma unroll
    for (int t = 0; t < T; t++) sv[t] = ld4(s + (size_t)t * N + col);
  }
  float4 wv[EPW][8];
#pragma unroll
  for (int i = 0; i < EPW; i++)
#pragma unroll
    for (int j = 0; j < 8; j++)
      wv[i][j] = ld4(w + (size_t)(eb * EB + EPW * warp + i) * N + rank * CPC + (lane + 32 * j) * 4);
  gdc_wait();
  gdc_launch();
  uint2 xv[T];
#pragma unroll
  for (int t = 0; t < T; t++) xv[t] = ldu2(x + (size_t)t * N + col);
  if constexpr (SS) asm volatile("cp.async.wait_all;" ::: "memory");  // each thread reads back only its own slots
#pragma unroll
  for (int t = 0; t < T; t++) {
    const float4 st = SS ? hs[t][threadIdx.x] : sv[t];
    const float4 x4 = bf4(xv[t]), as = mul4(a4, st), bx = mul4(b4, x4);
    float4 acc;
    acc.x = x4.x * x4.x + x4.y * x4.y + x4.z * x4.z + x4.w * x4.w;
    acc.y = as.x * as.x + as.y * as.y + as.z * as.z + as.w * as.w;
    acc.z = as.x * bx.x + as.y * bx.y + as.z * bx.z + as.w * bx.w;
    acc.w = bx.x * bx.x + bx.y * bx.y + bx.z * bx.z + bx.w * bx.w;
    acc.x = warp_sum(acc.x);
    acc.y = warp_sum(acc.y);
    acc.z = warp_sum(acc.z);
    acc.w = warp_sum(acc.w);
    if (lane == 0) red[warp][t] = acc;
  }
  __syncthreads();
  if (threadIdx.x < T * S) {
    const int r = threadIdx.x / S, d = threadIdx.x % S;
    float4 tt = red[0][r];
#pragma unroll
    for (int k = 1; k < NW; k++) {
      tt.x += red[k][r].x; tt.y += red[k][r].y; tt.z += red[k][r].z; tt.w += red[k][r].w;
    }
    st_cluster_f4(smem_u32(&pp[rank][r]), d, tt);
  }
  cluster_sync();
  if (threadIdx.x < T) {
    const int r = threadIdx.x;
    float4 tot = pp[0][r];
#pragma unroll
    for (int k = 1; k < S; k++) {
      tot.x += pp[k][r].x; tot.y += pp[k][r].y; tot.z += pp[k][r].z; tot.w += pp[k][r].w;
    }
    const float rx = rsqrtf(tot.x / N + 1e-8f);
    fin[r] = make_float2(rx, rsqrtf(fmaxf(tot.y + 2.f * rx * tot.z + rx * rx * tot.w, 0.f) / N + 1e-5f));
  }
  __syncthreads();
  const bool wr = threadIdx.x / WPT == eb;  // this cluster writes columns [1024 c + 4 WPT y, 1024 c + 4 WPT (y + 1))
#pragma unroll
  for (int t = 0; t < T; t++) {
    const float rx = fin[t].x, rs = fin[t].y;
    const float4 st = SS ? hs[t][threadIdx.x] : sv[t];
    const float4 x4 = bf4(xv[t]);
    float4 o;
    o.x = a4.x * st.x + b4.x * (x4.x * rx);
    o.y = a4.y * st.y + b4.y * (x4.y * rx);
    o.z = a4.z * st.z + b4.z * (x4.z * rx);
    o.w = a4.w * st.w + b4.w * (x4.w * rx);
    const float4 h = make_float4(o.x * rs * g4.x, o.y * rs * g4.y, o.z * rs * g4.z, o.w * rs * g4.w);
    hs[t][threadIdx.x] = h;
    if (wr) {
      st4(s_out + (size_t)t * N + col, o);
      st4bf(h_out + (size_t)t * N + col, h);
    }
  }
  __syncthreads();
  float v[EPW][T];
#pragma unroll
  for (int i = 0; i < EPW; i++)
#pragma unroll
    for (int t = 0; t < T; t++) v[i][t] = 0.f;
#pragma unroll
  for (int j = 0; j < 8; j++)
#pragma unroll
    for (int t = 0; t < T; t++) {
      const float4 hv = hs[t][lane + 32 * j];
#pragma unroll
      for (int i = 0; i < EPW; i++)
        v[i][t] += wv[i][j].x * hv.x + wv[i][j].y * hv.y + wv[i][j].z * hv.z + wv[i][j].w * hv.w;
    }
#pragma unroll
  for (int i = 0; i < EPW; i++)
#pragma unroll
    for (int t = 0; t < T; t++) {
      const float r = warp_sum(v[i][t]);
      if (lane == i * T + t) part[((size_t)rank * T + t) * 256 + eb * EB + EPW * warp + i] = r;
    }
}

// Routing and the pre-expert norm, one CTA (256 threads) per token. Logits are the sum of S router partials
// [S][T][256]. scores = sigmoid(MULT * logits); the top 8 of scores + bias (lowest index on ties); weights = the
// chosen scores over their sum (+1e-15); local ids = (id - local_start) mod 256. pn = rms(p, 1e-5) * pg (bf16).
// MG (256 tokens, the router folded into the pooler GEMM): part = the merged GEMM's FP32 output [T][4608] = [p (4096);
// logits from the router's BF16 hi half (256); from its lo half (256)], written by the immediate predecessor: wait
// first; logits = hi + lo, p rounded to BF16 (RN, as the BF16-output pooler's epilogue rounds it).
// rcnt (the router inside the pooler, which is then this kernel's immediate predecessor): the partials are read before
// the wait after acquiring rcnt[0] == rn (each pooler CTA adds 1 after storing its partials); the last CTA resets both.
template <int S, bool MG = false>
__global__ void __launch_bounds__(256) route_kernel(const float* __restrict__ part, int T,
    const float* __restrict__ bias, const __nv_bfloat16* __restrict__ p, const float* __restrict__ pg,
    const int* __restrict__ ls_ptr, int* __restrict__ ids, int* __restrict__ lids, float* __restrict__ tw,
    __nv_bfloat16* __restrict__ pn, int* msync, int mgrid, int tidx, int bank, int rfi, int etrig, int* rcnt, int rn) {
  __shared__ float sc_s[256], b_s[256], red[8];
  const int t = blockIdx.x, e = threadIdx.x;
  // before the wait (MG: after it): the router's logits (written two launches back, before the pooler that precedes
  // this kernel passed its own wait) and the whole top-8; only the pre-expert norm needs the pooler
  const float be = ldf(bias + e);
  float gv[16];
  ld8(pg + e * 8, gv);
  ld8(pg + 2048 + e * 8, gv + 8);
  const int ls = ldi(ls_ptr);
  float l = 0.f;
  if constexpr (MG) {
    gdc_wait();
    l = ldf(part + (size_t)t * 4608 + 4096 + e) + ldf(part + (size_t)t * 4608 + 4352 + e);
  } else if (rcnt) {
    if (e == 0) {
      int c;
      do {
        asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(c) : "l"(rcnt) : "memory");
      } while (c < rn);
      if (atomicAdd(rcnt + 1, 1) == T - 1) {
        atomicExch(rcnt, 0);
        atomicExch(rcnt + 1, 0);
      }
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < S; i++) {
      float v;
      asm volatile("ld.relaxed.gpu.global.f32 %0, [%1];" : "=f"(v) : "l"(part + ((size_t)i * T + t) * 256 + e) : "memory");
      l += v;
    }
  } else {
#pragma unroll
    for (int i = 0; i < S; i++) l += ldf(part + ((size_t)i * T + t) * 256 + e);
  }
  const float sc = 1.f / (1.f + expf(-(l * 0.1767766952966369f)));
  sc_s[e] = sc;
  b_s[e] = sc + be;
  __syncthreads();
  int mine = 0;
  float ms = 0.f, msum = 0.f;
  if (e < 32) {
    // keys: the score's order-preserving bits with the low 8 replaced by 255 - expert (unique; ties and differences
    // below 2^-15 relative go to the lower index); 8 rounds of a warp max (redux) over 8 keys per lane
    uint32_t key[8];
#pragma unroll
    for (int j = 0; j < 8; j++) {
      const uint32_t u = __float_as_uint(b_s[e * 8 + j]);
      key[j] = (((u & 0x80000000u) ? ~u : (u | 0x80000000u)) & 0xFFFFFF00u) | (255u - (e * 8 + j));
    }
#pragma unroll
    for (int k = 0; k < 8; k++) {
      uint32_t m = key[0];
#pragma unroll
      for (int j = 1; j < 8; j++) m = max(m, key[j]);
      m = __reduce_max_sync(0xffffffffu, m);
#pragma unroll
      for (int j = 0; j < 8; j++)
        if (key[j] == m) key[j] = 0u;
      if (e == k) mine = 255 - (int)(m & 0xFFu);
    }
    ms = e < 8 ? sc_s[mine] : 0.f;
    msum = warp_sum(ms);
  }
  // msync (the MoE's sync buffer): publish the routing before the wait, so the MoE (patches/moe_rflag.py) can route
  // and start its first weights before its own wait: write ids / weights, then add 1 (this token) to the flag in the
  // sync bank of the coming MoE launch (its launch ticket / grid parity; the MoE launches only after our trigger)
  if (msync) {
    if (e < 8) {
      ids[t * 8 + e] = mine;
      lids[t * 8 + e] = (mine - ls) & 255;
      tw[t * 8 + e] = ms / (msum + 1e-15f);
    }
    __syncthreads();
    if (e == 0) {
      unsigned long long tk;
      asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(tk) : "l"(msync + tidx) : "memory");
      const int b = (int)((tk / (unsigned long long)mgrid) & 1ull);
      __threadfence();
      atomicAdd(msync + b * bank + rfi, 1);
    }
    // etrig: the MoE may launch right away (its pre-wait part reads only the published routing, through the flag)
    if (etrig) gdc_launch();
  }
  gdc_wait();
  if (!(msync && etrig)) gdc_launch();
  float pv[16];
  uint4 p0, p1;
  if constexpr (MG) {
    ld8(part + (size_t)t * 4608 + e * 8, pv);
    ld8(part + (size_t)t * 4608 + 2048 + e * 8, pv + 8);
  } else {
    p0 = ldu4(p + (size_t)t * 4096 + e * 8);
    p1 = ldu4(p + (size_t)t * 4096 + 2048 + e * 8);
  }
  if (!msync && e < 8) {
    ids[t * 8 + e] = mine;
    lids[t * 8 + e] = (mine - ls) & 255;
    tw[t * 8 + e] = ms / (msum + 1e-15f);
  }
  if constexpr (MG) {
#pragma unroll
    for (int i = 0; i < 16; i++) pv[i] = __bfloat162float(__float2bfloat16_rn(pv[i]));
  } else {
    unpack8(p0, pv);
    unpack8(p1, pv + 8);
  }
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 16; i++) ss += pv[i] * pv[i];
  const float rp = rsqrtf(block_sum<256>(ss, red) / 4096 + 1e-5f);
#pragma unroll
  for (int i = 0; i < 16; i++) pv[i] *= rp * gv[i];
  *reinterpret_cast<uint4*>(pn + (size_t)t * 4096 + e * 8) = pack8(pv);
  *reinterpret_cast<uint4*>(pn + (size_t)t * 4096 + 2048 + e * 8) = pack8(pv + 8);
}

// FP32 router for up to 8 tokens (FP32 activations and weights, as SGLang runs it there): part[s][t][r] =
// sum over split s (KS = 512 columns) of x[t][k] * w[r][k]. CTA = 16 rows x one split, 16 threads per row with 8
// float4 of the row each; the weights are loaded before the wait.
template <int T>
__global__ void __launch_bounds__(256) router32_kernel(const float* __restrict__ x, const float* __restrict__ w,
    float* __restrict__ part) {
  constexpr int KS = 512, K = 8192;
  __shared__ float4 xs[T][KS / 4];
  const int r = blockIdx.x * 16 + (threadIdx.x >> 4), j = threadIdx.x & 15, s = blockIdx.y;
  float4 wv[8];
#pragma unroll
  for (int i = 0; i < ROUTER_PRE; i++) wv[i] = ld4(w + (size_t)r * K + s * KS + (i * 16 + j) * 4);
  gdc_wait();
  if (!ROUTER_LATE_TRIG) gdc_launch();
#pragma unroll
  for (int i = ROUTER_PRE; i < 8; i++) wv[i] = ld4(w + (size_t)r * K + s * KS + (i * 16 + j) * 4);
  for (int i = threadIdx.x; i < T * KS / 4; i += 256)
    xs[i / (KS / 4)][i % (KS / 4)] = ld4(x + (size_t)(i / (KS / 4)) * K + s * KS + (i % (KS / 4)) * 4);
  __syncthreads();
  float acc[T];
#pragma unroll
  for (int t = 0; t < T; t++) {
    float a = 0.f;
#pragma unroll
    for (int i = 0; i < 8; i++) {
      const float4 xv = xs[t][i * 16 + j];
      a += wv[i].x * xv.x + wv[i].y * xv.y + wv[i].z * xv.z + wv[i].w * xv.w;
    }
    acc[t] = a;
  }
#pragma unroll
  for (int t = 0; t < T; t++)
#pragma unroll
    for (int o = 8; o; o >>= 1) acc[t] += __shfl_xor_sync(0xffffffffu, acc[t], o);
  if (j == 0) {
#pragma unroll
    for (int t = 0; t < T; t++) part[((size_t)s * T + t) * 256 + r] = acc[t];
  }
  if (ROUTER_LATE_TRIG) gdc_launch();
}

// FP32 router, 5..8 tokens: CTA = 16 rows x one 512-column split; 4 row groups of 4 rows x 64 threads, each thread
// 2 float4 of each of its 4 rows (loaded before the wait), so one shared-memory x load feeds 4 rows. The 32
// (row, token) sums of a warp meet by a reduce-scatter (31 shuffles; lane l ends with pair l), the row group's two
// warps through shared memory.
template <int T>
__global__ void __launch_bounds__(256) router32b_kernel(const float* __restrict__ x, const float* __restrict__ w,
    float* __restrict__ part) {
  constexpr int KS = 512, K = 8192;
  __shared__ float4 xs[T][KS / 4];
  __shared__ float red[4][32];
  const int rg = threadIdx.x >> 6, kt = threadIdx.x & 63, lane = threadIdx.x & 31, wig = (threadIdx.x >> 5) & 1;
  const int s = blockIdx.y, r0 = blockIdx.x * 16 + rg * 4;
  float4 wv[4][2];
#pragma unroll
  for (int i = 0; i < 4; i++)
#pragma unroll
    for (int c = 0; c < 2; c++)
      if (i * 2 + c < ROUTER_PRE) wv[i][c] = ld4(w + (size_t)(r0 + i) * K + s * KS + (c * 64 + kt) * 4);
  gdc_wait();
  if (!ROUTER_LATE_TRIG) gdc_launch();
#pragma unroll
  for (int i = 0; i < 4; i++)
#pragma unroll
    for (int c = 0; c < 2; c++)
      if (i * 2 + c >= ROUTER_PRE) wv[i][c] = ld4(w + (size_t)(r0 + i) * K + s * KS + (c * 64 + kt) * 4);
  for (int i = threadIdx.x; i < T * KS / 4; i += 256)
    xs[i / (KS / 4)][i % (KS / 4)] = ld4(x + (size_t)(i / (KS / 4)) * K + s * KS + (i % (KS / 4)) * 4);
  __syncthreads();
  float v[32];
#pragma unroll
  for (int i = 0; i < 32; i++) v[i] = 0.f;
#pragma unroll
  for (int t = 0; t < T; t++) {
#pragma unroll
    for (int c = 0; c < 2; c++) {
      const float4 xv = xs[t][c * 64 + kt];
#pragma unroll
      for (int i = 0; i < 4; i++)
        v[i * 8 + t] += wv[i][c].x * xv.x + wv[i][c].y * xv.y + wv[i][c].z * xv.z + wv[i][c].w * xv.w;
    }
  }
#pragma unroll
  for (int o = 16, n = 16; o; o >>= 1, n >>= 1) {
    const bool up = lane & o;
#pragma unroll
    for (int i = 0; i < 16; i++) {
      if (i < n) {
        const float send = up ? v[i] : v[i + n];
        const float keep = up ? v[i + n] : v[i];
        v[i] = keep + __shfl_xor_sync(0xffffffffu, send, o);
      }
    }
  }
  if (wig == 1) red[rg][lane] = v[0];
  __syncthreads();
  if (wig == 0) {
    const int t = lane & 7, rr = lane >> 3;
    if (t < T) part[((size_t)s * T + t) * 256 + r0 + rr] = v[0] + red[rg][lane];
  }
  if (ROUTER_LATE_TRIG) gdc_launch();
}

static bool g_carve = false;  // set by boundary() for the post-attention boundary (mode bit 16)

template <typename... Args, typename... Act>
static void launch_cl(void (*kern)(Args...), dim3 grid, dim3 block, int cluster, Act... args) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid;
  cfg.blockDim = block;
  cfg.dynamicSmemBytes = 0;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[3];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  attr[1].id = cudaLaunchAttributeClusterDimension;
  attr[1].val.clusterDim.x = cluster;
  attr[1].val.clusterDim.y = 1;
  attr[1].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = cluster > 1 ? 2 : 1;
  // the post-attention boundary with the max shared-memory carveout: the pooler's CTAs (119-199 KB of smem), launched
  // early as its dependent, then start beside its CTAs and issue their pre-wait weight stages during it (a launch
  // attribute, captured with this launch only: a function attribute would stick to later launches at other token counts)
  if (g_carve) {
    attr[cfg.numAttrs].id = cudaLaunchAttributePreferredSharedMemoryCarveout;
    attr[cfg.numAttrs++].val.sharedMemCarveout = 100;
  }
  cudaLaunchKernelEx(&cfg, kern, ((Args)args)...);
}

static bool g_nopdl = false;  // dev switch: plain launches

template <typename... Args, typename... Act>
static void launch(void (*kern)(Args...), dim3 grid, dim3 block, Act... args) {
  if (g_nopdl) {
    kern<<<grid, block, 0, at::cuda::getCurrentCUDAStream()>>>(((Args)args)...);
    return;
  }
  launch_cl(kern, grid, block, 1, args...);
}

}  // namespace lyr27

using namespace lyr27;

#define BPTR(t) reinterpret_cast<const __nv_bfloat16*>((t).data_ptr())
#define BPTRW(t) reinterpret_cast<__nv_bfloat16*>((t).data_ptr())

// mode bits: 1 = post-FFN form (x scaled by xg, FN may be 1024), 2 = also write h as fp32; config: small row counts
// use clusters of 8 CTAs per row (128 threads, parameters before the wait), large ones one CTA per row (BIGNT threads)
template <int BIGNT>
static void boundary_big(bool post, int fn, dim3 grid, const float* sp, const __nv_bfloat16* xp, const float* xgp,
                         const float* ap, const float* bp, const float* gp, float* sop, __nv_bfloat16* hp) {
  if (!post) launch(boundary_kernel<BIGNT, 1, 8192, false, false, false>, grid, dim3(BIGNT), sp, xp, xgp, ap, bp, gp, sop, hp, sop);
  else if (fn == 1024) launch(boundary_kernel<BIGNT, 1, 1024, true, false, false>, grid, dim3(BIGNT), sp, xp, xgp, ap, bp, gp, sop, hp, sop);
  else launch(boundary_kernel<BIGNT, 1, 8192, true, false, false>, grid, dim3(BIGNT), sp, xp, xgp, ap, bp, gp, sop, hp, sop);
}

void boundary(torch::Tensor s, torch::Tensor x, torch::Tensor xg, torch::Tensor alpha, torch::Tensor beta,
              torch::Tensor g, torch::Tensor s_out, torch::Tensor h_out, torch::Tensor h32, int64_t rows,
              int64_t fn, int64_t mode) {
  g_nopdl = mode & 16;
  g_carve = mode & (1 << 16);
  const bool post = mode & 1, w32 = mode & 2;
  const float* sp = s.data_ptr<float>();
  const __nv_bfloat16* xp = BPTR(x);
  const float *xgp = xg.data_ptr<float>(), *ap = alpha.data_ptr<float>(), *bp = beta.data_ptr<float>(),
              *gp = g.data_ptr<float>();
  float *sop = s_out.data_ptr<float>(), *h32p = h32.data_ptr<float>();
  __nv_bfloat16* hp = BPTRW(h_out);
  const int cl_max = (int)((mode >> 8) & 0xff);  // clusters up to this many rows
  if (rows <= cl_max && !(mode & 8)) {
    dim3 grid(8, rows), block(128);
    if (!post) {
      if (w32 && (mode & 64)) launch_cl(boundary_kernel<128, 8, 8192, false, true, true, true>, grid, block, 8, sp, xp, xgp, ap, bp, gp, sop, hp, h32p);
      else if (w32) launch_cl(boundary_kernel<128, 8, 8192, false, true, true>, grid, block, 8, sp, xp, xgp, ap, bp, gp, sop, hp, h32p);
      else launch_cl(boundary_kernel<128, 8, 8192, false, false, true>, grid, block, 8, sp, xp, xgp, ap, bp, gp, sop, hp, h32p);
    } else if (fn == 1024) {
      launch_cl(boundary_kernel<128, 8, 1024, true, false, true>, grid, block, 8, sp, xp, xgp, ap, bp, gp, sop, hp, h32p);
    } else {
      launch_cl(boundary_kernel<128, 8, 8192, true, false, true>, grid, block, 8, sp, xp, xgp, ap, bp, gp, sop, hp, h32p);
    }
    g_carve = false;
    return;
  }
  if (mode & 128) {  // parameters before the wait and kept in registers (512 threads, 4 chunks each)
    if (!post) launch(boundary_kernel<512, 1, 8192, false, false, true>, dim3(rows), dim3(512), sp, xp, xgp, ap, bp, gp, sop, hp, sop);
    else if (fn == 1024) launch(boundary_kernel<512, 1, 1024, true, false, true>, dim3(rows), dim3(512), sp, xp, xgp, ap, bp, gp, sop, hp, sop);
    else launch(boundary_kernel<512, 1, 8192, true, false, true>, dim3(rows), dim3(512), sp, xp, xgp, ap, bp, gp, sop, hp, sop);
    g_carve = false;
    return;
  }
  if (mode & 32) boundary_big<512>(post, (int)fn, dim3(rows), sp, xp, xgp, ap, bp, gp, sop, hp);
  else boundary_big<256>(post, (int)fn, dim3(rows), sp, xp, xgp, ap, bp, gp, sop, hp);
  g_carve = false;
}

void route(torch::Tensor part, int64_t splits, int64_t rows, torch::Tensor bias, torch::Tensor p, torch::Tensor pg,
           torch::Tensor ls, torch::Tensor ids, torch::Tensor lids, torch::Tensor tw, torch::Tensor pn, torch::Tensor msync,
           int64_t mgrid, int64_t tidx, int64_t bank, int64_t rfi, int64_t etrig, torch::Tensor rcnt, int64_t rn) {
  int* ms = msync.numel() ? msync.data_ptr<int>() : nullptr;
#define RARGS part.data_ptr<float>(), (int)rows, bias.data_ptr<float>(), BPTR(p), pg.data_ptr<float>(), \
              ls.data_ptr<int>(), ids.data_ptr<int>(), lids.data_ptr<int>(), tw.data_ptr<float>(), BPTRW(pn), ms, \
              (int)mgrid, (int)tidx, (int)bank, (int)rfi, (int)etrig, rcnt.numel() ? rcnt.data_ptr<int>() : nullptr, (int)rn
  if (splits == 16) launch(route_kernel<16>, dim3(rows), dim3(256), RARGS);
  else if (splits == 8) launch(route_kernel<8>, dim3(rows), dim3(256), RARGS);
  else if (splits == -1) launch(route_kernel<1, true>, dim3(rows), dim3(256), RARGS);
  else launch(route_kernel<1>, dim3(rows), dim3(256), RARGS);
#undef RARGS
}

// one token (measured on H200: the fused kernel loses from 2 tokens on, its boundary work is repeated per expert block)
void b1r(torch::Tensor s, torch::Tensor x, torch::Tensor alpha, torch::Tensor beta, torch::Tensor g, torch::Tensor w,
         torch::Tensor s_out, torch::Tensor h_out, torch::Tensor part) {
  launch_cl(b1r_kernel<1, 16, true>, dim3(8, 16), dim3(256), 8, s.data_ptr<float>(), BPTR(x), alpha.data_ptr<float>(),
            beta.data_ptr<float>(), g.data_ptr<float>(), w.data_ptr<float>(), s_out.data_ptr<float>(), BPTRW(h_out),
            part.data_ptr<float>());
}

void router32(torch::Tensor x, torch::Tensor w, torch::Tensor part, int64_t rows) {
  dim3 grid(16, 16), block(256);
#define R32(T) case T: launch(router32_kernel<T>, grid, block, x.data_ptr<float>(), w.data_ptr<float>(), part.data_ptr<float>()); break;
#define R32B(T) case T: launch(router32b_kernel<T>, grid, block, x.data_ptr<float>(), w.data_ptr<float>(), part.data_ptr<float>()); break;
  switch (rows) { R32(1) R32(2) R32(3) R32(4) R32B(5) R32B(6) R32B(7) R32B(8) default: break; }
#undef R32
#undef R32B
}
"""

_LYR_CPP = """
void boundary(torch::Tensor s, torch::Tensor x, torch::Tensor xg, torch::Tensor alpha, torch::Tensor beta,
              torch::Tensor g, torch::Tensor s_out, torch::Tensor h_out, torch::Tensor h32, int64_t rows,
              int64_t fn, int64_t mode);
void route(torch::Tensor part, int64_t splits, int64_t rows, torch::Tensor bias, torch::Tensor p, torch::Tensor pg,
           torch::Tensor ls, torch::Tensor ids, torch::Tensor lids, torch::Tensor tw, torch::Tensor pn, torch::Tensor msync,
           int64_t mgrid, int64_t tidx, int64_t bank, int64_t rfi, int64_t etrig, torch::Tensor rcnt, int64_t rn);
void router32(torch::Tensor x, torch::Tensor w, torch::Tensor part, int64_t rows);
void b1r(torch::Tensor s, torch::Tensor x, torch::Tensor alpha, torch::Tensor beta, torch::Tensor g, torch::Tensor w,
         torch::Tensor s_out, torch::Tensor h_out, torch::Tensor part);
"""

_lyr_glue = None


def _lyr_build_glue():
    global _lyr_glue
    if _lyr_glue is None:
        from torch.utils.cpp_extension import load_inline
        _lyr_glue = load_inline(name="lyr_glue_v27", cpp_sources=_LYR_CPP, cuda_sources=_LYR_CU,
                                functions=["boundary", "route", "router32", "b1r"],
                                extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"])
    return _lyr_glue


# Every extension module compiles concurrently, starting at import (each is one nvcc process); prepare() waits for
# them. A module that fails here is retried (and, where optional, skipped) by the sections' own prepare steps.
def _lyr_start_builds():
    import concurrent.futures
    # this module's glue, the experts' module and every projection builder (each one nvcc process)
    fns = [_lyr_build_glue, _load] + [v for k, v in list(globals().items()) if k.startswith("_build") and callable(v)]
    pool = concurrent.futures.ThreadPoolExecutor(len(fns))
    return [pool.submit(f) for f in fns]


_lyr_builds = _lyr_start_builds()


def prepare(weights):
    dev = weights["qkv_gate"].device
    for fut in _lyr_builds:
        try:
            fut.result()
        except Exception:
            pass
    proj = _P_prepare({k: weights[k] for k in ("qkv_gate", "o", "pooler", "unpooler", "router")})
    moe = _M_prepare({"w13": weights["w13"], "w13_sf": weights["w13_sf"], "w13_gs": weights["w13_gs"],
                      "w2": weights["w2"], "w2_sf": weights["w2_sf"], "w2_gs": weights["w2_gs"],
                      "post_norm_w": weights["post_expert_norm"]})
    a1, b1 = _lyr_residual(weights["attn_residual_gate"])
    a2, b2 = _lyr_residual(weights["ffn_residual_gate"])
    g = {
        "alpha1": a1, "beta1": b1, "alpha2": a2, "beta2": b2,
        "pre_ffn": (1.0 + weights["pre_ffn_norm"].float()).contiguous(),
        "pre_expert": (1.0 + weights["pre_expert_norm"].float()).contiguous(),
        "post_ffn": (1.0 + weights["post_ffn_norm"].float()).contiguous(),
        "next_attn": (1.0 + weights["next_pre_attn_norm"].float()).contiguous(),
        "bias": weights["router_bias"].float().contiguous(),
        "router32": weights["router"].float().contiguous(),
        "i_none": torch.empty(0, dtype=torch.int32, device=dev), "rflag": _lyr_rflag_layout(),
        "merge": _lyr_merge_plan(weights, proj),
        "rcnt": torch.zeros(2, dtype=torch.int32, device=dev),
    }
    g["rip"] = _lyr_rip_plan(proj, g)
    torch.cuda.synchronize(dev)
    return {"proj": proj, "moe": moe, "g": g}


def _lyr_merge_plan(weights, ps):
    """(cuBLASLt plan id, W46 = [pooler; bf16(R); bf16(R - bf16(R))] [4608, 8192] BF16) for MERGE_T tokens, or None."""
    lt = globals().get("_lt")
    if not MERGE_PLANS or lt is None or "lt_ws" not in ps:
        print("merged pooler + router: no cuBLASLt module; T=%d keeps r3 + pooler" % MERGE_T)
        return None
    r = weights["router"].float()
    hi = r.to(torch.bfloat16)
    w = torch.cat([weights["pooler"], hi, (r - hi.float()).to(torch.bfloat16)], 0).contiguous()
    x = torch.randn((MERGE_T, HIDDEN), device=w.device).to(torch.bfloat16)
    ref = x.double() @ w.double().t()
    for tile, cl, cu in MERGE_PLANS:
        try:
            pid = lt.ltmake(MERGE_T, w.shape[0], HIDDEN, tile, 64 << 20, ps["lt_ws"].numel(), 1, cl, cu)
            if pid < 0:
                continue
            o = torch.full((MERGE_T, w.shape[0]), float("nan"), device=w.device)
            lt.ltrun(pid, w, x, o, ps["lt_ws"])
            if bool(((o.double() - ref).norm() <= 1e-4 * ref.norm()).item()):
                print("merged pooler + router: plan (tile %d, cluster %d, custom %d)" % (tile, cl, cu))
                return pid, w
        except Exception as e:
            print("merged pooler + router plan failed:", repr(e)[:200])
    # visible fallback: a proj refresh that changes ltmake / ltrun would otherwise drop the merged path silently
    print("merged pooler + router: no plan of", MERGE_PLANS, "built; T=%d keeps r3 + pooler" % MERGE_T)
    return None


def _lyr_rip_plan(ps, g):
    """(cmms module, packed pooler) for the router inside the pooler at 5..8 tokens, or None (router32b + the pooler):
    the pooler's 8-token path must be cmms config (8, 32, 4, 6, 8, 0) with the RTR entry; trials at 5 and 8 tokens
    against router32b (partials bit for bit) and the plain cmms (pooler output bit for bit)."""
    e = ps.get("c12", {}).get(("pooler", 8))
    if not ROUTER_IN_POOLER or e is None or e[0] != ("cm", (8, 32, 4, 6, 8, 0)) or not hasattr(e[2], "cmrr") \
            or ps.get("cdl", {}).get(("pooler", 8)) or ps.get("cfsk", {}).get(("pooler", 8)):
        print("router inside the pooler: not available; 5..8 tokens keep router32b")
        return None
    try:
        ok, gen = True, torch.Generator(device=g["rcnt"].device).manual_seed(58)
        for m in (5, 8):
            h32 = torch.randn((m, HIDDEN), device=g["rcnt"].device, generator=gen)
            h, part, ref = h32.bfloat16(), torch.empty((16, m, 256), device=h32.device), torch.empty((16, m, 256), device=h32.device)
            p = torch.empty((m, D_EXPERT), dtype=torch.bfloat16, device=h32.device)
            e[2].cmrr(e[1]["cw"], h, p, e[1]["scl"], m, D_EXPERT, HIDDEN, h32, g["router32"], part, g["rcnt"])
            _lyr_glue.router32(h32, g["router32"], ref, m)
            ok = ok and bool(torch.equal(part, ref) and torch.equal(p, _lyr_proj({"proj": ps}, "pooler", h, D_EXPERT, HIDDEN))
                             and g["rcnt"][0].item() == 128 * RIP_PUB)
            g["rcnt"].zero_()
    except Exception as ex:
        print("router inside the pooler: trial failed:", repr(ex)[:200])
        ok = False
    g["rcnt"].zero_()
    if not ok:
        print("router inside the pooler: trial mismatch; 5..8 tokens keep router32b")
    return e if ok else None


def _lyr_rflag_layout():
    """(ticket int index, bank ints, flag index) of the MoE's sync buffer when the MoE was built with the published-
    routing flag (patches/moe_rflag.py), else None; parsed from its source so a layout change cannot go unnoticed."""
    import re
    src = globals().get("_SRC", "")
    if "SYNC_RFLAG" not in src or "rflag" not in _M__forward.__code__.co_varnames:
        return None
    v = {k: int(re.search(r"constexpr int %s = (\d+);" % k, src).group(1)) for k in ("SYNC_TICKET", "SYNC_BANK", "SYNC_RFLAG")}
    return (v["SYNC_TICKET"], v["SYNC_BANK"], v["SYNC_RFLAG"])


def _lyr_proj(state, layer, x, n, k):
    return _P_kernel_fn({"x": x, "config": {"layer": layer, "m": x.shape[0], "n": n, "k": k}}, state["proj"])


def kernel_fn(data, state):
    cfg = data["config"]
    batch, length, tokens = cfg["batch"], cfg["q_len"], cfg["tokens"]
    g = state["g"]
    glue = _lyr_glue
    dev = data["stream"].device
    small = tokens <= 8  # SGLang's FP32 router and sliced unpooler range
    rip = g["rip"] if 5 <= tokens <= 8 else None  # the router inside the pooler kernel
    # attention: q, k, v, gate projection; the attention kernels norm, RoPE and store the new keys/values
    qkv = _lyr_proj(state, "qkv_gate", data["attn_input"], 2304, HIDDEN)
    ps = state["proj"]
    attn = _A_kernel_fn({**data, "qkv": qkv.view(batch, length, 2304)}).view(tokens, 1024)
    a = _lyr_proj(state, "o", attn, HIDDEN, 1024)  # all-reduce: identity
    # post-attention boundary (and up to 8 tokens the FP32 router input)
    stream1 = torch.empty((tokens, HIDDEN), dtype=torch.float32, device=dev)
    h = torch.empty((tokens, HIDDEN), dtype=torch.bfloat16, device=dev)
    if tokens == 1 and B1_ROUTER_FUSED:
        # the boundary and the FP32 router in one kernel: 8 partials of the logits
        splits = 8
        logits = torch.empty((splits, tokens, 256), dtype=torch.float32, device=dev)
        glue.b1r(data["stream"], a, g["alpha1"], g["beta1"], g["pre_ffn"], g["router32"], stream1, h, logits)
    else:
        h32 = torch.empty((tokens, HIDDEN), dtype=torch.float32, device=dev) if small else stream1
        glue.boundary(data["stream"], a, g["alpha1"], g["alpha1"], g["beta1"], g["pre_ffn"], stream1, h, h32, tokens,
                      HIDDEN, (2 | 64 * B1_EARLY_TRIGGER if small else 0) | BOUNDARY_MODE | (CLUSTER_MAX_ROWS << 8)
                      | (int(BOUNDARY_CARVE == 1 or (BOUNDARY_CARVE == 2 and rip is not None)) << 16))
        if small:
            splits = 16
            logits = torch.empty((splits, tokens, 256), dtype=torch.float32, device=dev)
            if rip is None:
                glue.router32(h32, g["router32"], logits, tokens)
        elif tokens == MERGE_T and g["merge"] is not None:
            # the router folded into the pooler GEMM: logits = p's FP32 output columns 4096-4607 (route adds hi + lo)
            splits = -1
            logits = torch.empty((tokens, D_EXPERT + 512), dtype=torch.float32, device=dev)
            _lt.ltrun(g["merge"][0], g["merge"][1], h, logits, ps["lt_ws"])
        else:
            splits = 1
            logits = _lyr_proj(state, "router", h, 256, HIDDEN)
    if rip is not None:
        p = torch.empty((tokens, D_EXPERT), dtype=torch.bfloat16, device=dev)
        rip[2].cmrr(rip[1]["cw"], h, p, rip[1]["scl"], tokens, D_EXPERT, HIDDEN, h32, g["router32"], logits, g["rcnt"])
    else:
        p = logits if splits == -1 else _lyr_proj(state, "pooler", h, D_EXPERT, HIDDEN)
    ids = torch.empty((tokens, 8), dtype=torch.int32, device=dev)
    lids = torch.empty((tokens, 8), dtype=torch.int32, device=dev)
    tw = torch.empty((tokens, 8), dtype=torch.float32, device=dev)
    pn = torch.empty((tokens, D_EXPERT), dtype=torch.bfloat16, device=dev)
    rf = g["rflag"] is not None and tokens <= MMAX  # one MoE launch per route call (the flag protocol needs it)
    glue.route(logits, splits, tokens, g["bias"], p, g["pre_expert"], data["local_start"], ids, lids, tw, pn,
               state["moe"]["sync"] if rf else g["i_none"], state["moe"]["nsm"], *(g["rflag"] or (0, 0, 0)),
               int(ROUTE_EARLY_TRIG if rip is None else RIP_ROUTE_TRIG), g["rcnt"] if rip is not None else g["i_none"],
               D_EXPERT // 32 * RIP_PUB)
    fn = UNPOOL_SLICE if small else HIDDEN
    y = torch.empty((tokens, D_EXPERT), dtype=torch.bfloat16, device=dev)
    _M__forward(pn, lids, tw, state["moe"], 0, y, *((int(rf),) if g["rflag"] else ()))  # all-reduce: identity
    f = _lyr_proj(state, "unpooler", y, fn, D_EXPERT)  # up to 8 tokens: this GPU's slice; all-gather: identity
    stream2 = torch.empty((tokens, HIDDEN), dtype=torch.float32, device=dev)
    hidden = torch.empty((tokens, HIDDEN), dtype=torch.bfloat16, device=dev)
    glue.boundary(stream1, f, g["post_ffn"], g["alpha2"], g["beta2"], g["next_attn"], stream2, hidden, stream2,
                  tokens, fn, 1 | BOUNDARY_MODE | (CLUSTER_MAX_ROWS << 8))
    return hidden, stream2, ids
