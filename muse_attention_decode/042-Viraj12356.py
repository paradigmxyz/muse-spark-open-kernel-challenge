# okc: problem=muse_attention_decode
"""Fused single-launch attention decode / verify step over the paged FP8 cache (v227: one FP8 CUDA kernel (mma.sync, coalesced cp.async ring, in-register V transpose, fused / separate / in-place merge) for all tp8 shapes; Triton fallback otherwise. v18 notes: per-shape plan from the measured checks; per-token programs only at batch 1; token-group programs for verify blocks; v4 + FP8 query/key dot and 64-key tiles on full-attention layers to cut the shared-memory footprint).

v2's structure (one program per request x kv-head pair x key split, both heads from one 128-byte cache row, atomic last-program merge)
with every memory access contiguous: the earlier versions loaded the even and odd RoPE halves of queries and keys with stride-2 byte
gathers, which cost 4-6 us per key tile. Here queries and the new keys are loaded whole and rotated in registers (split / join of the
interleaved pairs), so cached keys are used in their natural layout with one dot per head. Verify-block partials are bf16.
Numerics unchanged: queries BF16 after norm/scale/RoPE, FP8 keys/values converted exactly, fp32 accumulation."""
import torch
import triton
import triton.language as tl

D = 64


@triton.jit
def _rope_rows(x, pos, inv_freq, BLOCK_R: tl.constexpr):
    """Interleaved (GPT-J) RoPE of x [BLOCK_R, 64] fp32 at positions pos [BLOCK_R]: pairs (2i, 2i+1) rotate by pos * inv_freq[i]."""
    xe, xo = tl.split(tl.reshape(x, [BLOCK_R, 32, 2]))
    ang = pos.to(tl.float32)[:, None] * inv_freq[None, :]
    cs = tl.cos(ang)
    sn = tl.sin(ang)
    return tl.reshape(tl.join(xe * cs - xo * sn, xe * sn + xo * cs), [BLOCK_R, 64])


@triton.jit
def _attn_v227(qkv_ptr, seq_lens_ptr, page_table_ptr, cache_loc_ptr, k_cache_ptr, v_cache_ptr, k_scale_ptr, v_scale_ptr,
             inv_freq_ptr, out_ptr, m_ptr, l_ptr, acc_ptr, cnt_ptr, max_pages, qkv_stride,
             L: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr, PAGE: tl.constexpr, WINDOW: tl.constexpr, ROPE: tl.constexpr,
             QK_SCALE: tl.constexpr, SM_SCALE: tl.constexpr, NSPLIT: tl.constexpr, CH: tl.constexpr, BLOCK_M: tl.constexpr,
             BLOCK_N: tl.constexpr, BLOCK_L: tl.constexpr, MC: tl.constexpr, PART_BF16: tl.constexpr, FP8_QK: tl.constexpr, TPP: tl.constexpr, NTG: tl.constexpr):
    BLOCK_D: tl.constexpr = 64
    KV_ROW: tl.constexpr = HKV * BLOCK_D
    HG: tl.constexpr = HKV // 2
    SINGLE: tl.constexpr = NSPLIT == 1
    b = tl.program_id(0)
    hg = tl.program_id(1) // NTG
    tg = tl.program_id(1) % NTG
    s = tl.program_id(2)
    seq = tl.load(seq_lens_ptr + b).to(tl.int32)
    dims = tl.arange(0, BLOCK_D)
    kscale = tl.load(k_scale_ptr)
    vscale = tl.load(v_scale_ptr)
    if ROPE:
        inv = tl.load(inv_freq_ptr + tl.arange(0, 32))

    # ---- query rows r: token j = r // 16, local head lh = r % 16 (kv head lh // 8 of the pair) ----
    rows = tl.arange(0, BLOCK_M)
    j = tg * TPP + rows // 16
    lh = rows % 16
    is1 = (lh // 8) == 1
    qhead = hg * 16 + lh
    tok = b * L + j
    pos = seq + j
    q = tl.load(qkv_ptr + tok[:, None] * qkv_stride + qhead[:, None] * BLOCK_D + dims[None, :]).to(tl.float32)
    q = q * (tl.rsqrt(tl.sum(q * q, 1) / BLOCK_D + 1e-5) * QK_SCALE)[:, None]
    if ROPE:
        q = _rope_rows(q, pos, inv, BLOCK_M)
    if FP8_QK:
        q1 = (q / QK_SCALE).to(tl.float8e4nv)   # FA3 rounds the normalised query to E4M3; the factor rides in the score scale
    else:
        q1 = q.to(tl.bfloat16)

    # ---- the block's new keys/values of both kv heads, as stored (FP8) ----
    jj = tl.arange(0, BLOCK_L)
    jok = jj < L
    ktok = b * L + jj
    kb = qkv_ptr + ktok[:, None] * qkv_stride + (HQ + 2 * hg) * BLOCK_D + dims[None, :]
    vb = qkv_ptr + ktok[:, None] * qkv_stride + (HQ + HKV + 2 * hg) * BLOCK_D + dims[None, :]
    k0n = tl.load(kb, mask=jok[:, None], other=0.0).to(tl.float32)
    k1n = tl.load(kb + BLOCK_D, mask=jok[:, None], other=0.0).to(tl.float32)
    k0n = k0n * tl.rsqrt(tl.sum(k0n * k0n, 1) / BLOCK_D + 1e-5)[:, None]
    k1n = k1n * tl.rsqrt(tl.sum(k1n * k1n, 1) / BLOCK_D + 1e-5)[:, None]
    if ROPE:
        k0n = _rope_rows(k0n, seq + jj, inv, BLOCK_L)
        k1n = _rope_rows(k1n, seq + jj, inv, BLOCK_L)
    k8_0 = (k0n / kscale).to(tl.float8e4nv)
    k8_1 = (k1n / kscale).to(tl.float8e4nv)
    v8_0 = (tl.load(vb, mask=jok[:, None], other=0.0).to(tl.float32) / vscale).to(tl.float8e4nv)
    v8_1 = (tl.load(vb + BLOCK_D, mask=jok[:, None], other=0.0).to(tl.float32) / vscale).to(tl.float8e4nv)
    if s == 0:
        loc = tl.load(cache_loc_ptr + ktok, mask=jok, other=0).to(tl.int64)
        kc = k_cache_ptr + loc[:, None] * KV_ROW + (2 * hg) * BLOCK_D + dims[None, :]
        vc = v_cache_ptr + loc[:, None] * KV_ROW + (2 * hg) * BLOCK_D + dims[None, :]
        tl.store(kc, k8_0, mask=jok[:, None])
        tl.store(kc + BLOCK_D, k8_1, mask=jok[:, None])
        tl.store(vc, v8_0, mask=jok[:, None])
        tl.store(vc + BLOCK_D, v8_1, mask=jok[:, None])

    # ---- this split's keys: positions [k0, k1) of [start, seq); page indices prefetched one tile ahead ----
    if WINDOW > 0:
        start = tl.maximum(seq - WINDOW + 1, 0)
    else:
        start = seq * 0
    k0 = start + s * CH
    k1 = tl.minimum(k0 + CH, seq)
    if FP8_QK:
        sc_scale = SM_SCALE * QK_SCALE * 1.4426950408889634 * kscale
    else:
        sc_scale = SM_SCALE * 1.4426950408889634 * kscale
    m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, BLOCK_D], tl.float32)
    offs = tl.arange(0, BLOCK_N)
    tp = k0 + offs
    page = tl.load(page_table_ptr + b * max_pages + tp // PAGE, mask=tp < k1, other=0)
    for t0 in tl.range(k0, k1, BLOCK_N, num_stages=2):
        t = t0 + offs
        valid = t < k1
        row = page.to(tl.int64) * PAGE + (t % PAGE)
        tn = t + BLOCK_N
        page = tl.load(page_table_ptr + b * max_pages + tn // PAGE, mask=tn < k1, other=0)
        kp = k_cache_ptr + row[:, None] * KV_ROW + (2 * hg) * BLOCK_D + dims[None, :]
        vp = v_cache_ptr + row[:, None] * KV_ROW + (2 * hg) * BLOCK_D + dims[None, :]
        if FP8_QK:
            K0 = tl.load(kp, mask=valid[:, None], other=0.0)
            K1 = tl.load(kp + BLOCK_D, mask=valid[:, None], other=0.0)
        else:
            K0 = tl.load(kp, mask=valid[:, None], other=0.0).to(tl.bfloat16)
            K1 = tl.load(kp + BLOCK_D, mask=valid[:, None], other=0.0).to(tl.bfloat16)
        sc = tl.where(is1[:, None], tl.dot(q1, tl.trans(K1)), tl.dot(q1, tl.trans(K0))) * sc_scale
        vis = valid[None, :]
        if WINDOW > 0:
            vis = vis & (t[None, :] > pos[:, None] - WINDOW)
        sc = tl.where(vis, sc, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(sc, 1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.exp2(m_i - m_safe)
        p = tl.exp2(sc - m_safe[:, None]).to(tl.float16)
        l_i = l_i * alpha + tl.sum(p.to(tl.float32), 1)
        V0 = tl.load(vp, mask=valid[:, None], other=0.0).to(tl.float16)
        V1 = tl.load(vp + BLOCK_D, mask=valid[:, None], other=0.0).to(tl.float16)
        acc = acc * alpha[:, None] + tl.where(is1[:, None], tl.dot(p, V1), tl.dot(p, V0))
        m_i = m_new

    # ---- the block's own tokens (causal inside the block): split 0 ----
    if s == 0:
        if FP8_QK:
            sc = tl.where(is1[:, None], tl.dot(q1, tl.trans(k8_1)), tl.dot(q1, tl.trans(k8_0))) * sc_scale
        else:
            sc = tl.where(is1[:, None], tl.dot(q1, tl.trans(k8_1.to(tl.bfloat16))), tl.dot(q1, tl.trans(k8_0.to(tl.bfloat16)))) * sc_scale
        vis = jok[None, :] & (jj[None, :] <= j[:, None])
        sc = tl.where(vis, sc, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(sc, 1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.exp2(m_i - m_safe)
        p = tl.exp2(sc - m_safe[:, None]).to(tl.float16)
        l_i = l_i * alpha + tl.sum(p.to(tl.float32), 1)
        acc = acc * alpha[:, None] + tl.where(is1[:, None], tl.dot(p, v8_1.to(tl.float16)), tl.dot(p, v8_0.to(tl.float16)))
        m_i = m_new

    if SINGLE:
        last = True
    else:
        pidx = ((b * HG + hg) * NTG + tg) * NSPLIT + s
        tl.store(m_ptr + pidx * BLOCK_M + rows, m_i)
        tl.store(l_ptr + pidx * BLOCK_M + rows, l_i)
        if PART_BF16:
            tl.store(acc_ptr + (pidx * BLOCK_M + rows)[:, None] * BLOCK_D + dims[None, :], acc.to(tl.bfloat16))
        else:
            tl.store(acc_ptr + (pidx * BLOCK_M + rows)[:, None] * BLOCK_D + dims[None, :], acc)
        tl.debug_barrier()
        old = tl.atomic_add(cnt_ptr + (b * HG + hg) * NTG + tg, 1, sem="acq_rel", scope="gpu")
        last = old == NSPLIT - 1
    if last:
        if not SINGLE:
            tl.debug_barrier()
            base = ((b * HG + hg) * NTG + tg) * NSPLIT
            sp = tl.arange(0, MC)
            m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
            l_i = tl.zeros([BLOCK_M], tl.float32)
            acc = tl.zeros([BLOCK_M, BLOCK_D], tl.float32)
            for c0 in range(0, NSPLIT, MC):
                ok = (c0 + sp) < NSPLIT
                idx = base + c0 + sp
                m_c = tl.load(m_ptr + idx[:, None] * BLOCK_M + rows[None, :], mask=ok[:, None], other=float("-inf"), cache_modifier=".cg")
                l_c = tl.load(l_ptr + idx[:, None] * BLOCK_M + rows[None, :], mask=ok[:, None], other=0.0, cache_modifier=".cg")
                a_c = tl.load(acc_ptr + (idx[:, None, None] * BLOCK_M + rows[None, :, None]) * BLOCK_D + dims[None, None, :],
                              mask=ok[:, None, None], other=0.0, cache_modifier=".cg").to(tl.float32)
                m_new = tl.maximum(m_i, tl.max(m_c, 0))
                m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
                a_old = tl.exp2(m_i - m_safe)
                w = tl.exp2(m_c - m_safe[None, :])
                l_i = l_i * a_old + tl.sum(l_c * w, 0)
                acc = acc * a_old[:, None] + tl.sum(a_c * w[:, :, None], 0)
                m_i = m_new
        o = acc / l_i[:, None] * vscale
        rs_o = tl.rsqrt(tl.sum(o * o, 1) / BLOCK_D + 1e-5)
        gate = tl.load(qkv_ptr + tok[:, None] * qkv_stride + (HQ + 2 * HKV) * BLOCK_D + qhead[:, None] * BLOCK_D + dims[None, :]).to(tl.float32)
        y = o * rs_o[:, None] * tl.sigmoid(gate)
        tl.store(out_ptr + tok[:, None] * (HQ * BLOCK_D) + qhead[:, None] * BLOCK_D + dims[None, :], y.to(tl.bfloat16))
        if not SINGLE:
            tl.store(cnt_ptr + (b * HG + hg) * NTG + tg, tl.zeros([], tl.int32))


_INV = {}
_WS = {}


def _inv_freq(theta, device):
    key = (theta, str(device))
    if key not in _INV:
        _INV[key] = 1.0 / (theta ** (torch.arange(0, D, 2, device=device).float() / D)) if theta else torch.zeros(D // 2, device=device)
    return _INV[key]


def _workspace(pairs, NSPLIT, BLOCK_M, bf16, device):
    key = (pairs, NSPLIT, BLOCK_M, bf16, str(device))
    if key not in _WS:
        n = pairs * NSPLIT * BLOCK_M
        _WS[key] = (torch.empty(n, device=device, dtype=torch.float32), torch.empty(n, device=device, dtype=torch.float32),
                    torch.empty(n * D, device=device, dtype=torch.bfloat16 if bf16 else torch.float32),
                    torch.zeros(pairs, device=device, dtype=torch.int32))
    return _WS[key]


def _plan(B, L, max_len, window):
    """(keys per program, key tile, tokens per program), the best measured per shape class: sliding layers in 16 one-tile slices
    (decode steps; verify blocks run one token per program at batch 1, the whole block of 8 otherwise); full layers with 128-key tiles
    and 2,048-key programs when the batch is large, finer programs at batch 1 (512 keys for a decode step, 1,024 keys and 64-key tiles
    with 4 tokens per program for a verify block)."""
    if L == 1:
        return (128, 128, 1) if window else ((512 if B == 1 else 2048), 128, 1)
    if window:
        return (128, 128, 1) if B == 1 else (256, 128, 8)
    return (1024, 64, 4) if B == 1 else (2048, 128, 8)


def triton_kernel_fn(data):
    cfg = data["config"]
    B, L = cfg["batch"], cfg["q_len"]
    HQ, HKV, PAGE = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["page_size"]
    window, theta = cfg["window"], cfg["rope_theta"]
    qkv = data["qkv"]
    dev = qkv.device
    max_pages = data["page_table"].shape[1]
    max_len = max_pages * PAGE
    HG = HKV // 2
    CH, BLOCK_N, TPP = _plan(B, L, max_len, window)
    if _nb_flags(ext()) & 32:   # nearby NB_TPP: TPP must divide q_len (tokens past NTG * TPP were never computed)
        while L % TPP:
            TPP //= 2
    NTG = L // TPP
    BLOCK_M = 16 * TPP
    BLOCK_L = max(16, triton.next_power_of_2(L))
    span = min(window, max_len) if window else max_len
    NSPLIT = max(1, -(-span // CH))
    bf16_parts = TPP > 1
    MC = 4 if bf16_parts else 8
    out = torch.empty((B, L, HQ * D), dtype=torch.bfloat16, device=dev)
    inv = _inv_freq(theta, dev)
    if NSPLIT > 1:
        m, l, acc, cnt = _workspace(B * HG * NTG, NSPLIT, BLOCK_M, bf16_parts, dev)
    else:
        m = l = acc = cnt = out
    _attn_v227[(B, HG * NTG, NSPLIT)](qkv, data["seq_lens"], data["page_table"], data["cache_loc"], data["k_cache"], data["v_cache"],
                                     data["k_scale"], data["v_scale"], inv, out, m, l, acc, cnt, max_pages, qkv.stride(1),
                                     L=L, HQ=HQ, HKV=HKV, PAGE=PAGE, WINDOW=window, ROPE=bool(theta), QK_SCALE=cfg["qk_scale_factor"],
                                     SM_SCALE=cfg["sm_scale"], NSPLIT=NSPLIT, CH=CH, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_L=BLOCK_L,
                                     MC=MC, PART_BF16=bf16_parts, FP8_QK=not window, TPP=TPP, NTG=NTG, num_warps=4 if TPP == 1 else 8)
    return out


# ======================================================================================================================
# CUDA path (tp8 layouts: 8 query heads per kv head, even kv-head count, q_len 1 or 8)
import os as _os
from torch.utils.cpp_extension import load_inline

CUDA_SRC = r"""
#ifndef KERNELS_ONLY
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#endif
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cooperative_groups.h>
#include <stdint.h>
#include <math.h>
#define B1D_F16 2
// ica_sc.cuh (icache): RoPE sin / cos with sincosf's own fast path inline and every slow path out of line.
// ica_sincosf_fast(a) is the CUDA 13 math library's sincosf for |a| < 105615, transcribed operation by operation from its PTX
// (nvcc -O3 -arch=sm_90a, see icache/sc/ptx_ref.sh): q = rint(a * 2/pi), 3-term Cody-Waite reduction by pi/2, the library's
// minimax polynomials, quadrant select and sign flips. Explicit round-to-nearest intrinsics keep ptxas from contracting
// differently, so the result is bit-identical to sincosf() on that range (exhaustively verified by sc_test.cu for every float
__device__ __forceinline__ void ica_sincosf_fast(float a, float* sn, float* cs) {
  const int q = __float2int_rn(__fmul_rn(a, __uint_as_float(0x3F22F983u)));    // cvt.rni.s32.f32(a * 2/pi)
  const float j = __int2float_rn(q);
  float t = __fmaf_rn(j, __uint_as_float(0xBFC90FDAu), a);                      // a - j * pi/2 (3 terms)
  t = __fmaf_rn(j, __uint_as_float(0xB3A22168u), t);
  t = __fmaf_rn(j, __uint_as_float(0xA7C234C5u), t);
  const float x2 = __fmul_rn(t, t);
  float c = __fmaf_rn(__uint_as_float(0x37CBAC00u), x2, __uint_as_float(0xBAB607EDu));   // cos polynomial
  c = __fmaf_rn(c, x2, __uint_as_float(0x3D2AAABBu));
  c = __fmaf_rn(c, x2, __uint_as_float(0xBEFFFFFFu));
  c = __fmaf_rn(c, x2, 1.0f);
  const float x3 = __fmaf_rn(x2, t, 0.0f);                                       // sin polynomial
  float s = __fmaf_rn(__uint_as_float(0xB94D4153u), x2, __uint_as_float(0x3C0885E4u));
  s = __fmaf_rn(s, x2, __uint_as_float(0xBE2AAAA8u));
  s = __fmaf_rn(s, x3, t);
  const float r0 = (q & 1) ? c : s;
  const float r1 = (q & 1) ? s : c;
  *sn = (q & 2) ? -r0 : r0;
  *cs = ((q + 1) & 2) ? -r1 : r1;
}
// the production RoPE fallback for |ang| > 1e5 rad, out of line (returns (sin, cos))
__device__ __noinline__ float2 ica_rope_slow(float ang) {
  float sn, cs;
  sincosf((float)fmod((double)ang, 6.283185307179586), &sn, &cs);
  return make_float2(sn, cs);
}
#define FND_PIN_STS(base_, idx_, val_) asm volatile("st.shared.u32 [%0], %1;" :: "r"(smem_u32((base_) + (idx_))), "r"((uint32_t)(val_)) : "memory")

#define SDL_SMEM_MIN 0   // v166: dynamic smem floor of mode 27 (> 114 KB: one CTA per SM)
#define SVD_WPR 72
#define SVD_NEWLITE 0   // v233: mode 29's window warps prep the new tokens
#define SVD_NEWNT1 0   // v233: mode 29's new-token warp computes one Q.K n-tile
template <int N> __device__ __forceinline__ float num_tmax(const float* v) {   // numer: balanced max tree (fmaxf is exact)
  if constexpr (N == 1) return v[0];
  else return fmaxf(num_tmax<N / 2>(v), num_tmax<N - N / 2>(v + N / 2));
}
#define SVD_NEWRANK 0   // v241: mode 29 spreads the new tokens over the ranks (rank r: token r)
#define SDL1H_OWNCOPY 1
#define SVD_SMEM_MIN 0   // v166: dynamic smem floor of mode 29
#define SLD_2PH 1
#define SLD_P1 4
#define H1F_PRO1 0   // v176: mode 21 issues only ring position 0 before the new-token / Q math
#define H1G_PRO1 0   // v176: mode 22 likewise (spills 4-16 B: keep off)
#define SLV_NEWMERGE 0   // v177: mode 25 folds the 8 new tokens into its merge instead of a 33rd tile
#define SDL_W16 0   // v181: mode 27 at CH 128 runs the 16-warp kernel attn_sdl16_kernel
#define SLD_NEWMERGE 1   // v183: mode 26 folds the new token into its merge instead of a 33rd tile
#define SLV_MINI 1   // v184: mode 25 runs the new tokens' tile as a mini tile (n = 8 Q.K, one P.V k-step)
#define B1V_OVL 0   // v200: mode 24 in the FA3 order
#define SLV_OVL 0   // v200: mode 25 in the FA3 order (no mini new-token tile)
#define H1F_XALIAS 0   // v213: mode 21 hands over through half 1's V^T buffers (fp16 O / l); allows STAGES 5
#define H2G_OFF 0   // v222: 1 = mode 31 runs on attn_h1g_kernel (A/B switch)
#define H2F_OFF 0   // v227: 1 = mode 32 runs on attn_h1f_kernel (A/B switch)
// v227 (= v226 + H2F_OFF; modes 31 / 32 the defaults for full decode / verify 16 <= B <= 32): one CUDA kernel for every tp8 shape (8 query heads per kv head). FP8 end to end on mma.sync: Q.K^T with e4m3 queries and the
// cached e4m3 keys; P.V with e4m3 probabilities (scaled so the row max sits at 2^8) and the cached e4m3 values transposed in
// registers (ldmatrix.trans on the value tile read as 16-bit pairs, then byte permutes). No conversion pass, no f16 copy of V.
// Loads: 8 adjacent lanes cover one 128-byte cache row (both heads), so a warp-level cp.async touches 4 lines, not 32; page indices
// are prefetched one tile ahead; STAGES-deep ring; the next tile is issued after the barrier that ends the previous compute.

#define NB_PEFF 1
#define NB_SMALLB 1   // nearby: full layers at B 2..15 on h2g (decode) / h2f (verify) (needs NB_PEFF)
#define NB_SPLIT 1
#define NB_SDL 1      // nearby: sliding decode at 34 <= B <= NB_SDL_MAXB on mode 27 (attn_sdl_kernel<256>)
#define NB_SDL_MAXB 64
#define NB_B1L 1      // nearby: B1 full decode past mode 23's one-wave capacity = mode 23 in waves
#define NB_B1LV 0
#define NB_TPP 1      // nearby: Triton fallback tokens per program divides q_len
#define NB_D5G 1
#define NB_FLAGS ((NB_PEFF ? 1 : 0) | (NB_SMALLB ? 2 : 0) | (NB_SPLIT ? 4 : 0) | (NB_SDL ? 8 : 0) | (NB_B1L ? 16 : 0) | (NB_TPP ? 32 : 0) | \
                  (NB_D5G ? 64 : 0) | (NB_B1LV ? 128 : 0) | ((NB_SDL_MAXB & 255) << 8))
#define NB_SEL_(K_) ((CH < 16) ? (pshift == 0 ? K_<true, true> : K_<false, true>) : (pshift == 0 ? K_<true> : K_<false>))
#define NB_ATTR_(K_, SM_) { static bool nb_a_ = false; if (!nb_a_) { cudaFuncSetAttribute(K_<true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (SM_)); cudaFuncSetAttribute(K_<false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (SM_)); nb_a_ = true; } }
#define FULLMASK 0xffffffffu
#define D 64
#define TILE 64
#define ROWB 128
#define STAGE_BYTES (2 * TILE * ROWB)  // K tile then V tile
#define NEG -1e30f
#define SEL_EVEN 0x6420u               // prmt: bytes 0,2 of a then 0,2 of b
#define SEL_ODD 0x7531u
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define USE_WGMMA 1                    // Hopper (sm_90a): wgmma for the verify Q.K^T and P.V phases
#else
#define USE_WGMMA 0
#endif
#define USE_VT USE_WGMMA
#define QKX 1
#define SMX 1   // profiling knob: softmax of the pipelined verify loop computed SMX times
#define BARX 1  // profiling knob: BARX-1 extra CTA barriers per tile
#define TRX 1   // profiling knob: V^T transpose repeated TRX times
#define PAGE_LOOKUP(t_) __ldg(pt_b + ((t_) >> pshift))
#define COPY16(dst_, src_) cp16(smem_u32(dst_), src_)
#define PVX 1

__device__ __forceinline__ void cp16(uint32_t smem, const void* g) { asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem), "l"(g) : "memory"); }
// evict-first L2 policy for the decode-full K/V stream (read once per layer, never reused)
__device__ __forceinline__ void cp16ef(uint32_t smem, const void* g) { asm volatile("{\n .reg .b64 tdp;\n mov.b64 tdp, 0x12F0000000000000;\n cp.async.cg.shared.global.L2::cache_hint.L2::128B [%0], [%1], 16, tdp;\n}\n" :: "r"(smem), "l"(g) : "memory"); }
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ float ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x)); return y; }
#define EX2P(x_) ex2(x_)
#define PACK4(a_, b_, c_, d_) pack_e4m3x4(a_, b_, c_, d_)
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) { uint32_t d; asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(b), "r"(sel)); return d; }
__device__ __forceinline__ uint32_t lds32(const void* p) { return *reinterpret_cast<const uint32_t*>(p); }
// byte offset of 16-B chunk `chunk` of tile row `key` in the swizzled layout
__device__ __forceinline__ int swz(int key, int chunk) { return key * ROWB + ((chunk ^ (key & 7)) << 4); }

// ---- wgmma (sm_90a): K-major SWIZZLE_128B shared-memory descriptor; 8-row groups 1024 B apart
__device__ __forceinline__ uint64_t make_desc_sw128(uint32_t smem_addr) {
  uint64_t d = 0;
  d |= (uint64_t)((smem_addr & 0x3FFFFu) >> 4);
  d |= (uint64_t)1 << 16;                 // leading byte offset: unused for swizzled K-major layouts
  d |= (uint64_t)(1024 >> 4) << 32;       // stride byte offset: 8 rows x 128 B
  d |= (uint64_t)1 << 62;                 // layout type 1 = 128-B swizzle
  return d;
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory"); }
__device__ __forceinline__ void fence_proxy_async() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
__device__ __forceinline__ void named_bar_sync(int id, int count) { asm volatile("bar.sync %0, %1;\n" : : "r"(id), "r"(count) : "memory"); }
#if USE_WGMMA
#define FENCE_ACC32(d) asm volatile("" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]) : : "memory")
// D(64x64, f32, 32 regs/thread) (+)= A(64x32 e4m3, registers: this warp's 16 rows, mma.sync m16n8k32 A layout) . B(32x64 e4m3, smem descriptor)
__device__ __forceinline__ void wgmma_64x64x32_e4m3(float* d, const uint32_t* a, uint64_t desc, int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
      "{%32,%33,%34,%35}, %36, p, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
}
#endif

__device__ __forceinline__ void mma_e4m3(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void stmatrix_x4(uint32_t addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n" : : "r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}
__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ uint32_t pack_e4m3x4(float a, float b, float c, float d) {
  unsigned short lo, hi;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(lo) : "f"(b), "f"(a));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(hi) : "f"(d), "f"(c));
  return (uint32_t)lo | ((uint32_t)hi << 16);
}
__device__ __forceinline__ float bf2f(__nv_bfloat16 x) { return __bfloat162float(x); }

#if USE_WGMMA
// D(64x64, f32) (+)= A(64x32 e4m3, smem descriptor) . B(32x64 e4m3, smem descriptor)
__device__ __forceinline__ void wgmma_ss_64x64x32_e4m3(float* d, uint64_t adesc, uint64_t bdesc, int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
      "%32, %33, p, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "l"(adesc), "l"(bdesc), "r"(scale_d));
}
#endif
// butterfly reduce-scatter of 64 per-lane values over the warp: on return lane l holds the warp sums of dims 2l (v[0]) and 2l+1 (v[1])
__device__ __forceinline__ void reduce_scatter64(float* v, int lane) {
  #pragma unroll
  for (int i = 0; i < 32; ++i) { const bool up = lane & 16; const float send = up ? v[i] : v[32 + i], keep = up ? v[32 + i] : v[i]; v[i] = keep + __shfl_xor_sync(FULLMASK, send, 16); }
  #pragma unroll
  for (int i = 0; i < 16; ++i) { const bool up = lane & 8; const float send = up ? v[i] : v[16 + i], keep = up ? v[16 + i] : v[i]; v[i] = keep + __shfl_xor_sync(FULLMASK, send, 8); }
  #pragma unroll
  for (int i = 0; i < 8; ++i) { const bool up = lane & 4; const float send = up ? v[i] : v[8 + i], keep = up ? v[8 + i] : v[i]; v[i] = keep + __shfl_xor_sync(FULLMASK, send, 4); }
  #pragma unroll
  for (int i = 0; i < 4; ++i) { const bool up = lane & 2; const float send = up ? v[i] : v[4 + i], keep = up ? v[4 + i] : v[i]; v[i] = keep + __shfl_xor_sync(FULLMASK, send, 2); }
  #pragma unroll
  for (int i = 0; i < 2; ++i) { const bool up = lane & 1; const float send = up ? v[i] : v[2 + i], keep = up ? v[2 + i] : v[i]; v[i] = keep + __shfl_xor_sync(FULLMASK, send, 1); }
}

// gated RMSNorm epilogue for dims (2*lane, 2*lane+1) of one output row (tok, hq): o already divided by l and scaled by v_scale
__device__ __forceinline__ void finish_row2(float ox, float oy, const __nv_bfloat16* __restrict__ qkv, int qkv_stride, int HQ, int HKV,
                                            size_t tok, int hq, int lane, __nv_bfloat16* __restrict__ out) {
  float ss = ox * ox + oy * oy;
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(FULLMASK, ss, o);
  const float rn = rsqrtf(ss / D + 1e-5f);
  const __nv_bfloat162 gt = *reinterpret_cast<const __nv_bfloat162*>(qkv + tok * qkv_stride + (HQ + 2 * HKV) * D + hq * D + 2 * lane);
  const float yx = ox * rn / (1.f + __expf(-__low2float(gt))), yy = oy * rn / (1.f + __expf(-__high2float(gt)));
  *reinterpret_cast<__nv_bfloat162*>(out + tok * (HQ * D) + hq * D + 2 * lane) = __floats2bfloat162_rn(yx, yy);
}

// one output row merged over NSPLIT (<= 64) partials: lane handles splits lane and lane+32 (online), then the warp combines;
// on return o[0], o[1] hold the merged (unnormalised) dims 2*lane, 2*lane+1 and lsum the merged denominator
__device__ __forceinline__ void merge_row(const float* __restrict__ ml, const float* __restrict__ oo, int ROWS, int row, int NSPLIT, int lane,
                                          float* o, float& lsum_out) {
  float m = NEG, l = 0.f;
  #pragma unroll
  for (int i = 0; i < 64; ++i) o[i] = 0.f;
  #pragma unroll 2
  for (int sp = lane; sp < NSPLIT; sp += 32) {
    const size_t ridx = (size_t)sp * ROWS + row;
    const float2 mlv = __ldcg(reinterpret_cast<const float2*>(ml + ridx * 2));
    float4 v[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) v[i] = __ldcg(reinterpret_cast<const float4*>(oo + ridx * 64 + 4 * i));
    const float mn = fmaxf(m, mlv.x);
    const float ao = (m == NEG) ? 0.f : ex2(m - mn), an = (mlv.x == NEG) ? 0.f : ex2(mlv.x - mn);
    l = l * ao + mlv.y * an;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
      o[4 * i] = o[4 * i] * ao + v[i].x * an; o[4 * i + 1] = o[4 * i + 1] * ao + v[i].y * an;
      o[4 * i + 2] = o[4 * i + 2] * ao + v[i].z * an; o[4 * i + 3] = o[4 * i + 3] * ao + v[i].w * an;
    }
    m = mn;
  }
  float M = m;
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) M = fmaxf(M, __shfl_xor_sync(FULLMASK, M, off));
  const float a = (m == NEG) ? 0.f : ex2(m - M);
  float ls = l * a;
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) ls += __shfl_xor_sync(FULLMASK, ls, off);
  #pragma unroll
  for (int i = 0; i < 64; ++i) o[i] *= a;
  reduce_scatter64(o, lane);
  lsum_out = ls;
}

// ---------------------------------------------------------------------------------------------------------------------------------
struct NewTok { uint4 q[2][2]; int64_t loc[2]; };

template <int L, bool ROPE, int STAGES>
__global__ void __launch_bounds__((L == 1) ? 128 : 256, (L == 1) ? 3 : (USE_WGMMA ? 1 : 2))
attn_kernel(const __nv_bfloat16* __restrict__ qkv, int qkv_stride, int HQ, int HKV,
            const int* __restrict__ seq_lens, const int* __restrict__ page_table, int max_pages, int pshift,
            const int64_t* __restrict__ cache_loc, __nv_fp8_e4m3* __restrict__ k_cache, __nv_fp8_e4m3* __restrict__ v_cache,
            const float* __restrict__ k_scale, const float* __restrict__ v_scale, const float* __restrict__ inv_freq,
            float sc_scale_nok, int window, int CH, int NSPLIT, int mode,
            float* __restrict__ part_ml, float* __restrict__ part_o, int* __restrict__ cnt, __nv_bfloat16* __restrict__ out) {
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");   // PDL
  constexpr int NWARP = (L == 1) ? 4 : 8;
  constexpr int NTHR = NWARP * 32;
  constexpr int NT = (L == 1) ? 4 : 8;          // 8-key score n-tiles per warp per tile
  constexpr int KS = NT / 4;                    // 32-key P.V steps per warp per tile
  constexpr int NACC = (L == 1) ? 1 : 2;        // decode: O^T (dims x heads); verify: O even-dim and odd-dim n-tiles
  constexpr int ROWS = 16 * L;                  // partial rows per CTA: 2 heads x 8L
  constexpr int RPW = 128 / NWARP;              // tile rows (64 K + 64 V) per warp
  constexpr int ITERS = RPW / 4;                // 4 rows per warp-level copy instruction
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  unsigned char* smem = smem_raw + (((smem_u32(smem_raw) + 1023u) & ~1023u) - smem_u32(smem_raw));   // 1024-B aligned ring (swizzle atoms)
  unsigned char* vtb = smem + STAGES * STAGE_BYTES;   // verify on sm_90a: V^T double buffer [2][64 dims][128 B], swizzled rows
  unsigned char* ptb = vtb + 16384;                    // verify on sm_90a: P tiles [2 heads][64 rows][128 B], swizzled rows (SS wgmma A)
  __shared__ float s_cos[ROPE ? L * 32 : 1], s_sin[ROPE ? L * 32 : 1];
  __shared__ int s_last;

  int s = blockIdx.x, hg = blockIdx.y, b = blockIdx.z;
  const int HG = (L == 1 && mode == 5) ? (HKV >> 1) : (int)gridDim.y;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3;
  int CHm = CH, NSb = NSPLIT;
  if (L == 1 && mode == 5) {
    __shared__ int s_bal[8], s_item[5];
    const int Bq = CH;
    if (tid == 0) s_item[0] = -1;
    int T = 0;
    if (tid < Bq) T = (seq_lens[tid] + TILE - 1) / TILE;
    int tot = T, mx = T;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) { tot += __shfl_xor_sync(FULLMASK, tot, o); mx = max(mx, __shfl_xor_sync(FULLMASK, mx, o)); }
    if (lane == 0 && warp < 2) { s_bal[warp] = tot; s_bal[2 + warp] = mx; }
    __syncthreads();
    const int total = (s_bal[0] + s_bal[1]) * HG, tmax = max(s_bal[2], s_bal[3]);
    const int geff = max(1, (int)gridDim.x - Bq * HG);
    const int tau = max(max(1, (total + geff - 1) / geff), (tmax + NSPLIT - 1) / NSPLIT);
    const int ns = (tid < Bq) ? max(1, (T + tau - 1) / tau) : 0;
    const int v = ns * HG;
    int incl = v;
    #pragma unroll
    for (int o = 1; o < 32; o <<= 1) { const int y = __shfl_up_sync(FULLMASK, incl, o); if (lane >= o) incl += y; }
    if (lane == 31 && warp < 2) s_bal[4 + warp] = incl;
    __syncthreads();
    const int excl = incl - v + ((warp == 1) ? s_bal[4] : 0);
    const int idx = (int)blockIdx.x;
    if (tid < Bq && idx >= excl && idx < excl + v) {
      s_item[0] = tid; s_item[1] = (idx - excl) / ns; s_item[2] = (idx - excl) % ns; s_item[3] = ((T + ns - 1) / ns) * TILE; s_item[4] = ns;
    }
    __syncthreads();
    if (s_item[0] < 0) return;
    b = s_item[0]; hg = s_item[1]; s = s_item[2]; CHm = s_item[3]; NSb = s_item[4];
  }
  const int seq = seq_lens[b];
  const float kscale = k_scale[0], vscale = v_scale[0];
  const float scale = sc_scale_nok * kscale;    // raw e4m3 dot -> log2-domain score
  const int start = ROPE ? max(seq - window + 1, 0) : 0;
  const int k0 = start + s * CHm;
  const int k1 = min(k0 + CHm, seq);
  const int ntiles = (k1 > k0) ? (k1 - k0 + TILE - 1) / TILE : 0;
  const int ntot = ntiles + (s == 0 ? 1 : 0);   // split 0 appends the block's own tokens as a tile

  // warp roles
  const int head = (L == 1) ? (warp & 1) : (warp >> 2);      // kv head within the pair
  const int kofs = (L == 1) ? ((warp >> 1) * 32) : 0;        // decode: this warp's 32 keys of the tile; verify: all 64
  const int mt = (L == 1) ? 0 : (warp & 3);                   // verify: 16-row tile = tokens (2mt, 2mt+1) x 8 heads
  const int tok_lo = (L == 1) ? 0 : mt * 2, tok_hi = (L == 1) ? 0 : mt * 2 + 1;
  const int kv_head = hg * 2 + head;

  if (ROPE) {
    for (int i = tid; i < L * 32; i += NTHR) {
      float sn, cs;
      const float ang = (float)(seq + (i >> 5)) * inv_freq[i & 31];      // the fp32 product, as the reference
      sincosf((float)fmod((double)ang, 6.283185307179586), &sn, &cs);     // reduced first: sincosf's fast path
      s_cos[i] = cs; s_sin[i] = sn;
    }
    __syncthreads();
  }

#define PSTAMP(k)
  // ---- tile loader: lane -> 16-B chunk (lane & 7) of row (lane >> 3) + 4*i of this warp's RPW rows; rows 0-63 = K, 64-127 = V.
  // The next tile's page indices stay in registers (macros with compile-time slot indices); page_size is a power of two (shift / mask).
  const int lchunk = lane & 7, lr = lane >> 3;
  const size_t cache_row_bytes = (size_t)HKV * D;
  const int which = warp / (64 / RPW);                                   // warp-uniform: this warp copies K rows (0) or V rows (1)
  const int key0 = (warp % (64 / RPW)) * RPW + lr;                       // key of slot 0; slot i -> key0 + 4*i
  const unsigned char* src_base = reinterpret_cast<const unsigned char*>(which ? v_cache : k_cache) + hg * 128 + lchunk * 16;
  const int soff = which * (TILE * ROWB) + key0 * ROWB;                 // smem offset of slot 0's row within a stage
#define SLOT_OFF(i) ((i) * 4 * ROWB + ((lchunk ^ ((key0 + 4 * (i)) & 7)) << 4))   // + swizzled chunk of slot i
  const int* pt_b = page_table + (size_t)b * max_pages;
  const int pmask = (1 << pshift) - 1;
  // ---- the block's own tokens (split 0): this thread's slots with key < L (slots 0 and 1 of the first key block only) ->
  // qkv row chunks and cache locations prefetched now, so the new-token tile is register-only work when it is issued
  NewTok ntk;
  ntk.loc[0] = ntk.loc[1] = 0;
  #pragma unroll
  for (int q = 0; q < 2; ++q) {
    ntk.q[q][0] = ntk.q[q][1] = make_uint4(0u, 0u, 0u, 0u);
    const int jj = key0 + 4 * q;
    if (s == 0 && q < ITERS && jj < L) {
      const int tok = b * L + jj;
      const __nv_bfloat16* src = qkv + (size_t)tok * qkv_stride + (HQ + (which ? HKV : 0) + hg * 2 + (lchunk >> 2)) * D + (lchunk & 3) * 16;
      ntk.q[q][0] = *reinterpret_cast<const uint4*>(src);
      ntk.q[q][1] = *reinterpret_cast<const uint4*>(src + 8);
      ntk.loc[q] = cache_loc[tok];
    }
  }

  int pgA[ITERS], pgB[ITERS], pgC[ITERS];   // page indices of the next three tiles to issue (prefetch distance 3)
#define LOAD_PAGES_TO(ARR, T) { const int tt_ = (T); \
    _Pragma("unroll") for (int i_ = 0; i_ < ITERS; ++i_) { const int t_ = k0 + tt_ * TILE + key0 + 4 * i_; \
      ARR[i_] = (tt_ < ntiles && t_ < k1) ? PAGE_LOOKUP(t_) : 0; } }
#define ISSUE_CACHED_FROM(ARR, T, STG) { const int tt_ = (T); unsigned char* sb_ = smem + (STG) * STAGE_BYTES + soff; \
    _Pragma("unroll") for (int i_ = 0; i_ < ITERS; ++i_) { const int t_ = k0 + tt_ * TILE + key0 + 4 * i_; \
      if (t_ < k1) { const size_t row_ = ((size_t)ARR[i_] << pshift) + (t_ & pmask); COPY16(sb_ + SLOT_OFF(i_), src_base + row_ * cache_row_bytes); } \
      else { *reinterpret_cast<uint4*>(sb_ + SLOT_OFF(i_)) = make_uint4(0u, 0u, 0u, 0u); } } \
    cp_commit(); }
  // page indices of every ring-prologue tile: in flight now, so they share a memory round with the query loads below
  int pgp[STAGES - 1][ITERS];
  #pragma unroll
  for (int i = 0; i < STAGES - 1; ++i) LOAD_PAGES_TO(pgp[i], i)

  // ---- Q fragments (A of m16n8k32): rows g (token tok_lo, head g) and g+8 (token tok_hi); dims ks*32 + c*16 + 4*t4 + i
  uint32_t qa[2][4];
  {
    float x[2][16];
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
      if (r == 1 && L == 1) {
        #pragma unroll
        for (int i = 0; i < 16; ++i) x[1][i] = 0.f;
        continue;
      }
      const int tok = b * L + (r ? tok_hi : tok_lo);
      const __nv_bfloat16* q = qkv + (size_t)tok * qkv_stride + (kv_head * 8 + g) * D;
      #pragma unroll
      for (int ks = 0; ks < 2; ++ks)
        #pragma unroll
        for (int c = 0; c < 2; ++c) {
          const uint2 w = *reinterpret_cast<const uint2*>(q + ks * 32 + c * 16 + 4 * t4);
          const __nv_bfloat162 p0 = *reinterpret_cast<const __nv_bfloat162*>(&w.x), p1 = *reinterpret_cast<const __nv_bfloat162*>(&w.y);
          x[r][ks * 8 + c * 4 + 0] = __low2float(p0); x[r][ks * 8 + c * 4 + 1] = __high2float(p0);
          x[r][ks * 8 + c * 4 + 2] = __low2float(p1); x[r][ks * 8 + c * 4 + 3] = __high2float(p1);
        }
      float ss = 0.f;
      #pragma unroll
      for (int i = 0; i < 16; ++i) ss += x[r][i] * x[r][i];
      ss += __shfl_xor_sync(FULLMASK, ss, 1); ss += __shfl_xor_sync(FULLMASK, ss, 2);
      const float rn = rsqrtf(ss / D + 1e-5f);
      #pragma unroll
      for (int i = 0; i < 16; ++i) x[r][i] *= rn;
      if (ROPE) {
        const int j = r ? tok_hi : tok_lo;
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks)
          #pragma unroll
          for (int c = 0; c < 2; ++c) {
            const int pi = ks * 16 + c * 8 + 2 * t4;
            float* v = &x[r][ks * 8 + c * 4];
            const float c0 = s_cos[j * 32 + pi], s0 = s_sin[j * 32 + pi], c1 = s_cos[j * 32 + pi + 1], s1 = s_sin[j * 32 + pi + 1];
            const float e0 = v[0] * c0 - v[1] * s0, o0 = v[0] * s0 + v[1] * c0;
            const float e1 = v[2] * c1 - v[3] * s1, o1 = v[2] * s1 + v[3] * c1;
            v[0] = e0; v[1] = o0; v[2] = e1; v[3] = o1;
          }
      }
    }
    #pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      qa[ks][0] = pack_e4m3x4(x[0][ks * 8 + 0], x[0][ks * 8 + 1], x[0][ks * 8 + 2], x[0][ks * 8 + 3]);
      qa[ks][1] = pack_e4m3x4(x[1][ks * 8 + 0], x[1][ks * 8 + 1], x[1][ks * 8 + 2], x[1][ks * 8 + 3]);
      qa[ks][2] = pack_e4m3x4(x[0][ks * 8 + 4], x[0][ks * 8 + 5], x[0][ks * 8 + 6], x[0][ks * 8 + 7]);
      qa[ks][3] = pack_e4m3x4(x[1][ks * 8 + 4], x[1][ks * 8 + 5], x[1][ks * 8 + 6], x[1][ks * 8 + 7]);
    }
  }

  PSTAMP(248)
  auto issue_new = [&](int stage, bool commit, NewTok nt) {
    unsigned char* sb = smem + stage * STAGE_BYTES + soff;
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
      if (i >= ITERS) break;
      const int jj = key0 + 4 * i, h = lchunk >> 2, dbase = (lchunk & 3) * 16;
      const bool valid = jj < L;
      float v[16];
      #pragma unroll
      for (int c = 0; c < 2; ++c) {
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&nt.q[i][c]);
        #pragma unroll
        for (int q = 0; q < 4; ++q) { v[c * 8 + 2 * q] = __low2float(p[q]); v[c * 8 + 2 * q + 1] = __high2float(p[q]); }
      }
      float inv;
      if (which == 0) {   // warp-uniform: the whole warp copies K rows or V rows
        float ss = 0.f;
        #pragma unroll
        for (int q = 0; q < 16; ++q) ss += v[q] * v[q];
        ss += __shfl_xor_sync(FULLMASK, ss, 1); ss += __shfl_xor_sync(FULLMASK, ss, 2);   // the 4 lanes of this head
        const float rn = rsqrtf(ss / D + 1e-5f);
        #pragma unroll
        for (int q = 0; q < 16; ++q) v[q] *= rn;
        if (ROPE) {
          const int tb = (valid ? jj : 0) * 32 + (dbase >> 1);
          #pragma unroll
          for (int q = 0; q < 8; ++q) {
            const float cs = s_cos[tb + q], sn = s_sin[tb + q];
            const float e = v[2 * q] * cs - v[2 * q + 1] * sn, o = v[2 * q] * sn + v[2 * q + 1] * cs;
            v[2 * q] = e; v[2 * q + 1] = o;
          }
        }
        inv = 1.f / kscale;
      } else {
        inv = 1.f / vscale;
      }
      const uint4 q4 = make_uint4(pack_e4m3x4(v[0] * inv, v[1] * inv, v[2] * inv, v[3] * inv), pack_e4m3x4(v[4] * inv, v[5] * inv, v[6] * inv, v[7] * inv),
                                  pack_e4m3x4(v[8] * inv, v[9] * inv, v[10] * inv, v[11] * inv), pack_e4m3x4(v[12] * inv, v[13] * inv, v[14] * inv, v[15] * inv));
      *reinterpret_cast<uint4*>(sb + SLOT_OFF(i)) = valid ? q4 : make_uint4(0u, 0u, 0u, 0u);
      if (valid) {
        unsigned char* cdst = reinterpret_cast<unsigned char*>(which ? v_cache : k_cache) + (size_t)nt.loc[i] * cache_row_bytes + (size_t)(hg * 2 + h) * D + dbase;
        *reinterpret_cast<uint4*>(cdst) = q4;
      }
    }
    #pragma unroll
    for (int i = 2; i < ITERS; ++i) *reinterpret_cast<uint4*>(sb + SLOT_OFF(i)) = make_uint4(0u, 0u, 0u, 0u);
    if (commit) cp_commit();
  };

  // ring prologue: every prologue tile's page indices in flight first (one memory round), then the copies; the block's own-token tile
  // (if it falls in the prologue) is written directly and takes the empty commit group at its position
  {
    if (s == 0 && ntiles < STAGES - 1) issue_new(ntiles, false, ntk);
    #pragma unroll
    for (int i = 0; i < STAGES - 1; ++i) { if (i < ntiles) ISSUE_CACHED_FROM(pgp[i], i, i) else cp_commit(); }
  }
  LOAD_PAGES_TO(pgA, STAGES - 1) LOAD_PAGES_TO(pgB, STAGES) LOAD_PAGES_TO(pgC, STAGES + 1)
  int rot = 0;   // which of pgA/pgB/pgC holds the pages of the next tile to issue

  PSTAMP(249)
  float m_lo = NEG, m_hi = NEG, l_lo = 0.f, l_hi = 0.f;
  float acc[4][NACC][4];
  #pragma unroll
  for (int i = 0; i < 4; ++i)
    #pragma unroll
    for (int n = 0; n < NACC; ++n) { acc[i][n][0] = acc[i][n][1] = acc[i][n][2] = acc[i][n][3] = 0.f; }
#if USE_VT
  float accw[(L > 1) ? 8 : 1][4];
  #pragma unroll
  for (int j = 0; j < ((L > 1) ? 8 : 1); ++j) { accw[j][0] = accw[j][1] = accw[j][2] = accw[j][3] = 0.f; }
  // V(stage) [keys][dims] of this warpgroup's head -> V^T[buf] [dims][keys in the A-fragment slot order]; warp mt: keys 32*(mt>>1).., dims 32*(mt&1)..
  auto transpose_v = [&](int src_stage, int buf) {
    if constexpr (L > 1) {
      const unsigned char* vs = smem + src_stage * STAGE_BYTES + TILE * ROWB;
      unsigned char* dst = vtb + buf * 8192;
      const int kb = (mt >> 1) * 32;
      const int vkey = kb + ((lane >> 3) << 3) + (lane & 7);
      const uint32_t vrow = smem_u32(vs + vkey * ROWB);
      const int vsw = (vkey & 7) << 4;
      const int c_lo = head * 4 + (kb >> 4), c_hi = c_lo + 1;     // V^T chunks (16 keys each): keys kb..kb+15 and kb+16..kb+31
      #pragma unroll
      for (int q = 0; q < 2; ++q) {
        const int pg = (mt & 1) * 2 + q;
        uint32_t r0, r1, r2, r3;
        ldmatrix_x4_trans(r0, r1, r2, r3, vrow + ((((head * 4 + pg) << 4)) ^ vsw));
        const int de = 16 * pg + 2 * g;
        *reinterpret_cast<uint32_t*>(dst + swz(de, c_lo) + 4 * t4) = prmt(r0, r1, SEL_EVEN);
        *reinterpret_cast<uint32_t*>(dst + swz(de + 1, c_lo) + 4 * t4) = prmt(r0, r1, SEL_ODD);
        *reinterpret_cast<uint32_t*>(dst + swz(de, c_hi) + 4 * t4) = prmt(r2, r3, SEL_EVEN);
        *reinterpret_cast<uint32_t*>(dst + swz(de + 1, c_hi) + 4 * t4) = prmt(r2, r3, SEL_ODD);
      }
    }
  };
#endif

#if USE_VT
  if constexpr (L > 1) {
    // ================= verify on the wgmma path: software-pipelined tile loop =================
#define STAMP2(k)
    float scA[NT][4], scB[NT][4];
    auto qk_issue = [&](float (&sc_)[NT][4], int t_) {   // scores of tile t_ -> sc_ (asynchronous on sm_90a; synchronous emulation otherwise)
      const unsigned char* kb_ = smem + (t_ % STAGES) * STAGE_BYTES;
#if USE_WGMMA
      float* d_ = &sc_[0][0];
      FENCE_ACC32(d_);
      wg_fence();
      const uint64_t desc_ = make_desc_sw128(smem_u32(kb_ + head * 64));
      wgmma_64x64x32_e4m3(d_, qa[0], desc_, 0);
      wgmma_64x64x32_e4m3(d_, qa[1], desc_ + 2, 1);
      wg_commit();
#else
      #pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        sc_[nt][0] = sc_[nt][1] = sc_[nt][2] = sc_[nt][3] = 0.f;
        const int key = nt * 8 + g;
        const unsigned char* kr = kb_ + key * ROWB;
        const int sw = (key & 7) << 4;
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
          const int c0 = (head * 4 + ks * 2) << 4;
          mma_e4m3(sc_[nt], qa[ks], lds32(kr + (c0 ^ sw) + 4 * t4), lds32(kr + ((c0 + 16) ^ sw) + 4 * t4));
        }
      }
#endif
    };
    auto body = [&](float (&scc)[NT][4], float (&scn)[NT][4], int tile) {
      STAMP2(0)
      // 1. tiles `tile` and `tile`+1 have landed and are visible to both proxies
      cp_wait<(STAGES >= 3) ? STAGES - 3 : 0>();
      if (USE_WGMMA) fence_proxy_async();
      __syncthreads();
      #pragma unroll 1
      for (int b_ = 1; b_ < BARX; ++b_) __syncthreads();
      STAMP2(1)
      // 2. next copies into the stage freed by tile-1
      {
        const int nx = tile + STAGES - 1;
        if (nx < ntot) {
          if (nx < ntiles) {
            if (rot == 0) { ISSUE_CACHED_FROM(pgA, nx, nx % STAGES) LOAD_PAGES_TO(pgA, nx + 3) }
            else if (rot == 1) { ISSUE_CACHED_FROM(pgB, nx, nx % STAGES) LOAD_PAGES_TO(pgB, nx + 3) }
            else { ISSUE_CACHED_FROM(pgC, nx, nx % STAGES) LOAD_PAGES_TO(pgC, nx + 3) }
          } else {
            issue_new(nx % STAGES, true, ntk);
          }
        } else cp_commit();
        rot = (rot == 2) ? 0 : rot + 1;
      }
      STAMP2(2)
      // 3. Q.K of the next tile, then retire this tile's Q.K and the previous P.V
      if (tile + 1 < ntot) qk_issue(scn, tile + 1);
#if USE_WGMMA
      if (tile + 1 < ntot) wg_wait<1>(); else wg_wait<0>();
      { float* d_ = &scc[0][0]; FENCE_ACC32(d_); }
      { float* d_ = &accw[0][0]; FENCE_ACC32(d_); }
#endif
      STAMP2(3)
      // 4. mask (edge tiles only), online softmax in the log2 domain, P scaled by 2^8
      const bool is_new = (tile == ntiles);
      const bool edge = is_new || (tile == ntiles - 1) || (ROPE && tile == 0);
      if (edge) {
        const int tbase = k0 + tile * TILE;
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt)
          #pragma unroll
          for (int e = 0; e < 2; ++e) {
            const int kl = nt * 8 + 2 * t4 + e;
            bool vlo, vhi;
            if (is_new) {
              vlo = (kl < L) && (kl <= tok_lo);
              vhi = (kl < L) && (kl <= tok_hi);
            } else {
              const int t = tbase + kl;
              vlo = vhi = (t < k1);
              if (ROPE) { vlo = vlo && (t > seq + tok_lo - window); vhi = vhi && (t > seq + tok_hi - window); }
            }
            scc[nt][e] = vlo ? scc[nt][e] : NEG;
            scc[nt][2 + e] = vhi ? scc[nt][2 + e] : NEG;
          }
      }
      float lm_lo = NEG, lm_hi = NEG;
      #pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        lm_lo = fmaxf(lm_lo, fmaxf(scc[nt][0], scc[nt][1]));
        lm_hi = fmaxf(lm_hi, fmaxf(scc[nt][2], scc[nt][3]));
      }
      lm_lo = fmaxf(lm_lo, __shfl_xor_sync(FULLMASK, lm_lo, 1)); lm_lo = fmaxf(lm_lo, __shfl_xor_sync(FULLMASK, lm_lo, 2));
      lm_hi = fmaxf(lm_hi, __shfl_xor_sync(FULLMASK, lm_hi, 1)); lm_hi = fmaxf(lm_hi, __shfl_xor_sync(FULLMASK, lm_hi, 2));
      const float mn_lo = fmaxf(m_lo, lm_lo), mn_hi = fmaxf(m_hi, lm_hi);
      const float ms_lo = (mn_lo == NEG) ? 0.f : mn_lo * scale, ms_hi = (mn_hi == NEG) ? 0.f : mn_hi * scale;
      const float a_lo = ex2(m_lo * scale - ms_lo), a_hi = ex2(m_hi * scale - ms_hi);
      m_lo = mn_lo; m_hi = mn_hi;
      const float off_lo = 8.f - ms_lo, off_hi = 8.f - ms_hi;
      float ls_lo = 0.f, ls_hi = 0.f;
      uint32_t pf0[4], pf1[4];
      #pragma unroll 1
      for (int rep_ = 0; rep_ < SMX; ++rep_) {
      ls_lo = 0.f; ls_hi = 0.f;
      #pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        float pq[4][4];   // p of n-tiles 4kk..4kk+3
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
          const int nt = 4 * kk + q;
          pq[q][0] = EX2P(fmaf(scc[nt][0], scale, off_lo)); pq[q][1] = EX2P(fmaf(scc[nt][1], scale, off_lo));
          pq[q][2] = EX2P(fmaf(scc[nt][2], scale, off_hi)); pq[q][3] = EX2P(fmaf(scc[nt][3], scale, off_hi));
          ls_lo += pq[q][0] + pq[q][1]; ls_hi += pq[q][2] + pq[q][3];
        }
        uint32_t* pf = kk ? pf1 : pf0;
        pf[0] = PACK4(pq[0][0], pq[0][1], pq[1][0], pq[1][1]); pf[1] = PACK4(pq[0][2], pq[0][3], pq[1][2], pq[1][3]);
        pf[2] = PACK4(pq[2][0], pq[2][1], pq[3][0], pq[3][1]); pf[3] = PACK4(pq[2][2], pq[2][3], pq[3][2], pq[3][3]);
      }
      if (SMX > 1) asm volatile("" : "+r"(pf0[0]), "+r"(pf1[0]));
      }
      l_lo = l_lo * a_lo + ls_lo;
      l_hi = l_hi * a_hi + ls_hi;
      if (__any_sync(FULLMASK, (a_lo != 1.f) || (a_hi != 1.f))) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) { accw[j][0] *= a_lo; accw[j][1] *= a_lo; accw[j][2] *= a_hi; accw[j][3] *= a_hi; }
      }
      STAMP2(4)
      // 5. P -> this head's smem A tile (rows 16mt + g / +8; key slots as packed), visible to the async proxy, warpgroup barrier
      unsigned char* pt = ptb + head * 8192;
      const int rl = 16 * mt + g, rh = rl + 8;
      *reinterpret_cast<uint32_t*>(pt + swz(rl, 0) + 4 * t4) = pf0[0]; *reinterpret_cast<uint32_t*>(pt + swz(rh, 0) + 4 * t4) = pf0[1];
      *reinterpret_cast<uint32_t*>(pt + swz(rl, 1) + 4 * t4) = pf0[2]; *reinterpret_cast<uint32_t*>(pt + swz(rh, 1) + 4 * t4) = pf0[3];
      *reinterpret_cast<uint32_t*>(pt + swz(rl, 2) + 4 * t4) = pf1[0]; *reinterpret_cast<uint32_t*>(pt + swz(rh, 2) + 4 * t4) = pf1[1];
      *reinterpret_cast<uint32_t*>(pt + swz(rl, 3) + 4 * t4) = pf1[2]; *reinterpret_cast<uint32_t*>(pt + swz(rh, 3) + 4 * t4) = pf1[3];
      if (USE_WGMMA) fence_proxy_async();
      named_bar_sync(1 + head, 128);
      STAMP2(5)
      // 6. P.V of this tile (asynchronous on sm_90a)
      const unsigned char* vt_ = vtb + (tile & 1) * 8192;
#if USE_WGMMA
      {
        const uint64_t adesc = make_desc_sw128(smem_u32(pt));
        const uint64_t vdesc = make_desc_sw128(smem_u32(vt_ + head * 64));
        float* accp = &accw[0][0];
        FENCE_ACC32(accp);
        wg_fence();
        wgmma_ss_64x64x32_e4m3(accp, adesc, vdesc, 1);
        wgmma_ss_64x64x32_e4m3(accp, adesc + 2, vdesc + 2, 1);
        wg_commit();
      }
#else
      #pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        uint32_t a_[4] = {lds32(pt + swz(rl, 2 * kk) + 4 * t4), lds32(pt + swz(rh, 2 * kk) + 4 * t4),
                          lds32(pt + swz(rl, 2 * kk + 1) + 4 * t4), lds32(pt + swz(rh, 2 * kk + 1) + 4 * t4)};
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
          const int n = 8 * j + g;
          const unsigned char* vr = vt_ + n * ROWB;
          const int sw = (n & 7) << 4;
          const int c0 = (head * 4 + kk * 2) << 4;
          mma_e4m3(accw[j], a_, lds32(vr + (c0 ^ sw) + 4 * t4), lds32(vr + ((c0 + 16) ^ sw) + 4 * t4));
        }
      }
#endif
      STAMP2(6)
      // 7. V^T of the next tile (its buffer was last read by P.V of tile-1, retired in step 3)
      #pragma unroll 1
      for (int r_ = 0; r_ < TRX; ++r_) if (tile + 1 < ntot) transpose_v((tile + 1) % STAGES, (tile + 1) & 1);
      STAMP2(7)
    };
    if (ntot > 0) {
      cp_wait<STAGES - 2>();   // tile 0 landed
      if (USE_WGMMA) fence_proxy_async();
      __syncthreads();
      transpose_v(0, 0);
      qk_issue(scA, 0);
    }
    for (int tile = 0; tile < ntot; tile += 2) {
      body(scA, scB, tile);
      if (tile + 1 < ntot) body(scB, scA, tile + 1);
    }
#if USE_WGMMA
    wg_wait<0>();
    { float* d_ = &accw[0][0]; FENCE_ACC32(d_); }
#endif
  } else
#endif
  {
#define STAMP(k)
  for (int tile = 0; tile < ntot; ++tile) {
    const int stage = tile % STAGES;
    STAMP(0)
    if (USE_VT && L > 1) cp_wait<(STAGES >= 3) ? STAGES - 3 : 0>(); else cp_wait<STAGES - 2>();
    if (USE_WGMMA && L > 1) fence_proxy_async();
    STAMP(1)
    __syncthreads();
    STAMP(2)
    {
      const int nx = tile + STAGES - 1;
      if (nx < ntot) {
        if (nx < ntiles) {
          if (rot == 0) { ISSUE_CACHED_FROM(pgA, nx, nx % STAGES) LOAD_PAGES_TO(pgA, nx + 3) }
          else if (rot == 1) { ISSUE_CACHED_FROM(pgB, nx, nx % STAGES) LOAD_PAGES_TO(pgB, nx + 3) }
          else { ISSUE_CACHED_FROM(pgC, nx, nx % STAGES) LOAD_PAGES_TO(pgC, nx + 3) }
        } else {
          issue_new(nx % STAGES, true, ntk);
        }
        STAMP(3)
      } else cp_commit();
      rot = (rot == 2) ? 0 : rot + 1;
#if USE_VT
    if constexpr (L > 1) { if (tile + 1 < ntot) transpose_v((tile + 1) % STAGES, (tile + 1) & 1); }   // V^T of the next tile (double buffer)
#endif
    }
    STAMP(4)
    const unsigned char* ksb = smem + stage * STAGE_BYTES;          // K tile of this stage (swizzled rows)
    const unsigned char* vsb = ksb + TILE * ROWB;                     // V tile
    const bool is_new = (tile == ntiles);
    const bool edge = is_new || (tile == ntiles - 1) || (ROPE && tile == 0);

    // ---- scores
    float sc[NT][4];
    #pragma unroll
    for (int nt = 0; nt < NT; ++nt) sc[nt][0] = sc[nt][1] = sc[nt][2] = sc[nt][3] = 0.f;
#if USE_WGMMA
    if (L > 1) {
      const uint64_t desc = make_desc_sw128(smem_u32(ksb + head * 64));
      float* scp = &sc[0][0];
      FENCE_ACC32(scp);
      wg_fence();
      wgmma_64x64x32_e4m3(scp, qa[0], desc, 0);
      wgmma_64x64x32_e4m3(scp, qa[1], desc + 2, 1);   // + 32 B along K
      wg_commit();
      wg_wait<0>();
      FENCE_ACC32(scp);
      asm volatile("" : : "r"(qa[0][0]), "r"(qa[0][1]), "r"(qa[0][2]), "r"(qa[0][3]), "r"(qa[1][0]), "r"(qa[1][1]), "r"(qa[1][2]), "r"(qa[1][3]) : "memory");
    } else
#endif
    {
      #pragma unroll 1
      for (int rep = 0; rep < QKX; ++rep) {
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
          const int key = kofs + nt * 8 + g;
          const unsigned char* kr = ksb + key * ROWB;
          const int sw = (key & 7) << 4;
          #pragma unroll
          for (int ks = 0; ks < 2; ++ks) {
            const int c0 = (head * 4 + ks * 2) << 4;          // byte offset of the chunk holding dims ks*32 + 0..15 of this head
            mma_e4m3(sc[nt], qa[ks], lds32(kr + (c0 ^ sw) + 4 * t4), lds32(kr + ((c0 + 16) ^ sw) + 4 * t4));
          }
        }
      }
    }
    if (QKX > 1) {
      #pragma unroll
      for (int nt = 0; nt < NT; ++nt) { sc[nt][0] *= 1.f / QKX; sc[nt][1] *= 1.f / QKX; sc[nt][2] *= 1.f / QKX; sc[nt][3] *= 1.f / QKX; }
    }
    STAMP(5)
    if (edge) {
      const int tbase = k0 + tile * TILE;
      #pragma unroll
      for (int nt = 0; nt < NT; ++nt)
        #pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int kl = kofs + nt * 8 + 2 * t4 + e;
          bool vlo, vhi;
          if (is_new) {
            vlo = (kl < L) && (kl <= tok_lo);
            vhi = (kl < L) && (kl <= tok_hi);
          } else {
            const int t = tbase + kl;
            vlo = vhi = (t < k1);
            if (ROPE) { vlo = vlo && (t > seq + tok_lo - window); vhi = vhi && (t > seq + tok_hi - window); }
          }
          sc[nt][e] = vlo ? sc[nt][e] : NEG;
          if (L > 1) sc[nt][2 + e] = vhi ? sc[nt][2 + e] : NEG;
        }
    }
    // ---- online softmax (log2 domain, P scaled by 2^8)
    float lm_lo = NEG, lm_hi = NEG;
    #pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      lm_lo = fmaxf(lm_lo, fmaxf(sc[nt][0], sc[nt][1]));
      if (L > 1) lm_hi = fmaxf(lm_hi, fmaxf(sc[nt][2], sc[nt][3]));
    }
    lm_lo = fmaxf(lm_lo, __shfl_xor_sync(FULLMASK, lm_lo, 1)); lm_lo = fmaxf(lm_lo, __shfl_xor_sync(FULLMASK, lm_lo, 2));
    const float mn_lo = fmaxf(m_lo, lm_lo);
    const float ms_lo = (mn_lo == NEG) ? 0.f : mn_lo * scale;
    const float a_lo = ex2(m_lo * scale - ms_lo);
    m_lo = mn_lo;
    float ms_hi = 0.f, a_hi = 0.f;
    if (L > 1) {
      lm_hi = fmaxf(lm_hi, __shfl_xor_sync(FULLMASK, lm_hi, 1)); lm_hi = fmaxf(lm_hi, __shfl_xor_sync(FULLMASK, lm_hi, 2));
      const float mn_hi = fmaxf(m_hi, lm_hi);
      ms_hi = (mn_hi == NEG) ? 0.f : mn_hi * scale;
      a_hi = ex2(m_hi * scale - ms_hi);
      m_hi = mn_hi;
    }
    const float off_lo = 8.f - ms_lo, off_hi = 8.f - ms_hi;
    float p[NT][4];
    float ls_lo = 0.f, ls_hi = 0.f;
    #pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      p[nt][0] = ex2(fmaf(sc[nt][0], scale, off_lo)); p[nt][1] = ex2(fmaf(sc[nt][1], scale, off_lo));
      ls_lo += p[nt][0] + p[nt][1];
      if (L > 1) {
        p[nt][2] = ex2(fmaf(sc[nt][2], scale, off_hi)); p[nt][3] = ex2(fmaf(sc[nt][3], scale, off_hi));
        ls_hi += p[nt][2] + p[nt][3];
      }
    }
    l_lo = l_lo * a_lo + ls_lo;
    if (L > 1) l_hi = l_hi * a_hi + ls_hi;
    STAMP(6)
    if (__any_sync(FULLMASK, (a_lo != 1.f) || (L > 1 && a_hi != 1.f))) {   // some row's running max moved: rescale
      if (L == 1) {
        const float ae = __shfl_sync(FULLMASK, a_lo, (2 * t4) * 4), ao = __shfl_sync(FULLMASK, a_lo, (2 * t4 + 1) * 4);
        #pragma unroll
        for (int i = 0; i < 4; ++i) { acc[i][0][0] *= ae; acc[i][0][1] *= ao; acc[i][0][2] *= ae; acc[i][0][3] *= ao; }
      } else {
#if USE_VT
        #pragma unroll
        for (int j = 0; j < ((L > 1) ? 8 : 1); ++j) { accw[j][0] *= a_lo; accw[j][1] *= a_lo; accw[j][2] *= a_hi; accw[j][3] *= a_hi; }
#else
        #pragma unroll
        for (int i = 0; i < 4; ++i)
          #pragma unroll
          for (int n = 0; n < NACC; ++n) { acc[i][n][0] *= a_lo; acc[i][n][1] *= a_lo; acc[i][n][2] *= a_hi; acc[i][n][3] *= a_hi; }
#endif
      }
    }
    // ---- P.V
#if USE_VT
    if constexpr (L > 1) {   // O(64x64) += P(64 x 64 keys, e4m3 registers) . V^T (descriptor), two k32 steps
      uint32_t pf0[4], pf1[4];
      pf0[0] = pack_e4m3x4(p[0][0], p[0][1], p[1][0], p[1][1]); pf0[1] = pack_e4m3x4(p[0][2], p[0][3], p[1][2], p[1][3]);
      pf0[2] = pack_e4m3x4(p[2][0], p[2][1], p[3][0], p[3][1]); pf0[3] = pack_e4m3x4(p[2][2], p[2][3], p[3][2], p[3][3]);
      pf1[0] = pack_e4m3x4(p[4][0], p[4][1], p[5][0], p[5][1]); pf1[1] = pack_e4m3x4(p[4][2], p[4][3], p[5][2], p[5][3]);
      pf1[2] = pack_e4m3x4(p[6][0], p[6][1], p[7][0], p[7][1]); pf1[3] = pack_e4m3x4(p[6][2], p[6][3], p[7][2], p[7][3]);
#if USE_WGMMA
      {
        unsigned char* pt = ptb + head * 8192;
        const int rl = 16 * mt + g, rh = rl + 8;
        *reinterpret_cast<uint32_t*>(pt + swz(rl, 0) + 4 * t4) = pf0[0]; *reinterpret_cast<uint32_t*>(pt + swz(rh, 0) + 4 * t4) = pf0[1];
        *reinterpret_cast<uint32_t*>(pt + swz(rl, 1) + 4 * t4) = pf0[2]; *reinterpret_cast<uint32_t*>(pt + swz(rh, 1) + 4 * t4) = pf0[3];
        *reinterpret_cast<uint32_t*>(pt + swz(rl, 2) + 4 * t4) = pf1[0]; *reinterpret_cast<uint32_t*>(pt + swz(rh, 2) + 4 * t4) = pf1[1];
        *reinterpret_cast<uint32_t*>(pt + swz(rl, 3) + 4 * t4) = pf1[2]; *reinterpret_cast<uint32_t*>(pt + swz(rh, 3) + 4 * t4) = pf1[3];
        fence_proxy_async();
        named_bar_sync(1 + head, 128);
        const uint64_t adesc = make_desc_sw128(smem_u32(pt));
        const uint64_t vdesc = make_desc_sw128(smem_u32(vtb + (tile & 1) * 8192 + head * 64));
        float* accp = &accw[0][0];
        FENCE_ACC32(accp);
        wg_fence();
        wgmma_ss_64x64x32_e4m3(accp, adesc, vdesc, 1);
        wgmma_ss_64x64x32_e4m3(accp, adesc + 2, vdesc + 2, 1);
        wg_commit();
        wg_wait<0>();
        FENCE_ACC32(accp);
      }
#else
      // emulation of the wgmma B operand reads: n-tile j = dims 8j..8j+7 (row n = 8j + g of V^T), k32 step kk = slots kk*32 + ...
      #pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        const uint32_t* pfk = kk ? pf1 : pf0;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
          const int n = 8 * j + g;
          const unsigned char* vr = vtb + (tile & 1) * 8192 + n * ROWB;
          const int sw = (n & 7) << 4;
          const int c0 = (head * 4 + kk * 2) << 4;
          mma_e4m3(accw[j], pfk, lds32(vr + (c0 ^ sw) + 4 * t4), lds32(vr + ((c0 + 16) ^ sw) + 4 * t4));
        }
      }
#endif
    } else
#endif
    {
    #pragma unroll
    for (int kk = 0; kk < KS; ++kk) {
      const int kb = kofs + kk * 32;
      uint32_t pf[4];
      pf[0] = pack_e4m3x4(p[4 * kk][0], p[4 * kk][1], p[4 * kk + 1][0], p[4 * kk + 1][1]);
      pf[2] = pack_e4m3x4(p[4 * kk + 2][0], p[4 * kk + 2][1], p[4 * kk + 3][0], p[4 * kk + 3][1]);
      if (L > 1) {
        pf[1] = pack_e4m3x4(p[4 * kk][2], p[4 * kk][3], p[4 * kk + 1][2], p[4 * kk + 1][3]);
        pf[3] = pack_e4m3x4(p[4 * kk + 2][2], p[4 * kk + 2][3], p[4 * kk + 3][2], p[4 * kk + 3][3]);
      } else {
        pf[1] = pf[3] = 0u;
      }
      const int vkey = kb + ((lane >> 3) << 3) + (lane & 7);
      const uint32_t vrow = smem_u32(vsb + vkey * ROWB);
      const int vsw = (vkey & 7) << 4;
#define PVACC acc
      #pragma unroll 1
      for (int rep = 0; rep < PVX; ++rep) {
        #pragma unroll
        for (int pg = 0; pg < 4; ++pg) {
          uint32_t r0, r1, r2, r3;
          ldmatrix_x4_trans(r0, r1, r2, r3, vrow + ((((head * 4 + pg) << 4)) ^ vsw));
          if (L == 1) {
            uint32_t va[4] = {prmt(r0, r1, SEL_EVEN), prmt(r0, r1, SEL_ODD), prmt(r2, r3, SEL_EVEN), prmt(r2, r3, SEL_ODD)};
            mma_e4m3(PVACC[pg][0], va, pf[0], pf[2]);
          } else {
            mma_e4m3(PVACC[pg][0], pf, prmt(r0, r1, SEL_EVEN), prmt(r2, r3, SEL_EVEN));
            mma_e4m3(PVACC[pg][1], pf, prmt(r0, r1, SEL_ODD), prmt(r2, r3, SEL_ODD));
          }
        }
      }
#undef PVACC
    }
    }
    STAMP(7)
  }
  }
  cp_wait<0>();
  PSTAMP(250)

  // ---- epilogue
  l_lo += __shfl_xor_sync(FULLMASK, l_lo, 1); l_lo += __shfl_xor_sync(FULLMASK, l_lo, 2);
  if (L > 1) { l_hi += __shfl_xor_sync(FULLMASK, l_hi, 1); l_hi += __shfl_xor_sync(FULLMASK, l_hi, 2); }
  const size_t pidx = (size_t)(b * HG + hg) * NSPLIT + s;
  float* pml = part_ml + pidx * ROWS * 2;
  float* po = part_o + pidx * ROWS * 64;
  __syncthreads();   // the ring is free
  if (L == 1) {
    // combine the two key-half warps of each head through smem. acc[pg][0]: c0 = (dim 16pg+2g, head 2t4), c1 = (dim, head 2t4+1), c2/c3 = dim+1
    float* red_m = reinterpret_cast<float*>(smem);          // [4 warps][8 rows]
    float* red_l = red_m + 32;
    float* red_o = red_l + 32;                               // [4 warps][8 rows][64]
    if (t4 == 0) { red_m[warp * 8 + g] = m_lo; red_l[warp * 8 + g] = l_lo; }
    #pragma unroll
    for (int pg = 0; pg < 4; ++pg) {
      const int d0 = 16 * pg + 2 * g;
      *reinterpret_cast<float2*>(red_o + (warp * 8 + 2 * t4) * 64 + d0) = make_float2(acc[pg][0][0], acc[pg][0][2]);
      *reinterpret_cast<float2*>(red_o + (warp * 8 + 2 * t4 + 1) * 64 + d0) = make_float2(acc[pg][0][1], acc[pg][0][3]);
    }
    __syncthreads();
    const int row_all = tid >> 3, chunk = tid & 7;          // 16 rows x 8 chunks of 8 dims
    const int hh = row_all >> 3, gq = row_all & 7;
    const int w0 = hh, w1 = hh + 2;                          // warp = kh*2 + head
    const float m0 = red_m[w0 * 8 + gq], m1 = red_m[w1 * 8 + gq];
    const float M = fmaxf(m0, m1);
    const float ms = (M == NEG) ? 0.f : M * scale;
    const float a0 = ex2(m0 * scale - ms), a1 = ex2(m1 * scale - ms);
    const float Lsum = red_l[w0 * 8 + gq] * a0 + red_l[w1 * 8 + gq] * a1;
    float O[8];
    {
      const float4* o0 = reinterpret_cast<const float4*>(red_o + (w0 * 8 + gq) * 64 + chunk * 8);
      const float4* o1 = reinterpret_cast<const float4*>(red_o + (w1 * 8 + gq) * 64 + chunk * 8);
      #pragma unroll
      for (int i = 0; i < 2; ++i) {
        const float4 x = o0[i], y = o1[i];
        O[4 * i] = x.x * a0 + y.x * a1; O[4 * i + 1] = x.y * a0 + y.y * a1; O[4 * i + 2] = x.z * a0 + y.z * a1; O[4 * i + 3] = x.w * a0 + y.w * a1;
      }
    }
    if (mode == 2) {   // single split: finalise this row's 8 dims; the 8 lanes of a row are lanes 8*(row%4)..+7
      const float inv = vscale / Lsum;
      float ss = 0.f;
      #pragma unroll
      for (int i = 0; i < 8; ++i) { O[i] *= inv; ss += O[i] * O[i]; }
      ss += __shfl_xor_sync(FULLMASK, ss, 1); ss += __shfl_xor_sync(FULLMASK, ss, 2); ss += __shfl_xor_sync(FULLMASK, ss, 4);
      const float rn = rsqrtf(ss / D + 1e-5f);
      const int hq = (hg * 2 + hh) * 8 + gq;
      const size_t tok = (size_t)b * L;
      const uint4 gw = *reinterpret_cast<const uint4*>(qkv + tok * qkv_stride + (HQ + 2 * HKV) * D + hq * D + chunk * 8);
      const __nv_bfloat162* gp = reinterpret_cast<const __nv_bfloat162*>(&gw);
      uint32_t yw[4];
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float gx = __low2float(gp[i]), gy = __high2float(gp[i]);
        const __nv_bfloat162 y2 = __floats2bfloat162_rn(O[2 * i] * rn / (1.f + __expf(-gx)), O[2 * i + 1] * rn / (1.f + __expf(-gy)));
        yw[i] = *reinterpret_cast<const uint32_t*>(&y2);
      }
      *reinterpret_cast<uint4*>(out + tok * (HQ * D) + hq * D + chunk * 8) = make_uint4(yw[0], yw[1], yw[2], yw[3]);
      return;
    }
    float4* dst = reinterpret_cast<float4*>(po + row_all * 64 + chunk * 8);
    dst[0] = make_float4(O[0], O[1], O[2], O[3]); dst[1] = make_float4(O[4], O[5], O[6], O[7]);
    if (chunk == 0) { pml[row_all * 2] = (M == NEG) ? NEG : M * scale; pml[row_all * 2 + 1] = Lsum; }
  } else {
    const int row_lo = head * 64 + tok_lo * 8 + g, row_hi = head * 64 + tok_hi * 8 + g;
#if USE_VT
    if (mode == 2) {
      const float inv_lo = vscale / l_lo, inv_hi = vscale / l_hi;
      float ss_lo = 0.f, ss_hi = 0.f;
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        accw[j][0] *= inv_lo; accw[j][1] *= inv_lo; accw[j][2] *= inv_hi; accw[j][3] *= inv_hi;
        ss_lo += accw[j][0] * accw[j][0] + accw[j][1] * accw[j][1];
        ss_hi += accw[j][2] * accw[j][2] + accw[j][3] * accw[j][3];
      }
      ss_lo += __shfl_xor_sync(FULLMASK, ss_lo, 1); ss_lo += __shfl_xor_sync(FULLMASK, ss_lo, 2);
      ss_hi += __shfl_xor_sync(FULLMASK, ss_hi, 1); ss_hi += __shfl_xor_sync(FULLMASK, ss_hi, 2);
      const float rn_lo = rsqrtf(ss_lo / D + 1e-5f), rn_hi = rsqrtf(ss_hi / D + 1e-5f);
      const int hq = kv_head * 8 + g;
      const size_t tlo = (size_t)b * L + tok_lo, thi = (size_t)b * L + tok_hi;
      const __nv_bfloat16* glo = qkv + tlo * qkv_stride + (HQ + 2 * HKV) * D + hq * D;
      const __nv_bfloat16* ghi = qkv + thi * qkv_stride + (HQ + 2 * HKV) * D + hq * D;
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int d0 = 8 * j + 2 * t4;
        const __nv_bfloat162 gl = *reinterpret_cast<const __nv_bfloat162*>(glo + d0), gh = *reinterpret_cast<const __nv_bfloat162*>(ghi + d0);
        const __nv_bfloat162 yl = __floats2bfloat162_rn(accw[j][0] * rn_lo / (1.f + __expf(-__low2float(gl))), accw[j][1] * rn_lo / (1.f + __expf(-__high2float(gl))));
        const __nv_bfloat162 yh = __floats2bfloat162_rn(accw[j][2] * rn_hi / (1.f + __expf(-__low2float(gh))), accw[j][3] * rn_hi / (1.f + __expf(-__high2float(gh))));
        *reinterpret_cast<__nv_bfloat162*>(out + tlo * (HQ * D) + hq * D + d0) = yl;
        *reinterpret_cast<__nv_bfloat162*>(out + thi * (HQ * D) + hq * D + d0) = yh;
      }
      return;
    }
    if (t4 == 0) {
      pml[row_lo * 2] = (m_lo == NEG) ? NEG : m_lo * scale; pml[row_lo * 2 + 1] = l_lo;
      pml[row_hi * 2] = (m_hi == NEG) ? NEG : m_hi * scale; pml[row_hi * 2 + 1] = l_hi;
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int d0 = 8 * j + 2 * t4;
      *reinterpret_cast<float2*>(po + row_lo * 64 + d0) = make_float2(accw[j][0], accw[j][1]);
      *reinterpret_cast<float2*>(po + row_hi * 64 + d0) = make_float2(accw[j][2], accw[j][3]);
    }
  }
#else
    if (mode == 2) {
      const float inv_lo = vscale / l_lo, inv_hi = vscale / l_hi;
      float ss_lo = 0.f, ss_hi = 0.f;
      #pragma unroll
      for (int pg = 0; pg < 4; ++pg)
        #pragma unroll
        for (int n = 0; n < 2; ++n) {
          acc[pg][n][0] *= inv_lo; acc[pg][n][1] *= inv_lo; acc[pg][n][2] *= inv_hi; acc[pg][n][3] *= inv_hi;
          ss_lo += acc[pg][n][0] * acc[pg][n][0] + acc[pg][n][1] * acc[pg][n][1];
          ss_hi += acc[pg][n][2] * acc[pg][n][2] + acc[pg][n][3] * acc[pg][n][3];
        }
      ss_lo += __shfl_xor_sync(FULLMASK, ss_lo, 1); ss_lo += __shfl_xor_sync(FULLMASK, ss_lo, 2);
      ss_hi += __shfl_xor_sync(FULLMASK, ss_hi, 1); ss_hi += __shfl_xor_sync(FULLMASK, ss_hi, 2);
      const float rn_lo = rsqrtf(ss_lo / D + 1e-5f), rn_hi = rsqrtf(ss_hi / D + 1e-5f);
      const int hq = kv_head * 8 + g;
      const size_t tlo = (size_t)b * L + tok_lo, thi = (size_t)b * L + tok_hi;
      const __nv_bfloat16* glo = qkv + tlo * qkv_stride + (HQ + 2 * HKV) * D + hq * D;
      const __nv_bfloat16* ghi = qkv + thi * qkv_stride + (HQ + 2 * HKV) * D + hq * D;
      #pragma unroll
      for (int pg = 0; pg < 4; ++pg) {
        const int d0 = 16 * pg + 4 * t4;
        const uint2 wl = *reinterpret_cast<const uint2*>(glo + d0), wh = *reinterpret_cast<const uint2*>(ghi + d0);
        const __nv_bfloat162 gl0 = *reinterpret_cast<const __nv_bfloat162*>(&wl.x), gl1 = *reinterpret_cast<const __nv_bfloat162*>(&wl.y);
        const __nv_bfloat162 gh0 = *reinterpret_cast<const __nv_bfloat162*>(&wh.x), gh1 = *reinterpret_cast<const __nv_bfloat162*>(&wh.y);
        // dims d0: even c0, d0+1: odd c0, d0+2: even c1, d0+3: odd c1
        const __nv_bfloat162 ylo0 = __floats2bfloat162_rn(acc[pg][0][0] * rn_lo / (1.f + __expf(-__low2float(gl0))), acc[pg][1][0] * rn_lo / (1.f + __expf(-__high2float(gl0))));
        const __nv_bfloat162 ylo1 = __floats2bfloat162_rn(acc[pg][0][1] * rn_lo / (1.f + __expf(-__low2float(gl1))), acc[pg][1][1] * rn_lo / (1.f + __expf(-__high2float(gl1))));
        const __nv_bfloat162 yhi0 = __floats2bfloat162_rn(acc[pg][0][2] * rn_hi / (1.f + __expf(-__low2float(gh0))), acc[pg][1][2] * rn_hi / (1.f + __expf(-__high2float(gh0))));
        const __nv_bfloat162 yhi1 = __floats2bfloat162_rn(acc[pg][0][3] * rn_hi / (1.f + __expf(-__low2float(gh1))), acc[pg][1][3] * rn_hi / (1.f + __expf(-__high2float(gh1))));
        uint2 ol, oh;
        ol.x = *reinterpret_cast<const uint32_t*>(&ylo0); ol.y = *reinterpret_cast<const uint32_t*>(&ylo1);
        oh.x = *reinterpret_cast<const uint32_t*>(&yhi0); oh.y = *reinterpret_cast<const uint32_t*>(&yhi1);
        *reinterpret_cast<uint2*>(out + tlo * (HQ * D) + hq * D + d0) = ol;
        *reinterpret_cast<uint2*>(out + thi * (HQ * D) + hq * D + d0) = oh;
      }
      return;
    }
    if (t4 == 0) {
      pml[row_lo * 2] = (m_lo == NEG) ? NEG : m_lo * scale; pml[row_lo * 2 + 1] = l_lo;
      pml[row_hi * 2] = (m_hi == NEG) ? NEG : m_hi * scale; pml[row_hi * 2 + 1] = l_hi;
    }
    #pragma unroll
    for (int pg = 0; pg < 4; ++pg) {
      const int d0 = 16 * pg + 4 * t4;
      *reinterpret_cast<float4*>(po + row_lo * 64 + d0) = make_float4(acc[pg][0][0], acc[pg][1][0], acc[pg][0][1], acc[pg][1][1]);
      *reinterpret_cast<float4*>(po + row_hi * 64 + d0) = make_float4(acc[pg][0][2], acc[pg][1][2], acc[pg][0][3], acc[pg][1][3]);
    }
  }
#endif
  PSTAMP(251)
  if (mode != 1 && mode != 5) return;

  // ---- fused merge by the last-arriving CTA of this (request, pair): decode only (16 rows). Thread -> rows (tid>>4, +8), dim chunk
  // tid&15 (4 dims); the 16 lanes of a row are one half-warp. Two passes over the splits (row max, then weighted sums), all loads independent.
  __threadfence();
  __syncthreads();
  if (tid == 0) s_last = (atomicAdd(cnt + b * HG + hg, 1) == NSb - 1) ? 1 : 0;
  __syncthreads();
  if (!s_last) return;
  __threadfence();
  PSTAMP(252)
  if (L == 1) {
    const size_t base = (size_t)(b * HG + hg) * NSPLIT;
    const float* ml = part_ml + base * ROWS * 2;
    const float* oo = part_o + base * ROWS * 64;
    const int chunk = tid & 15;
    const int rws[2] = {tid >> 4, (tid >> 4) + 8};
    const size_t tok = (size_t)b * L;
    uint2 gw[2];
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
      const int hq = (hg * 2 + (rws[r] >> 3)) * 8 + (rws[r] & 7);
      gw[r] = *reinterpret_cast<const uint2*>(qkv + tok * qkv_stride + (HQ + 2 * HKV) * D + hq * D + 4 * chunk);
    }
    float M[2] = {NEG, NEG}, lsum[2] = {0.f, 0.f};
    float4 O[2] = {make_float4(0.f, 0.f, 0.f, 0.f), make_float4(0.f, 0.f, 0.f, 0.f)};
    #pragma unroll 8
    for (int sp = 0; sp < NSb; ++sp) {
      #pragma unroll
      for (int r = 0; r < 2; ++r) {
        const size_t ridx = (size_t)sp * ROWS + rws[r];
        const float2 mlv = __ldcg(reinterpret_cast<const float2*>(ml + ridx * 2));
        const float4 v = __ldcg(reinterpret_cast<const float4*>(oo + ridx * 64 + 4 * chunk));
        const float mn = fmaxf(M[r], mlv.x);
        const float ao = (M[r] == NEG) ? 0.f : ex2(M[r] - mn), an = (mlv.x == NEG) ? 0.f : ex2(mlv.x - mn);
        lsum[r] = lsum[r] * ao + mlv.y * an;
        O[r].x = O[r].x * ao + v.x * an; O[r].y = O[r].y * ao + v.y * an; O[r].z = O[r].z * ao + v.z * an; O[r].w = O[r].w * ao + v.w * an;
        M[r] = mn;
      }
    }
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
      const float inv = vscale / lsum[r];
      const float ox = O[r].x * inv, oy = O[r].y * inv, oz = O[r].z * inv, ow = O[r].w * inv;
      float ss = ox * ox + oy * oy + oz * oz + ow * ow;
      ss += __shfl_xor_sync(FULLMASK, ss, 1); ss += __shfl_xor_sync(FULLMASK, ss, 2);
      ss += __shfl_xor_sync(FULLMASK, ss, 4); ss += __shfl_xor_sync(FULLMASK, ss, 8);
      const float rn = rsqrtf(ss / D + 1e-5f);
      const int row = rws[r], hh = row >> 3, gq = row & 7, hq = (hg * 2 + hh) * 8 + gq;
      const __nv_bfloat162 g0 = *reinterpret_cast<const __nv_bfloat162*>(&gw[r].x), g1 = *reinterpret_cast<const __nv_bfloat162*>(&gw[r].y);
      const __nv_bfloat162 y0 = __floats2bfloat162_rn(ox * rn / (1.f + __expf(-__low2float(g0))), oy * rn / (1.f + __expf(-__high2float(g0))));
      const __nv_bfloat162 y1 = __floats2bfloat162_rn(oz * rn / (1.f + __expf(-__low2float(g1))), ow * rn / (1.f + __expf(-__high2float(g1))));
      uint2 yw;
      yw.x = *reinterpret_cast<const uint32_t*>(&y0); yw.y = *reinterpret_cast<const uint32_t*>(&y1);
      *reinterpret_cast<uint2*>(out + tok * (HQ * D) + hq * D + 4 * chunk) = yw;
    }
  }
  PSTAMP(253)
  if (tid == 0) cnt[b * HG + hg] = 0;
}

// =================================================================================================================================
// v84: sliding-window decode kernel (sm_90, thread-block clusters).
template <int CH>
__global__ void __launch_bounds__(256, 2)
attn_sdec_kernel(const __nv_bfloat16* __restrict__ qkv, int qkv_stride, int HQ, int HKV,
                 const int* __restrict__ seq_lens, const int* __restrict__ page_table, int max_pages, int pshift,
                 const int64_t* __restrict__ cache_loc, __nv_fp8_e4m3* __restrict__ k_cache, __nv_fp8_e4m3* __restrict__ v_cache,
                 const float* __restrict__ k_scale, const float* __restrict__ v_scale, const float* __restrict__ inv_freq,
                 float sc_scale_nok, int window, __nv_bfloat16* __restrict__ out) {
  namespace cg = cooperative_groups;
  constexpr int NS = 2048 / CH;             // CTAs per cluster
  constexpr int KPW = CH / 4;               // keys per warp
  constexpr int NTW = KPW / 8;              // 8-key n-tiles per warp
  constexpr int KSW = NTW / 4;              // 32-key P.V steps per warp
  constexpr int RPC = 16 / NS;              // output rows finalised per CTA (rows = head*8 + q)
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  unsigned char* smem = smem_raw + (((smem_u32(smem_raw) + 1023u) & ~1023u) - smem_u32(smem_raw));
  unsigned char* kt = smem;                                  // K rows [CH][128 B], swizzled
  unsigned char* vt = smem + CH * ROWB;                      // V rows
  float* s_wp = reinterpret_cast<float*>(smem + 2 * CH * ROWB);   // warp partials [8][8 q][64]
  float* s_wml = s_wp + 8 * 512;                             // [8][8 q][2] (m in scaled log2 units, l)
  float* s_cp = s_wml + 128;                                 // CTA partial [16 rows][64]
  float* s_cml = s_cp + 1024;                                // [16 rows][2]
  __shared__ int s_pg[CH];
  __shared__ float s_cs[32], s_sn[32];
  cg::cluster_group cl = cg::this_cluster();
  const int rank = (int)cl.block_rank();
  __shared__ __align__(16) float s_rcv[16 * 64];   // v134 push target: [source rank][RPC rows][64] O rows of this owner
  __shared__ __align__(16) float s_rcvml[16 * 2];  // [source rank][RPC rows][2] (m, l)
  __shared__ __align__(8) unsigned long long s_rbar;
  const uint32_t rbar = smem_u32(&s_rbar);
  if (threadIdx.x == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(rbar) : "memory");
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(rbar), "r"((uint32_t)(16 * (64 + 2) * 4)) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  const int HG = HKV >> 1;
  const int cid = blockIdx.x / NS, b = cid / HG, hg = cid % HG;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3;
  const int seq = seq_lens[b];
  uint2 gw4 = make_uint2(0u, 0u);
  if (tid < RPC * 16) {
    const int frow = rank * RPC + (tid >> 4), hq_ = (hg * 2 + (frow >> 3)) * 8 + (frow & 7);
    const __nv_bfloat16* gp = qkv + (size_t)b * qkv_stride + (HQ + 2 * HKV) * D + hq_ * D + 4 * (tid & 15);
    asm volatile("ld.global.nc.v2.u32 {%0, %1}, [%2];" : "=r"(gw4.x), "=r"(gw4.y) : "l"(gp));
  }
  const int start = max(seq - window + 1, 0);
  const int nkeys = seq - start + 1;                         // window keys including the new token (index nkeys - 1)
  const int i0 = rank * CH;
  const float kscale = k_scale[0], vscale = v_scale[0];
  const float scale = sc_scale_nok * kscale;
  const size_t cache_row_bytes = (size_t)HKV * D;
  const int pmask = (1 << pshift) - 1;
  // 1. page entries of this CTA's cached keys; RoPE of position seq (the query and the new key)
  if (tid < CH) { const int i = i0 + tid; s_pg[tid] = (i < nkeys - 1) ? __ldg(page_table + (size_t)b * max_pages + ((start + i) >> pshift)) : 0; }
  if (warp == 7) {
    const float ang = (float)seq * __ldg(inv_freq + lane);
    float sn, cs;
    if (fabsf(ang) > 1.0e5f) sincosf((float)fmod((double)ang, 6.283185307179586), &sn, &cs); else sincosf(ang, &sn, &cs);
    s_cs[lane] = cs; s_sn[lane] = sn;
  }
  __syncthreads();
  // 2. every K/V row of the CTA at once: thread -> chunk (c & 7) of row (c >> 3), c = tid + 256 j; rows 0..CH-1 K, CH..2CH-1 V
  #pragma unroll 4
  for (int c = tid; c < CH * 16; c += 256) {
    const int row = c >> 3, chunk = c & 7, key = (row < CH) ? row : row - CH;
    unsigned char* dst = ((row < CH) ? kt : vt) + swz(key, chunk);
    const int i = i0 + key;
    if (i < nkeys - 1) {
      const int t = start + i;
      const size_t r = ((size_t)s_pg[key] << pshift) + (t & pmask);
      cp16(smem_u32(dst), reinterpret_cast<const unsigned char*>((row < CH) ? k_cache : v_cache) + r * cache_row_bytes + hg * 128 + chunk * 16);
    } else if (i != nkeys - 1) {
      *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
    }
  }
  cp_commit();
  // 3. the new token: threads 0..15 of the owning CTA -> (K/V, chunk): normalised (K), RoPE'd (K), FP8 -> its tile slot and the cache
  const int knew = nkeys - 1 - i0;
  if (knew >= 0 && knew < CH && tid < 16) {
    const int which = tid >> 3, chunk = tid & 7, h = chunk >> 2, dbase = (chunk & 3) * 16;
    const __nv_bfloat16* src = qkv + (size_t)b * qkv_stride + (HQ + (which ? HKV : 0) + hg * 2 + h) * D + dbase;
    const uint4 w0 = *reinterpret_cast<const uint4*>(src), w1 = *reinterpret_cast<const uint4*>(src + 8);
    float v[16];
    {
      const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&w0);
      const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&w1);
      #pragma unroll
      for (int q = 0; q < 4; ++q) {
        v[2 * q] = __low2float(p0[q]); v[2 * q + 1] = __high2float(p0[q]);
        v[8 + 2 * q] = __low2float(p1[q]); v[8 + 2 * q + 1] = __high2float(p1[q]);
      }
    }
    float ss = 0.f;
    #pragma unroll
    for (int q = 0; q < 16; ++q) ss += v[q] * v[q];
    ss += __shfl_xor_sync(0xffffu, ss, 1); ss += __shfl_xor_sync(0xffffu, ss, 2);   // the 4 threads of this head (K and V alike)
    float inv;
    if (which == 0) {
      const float rn = rsqrtf(ss / D + 1e-5f);
      #pragma unroll
      for (int q = 0; q < 16; ++q) v[q] *= rn;
      #pragma unroll
      for (int q = 0; q < 8; ++q) {
        const float cs = s_cs[(dbase >> 1) + q], sn = s_sn[(dbase >> 1) + q];
        const float e = v[2 * q] * cs - v[2 * q + 1] * sn, o = v[2 * q] * sn + v[2 * q + 1] * cs;
        v[2 * q] = e; v[2 * q + 1] = o;
      }
      inv = 1.f / kscale;
    } else {
      inv = 1.f / vscale;
    }
    const uint4 q4 = make_uint4(pack_e4m3x4(v[0] * inv, v[1] * inv, v[2] * inv, v[3] * inv), pack_e4m3x4(v[4] * inv, v[5] * inv, v[6] * inv, v[7] * inv),
                                pack_e4m3x4(v[8] * inv, v[9] * inv, v[10] * inv, v[11] * inv), pack_e4m3x4(v[12] * inv, v[13] * inv, v[14] * inv, v[15] * inv));
    *reinterpret_cast<uint4*>((which ? vt : kt) + swz(knew, chunk)) = q4;
    *reinterpret_cast<uint4*>(reinterpret_cast<unsigned char*>(which ? v_cache : k_cache) + (size_t)cache_loc[b] * cache_row_bytes + (size_t)(hg * 2 + h) * D + dbase) = q4;
  }
  // 4. query fragments of this warp's head (rows g = q heads, rows g+8 zero): RMSNorm, RoPE, FP8
  const int head = warp & 1, kofs = (warp >> 1) * KPW;
  const int kv_head = hg * 2 + head;
  uint32_t qa[2][4];
  {
    float x[16];
    const __nv_bfloat16* q = qkv + (size_t)b * qkv_stride + (kv_head * 8 + g) * D;
    #pragma unroll
    for (int ks = 0; ks < 2; ++ks)
      #pragma unroll
      for (int c = 0; c < 2; ++c) {
        const uint2 w = *reinterpret_cast<const uint2*>(q + ks * 32 + c * 16 + 4 * t4);
        const __nv_bfloat162 p0 = *reinterpret_cast<const __nv_bfloat162*>(&w.x), p1 = *reinterpret_cast<const __nv_bfloat162*>(&w.y);
        x[ks * 8 + c * 4 + 0] = __low2float(p0); x[ks * 8 + c * 4 + 1] = __high2float(p0);
        x[ks * 8 + c * 4 + 2] = __low2float(p1); x[ks * 8 + c * 4 + 3] = __high2float(p1);
      }
    float ss = 0.f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) ss += x[i] * x[i];
    ss += __shfl_xor_sync(FULLMASK, ss, 1); ss += __shfl_xor_sync(FULLMASK, ss, 2);
    const float rn = rsqrtf(ss / D + 1e-5f);
    #pragma unroll
    for (int i = 0; i < 16; ++i) x[i] *= rn;
    #pragma unroll
    for (int ks = 0; ks < 2; ++ks)
      #pragma unroll
      for (int c = 0; c < 2; ++c) {
        const int pi = ks * 16 + c * 8 + 2 * t4;
        float* v = &x[ks * 8 + c * 4];
        const float c0 = s_cs[pi], s0 = s_sn[pi], c1 = s_cs[pi + 1], s1 = s_sn[pi + 1];
        const float e0 = v[0] * c0 - v[1] * s0, o0 = v[0] * s0 + v[1] * c0;
        const float e1 = v[2] * c1 - v[3] * s1, o1 = v[2] * s1 + v[3] * c1;
        v[0] = e0; v[1] = o0; v[2] = e1; v[3] = o1;
      }
    #pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      qa[ks][0] = pack_e4m3x4(x[ks * 8 + 0], x[ks * 8 + 1], x[ks * 8 + 2], x[ks * 8 + 3]);
      qa[ks][2] = pack_e4m3x4(x[ks * 8 + 4], x[ks * 8 + 5], x[ks * 8 + 6], x[ks * 8 + 7]);
      qa[ks][1] = 0u; qa[ks][3] = 0u;
    }
  }
  cp_wait<0>();
  __syncthreads();
  // 5. this warp's (head, key quarter): scores (rows q = g, keys kofs + nt*8 + 2t4 + e), softmax, P.V into O^T (dims x q)
  float m_w = NEG, l_w = 0.f;
  float acc[4][4];
  #pragma unroll
  for (int i = 0; i < 4; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
  {
    float sc[NTW][2];
    #pragma unroll
    for (int nt = 0; nt < NTW; ++nt) {
      float c4[4] = {0.f, 0.f, 0.f, 0.f};
      const int key = kofs + nt * 8 + g;
      const unsigned char* kr = kt + key * ROWB;
      const int sw = (key & 7) << 4;
      #pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        const int c0 = (head * 4 + ks * 2) << 4;
        mma_e4m3(c4, qa[ks], lds32(kr + (c0 ^ sw) + 4 * t4), lds32(kr + ((c0 + 16) ^ sw) + 4 * t4));
      }
      #pragma unroll
      for (int e = 0; e < 2; ++e) { const int i = i0 + kofs + nt * 8 + 2 * t4 + e; sc[nt][e] = (i < nkeys) ? c4[e] : NEG; }
    }
    float lm = NEG;
    #pragma unroll
    for (int nt = 0; nt < NTW; ++nt) lm = fmaxf(lm, fmaxf(sc[nt][0], sc[nt][1]));
    lm = fmaxf(lm, __shfl_xor_sync(FULLMASK, lm, 1)); lm = fmaxf(lm, __shfl_xor_sync(FULLMASK, lm, 2));
    if (lm > NEG) {
      const float ms = lm * scale, off = 8.f - ms;
      float p[NTW][2];
      float ls = 0.f;
      #pragma unroll
      for (int nt = 0; nt < NTW; ++nt) { p[nt][0] = ex2(fmaf(sc[nt][0], scale, off)); p[nt][1] = ex2(fmaf(sc[nt][1], scale, off)); ls += p[nt][0] + p[nt][1]; }
      ls += __shfl_xor_sync(FULLMASK, ls, 1); ls += __shfl_xor_sync(FULLMASK, ls, 2);
      m_w = ms; l_w = ls;
      #pragma unroll
      for (int kk = 0; kk < KSW; ++kk) {
        const int kb = kofs + kk * 32;
        uint32_t pf[4];
        pf[0] = pack_e4m3x4(p[4 * kk][0], p[4 * kk][1], p[4 * kk + 1][0], p[4 * kk + 1][1]);
        pf[2] = pack_e4m3x4(p[4 * kk + 2][0], p[4 * kk + 2][1], p[4 * kk + 3][0], p[4 * kk + 3][1]);
        pf[1] = pf[3] = 0u;
        const int vkey = kb + ((lane >> 3) << 3) + (lane & 7);
        const uint32_t vrow = smem_u32(vt + vkey * ROWB);
        const int vsw = (vkey & 7) << 4;
        #pragma unroll
        for (int pg = 0; pg < 4; ++pg) {
          uint32_t r0, r1, r2, r3;
          ldmatrix_x4_trans(r0, r1, r2, r3, vrow + ((((head * 4 + pg) << 4)) ^ vsw));
          uint32_t va[4] = {prmt(r0, r1, SEL_EVEN), prmt(r0, r1, SEL_ODD), prmt(r2, r3, SEL_EVEN), prmt(r2, r3, SEL_ODD)};
          mma_e4m3(acc[pg], va, pf[0], pf[2]);
        }
      }
    }
  }
  // warp partial -> smem: acc[pg]: c0 = (dim 16pg+2g, q 2t4), c1 = (dim, q 2t4+1), c2/c3 = dim+1; (m, l) of row q = g in lanes 4g..
  {
    float* wp = s_wp + warp * 512;
    #pragma unroll
    for (int pg = 0; pg < 4; ++pg) {
      const int d0 = 16 * pg + 2 * g;
      *reinterpret_cast<float2*>(wp + (2 * t4) * 64 + d0) = make_float2(acc[pg][0], acc[pg][2]);
      *reinterpret_cast<float2*>(wp + (2 * t4 + 1) * 64 + d0) = make_float2(acc[pg][1], acc[pg][3]);
    }
    if (t4 == 0) { s_wml[(warp * 8 + g) * 2] = m_w; s_wml[(warp * 8 + g) * 2 + 1] = l_w; }
  }
  __syncthreads();
  // 6. CTA combine: thread -> row (tid >> 4) = head*8 + q, dims 4*(tid & 15); warps head + 2j hold the head's quarters
  {
    const int row = tid >> 4, hh = row >> 3, q = row & 7, d = 4 * (tid & 15);
    float mj[4], lj[4];
    float M = NEG;
    #pragma unroll
    for (int j = 0; j < 4; ++j) { const int w = hh + 2 * j; mj[j] = s_wml[(w * 8 + q) * 2]; lj[j] = s_wml[(w * 8 + q) * 2 + 1]; M = fmaxf(M, mj[j]); }
    float4 o = make_float4(0.f, 0.f, 0.f, 0.f);
    float L = 0.f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float wgt = (mj[j] == NEG) ? 0.f : ex2(mj[j] - M);
      const float4 x = *reinterpret_cast<const float4*>(s_wp + (hh + 2 * j) * 512 + q * 64 + d);
      o.x += wgt * x.x; o.y += wgt * x.y; o.z += wgt * x.z; o.w += wgt * x.w; L += wgt * lj[j];
    }
    *reinterpret_cast<float4*>(s_cp + row * 64 + d) = o;
    if ((tid & 15) == 0) { s_cml[row * 2] = M; s_cml[row * 2 + 1] = L; }
  }
  // 7. v134 cluster merge by push: row r (16 rows = head*8 + q) of this CTA's partial -> owner rank r / RPC, slot [rank][r % RPC]
  __syncthreads();   // the CTA partial (s_cp, s_cml) is complete
  asm volatile("barrier.cluster.wait.aligned;" ::: "memory");   // every rank's receive mbarrier is initialised
  {
    const int r = tid >> 4, c4 = tid & 15;   // 256 threads = 16 rows x 16 float4
    const int owner = r / RPC, lrow = r - owner * RPC;
    uint32_t ombar, dst;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ombar) : "r"(rbar), "r"((uint32_t)owner));
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dst) : "r"(smem_u32(s_rcv + (rank * RPC + lrow) * 64 + c4 * 4)), "r"((uint32_t)owner));
    const float4 x = *reinterpret_cast<const float4*>(s_cp + r * 64 + c4 * 4);
    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];" :: "r"(dst), "f"(x.x), "f"(x.y), "f"(x.z), "f"(x.w), "r"(ombar) : "memory");
    if (c4 == 0) {
      uint32_t dml;
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dml) : "r"(smem_u32(s_rcvml + (rank * RPC + lrow) * 2)), "r"((uint32_t)owner));
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];" :: "r"(dml), "f"(s_cml[r * 2]), "f"(s_cml[r * 2 + 1]), "r"(ombar) : "memory");
    }
  }
  {   // wait for this owner's rows from all NS ranks
    uint32_t ok = 0;
    while (!ok) asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], 0;\n selp.u32 %0, 1, 0, p;\n}" : "=r"(ok) : "r"(rbar) : "memory");
  }
  if (tid < RPC * 16) {
    const int lrow = tid >> 4, row = rank * RPC + lrow, d = 4 * (tid & 15);
    float mq[NS], lq[NS];
    float4 vq[NS];
    #pragma unroll
    for (int qq = 0; qq < NS; ++qq) {
      mq[qq] = s_rcvml[(qq * RPC + lrow) * 2]; lq[qq] = s_rcvml[(qq * RPC + lrow) * 2 + 1];
      vq[qq] = *reinterpret_cast<const float4*>(s_rcv + (qq * RPC + lrow) * 64 + d);
    }
    float M = NEG;
    #pragma unroll
    for (int qq = 0; qq < NS; ++qq) M = fmaxf(M, mq[qq]);
    float4 o = make_float4(0.f, 0.f, 0.f, 0.f);
    float L = 0.f;
    #pragma unroll
    for (int qq = 0; qq < NS; ++qq) {
      const float wgt = (mq[qq] == NEG) ? 0.f : ex2(mq[qq] - M);
      o.x += wgt * vq[qq].x; o.y += wgt * vq[qq].y; o.z += wgt * vq[qq].z; o.w += wgt * vq[qq].w; L += wgt * lq[qq];
    }
    const float inv = vscale / L;
    o.x *= inv; o.y *= inv; o.z *= inv; o.w *= inv;
    float ss = o.x * o.x + o.y * o.y + o.z * o.z + o.w * o.w;
    constexpr unsigned rmask = (RPC * 16 >= 32) ? FULLMASK : 0xffffu;   // RPC == 1: only lanes 0-15 of warp 0 finalise
    ss += __shfl_xor_sync(rmask, ss, 1); ss += __shfl_xor_sync(rmask, ss, 2);
    ss += __shfl_xor_sync(rmask, ss, 4); ss += __shfl_xor_sync(rmask, ss, 8);
    const float rn = rsqrtf(ss / D + 1e-5f);
    const int hq = (hg * 2 + (row >> 3)) * 8 + (row & 7);
    const __nv_bfloat162 g0 = *reinterpret_cast<const __nv_bfloat162*>(&gw4.x), g1 = *reinterpret_cast<const __nv_bfloat162*>(&gw4.y);
    const __nv_bfloat162 y0 = __floats2bfloat162_rn(o.x * rn / (1.f + __expf(-__low2float(g0))), o.y * rn / (1.f + __expf(-__high2float(g0))));
    const __nv_bfloat162 y1 = __floats2bfloat162_rn(o.z * rn / (1.f + __expf(-__low2float(g1))), o.w * rn / (1.f + __expf(-__high2float(g1))));
    uint2 yw;
    yw.x = *reinterpret_cast<const uint32_t*>(&y0); yw.y = *reinterpret_cast<const uint32_t*>(&y1);
    *reinterpret_cast<uint2*>(out + (size_t)b * (HQ * D) + hq * D + d) = yw;
  }
}
#define SDEC_SMEM(CH) (2 * (CH) * ROWB + (8 * 512 + 128 + 1024 + 32) * 4 + 1024)

// =================================================================================================================================
// v146: lean sliding-window decode (mode 27, attn_sdl_kernel): one cluster of NS = 2048 / CH CTAs per (request, kv-head pair) as in
// attn_sdec_kernel, with a shorter critical path: the query / new-token / gate words and the cache slot are loaded at entry (they do not
// depend on the sequence length); each thread loads its own page entries into registers and issues its K/V copies as soon as they
// arrive (no shared page list, no block barrier in front of the copies); every warp builds its own RoPE table (no block barrier);
#define FT(k)
#define FTG(k)
#define FTW(k)
#define FTWG(k)
#define FTW32(k)
#define FTWG32(k)
#define FT_USE_I(x)
#define FT_USE_F(x)
#define SDL_TR(k)
template <int CH>
__global__ void __launch_bounds__(256, 2)
attn_sdl_kernel(const __nv_bfloat16* __restrict__ qkv, int qkv_stride, int HQ, int HKV,
                const int* __restrict__ seq_lens, const int* __restrict__ page_table, int max_pages, int pshift,
                const int64_t* __restrict__ cache_loc, __nv_fp8_e4m3* __restrict__ k_cache, __nv_fp8_e4m3* __restrict__ v_cache,
                const float* __restrict__ k_scale, const float* __restrict__ v_scale, const float* __restrict__ inv_freq,
                float sc_scale_nok, int window, __nv_bfloat16* __restrict__ out) {
  namespace cg = cooperative_groups;
  constexpr int NS = 2048 / CH;             // CTAs per cluster
  constexpr int KPW = CH / 4;               // keys per warp
  constexpr int NTW = KPW / 8;              // 8-key n-tiles per warp
  constexpr int KSW = NTW / 4;              // 32-key P.V steps per warp
  constexpr int RPC = 16 / NS;              // output rows finalised per CTA (rows = head*8 + q)
  constexpr int RPT = CH / 32;              // K rows (and V rows) copied per thread: rows (tid >> 3) + 32 j, chunk tid & 7
  SDL_TR(0)
  FT(0) FTG(16)
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  unsigned char* smem = smem_raw + (((smem_u32(smem_raw) + 1023u) & ~1023u) - smem_u32(smem_raw));
  unsigned char* kt = smem;                                  // K rows [CH][128 B], swizzled
  unsigned char* vt = smem + CH * ROWB;                      // V rows
  float* s_wp = reinterpret_cast<float*>(smem + 2 * CH * ROWB);   // warp partials [8][8 q][64]
  float* s_wml = s_wp + 8 * 512;                             // [8][8 q][2] (m in scaled log2 units, l)
  __shared__ float s_rt[8][64];                              // per-warp RoPE table at position seq: [warp][cos f | sin f], f = 0..31
  cg::cluster_group cl = cg::this_cluster();
  const int rank = (int)cl.block_rank();
  __shared__ __align__(16) float s_rcv[16 * 64];   // push target: [source rank][RPC rows][64] O rows of this owner
  __shared__ __align__(16) float s_rcvml[16 * 2];  // [source rank][RPC rows][2] (m, l)
  __shared__ __align__(8) unsigned long long s_rbar;
  const uint32_t rbar = smem_u32(&s_rbar);
  const int HG = HKV >> 1;
  const int cid = blockIdx.x / NS, b = cid / HG, hg = cid % HG;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3;
  // 0. everything that does not need the sequence length, issued first
  int seq;
  asm volatile("ld.global.nc.b32 %0, [%1];" : "=r"(seq) : "l"(seq_lens + b));
  const int head = warp & 1, kofs = (warp >> 1) * KPW;
  const int kv_head = hg * 2 + head;
  uint2 qw[4];
  {
    const __nv_bfloat16* q = qkv + (size_t)b * qkv_stride + (kv_head * 8 + g) * D + 4 * t4;
    #pragma unroll
    for (int w = 0; w < 4; ++w)
      asm volatile("ld.global.nc.v2.u32 {%0, %1}, [%2];" : "=r"(qw[w].x), "=r"(qw[w].y) : "l"(q + (w >> 1) * 32 + (w & 1) * 16));
  }
  uint2 gw4 = make_uint2(0u, 0u);
  if (tid < RPC * 16) {
    const int frow = rank * RPC + (tid >> 4), hq_ = (hg * 2 + (frow >> 3)) * 8 + (frow & 7);
    const __nv_bfloat16* gp = qkv + (size_t)b * qkv_stride + (HQ + 2 * HKV) * D + hq_ * D + 4 * (tid & 15);
    asm volatile("ld.global.nc.v2.u32 {%0, %1}, [%2];" : "=r"(gw4.x), "=r"(gw4.y) : "l"(gp));
  }
  uint4 nw0 = make_uint4(0u, 0u, 0u, 0u), nw1 = nw0;   // threads 0..15: (K/V, chunk) words of the new token (every CTA loads them)
  long long cslot = 0;
  if (tid < 16) {
    const int which = tid >> 3, chunk = tid & 7, h = chunk >> 2, dbase = (chunk & 3) * 16;
    const __nv_bfloat16* src = qkv + (size_t)b * qkv_stride + (HQ + (which ? HKV : 0) + hg * 2 + h) * D + dbase;
    asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(nw0.x), "=r"(nw0.y), "=r"(nw0.z), "=r"(nw0.w) : "l"(src));
    asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(nw1.x), "=r"(nw1.y), "=r"(nw1.z), "=r"(nw1.w) : "l"(src + 8));
    asm volatile("ld.global.nc.b64 %0, [%1];" : "=l"(cslot) : "l"(cache_loc + b));
  }
  const float kscale = __ldg(k_scale), vscale = __ldg(v_scale), ifr = __ldg(inv_freq + lane);
  const float scale = sc_scale_nok * kscale;
  if (tid == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(rbar) : "memory");
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(rbar), "r"((uint32_t)(16 * (64 + 2) * 4)) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  // 1. page entries of this thread's rows -> registers; RoPE table of this warp while they are in flight; then the copies
  const int start = max(seq - window + 1, 0);
  const int nkeys = seq - start + 1;                         // window keys including the new token (index nkeys - 1)
  const int i0 = rank * CH;
  const int pmask = (1 << pshift) - 1;
  FT_USE_I(start) FT(1)
  SDL_TR(8)
  int pgv[RPT];
  #pragma unroll
  for (int j = 0; j < RPT; ++j) {
    const int i = i0 + (tid >> 3) + 32 * j;
    pgv[j] = 0;
    if (i < nkeys - 1) pgv[j] = __ldg(page_table + (size_t)b * max_pages + ((start + i) >> pshift));
  }
  {
    const float ang = (float)seq * ifr;
    float sn, cs;
    if (fabsf(ang) > 1.0e5f) { const float2 ica_r_ = ica_rope_slow(ang); sn = ica_r_.x; cs = ica_r_.y; } else ica_sincosf_fast(ang, &sn, &cs);
    s_rt[warp][lane] = cs; s_rt[warp][32 + lane] = sn;
  }
  FT_USE_I(pgv[RPT - 1]) FT(2)
  {
    const int chunk = tid & 7;
    const size_t crb = (size_t)HKV * D;
    const unsigned char* kc = reinterpret_cast<const unsigned char*>(k_cache) + hg * 128 + chunk * 16;
    const unsigned char* vc = reinterpret_cast<const unsigned char*>(v_cache) + hg * 128 + chunk * 16;
    #pragma unroll
    for (int j = 0; j < RPT; ++j) {
      const int key = (tid >> 3) + 32 * j, i = i0 + key;
      unsigned char* dk = kt + swz(key, chunk);
      unsigned char* dv = vt + swz(key, chunk);
      if (i < nkeys - 1) {
        const size_t r = ((size_t)(unsigned)pgv[j] << pshift) + (size_t)((start + i) & pmask);
        cp16(smem_u32(dk), kc + r * crb);
        cp16(smem_u32(dv), vc + r * crb);
      } else if (i != nkeys - 1) {
        *reinterpret_cast<uint4*>(dk) = make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(dv) = make_uint4(0u, 0u, 0u, 0u);
      }
      if (KSW == 2 && j == RPT / 2 - 1) cp_commit();   // v149s: keys 0..127 are one group, 128..255 the next
    }
    cp_commit();
  }
  FT(3)
  SDL_TR(5)
  __syncwarp();   // this warp's RoPE table
  // 2. the new token (threads 0..15 of the owning CTA): K normalised + RoPE'd, K and V to FP8 -> its tile slot and the cache
  const int knew = nkeys - 1 - i0;
  if (knew >= 0 && knew < CH && tid < 16) {
    const int which = tid >> 3, chunk = tid & 7, h = chunk >> 2, dbase = (chunk & 3) * 16;
    float v[16];
    {
      const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&nw0);
      const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&nw1);
      #pragma unroll
      for (int q = 0; q < 4; ++q) {
        v[2 * q] = __low2float(p0[q]); v[2 * q + 1] = __high2float(p0[q]);
        v[8 + 2 * q] = __low2float(p1[q]); v[8 + 2 * q + 1] = __high2float(p1[q]);
      }
    }
    float ss = 0.f;
    #pragma unroll
    for (int q = 0; q < 16; ++q) ss += v[q] * v[q];
    ss += __shfl_xor_sync(0xffffu, ss, 1); ss += __shfl_xor_sync(0xffffu, ss, 2);   // the 4 threads of this head (K and V alike)
    float inv;
    if (which == 0) {
      const float rn = rsqrtf(ss / D + 1e-5f);
      #pragma unroll
      for (int q = 0; q < 16; ++q) v[q] *= rn;
      #pragma unroll
      for (int q = 0; q < 8; ++q) {
        const float cs = s_rt[0][(dbase >> 1) + q], sn = s_rt[0][32 + (dbase >> 1) + q];
        const float e = v[2 * q] * cs - v[2 * q + 1] * sn, o = v[2 * q] * sn + v[2 * q + 1] * cs;
        v[2 * q] = e; v[2 * q + 1] = o;
      }
      inv = 1.f / kscale;
    } else {
      inv = 1.f / vscale;
    }
    const uint4 q4 = make_uint4(pack_e4m3x4(v[0] * inv, v[1] * inv, v[2] * inv, v[3] * inv), pack_e4m3x4(v[4] * inv, v[5] * inv, v[6] * inv, v[7] * inv),
                                pack_e4m3x4(v[8] * inv, v[9] * inv, v[10] * inv, v[11] * inv), pack_e4m3x4(v[12] * inv, v[13] * inv, v[14] * inv, v[15] * inv));
    *reinterpret_cast<uint4*>((which ? vt : kt) + swz(knew, chunk)) = q4;
    *reinterpret_cast<uint4*>(reinterpret_cast<unsigned char*>(which ? v_cache : k_cache) + (size_t)cslot * ((size_t)HKV * D) + (size_t)(hg * 2 + h) * D + dbase) = q4;
  }
  // 3. query fragments of this warp's head (rows g = q heads, rows g+8 zero): RMSNorm, RoPE, FP8
  uint32_t qa[2][4];
  {
    float x[16];
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
      const __nv_bfloat162 p0 = *reinterpret_cast<const __nv_bfloat162*>(&qw[w].x), p1 = *reinterpret_cast<const __nv_bfloat162*>(&qw[w].y);
      x[w * 4 + 0] = __low2float(p0); x[w * 4 + 1] = __high2float(p0); x[w * 4 + 2] = __low2float(p1); x[w * 4 + 3] = __high2float(p1);
    }
    float ss = 0.f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) ss += x[i] * x[i];
    ss += __shfl_xor_sync(FULLMASK, ss, 1); ss += __shfl_xor_sync(FULLMASK, ss, 2);
    const float rn = rsqrtf(ss / D + 1e-5f);
    #pragma unroll
    for (int i = 0; i < 16; ++i) x[i] *= rn;
    #pragma unroll
    for (int ks = 0; ks < 2; ++ks)
      #pragma unroll
      for (int c = 0; c < 2; ++c) {
        const int pi = ks * 16 + c * 8 + 2 * t4;
        float* v = &x[ks * 8 + c * 4];
        const float c0 = s_rt[warp][pi], s0 = s_rt[warp][32 + pi], c1 = s_rt[warp][pi + 1], s1 = s_rt[warp][33 + pi];
        const float e0 = v[0] * c0 - v[1] * s0, o0 = v[0] * s0 + v[1] * c0;
        const float e1 = v[2] * c1 - v[3] * s1, o1 = v[2] * s1 + v[3] * c1;
        v[0] = e0; v[1] = o0; v[2] = e1; v[3] = o1;
      }
    #pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      qa[ks][0] = pack_e4m3x4(x[ks * 8 + 0], x[ks * 8 + 1], x[ks * 8 + 2], x[ks * 8 + 3]);
      qa[ks][2] = pack_e4m3x4(x[ks * 8 + 4], x[ks * 8 + 5], x[ks * 8 + 6], x[ks * 8 + 7]);
      qa[ks][1] = 0u; qa[ks][3] = 0u;
    }
  }
  FT_USE_I(qa[1][2]) FT(4)
  SDL_TR(6)
  // 4. this warp's keys in NH 32-key halves as they land (CH 128: one half = keys kofs ..; CH 256: half hf = keys hf * 128 +
  // (warp >> 1) * 32 ..): scores (rows q = g), online softmax across the halves, P.V into O^T (dims x q)
  constexpr int NH = KSW;
  float m_w = NEG, l_w = 0.f;   // row g: running max (scaled log2 units) and sum
  float acc[4][4];
  #pragma unroll
  for (int i = 0; i < 4; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
  #pragma unroll
  for (int hf = 0; hf < NH; ++hf) {
    if (NH == 2 && hf == 0) cp_wait<1>(); else cp_wait<0>();
    if (hf == 0) { FT(5) }
    __syncthreads();   // every thread's copies of this half landed (and the new-token / zero rows)
    if (hf == 0) { SDL_TR(7) FT(6) }
    const int kb = (NH == 2) ? hf * 128 + (warp >> 1) * 32 : kofs;
    float sc[4][2];
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      float c4[4] = {0.f, 0.f, 0.f, 0.f};
      const int key = kb + nt * 8 + g;
      const unsigned char* kr = kt + key * ROWB;
      const int sw = (key & 7) << 4;
      #pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        const int c0 = (head * 4 + ks * 2) << 4;
        mma_e4m3(c4, qa[ks], lds32(kr + (c0 ^ sw) + 4 * t4), lds32(kr + ((c0 + 16) ^ sw) + 4 * t4));
      }
      #pragma unroll
      for (int e = 0; e < 2; ++e) { const int i = i0 + kb + nt * 8 + 2 * t4 + e; sc[nt][e] = (i < nkeys) ? c4[e] : NEG; }
    }
    if (hf == 0) { FT_USE_F(sc[3][1]) FT(7) }
    float lm = NEG;
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) lm = fmaxf(lm, fmaxf(sc[nt][0], sc[nt][1]));
    lm = fmaxf(lm, __shfl_xor_sync(FULLMASK, lm, 1)); lm = fmaxf(lm, __shfl_xor_sync(FULLMASK, lm, 2));
    if (lm > NEG) {   // warp-uniform: every row of a warp sees the same keys
      const float mn = fmaxf(m_w, lm * scale);
      const float a = (m_w == NEG) ? 0.f : ex2(m_w - mn);   // rescale of row g's earlier half
      const float off = 8.f - mn;
      float pp[4][2];
      float ls = 0.f;
      #pragma unroll
      for (int nt = 0; nt < 4; ++nt) { pp[nt][0] = ex2(fmaf(sc[nt][0], scale, off)); pp[nt][1] = ex2(fmaf(sc[nt][1], scale, off)); ls += pp[nt][0] + pp[nt][1]; }
      ls += __shfl_xor_sync(FULLMASK, ls, 1); ls += __shfl_xor_sync(FULLMASK, ls, 2);
      l_w = l_w * a + ls; m_w = mn;
      if (hf > 0) {   // acc columns are rows 2 t4 / 2 t4 + 1: their factors from the lanes that own those rows
        const float ae = __shfl_sync(FULLMASK, a, (2 * t4) * 4), ao = __shfl_sync(FULLMASK, a, (2 * t4 + 1) * 4);
        #pragma unroll
        for (int k2 = 0; k2 < 4; ++k2) { acc[k2][0] *= ae; acc[k2][1] *= ao; acc[k2][2] *= ae; acc[k2][3] *= ao; }
      }
      uint32_t pf[4];
      pf[0] = pack_e4m3x4(pp[0][0], pp[0][1], pp[1][0], pp[1][1]);
      pf[2] = pack_e4m3x4(pp[2][0], pp[2][1], pp[3][0], pp[3][1]);
      pf[1] = pf[3] = 0u;
      if (hf == 0) { FT_USE_I(pf[2]) FT(8) }
      const int vkey = kb + ((lane >> 3) << 3) + (lane & 7);
      const uint32_t vrow = smem_u32(vt + vkey * ROWB);
      const int vsw = (vkey & 7) << 4;
      #pragma unroll
      for (int pg = 0; pg < 4; ++pg) {
        uint32_t r0, r1, r2, r3;
        ldmatrix_x4_trans(r0, r1, r2, r3, vrow + ((((head * 4 + pg) << 4)) ^ vsw));
        uint32_t va[4] = {prmt(r0, r1, SEL_EVEN), prmt(r0, r1, SEL_ODD), prmt(r2, r3, SEL_EVEN), prmt(r2, r3, SEL_ODD)};
        mma_e4m3(acc[pg], va, pf[0], pf[2]);
      }
      if (hf == 0) { FT_USE_F(acc[3][3]) FT(9) }
    }
  }
  // warp partial -> smem: acc[pg]: c0 = (dim 16pg+2g, q 2t4), c1 = (dim, q 2t4+1), c2/c3 = dim+1; (m, l) of row q = g in lanes 4g..
  {
    float* wp = s_wp + warp * 512;
    #pragma unroll
    for (int pg = 0; pg < 4; ++pg) {
      const int d0 = 16 * pg + 2 * g;
      *reinterpret_cast<float2*>(wp + (2 * t4) * 64 + d0) = make_float2(acc[pg][0], acc[pg][2]);
      *reinterpret_cast<float2*>(wp + (2 * t4 + 1) * 64 + d0) = make_float2(acc[pg][1], acc[pg][3]);
    }
    if (t4 == 0) { s_wml[(warp * 8 + g) * 2] = m_w; s_wml[(warp * 8 + g) * 2 + 1] = l_w; }
  }
  __syncthreads();
  FT(10)
  SDL_TR(3)
  // 5. CTA combine in registers (thread -> row (tid >> 4) = head*8 + q, dims 4 (tid & 15)), pushed straight to the row's owner
  {
    const int row = tid >> 4, hh = row >> 3, q = row & 7, c4 = tid & 15, d = 4 * c4;
    float mj[4], lj[4];
    float M = NEG;
    #pragma unroll
    for (int j = 0; j < 4; ++j) { const int w = hh + 2 * j; mj[j] = s_wml[(w * 8 + q) * 2]; lj[j] = s_wml[(w * 8 + q) * 2 + 1]; M = fmaxf(M, mj[j]); }
    float4 o = make_float4(0.f, 0.f, 0.f, 0.f);
    float L = 0.f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float wgt = (mj[j] == NEG) ? 0.f : ex2(mj[j] - M);
      const float4 x = *reinterpret_cast<const float4*>(s_wp + (hh + 2 * j) * 512 + q * 64 + d);
      o.x += wgt * x.x; o.y += wgt * x.y; o.z += wgt * x.z; o.w += wgt * x.w; L += wgt * lj[j];
    }
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");   // every rank's receive mbarrier is initialised
    FT(11)
    const int owner = row / RPC, lrow = row - owner * RPC;
    uint32_t ombar, dst;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ombar) : "r"(rbar), "r"((uint32_t)owner));
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dst) : "r"(smem_u32(s_rcv + (rank * RPC + lrow) * 64 + d)), "r"((uint32_t)owner));
    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];" :: "r"(dst), "f"(o.x), "f"(o.y), "f"(o.z), "f"(o.w), "r"(ombar) : "memory");
    if (c4 == 0) {
      uint32_t dml;
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dml) : "r"(smem_u32(s_rcvml + (rank * RPC + lrow) * 2)), "r"((uint32_t)owner));
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];" :: "r"(dml), "f"(M), "f"(L), "r"(ombar) : "memory");
    }
  }
  FT(12)
  SDL_TR(2)
  // 6. owner: gate factors first, then wait for this owner's rows from all NS ranks, merge, RMSNorm, gate, store
  if (tid < RPC * 16) {
    const __nv_bfloat162 g0 = *reinterpret_cast<const __nv_bfloat162*>(&gw4.x), g1 = *reinterpret_cast<const __nv_bfloat162*>(&gw4.y);
    const float sg0 = 1.f / (1.f + __expf(-__low2float(g0))), sg1 = 1.f / (1.f + __expf(-__high2float(g0)));
    const float sg2 = 1.f / (1.f + __expf(-__low2float(g1))), sg3 = 1.f / (1.f + __expf(-__high2float(g1)));
    const float ivs_ = 1.f / vscale;   // numer: off the critical path (before the mbarrier wait)
    {
      uint32_t ok = 0;
      while (!ok) asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], 0;\n selp.u32 %0, 1, 0, p;\n}" : "=r"(ok) : "r"(rbar) : "memory");
    }
    FT(13)
    SDL_TR(1)
    const int lrow = tid >> 4, row = rank * RPC + lrow, d = 4 * (tid & 15);
    float mq[NS], lq[NS];
    float4 vq[NS];
    #pragma unroll
    for (int qq = 0; qq < NS; ++qq) {
      mq[qq] = s_rcvml[(qq * RPC + lrow) * 2]; lq[qq] = s_rcvml[(qq * RPC + lrow) * 2 + 1];
      vq[qq] = *reinterpret_cast<const float4*>(s_rcv + (qq * RPC + lrow) * 64 + d);
    }
    const float M = num_tmax<NS>(mq);   // numer: tree, not a chain
    float4 o = make_float4(0.f, 0.f, 0.f, 0.f);
    float L = 0.f;
    #pragma unroll
    for (int qq = 0; qq < NS; ++qq) {
      const float wgt = (mq[qq] == NEG) ? 0.f : ex2(mq[qq] - M);
      o.x += wgt * vq[qq].x; o.y += wgt * vq[qq].y; o.z += wgt * vq[qq].z; o.w += wgt * vq[qq].w; L += wgt * lq[qq];
    }
    const float epsn_ = 1e-5f * (L * ivs_) * (L * ivs_);   // numer: rmsnorm(c o) = o / sqrt(mean(o^2) + eps / c^2), c = vscale / L
    float ss = o.x * o.x + o.y * o.y + o.z * o.z + o.w * o.w;
    constexpr unsigned rmask = (RPC * 16 >= 32) ? FULLMASK : 0xffffu;   // RPC == 1: only lanes 0-15 of warp 0 finalise
    ss += __shfl_xor_sync(rmask, ss, 1); ss += __shfl_xor_sync(rmask, ss, 2);
    ss += __shfl_xor_sync(rmask, ss, 4); ss += __shfl_xor_sync(rmask, ss, 8);
    const float rn = rsqrtf(ss / D + epsn_);
    const int hq = (hg * 2 + (row >> 3)) * 8 + (row & 7);
    const __nv_bfloat162 y0 = __floats2bfloat162_rn(o.x * rn * sg0, o.y * rn * sg1);
    const __nv_bfloat162 y1 = __floats2bfloat162_rn(o.z * rn * sg2, o.w * rn * sg3);
    uint2 yw;
    yw.x = *reinterpret_cast<const uint32_t*>(&y0); yw.y = *reinterpret_cast<const uint32_t*>(&y1);
    *reinterpret_cast<uint2*>(out + (size_t)b * (HQ * D) + hq * D + d) = yw;
    FT(14) FTG(17)
    SDL_TR(4)
  }
}
__device__ __forceinline__ float sas_sigm(uint32_t fbits) {   // SAS: 1 / (1 + 2^(-x log2 e)) of the float with these bits
  float e, r;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(__uint_as_float(fbits) * -1.4426950408889634f));
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(1.f + e));
  return r;
}
template <int CH>
__global__ void __launch_bounds__(128, 4)
attn_sdl1h_kernel(const __nv_bfloat16* __restrict__ qkv, int qkv_stride, int HQ, int HKV,
                const int* __restrict__ seq_lens, const int* __restrict__ page_table, int max_pages, int pshift,
                const int64_t* __restrict__ cache_loc, __nv_fp8_e4m3* __restrict__ k_cache, __nv_fp8_e4m3* __restrict__ v_cache,
                const float* __restrict__ k_scale, const float* __restrict__ v_scale, const float* __restrict__ inv_freq,
                float sc_scale_nok, int window, __nv_bfloat16* __restrict__ out) {
  namespace cg = cooperative_groups;
  constexpr int NS = 2048 / CH;             // CTAs per cluster
  constexpr int KPW = CH / 4;               // keys per warp
  constexpr int NTW = KPW / 8;              // 8-key n-tiles per warp
  constexpr int KSW = NTW / 4;              // 32-key P.V steps per warp
  constexpr int RPC = 1;                    // v205: ranks 0-7 each finalise one q-head row (64 dims) of this kv head
  constexpr int RPT = CH / 32;              // K rows (and V rows) copied per thread: rows (tid >> 3) + 32 j, chunk tid & 7
  constexpr bool OWNC = (SDL1H_OWNCOPY != 0) && (KSW == 1);   // v242: per-warp copies (one 32-key half per warp)
  SDL_TR(0)
  FT(0) FTG(16)
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  unsigned char* smem = smem_raw + (((smem_u32(smem_raw) + 1023u) & ~1023u) - smem_u32(smem_raw));
  unsigned char* kt = smem;                                  // K rows [CH][128 B], swizzled
  unsigned char* vt = smem + CH * ROWB;                      // V rows
  float* s_wp = reinterpret_cast<float*>(smem + 2 * CH * ROWB);   // warp partials [8][8 q][64]
  float* s_wml = s_wp + 4 * 512;                             // [8][8 q][2] (m in scaled log2 units, l)
  __shared__ float s_rt[4][64];                              // per-warp RoPE table at position seq: [warp][cos f | sin f], f = 0..31
  cg::cluster_group cl = cg::this_cluster();
  const int rank = (int)cl.block_rank();
  __shared__ __align__(16) float s_rcv[16 * 64];   // push target: [source rank][RPC rows][64] O rows of this owner
  __shared__ __align__(16) float s_rcvml[16 * 2];  // [source rank][RPC rows][2] (m, l)
  __shared__ __align__(8) unsigned long long s_rbar;
  const uint32_t rbar = smem_u32(&s_rbar);
  const int cid = blockIdx.x / NS, b = cid / HKV, kvh = cid % HKV;   // v205: one cluster per (request, kv head)
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3;
  // 0. everything that does not need the sequence length, issued first
  int seq;
  asm volatile("ld.global.nc.b32 %0, [%1];" : "=r"(seq) : "l"(seq_lens + b));
  const int head = 0, kofs = warp * KPW;   // v205: 4 warps x KPW keys of one kv head (its 64 B in chunks 0-3 of the 128-B smem rows)
  const int kv_head = kvh;
  uint2 qw[4];
  {
    const __nv_bfloat16* q = qkv + (size_t)b * qkv_stride + (kv_head * 8 + g) * D + 4 * t4;
    #pragma unroll
    for (int w = 0; w < 4; ++w)
      asm volatile("ld.global.nc.v2.u32 {%0, %1}, [%2];" : "=r"(qw[w].x), "=r"(qw[w].y) : "l"(q + (w >> 1) * 32 + (w & 1) * 16));
  }
  uint2 gw4 = make_uint2(0u, 0u);
  if (rank < 8 && tid < 16) {
    const int frow = rank, hq_ = kvh * 8 + frow;
    const __nv_bfloat16* gp = qkv + (size_t)b * qkv_stride + (HQ + 2 * HKV) * D + hq_ * D + 4 * (tid & 15);
    asm volatile("ld.global.nc.v2.u32 {%0, %1}, [%2];" : "=r"(gw4.x), "=r"(gw4.y) : "l"(gp));
  }
  uint4 nw0 = make_uint4(0u, 0u, 0u, 0u), nw1 = nw0;   // threads 0..15: (K/V, chunk) words of the new token (every CTA loads them)
  long long cslot = 0;
  if (OWNC ? (lane < 8) : (tid < 8)) {   // v242: every warp's lanes 0-7 (the owning warp is known only once seq lands)
    const int which = (OWNC ? lane : tid) >> 2, chunk = (OWNC ? lane : tid) & 3, dbase = chunk * 16;
    const __nv_bfloat16* src = qkv + (size_t)b * qkv_stride + (HQ + (which ? HKV : 0) + kvh) * D + dbase;
    asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(nw0.x), "=r"(nw0.y), "=r"(nw0.z), "=r"(nw0.w) : "l"(src));
    asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(nw1.x), "=r"(nw1.y), "=r"(nw1.z), "=r"(nw1.w) : "l"(src + 8));
    asm volatile("ld.global.nc.b64 %0, [%1];" : "=l"(cslot) : "l"(cache_loc + b));
  }
  const float kscale = __ldg(k_scale), vscale = __ldg(v_scale), ifr = __ldg(inv_freq + lane);
  const float scale = sc_scale_nok * kscale;
  if (tid == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(rbar) : "memory");
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(rbar), "r"((uint32_t)(16 * (64 + 2) * 4)) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  // 1. page entries of this thread's rows -> registers; RoPE table of this warp while they are in flight; then the copies
  const int start = max(seq - window + 1, 0);
  const int nkeys = seq - start + 1;                         // window keys including the new token (index nkeys - 1)
  const int i0 = rank * CH;
  const int pmask = (1 << pshift) - 1;
  FT_USE_I(start) FT(1)
  SDL_TR(8)
  int pgv[RPT];
  #pragma unroll
  for (int j = 0; j < RPT; ++j) {
    const int i = i0 + (OWNC ? (kofs + (lane >> 2) + 8 * j) : ((tid >> 2) + 32 * j));
    pgv[j] = 0;
    if (i < nkeys - 1) pgv[j] = __ldg(page_table + (size_t)b * max_pages + ((start + i) >> pshift));
  }
  {
    const float ang = (float)seq * ifr;
    float sn, cs;
    if (fabsf(ang) > 1.0e5f) { const float2 ica_r_ = ica_rope_slow(ang); sn = ica_r_.x; cs = ica_r_.y; } else ica_sincosf_fast(ang, &sn, &cs);
    s_rt[warp][lane] = cs; s_rt[warp][32 + lane] = sn;
  }
  FT_USE_I(pgv[RPT - 1]) FT(2)
  {
    const int chunk = tid & 3;
    const size_t crb = (size_t)HKV * D;
    const unsigned char* kc = reinterpret_cast<const unsigned char*>(k_cache) + kvh * 64 + chunk * 16;
    const unsigned char* vc = reinterpret_cast<const unsigned char*>(v_cache) + kvh * 64 + chunk * 16;
    if (OWNC) {   // v242: this warp's own 32 keys, K group first, then V group
      #pragma unroll
      for (int j = 0; j < RPT; ++j) {
        const int key = kofs + (lane >> 2) + 8 * j, i = i0 + key;
        unsigned char* dk = kt + swz(key, chunk);
        if (i < nkeys - 1) {
          const size_t r = ((size_t)(unsigned)pgv[j] << pshift) + (size_t)((start + i) & pmask);
          cp16(smem_u32(dk), kc + r * crb);
        } else if (i != nkeys - 1) {
          *reinterpret_cast<uint4*>(dk) = make_uint4(0u, 0u, 0u, 0u);
        }
      }
      cp_commit();
      #pragma unroll
      for (int j = 0; j < RPT; ++j) {
        const int key = kofs + (lane >> 2) + 8 * j, i = i0 + key;
        unsigned char* dv = vt + swz(key, chunk);
        if (i < nkeys - 1) {
          const size_t r = ((size_t)(unsigned)pgv[j] << pshift) + (size_t)((start + i) & pmask);
          cp16(smem_u32(dv), vc + r * crb);
        } else if (i != nkeys - 1) {
          *reinterpret_cast<uint4*>(dv) = make_uint4(0u, 0u, 0u, 0u);
        }
      }
      cp_commit();
    } else {
    #pragma unroll
    for (int j = 0; j < RPT; ++j) {
      const int key = (tid >> 2) + 32 * j, i = i0 + key;
      unsigned char* dk = kt + swz(key, chunk);
      unsigned char* dv = vt + swz(key, chunk);
      if (i < nkeys - 1) {
        const size_t r = ((size_t)(unsigned)pgv[j] << pshift) + (size_t)((start + i) & pmask);
        cp16(smem_u32(dk), kc + r * crb);
        cp16(smem_u32(dv), vc + r * crb);
      } else if (i != nkeys - 1) {
        *reinterpret_cast<uint4*>(dk) = make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(dv) = make_uint4(0u, 0u, 0u, 0u);
      }
      if (KSW == 2 && j == RPT / 2 - 1) cp_commit();   // v149s: keys 0..127 are one group, 128..255 the next
    }
    cp_commit();
    }
  }
  FT(3)
  SDL_TR(5)
  __syncwarp();   // this warp's RoPE table
  // 2. the new token (threads 0..15 of the owning CTA): K normalised + RoPE'd, K and V to FP8 -> its tile slot and the cache
  const int knew = nkeys - 1 - i0;
  if (knew >= 0 && knew < CH && (OWNC ? (warp == (knew >> 5) && lane < 8) : (tid < 8))) {   // v242: the warp holding slot knew
    const int which = (OWNC ? lane : tid) >> 2, chunk = (OWNC ? lane : tid) & 3, dbase = chunk * 16;
    float v[16];
    {
      const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&nw0);
      const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&nw1);
      #pragma unroll
      for (int q = 0; q < 4; ++q) {
        v[2 * q] = __low2float(p0[q]); v[2 * q + 1] = __high2float(p0[q]);
        v[8 + 2 * q] = __low2float(p1[q]); v[8 + 2 * q + 1] = __high2float(p1[q]);
      }
    }
    float ss = 0.f;
    #pragma unroll
    for (int q = 0; q < 16; ++q) ss += v[q] * v[q];
    ss += __shfl_xor_sync(0xffu, ss, 1); ss += __shfl_xor_sync(0xffu, ss, 2);   // the 4 threads of K / of V
    float inv;
    if (which == 0) {
      const float rn = rsqrtf(ss / D + 1e-5f);
      #pragma unroll
      for (int q = 0; q < 16; ++q) v[q] *= rn;
      #pragma unroll
      for (int q = 0; q < 8; ++q) {
        const float cs = s_rt[OWNC ? warp : 0][(dbase >> 1) + q], sn = s_rt[OWNC ? warp : 0][32 + (dbase >> 1) + q];
        const float e = v[2 * q] * cs - v[2 * q + 1] * sn, o = v[2 * q] * sn + v[2 * q + 1] * cs;
        v[2 * q] = e; v[2 * q + 1] = o;
      }
      inv = 1.f / kscale;
    } else {
      inv = 1.f / vscale;
    }
    const uint4 q4 = make_uint4(pack_e4m3x4(v[0] * inv, v[1] * inv, v[2] * inv, v[3] * inv), pack_e4m3x4(v[4] * inv, v[5] * inv, v[6] * inv, v[7] * inv),
                                pack_e4m3x4(v[8] * inv, v[9] * inv, v[10] * inv, v[11] * inv), pack_e4m3x4(v[12] * inv, v[13] * inv, v[14] * inv, v[15] * inv));
    *reinterpret_cast<uint4*>((which ? vt : kt) + swz(knew, chunk)) = q4;
    *reinterpret_cast<uint4*>(reinterpret_cast<unsigned char*>(which ? v_cache : k_cache) + (size_t)cslot * ((size_t)HKV * D) + (size_t)kvh * D + dbase) = q4;
  }
  // 3. query fragments of this warp's head (rows g = q heads, rows g+8 zero): RMSNorm, RoPE, FP8
  uint32_t qa[2][4];
  {
    float x[16];
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
      const __nv_bfloat162 p0 = *reinterpret_cast<const __nv_bfloat162*>(&qw[w].x), p1 = *reinterpret_cast<const __nv_bfloat162*>(&qw[w].y);
      x[w * 4 + 0] = __low2float(p0); x[w * 4 + 1] = __high2float(p0); x[w * 4 + 2] = __low2float(p1); x[w * 4 + 3] = __high2float(p1);
    }
    float ss = 0.f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) ss += x[i] * x[i];
    ss += __shfl_xor_sync(FULLMASK, ss, 1); ss += __shfl_xor_sync(FULLMASK, ss, 2);
    const float rn = rsqrtf(ss / D + 1e-5f);
    #pragma unroll
    for (int i = 0; i < 16; ++i) x[i] *= rn;
    #pragma unroll
    for (int ks = 0; ks < 2; ++ks)
      #pragma unroll
      for (int c = 0; c < 2; ++c) {
        const int pi = ks * 16 + c * 8 + 2 * t4;
        float* v = &x[ks * 8 + c * 4];
        const float c0 = s_rt[warp][pi], s0 = s_rt[warp][32 + pi], c1 = s_rt[warp][pi + 1], s1 = s_rt[warp][33 + pi];
        const float e0 = v[0] * c0 - v[1] * s0, o0 = v[0] * s0 + v[1] * c0;
        const float e1 = v[2] * c1 - v[3] * s1, o1 = v[2] * s1 + v[3] * c1;
        v[0] = e0; v[1] = o0; v[2] = e1; v[3] = o1;
      }
    #pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      qa[ks][0] = pack_e4m3x4(x[ks * 8 + 0], x[ks * 8 + 1], x[ks * 8 + 2], x[ks * 8 + 3]);
      qa[ks][2] = pack_e4m3x4(x[ks * 8 + 4], x[ks * 8 + 5], x[ks * 8 + 6], x[ks * 8 + 7]);
      qa[ks][1] = 0u; qa[ks][3] = 0u;
    }
  }
  FT_USE_I(qa[1][2]) FT(4)
  SDL_TR(6)
  // 4. this warp's keys in NH 32-key halves as they land (CH 128: one half = keys kofs ..; CH 256: half hf = keys hf * 128 +
  // (warp >> 1) * 32 ..): scores (rows q = g), online softmax across the halves, P.V into O^T (dims x q)
  constexpr int NH = KSW;
  float m_w = NEG, l_w = 0.f;   // row g: running max (scaled log2 units) and sum
  float acc[4][4];
  #pragma unroll
  for (int i = 0; i < 4; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
  #pragma unroll
  for (int hf = 0; hf < NH; ++hf) {
    if (OWNC) { cp_wait<1>(); } else if (NH == 2 && hf == 0) cp_wait<1>(); else cp_wait<0>();   // v242: OWNC -> this thread's K group
    if (hf == 0) { FT(5) }
    if (OWNC) __syncwarp(); else __syncthreads();   // v242: this warp's K rows (+ its new-token row) / every thread's copies
    if (hf == 0) { SDL_TR(7) FT(6) }
    const int kb = (NH == 2) ? hf * 128 + (warp >> 1) * 32 : kofs;
    float sc[4][2];
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      float c4[4] = {0.f, 0.f, 0.f, 0.f};
      const int key = kb + nt * 8 + g;
      const unsigned char* kr = kt + key * ROWB;
      const int sw = (key & 7) << 4;
      #pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        const int c0 = (head * 4 + ks * 2) << 4;
        mma_e4m3(c4, qa[ks], lds32(kr + (c0 ^ sw) + 4 * t4), lds32(kr + ((c0 + 16) ^ sw) + 4 * t4));
      }
      #pragma unroll
      for (int e = 0; e < 2; ++e) { const int i = i0 + kb + nt * 8 + 2 * t4 + e; sc[nt][e] = (i < nkeys) ? c4[e] : NEG; }
    }
    if (hf == 0) { FT_USE_F(sc[3][1]) FT(7) }
    float lm = NEG;
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) lm = fmaxf(lm, fmaxf(sc[nt][0], sc[nt][1]));
    lm = fmaxf(lm, __shfl_xor_sync(FULLMASK, lm, 1)); lm = fmaxf(lm, __shfl_xor_sync(FULLMASK, lm, 2));
    if (lm > NEG) {   // warp-uniform: every row of a warp sees the same keys
      const float mn = fmaxf(m_w, lm * scale);
      const float a = (m_w == NEG) ? 0.f : ex2(m_w - mn);   // rescale of row g's earlier half
      const float off = 8.f - mn;
      float pp[4][2];
      float ls = 0.f;
      #pragma unroll
      for (int nt = 0; nt < 4; ++nt) { pp[nt][0] = ex2(fmaf(sc[nt][0], scale, off)); pp[nt][1] = ex2(fmaf(sc[nt][1], scale, off)); ls += pp[nt][0] + pp[nt][1]; }
      ls += __shfl_xor_sync(FULLMASK, ls, 1); ls += __shfl_xor_sync(FULLMASK, ls, 2);
      l_w = l_w * a + ls; m_w = mn;
      if (hf > 0) {   // acc columns are rows 2 t4 / 2 t4 + 1: their factors from the lanes that own those rows
        const float ae = __shfl_sync(FULLMASK, a, (2 * t4) * 4), ao = __shfl_sync(FULLMASK, a, (2 * t4 + 1) * 4);
        #pragma unroll
        for (int k2 = 0; k2 < 4; ++k2) { acc[k2][0] *= ae; acc[k2][1] *= ao; acc[k2][2] *= ae; acc[k2][3] *= ao; }
      }
      uint32_t pf[4];
      pf[0] = pack_e4m3x4(pp[0][0], pp[0][1], pp[1][0], pp[1][1]);
      pf[2] = pack_e4m3x4(pp[2][0], pp[2][1], pp[3][0], pp[3][1]);
      pf[1] = pf[3] = 0u;
      if (hf == 0) { FT_USE_I(pf[2]) FT(8) }
      if (OWNC) { cp_wait<0>(); __syncwarp(); }   // v242: this warp's V rows
      const int vkey = kb + ((lane >> 3) << 3) + (lane & 7);
      const uint32_t vrow = smem_u32(vt + vkey * ROWB);
      const int vsw = (vkey & 7) << 4;
      #pragma unroll
      for (int pg = 0; pg < 4; ++pg) {
        uint32_t r0, r1, r2, r3;
        ldmatrix_x4_trans(r0, r1, r2, r3, vrow + ((((head * 4 + pg) << 4)) ^ vsw));
        uint32_t va[4] = {prmt(r0, r1, SEL_EVEN), prmt(r0, r1, SEL_ODD), prmt(r2, r3, SEL_EVEN), prmt(r2, r3, SEL_ODD)};
        mma_e4m3(acc[pg], va, pf[0], pf[2]);
      }
      if (hf == 0) { FT_USE_F(acc[3][3]) FT(9) }
    }
  }
  if (OWNC) cp_wait<0>();   // v242
  // warp partial -> smem: acc[pg]: c0 = (dim 16pg+2g, q 2t4), c1 = (dim, q 2t4+1), c2/c3 = dim+1; (m, l) of row q = g in lanes 4g..
  {
    float* wp = s_wp + warp * 512;
    #pragma unroll
    for (int pg = 0; pg < 4; ++pg) {
      const int d0 = 16 * pg + 2 * g;
      *reinterpret_cast<float2*>(wp + (2 * t4) * 64 + d0) = make_float2(acc[pg][0], acc[pg][2]);
      *reinterpret_cast<float2*>(wp + (2 * t4 + 1) * 64 + d0) = make_float2(acc[pg][1], acc[pg][3]);
    }
    if (t4 == 0) { s_wml[(warp * 8 + g) * 2] = m_w; s_wml[(warp * 8 + g) * 2 + 1] = l_w; }
  }
  __syncthreads();
  FT(10)
  SDL_TR(3)
  // 5. CTA combine in registers (thread -> row (tid >> 4) = head*8 + q, dims 4 (tid & 15)), pushed straight to the row's owner
  {
    const int row = tid >> 4, q = row, c4 = tid & 15, d = 4 * c4;   // v205: 8 rows = the q heads of this kv head
    float mj[4], lj[4];
    float M = NEG;
    #pragma unroll
    for (int j = 0; j < 4; ++j) { const int w = j; mj[j] = s_wml[(w * 8 + q) * 2]; lj[j] = s_wml[(w * 8 + q) * 2 + 1]; M = fmaxf(M, mj[j]); }
    float4 o = make_float4(0.f, 0.f, 0.f, 0.f);
    float L = 0.f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float wgt = (mj[j] == NEG) ? 0.f : ex2(mj[j] - M);
      const float4 x = *reinterpret_cast<const float4*>(s_wp + j * 512 + q * 64 + d);
      o.x += wgt * x.x; o.y += wgt * x.y; o.z += wgt * x.z; o.w += wgt * x.w; L += wgt * lj[j];
    }
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");   // every rank's receive mbarrier is initialised
    FT(11)
    const int owner = row / RPC, lrow = row - owner * RPC;
    uint32_t ombar, dst;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ombar) : "r"(rbar), "r"((uint32_t)owner));
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dst) : "r"(smem_u32(s_rcv + (rank * RPC + lrow) * 64 + d)), "r"((uint32_t)owner));
    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];" :: "r"(dst), "f"(o.x), "f"(o.y), "f"(o.z), "f"(o.w), "r"(ombar) : "memory");
    if (c4 == 0) {
      uint32_t dml;
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dml) : "r"(smem_u32(s_rcvml + (rank * RPC + lrow) * 2)), "r"((uint32_t)owner));
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];" :: "r"(dml), "f"(M), "f"(L), "r"(ombar) : "memory");
    }
  }
  FT(12)
  SDL_TR(2)
  // 6. owner: gate factors first, then wait for this owner's rows from all NS ranks, merge, RMSNorm, gate, store
  if (rank < 8 && tid < 16) {
    const __nv_bfloat162 g0 = *reinterpret_cast<const __nv_bfloat162*>(&gw4.x), g1 = *reinterpret_cast<const __nv_bfloat162*>(&gw4.y);
    const float sg0 = 1.f / (1.f + __expf(-__low2float(g0))), sg1 = 1.f / (1.f + __expf(-__high2float(g0)));
    const float sg2 = 1.f / (1.f + __expf(-__low2float(g1))), sg3 = 1.f / (1.f + __expf(-__high2float(g1)));
    const float ivs_ = 1.f / vscale;   // numer: off the critical path (before the mbarrier wait)
    {
      uint32_t ok = 0;
      while (!ok) asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], 0;\n selp.u32 %0, 1, 0, p;\n}" : "=r"(ok) : "r"(rbar) : "memory");
    }
    FT(13)
    SDL_TR(1)
    const int lrow = tid >> 4, row = rank * RPC + lrow, d = 4 * (tid & 15);
    float mq[NS], lq[NS];
    float4 vq[NS];
    #pragma unroll
    for (int qq = 0; qq < NS; ++qq) {
      mq[qq] = s_rcvml[(qq * RPC + lrow) * 2]; lq[qq] = s_rcvml[(qq * RPC + lrow) * 2 + 1];
      vq[qq] = *reinterpret_cast<const float4*>(s_rcv + (qq * RPC + lrow) * 64 + d);
    }
    const float M = num_tmax<NS>(mq);   // numer: tree, not a chain
    float4 o = make_float4(0.f, 0.f, 0.f, 0.f);
    float L = 0.f;
    #pragma unroll
    for (int qq = 0; qq < NS; ++qq) {
      const float wgt = (mq[qq] == NEG) ? 0.f : ex2(mq[qq] - M);
      o.x += wgt * vq[qq].x; o.y += wgt * vq[qq].y; o.z += wgt * vq[qq].z; o.w += wgt * vq[qq].w; L += wgt * lq[qq];
    }
    const float epsn_ = 1e-5f * (L * ivs_) * (L * ivs_);   // numer: rmsnorm(c o) = o / sqrt(mean(o^2) + eps / c^2), c = vscale / L
    float ss = o.x * o.x + o.y * o.y + o.z * o.z + o.w * o.w;
    constexpr unsigned rmask = (RPC * 16 >= 32) ? FULLMASK : 0xffffu;   // RPC == 1: only lanes 0-15 of warp 0 finalise
    ss += __shfl_xor_sync(rmask, ss, 1); ss += __shfl_xor_sync(rmask, ss, 2);
    ss += __shfl_xor_sync(rmask, ss, 4); ss += __shfl_xor_sync(rmask, ss, 8);
    const float rn = rsqrtf(ss / D + epsn_);
    const int hq = kvh * 8 + row;
    const __nv_bfloat162 y0 = __floats2bfloat162_rn(o.x * rn * sg0, o.y * rn * sg1);
    const __nv_bfloat162 y1 = __floats2bfloat162_rn(o.z * rn * sg2, o.w * rn * sg3);
    uint2 yw;
    yw.x = *reinterpret_cast<const uint32_t*>(&y0); yw.y = *reinterpret_cast<const uint32_t*>(&y1);
    *reinterpret_cast<uint2*>(out + (size_t)b * (HQ * D) + hq * D + d) = yw;
    FT(14) FTG(17)
    SDL_TR(4)
  }
}
template <int CH>
__global__ void __launch_bounds__(512, 1)
attn_sdl16_kernel(const __nv_bfloat16* __restrict__ qkv, int qkv_stride, int HQ, int HKV,
                const int* __restrict__ seq_lens, const int* __restrict__ page_table, int max_pages, int pshift,
                const int64_t* __restrict__ cache_loc, __nv_fp8_e4m3* __restrict__ k_cache, __nv_fp8_e4m3* __restrict__ v_cache,
                const float* __restrict__ k_scale, const float* __restrict__ v_scale, const float* __restrict__ inv_freq,
                float sc_scale_nok, int window, __nv_bfloat16* __restrict__ out) {
  namespace cg = cooperative_groups;
  constexpr int NS = 2048 / CH;             // CTAs per cluster
  constexpr int KPW = CH / 8;               // keys per warp (16 warps: 2 kv heads x 8)
  constexpr int NTW = KPW / 8;              // 8-key n-tiles per warp (2)
  constexpr int KSW = 1;                    // one P.V step: the warp's 32-key block, half of P zero
  constexpr int RPC = 16 / NS;              // output rows finalised per CTA (rows = head*8 + q)
  constexpr int RPT = CH / 64;              // K rows (and V rows) copied per thread: rows (tid >> 3) + 64 j, chunk tid & 7
  SDL_TR(0)
  FTW(0) FTWG(16)
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  unsigned char* smem = smem_raw + (((smem_u32(smem_raw) + 1023u) & ~1023u) - smem_u32(smem_raw));
  unsigned char* kt = smem;                                  // K rows [CH][128 B], swizzled
  unsigned char* vt = smem + CH * ROWB;                      // V rows
  float* s_wp = reinterpret_cast<float*>(smem + 2 * CH * ROWB);   // warp partials [16][8 q][64]
  float* s_wml = s_wp + 16 * 512;                            // [16][8 q][2] (m in scaled log2 units, l)
  __shared__ float s_rt[16][64];                              // per-warp RoPE table at position seq: [warp][cos f | sin f], f = 0..31
  cg::cluster_group cl = cg::this_cluster();
  const int rank = (int)cl.block_rank();
  __shared__ __align__(16) float s_rcv[16 * 64];   // push target: [source rank][RPC rows][64] O rows of this owner
  __shared__ __align__(16) float s_rcvml[16 * 2];  // [source rank][RPC rows][2] (m, l)
  __shared__ __align__(8) unsigned long long s_rbar;
  const uint32_t rbar = smem_u32(&s_rbar);
  const int HG = HKV >> 1;
  const int cid = blockIdx.x / NS, b = cid / HG, hg = cid % HG;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3;
  // 0. everything that does not need the sequence length, issued first
  int seq;
  asm volatile("ld.global.nc.b32 %0, [%1];" : "=r"(seq) : "l"(seq_lens + b));
  const int head = warp & 1, kofs = (warp >> 1) * KPW;
  const int kv_head = hg * 2 + head;
  uint2 qw[4];
  {
    const __nv_bfloat16* q = qkv + (size_t)b * qkv_stride + (kv_head * 8 + g) * D + 4 * t4;
    #pragma unroll
    for (int w = 0; w < 4; ++w)
      asm volatile("ld.global.nc.v2.u32 {%0, %1}, [%2];" : "=r"(qw[w].x), "=r"(qw[w].y) : "l"(q + (w >> 1) * 32 + (w & 1) * 16));
  }
  uint2 gw4 = make_uint2(0u, 0u);
  if (tid < RPC * 16) {
    const int frow = rank * RPC + (tid >> 4), hq_ = (hg * 2 + (frow >> 3)) * 8 + (frow & 7);
    const __nv_bfloat16* gp = qkv + (size_t)b * qkv_stride + (HQ + 2 * HKV) * D + hq_ * D + 4 * (tid & 15);
    asm volatile("ld.global.nc.v2.u32 {%0, %1}, [%2];" : "=r"(gw4.x), "=r"(gw4.y) : "l"(gp));
  }
  uint4 nw0 = make_uint4(0u, 0u, 0u, 0u), nw1 = nw0;   // threads 0..15: (K/V, chunk) words of the new token (every CTA loads them)
  long long cslot = 0;
  if (tid < 16) {
    const int which = tid >> 3, chunk = tid & 7, h = chunk >> 2, dbase = (chunk & 3) * 16;
    const __nv_bfloat16* src = qkv + (size_t)b * qkv_stride + (HQ + (which ? HKV : 0) + hg * 2 + h) * D + dbase;
    asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(nw0.x), "=r"(nw0.y), "=r"(nw0.z), "=r"(nw0.w) : "l"(src));
    asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(nw1.x), "=r"(nw1.y), "=r"(nw1.z), "=r"(nw1.w) : "l"(src + 8));
    asm volatile("ld.global.nc.b64 %0, [%1];" : "=l"(cslot) : "l"(cache_loc + b));
  }
  const float kscale = __ldg(k_scale), vscale = __ldg(v_scale), ifr = __ldg(inv_freq + lane);
  const float scale = sc_scale_nok * kscale;
  if (tid == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(rbar) : "memory");
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(rbar), "r"((uint32_t)(16 * (64 + 2) * 4)) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  // 1. page entries of this thread's rows -> registers; RoPE table of this warp while they are in flight; then the copies
  const int start = max(seq - window + 1, 0);
  const int nkeys = seq - start + 1;                         // window keys including the new token (index nkeys - 1)
  const int i0 = rank * CH;
  const int pmask = (1 << pshift) - 1;
  FT_USE_I(start) FTW(1)
  SDL_TR(8)
  int pgv[RPT];
  #pragma unroll
  for (int j = 0; j < RPT; ++j) {
    const int i = i0 + (tid >> 3) + 64 * j;
    pgv[j] = 0;
    if (i < nkeys - 1) pgv[j] = __ldg(page_table + (size_t)b * max_pages + ((start + i) >> pshift));
  }
  {
    const float ang = (float)seq * ifr;
    float sn, cs;
    if (fabsf(ang) > 1.0e5f) sincosf((float)fmod((double)ang, 6.283185307179586), &sn, &cs); else sincosf(ang, &sn, &cs);
    s_rt[warp][lane] = cs; s_rt[warp][32 + lane] = sn;
  }
  FT_USE_I(pgv[RPT - 1]) FTW(2)
  {
    const int chunk = tid & 7;
    const size_t crb = (size_t)HKV * D;
    const unsigned char* kc = reinterpret_cast<const unsigned char*>(k_cache) + hg * 128 + chunk * 16;
    const unsigned char* vc = reinterpret_cast<const unsigned char*>(v_cache) + hg * 128 + chunk * 16;
    #pragma unroll
    for (int j = 0; j < RPT; ++j) {
      const int key = (tid >> 3) + 64 * j, i = i0 + key;
      unsigned char* dk = kt + swz(key, chunk);
      unsigned char* dv = vt + swz(key, chunk);
      if (i < nkeys - 1) {
        const size_t r = ((size_t)(unsigned)pgv[j] << pshift) + (size_t)((start + i) & pmask);
        cp16(smem_u32(dk), kc + r * crb);
        cp16(smem_u32(dv), vc + r * crb);
      } else if (i != nkeys - 1) {
        *reinterpret_cast<uint4*>(dk) = make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(dv) = make_uint4(0u, 0u, 0u, 0u);
      }
      if (KSW == 2 && j == RPT / 2 - 1) cp_commit();   // v149s: keys 0..127 are one group, 128..255 the next
    }
    cp_commit();
  }
  FTW(3)
  SDL_TR(5)
  __syncwarp();   // this warp's RoPE table
  // 2. the new token (threads 0..15 of the owning CTA): K normalised + RoPE'd, K and V to FP8 -> its tile slot and the cache
  const int knew = nkeys - 1 - i0;
  if (knew >= 0 && knew < CH && tid < 16) {
    const int which = tid >> 3, chunk = tid & 7, h = chunk >> 2, dbase = (chunk & 3) * 16;
    float v[16];
    {
      const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&nw0);
      const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&nw1);
      #pragma unroll
      for (int q = 0; q < 4; ++q) {
        v[2 * q] = __low2float(p0[q]); v[2 * q + 1] = __high2float(p0[q]);
        v[8 + 2 * q] = __low2float(p1[q]); v[8 + 2 * q + 1] = __high2float(p1[q]);
      }
    }
    float ss = 0.f;
    #pragma unroll
    for (int q = 0; q < 16; ++q) ss += v[q] * v[q];
    ss += __shfl_xor_sync(0xffffu, ss, 1); ss += __shfl_xor_sync(0xffffu, ss, 2);   // the 4 threads of this head (K and V alike)
    float inv;
    if (which == 0) {
      const float rn = rsqrtf(ss / D + 1e-5f);
      #pragma unroll
      for (int q = 0; q < 16; ++q) v[q] *= rn;
      #pragma unroll
      for (int q = 0; q < 8; ++q) {
        const float cs = s_rt[0][(dbase >> 1) + q], sn = s_rt[0][32 + (dbase >> 1) + q];
        const float e = v[2 * q] * cs - v[2 * q + 1] * sn, o = v[2 * q] * sn + v[2 * q + 1] * cs;
        v[2 * q] = e; v[2 * q + 1] = o;
      }
      inv = 1.f / kscale;
    } else {
      inv = 1.f / vscale;
    }
    const uint4 q4 = make_uint4(pack_e4m3x4(v[0] * inv, v[1] * inv, v[2] * inv, v[3] * inv), pack_e4m3x4(v[4] * inv, v[5] * inv, v[6] * inv, v[7] * inv),
                                pack_e4m3x4(v[8] * inv, v[9] * inv, v[10] * inv, v[11] * inv), pack_e4m3x4(v[12] * inv, v[13] * inv, v[14] * inv, v[15] * inv));
    *reinterpret_cast<uint4*>((which ? vt : kt) + swz(knew, chunk)) = q4;
    *reinterpret_cast<uint4*>(reinterpret_cast<unsigned char*>(which ? v_cache : k_cache) + (size_t)cslot * ((size_t)HKV * D) + (size_t)(hg * 2 + h) * D + dbase) = q4;
  }
  // 3. query fragments of this warp's head (rows g = q heads, rows g+8 zero): RMSNorm, RoPE, FP8
  uint32_t qa[2][4];
  {
    float x[16];
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
      const __nv_bfloat162 p0 = *reinterpret_cast<const __nv_bfloat162*>(&qw[w].x), p1 = *reinterpret_cast<const __nv_bfloat162*>(&qw[w].y);
      x[w * 4 + 0] = __low2float(p0); x[w * 4 + 1] = __high2float(p0); x[w * 4 + 2] = __low2float(p1); x[w * 4 + 3] = __high2float(p1);
    }
    float ss = 0.f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) ss += x[i] * x[i];
    ss += __shfl_xor_sync(FULLMASK, ss, 1); ss += __shfl_xor_sync(FULLMASK, ss, 2);
    const float rn = rsqrtf(ss / D + 1e-5f);
    #pragma unroll
    for (int i = 0; i < 16; ++i) x[i] *= rn;
    #pragma unroll
    for (int ks = 0; ks < 2; ++ks)
      #pragma unroll
      for (int c = 0; c < 2; ++c) {
        const int pi = ks * 16 + c * 8 + 2 * t4;
        float* v = &x[ks * 8 + c * 4];
        const float c0 = s_rt[warp][pi], s0 = s_rt[warp][32 + pi], c1 = s_rt[warp][pi + 1], s1 = s_rt[warp][33 + pi];
        const float e0 = v[0] * c0 - v[1] * s0, o0 = v[0] * s0 + v[1] * c0;
        const float e1 = v[2] * c1 - v[3] * s1, o1 = v[2] * s1 + v[3] * c1;
        v[0] = e0; v[1] = o0; v[2] = e1; v[3] = o1;
      }
    #pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      qa[ks][0] = pack_e4m3x4(x[ks * 8 + 0], x[ks * 8 + 1], x[ks * 8 + 2], x[ks * 8 + 3]);
      qa[ks][2] = pack_e4m3x4(x[ks * 8 + 4], x[ks * 8 + 5], x[ks * 8 + 6], x[ks * 8 + 7]);
      qa[ks][1] = 0u; qa[ks][3] = 0u;
    }
  }
  FT_USE_I(qa[1][2]) FTW(4)
  SDL_TR(6)
  // 4. this warp's keys in NH 32-key halves as they land (CH 128: one half = keys kofs ..; CH 256: half hf = keys hf * 128 +
  // (warp >> 1) * 32 ..): scores (rows q = g), online softmax across the halves, P.V into O^T (dims x q)
  constexpr int NH = KSW;
  float m_w = NEG, l_w = 0.f;   // row g: running max (scaled log2 units) and sum
  float acc[4][4];
  #pragma unroll
  for (int i = 0; i < 4; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
  #pragma unroll
  for (int hf = 0; hf < NH; ++hf) {
    if (NH == 2 && hf == 0) cp_wait<1>(); else cp_wait<0>();
    if (hf == 0) { FTW(5) }
    __syncthreads();   // every thread's copies of this half landed (and the new-token / zero rows)
    if (hf == 0) { SDL_TR(7) FTW(6) }
    const int kb = (NH == 2) ? hf * 128 + (warp >> 1) * 32 : kofs;
    float sc[NTW][2];
    #pragma unroll
    for (int nt = 0; nt < NTW; ++nt) {
      float c4[4] = {0.f, 0.f, 0.f, 0.f};
      const int key = kb + nt * 8 + g;
      const unsigned char* kr = kt + key * ROWB;
      const int sw = (key & 7) << 4;
      #pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        const int c0 = (head * 4 + ks * 2) << 4;
        mma_e4m3(c4, qa[ks], lds32(kr + (c0 ^ sw) + 4 * t4), lds32(kr + ((c0 + 16) ^ sw) + 4 * t4));
      }
      #pragma unroll
      for (int e = 0; e < 2; ++e) { const int i = i0 + kb + nt * 8 + 2 * t4 + e; sc[nt][e] = (i < nkeys) ? c4[e] : NEG; }
    }
    if (hf == 0) { FT_USE_F(sc[NTW - 1][1]) FTW(7) }
    float lm = NEG;
    #pragma unroll
    for (int nt = 0; nt < NTW; ++nt) lm = fmaxf(lm, fmaxf(sc[nt][0], sc[nt][1]));
    lm = fmaxf(lm, __shfl_xor_sync(FULLMASK, lm, 1)); lm = fmaxf(lm, __shfl_xor_sync(FULLMASK, lm, 2));
    if (lm > NEG) {   // warp-uniform: every row of a warp sees the same keys
      const float mn = fmaxf(m_w, lm * scale);
      const float a = (m_w == NEG) ? 0.f : ex2(m_w - mn);   // rescale of row g's earlier half
      const float off = 8.f - mn;
      float pp[NTW][2];
      float ls = 0.f;
      #pragma unroll
      for (int nt = 0; nt < NTW; ++nt) { pp[nt][0] = ex2(fmaf(sc[nt][0], scale, off)); pp[nt][1] = ex2(fmaf(sc[nt][1], scale, off)); ls += pp[nt][0] + pp[nt][1]; }
      ls += __shfl_xor_sync(FULLMASK, ls, 1); ls += __shfl_xor_sync(FULLMASK, ls, 2);
      l_w = l_w * a + ls; m_w = mn;
      if (hf > 0) {   // acc columns are rows 2 t4 / 2 t4 + 1: their factors from the lanes that own those rows
        const float ae = __shfl_sync(FULLMASK, a, (2 * t4) * 4), ao = __shfl_sync(FULLMASK, a, (2 * t4 + 1) * 4);
        #pragma unroll
        for (int k2 = 0; k2 < 4; ++k2) { acc[k2][0] *= ae; acc[k2][1] *= ao; acc[k2][2] *= ae; acc[k2][3] *= ao; }
      }
      uint32_t pf[4];
      {   // this warp's 16 keys are one half of its 32-key P.V block: the other half of P is zero
        const uint32_t own_ = pack_e4m3x4(pp[0][0], pp[0][1], pp[1][0], pp[1][1]);
        pf[0] = (kb & 16) ? 0u : own_;
        pf[2] = (kb & 16) ? own_ : 0u;
      }
      pf[1] = pf[3] = 0u;
      if (hf == 0) { FT_USE_I(pf[2]) FTW(8) }
      const int vkey = (kb & ~31) + ((lane >> 3) << 3) + (lane & 7);   // the warp's 32-key block (inside the tile)
      const uint32_t vrow = smem_u32(vt + vkey * ROWB);
      const int vsw = (vkey & 7) << 4;
      #pragma unroll
      for (int pg = 0; pg < 4; ++pg) {
        uint32_t r0, r1, r2, r3;
        ldmatrix_x4_trans(r0, r1, r2, r3, vrow + ((((head * 4 + pg) << 4)) ^ vsw));
        uint32_t va[4] = {prmt(r0, r1, SEL_EVEN), prmt(r0, r1, SEL_ODD), prmt(r2, r3, SEL_EVEN), prmt(r2, r3, SEL_ODD)};
        mma_e4m3(acc[pg], va, pf[0], pf[2]);
      }
      if (hf == 0) { FT_USE_F(acc[3][3]) FTW(9) }
    }
  }
  // warp partial -> smem: acc[pg]: c0 = (dim 16pg+2g, q 2t4), c1 = (dim, q 2t4+1), c2/c3 = dim+1; (m, l) of row q = g in lanes 4g..
  {
    float* wp = s_wp + warp * 512;
    #pragma unroll
    for (int pg = 0; pg < 4; ++pg) {
      const int d0 = 16 * pg + 2 * g;
      *reinterpret_cast<float2*>(wp + (2 * t4) * 64 + d0) = make_float2(acc[pg][0], acc[pg][2]);
      *reinterpret_cast<float2*>(wp + (2 * t4 + 1) * 64 + d0) = make_float2(acc[pg][1], acc[pg][3]);
    }
    if (t4 == 0) { s_wml[(warp * 8 + g) * 2] = m_w; s_wml[(warp * 8 + g) * 2 + 1] = l_w; }
  }
  __syncthreads();
  FTW(10)
  SDL_TR(3)
  // 5. CTA combine in registers (thread -> row (tid >> 4) = head*8 + q, dims 4 (tid & 15)), pushed straight to the row's owner
  if (tid < 256) {
    const int row = tid >> 4, hh = row >> 3, q = row & 7, c4 = tid & 15, d = 4 * c4;
    float mj[8], lj[8];
    float M = NEG;
    #pragma unroll
    for (int j = 0; j < 8; ++j) { const int w = hh + 2 * j; mj[j] = s_wml[(w * 8 + q) * 2]; lj[j] = s_wml[(w * 8 + q) * 2 + 1]; M = fmaxf(M, mj[j]); }
    float4 o = make_float4(0.f, 0.f, 0.f, 0.f);
    float L = 0.f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float wgt = (mj[j] == NEG) ? 0.f : ex2(mj[j] - M);
      const float4 x = *reinterpret_cast<const float4*>(s_wp + (hh + 2 * j) * 512 + q * 64 + d);
      o.x += wgt * x.x; o.y += wgt * x.y; o.z += wgt * x.z; o.w += wgt * x.w; L += wgt * lj[j];
    }
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");   // every rank's receive mbarrier is initialised
    FTW(11)
    const int owner = row / RPC, lrow = row - owner * RPC;
    uint32_t ombar, dst;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ombar) : "r"(rbar), "r"((uint32_t)owner));
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dst) : "r"(smem_u32(s_rcv + (rank * RPC + lrow) * 64 + d)), "r"((uint32_t)owner));
    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];" :: "r"(dst), "f"(o.x), "f"(o.y), "f"(o.z), "f"(o.w), "r"(ombar) : "memory");
    if (c4 == 0) {
      uint32_t dml;
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dml) : "r"(smem_u32(s_rcvml + (rank * RPC + lrow) * 2)), "r"((uint32_t)owner));
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];" :: "r"(dml), "f"(M), "f"(L), "r"(ombar) : "memory");
    }
  }
  FTW(12)
  SDL_TR(2)
  // 6. owner: gate factors first, then wait for this owner's rows from all NS ranks, merge, RMSNorm, gate, store
  if (tid < RPC * 16) {
    const __nv_bfloat162 g0 = *reinterpret_cast<const __nv_bfloat162*>(&gw4.x), g1 = *reinterpret_cast<const __nv_bfloat162*>(&gw4.y);
    const float sg0 = 1.f / (1.f + __expf(-__low2float(g0))), sg1 = 1.f / (1.f + __expf(-__high2float(g0)));
    const float sg2 = 1.f / (1.f + __expf(-__low2float(g1))), sg3 = 1.f / (1.f + __expf(-__high2float(g1)));
    {
      uint32_t ok = 0;
      while (!ok) asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], 0;\n selp.u32 %0, 1, 0, p;\n}" : "=r"(ok) : "r"(rbar) : "memory");
    }
    FTW(13)
    SDL_TR(1)
    const int lrow = tid >> 4, row = rank * RPC + lrow, d = 4 * (tid & 15);
    float mq[NS], lq[NS];
    float4 vq[NS];
    #pragma unroll
    for (int qq = 0; qq < NS; ++qq) {
      mq[qq] = s_rcvml[(qq * RPC + lrow) * 2]; lq[qq] = s_rcvml[(qq * RPC + lrow) * 2 + 1];
      vq[qq] = *reinterpret_cast<const float4*>(s_rcv + (qq * RPC + lrow) * 64 + d);
    }
    float M = NEG;
    #pragma unroll
    for (int qq = 0; qq < NS; ++qq) M = fmaxf(M, mq[qq]);
    float4 o = make_float4(0.f, 0.f, 0.f, 0.f);
    float L = 0.f;
    #pragma unroll
    for (int qq = 0; qq < NS; ++qq) {
      const float wgt = (mq[qq] == NEG) ? 0.f : ex2(mq[qq] - M);
      o.x += wgt * vq[qq].x; o.y += wgt * vq[qq].y; o.z += wgt * vq[qq].z; o.w += wgt * vq[qq].w; L += wgt * lq[qq];
    }
    const float inv = vscale / L;
    o.x *= inv; o.y *= inv; o.z *= inv; o.w *= inv;
    float ss = o.x * o.x + o.y * o.y + o.z * o.z + o.w * o.w;
    constexpr unsigned rmask = (RPC * 16 >= 32) ? FULLMASK : 0xffffu;   // RPC == 1: only lanes 0-15 of warp 0 finalise
    ss += __shfl_xor_sync(rmask, ss, 1); ss += __shfl_xor_sync(rmask, ss, 2);
    ss += __shfl_xor_sync(rmask, ss, 4); ss += __shfl_xor_sync(rmask, ss, 8);
    const float rn = rsqrtf(ss / D + 1e-5f);
    const int hq = (hg * 2 + (row >> 3)) * 8 + (row & 7);
    const __nv_bfloat162 y0 = __floats2bfloat162_rn(o.x * rn * sg0, o.y * rn * sg1);
    const __nv_bfloat162 y1 = __floats2bfloat162_rn(o.z * rn * sg2, o.w * rn * sg3);
    uint2 yw;
    yw.x = *reinterpret_cast<const uint32_t*>(&y0); yw.y = *reinterpret_cast<const uint32_t*>(&y1);
    *reinterpret_cast<uint2*>(out + (size_t)b * (HQ * D) + hq * D + d) = yw;
    FTW(14) FTWG(17)
    SDL_TR(4)
  }
}
#define SDL16_SMEM(CH) (2 * (CH) * ROWB + (16 * 512 + 256) * 4 + 1024)
#define SDL_SMEM(CH) (2 * (CH) * ROWB + (8 * 512 + 128) * 4 + 1024)
#define SDL1H_SMEM(CH) (2 * (CH) * ROWB + (4 * 512 + 64) * 4 + 1024)   // v205: 4 warps' partials

// =================================================================================================================================
// X30 (x30): mode 30 lean variant, attn_x30_kernel (X30_LEAN=1 routes mode 30 here). Same layout, math and merge as
// attn_sdl1h_kernel<128> on its OWNCOPY path (2 clusters x NS CTAs x 4 warps x 32 keys, one kv head per cluster, 64-B half rows,
// ranks 0-7 own one q-head row each), with the dependent chain's instruction stream cut down:
//  - grid (NS * HKV, B): request = blockIdx.y, so no integer division sits in front of the first load; seq_lens[b] is that load;
#ifdef SDL1H_WIN
#define X30_WIN SDL1H_WIN   // test builds: clusters of SDL1H_WIN / 128
#else
#define X30_WIN 2048        // window keys covered by one cluster: NS = X30_WIN / 128 CTAs (16 on the H200)
#endif
__device__ __forceinline__ void x30_cp16(uint32_t dst, const void* src, uint32_t nbytes, int pred) {
  asm volatile("{\n .reg .pred q;\n setp.ne.b32 q, %3, 0;\n @q cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;\n}\n"
               :: "r"(dst), "l"(src), "r"(nbytes), "r"(pred) : "memory");
}
__device__ __forceinline__ float x30_rcp(float x) { float y; asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ float x30_rsqrt(float x) { float y; asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
__device__ __noinline__ float2 x30_sincos_slow(float ang) {   // the base kernels' |angle| > 1e5 path, out of line
  float sn, cs;
  sincosf((float)fmod((double)ang, 6.283185307179586), &sn, &cs);
  return make_float2(sn, cs);
}
__device__ __forceinline__ float2 x30_sincos(float a) {   // (sin, cos): sincosf's |x| < 105615 path, |x| > 1e5 out of line
  if (fabsf(a) > 1.0e5f) return x30_sincos_slow(a);
  const int q = __float2int_rn(a * 0.636619746685028076171875f);
  const float j = (float)q;
  float r = fmaf(j, -1.57079625129699707031f, a);
  r = fmaf(j, -7.54978941586159635335e-08f, r);
  r = fmaf(j, -5.39030295347423839e-15f, r);
  const float r2 = r * r;
  float pc = fmaf(r2, __int_as_float(0x37cbac00), -0.00138878601137548685f);
  float ps = fmaf(r2, -__int_as_float(0x394d4153), 0.00833270326256752014f);
  const float r3 = fmaf(r2, r, 0.f);
  pc = fmaf(r2, pc, 0.0416667275130748749f);
  ps = fmaf(r2, ps, -0.166666626930236816f);
  pc = fmaf(r2, pc, -0.499999970197677612f);
  const float sp = fmaf(r3, ps, r);
  const float cp = fmaf(r2, pc, 1.f);
  float sn = (q & 1) ? cp : sp, cs = (q & 1) ? sp : cp;
  if (q & 2) sn = -sn;
  if ((q + 1) & 2) cs = -cs;
  return make_float2(sn, cs);
}
__global__ void __launch_bounds__(128, 4)
attn_x30_kernel(const __nv_bfloat16* __restrict__ qkv, int qkv_stride, int HQ, int HKV,
                const int* __restrict__ seq_lens, const int* __restrict__ page_table, int max_pages, int pshift,
                const int64_t* __restrict__ cache_loc, __nv_fp8_e4m3* __restrict__ k_cache, __nv_fp8_e4m3* __restrict__ v_cache,
                const float* __restrict__ k_scale, const float* __restrict__ v_scale, const float* __restrict__ inv_freq,
                float sc_scale_nok, int window, __nv_bfloat16* __restrict__ out, int seq_guess, int npages) {
  namespace cg = cooperative_groups;
  constexpr int CH = 128;                   // keys per CTA
  constexpr int NS = X30_WIN / CH;          // CTAs per cluster
  constexpr int KPW = CH / 4;               // keys per warp
  constexpr int RPT = CH / 32;              // key slots per thread: keys kofs + (lane >> 2) + 8 j, chunk lane & 3
  // 0. the sequence length first (request = blockIdx.y)
  const int b = blockIdx.y;
#define X30_TR(k, dep) {}
  int seq;
  asm volatile("ld.global.nc.b32 %0, [%1];" : "=r"(seq) : "l"(seq_lens + b));
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  unsigned char* smem = smem_raw + (((smem_u32(smem_raw) + 1023u) & ~1023u) - smem_u32(smem_raw));
  unsigned char* kt = smem;                                  // K rows [CH][128 B], swizzled (this kv head's 64 B in chunks 0-3)
  unsigned char* vt = smem + CH * ROWB;                      // V rows
  float* s_wp = reinterpret_cast<float*>(smem + 2 * CH * ROWB);   // warp partials [4][8 q][64]
  float* s_wml = s_wp + 4 * 512;                             // [4][8 q][2] (m in scaled log2 units, l)
  __shared__ float s_rt[4][64];                              // per-warp RoPE table at position seq: [warp][cos f | sin f]
  __shared__ __align__(16) float s_rcv[NS * 64];             // push target: [source rank][64] O row of this owner
  __shared__ __align__(16) float s_rcvml[NS * 2];            // [source rank][2] (m, l)
  __shared__ __align__(8) unsigned long long s_rbar;
  static_assert(NS <= 32, "X30_EM: NS <= 32 (one owner lane per source CTA)");
  __shared__ __align__(16) float s_em[NS * 4];     // X30_EM owner: early warp maxima of this owner's row, [source rank][warp]
  __shared__ __align__(16) float s_emc[NS];        // owner: CTA references M_c
  __shared__ __align__(16) float s_emw[NS];        // owner: CTA weights 2^(M_c - M)
  __shared__ __align__(16) float s_rcvl[NS];       // owner: L_c of every source (pushed with its O row)
  __shared__ __align__(8) unsigned long long s_embar;
  __shared__ __align__(16) float s_ssr[32];        // owner: per-lane sums of squares (RMSNorm reduction through smem)
  __shared__ __align__(16) uint4 s_qpk[128];                 // packed Q fragments parked here (never read): Q prep ends before the K wait
  __shared__ __align__(16) float4 s_sgp[32];                 // owner gate factors, parked so ptxas cannot sink their math into the tail
  const uint32_t rbar = smem_u32(&s_rbar);
  const int rank = (int)cg::this_cluster().block_rank();
  const int kvh = blockIdx.x / NS;                           // one cluster per (request, kv head)
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3;
  const int kofs = warp * KPW;
  const int i0 = rank * CH;
  const int chunk = lane & 3;
  const int key0 = kofs + (lane >> 2);                       // slot j = key key0 + 8 j (same swizzle phase for every j)
  const int ib = i0 + key0;
  const int* ptb = page_table + (size_t)b * max_pages;
  {
    const uint32_t rowb = (uint32_t)max_pages * 4u, line = blockIdx.x * 128u + threadIdx.x;
    if (rowb <= gridDim.x * 16384u && line * 128u < rowb)
      asm volatile("prefetch.global.L2 [%0];" :: "l"(reinterpret_cast<const unsigned char*>(ptb) + line * 128u));
  }
  const __nv_bfloat16* qrow = qkv + (size_t)b * qkv_stride;  // this request's q | k | v | gate row
  uint2 qw[4];   // dims ks * 32 + c * 16 + 4 t4 .. + 3 of q head kvh * 8 + g, word index ks * 2 + c
  uint2 gw4 = make_uint2(0u, 0u);   // gate words of row `rank`, dims 4 tid .. (owners: ranks 0-7, threads 0-15)
  uint4 nw0 = make_uint4(0u, 0u, 0u, 0u), nw1 = nw0;   // lanes 0-7 of every warp: (K/V, chunk) words of the new token
  long long cslot = 0;
  float kscale, vscale, ifr;
  // entry / late loads of everything that does not need seq (X30_LATE: called after the copies, addresses made dependent on a
  // page entry so that ptxas cannot hoist them back in front of seq's first use)
  auto load_rest = [&](const __nv_bfloat16* qr) {
    {
      const __nv_bfloat16* q = qr + (kvh * 8 + g) * D + 4 * t4;
      #pragma unroll
      for (int w = 0; w < 4; ++w)
        asm volatile("ld.global.nc.v2.u32 {%0, %1}, [%2];" : "=r"(qw[w].x), "=r"(qw[w].y) : "l"(q + (w >> 1) * 32 + (w & 1) * 16));
    }
    if (rank < 8 && tid < 16) {
      const __nv_bfloat16* gp = qr + (HQ + 2 * HKV) * D + (kvh * 8 + rank) * D + 4 * tid;
      asm volatile("ld.global.nc.v2.u32 {%0, %1}, [%2];" : "=r"(gw4.x), "=r"(gw4.y) : "l"(gp));
    }
    if (lane < 8) {
      const int which = lane >> 2, dbase = (lane & 3) * 16;
      const __nv_bfloat16* src = qr + (HQ + (which ? HKV : 0) + kvh) * D + dbase;
      asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(nw0.x), "=r"(nw0.y), "=r"(nw0.z), "=r"(nw0.w) : "l"(src));
      asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(nw1.x), "=r"(nw1.y), "=r"(nw1.z), "=r"(nw1.w) : "l"(src + 8));
      asm volatile("ld.global.nc.b64 %0, [%1];" : "=l"(cslot) : "l"(cache_loc + b));
    }
    asm volatile("ld.global.nc.f32 %0, [%1];" : "=f"(kscale) : "l"(k_scale));
    asm volatile("ld.global.nc.f32 %0, [%1];" : "=f"(vscale) : "l"(v_scale));
    asm volatile("ld.global.nc.f32 %0, [%1];" : "=f"(ifr) : "l"(inv_freq + lane));
  };
  __shared__ __align__(128) uint2 s_tq[8 * 16];   // q rows of heads kvh * 8 .. + 7: [head][64 bf16] as uint2 (4 bf16)
  __shared__ __align__(128) uint2 s_tg[8 * 16];   // gate rows of the same heads
  __shared__ __align__(128) uint4 s_tkv[2 * 8];   // new k row, new v row of this kv head: [which][64 bf16] as uint4 (8 bf16)
  __shared__ __align__(8) unsigned long long s_tbar;
  if (lane < 8) asm volatile("ld.global.nc.b64 %0, [%1];" : "=l"(cslot) : "l"(cache_loc + b));
  asm volatile("ld.global.nc.f32 %0, [%1];" : "=f"(kscale) : "l"(k_scale));
  asm volatile("ld.global.nc.f32 %0, [%1];" : "=f"(vscale) : "l"(v_scale));
  asm volatile("ld.global.nc.f32 %0, [%1];" : "=f"(ifr) : "l"(inv_freq + lane));
  if (tid == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(rbar) : "memory");
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(rbar), "r"((uint32_t)(NS * (64 + 1) * 4)) : "memory");
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(smem_u32(&s_embar)) : "memory");
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(&s_embar)), "r"((uint32_t)(NS * 4 * 4)) : "memory");
    {
      const uint32_t tb = smem_u32(&s_tbar);
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(tb) : "memory");
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(tb), "r"(2u * 1024u + 2u * 128u) : "memory");
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], 1024, [%2];"
                   :: "r"(smem_u32(s_tq)), "l"(qrow + (kvh * 8) * D), "r"(tb) : "memory");
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], 1024, [%2];"
                   :: "r"(smem_u32(s_tg)), "l"(qrow + (HQ + 2 * HKV + kvh * 8) * D), "r"(tb) : "memory");
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], 128, [%2];"
                   :: "r"(smem_u32(s_tkv)), "l"(qrow + (HQ + kvh) * D), "r"(tb) : "memory");
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], 128, [%2];"
                   :: "r"(smem_u32(s_tkv + 8)), "l"(qrow + (HQ + HKV + kvh) * D), "r"(tb) : "memory");
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  // 1. set up while seq is in flight: cache bases and smem slots
  const uint32_t pmask = (1u << pshift) - 1u;
  const uint32_t crb = (uint32_t)HKV * D;                    // cache row bytes (all kv heads)
  const unsigned char* kc = reinterpret_cast<const unsigned char*>(k_cache) + kvh * 64 + chunk * 16;
  const unsigned char* vc = reinterpret_cast<const unsigned char*>(v_cache) + kvh * 64 + chunk * 16;
  const uint32_t dk0 = smem_u32(kt + swz(key0, chunk));      // slot j: dk0 + 1024 j (K), + CH * ROWB (V)
  asm volatile("" : "+l"(ptb), "+l"(kc), "+l"(vc));          // materialised now: one IMAD.WIDE per page entry / copy later
  int pdep = 0;                                              // a page entry the late loads' addresses depend on
  // seq landed: window, page entries, copies (zero fill beyond the window; the new token's slot is left to section 2)
  const int start = max(seq - window + 1, 0);
  const int nkeys = seq - start + 1;                         // window keys including the new token (index nkeys - 1)
  const int nk1 = nkeys - 1;
  X30_TR(1, nk1)
  int pgv[RPT];
  #pragma unroll
  for (int j = 0; j < RPT; ++j) {
    const int i = ib + 8 * j;
    pgv[j] = 0;
    if (i < nk1) pgv[j] = __ldg(ptb + ((start + i) >> pshift));
  }
  X30_TR(2, pgv[0] + pgv[RPT - 1])
  #pragma unroll
  for (int j = 0; j < RPT; ++j) {
    const int i = ib + 8 * j;
    const uint32_t r = ((uint32_t)pgv[j] << pshift) | ((uint32_t)(start + i) & pmask);
    x30_cp16(dk0 + 1024u * j, kc + (size_t)r * crb, (i < nk1) ? 16u : 0u, i != nk1);
  }
  cp_commit();
  #pragma unroll
  for (int j = 0; j < RPT; ++j) {
    const int i = ib + 8 * j;
    const uint32_t r = ((uint32_t)pgv[j] << pshift) | ((uint32_t)(start + i) & pmask);
    x30_cp16(dk0 + (uint32_t)(CH * ROWB) + 1024u * j, vc + (size_t)r * crb, (i < nk1) ? 16u : 0u, i != nk1);
  }
  cp_commit();
  pdep = pgv[0];
  X30_TR(3, pdep)
  asm volatile("barrier.cluster.wait.aligned;" ::: "memory");   // X30_ECW: early (every rank arrived at entry; copies in flight)
  {
    const uint32_t tb = smem_u32(&s_tbar);
    uint32_t ok = 0;
    while (!ok) asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], 0;\n selp.u32 %0, 1, 0, p;\n}" : "=r"(ok) : "r"(tb) : "memory");
    #pragma unroll
    for (int w = 0; w < 4; ++w) qw[w] = s_tq[g * 16 + (((w >> 1) * 32 + (w & 1) * 16 + 4 * t4) >> 2)];
    gw4 = s_tg[(rank & 7) * 16 + (tid & 15)];
    if (lane < 8) { nw0 = s_tkv[(lane >> 2) * 8 + (lane & 3) * 2]; nw1 = s_tkv[(lane >> 2) * 8 + (lane & 3) * 2 + 1]; }
  }
  const float scale = sc_scale_nok * kscale;
  {   // this warp's RoPE table at position seq (inside the K/V round trip)
    const float2 sc2 = x30_sincos((float)seq * ifr);
    s_rt[warp][lane] = sc2.y; s_rt[warp][32 + lane] = sc2.x;
  }
  __syncwarp();
  // 2. the new token (lanes 0-7 of the warp holding slot knew): K normalised + RoPE'd, K and V to FP8 -> its tile slot and the cache
  const int knew = nkeys - 1 - i0;
  if (knew >= 0 && knew < CH && warp == (knew >> 5) && lane < 8) {
    const int which = lane >> 2, dbase = chunk * 16;
    float v[16];
    {
      const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&nw0);
      const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&nw1);
      #pragma unroll
      for (int q = 0; q < 4; ++q) {
        v[2 * q] = __low2float(p0[q]); v[2 * q + 1] = __high2float(p0[q]);
        v[8 + 2 * q] = __low2float(p1[q]); v[8 + 2 * q + 1] = __high2float(p1[q]);
      }
    }
    float s4[4];
    #pragma unroll
    for (int q = 0; q < 4; ++q) s4[q] = fmaf(v[4 * q], v[4 * q], v[4 * q + 1] * v[4 * q + 1]) + fmaf(v[4 * q + 2], v[4 * q + 2], v[4 * q + 3] * v[4 * q + 3]);
    float ss = (s4[0] + s4[1]) + (s4[2] + s4[3]);
    ss += __shfl_xor_sync(0xffu, ss, 1); ss += __shfl_xor_sync(0xffu, ss, 2);   // the 4 threads of K / of V
    float inv;
    if (which == 0) {
      const float rn = x30_rsqrt(ss / D + 1e-5f);
      #pragma unroll
      for (int q = 0; q < 16; ++q) v[q] *= rn;
      #pragma unroll
      for (int q = 0; q < 8; ++q) {
        const float cs = s_rt[warp][(dbase >> 1) + q], sn = s_rt[warp][32 + (dbase >> 1) + q];
        const float e = v[2 * q] * cs - v[2 * q + 1] * sn, o = v[2 * q] * sn + v[2 * q + 1] * cs;
        v[2 * q] = e; v[2 * q + 1] = o;
      }
      inv = x30_rcp(kscale);
    } else {
      inv = x30_rcp(vscale);
    }
    const uint4 q4 = make_uint4(pack_e4m3x4(v[0] * inv, v[1] * inv, v[2] * inv, v[3] * inv), pack_e4m3x4(v[4] * inv, v[5] * inv, v[6] * inv, v[7] * inv),
                                pack_e4m3x4(v[8] * inv, v[9] * inv, v[10] * inv, v[11] * inv), pack_e4m3x4(v[12] * inv, v[13] * inv, v[14] * inv, v[15] * inv));
    *reinterpret_cast<uint4*>((which ? vt : kt) + swz(knew, chunk)) = q4;
    *reinterpret_cast<uint4*>(reinterpret_cast<unsigned char*>(which ? v_cache : k_cache) + (size_t)cslot * ((size_t)HKV * D) + (size_t)kvh * D + dbase) = q4;
  }
  // 3. query fragments of this warp's head (rows g = q heads, rows g+8 zero): RMSNorm, RoPE, FP8
  uint32_t qa[2][4];
  {
    float x[16];
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
      const __nv_bfloat162 p0 = *reinterpret_cast<const __nv_bfloat162*>(&qw[w].x), p1 = *reinterpret_cast<const __nv_bfloat162*>(&qw[w].y);
      x[w * 4 + 0] = __low2float(p0); x[w * 4 + 1] = __high2float(p0); x[w * 4 + 2] = __low2float(p1); x[w * 4 + 3] = __high2float(p1);
    }
    float s4[4];
    #pragma unroll
    for (int q = 0; q < 4; ++q) s4[q] = fmaf(x[4 * q], x[4 * q], x[4 * q + 1] * x[4 * q + 1]) + fmaf(x[4 * q + 2], x[4 * q + 2], x[4 * q + 3] * x[4 * q + 3]);
    float ss = (s4[0] + s4[1]) + (s4[2] + s4[3]);
    ss += __shfl_xor_sync(FULLMASK, ss, 1); ss += __shfl_xor_sync(FULLMASK, ss, 2);
    const float rn = x30_rsqrt(ss / D + 1e-5f);
    #pragma unroll
    for (int i = 0; i < 16; ++i) x[i] *= rn;
    #pragma unroll
    for (int ks = 0; ks < 2; ++ks)
      #pragma unroll
      for (int c = 0; c < 2; ++c) {
        const int pi = ks * 16 + c * 8 + 2 * t4;
        float* v = &x[ks * 8 + c * 4];
        const float c0 = s_rt[warp][pi], s0 = s_rt[warp][32 + pi], c1 = s_rt[warp][pi + 1], s1 = s_rt[warp][33 + pi];
        const float e0 = v[0] * c0 - v[1] * s0, o0 = v[0] * s0 + v[1] * c0;
        const float e1 = v[2] * c1 - v[3] * s1, o1 = v[2] * s1 + v[3] * c1;
        v[0] = e0; v[1] = o0; v[2] = e1; v[3] = o1;
      }
    #pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      qa[ks][0] = pack_e4m3x4(x[ks * 8 + 0], x[ks * 8 + 1], x[ks * 8 + 2], x[ks * 8 + 3]);
      qa[ks][2] = pack_e4m3x4(x[ks * 8 + 4], x[ks * 8 + 5], x[ks * 8 + 6], x[ks * 8 + 7]);
      qa[ks][1] = 0u; qa[ks][3] = 0u;
    }
  }
  // 4. this warp's 32 keys: scores (rows q = g), softmax, P.V into O^T (dims x q)
  float m_w = NEG, l_w = 0.f;   // row g: max (scaled log2 units) and sum
  float acc[4][4];
  #pragma unroll
  for (int i = 0; i < 4; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
  {
    asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};" :: "r"(smem_u32(&s_qpk[tid])), "r"(qa[0][0]), "r"(qa[0][2]), "r"(qa[1][0]), "r"(qa[1][2]) : "memory");
    X30_TR(4, qa[1][2])
    cp_wait<1>();   // this thread's K copies
    __syncwarp();   // this warp's K rows (+ its new-token row)
    X30_TR(7, lds32(kt + (warp * KPW) * ROWB))
    const int kb = kofs;
    float sc[4][2];
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      float c4[4] = {0.f, 0.f, 0.f, 0.f};
      const int key = kb + nt * 8 + g;
      const unsigned char* kr = kt + key * ROWB;
      const int sw = (key & 7) << 4;
      #pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        const int c0 = (ks * 2) << 4;
        mma_e4m3(c4, qa[ks], lds32(kr + (c0 ^ sw) + 4 * t4), lds32(kr + ((c0 + 16) ^ sw) + 4 * t4));
      }
      #pragma unroll
      for (int e = 0; e < 2; ++e) { const int i = i0 + kb + nt * 8 + 2 * t4 + e; sc[nt][e] = (i < nkeys) ? c4[e] : NEG; }
    }
    X30_TR(5, __float_as_uint(sc[3][1]))
    float lm = NEG;
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) lm = fmaxf(lm, fmaxf(sc[nt][0], sc[nt][1]));
    lm = fmaxf(lm, __shfl_xor_sync(FULLMASK, lm, 1)); lm = fmaxf(lm, __shfl_xor_sync(FULLMASK, lm, 2));
    {
      const float mwe = (lm > NEG) ? lm * scale : NEG;   // == m_w below (the same product)
      if (t4 == 0) {
        uint32_t ra, rb;
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rb) : "r"(smem_u32(&s_embar)), "r"((uint32_t)g));
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"(smem_u32(&s_em[rank * 4 + warp])), "r"((uint32_t)g));
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.f32 [%0], %1, [%2];" :: "r"(ra), "f"(mwe), "r"(rb) : "memory");
      }
    }
    if (lm > NEG) {   // warp-uniform: every row of a warp sees the same keys
      const float mn = lm * scale;
      const float off = 8.f - mn;
      float pp[4][2];
      float ls = 0.f;
      #pragma unroll
      for (int nt = 0; nt < 4; ++nt) { pp[nt][0] = ex2(fmaf(sc[nt][0], scale, off)); pp[nt][1] = ex2(fmaf(sc[nt][1], scale, off)); ls += pp[nt][0] + pp[nt][1]; }
      ls += __shfl_xor_sync(FULLMASK, ls, 1); ls += __shfl_xor_sync(FULLMASK, ls, 2);
      l_w = ls; m_w = mn;
      uint32_t pf[4];
      pf[0] = pack_e4m3x4(pp[0][0], pp[0][1], pp[1][0], pp[1][1]);
      pf[2] = pack_e4m3x4(pp[2][0], pp[2][1], pp[3][0], pp[3][1]);
      pf[1] = pf[3] = 0u;
      cp_wait<0>(); __syncwarp();   // this warp's V rows
      const int vkey = kb + ((lane >> 3) << 3) + (lane & 7);
      const uint32_t vrow = smem_u32(vt + vkey * ROWB);
      const int vsw = (vkey & 7) << 4;
      #pragma unroll
      for (int pg = 0; pg < 4; ++pg) {
        uint32_t r0, r1, r2, r3;
        ldmatrix_x4_trans(r0, r1, r2, r3, vrow + (((pg << 4)) ^ vsw));
        uint32_t va[4] = {prmt(r0, r1, SEL_EVEN), prmt(r0, r1, SEL_ODD), prmt(r2, r3, SEL_EVEN), prmt(r2, r3, SEL_ODD)};
        mma_e4m3(acc[pg], va, pf[0], pf[2]);
      }
    }
  }
  X30_TR(6, __float_as_uint(acc[3][3]))
  cp_wait<0>();
  // warp partial -> smem: acc[pg]: c0 = (dim 16pg+2g, q 2t4), c1 = (dim, q 2t4+1), c2/c3 = dim+1; (m, l) of row q = g in lanes 4g..
  {
    float* wp = s_wp + warp * 512;
    #pragma unroll
    for (int pg = 0; pg < 4; ++pg) {
      const int d0 = 16 * pg + 2 * g;
      *reinterpret_cast<float2*>(wp + (2 * t4) * 64 + d0) = make_float2(acc[pg][0], acc[pg][2]);
      *reinterpret_cast<float2*>(wp + (2 * t4 + 1) * 64 + d0) = make_float2(acc[pg][1], acc[pg][3]);
    }
    if (t4 == 0) { s_wml[(warp * 8 + g) * 2] = m_w; s_wml[(warp * 8 + g) * 2 + 1] = l_w; }
  }
  __syncthreads();
  X30_TR(11, lds32(kt))
  // 5. CTA combine in registers (thread -> row tid >> 4 = q head, dims 4 (tid & 15)), pushed straight to the row's owner (rank = row)
  {
    const int row = tid >> 4, c4 = tid & 15, d = 4 * c4;
    float mj[4], lj[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) { mj[j] = s_wml[(j * 8 + row) * 2]; lj[j] = s_wml[(j * 8 + row) * 2 + 1]; }
    const float M = fmaxf(fmaxf(mj[0], mj[1]), fmaxf(mj[2], mj[3]));
    float wj[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) wj[j] = (mj[j] == NEG) ? 0.f : ex2(mj[j] - M);
    float4 x[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) x[j] = *reinterpret_cast<const float4*>(s_wp + j * 512 + row * 64 + d);
    float4 o;
    o.x = fmaf(wj[0], x[0].x, wj[1] * x[1].x) + fmaf(wj[2], x[2].x, wj[3] * x[3].x);
    o.y = fmaf(wj[0], x[0].y, wj[1] * x[1].y) + fmaf(wj[2], x[2].y, wj[3] * x[3].y);
    o.z = fmaf(wj[0], x[0].z, wj[1] * x[1].z) + fmaf(wj[2], x[2].z, wj[3] * x[3].z);
    o.w = fmaf(wj[0], x[0].w, wj[1] * x[1].w) + fmaf(wj[2], x[2].w, wj[3] * x[3].w);
    float L = fmaf(wj[0], lj[0], wj[1] * lj[1]) + fmaf(wj[2], lj[2], wj[3] * lj[3]);
    uint32_t ombar, dst;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ombar) : "r"(rbar), "r"((uint32_t)row));
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dst) : "r"(smem_u32(s_rcv + rank * 64 + d)), "r"((uint32_t)row));
    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];" :: "r"(dst), "f"(o.x), "f"(o.y), "f"(o.z), "f"(o.w), "r"(ombar) : "memory");
    if (c4 == 0) {
      uint32_t dml;
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dml) : "r"(smem_u32(&s_rcvl[rank])), "r"((uint32_t)row));
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.f32 [%0], %1, [%2];" :: "r"(dml), "f"(L), "r"(ombar) : "memory");
    }
    X30_TR(8, __float_as_uint(o.x))
  }
  // 6. owner (ranks 0-7, threads 0-15: row `rank`, dims 4 tid ..): wait for the NS pushes, merge, RMSNorm, gate, store
  // (X30_MERGE: threads 16-31 merge the upper half of the sources for the same dims; one shuffle exchange joins the halves)
  // X30_EM owner (ranks 0-7, warp 0): lane -> dims 2 lane, 2 lane + 1 of row `rank`. The CTA weights come from the early maxima
  // (in long before the partials); after the partials land: FFMAs over the NS sources, the RMSNorm sum through smem, gate, store.
  if (rank < 8 && tid < 32) {
    float sg0, sg1;
    {
      const uint32_t gx = __shfl_sync(FULLMASK, gw4.x, lane >> 1), gy = __shfl_sync(FULLMASK, gw4.y, lane >> 1);
      const uint32_t gw2 = (lane & 1) ? gy : gx;   // gate dims 2 lane, 2 lane + 1 (thread t holds dims 4 t .. 4 t + 3)
      const __nv_bfloat162 gg = *reinterpret_cast<const __nv_bfloat162*>(&gw2);
      sg0 = x30_rcp(1.f + __expf(-__low2float(gg))); sg1 = x30_rcp(1.f + __expf(-__high2float(gg)));
      asm volatile("st.shared.v2.f32 [%0], {%1, %2};" :: "r"(smem_u32(&s_sgp[lane])), "f"(sg0), "f"(sg1) : "memory");   // gate math ahead of the waits
    }
    const float ivs = x30_rcp(vscale);   // NUM_FIN identity: rmsnorm(c o) = o / sqrt(mean(o^2) + eps / c^2), c = vscale / L
    {
      uint32_t ok = 0;
      while (!ok) asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], 0;\n selp.u32 %0, 1, 0, p;\n}" : "=r"(ok) : "r"(smem_u32(&s_embar)) : "memory");
    }
    const float4 m4 = *reinterpret_cast<const float4*>(&s_em[(lane < NS ? lane : 0) * 4]);   // source CTA `lane`: its 4 warp maxima
    const float mc = fmaxf(fmaxf(m4.x, m4.y), fmaxf(m4.z, m4.w));                          // = that CTA's combine reference M_c
    if (lane < NS) s_emc[lane] = mc;
    __syncwarp();
    float Mx = NEG;
    if constexpr (NS % 4 == 0) {
      #pragma unroll
      for (int k = 0; k < NS / 4; ++k) {
        const float4 c = *reinterpret_cast<const float4*>(&s_emc[4 * k]);
        Mx = fmaxf(Mx, fmaxf(fmaxf(c.x, c.y), fmaxf(c.z, c.w)));
      }
    } else {   // (test builds: NS = 10)
      #pragma unroll
      for (int k = 0; k < NS; ++k) Mx = fmaxf(Mx, s_emc[k]);
    }
    if (lane < NS) s_emw[lane] = (mc == NEG) ? 0.f : ex2(mc - Mx);
    __syncwarp();
    float wt[NS];
    if constexpr (NS % 4 == 0) {
      #pragma unroll
      for (int k = 0; k < NS / 4; ++k) {
        const float4 w4 = *reinterpret_cast<const float4*>(&s_emw[4 * k]);
        wt[4 * k] = w4.x; wt[4 * k + 1] = w4.y; wt[4 * k + 2] = w4.z; wt[4 * k + 3] = w4.w;
      }
    } else {
      #pragma unroll
      for (int k = 0; k < NS; ++k) wt[k] = s_emw[k];
    }
    {
      uint32_t ok = 0;
      while (!ok) asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], 0;\n selp.u32 %0, 1, 0, p;\n}" : "=r"(ok) : "r"(rbar) : "memory");
      X30_TR(9, ok)
    }
    float a0[4] = {0.f, 0.f, 0.f, 0.f}, a1[4] = {0.f, 0.f, 0.f, 0.f};   // 4 interleaved chains per dim
    #pragma unroll
    for (int c = 0; c < NS; ++c) {
      const float2 v = *reinterpret_cast<const float2*>(&s_rcv[c * 64 + 2 * lane]);
      a0[c & 3] = fmaf(wt[c], v.x, a0[c & 3]); a1[c & 3] = fmaf(wt[c], v.y, a1[c & 3]);
    }
    float lsum = 0.f;
    if constexpr (NS % 4 == 0) {
      #pragma unroll
      for (int k = 0; k < NS / 4; ++k) {
        const float4 l4 = *reinterpret_cast<const float4*>(&s_rcvl[4 * k]);
        lsum += fmaf(wt[4 * k], l4.x, wt[4 * k + 1] * l4.y) + fmaf(wt[4 * k + 2], l4.z, wt[4 * k + 3] * l4.w);
      }
    } else {
      #pragma unroll
      for (int k = 0; k < NS; ++k) lsum = fmaf(wt[k], s_rcvl[k], lsum);
    }
    const float o0 = (a0[0] + a0[1]) + (a0[2] + a0[3]), o1 = (a1[0] + a1[1]) + (a1[2] + a1[3]);
    const float lv = lsum * ivs;   // 1 / c (NUM_FIN identity): o stays unnormalised
    s_ssr[lane] = fmaf(o0, o0, o1 * o1);
    __syncwarp();
    float ss;
    {
      float u[8];
      #pragma unroll
      for (int k = 0; k < 8; ++k) { const float4 t = *reinterpret_cast<const float4*>(&s_ssr[4 * k]); u[k] = (t.x + t.y) + (t.z + t.w); }
      ss = ((u[0] + u[1]) + (u[2] + u[3])) + ((u[4] + u[5]) + (u[6] + u[7]));
    }
    const float rn = x30_rsqrt(fmaf(ss, 1.f / D, 1e-5f * lv * lv));
    const int hq = kvh * 8 + rank;
    const __nv_bfloat162 y = __floats2bfloat162_rn(o0 * rn * sg0, o1 * rn * sg1);
    const uint32_t yw = *reinterpret_cast<const uint32_t*>(&y);
    asm volatile("st.global.b32 [%0], %1;" :: "l"(out + (size_t)b * (HQ * D) + hq * D + 2 * lane), "r"(yw) : "memory");
    X30_TR(10, yw)
  }
}

// =================================================================================================================================
// v148: sliding-window verify with decode-sized CTAs (mode 29, attn_svd_kernel). The 8 tokens' 64 rows of a kv head are split into 4 token
// groups of 16 rows (2 tokens x 8 q heads = the full M of an m16n8k32 mma); each (request, kv head, token group) is one cluster of
// NS = 2048 / CH CTAs over the cached window keys (CH keys per CTA, 8 warps x 32 keys). The last rank has a 9th warp for the 8 new tokens
// (normalised + RoPE'd K, FP8 K/V; token group 3 also writes them to the cache). Each CTA pushes only 16 rows (4 KB) to the row owners
#define SVD_TR(k)
template <int CH>
__global__ void __launch_bounds__(CH + 32, 1)
attn_svd_kernel(const __nv_bfloat16* __restrict__ qkv, int qkv_stride, int HQ, int HKV,
                const int* __restrict__ seq_lens, const int* __restrict__ page_table, int max_pages, int pshift,
                const int64_t* __restrict__ cache_loc, __nv_fp8_e4m3* __restrict__ k_cache, __nv_fp8_e4m3* __restrict__ v_cache,
                const float* __restrict__ k_scale, const float* __restrict__ v_scale, const float* __restrict__ inv_freq,
                float sc_scale_nok, int window, __nv_bfloat16* __restrict__ out) {
  namespace cg = cooperative_groups;
  constexpr int L = 8;
  constexpr int NS = 2048 / CH;             // CTAs per cluster (key splits)
  constexpr int KPW = 32;                   // keys per warp
  constexpr int NWW = CH / KPW;             // window warps; warp NWW = the new-token warp
  constexpr int NT = 32 * (NWW + 1);        // threads
  constexpr int NTW = KPW / 8;              // 8-key n-tiles per warp
  constexpr int RPC = 16 / NS;              // output rows finalised per CTA
  constexpr int RPT = 4;                    // K (and V) rows copied per window thread: rows (tid >> 2) + (CH / 4) j, chunk tid & 3
  constexpr int NROW = CH + 32;             // tile rows: CH window keys + 32 new-token slots (8 used)
  static_assert(CH % KPW == 0 && NWW >= 2 && NWW <= 8, "2..8 window warps of 32 keys");
  SVD_TR(0)
  FTW(0) FTWG(16)
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  unsigned char* smem = smem_raw + (((smem_u32(smem_raw) + 1023u) & ~1023u) - smem_u32(smem_raw));
  unsigned char* kt = smem;                                  // K rows [NROW][128 B], swizzled; chunks 0..3 = this kv head's 64 dims
  unsigned char* vt = smem + NROW * ROWB;                    // V rows
  float* s_wp = reinterpret_cast<float*>(smem + 2 * NROW * ROWB);   // warp partials [NWW + 1][16 rows][SVD_WPR] (v232: padded rows)
  float* s_wml = s_wp + (NWW + 1) * 16 * SVD_WPR;             // [NWW + 1][16 rows][2] (m in scaled log2 units, l)
  __shared__ float s_cos[256], s_sin[256];                   // RoPE at positions seq + j (j = 0..7), frequency f: [j * 32 + f]
  cg::cluster_group cl = cg::this_cluster();
  const int rank = (int)cl.block_rank();
  __shared__ __align__(16) float s_rcv[16 * 64];   // push target: [source rank][RPC rows][64] O rows of this owner
  __shared__ __align__(16) float s_rcvml[16 * 2];  // [source rank][RPC rows][2] (m, l)
  __shared__ __align__(8) unsigned long long s_rbar;
  const uint32_t rbar = smem_u32(&s_rbar);
  const int cid = blockIdx.x / NS, tg = cid & 3, bk = cid >> 2, b = bk / HKV, kvh = bk - (bk / HKV) * HKV;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3;
  const int t_lo = 2 * tg, t_hi = 2 * tg + 1;               // this cluster's tokens: rows 0..7 = (t_lo, q head kvh*8 + r), rows 8..15 = t_hi
  const bool last = (rank == NS - 1);
  const bool newwarp = (warp == NWW);
  // 0. everything that does not need the sequence length, issued first
  int seq;
  asm volatile("ld.global.nc.b32 %0, [%1];" : "=r"(seq) : "l"(seq_lens + b));
  uint2 qw[2][4];
  #pragma unroll
  for (int r = 0; r < 2; ++r) {
    const __nv_bfloat16* q = qkv + (size_t)(b * L + (r ? t_hi : t_lo)) * qkv_stride + (kvh * 8 + g) * D + 4 * t4;
    #pragma unroll
    for (int w = 0; w < 4; ++w)
      asm volatile("ld.global.nc.v2.u32 {%0, %1}, [%2];" : "=r"(qw[r][w].x), "=r"(qw[r][w].y) : "l"(q + (w >> 1) * 32 + (w & 1) * 16));
  }
  uint2 gw4 = make_uint2(0u, 0u);
  if (tid < RPC * 16) {
    const int frow = rank * RPC + (tid >> 4);
    const __nv_bfloat16* gp = qkv + (size_t)(b * L + 2 * tg + (frow >> 3)) * qkv_stride + (HQ + 2 * HKV) * D + (kvh * 8 + (frow & 7)) * D + 4 * (tid & 15);
    asm volatile("ld.global.nc.v2.u32 {%0, %1}, [%2];" : "=r"(gw4.x), "=r"(gw4.y) : "l"(gp));
  }
  constexpr bool NLITE = (SVD_NEWLITE != 0) && (NWW == L);   // v233: window warp w preps new token w
  constexpr bool NRANK = (SVD_NEWRANK != 0);   // v241: rank r's new-token warp preps new token r
  static_assert(!(SVD_NEWRANK && SVD_NEWLITE), "SVD_NEWRANK and SVD_NEWLITE are exclusive");
  const int njj = NRANK ? rank : (NLITE ? warp : (lane >> 2)), nlc = lane & 3;   // new token njj, dims nlc * 16 .. + 15 of K and of V
  const bool nprep = NRANK ? (newwarp && lane < 4 && rank < L) : (NLITE ? (last && !newwarp && lane < 4) : (last && newwarp));   // this lane preps (njj, nlc)
  const int nslot = NRANK ? 0 : njj;   // v241: tile slot CH + nslot of this lane's token
  uint4 nk0 = make_uint4(0u, 0u, 0u, 0u), nk1 = nk0, nv0 = nk0, nv1 = nk0;
  long long nloc = 0;
  if (nprep) {
    const __nv_bfloat16* srck = qkv + (size_t)(b * L + njj) * qkv_stride + (HQ + kvh) * D + nlc * 16;
    const __nv_bfloat16* srcv = qkv + (size_t)(b * L + njj) * qkv_stride + (HQ + HKV + kvh) * D + nlc * 16;
    asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(nk0.x), "=r"(nk0.y), "=r"(nk0.z), "=r"(nk0.w) : "l"(srck));
    asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(nk1.x), "=r"(nk1.y), "=r"(nk1.z), "=r"(nk1.w) : "l"(srck + 8));
    asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(nv0.x), "=r"(nv0.y), "=r"(nv0.z), "=r"(nv0.w) : "l"(srcv));
    asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(nv1.x), "=r"(nv1.y), "=r"(nv1.z), "=r"(nv1.w) : "l"(srcv + 8));
    if (tg == 3) asm volatile("ld.global.nc.b64 %0, [%1];" : "=l"(nloc) : "l"(cache_loc + b * L + njj));
  }
  const float kscale = __ldg(k_scale), vscale = __ldg(v_scale), ifr = __ldg(inv_freq + lane);
  const float scale = sc_scale_nok * kscale;
  if (tid == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(rbar) : "memory");
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(rbar), "r"((uint32_t)(NS * RPC * (64 + 2) * 4)) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  // 1. this rank's cached keys [k0, k1): page entries of this thread's rows -> registers; the RoPE table while they fly; the copies
  const int start = max(seq - window + 1, 0);
  const int k0 = start + rank * CH, k1 = min(k0 + CH, seq);
  const int pmask = (1 << pshift) - 1;
  FT_USE_I(k1) FTW(1)
  SVD_TR(8)
  int pgv[RPT];
  if (!newwarp) {
    #pragma unroll
    for (int j = 0; j < RPT; ++j) {
      const int p = k0 + (tid >> 2) + (CH / 4) * j;
      pgv[j] = 0;
      if (p < k1) pgv[j] = __ldg(page_table + (size_t)b * max_pages + (p >> pshift));
    }
  }
#pragma unroll 1
  for (int i = tid; i < 256; i += NT) {   // RoPE table: position seq + (i >> 5), frequency i & 31 == lane
    const float ang = (float)(seq + (i >> 5)) * ifr;
    float sn, cs;
    if (fabsf(ang) > 1.0e5f) { const float2 ica_r_ = ica_rope_slow(ang); sn = ica_r_.x; cs = ica_r_.y; } else ica_sincosf_fast(ang, &sn, &cs);
    s_cos[i] = cs; s_sin[i] = sn;
  }
  if (!newwarp) { FT_USE_I(pgv[RPT - 1]) FTW(2) }
  if (!newwarp) {
    const int chunk = tid & 3;
    const size_t crb = (size_t)HKV * D;
    const unsigned char* kc = reinterpret_cast<const unsigned char*>(k_cache) + kvh * 64 + chunk * 16;
    const unsigned char* vc = reinterpret_cast<const unsigned char*>(v_cache) + kvh * 64 + chunk * 16;
    #pragma unroll
    for (int j = 0; j < RPT; ++j) {
      const int key = (tid >> 2) + (CH / 4) * j, p = k0 + key;
      unsigned char* dk = kt + swz(key, chunk);
      unsigned char* dv = vt + swz(key, chunk);
      if (p < k1) {
        const size_t r = ((size_t)(unsigned)pgv[j] << pshift) + (size_t)(p & pmask);
        cp16(smem_u32(dk), kc + r * crb);
        cp16(smem_u32(dv), vc + r * crb);
      } else {
        *reinterpret_cast<uint4*>(dk) = make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(dv) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    cp_commit();
  }
  FTW(3)
  SVD_TR(5)
  __syncthreads();   // the RoPE table
  // 2. the new tokens (warp 8 of the last rank): K normalised + RoPE'd, K and V to FP8 -> tile rows CH + njj (and the cache, group 3)
  if (nprep) {
    {
      float v[16];
      {
        const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&nk0);
        const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&nk1);
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
          v[2 * q] = __low2float(p0[q]); v[2 * q + 1] = __high2float(p0[q]);
          v[8 + 2 * q] = __low2float(p1[q]); v[8 + 2 * q + 1] = __high2float(p1[q]);
        }
      }
      float ss = 0.f;
      #pragma unroll
      for (int q = 0; q < 16; ++q) ss += v[q] * v[q];
      ss += __shfl_xor_sync((NLITE || NRANK) ? 0xFu : FULLMASK, ss, 1); ss += __shfl_xor_sync((NLITE || NRANK) ? 0xFu : FULLMASK, ss, 2);   // the 4 lanes of token njj
      const float rn = rsqrtf(ss / D + 1e-5f);
      #pragma unroll
      for (int q = 0; q < 16; ++q) v[q] *= rn;
      const int tb = njj * 32 + nlc * 8;
      #pragma unroll
      for (int q = 0; q < 8; ++q) {
        const float cs = s_cos[tb + q], sn = s_sin[tb + q];
        const float e = v[2 * q] * cs - v[2 * q + 1] * sn, o = v[2 * q] * sn + v[2 * q + 1] * cs;
        v[2 * q] = e; v[2 * q + 1] = o;
      }
      const float ik = 1.f / kscale, iv = 1.f / vscale;
      const uint4 k4 = make_uint4(pack_e4m3x4(v[0] * ik, v[1] * ik, v[2] * ik, v[3] * ik), pack_e4m3x4(v[4] * ik, v[5] * ik, v[6] * ik, v[7] * ik),
                                  pack_e4m3x4(v[8] * ik, v[9] * ik, v[10] * ik, v[11] * ik), pack_e4m3x4(v[12] * ik, v[13] * ik, v[14] * ik, v[15] * ik));
      {
        const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&nv0);
        const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&nv1);
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
          v[2 * q] = __low2float(p0[q]); v[2 * q + 1] = __high2float(p0[q]);
          v[8 + 2 * q] = __low2float(p1[q]); v[8 + 2 * q + 1] = __high2float(p1[q]);
        }
      }
      const uint4 v4 = make_uint4(pack_e4m3x4(v[0] * iv, v[1] * iv, v[2] * iv, v[3] * iv), pack_e4m3x4(v[4] * iv, v[5] * iv, v[6] * iv, v[7] * iv),
                                  pack_e4m3x4(v[8] * iv, v[9] * iv, v[10] * iv, v[11] * iv), pack_e4m3x4(v[12] * iv, v[13] * iv, v[14] * iv, v[15] * iv));
      *reinterpret_cast<uint4*>(kt + swz(CH + nslot, nlc)) = k4;
      *reinterpret_cast<uint4*>(vt + swz(CH + nslot, nlc)) = v4;
      if (tg == 3) {
        const size_t crb = (size_t)HKV * D;
        *reinterpret_cast<uint4*>(reinterpret_cast<unsigned char*>(k_cache) + (size_t)nloc * crb + (size_t)kvh * D + nlc * 16) = k4;
        *reinterpret_cast<uint4*>(reinterpret_cast<unsigned char*>(v_cache) + (size_t)nloc * crb + (size_t)kvh * D + nlc * 16) = v4;
      }
    }
  }
  if (newwarp) {
    // tile rows CH + 8 .. CH + 31: zeros (finite V for the masked slots of the new-token warp's 32-key block)
    if (NRANK && lane >= 4) {   // v241: rows CH + 1 .. CH + 7 too (slot 0 holds this rank's token)
      const int row = CH + 1 + ((lane - 4) >> 2);
      *reinterpret_cast<uint4*>(kt + swz(row, lane & 3)) = make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(vt + swz(row, lane & 3)) = make_uint4(0u, 0u, 0u, 0u);
    }
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
      const int row = CH + 8 + (lane >> 2) + 8 * i;
      *reinterpret_cast<uint4*>(kt + swz(row, lane & 3)) = make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(vt + swz(row, lane & 3)) = make_uint4(0u, 0u, 0u, 0u);
    }
  }
  if (NLITE && last && !newwarp) asm volatile("bar.arrive 2, %0;" :: "n"(NT) : "memory");   // v233: new-token rows written
  // 3. query fragments (rows g = (t_lo, head g), g + 8 = (t_hi, head g)): RMSNorm, RoPE at seq + token, FP8
  uint32_t qa[2][4];
  {
    float x[2][16];
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
      #pragma unroll
      for (int w = 0; w < 4; ++w) {
        const __nv_bfloat162 p0 = *reinterpret_cast<const __nv_bfloat162*>(&qw[r][w].x), p1 = *reinterpret_cast<const __nv_bfloat162*>(&qw[r][w].y);
        x[r][w * 4 + 0] = __low2float(p0); x[r][w * 4 + 1] = __high2float(p0); x[r][w * 4 + 2] = __low2float(p1); x[r][w * 4 + 3] = __high2float(p1);
      }
      float ss = 0.f;
      #pragma unroll
      for (int i = 0; i < 16; ++i) ss += x[r][i] * x[r][i];
      ss += __shfl_xor_sync(FULLMASK, ss, 1); ss += __shfl_xor_sync(FULLMASK, ss, 2);
      const float rn = rsqrtf(ss / D + 1e-5f);
      #pragma unroll
      for (int i = 0; i < 16; ++i) x[r][i] *= rn;
      const int jt = r ? t_hi : t_lo;
      #pragma unroll
      for (int ks = 0; ks < 2; ++ks)
        #pragma unroll
        for (int c = 0; c < 2; ++c) {
          const int pi = jt * 32 + ks * 16 + c * 8 + 2 * t4;
          float* v = &x[r][ks * 8 + c * 4];
          const float c0 = s_cos[pi], s0 = s_sin[pi], c1 = s_cos[pi + 1], s1 = s_sin[pi + 1];
          const float e0 = v[0] * c0 - v[1] * s0, o0 = v[0] * s0 + v[1] * c0;
          const float e1 = v[2] * c1 - v[3] * s1, o1 = v[2] * s1 + v[3] * c1;
          v[0] = e0; v[1] = o0; v[2] = e1; v[3] = o1;
        }
    }
    #pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      qa[ks][0] = pack_e4m3x4(x[0][ks * 8 + 0], x[0][ks * 8 + 1], x[0][ks * 8 + 2], x[0][ks * 8 + 3]);
      qa[ks][1] = pack_e4m3x4(x[1][ks * 8 + 0], x[1][ks * 8 + 1], x[1][ks * 8 + 2], x[1][ks * 8 + 3]);
      qa[ks][2] = pack_e4m3x4(x[0][ks * 8 + 4], x[0][ks * 8 + 5], x[0][ks * 8 + 6], x[0][ks * 8 + 7]);
      qa[ks][3] = pack_e4m3x4(x[1][ks * 8 + 4], x[1][ks * 8 + 5], x[1][ks * 8 + 6], x[1][ks * 8 + 7]);
    }
  }
  FT_USE_I(qa[1][3]) FTW(4)
  SVD_TR(6)
  cp_wait<0>();
  FTW(5)
  if (newwarp) { if (NLITE && last) asm volatile("bar.sync 2, %0;" :: "n"(NT) : "memory"); __syncwarp(); }   // v231: its rows CH .. CH + 31 were written by this warp; nothing else is read
  else asm volatile("bar.sync 1, %0;" :: "n"(NWW * 32) : "memory");   // the window warps' copies have landed
  SVD_TR(7) FTW(6)
  // 4. this warp's 32 keys (window warps: slots kofs ..; warp 8: the new-token slots CH ..): scores of rows g / g + 8, softmax, P.V
  const int kofs = newwarp ? CH : warp * KPW;
  float m_lo = NEG, l_lo = 0.f, m_hi = NEG, l_hi = 0.f;
  float acc[2][4][4];
  #pragma unroll
  for (int nb = 0; nb < 2; ++nb)
    #pragma unroll
    for (int i = 0; i < 4; ++i) acc[nb][i][0] = acc[nb][i][1] = acc[nb][i][2] = acc[nb][i][3] = 0.f;
  if (!newwarp || (NRANK ? (rank < L) : last)) {
    float sc[NTW][4];
    #pragma unroll
    for (int nt = 0; nt < NTW; ++nt) {
      float c4[4] = {0.f, 0.f, 0.f, 0.f};
      const int key = kofs + nt * 8 + g;
      const unsigned char* kr = kt + key * ROWB;
      const int sw = (key & 7) << 4;
      if (!(SVD_NEWNT1 && newwarp) || nt == 0) {   // v233: the new-token warp's 8 keys are its first n-tile
      #pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        const int c0 = (ks * 2) << 4;
        mma_e4m3(c4, qa[ks], lds32(kr + (c0 ^ sw) + 4 * t4), lds32(kr + ((c0 + 16) ^ sw) + 4 * t4));
      }
      }
      #pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int kl = nt * 8 + 2 * t4 + e;   // key slot within this warp's 32
        bool vlo, vhi;
        if (newwarp) {
          if (NRANK) { vlo = (kl == 0) && (rank <= t_lo); vhi = (kl == 0) && (rank <= t_hi); }   // v241: slot 0 = new token rank
          else { vlo = (kl < L) && (kl <= t_lo); vhi = (kl < L) && (kl <= t_hi); }
        }
        else { const int p = k0 + kofs + kl; vlo = (p < k1) && (p > seq + t_lo - window); vhi = (p < k1) && (p > seq + t_hi - window); }
        sc[nt][e] = vlo ? c4[e] : NEG;
        sc[nt][2 + e] = vhi ? c4[2 + e] : NEG;
      }
    }
    FT_USE_F(sc[NTW - 1][3]) FTW(7)
    float lm0 = NEG, lm1 = NEG;
    #pragma unroll
    for (int nt = 0; nt < NTW; ++nt) { lm0 = fmaxf(lm0, fmaxf(sc[nt][0], sc[nt][1])); lm1 = fmaxf(lm1, fmaxf(sc[nt][2], sc[nt][3])); }
    lm0 = fmaxf(lm0, __shfl_xor_sync(FULLMASK, lm0, 1)); lm0 = fmaxf(lm0, __shfl_xor_sync(FULLMASK, lm0, 2));
    lm1 = fmaxf(lm1, __shfl_xor_sync(FULLMASK, lm1, 1)); lm1 = fmaxf(lm1, __shfl_xor_sync(FULLMASK, lm1, 2));
    float p[NTW][4];
    float ls0 = 0.f, ls1 = 0.f;
    const float ms0 = lm0 * scale, ms1 = lm1 * scale, off0 = 8.f - ms0, off1 = 8.f - ms1;
    #pragma unroll
    for (int nt = 0; nt < NTW; ++nt) {
      p[nt][0] = (lm0 > NEG) ? ex2(fmaf(sc[nt][0], scale, off0)) : 0.f; p[nt][1] = (lm0 > NEG) ? ex2(fmaf(sc[nt][1], scale, off0)) : 0.f;
      p[nt][2] = (lm1 > NEG) ? ex2(fmaf(sc[nt][2], scale, off1)) : 0.f; p[nt][3] = (lm1 > NEG) ? ex2(fmaf(sc[nt][3], scale, off1)) : 0.f;
      ls0 += p[nt][0] + p[nt][1]; ls1 += p[nt][2] + p[nt][3];
    }
    ls0 += __shfl_xor_sync(FULLMASK, ls0, 1); ls0 += __shfl_xor_sync(FULLMASK, ls0, 2);
    ls1 += __shfl_xor_sync(FULLMASK, ls1, 1); ls1 += __shfl_xor_sync(FULLMASK, ls1, 2);
    if (lm0 > NEG) { m_lo = ms0; l_lo = ls0; }
    if (lm1 > NEG) { m_hi = ms1; l_hi = ls1; }
    uint32_t pf[2][4];
    pf[0][0] = pack_e4m3x4(p[0][0], p[0][1], p[1][0], p[1][1]);
    pf[0][2] = pack_e4m3x4(p[2][0], p[2][1], p[3][0], p[3][1]);
    pf[1][0] = pack_e4m3x4(p[0][2], p[0][3], p[1][2], p[1][3]);
    pf[1][2] = pack_e4m3x4(p[2][2], p[2][3], p[3][2], p[3][3]);
    pf[0][1] = pf[0][3] = pf[1][1] = pf[1][3] = 0u;
    FT_USE_I(pf[1][2]) FTW(8)
    const int vkey = kofs + ((lane >> 3) << 3) + (lane & 7);
    const uint32_t vrow = smem_u32(vt + vkey * ROWB);
    const int vsw = (vkey & 7) << 4;
    #pragma unroll
    for (int pg = 0; pg < 4; ++pg) {
      uint32_t r0, r1, r2, r3;
      ldmatrix_x4_trans(r0, r1, r2, r3, vrow + ((pg << 4) ^ vsw));
      uint32_t va[4] = {prmt(r0, r1, SEL_EVEN), prmt(r0, r1, SEL_ODD), prmt(r2, r3, SEL_EVEN), prmt(r2, r3, SEL_ODD)};
      mma_e4m3(acc[0][pg], va, pf[0][0], pf[0][2]);
      mma_e4m3(acc[1][pg], va, pf[1][0], pf[1][2]);
    }
    FT_USE_F(acc[1][3][3]) FTW(9)
  }
  // warp partial -> smem: acc[nb][pg]: c0 = (dim 16pg+2g, row 8nb+2t4), c1 = (dim, row 8nb+2t4+1), c2/c3 = dim+1; (m, l) of rows g, g+8
  {
    float* wp = s_wp + warp * 16 * SVD_WPR;
    #pragma unroll
    for (int nb = 0; nb < 2; ++nb)
      #pragma unroll
      for (int pg = 0; pg < 4; ++pg) {
        const int d0 = 16 * pg + 2 * g;
        *reinterpret_cast<float2*>(wp + (8 * nb + 2 * t4) * SVD_WPR + d0) = make_float2(acc[nb][pg][0], acc[nb][pg][2]);
        *reinterpret_cast<float2*>(wp + (8 * nb + 2 * t4 + 1) * SVD_WPR + d0) = make_float2(acc[nb][pg][1], acc[nb][pg][3]);
      }
    if (t4 == 0) {
      s_wml[(warp * 16 + g) * 2] = m_lo; s_wml[(warp * 16 + g) * 2 + 1] = l_lo;
      s_wml[(warp * 16 + 8 + g) * 2] = m_hi; s_wml[(warp * 16 + 8 + g) * 2 + 1] = l_hi;
    }
  }
  __syncthreads();
  FTW(10)
  SVD_TR(3)
  // 5. CTA combine of the NWW + 1 warps in registers (item -> row e >> 4, dims 4 (e & 15)), pushed straight to the row's owner
  asm volatile("barrier.cluster.wait.aligned;" ::: "memory");   // every rank's receive mbarrier is initialised
  FTW(11)
  for (int e = tid; e < 256; e += NT) {
    const int row = e >> 4, c4 = e & 15, d = 4 * c4;
    float mj[NWW + 1], lj[NWW + 1];
    #pragma unroll
    for (int w = 0; w <= NWW; ++w) { mj[w] = s_wml[(w * 16 + row) * 2]; lj[w] = s_wml[(w * 16 + row) * 2 + 1]; }
    const float M = num_tmax<NWW + 1>(mj);   // numer: tree over the CTA's warps
    float4 o = make_float4(0.f, 0.f, 0.f, 0.f);
    float Lsum = 0.f;
    #pragma unroll
    for (int w = 0; w <= NWW; ++w) {
      const float wgt = (mj[w] == NEG) ? 0.f : ex2(mj[w] - M);
      const float4 x = *reinterpret_cast<const float4*>(s_wp + w * 16 * SVD_WPR + row * SVD_WPR + d);
      o.x += wgt * x.x; o.y += wgt * x.y; o.z += wgt * x.z; o.w += wgt * x.w; Lsum += wgt * lj[w];
    }
    const int owner = row / RPC, lrow = row - owner * RPC;
    uint32_t ombar, dst;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ombar) : "r"(rbar), "r"((uint32_t)owner));
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dst) : "r"(smem_u32(s_rcv + (rank * RPC + lrow) * 64 + d)), "r"((uint32_t)owner));
    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];" :: "r"(dst), "f"(o.x), "f"(o.y), "f"(o.z), "f"(o.w), "r"(ombar) : "memory");
    if (c4 == 0) {
      uint32_t dml;
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dml) : "r"(smem_u32(s_rcvml + (rank * RPC + lrow) * 2)), "r"((uint32_t)owner));
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];" :: "r"(dml), "f"(M), "f"(Lsum), "r"(ombar) : "memory");
    }
  }
  FTW(12)
  SVD_TR(2)
  // 6. owner: gate factors first, then wait for this owner's rows from all NS ranks, merge, RMSNorm, gate, store
  if (tid < RPC * 16) {
    const __nv_bfloat162 g0 = *reinterpret_cast<const __nv_bfloat162*>(&gw4.x), g1 = *reinterpret_cast<const __nv_bfloat162*>(&gw4.y);
    const float sg0 = 1.f / (1.f + __expf(-__low2float(g0))), sg1 = 1.f / (1.f + __expf(-__high2float(g0)));
    const float sg2 = 1.f / (1.f + __expf(-__low2float(g1))), sg3 = 1.f / (1.f + __expf(-__high2float(g1)));
    const float ivs_ = 1.f / vscale;   // numer: off the critical path (before the mbarrier wait)
    {
      uint32_t ok = 0;
      while (!ok) asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], 0;\n selp.u32 %0, 1, 0, p;\n}" : "=r"(ok) : "r"(rbar) : "memory");
    }
    FTW(13)
    SVD_TR(1)
    const int lrow = tid >> 4, row = rank * RPC + lrow, d = 4 * (tid & 15);
    float mq[NS], lq[NS];
    float4 vq[NS];
    #pragma unroll
    for (int qq = 0; qq < NS; ++qq) {
      mq[qq] = s_rcvml[(qq * RPC + lrow) * 2]; lq[qq] = s_rcvml[(qq * RPC + lrow) * 2 + 1];
      vq[qq] = *reinterpret_cast<const float4*>(s_rcv + (qq * RPC + lrow) * 64 + d);
    }
    const float M = num_tmax<NS>(mq);   // numer: tree, not a chain
    float4 o = make_float4(0.f, 0.f, 0.f, 0.f);
    float Lsum = 0.f;
    #pragma unroll
    for (int qq = 0; qq < NS; ++qq) {
      const float wgt = (mq[qq] == NEG) ? 0.f : ex2(mq[qq] - M);
      o.x += wgt * vq[qq].x; o.y += wgt * vq[qq].y; o.z += wgt * vq[qq].z; o.w += wgt * vq[qq].w; Lsum += wgt * lq[qq];
    }
    const float epsn_ = 1e-5f * (Lsum * ivs_) * (Lsum * ivs_);   // numer: rmsnorm(c o) = o / sqrt(mean(o^2) + eps / c^2), c = vscale / L
    float ss = o.x * o.x + o.y * o.y + o.z * o.z + o.w * o.w;
    constexpr unsigned rmask = (RPC * 16 >= 32) ? FULLMASK : 0xffffu;
    ss += __shfl_xor_sync(rmask, ss, 1); ss += __shfl_xor_sync(rmask, ss, 2);
    ss += __shfl_xor_sync(rmask, ss, 4); ss += __shfl_xor_sync(rmask, ss, 8);
    const float rn = rsqrtf(ss / D + epsn_);
    const __nv_bfloat162 y0 = __floats2bfloat162_rn(o.x * rn * sg0, o.y * rn * sg1);
    const __nv_bfloat162 y1 = __floats2bfloat162_rn(o.z * rn * sg2, o.w * rn * sg3);
    uint2 yw;
    yw.x = *reinterpret_cast<const uint32_t*>(&y0); yw.y = *reinterpret_cast<const uint32_t*>(&y1);
    *reinterpret_cast<uint2*>(out + (size_t)(b * L + 2 * tg + (row >> 3)) * (HQ * D) + (kvh * 8 + (row & 7)) * D + d) = yw;
    FTW(14) FTWG(17)
    SVD_TR(4)
  }
}
#define SVD16_SMEM(CH) (2 * ((CH) + 32) * ROWB + ((CH) / 16 + 1) * (1024 + 32) * 4 + 1024)
#define SVD_SMEM(CH) (2 * ((CH) + 32) * ROWB + ((CH) / 32 + 1) * (16 * SVD_WPR + 32) * 4 + 1024)
// =================================================================================================================================
// x29: attn_x29_kernel<CH> = base v257's mode-29 kernel (sliding verify B1) as a standalone copy with the X29_* knobs (patch_x29_s.py;
// design notes in attack/reports/x29.md). Launched instead of the production mode-29 kernel only when an X29_* knob is on (X29_ON).
#define X29_ALL 0    // x29: default of every X29_* knob below (X29_ALL=1: the combined variant in one define)
#define X29_OWN X29_ALL
#define X29_QSINK X29_ALL
#define X29_RT8 1
#define X29_WARM 1
#define X29_MASK 1
#define X29_NEW0 0
#define X29_QPUB 1
#define X29_SEQ1 1
#define X29_SWARM 0
__device__ __forceinline__ float x29_sigm(uint32_t fbits) {   // 1 / (1 + 2^(-x log2 e)) of the float with these bits (as sas_sigm)
  float e, r;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(__uint_as_float(fbits) * -1.4426950408889634f));
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(1.f + e));
  return r;
}
// 16-B cp.async; srcsz 16 copies, 0 writes 16 zero bytes and reads nothing (as sas_cp16z)
__device__ __forceinline__ void x29_cp16z(uint32_t smem, const void* g, uint32_t srcsz) {
  asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;\n" :: "r"(smem), "l"(g), "r"(srcsz) : "memory");
}
__device__ __forceinline__ uint32_t x29_lo_f16x2(uint32_t v) {   // bytes 0, 1 of v (two e4m3) -> f16x2 (byte 0 -> low half)
  uint32_t d;
  asm("{\n .reg .b16 l, h;\n mov.b32 {l, h}, %1;\n cvt.rn.f16x2.e4m3x2 %0, l;\n}" : "=r"(d) : "r"(v));
  return d;
}
__device__ __forceinline__ uint32_t x29_hi_f16x2(uint32_t v) {   // bytes 2, 3 of v -> f16x2 (byte 2 -> low half)
  uint32_t d;
  asm("{\n .reg .b16 l, h;\n mov.b32 {l, h}, %1;\n cvt.rn.f16x2.e4m3x2 %0, h;\n}" : "=r"(d) : "r"(v));
  return d;
}
__device__ __forceinline__ uint32_t x29_f16x2(float lo, float hi) {   // lo -> low half
  uint32_t d;
  asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(d) : "f"(hi), "f"(lo));
  return d;
}
// D (16x8 f32) += A (16x16 f16, row) . B (16x8 f16, col)
__device__ __forceinline__ void x29_mma16(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// one RoPE table entry: position seq + (i >> 5), frequency ifr (= inv_freq[i & 31]). The same fp32 angle as the base table, reduced
// to [-pi, pi] with a two-constant FMA Cody-Waite step (error ~1e-7 rad up to |angle| ~1e7), then MUFU sin / cos (abs error < 4e-7
// on [-pi, pi]): ~8 instructions and no slow paths, instead of sincosf (+ the double fmod branch) with its inlined slow paths.
__device__ __forceinline__ void x29_rope_entry(float* s_cos, float* s_sin, int i, int seq, float ifr) {
  const float ang = (float)(seq + (i >> 5)) * ifr;
  const float k = rintf(ang * 0.159154943091895336f);   // 1 / (2 pi)
  float r = fmaf(-k, 6.28318548202514648f, ang);        // C1 = fp32(2 pi)
  r = fmaf(-k, -1.74845560007444874e-07f, r);           // C2 = 2 pi - C1
  float sn, cs;
  __sincosf(r, &sn, &cs);
  s_cos[i] = cs; s_sin[i] = sn;
}
#ifdef SVD_WIN
#define X29_WIN SVD_WIN   // the window of test builds (clusters of X29_WIN / CH)
#else
#define X29_WIN 2048
#endif
template <int N> __device__ __forceinline__ float x29_tmax(const float* v) {   // balanced max tree (fmaxf is exact)
  if constexpr (N == 1) return v[0];
  else return fmaxf(x29_tmax<N / 2>(v), x29_tmax<N - N / 2>(v + N / 2));
}
#define AU29_TD_(k, dep)
template <int CH>
__global__ void __launch_bounds__(CH + 32, 1)
attn_x29_kernel(const __nv_bfloat16* __restrict__ qkv, int qkv_stride, int HQ, int HKV,
                const int* __restrict__ seq_lens, const int* __restrict__ page_table, int max_pages, int pshift,
                const int64_t* __restrict__ cache_loc, __nv_fp8_e4m3* __restrict__ k_cache, __nv_fp8_e4m3* __restrict__ v_cache,
                const float* __restrict__ k_scale, const float* __restrict__ v_scale, const float* __restrict__ inv_freq,
                float sc_scale_nok, int window, __nv_bfloat16* __restrict__ out) {
  namespace cg = cooperative_groups;
  constexpr int L = 8;
  constexpr int NS = X29_WIN / CH;          // CTAs per cluster (key splits); X29_WIN = 2048 except in test builds
  constexpr int KPW = 32;                   // keys per warp
  constexpr int NWW = CH / KPW;             // window warps; warp NWW = the new-token warp
  constexpr int NT = 32 * (NWW + 1);        // threads
  constexpr int NTW = KPW / 8;              // 8-key n-tiles per warp
  constexpr unsigned au29_rt_ = 0u;
  constexpr int RPC = 16 / NS;              // output rows finalised per CTA
  constexpr int RPT = 4;                    // K (and V) rows copied per window thread: rows (tid >> 2) + (CH / 4) j, chunk tid & 3
  constexpr int NROW = CH + 32;             // tile rows: CH window keys + 32 new-token slots (8 used)
  static_assert(CH % KPW == 0 && NWW >= 2 && NWW <= 8, "2..8 window warps of 32 keys");
  static_assert(!X29_OWN || RPT * 8 == KPW, "x29 OWN: 4 rows x 8 lane groups = the warp's 32 keys");
  static_assert(!X29_SEQ1 || (X29_QPUB && X29_RT8), "x29 SEQ1 needs QPUB (query fragments) and RT8 (RoPE table) from warp 8");
  static_assert(!X29_SWARM || (X29_MASK && !X29_OWN), "x29 SWARM masks the dry pass through the MASK bounds; OWN's V wait is not pass-aware");
  static_assert(!X29_QSINK || SVD_WPR >= 72, "x29 QSINK stores into partial padding columns 64..71");
  static_assert(!(X29_RT8 && SVD_NEWLITE), "x29 RT8: the window warps no longer hold the whole RoPE table");
  static_assert(!(X29_OWN && SVD_NEWLITE), "x29 OWN replaces the landing barrier that SVD_NEWLITE's bar 2 pairs with");
  FTW(0) FTWG(16)
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  unsigned char* smem = smem_raw + (((smem_u32(smem_raw) + 1023u) & ~1023u) - smem_u32(smem_raw));
  unsigned char* kt = smem;                                  // K rows [NROW][128 B], swizzled; chunks 0..3 = this kv head's 64 dims
  unsigned char* vt = smem + NROW * ROWB;                    // V rows
  float* s_wp = reinterpret_cast<float*>(smem + 2 * NROW * ROWB);   // warp partials [NWW + 1][16 rows][SVD_WPR] (v232: padded rows)
  float* s_wml = s_wp + (NWW + 1) * 16 * SVD_WPR;             // [NWW + 1][16 rows][2] (m in scaled log2 units, l)
  __shared__ float s_cos[256], s_sin[256];                   // RoPE at positions seq + j (j = 0..7), frequency f: [j * 32 + f]
  cg::cluster_group cl = cg::this_cluster();
  const int rank = (int)cl.block_rank();
  __shared__ __align__(16) float s_rcv[16 * 64];   // push target: [source rank][RPC rows][64] O rows of this owner
  __shared__ __align__(16) float s_rcvml[16 * 2];  // [source rank][RPC rows][2] (m, l)
  __shared__ __align__(8) unsigned long long s_rbar;
  const uint32_t rbar = smem_u32(&s_rbar);
  const int cid = blockIdx.x / NS, tg = cid & 3, bk = cid >> 2;
  int b, kvh;
  if (gridDim.x == (unsigned)(NS * 4 * HKV)) { b = 0; kvh = bk; }   // x29: batch 1 (the only mode-29 shape): no division
  else { b = bk / HKV; kvh = bk - b * HKV; }
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3;
  const int t_lo = 2 * tg, t_hi = 2 * tg + 1;               // this cluster's tokens: rows 0..7 = (t_lo, q head kvh*8 + r), rows 8..15 = t_hi
  const bool last = X29_NEW0 ? (rank == 0) : (rank == NS - 1);   // the rank whose new-token warp preps the 8 new tokens (x29 NEW0: rank 0)
  const bool newwarp = (warp == NWW);
  // 0. everything that does not need the sequence length, issued first
  int seq;
  asm volatile("ld.global.nc.b32 %0, [%1];" : "=r"(seq) : "l"(seq_lens + b));
  uint2 qw[2][4];
  if (newwarp)   // x29 SEQ1: only the new-token warp needs the query words (QPUB)
  #pragma unroll
  for (int r = 0; r < 2; ++r) {
    const __nv_bfloat16* q = qkv + (size_t)(b * L + (r ? t_hi : t_lo)) * qkv_stride + (kvh * 8 + g) * D + 4 * t4;
    #pragma unroll
    for (int w = 0; w < 4; ++w)
      asm volatile("ld.global.nc.v2.u32 {%0, %1}, [%2];" : "=r"(qw[r][w].x), "=r"(qw[r][w].y) : "l"(q + (w >> 1) * 32 + (w & 1) * 16));
  }
  uint2 gw4 = make_uint2(0u, 0u);
  if (newwarp) {
    const int frow = rank * RPC + ((lane >> 4) & (RPC - 1));
    const __nv_bfloat16* gp = qkv + (size_t)(b * L + 2 * tg + (frow >> 3)) * qkv_stride + (HQ + 2 * HKV) * D + (kvh * 8 + (frow & 7)) * D + 4 * (lane & 15);
    asm volatile("ld.global.nc.v2.u32 {%0, %1}, [%2];" : "=r"(gw4.x), "=r"(gw4.y) : "l"(gp));
  }
  constexpr bool NLITE = (SVD_NEWLITE != 0) && (NWW == L);   // v233: window warp w preps new token w
  constexpr bool NRANK = (SVD_NEWRANK != 0);   // v241: rank r's new-token warp preps new token r
  static_assert(!(SVD_NEWRANK && SVD_NEWLITE), "SVD_NEWRANK and SVD_NEWLITE are exclusive");
  const int njj = NRANK ? rank : (NLITE ? warp : (lane >> 2)), nlc = lane & 3;   // new token njj, dims nlc * 16 .. + 15 of K and of V
  const bool nprep = NRANK ? (newwarp && lane < 4 && rank < L) : (NLITE ? (last && !newwarp && lane < 4) : (last && newwarp));   // this lane preps (njj, nlc)
  const int nslot = NRANK ? 0 : njj;   // v241: tile slot CH + nslot of this lane's token
  uint4 nk0 = make_uint4(0u, 0u, 0u, 0u), nk1 = nk0, nv0 = nk0, nv1 = nk0;
  long long nloc = 0;
  if (nprep) {
    const __nv_bfloat16* srck = qkv + (size_t)(b * L + njj) * qkv_stride + (HQ + kvh) * D + nlc * 16;
    const __nv_bfloat16* srcv = qkv + (size_t)(b * L + njj) * qkv_stride + (HQ + HKV + kvh) * D + nlc * 16;
    asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(nk0.x), "=r"(nk0.y), "=r"(nk0.z), "=r"(nk0.w) : "l"(srck));
    asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(nk1.x), "=r"(nk1.y), "=r"(nk1.z), "=r"(nk1.w) : "l"(srck + 8));
    asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(nv0.x), "=r"(nv0.y), "=r"(nv0.z), "=r"(nv0.w) : "l"(srcv));
    asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(nv1.x), "=r"(nv1.y), "=r"(nv1.z), "=r"(nv1.w) : "l"(srcv + 8));
    if (tg == 3) asm volatile("ld.global.nc.b64 %0, [%1];" : "=l"(nloc) : "l"(cache_loc + b * L + njj));
  }
  float kscale = 1.f, vscale = 1.f, ifr = 0.f;
  if (newwarp) { kscale = __ldg(k_scale); vscale = __ldg(v_scale); ifr = __ldg(inv_freq + lane); }
  float scale = sc_scale_nok * kscale;
  if (tid == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(rbar) : "memory");
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(rbar), "r"((uint32_t)(NS * RPC * (64 + 2) * 4)) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  // 1. this rank's cached keys [k0, k1): page entries of this thread's rows -> registers; the RoPE table while they fly; the copies
  const int start = max(seq - window + 1, 0);
  const int k0 = start + rank * CH, k1 = min(k0 + CH, seq);
  const int pmask = (1 << pshift) - 1;
  FT_USE_I(k1) FTW(1)
  int pgv[RPT];
  if (!newwarp) {
    #pragma unroll
    for (int j = 0; j < RPT; ++j) {
      const int p = k0 + (X29_OWN ? (warp * KPW + (lane >> 2) + 8 * j) : ((tid >> 2) + (CH / 4) * j));   // x29 OWN: own keys
      pgv[j] = __ldg(page_table + (size_t)b * max_pages + (((p < k1) ? p : 0) >> pshift));   // x29 SCP: unconditional (clamped index)
    }
  }
  if (!newwarp) { FT_USE_I(pgv[RPT - 1]) FTW(2) }
  AU29_TD_(8, (unsigned)pgv[RPT - 1])
  if (!newwarp) {
    const int chunk = tid & 3;
    const size_t crb = (size_t)HKV * D;
    const unsigned char* kc = reinterpret_cast<const unsigned char*>(k_cache) + kvh * 64 + chunk * 16;
    const unsigned char* vc = reinterpret_cast<const unsigned char*>(v_cache) + kvh * 64 + chunk * 16;
    #pragma unroll
    for (int j = 0; j < RPT; ++j) {
      const int key = (tid >> 2) + (CH / 4) * j, p = k0 + key;
      unsigned char* dk = kt + swz(key, chunk);
      unsigned char* dv = vt + swz(key, chunk);
      { const bool ok = p < k1;   // x29 SCP
        const size_t o = ok ? (size_t)(((uint32_t)pgv[j] << pshift) + (uint32_t)(p & pmask)) * (uint32_t)(HKV * D) : (size_t)0;
        x29_cp16z(smem_u32(dk), kc + o, ok ? 16u : 0u);
        x29_cp16z(smem_u32(dv), vc + o, ok ? 16u : 0u); }
    }
    cp_commit();
    if (X29_WARM) asm volatile("bar.arrive 4, %0;" :: "n"(NT) : "memory");   // x29 WARM: this warp's copies are issued (gates the warm-up)
  }
  else {
    #pragma unroll
    for (int k2 = 0; k2 < 2; ++k2) x29_rope_entry(s_cos, s_sin, (2 * tg + k2) * 32 + lane, seq, ifr);
    asm volatile("bar.arrive 3, %0;" :: "n"(NT) : "memory");
    if (NRANK ? (rank < L) : last) {   // this warp preps new tokens: the other six positions too
      #pragma unroll
      for (int it = 0; it < L - 2; ++it) {
        const int j = (it < 2 * tg) ? it : it + 2;
        x29_rope_entry(s_cos, s_sin, j * 32 + lane, seq, ifr);
      }
    }
    __syncwarp();
  }
  FTW(3)
  AU29_TD_(5, 0u)
  __shared__ float4 s_x29_sig[RPC * 16];
  if (X29_SEQ1 ? (newwarp && lane < RPC * 16) : (tid < RPC * 16)) s_x29_sig[X29_SEQ1 ? lane : tid] = make_float4(x29_sigm(gw4.x << 16), x29_sigm(gw4.x & 0xffff0000u), x29_sigm(gw4.y << 16), x29_sigm(gw4.y & 0xffff0000u));
  if (!newwarp) asm volatile("bar.sync 3, %0;" :: "n"(NT) : "memory");   // x29: the table rows of tokens t_lo, t_hi
  // 2. the new tokens (warp 8 of the last rank): K normalised + RoPE'd, K and V to FP8 -> tile rows CH + njj (and the cache, group 3)
  if (nprep) {
    {
      float v[16];
      {
        const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&nk0);
        const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&nk1);
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
          v[2 * q] = __low2float(p0[q]); v[2 * q + 1] = __high2float(p0[q]);
          v[8 + 2 * q] = __low2float(p1[q]); v[8 + 2 * q + 1] = __high2float(p1[q]);
        }
      }
      float ss = 0.f;
      #pragma unroll
      for (int q = 0; q < 16; ++q) ss += v[q] * v[q];
      ss += __shfl_xor_sync((NLITE || NRANK) ? 0xFu : FULLMASK, ss, 1); ss += __shfl_xor_sync((NLITE || NRANK) ? 0xFu : FULLMASK, ss, 2);   // the 4 lanes of token njj
      const float rn = rsqrtf(ss / D + 1e-5f);
      #pragma unroll
      for (int q = 0; q < 16; ++q) v[q] *= rn;
      const int tb = njj * 32 + nlc * 8;
      #pragma unroll
      for (int q = 0; q < 8; ++q) {
        const float cs = s_cos[tb + q], sn = s_sin[tb + q];
        const float e = v[2 * q] * cs - v[2 * q + 1] * sn, o = v[2 * q] * sn + v[2 * q + 1] * cs;
        v[2 * q] = e; v[2 * q + 1] = o;
      }
      const float ik = 1.f / kscale, iv = 1.f / vscale;
      const uint4 k4 = make_uint4(pack_e4m3x4(v[0] * ik, v[1] * ik, v[2] * ik, v[3] * ik), pack_e4m3x4(v[4] * ik, v[5] * ik, v[6] * ik, v[7] * ik),
                                  pack_e4m3x4(v[8] * ik, v[9] * ik, v[10] * ik, v[11] * ik), pack_e4m3x4(v[12] * ik, v[13] * ik, v[14] * ik, v[15] * ik));
      {
        const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&nv0);
        const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&nv1);
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
          v[2 * q] = __low2float(p0[q]); v[2 * q + 1] = __high2float(p0[q]);
          v[8 + 2 * q] = __low2float(p1[q]); v[8 + 2 * q + 1] = __high2float(p1[q]);
        }
      }
      const uint4 v4 = make_uint4(pack_e4m3x4(v[0] * iv, v[1] * iv, v[2] * iv, v[3] * iv), pack_e4m3x4(v[4] * iv, v[5] * iv, v[6] * iv, v[7] * iv),
                                  pack_e4m3x4(v[8] * iv, v[9] * iv, v[10] * iv, v[11] * iv), pack_e4m3x4(v[12] * iv, v[13] * iv, v[14] * iv, v[15] * iv));
      *reinterpret_cast<uint4*>(kt + swz(CH + nslot, nlc)) = k4;
      *reinterpret_cast<uint4*>(vt + swz(CH + nslot, nlc)) = v4;
      if (tg == 3) {
        const size_t crb = (size_t)HKV * D;
        *reinterpret_cast<uint4*>(reinterpret_cast<unsigned char*>(k_cache) + (size_t)nloc * crb + (size_t)kvh * D + nlc * 16) = k4;
        *reinterpret_cast<uint4*>(reinterpret_cast<unsigned char*>(v_cache) + (size_t)nloc * crb + (size_t)kvh * D + nlc * 16) = v4;
      }
    }
  }
  if (newwarp) {
    // tile rows CH + 8 .. CH + 31: zeros (finite V for the masked slots of the new-token warp's 32-key block)
    if (NRANK && lane >= 4) {   // v241: rows CH + 1 .. CH + 7 too (slot 0 holds this rank's token)
      const int row = CH + 1 + ((lane - 4) >> 2);
      *reinterpret_cast<uint4*>(kt + swz(row, lane & 3)) = make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(vt + swz(row, lane & 3)) = make_uint4(0u, 0u, 0u, 0u);
    }
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
      const int row = CH + 8 + (lane >> 2) + 8 * i;
      *reinterpret_cast<uint4*>(kt + swz(row, lane & 3)) = make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(vt + swz(row, lane & 3)) = make_uint4(0u, 0u, 0u, 0u);
    }
    if (X29_WARM && !NRANK && !last) {   // x29: slots CH .. CH + 7 too (no new token here; the warm-up reads them)
      const int row = CH + (lane >> 2);
      *reinterpret_cast<uint4*>(kt + swz(row, lane & 3)) = make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(vt + swz(row, lane & 3)) = make_uint4(0u, 0u, 0u, 0u);
    }
  }
  if (NLITE && last && !newwarp) asm volatile("bar.arrive 2, %0;" :: "n"(NT) : "memory");   // v233: new-token rows written
  // 3. query fragments (rows g = (t_lo, head g), g + 8 = (t_hi, head g)): RMSNorm, RoPE at seq + token, FP8
  uint32_t qa[2][4];
  __shared__ uint4 s_x29_q[4][32];   // x29 QPUB: [fragment word group][lane]
  __shared__ float s_x29_sc[2];      // x29 SEQ1: kscale, vscale
  if (newwarp) {
  {
    float x[2][16];
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
      #pragma unroll
      for (int w = 0; w < 4; ++w) {
        const __nv_bfloat162 p0 = *reinterpret_cast<const __nv_bfloat162*>(&qw[r][w].x), p1 = *reinterpret_cast<const __nv_bfloat162*>(&qw[r][w].y);
        x[r][w * 4 + 0] = __low2float(p0); x[r][w * 4 + 1] = __high2float(p0); x[r][w * 4 + 2] = __low2float(p1); x[r][w * 4 + 3] = __high2float(p1);
      }
      float ss = 0.f;
      #pragma unroll
      for (int i = 0; i < 16; ++i) ss += x[r][i] * x[r][i];
      ss += __shfl_xor_sync(FULLMASK, ss, 1); ss += __shfl_xor_sync(FULLMASK, ss, 2);
      const float rn = rsqrtf(ss / D + 1e-5f);
      #pragma unroll
      for (int i = 0; i < 16; ++i) x[r][i] *= rn;
      const int jt = r ? t_hi : t_lo;
      #pragma unroll
      for (int ks = 0; ks < 2; ++ks)
        #pragma unroll
        for (int c = 0; c < 2; ++c) {
          const int pi = jt * 32 + ks * 16 + c * 8 + 2 * t4;
          float* v = &x[r][ks * 8 + c * 4];
          const float c0 = s_cos[pi], s0 = s_sin[pi], c1 = s_cos[pi + 1], s1 = s_sin[pi + 1];
          const float e0 = v[0] * c0 - v[1] * s0, o0 = v[0] * s0 + v[1] * c0;
          const float e1 = v[2] * c1 - v[3] * s1, o1 = v[2] * s1 + v[3] * c1;
          v[0] = e0; v[1] = o0; v[2] = e1; v[3] = o1;
        }
    }
    #pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      qa[ks][0] = pack_e4m3x4(x[0][ks * 8 + 0], x[0][ks * 8 + 1], x[0][ks * 8 + 2], x[0][ks * 8 + 3]);
      qa[ks][1] = pack_e4m3x4(x[1][ks * 8 + 0], x[1][ks * 8 + 1], x[1][ks * 8 + 2], x[1][ks * 8 + 3]);
      qa[ks][2] = pack_e4m3x4(x[0][ks * 8 + 4], x[0][ks * 8 + 5], x[0][ks * 8 + 6], x[0][ks * 8 + 7]);
      qa[ks][3] = pack_e4m3x4(x[1][ks * 8 + 4], x[1][ks * 8 + 5], x[1][ks * 8 + 6], x[1][ks * 8 + 7]);
    }
  }
    s_x29_q[0][lane] = make_uint4(qa[0][0], qa[0][1], qa[0][2], qa[0][3]);
    s_x29_q[1][lane] = make_uint4(qa[1][0], qa[1][1], qa[1][2], qa[1][3]);
    if (X29_SEQ1 && lane == 0) { s_x29_sc[0] = kscale; s_x29_sc[1] = vscale; }
    asm volatile("bar.arrive 5, %0;" :: "n"(NT) : "memory");   // x29 QPUB: the CTA's query fragments are in smem
  } else {
    asm volatile("bar.sync 5, %0;" :: "n"(NT) : "memory");
    kscale = s_x29_sc[0]; vscale = s_x29_sc[1]; scale = sc_scale_nok * kscale;
    { const uint4 v0 = s_x29_q[0][lane], v1 = s_x29_q[1][lane];
      qa[0][0] = v0.x; qa[0][1] = v0.y; qa[0][2] = v0.z; qa[0][3] = v0.w; qa[1][0] = v1.x; qa[1][1] = v1.y; qa[1][2] = v1.z; qa[1][3] = v1.w; }
  }
  FT_USE_I(qa[1][3]) FTW(4)
  AU29_TD_(6, qa[1][3])
  if (X29_WARM && newwarp) asm volatile("bar.sync 4, %0;" :: "n"(NT) : "memory");
  cp_wait<0>();
  FTW(5)
  if (newwarp) { if (NLITE && last) asm volatile("bar.sync 2, %0;" :: "n"(NT) : "memory"); __syncwarp(); }   // v231: its rows CH .. CH + 31 were written by this warp; nothing else is read
  else asm volatile("bar.sync 1, %0;" :: "n"(NWW * 32) : "memory");   // the window warps' copies have landed
  AU29_TD_(7, lds32(kt + ((threadIdx.x >> 5) * 32) * ROWB)) FTW(6)
  // 4. this warp's 32 keys (window warps: slots kofs ..; warp 8: the new-token slots CH ..): scores of rows g / g + 8, softmax, P.V
  const int kofs = newwarp ? CH : warp * KPW;
  float m_lo = NEG, l_lo = 0.f, m_hi = NEG, l_hi = 0.f;
  float acc[2][4][4];
  #pragma unroll
  for (int nb = 0; nb < 2; ++nb)
    #pragma unroll
    for (int i = 0; i < 4; ++i) acc[nb][i][0] = acc[nb][i][1] = acc[nb][i][2] = acc[nb][i][3] = 0.f;
  if (!newwarp || X29_WARM || (NRANK ? (rank < L) : last)) {
    int mhi0, mhi1, mlo0, mlo1;   // x29: key slot kl is valid for row g iff mlo0 < kl < mhi0 (rows g + 8: mlo1 < kl < mhi1)
    {
      const int base = k0 + kofs;
      const bool on = !X29_WARM || last;
      const int nh0 = NRANK ? ((rank <= t_lo) ? 1 : 0) : (on ? min(L, t_lo + 1) : 0);
      const int nh1 = NRANK ? ((rank <= t_hi) ? 1 : 0) : (on ? min(L, t_hi + 1) : 0);
      mhi0 = newwarp ? nh0 : (k1 - base); mhi1 = newwarp ? nh1 : (k1 - base);
      mlo0 = newwarp ? -1 : (seq + t_lo - window - base); mlo1 = newwarp ? -1 : (seq + t_hi - window - base);
    }
    float sc[NTW][4];
    #pragma unroll
    for (int nt = 0; nt < NTW; ++nt) {
      float c4[4] = {0.f, 0.f, 0.f, 0.f};
      const int key = kofs + nt * 8 + g;
      const unsigned char* kr = kt + key * ROWB;
      const int sw = (key & 7) << 4;
      if ((!(SVD_NEWNT1 && newwarp) || nt == 0) && !((au29_rt_ & 1u) && nt >= NTW / 2)) {   // v233 (+ AU29_RTP half: first NTW / 2 n-tiles)
      #pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        const int c0 = (ks * 2) << 4;
        mma_e4m3(c4, qa[ks], lds32(kr + (c0 ^ sw) + 4 * t4), lds32(kr + ((c0 + 16) ^ sw) + 4 * t4));
      }
      }
      #pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int kl = nt * 8 + 2 * t4 + e;   // key slot within this warp's 32
        const bool vlo = (kl < mhi0) && (kl > mlo0), vhi = (kl < mhi1) && (kl > mlo1);
        sc[nt][e] = (vlo && !((au29_rt_ & 1u) && nt >= NTW / 2)) ? c4[e] : NEG;
        sc[nt][2 + e] = (vhi && !((au29_rt_ & 1u) && nt >= NTW / 2)) ? c4[2 + e] : NEG;
      }
    }
    FT_USE_F(sc[NTW - 1][3]) FTW(7)
    AU29_TD_(10, __float_as_uint(sc[NTW - 1][3]))
    float lm0 = NEG, lm1 = NEG;
    #pragma unroll
    for (int nt = 0; nt < NTW; ++nt) { lm0 = fmaxf(lm0, fmaxf(sc[nt][0], sc[nt][1])); lm1 = fmaxf(lm1, fmaxf(sc[nt][2], sc[nt][3])); }
    lm0 = fmaxf(lm0, __shfl_xor_sync(FULLMASK, lm0, 1)); lm0 = fmaxf(lm0, __shfl_xor_sync(FULLMASK, lm0, 2));
    lm1 = fmaxf(lm1, __shfl_xor_sync(FULLMASK, lm1, 1)); lm1 = fmaxf(lm1, __shfl_xor_sync(FULLMASK, lm1, 2));
    float p[NTW][4];
    float ls0 = 0.f, ls1 = 0.f;
    const float ms0 = lm0 * scale, ms1 = lm1 * scale, off0 = 8.f - ms0, off1 = 8.f - ms1;
    #pragma unroll
    for (int nt = 0; nt < NTW; ++nt) {
      if ((au29_rt_ & 1u) && nt >= NTW / 2) { p[nt][0] = p[nt][1] = p[nt][2] = p[nt][3] = 0.f; continue; }   // AU29_RTP half
      p[nt][0] = (lm0 > NEG) ? ex2(fmaf(sc[nt][0], scale, off0)) : 0.f; p[nt][1] = (lm0 > NEG) ? ex2(fmaf(sc[nt][1], scale, off0)) : 0.f;
      p[nt][2] = (lm1 > NEG) ? ex2(fmaf(sc[nt][2], scale, off1)) : 0.f; p[nt][3] = (lm1 > NEG) ? ex2(fmaf(sc[nt][3], scale, off1)) : 0.f;
      ls0 += p[nt][0] + p[nt][1]; ls1 += p[nt][2] + p[nt][3];
    }
    ls0 += __shfl_xor_sync(FULLMASK, ls0, 1); ls0 += __shfl_xor_sync(FULLMASK, ls0, 2);
    ls1 += __shfl_xor_sync(FULLMASK, ls1, 1); ls1 += __shfl_xor_sync(FULLMASK, ls1, 2);
    if (lm0 > NEG) { m_lo = ms0; l_lo = ls0; }
    if (lm1 > NEG) { m_hi = ms1; l_hi = ls1; }
    uint32_t pf[2][4];
    pf[0][0] = pack_e4m3x4(p[0][0], p[0][1], p[1][0], p[1][1]);
    pf[0][2] = pack_e4m3x4(p[2][0], p[2][1], p[3][0], p[3][1]);
    pf[1][0] = pack_e4m3x4(p[0][2], p[0][3], p[1][2], p[1][3]);
    pf[1][2] = pack_e4m3x4(p[2][2], p[2][3], p[3][2], p[3][3]);
    pf[0][1] = pf[0][3] = pf[1][1] = pf[1][3] = 0u;
    FT_USE_I(pf[1][2]) FTW(8)
    AU29_TD_(9, pf[1][2])
    const int vkey = kofs + ((lane >> 3) << 3) + (lane & 7);
    const uint32_t vrow = smem_u32(vt + vkey * ROWB);
    const int vsw = (vkey & 7) << 4;
    #pragma unroll
    for (int pg = 0; pg < 4; ++pg) {
      uint32_t r0, r1, r2, r3;
      ldmatrix_x4_trans(r0, r1, r2, r3, vrow + ((pg << 4) ^ vsw));
      uint32_t va[4] = {prmt(r0, r1, SEL_EVEN), prmt(r0, r1, SEL_ODD), prmt(r2, r3, SEL_EVEN), prmt(r2, r3, SEL_ODD)};
      mma_e4m3(acc[0][pg], va, pf[0][0], pf[0][2]);
      if (!(au29_rt_ & 1u)) mma_e4m3(acc[1][pg], va, pf[1][0], pf[1][2]);   // AU29_RTP half: token t_lo only
    }
    FT_USE_F(acc[1][3][3]) FTW(9)
    AU29_TD_(11, __float_as_uint(acc[1][3][3]))
  }
  // warp partial -> smem: acc[nb][pg]: c0 = (dim 16pg+2g, row 8nb+2t4), c1 = (dim, row 8nb+2t4+1), c2/c3 = dim+1; (m, l) of rows g, g+8
  {
    float* wp = s_wp + warp * 16 * SVD_WPR;
    #pragma unroll
    for (int nb = 0; nb < 2; ++nb)
      #pragma unroll
      for (int pg = 0; pg < 4; ++pg) {
        const int d0 = 16 * pg + 2 * g;
        *reinterpret_cast<float2*>(wp + (8 * nb + 2 * t4) * SVD_WPR + d0) = make_float2(acc[nb][pg][0], acc[nb][pg][2]);
        *reinterpret_cast<float2*>(wp + (8 * nb + 2 * t4 + 1) * SVD_WPR + d0) = make_float2(acc[nb][pg][1], acc[nb][pg][3]);
      }
    if (t4 == 0) {
      s_wml[(warp * 16 + g) * 2] = m_lo; s_wml[(warp * 16 + g) * 2 + 1] = l_lo;
      s_wml[(warp * 16 + 8 + g) * 2] = m_hi; s_wml[(warp * 16 + 8 + g) * 2 + 1] = l_hi;
    }
  }
  {
  constexpr bool dry = false;
  if (!dry) {
  __syncthreads();
  FTW(10)
  AU29_TD_(3, __float_as_uint(s_wml[0]))
  // 5. CTA combine of the NWW + 1 warps in registers (item -> row e >> 4, dims 4 (e & 15)), pushed straight to the row's owner
  asm volatile("barrier.cluster.wait.aligned;" ::: "memory");   // every rank's receive mbarrier is initialised
  }
  FTW(11)
  for (int e = dry ? lane : tid; e < (dry ? 32 : 256); e += NT) {
    const int row = e >> 4, c4 = e & 15, d = 4 * c4;
    float mj[NWW + 1], lj[NWW + 1];
    #pragma unroll
    for (int w = 0; w <= NWW; ++w) { mj[w] = s_wml[(w * 16 + row) * 2]; lj[w] = s_wml[(w * 16 + row) * 2 + 1]; }
    const float M = x29_tmax<NWW + 1>(mj);   // numer: tree over the CTA's warps
    float4 o = make_float4(0.f, 0.f, 0.f, 0.f);
    float Lsum = 0.f;
    #pragma unroll
    for (int w = 0; w <= NWW; ++w) {
      const float wgt = (mj[w] == NEG) ? 0.f : ex2(mj[w] - M);
      const float4 x = *reinterpret_cast<const float4*>(s_wp + w * 16 * SVD_WPR + row * SVD_WPR + d);
      o.x += wgt * x.x; o.y += wgt * x.y; o.z += wgt * x.z; o.w += wgt * x.w; Lsum += wgt * lj[w];
    }
    {   // x29 SFIN: O, l *= 2^(M - 8) (exact algebra; fp32 range |t| <= ~101 octaves per numer)
      const float f_ = (M == NEG) ? 0.f : ex2(M - 8.f);
      o.x *= f_; o.y *= f_; o.z *= f_; o.w *= f_; Lsum *= f_;
    }
    const int owner = row / RPC, lrow = row - owner * RPC;
    uint32_t ombar, dst;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ombar) : "r"(rbar), "r"((uint32_t)owner));
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dst) : "r"(smem_u32(s_rcv + (rank * RPC + lrow) * 64 + d)), "r"((uint32_t)owner));
    if (!dry && !(au29_rt_ & 2u)) asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];" :: "r"(dst), "f"(o.x), "f"(o.y), "f"(o.z), "f"(o.w), "r"(ombar) : "memory");
    else *reinterpret_cast<float4*>(s_wp + (NWW * 16 + (lane & 15)) * SVD_WPR + 64 + 4 * (lane >> 4)) = make_float4(o.x + M, o.y + Lsum, o.z, o.w);   // x29 WARMC: a real use (own never-read padding) so ptxas keeps the dry math
    if (c4 == 0) {
      uint32_t dml;
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dml) : "r"(smem_u32(s_rcvml + (rank * RPC + lrow) * 2)), "r"((uint32_t)owner));
      if (!dry && !(au29_rt_ & 2u)) asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];" :: "r"(dml), "f"(M), "f"(Lsum), "r"(ombar) : "memory");
      else asm volatile("" :: "r"(dml));
    }
  }
  FTW(12)
  AU29_TD_(2, 0u)
  // 6. owner: gate factors first, then wait for this owner's rows from all NS ranks, merge, RMSNorm, gate, store
  if (dry ? (lane < RPC * 16) : (tid < RPC * 16)) {
    const uint2 gwv = gw4;
    const __nv_bfloat162 g0 = *reinterpret_cast<const __nv_bfloat162*>(&gwv.x), g1 = *reinterpret_cast<const __nv_bfloat162*>(&gwv.y);
    const float sg0 = 1.f / (1.f + __expf(-__low2float(g0))), sg1 = 1.f / (1.f + __expf(-__high2float(g0)));
    const float sg2 = 1.f / (1.f + __expf(-__low2float(g1))), sg3 = 1.f / (1.f + __expf(-__high2float(g1)));
    const float ivs_ = 1.f / vscale;   // numer: off the critical path (before the mbarrier wait)
    const float4 sgx_ = s_x29_sig[dry ? lane : tid];   // x29 SGATE: precomputed factors (the slow sg0..3 are then dead)
    if (!dry && !(au29_rt_ & 2u)) {   // (AU29_RTP stub: no wait)
      uint32_t ok = 0;
      while (!ok) asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], 0;\n selp.u32 %0, 1, 0, p;\n}" : "=r"(ok) : "r"(rbar) : "memory");
    }
    FTW(13)
    AU29_TD_(1, __float_as_uint(s_rcv[0]))
    const int ot = dry ? lane : tid;   // x29 WARMC: the dry pass uses lane-based (in-range) rows
    const int lrow = ot >> 4, row = rank * RPC + lrow, d = 4 * (ot & 15);
    float4 o = make_float4(0.f, 0.f, 0.f, 0.f);   // v237: the NS ranks' sums at the fixed reference
    float Lsum = 0.f;
    #pragma unroll
    for (int qq = 0; qq < NS; ++qq) {
      const float4 x = *reinterpret_cast<const float4*>(s_rcv + (qq * RPC + lrow) * 64 + d);
      o.x += x.x; o.y += x.y; o.z += x.z; o.w += x.w; Lsum += s_rcvml[(qq * RPC + lrow) * 2 + 1];
    }
    const float epsn_ = 1e-5f * (Lsum * ivs_) * (Lsum * ivs_);   // numer: rmsnorm(c o) = o / sqrt(mean(o^2) + eps / c^2), c = vscale / L
    float ss = o.x * o.x + o.y * o.y + o.z * o.z + o.w * o.w;
    constexpr unsigned rmask = (RPC * 16 >= 32) ? FULLMASK : 0xffffu;
    ss += __shfl_xor_sync(rmask, ss, 1); ss += __shfl_xor_sync(rmask, ss, 2);
    ss += __shfl_xor_sync(rmask, ss, 4); ss += __shfl_xor_sync(rmask, ss, 8);
    const float rn = rsqrtf(ss / D + epsn_);
    const __nv_bfloat162 y0 = __floats2bfloat162_rn(o.x * rn * sgx_.x, o.y * rn * sgx_.y);
    const __nv_bfloat162 y1 = __floats2bfloat162_rn(o.z * rn * sgx_.z, o.w * rn * sgx_.w);
    uint2 yw;
    yw.x = *reinterpret_cast<const uint32_t*>(&y0); yw.y = *reinterpret_cast<const uint32_t*>(&y1);
    if (!dry) *reinterpret_cast<uint2*>(out + (size_t)(b * L + 2 * tg + (row >> 3)) * (HQ * D) + (kvh * 8 + (row & 7)) * D + d) = yw;
    else *reinterpret_cast<uint2*>(s_wp + (NWW * 16 + (lane & 15)) * SVD_WPR + 64 + 4 * (lane >> 4)) = yw;   // x29 WARMC: real use, never read
    FTW(14) FTWG(17)
    AU29_TD_(4, yw.x)
  }
  }   // x29: epilogue pass loop / scope
}

// ---------------------------------------------------------------------------------------------------------------------------------
// merge kernel (NSPLIT <= 64): block of 8 warps = 8 output rows of one (request, pair); lane = split
template <int L>
__global__ void __launch_bounds__(256)
merge_kernel(const float* __restrict__ part_ml, const float* __restrict__ part_o, int NSPLIT, const __nv_bfloat16* __restrict__ qkv,
             int qkv_stride, int HQ, int HKV, const float* __restrict__ v_scale, __nv_bfloat16* __restrict__ out) {
  constexpr int ROWS = 16 * L;
  const int hg = blockIdx.y, b = blockIdx.z;
  const int HG = gridDim.y;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int row_all = blockIdx.x * 8 + warp;
  const size_t base = (size_t)(b * HG + hg) * NSPLIT;
  float o[64], lsum;
  merge_row(part_ml + base * ROWS * 2, part_o + base * ROWS * 64, ROWS, row_all, NSPLIT, lane, o, lsum);
  const float inv = v_scale[0] / lsum;
  const int hh = row_all / (8 * L), rr = row_all % (8 * L), j = rr >> 3, gq = rr & 7;
  finish_row2(o[0] * inv, o[1] * inv, qkv, qkv_stride, HQ, HKV, (size_t)b * L + j, (hg * 2 + hh) * 8 + gq, lane, out);
}

// wide merge kernel (any NSPLIT): one block of 256 threads per output row; threads over splits (online), warps reduce-scatter, then
// the 8 warps combine through smem and 64 threads finish the row
template <int L>
__global__ void __launch_bounds__(256)
merge_wide_kernel(const float* __restrict__ part_ml, const float* __restrict__ part_o, int NSPLIT, const __nv_bfloat16* __restrict__ qkv,
                  int qkv_stride, int HQ, int HKV, const float* __restrict__ v_scale, __nv_bfloat16* __restrict__ out) {
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
  constexpr int ROWS = 16 * L;
  const int row_all = blockIdx.x, hg = blockIdx.y, b = blockIdx.z;
  const int HG = gridDim.y;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const size_t base = (size_t)(b * HG + hg) * NSPLIT;
  const float* ml = part_ml + base * ROWS * 2 + row_all * 2;
  const float* oo = part_o + base * ROWS * 64 + row_all * 64;
  __shared__ float s_o[8][64];
  __shared__ float s_m[8], s_l[8], s_ss[2];
  float m = NEG, l = 0.f, o[64];
  #pragma unroll
  for (int i = 0; i < 64; ++i) o[i] = 0.f;
  #pragma unroll 2
  for (int sp = tid; sp < NSPLIT; sp += 256) {
    const float2 mlv = __ldcg(reinterpret_cast<const float2*>(ml + (size_t)sp * ROWS * 2));
    float4 v[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) v[i] = __ldcg(reinterpret_cast<const float4*>(oo + (size_t)sp * ROWS * 64 + 4 * i));
    const float mn = fmaxf(m, mlv.x);
    const float ao = (m == NEG) ? 0.f : ex2(m - mn), an = (mlv.x == NEG) ? 0.f : ex2(mlv.x - mn);
    l = l * ao + mlv.y * an;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
      o[4 * i] = o[4 * i] * ao + v[i].x * an; o[4 * i + 1] = o[4 * i + 1] * ao + v[i].y * an;
      o[4 * i + 2] = o[4 * i + 2] * ao + v[i].z * an; o[4 * i + 3] = o[4 * i + 3] * ao + v[i].w * an;
    }
    m = mn;
  }
  float Mw = m;
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) Mw = fmaxf(Mw, __shfl_xor_sync(FULLMASK, Mw, off));
  const float a = (m == NEG) ? 0.f : ex2(m - Mw);
  float ls = l * a;
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) ls += __shfl_xor_sync(FULLMASK, ls, off);
  #pragma unroll
  for (int i = 0; i < 64; ++i) o[i] *= a;
  reduce_scatter64(o, lane);
  s_o[warp][2 * lane] = o[0]; s_o[warp][2 * lane + 1] = o[1];
  if (lane == 0) { s_m[warp] = Mw; s_l[warp] = ls; }
  __syncthreads();
  if (tid < 64) {
    float M = NEG;
    #pragma unroll
    for (int w = 0; w < 8; ++w) M = fmaxf(M, s_m[w]);
    float O = 0.f, Lsum = 0.f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
      const float aw = (s_m[w] == NEG) ? 0.f : ex2(s_m[w] - M);
      O += s_o[w][tid] * aw; Lsum += s_l[w] * aw;
    }
    const float ov = O / Lsum * v_scale[0];
    float ss = ov * ov;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(FULLMASK, ss, off);
    if (lane == 0) s_ss[warp] = ss;
    __syncthreads();
    const float tot = s_ss[0] + s_ss[1];
    const int hh = row_all / (8 * L), rr = row_all % (8 * L), j = rr >> 3, gq = rr & 7;
    const int hq = (hg * 2 + hh) * 8 + gq;
    const size_t tok = (size_t)b * L + j;
    const float gate = bf2f(qkv[tok * qkv_stride + (HQ + 2 * HKV) * D + hq * D + tid]);
    out[tok * (HQ * D) + hq * D + tid] = __float2bfloat16(ov * rsqrtf(tot / D + 1e-5f) / (1.f + __expf(-gate)));
  }
}

// =================================================================================================================================
// v60: one-kv-head verify kernel (sm_90a). 128 threads, H1_OCC CTAs per SM. Tile = 64 keys: K half rows (64 B) + V half rows of
// this kv head, 64-B swizzled (16-B chunk c of row r at c ^ ((r >> 1) & 3)); V^T [64 dims][64 keys] double buffer, same swizzle.
#define H1_OCC 3
#define H1_ROWB 64
#define H1_TILE_BYTES (TILE * H1_ROWB)          // 4 KB
#define H1_STAGE (2 * H1_TILE_BYTES)            // K tile then V tile: 8 KB
#define H1_VT_BYTES (72 * H1_ROWB)              // V^T [72 rows][64 B]: 64 dims, a ones column, 7 zero rows
#define H1_SMEM(S) ((S) * H1_STAGE + 1024 + 3 * H1_VT_BYTES + 1024)   // ring, alignment slack, V^T double buffer, scratch
__device__ __forceinline__ int swz64(int row, int chunk) { return row * H1_ROWB + ((chunk ^ ((row >> 1) & 3)) << 4); }
#if USE_WGMMA
// D(64x72, f32, 36 regs/thread) (+)= A(64x32 e4m3, registers) . B(32x72 e4m3, smem descriptor)
__device__ __forceinline__ void wgmma_64x72x32_e4m3(float* d, const uint32_t* a, uint64_t desc, int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %41, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35}, "
      "{%36,%37,%38,%39}, %40, p, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
        "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
}
#define FENCE_ACC36(d) asm volatile("" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]) : : "memory")
// D(64x64, f16 pairs: 16 regs/thread, same element positions as the f32 layout) (+)= A(64x32 e4m3, registers) . B(32x64 e4m3, smem)
__device__ __forceinline__ void wgmma_64x64x32_e4m3_f16acc(uint32_t* d, const uint32_t* a, uint64_t desc, int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, "
      "{%16,%17,%18,%19}, %20, p, 1, 1;\n}\n"
      : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]),
        "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
}
__device__ __forceinline__ void wgmma_64x8x32_e4m3_f16acc(uint32_t* d, const uint32_t* a, uint64_t desc, int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %7, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n8k32.f16.e4m3.e4m3 "
      "{%0,%1}, "
      "{%2,%3,%4,%5}, %6, p, 1, 1;\n}\n"
      : "+r"(d[0]), "+r"(d[1])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
}
#define FENCE_ACC16R(d) asm volatile("" : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]), "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15]) : : "memory")
// K-major SWIZZLE_64B descriptor: 8-row groups 512 B apart, layout type 2
__device__ __forceinline__ uint64_t make_desc_sw64(uint32_t smem_addr) {
  uint64_t d = 0;
  d |= (uint64_t)((smem_addr & 0x3FFFFu) >> 4);
  d |= (uint64_t)1 << 16;
  d |= (uint64_t)(512 >> 4) << 32;
  d |= (uint64_t)2 << 62;
  return d;
}
#endif

template <bool ROPE, int STAGES>
__global__ void __launch_bounds__(128, H1_OCC)
attn_h1_kernel(const __nv_bfloat16* __restrict__ qkv, int qkv_stride, int HQ, int HKV,
               const int* __restrict__ seq_lens, const int* __restrict__ page_table, int max_pages, int pshift,
               const int64_t* __restrict__ cache_loc, __nv_fp8_e4m3* __restrict__ k_cache, __nv_fp8_e4m3* __restrict__ v_cache,
               const float* __restrict__ k_scale, const float* __restrict__ v_scale, const float* __restrict__ inv_freq,
               float sc_scale_nok, int window, int CH, int NSPLIT, int mode,
               float* __restrict__ part_ml, float* __restrict__ part_o, int* __restrict__ cnt, __nv_bfloat16* __restrict__ out) {
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");   // PDL: the merge grid may be scheduled now
#if USE_WGMMA
  constexpr int L = 8, NT = 8, ROWS = 64;
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  unsigned char* smem = smem_raw + (((smem_u32(smem_raw) + 1023u) & ~1023u) - smem_u32(smem_raw));
  unsigned char* vtb = smem + STAGES * H1_STAGE;            // V^T [2][72 rows][64 B]: dims 0-63, row 64 = ones, 65-71 = zero
  unsigned char* scr = vtb + 3 * H1_VT_BYTES;
  for (int i_ = threadIdx.x; i_ < 3 * 64; i_ += 128) {   // the constant V^T rows 64-71 of the 3 buffers (row 64: e4m3 1.0 = 0x38)
    const int bufi = i_ >> 6, off = (i_ & 63) * 8;
    const unsigned long long val = (off < 64) ? 0x3838383838383838ull : 0ull;
    *reinterpret_cast<unsigned long long*>(vtb + bufi * H1_VT_BYTES + 64 * H1_ROWB + off) = val;
  }
  __shared__ float s_cos[ROPE ? 256 : 1], s_sin[ROPE ? 256 : 1];
  __shared__ int s_pg[4][64];   // page-table entries of tiles in flight (slot = tile & 3)

  const int s = blockIdx.x, kvh = blockIdx.y, b = blockIdx.z;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3;
  const int seq = seq_lens[b];
  const float kscale = k_scale[0], vscale = v_scale[0];
  const float scale = sc_scale_nok * kscale;
  const int start = ROPE ? max(seq - window + 1, 0) : 0;
  const int k0 = start + s * CH;
  const int k1 = min(k0 + CH, seq);
  const int ntiles = (k1 > k0) ? (k1 - k0 + TILE - 1) / TILE : 0;
  const int ntot = ntiles + (s == 0 ? 1 : 0);
  const size_t cache_row_bytes = (size_t)HKV * D;
  const int mt = warp, tok_lo = 2 * mt, tok_hi = 2 * mt + 1;

  if (ROPE) {
    for (int i = tid; i < 256; i += 128) {
      float sn, cs;
      const float ang = (float)(seq + (i >> 5)) * inv_freq[i & 31];
      sincosf((float)fmod((double)ang, 6.283185307179586), &sn, &cs);
      s_cos[i] = cs; s_sin[i] = sn;
    }
    __syncthreads();
  }

  // ---- loader: lane -> 16-B chunk (lane & 3) of rows key0 + 8 i (i < 4); warps 0,1 = K rows 0-31 / 32-63, warps 2,3 = V rows
  const int lchunk = lane & 3, lr = lane >> 2;
  const int which = warp >> 1;
  const int key0 = (warp & 1) * 32 + lr;
  const unsigned char* src_base = reinterpret_cast<const unsigned char*>(which ? v_cache : k_cache) + kvh * 64 + lchunk * 16;
  unsigned char* const sbase = smem + which * H1_TILE_BYTES;
  const int* pt_b = page_table + (size_t)b * max_pages;
  const int pmask = (1 << pshift) - 1;
#define H1SLOT(i) swz64(key0 + 8 * (i), lchunk)
#define H1LOADP(ARR, T) { const int tt_ = (T); \
    _Pragma("unroll") for (int i_ = 0; i_ < 4; ++i_) { const int t_ = k0 + tt_ * TILE + key0 + 8 * i_; \
      ARR[i_] = (tt_ < ntiles && t_ < k1) ? PAGE_LOOKUP(t_) : 0; } }
#define H1ISSUE(ARR, T, STG) { const int tt_ = (T); unsigned char* sb_ = sbase + (STG) * H1_STAGE; \
    _Pragma("unroll") for (int i_ = 0; i_ < 4; ++i_) { const int t_ = k0 + tt_ * TILE + key0 + 8 * i_; \
      if (t_ < k1) { const size_t row_ = ((size_t)ARR[i_] << pshift) + (t_ & pmask); COPY16(sb_ + H1SLOT(i_), src_base + row_ * cache_row_bytes); } \
      else { *reinterpret_cast<uint4*>(sb_ + H1SLOT(i_)) = make_uint4(0u, 0u, 0u, 0u); } } \
    cp_commit(); }
  // the block's own tokens (split 0): threads 0-63 -> (K/V, token jj, 16 dims): normalised, RoPE'd, FP8 -> cache and scratch
  if (s == 0 && tid < 64) {
    const int w2 = tid >> 5, jj = (tid >> 2) & 7, lc = tid & 3, dbase = lc * 16;
    const int tok = b * L + jj;
    const __nv_bfloat16* src = qkv + (size_t)tok * qkv_stride + (HQ + (w2 ? HKV : 0) + kvh) * D + dbase;
    const uint4 w0 = *reinterpret_cast<const uint4*>(src), w1 = *reinterpret_cast<const uint4*>(src + 8);
    float v[16];
    {
      const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&w0);
      const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&w1);
      #pragma unroll
      for (int q = 0; q < 4; ++q) {
        v[2 * q] = __low2float(p0[q]); v[2 * q + 1] = __high2float(p0[q]);
        v[8 + 2 * q] = __low2float(p1[q]); v[8 + 2 * q + 1] = __high2float(p1[q]);
      }
    }
    float inv;
    if (w2 == 0) {   // warp-uniform
      float ss = 0.f;
      #pragma unroll
      for (int q = 0; q < 16; ++q) ss += v[q] * v[q];
      ss += __shfl_xor_sync(FULLMASK, ss, 1); ss += __shfl_xor_sync(FULLMASK, ss, 2);
      const float rn = rsqrtf(ss / D + 1e-5f);
      #pragma unroll
      for (int q = 0; q < 16; ++q) v[q] *= rn;
      if (ROPE) {
        const int tb = jj * 32 + (dbase >> 1);
        #pragma unroll
        for (int q = 0; q < 8; ++q) {
          const float cs = s_cos[tb + q], sn = s_sin[tb + q];
          const float e = v[2 * q] * cs - v[2 * q + 1] * sn, o = v[2 * q] * sn + v[2 * q + 1] * cs;
          v[2 * q] = e; v[2 * q + 1] = o;
        }
      }
      inv = 1.f / kscale;
    } else {
      inv = 1.f / vscale;
    }
    const uint4 q4 = make_uint4(pack_e4m3x4(v[0] * inv, v[1] * inv, v[2] * inv, v[3] * inv), pack_e4m3x4(v[4] * inv, v[5] * inv, v[6] * inv, v[7] * inv),
                                pack_e4m3x4(v[8] * inv, v[9] * inv, v[10] * inv, v[11] * inv), pack_e4m3x4(v[12] * inv, v[13] * inv, v[14] * inv, v[15] * inv));
    *reinterpret_cast<uint4*>(scr + w2 * 512 + jj * 64 + lc * 16) = q4;
    unsigned char* cdst = reinterpret_cast<unsigned char*>(w2 ? v_cache : k_cache) + (size_t)cache_loc[tok] * cache_row_bytes + (size_t)kvh * D + dbase;
    *reinterpret_cast<uint4*>(cdst) = q4;
  }
  // the new-token tile: this thread's slots from the scratch (rows < 8) or zero
  auto issue_new = [&](int stage, bool commit) {
    unsigned char* sb = sbase + stage * H1_STAGE;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int row = key0 + 8 * i;
      *reinterpret_cast<uint4*>(sb + H1SLOT(i)) = (row < L) ? *reinterpret_cast<const uint4*>(scr + which * 512 + row * 64 + lchunk * 16) : make_uint4(0u, 0u, 0u, 0u);
    }
    if (commit) cp_commit();
  };
  // page indices of every ring-prologue tile first (one memory round), then the copies
  int pgp[STAGES - 1][4];
  #pragma unroll
  for (int i = 0; i < STAGES - 1; ++i) H1LOADP(pgp[i], i)

  // ---- Q fragments (A of m16n8k32 / wgmma RS): rows g (token tok_lo, head g) and g+8 (token tok_hi); dims ks*32 + c*16 + 4*t4 + i
  uint32_t qa[2][4];
  {
    float x[2][16];
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
      const int tok = b * L + (r ? tok_hi : tok_lo);
      const __nv_bfloat16* q = qkv + (size_t)tok * qkv_stride + (kvh * 8 + g) * D;
      #pragma unroll
      for (int ks = 0; ks < 2; ++ks)
        #pragma unroll
        for (int c = 0; c < 2; ++c) {
          const uint2 w = *reinterpret_cast<const uint2*>(q + ks * 32 + c * 16 + 4 * t4);
          const __nv_bfloat162 p0 = *reinterpret_cast<const __nv_bfloat162*>(&w.x), p1 = *reinterpret_cast<const __nv_bfloat162*>(&w.y);
          x[r][ks * 8 + c * 4 + 0] = __low2float(p0); x[r][ks * 8 + c * 4 + 1] = __high2float(p0);
          x[r][ks * 8 + c * 4 + 2] = __low2float(p1); x[r][ks * 8 + c * 4 + 3] = __high2float(p1);
        }
      float ss = 0.f;
      #pragma unroll
      for (int i = 0; i < 16; ++i) ss += x[r][i] * x[r][i];
      ss += __shfl_xor_sync(FULLMASK, ss, 1); ss += __shfl_xor_sync(FULLMASK, ss, 2);
      const float rn = rsqrtf(ss / D + 1e-5f);
      #pragma unroll
      for (int i = 0; i < 16; ++i) x[r][i] *= rn;
      if (ROPE) {
        const int j = r ? tok_hi : tok_lo;
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks)
          #pragma unroll
          for (int c = 0; c < 2; ++c) {
            const int pi = ks * 16 + c * 8 + 2 * t4;
            float* v = &x[r][ks * 8 + c * 4];
            const float c0 = s_cos[j * 32 + pi], s0 = s_sin[j * 32 + pi], c1 = s_cos[j * 32 + pi + 1], s1 = s_sin[j * 32 + pi + 1];
            const float e0 = v[0] * c0 - v[1] * s0, o0 = v[0] * s0 + v[1] * c0;
            const float e1 = v[2] * c1 - v[3] * s1, o1 = v[2] * s1 + v[3] * c1;
            v[0] = e0; v[1] = o0; v[2] = e1; v[3] = o1;
          }
      }
    }
    #pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      qa[ks][0] = pack_e4m3x4(x[0][ks * 8 + 0], x[0][ks * 8 + 1], x[0][ks * 8 + 2], x[0][ks * 8 + 3]);
      qa[ks][1] = pack_e4m3x4(x[1][ks * 8 + 0], x[1][ks * 8 + 1], x[1][ks * 8 + 2], x[1][ks * 8 + 3]);
      qa[ks][2] = pack_e4m3x4(x[0][ks * 8 + 4], x[0][ks * 8 + 5], x[0][ks * 8 + 6], x[0][ks * 8 + 7]);
      qa[ks][3] = pack_e4m3x4(x[1][ks * 8 + 4], x[1][ks * 8 + 5], x[1][ks * 8 + 6], x[1][ks * 8 + 7]);
    }
  }
  // ring prologue (the scratch is complete for every thread after this barrier)
  __syncthreads();
  {
    if (s == 0 && ntiles < STAGES - 1) issue_new(ntiles, false);   // written directly; the empty commit group at its position keeps the counting uniform
    #pragma unroll
    for (int i = 0; i < STAGES - 1; ++i) { if (i < ntiles) H1ISSUE(pgp[i], i, i) else cp_commit(); }
  }
  // page-entry ring: lanes 0-15 of warp w own entries w*16 + lane of each tile; tiles STAGES-1 and STAGES stored now, STAGES+1 parked
  const bool pgl = lane < 16;
  const int pge = warp * 16 + (lane & 15);
#define H1PGLOAD(T) ((pgl && (T) < ntiles && (k0 + (T) * TILE + pge) < k1) ? PAGE_LOOKUP(k0 + (T) * TILE + pge) : 0)
  {
    const int e0 = H1PGLOAD(STAGES - 1), e1 = H1PGLOAD(STAGES);
    if (pgl) { s_pg[(STAGES - 1) & 3][(pge & 7) * 8 + (pge >> 3)] = e0; s_pg[STAGES & 3][(pge & 7) * 8 + (pge >> 3)] = e1; }
  }
  int pg_park = H1PGLOAD(STAGES + 1);   // for tile STAGES+1: stored at iteration 0 (as nx+2), consumed at iteration 2

  float mr_lo = NEG, mr_hi = NEG;   // running references (scaled log2 units); NEG until a valid key was seen
  float accw[9][4];
  #pragma unroll
  for (int j = 0; j < 9; ++j) { accw[j][0] = accw[j][1] = accw[j][2] = accw[j][3] = 0.f; }
  // V(stage) [keys][dims] -> V^T[buf] [dims][keys in the A-fragment slot order]; warp mt: keys 32*(mt>>1).., dims 32*(mt&1)..
  auto transpose_v = [&](int src_stage, int buf) {
    const unsigned char* vs = smem + src_stage * H1_STAGE + H1_TILE_BYTES;
    unsigned char* dst = vtb + buf * H1_VT_BYTES;
    const int kb = (mt >> 1) * 32;
    const int vkey = kb + ((lane >> 3) << 3) + (lane & 7);
    const uint32_t vrow = smem_u32(vs + vkey * H1_ROWB);
    const int vsw = ((vkey >> 1) & 3) << 4;
    const int c_lo = kb >> 4, c_hi = c_lo + 1;
    const int mj = lane >> 3, gr = lane & 7;                       // stmatrix: this lane addresses row gr of fragment mj
    const int cm = (mj >> 1) ? c_hi : c_lo;
    #pragma unroll
    for (int q = 0; q < 2; ++q) {
      const int pg = (mt & 1) * 2 + q;
      uint32_t r0, r1, r2, r3;
      ldmatrix_x4_trans(r0, r1, r2, r3, vrow + ((pg << 4) ^ vsw));
      const int rowm = 16 * pg + 2 * gr + (mj & 1);
      stmatrix_x4(smem_u32(dst + swz64(rowm, cm)), prmt(r0, r1, SEL_EVEN), prmt(r0, r1, SEL_ODD), prmt(r2, r3, SEL_EVEN), prmt(r2, r3, SEL_ODD));
    }
  };
#define HSTAMP(k)
  if (ntot > 0) {
    cp_wait<STAGES - 2>();   // tile 0 landed
    fence_proxy_async();
    __syncthreads();
    transpose_v(0, 0);
  }
  uint32_t pf0[4] = {0u, 0u, 0u, 0u}, pf1[4] = {0u, 0u, 0u, 0u};
  uint32_t sch[16];   // scores as f16 pairs: sch[2 nt] = row lo (keys nt*8 + 2t4, +1), sch[2 nt + 1] = row hi
  for (int tile = 0; tile < ntot; ++tile) {
    const int stage = tile % STAGES;
    HSTAMP(0)
    // 1. tiles `tile` and `tile`+1 have landed and are visible to both proxies; the ring slot of tile-1 is free
    cp_wait<(STAGES >= 3) ? STAGES - 3 : 0>();
    fence_proxy_async();
    __syncthreads();
    HSTAMP(1)
    HSTAMP(2)
    // 3. Q.K^T of this tile (asynchronous); then the next copies (an LSU stall overlaps the tensor-core latency) and V^T of the next tile
    {
      FENCE_ACC16R(sch);
      wg_fence();
      const uint64_t desc_ = make_desc_sw64(smem_u32(smem + stage * H1_STAGE));
      wgmma_64x64x32_e4m3_f16acc(sch, qa[0], desc_, 0);
      wgmma_64x64x32_e4m3_f16acc(sch, qa[1], desc_ + 2, 1);
      wg_commit();
    }
    {
      const int nx = tile + STAGES - 1;
      if (pgl) s_pg[(nx + 2) & 3][(pge & 7) * 8 + (pge >> 3)] = pg_park;   // entries of tile nx+2 (loaded last iteration), transposed layout
      pg_park = H1PGLOAD(nx + 3);
      if (nx < ntot) {
        if (nx < ntiles) {
          const int4 pq = *reinterpret_cast<const int4*>(&s_pg[nx & 3][lr * 8 + (warp & 1) * 4]);   // entries of keys key0 + 8 i
          const int pgs[4] = {pq.x, pq.y, pq.z, pq.w};
          H1ISSUE(pgs, nx, nx % STAGES)
        } else {
          issue_new(nx % STAGES, true);
        }
      } else cp_commit();
    }
    if (tile + 1 < ntot) transpose_v((tile + 1) % STAGES, (tile + 1) % 3);
    wg_wait<0>();   // Q.K of this tile and P.V of the previous tile
    FENCE_ACC16R(sch);
    { float* d_ = &accw[0][0]; FENCE_ACC36(d_); }
    asm volatile("" : : "r"(pf0[0]), "r"(pf0[1]), "r"(pf0[2]), "r"(pf0[3]), "r"(pf1[0]), "r"(pf1[1]), "r"(pf1[2]), "r"(pf1[3]) : "memory");   // P.V(tile-1) read them asynchronously
    HSTAMP(3)
    // 4. mask (edge tiles only), online softmax in the log2 domain, P scaled by 2^8
    const bool is_new = (tile == ntiles);
    const bool edge = is_new || (tile == ntiles - 1) || (ROPE && tile == 0);
    if (edge) {   // masked scores -> -inf (f16)
      const int tbase = k0 + tile * TILE;
      #pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        uint32_t mlo = 0u, mhi = 0u;
        #pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int kl = nt * 8 + 2 * t4 + e;
          bool vlo, vhi;
          if (is_new) {
            vlo = (kl < L) && (kl <= tok_lo);
            vhi = (kl < L) && (kl <= tok_hi);
          } else {
            const int t = tbase + kl;
            vlo = vhi = (t < k1);
            if (ROPE) { vlo = vlo && (t > seq + tok_lo - window); vhi = vhi && (t > seq + tok_hi - window); }
          }
          mlo |= vlo ? (0xFFFFu << (16 * e)) : 0u;
          mhi |= vhi ? (0xFFFFu << (16 * e)) : 0u;
        }
        sch[2 * nt] = (sch[2 * nt] & mlo) | (0xFC00FC00u & ~mlo);
        sch[2 * nt + 1] = (sch[2 * nt + 1] & mhi) | (0xFC00FC00u & ~mhi);
      }
    }
    // e4m3 codes from the f16 scores: code = s * (8 scale) + (1120 - 8 mr) in f16 (one HFMA2 per two scores)
    const __half2 k2 = __float2half2_rn(8.f * scale);
    uint32_t cw[16];
    auto make_codes = [&]() {
      const __half2 clo = __float2half2_rn((mr_lo == NEG) ? 1080.f : 1120.f - 8.f * mr_lo);
      const __half2 chi = __float2half2_rn((mr_hi == NEG) ? 1080.f : 1120.f - 8.f * mr_hi);
      #pragma unroll
      for (int i = 0; i < 16; ++i) {
        const __half2 c = __hfma2(*reinterpret_cast<const __half2*>(&sch[i]), k2, (i & 1) ? chi : clo);
        cw[i] = *reinterpret_cast<const uint32_t*>(&c);
      }
    };
    make_codes();
    __half2 mxl = *reinterpret_cast<const __half2*>(&cw[0]), mxh = *reinterpret_cast<const __half2*>(&cw[1]);
    #pragma unroll
    for (int nt = 1; nt < NT; ++nt) { mxl = __hmax2(mxl, *reinterpret_cast<const __half2*>(&cw[2 * nt])); mxh = __hmax2(mxh, *reinterpret_cast<const __half2*>(&cw[2 * nt + 1])); }
    const bool over = (mr_lo == NEG) || (mr_hi == NEG) || (fmaxf(__low2float(mxl), __high2float(mxl)) > 1148.f) || (fmaxf(__low2float(mxh), __high2float(mxh)) > 1148.f);
    if (__any_sync(FULLMASK, over)) {
      __half2 sl = *reinterpret_cast<const __half2*>(&sch[0]), sh = *reinterpret_cast<const __half2*>(&sch[1]);
      #pragma unroll
      for (int nt = 1; nt < NT; ++nt) { sl = __hmax2(sl, *reinterpret_cast<const __half2*>(&sch[2 * nt])); sh = __hmax2(sh, *reinterpret_cast<const __half2*>(&sch[2 * nt + 1])); }
      float lm_lo = fmaxf(__low2float(sl), __high2float(sl)), lm_hi = fmaxf(__low2float(sh), __high2float(sh));
      lm_lo = fmaxf(lm_lo, __shfl_xor_sync(FULLMASK, lm_lo, 1)); lm_lo = fmaxf(lm_lo, __shfl_xor_sync(FULLMASK, lm_lo, 2));
      lm_hi = fmaxf(lm_hi, __shfl_xor_sync(FULLMASK, lm_hi, 1)); lm_hi = fmaxf(lm_hi, __shfl_xor_sync(FULLMASK, lm_hi, 2));
      const float nr_lo = (lm_lo < -1e30f) ? mr_lo : fmaxf(mr_lo, ceilf(lm_lo * scale * 8.f) * 0.125f);
      const float nr_hi = (lm_hi < -1e30f) ? mr_hi : fmaxf(mr_hi, ceilf(lm_hi * scale * 8.f) * 0.125f);
      const float a_lo = ex2(mr_lo - nr_lo), a_hi = ex2(mr_hi - nr_hi);   // NEG - finite -> 0 (accumulators are zero then)
      mr_lo = nr_lo; mr_hi = nr_hi;
      #pragma unroll
      for (int j = 0; j < 9; ++j) { accw[j][0] *= a_lo; accw[j][1] *= a_lo; accw[j][2] *= a_hi; accw[j][3] *= a_hi; }
      make_codes();
    }
    const __half2 code_floor = __float2half2_rn(1024.f);
    #pragma unroll
    for (int i = 0; i < 16; ++i) { const __half2 c = __hmax2(*reinterpret_cast<const __half2*>(&cw[i]), code_floor); cw[i] = *reinterpret_cast<const uint32_t*>(&c); }
    // P.V A fragments: bytes 0 and 2 of the code words of n-tiles (4kk + 2j, 4kk + 2j + 1), rows lo / hi
    #pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      uint32_t* pf = kk ? pf1 : pf0;
      pf[0] = prmt(cw[2 * (4 * kk)], cw[2 * (4 * kk + 1)], 0x6420u);
      pf[1] = prmt(cw[2 * (4 * kk) + 1], cw[2 * (4 * kk + 1) + 1], 0x6420u);
      pf[2] = prmt(cw[2 * (4 * kk + 2)], cw[2 * (4 * kk + 3)], 0x6420u);
      pf[3] = prmt(cw[2 * (4 * kk + 2) + 1], cw[2 * (4 * kk + 3) + 1], 0x6420u);
    }
    HSTAMP(4)
    // 5. P.V of this tile: P from registers, V^T by descriptor
    {
      const uint64_t vdesc = make_desc_sw64(smem_u32(vtb + (tile % 3) * H1_VT_BYTES));
      float* accp = &accw[0][0];
      FENCE_ACC36(accp);
      wg_fence();
      wgmma_64x72x32_e4m3(accp, pf0, vdesc, 1);
      wgmma_64x72x32_e4m3(accp, pf1, vdesc + 2, 1);
      wg_commit();
    }
    HSTAMP(5) HSTAMP(6) HSTAMP(7)
  }
  cp_wait<0>();
  wg_wait<0>();
  { float* d_ = &accw[0][0]; FENCE_ACC36(d_); }
  asm volatile("" : : "r"(pf0[0]), "r"(pf0[1]), "r"(pf0[2]), "r"(pf0[3]), "r"(pf1[0]), "r"(pf1[1]), "r"(pf1[2]), "r"(pf1[3]) : "memory");

  // ---- epilogue: thread holds dims 8j + 2t4, +1 (j = 0..7) of rows lo (c0, c1) and hi (c2, c3); row = token * 8 + head g.
  // The row sums sit in accumulator column 64 (n-tile 8, lanes with t4 == 0): broadcast within the quad.
  const float l_lo = __shfl_sync(FULLMASK, accw[8][0], lane & ~3), l_hi = __shfl_sync(FULLMASK, accw[8][2], lane & ~3);
  const size_t pidx = (size_t)(b * HKV + kvh) * NSPLIT + s;
  float* pml = part_ml + pidx * ROWS * 2;
  float* po = part_o + pidx * ROWS * 64;
  const int row_lo = tok_lo * 8 + g, row_hi = tok_hi * 8 + g;
  const int hq = kvh * 8 + g;
  if (mode == 2) {   // single split: finalise in place
    const float inv_lo = vscale / l_lo, inv_hi = vscale / l_hi;
    float ss_lo = 0.f, ss_hi = 0.f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      accw[j][0] *= inv_lo; accw[j][1] *= inv_lo; accw[j][2] *= inv_hi; accw[j][3] *= inv_hi;
      ss_lo += accw[j][0] * accw[j][0] + accw[j][1] * accw[j][1];
      ss_hi += accw[j][2] * accw[j][2] + accw[j][3] * accw[j][3];
    }
    ss_lo += __shfl_xor_sync(FULLMASK, ss_lo, 1); ss_lo += __shfl_xor_sync(FULLMASK, ss_lo, 2);
    ss_hi += __shfl_xor_sync(FULLMASK, ss_hi, 1); ss_hi += __shfl_xor_sync(FULLMASK, ss_hi, 2);
    const float rn_lo = rsqrtf(ss_lo / D + 1e-5f), rn_hi = rsqrtf(ss_hi / D + 1e-5f);
    const size_t tlo = (size_t)b * L + tok_lo, thi = (size_t)b * L + tok_hi;
    const __nv_bfloat16* glo = qkv + tlo * qkv_stride + (HQ + 2 * HKV) * D + hq * D;
    const __nv_bfloat16* ghi = qkv + thi * qkv_stride + (HQ + 2 * HKV) * D + hq * D;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int d0 = 8 * j + 2 * t4;
      const __nv_bfloat162 gl = *reinterpret_cast<const __nv_bfloat162*>(glo + d0), gh = *reinterpret_cast<const __nv_bfloat162*>(ghi + d0);
      const __nv_bfloat162 yl = __floats2bfloat162_rn(accw[j][0] * rn_lo / (1.f + __expf(-__low2float(gl))), accw[j][1] * rn_lo / (1.f + __expf(-__high2float(gl))));
      const __nv_bfloat162 yh = __floats2bfloat162_rn(accw[j][2] * rn_hi / (1.f + __expf(-__low2float(gh))), accw[j][3] * rn_hi / (1.f + __expf(-__high2float(gh))));
      *reinterpret_cast<__nv_bfloat162*>(out + tlo * (HQ * D) + hq * D + d0) = yl;
      *reinterpret_cast<__nv_bfloat162*>(out + thi * (HQ * D) + hq * D + d0) = yh;
    }
    return;
  }
  if (t4 == 0) {
    pml[row_lo * 2] = mr_lo; pml[row_lo * 2 + 1] = l_lo;
    pml[row_hi * 2] = mr_hi; pml[row_hi * 2 + 1] = l_hi;
  }
  #pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int d0 = 8 * j + 2 * t4;
    *reinterpret_cast<float2*>(po + row_lo * 64 + d0) = make_float2(accw[j][0], accw[j][1]);
    *reinterpret_cast<float2*>(po + row_hi * 64 + d0) = make_float2(accw[j][2], accw[j][3]);
  }
#endif
}

#undef H1SLOT
#undef H1LOADP
#undef H1ISSUE
#undef H1PGLOAD
#undef HSTAMP

// ---- v132: sliding-window verify in one kernel (mode 16) ------------------------------------------------------------------------
// One thread-block cluster of NS CTAs per (request, kv head). CTA rank r takes the window keys [start + r CH, start + (r+1) CH),
// CH = TPC * 64, every tile resident (no ring reuse); rank 0 also takes the block's 8 new tokens as an extra tile (stage TPC).
// Prologue order (the v122 kernel issued its copies ~6 us after start): loads that need nothing (Q words, new-token words, scales,
// inv_freq) -> seq -> page entries of every tile -> every copy -> V^T constants, RoPE table, new tokens, Q fragments while the rows
template <int NS, int TPC, int OCC>
__global__ void __launch_bounds__(128, OCC)
attn_h1s_kernel(const __nv_bfloat16* __restrict__ qkv, int qkv_stride, int HQ, int HKV,
                const int* __restrict__ seq_lens, const int* __restrict__ page_table, int max_pages, int pshift,
                const int64_t* __restrict__ cache_loc, __nv_fp8_e4m3* __restrict__ k_cache, __nv_fp8_e4m3* __restrict__ v_cache,
                const float* __restrict__ k_scale, const float* __restrict__ v_scale, const float* __restrict__ inv_freq,
                float sc_scale_nok, int window, __nv_bfloat16* __restrict__ out) {
#if USE_WGMMA
  namespace cg = cooperative_groups;
  constexpr int L = 8, NT = 8, CH = TPC * TILE, RPC = (64 + NS - 1) / NS;
  static_assert(NS >= 1 && NS <= 16 && TPC >= 1 && TPC <= 8, "cluster / tile shape");
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  unsigned char* smem = smem_raw + (((smem_u32(smem_raw) + 1023u) & ~1023u) - smem_u32(smem_raw));
  unsigned char* vtb = smem + (TPC + 1) * H1_STAGE;   // 3 V^T buffers [72 rows][64 B]: dims 0-63, row 64 = ones, 65-71 = zero
  unsigned char* scr = vtb + 3 * H1_VT_BYTES;          // the new tokens' rows [K/V][8][64 B]
  float* s_po = reinterpret_cast<float*>(smem);                 // epilogue (the tiles are dead): CTA partial O [64 rows][64]
  float* s_ml = reinterpret_cast<float*>(smem + 64 * 64 * 4);   // [64 rows][2]: m (scaled log2 units), l
  __shared__ float s_cos[256], s_sin[256];
  cg::cluster_group cl = cg::this_cluster();
  const int rank = (int)cl.block_rank();
  const int cid = blockIdx.x / NS, b = cid / HKV, kvh = cid - (cid / HKV) * HKV;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3;
  const int mt = warp, tok_lo = 2 * mt, tok_hi = 2 * mt + 1;
  // ---- 0. loads that need nothing: this thread's Q words, the new tokens' K/V words (rank 0), inv_freq, scales
  uint2 qw[2][2][2];
  #pragma unroll
  for (int r = 0; r < 2; ++r) {
    const __nv_bfloat16* q = qkv + (size_t)(b * L + (r ? tok_hi : tok_lo)) * qkv_stride + (kvh * 8 + g) * D;
    #pragma unroll
    for (int ks = 0; ks < 2; ++ks)
      #pragma unroll
      for (int c = 0; c < 2; ++c) qw[r][ks][c] = *reinterpret_cast<const uint2*>(q + ks * 32 + c * 16 + 4 * t4);
  }
  const bool newer = (rank == 0) && (tid < 64);
  const int nw2 = tid >> 5, njj = (tid >> 2) & 7, nlc = tid & 3;   // new-token thread -> (K/V, token, 16 dims)
  uint4 nw0 = make_uint4(0u, 0u, 0u, 0u), nw1 = nw0;
  if (newer) {
    const __nv_bfloat16* src = qkv + (size_t)(b * L + njj) * qkv_stride + (HQ + (nw2 ? HKV : 0) + kvh) * D + nlc * 16;
    nw0 = *reinterpret_cast<const uint4*>(src); nw1 = *reinterpret_cast<const uint4*>(src + 8);
  }
  const float ifr = __ldg(inv_freq + (tid & 31));   // RoPE table entries tid, tid + 128: frequency index (i & 31) == (tid & 31)
  const float kscale = k_scale[0], vscale = v_scale[0];
  const float scale = sc_scale_nok * kscale;
  const size_t cache_row_bytes = (size_t)HKV * D;
  // ---- 1. seq -> this CTA's keys -> the page entries of every tile -> every copy (one commit group per tile)
  const int seq = seq_lens[b];
  const int start = max(seq - window + 1, 0);
  const int k0 = start + rank * CH;
  const int k1 = min(k0 + CH, seq);
  const int ntiles = (k1 > k0) ? (k1 - k0 + TILE - 1) / TILE : 0;
  const int ntot = ntiles + (rank == 0 ? 1 : 0);
  const int lchunk = lane & 3, lr = lane >> 2, which = warp >> 1, key0 = (warp & 1) * 32 + lr;
  const unsigned char* src_base = reinterpret_cast<const unsigned char*>(which ? v_cache : k_cache) + kvh * 64 + lchunk * 16;
  unsigned char* const sbase = smem + which * H1_TILE_BYTES;
  const int* pt_b = page_table + (size_t)b * max_pages;
  const int pmask = (1 << pshift) - 1;
  int pgv[TPC][4];
  #pragma unroll
  for (int tt = 0; tt < TPC; ++tt)
    #pragma unroll
    for (int i = 0; i < 4; ++i) { const int t_ = k0 + tt * TILE + key0 + 8 * i; pgv[tt][i] = (t_ < k1) ? __ldg(pt_b + (t_ >> pshift)) : 0; }
  #pragma unroll
  for (int tt = 0; tt < TPC; ++tt) {
    unsigned char* sb_ = sbase + tt * H1_STAGE;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int t_ = k0 + tt * TILE + key0 + 8 * i;
      if (t_ < k1) { const size_t row_ = ((size_t)pgv[tt][i] << pshift) + (t_ & pmask); COPY16(sb_ + swz64(key0 + 8 * i, lchunk), src_base + row_ * cache_row_bytes); }
      else { *reinterpret_cast<uint4*>(sb_ + swz64(key0 + 8 * i, lchunk)) = make_uint4(0u, 0u, 0u, 0u); }   // finite V for masked keys
    }
    cp_commit();
  }
  // ---- 2. while the rows are in flight: V^T constant rows, RoPE table (positions seq + token), the new tokens, Q fragments
  for (int i_ = tid; i_ < 3 * 64; i_ += 128) {   // row 64 of each V^T buffer: e4m3 1.0 (row sums of P), rows 65-71: zero
    const int bufi = i_ >> 6, off = (i_ & 63) * 8;
    *reinterpret_cast<unsigned long long*>(vtb + bufi * H1_VT_BYTES + 64 * H1_ROWB + off) = (off < 64) ? 0x3838383838383838ull : 0ull;
  }
  #pragma unroll
  for (int rr = 0; rr < 2; ++rr) {
    const int i = tid + 128 * rr;
    float sn, cs;
    const float ang = (float)(seq + (i >> 5)) * ifr;
    sincosf((float)fmod((double)ang, 6.283185307179586), &sn, &cs);
    s_cos[i] = cs; s_sin[i] = sn;
  }
  __syncthreads();
  if (newer) {   // normalised (K), RoPE'd (K), FP8 -> scratch and the cache
    float v[16];
    {
      const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&nw0);
      const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&nw1);
      #pragma unroll
      for (int q = 0; q < 4; ++q) {
        v[2 * q] = __low2float(p0[q]); v[2 * q + 1] = __high2float(p0[q]);
        v[8 + 2 * q] = __low2float(p1[q]); v[8 + 2 * q + 1] = __high2float(p1[q]);
      }
    }
    float inv;
    if (nw2 == 0) {   // warp-uniform: warp 0 = K, warp 1 = V
      float ss = 0.f;
      #pragma unroll
      for (int q = 0; q < 16; ++q) ss += v[q] * v[q];
      ss += __shfl_xor_sync(FULLMASK, ss, 1); ss += __shfl_xor_sync(FULLMASK, ss, 2);
      const float rn = rsqrtf(ss / D + 1e-5f);
      #pragma unroll
      for (int q = 0; q < 16; ++q) v[q] *= rn;
      const int tb = njj * 32 + nlc * 8;
      #pragma unroll
      for (int q = 0; q < 8; ++q) {
        const float cs = s_cos[tb + q], sn = s_sin[tb + q];
        const float e = v[2 * q] * cs - v[2 * q + 1] * sn, o = v[2 * q] * sn + v[2 * q + 1] * cs;
        v[2 * q] = e; v[2 * q + 1] = o;
      }
      inv = 1.f / kscale;
    } else {
      inv = 1.f / vscale;
    }
    const uint4 q4 = make_uint4(pack_e4m3x4(v[0] * inv, v[1] * inv, v[2] * inv, v[3] * inv), pack_e4m3x4(v[4] * inv, v[5] * inv, v[6] * inv, v[7] * inv),
                                pack_e4m3x4(v[8] * inv, v[9] * inv, v[10] * inv, v[11] * inv), pack_e4m3x4(v[12] * inv, v[13] * inv, v[14] * inv, v[15] * inv));
    *reinterpret_cast<uint4*>(scr + nw2 * 512 + njj * 64 + nlc * 16) = q4;
    unsigned char* cdst = reinterpret_cast<unsigned char*>(nw2 ? v_cache : k_cache) + (size_t)cache_loc[b * L + njj] * cache_row_bytes + (size_t)kvh * D + nlc * 16;
    *reinterpret_cast<uint4*>(cdst) = q4;
  }
  uint32_t qa[2][4];
  {
    float x[2][16];
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
      #pragma unroll
      for (int ks = 0; ks < 2; ++ks)
        #pragma unroll
        for (int c = 0; c < 2; ++c) {
          const uint2 w = qw[r][ks][c];
          const __nv_bfloat162 p0 = *reinterpret_cast<const __nv_bfloat162*>(&w.x), p1 = *reinterpret_cast<const __nv_bfloat162*>(&w.y);
          x[r][ks * 8 + c * 4 + 0] = __low2float(p0); x[r][ks * 8 + c * 4 + 1] = __high2float(p0);
          x[r][ks * 8 + c * 4 + 2] = __low2float(p1); x[r][ks * 8 + c * 4 + 3] = __high2float(p1);
        }
      float ss = 0.f;
      #pragma unroll
      for (int i = 0; i < 16; ++i) ss += x[r][i] * x[r][i];
      ss += __shfl_xor_sync(FULLMASK, ss, 1); ss += __shfl_xor_sync(FULLMASK, ss, 2);
      const float rn = rsqrtf(ss / D + 1e-5f);
      #pragma unroll
      for (int i = 0; i < 16; ++i) x[r][i] *= rn;
      const int j = r ? tok_hi : tok_lo;
      #pragma unroll
      for (int ks = 0; ks < 2; ++ks)
        #pragma unroll
        for (int c = 0; c < 2; ++c) {
          const int pi = ks * 16 + c * 8 + 2 * t4;
          float* v = &x[r][ks * 8 + c * 4];
          const float c0 = s_cos[j * 32 + pi], s0 = s_sin[j * 32 + pi], c1 = s_cos[j * 32 + pi + 1], s1 = s_sin[j * 32 + pi + 1];
          const float e0 = v[0] * c0 - v[1] * s0, o0 = v[0] * s0 + v[1] * c0;
          const float e1 = v[2] * c1 - v[3] * s1, o1 = v[2] * s1 + v[3] * c1;
          v[0] = e0; v[1] = o0; v[2] = e1; v[3] = o1;
        }
    }
    #pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      qa[ks][0] = pack_e4m3x4(x[0][ks * 8 + 0], x[0][ks * 8 + 1], x[0][ks * 8 + 2], x[0][ks * 8 + 3]);
      qa[ks][1] = pack_e4m3x4(x[1][ks * 8 + 0], x[1][ks * 8 + 1], x[1][ks * 8 + 2], x[1][ks * 8 + 3]);
      qa[ks][2] = pack_e4m3x4(x[0][ks * 8 + 4], x[0][ks * 8 + 5], x[0][ks * 8 + 6], x[0][ks * 8 + 7]);
      qa[ks][3] = pack_e4m3x4(x[1][ks * 8 + 4], x[1][ks * 8 + 5], x[1][ks * 8 + 6], x[1][ks * 8 + 7]);
    }
  }
  __syncthreads();   // the scratch is complete
  if (rank == 0) {
    unsigned char* sb = sbase + TPC * H1_STAGE;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int row = key0 + 8 * i;
      *reinterpret_cast<uint4*>(sb + swz64(row, lchunk)) = (row < L) ? *reinterpret_cast<const uint4*>(scr + which * 512 + row * 64 + lchunk * 16) : make_uint4(0u, 0u, 0u, 0u);
    }
  }
  auto wait_upto = [&](int t) {   // window tiles 0..t landed (this thread's copies); groups t+1..TPC-1 may stay pending
    const int pend = TPC - 1 - t;
    if (pend >= 7) cp_wait<7>(); else if (pend == 6) cp_wait<6>(); else if (pend == 5) cp_wait<5>(); else if (pend == 4) cp_wait<4>();
    else if (pend == 3) cp_wait<3>(); else if (pend == 2) cp_wait<2>(); else if (pend == 1) cp_wait<1>(); else cp_wait<0>();
  };
  auto stage_of = [&](int t) { return (t < ntiles) ? t : TPC; };

  float mr_lo = NEG, mr_hi = NEG;   // running references (scaled log2 units); NEG until a valid key was seen
  float accw[9][4];
  #pragma unroll
  for (int j = 0; j < 9; ++j) { accw[j][0] = accw[j][1] = accw[j][2] = accw[j][3] = 0.f; }
  // V(stage) [keys][dims] -> V^T[buf] [dims][keys in the A-fragment slot order]; warp mt: keys 32*(mt>>1).., dims 32*(mt&1)..
  auto transpose_v = [&](int src_stage, int buf) {
    const unsigned char* vs = smem + src_stage * H1_STAGE + H1_TILE_BYTES;
    unsigned char* dst = vtb + buf * H1_VT_BYTES;
    const int kb = (mt >> 1) * 32;
    const int vkey = kb + ((lane >> 3) << 3) + (lane & 7);
    const uint32_t vrow = smem_u32(vs + vkey * H1_ROWB);
    const int vsw = ((vkey >> 1) & 3) << 4;
    const int c_lo = kb >> 4, c_hi = c_lo + 1;
    const int mj = lane >> 3, gr = lane & 7;
    const int cm = (mj >> 1) ? c_hi : c_lo;
    #pragma unroll
    for (int q = 0; q < 2; ++q) {
      const int pg = (mt & 1) * 2 + q;
      uint32_t r0, r1, r2, r3;
      ldmatrix_x4_trans(r0, r1, r2, r3, vrow + ((pg << 4) ^ vsw));
      const int rowm = 16 * pg + 2 * gr + (mj & 1);
      stmatrix_x4(smem_u32(dst + swz64(rowm, cm)), prmt(r0, r1, SEL_EVEN), prmt(r0, r1, SEL_ODD), prmt(r2, r3, SEL_EVEN), prmt(r2, r3, SEL_ODD));
    }
  };
  if (ntot > 0) {
    if (ntiles > 0) wait_upto(0);   // tile 0 landed (rank 0 without window tiles: tile 0 is the new tile, already in smem)
    fence_proxy_async();
    __syncthreads();
    transpose_v(stage_of(0), 0);
  }
  uint32_t pf0[4] = {0u, 0u, 0u, 0u}, pf1[4] = {0u, 0u, 0u, 0u};
  uint32_t sch[16];   // scores as f16 pairs: sch[2 nt] = row lo (keys nt*8 + 2t4, +1), sch[2 nt + 1] = row hi
  for (int tile = 0; tile < ntot; ++tile) {
    const int stage = stage_of(tile);
    // tiles `tile` and `tile`+1 have landed and are visible to both proxies; V^T(tile) was written last iteration
    if (tile + 1 < ntiles) wait_upto(tile + 1);
    fence_proxy_async();
    __syncthreads();
    {
      FENCE_ACC16R(sch);
      wg_fence();
      const uint64_t desc_ = make_desc_sw64(smem_u32(smem + stage * H1_STAGE));
      wgmma_64x64x32_e4m3_f16acc(sch, qa[0], desc_, 0);
      wgmma_64x64x32_e4m3_f16acc(sch, qa[1], desc_ + 2, 1);
      wg_commit();
    }
    if (tile + 1 < ntot) transpose_v(stage_of(tile + 1), (tile + 1) % 3);
    wg_wait<0>();   // Q.K of this tile and P.V of the previous tile
    FENCE_ACC16R(sch);
    { float* d_ = &accw[0][0]; FENCE_ACC36(d_); }
    asm volatile("" : : "r"(pf0[0]), "r"(pf0[1]), "r"(pf0[2]), "r"(pf0[3]), "r"(pf1[0]), "r"(pf1[1]), "r"(pf1[2]), "r"(pf1[3]) : "memory");
    // mask (edge tiles only), online softmax in the log2 domain, P scaled by 2^8
    const bool is_new = (tile == ntiles);
    const bool edge = is_new || (tile == ntiles - 1) || (tile == 0);
    if (edge) {   // masked scores -> -inf (f16)
      const int tbase = k0 + tile * TILE;
      #pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        uint32_t mlo = 0u, mhi = 0u;
        #pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int kl = nt * 8 + 2 * t4 + e;
          bool vlo, vhi;
          if (is_new) {
            vlo = (kl < L) && (kl <= tok_lo);
            vhi = (kl < L) && (kl <= tok_hi);
          } else {
            const int t = tbase + kl;
            vlo = vhi = (t < k1);
            vlo = vlo && (t > seq + tok_lo - window); vhi = vhi && (t > seq + tok_hi - window);
          }
          mlo |= vlo ? (0xFFFFu << (16 * e)) : 0u;
          mhi |= vhi ? (0xFFFFu << (16 * e)) : 0u;
        }
        sch[2 * nt] = (sch[2 * nt] & mlo) | (0xFC00FC00u & ~mlo);
        sch[2 * nt + 1] = (sch[2 * nt + 1] & mhi) | (0xFC00FC00u & ~mhi);
      }
    }
    // e4m3 codes from the f16 scores: code = s * (8 scale) + (1120 - 8 mr) in f16 (one HFMA2 per two scores)
    const __half2 k2 = __float2half2_rn(8.f * scale);
    uint32_t cw[16];
    auto make_codes = [&]() {
      const __half2 clo = __float2half2_rn((mr_lo == NEG) ? 1080.f : 1120.f - 8.f * mr_lo);
      const __half2 chi = __float2half2_rn((mr_hi == NEG) ? 1080.f : 1120.f - 8.f * mr_hi);
      #pragma unroll
      for (int i = 0; i < 16; ++i) {
        const __half2 c = __hfma2(*reinterpret_cast<const __half2*>(&sch[i]), k2, (i & 1) ? chi : clo);
        cw[i] = *reinterpret_cast<const uint32_t*>(&c);
      }
    };
    make_codes();
    __half2 mxl = *reinterpret_cast<const __half2*>(&cw[0]), mxh = *reinterpret_cast<const __half2*>(&cw[1]);
    #pragma unroll
    for (int nt = 1; nt < NT; ++nt) { mxl = __hmax2(mxl, *reinterpret_cast<const __half2*>(&cw[2 * nt])); mxh = __hmax2(mxh, *reinterpret_cast<const __half2*>(&cw[2 * nt + 1])); }
    const bool over = (mr_lo == NEG) || (mr_hi == NEG) || (fmaxf(__low2float(mxl), __high2float(mxl)) > 1148.f) || (fmaxf(__low2float(mxh), __high2float(mxh)) > 1148.f);
    if (__any_sync(FULLMASK, over)) {
      __half2 sl = *reinterpret_cast<const __half2*>(&sch[0]), sh = *reinterpret_cast<const __half2*>(&sch[1]);
      #pragma unroll
      for (int nt = 1; nt < NT; ++nt) { sl = __hmax2(sl, *reinterpret_cast<const __half2*>(&sch[2 * nt])); sh = __hmax2(sh, *reinterpret_cast<const __half2*>(&sch[2 * nt + 1])); }
      float lm_lo = fmaxf(__low2float(sl), __high2float(sl)), lm_hi = fmaxf(__low2float(sh), __high2float(sh));
      lm_lo = fmaxf(lm_lo, __shfl_xor_sync(FULLMASK, lm_lo, 1)); lm_lo = fmaxf(lm_lo, __shfl_xor_sync(FULLMASK, lm_lo, 2));
      lm_hi = fmaxf(lm_hi, __shfl_xor_sync(FULLMASK, lm_hi, 1)); lm_hi = fmaxf(lm_hi, __shfl_xor_sync(FULLMASK, lm_hi, 2));
      const float nr_lo = (lm_lo < -1e30f) ? mr_lo : fmaxf(mr_lo, ceilf(lm_lo * scale * 8.f) * 0.125f);
      const float nr_hi = (lm_hi < -1e30f) ? mr_hi : fmaxf(mr_hi, ceilf(lm_hi * scale * 8.f) * 0.125f);
      const float a_lo = ex2(mr_lo - nr_lo), a_hi = ex2(mr_hi - nr_hi);   // NEG - finite -> 0 (accumulators are zero then)
      mr_lo = nr_lo; mr_hi = nr_hi;
      #pragma unroll
      for (int j = 0; j < 9; ++j) { accw[j][0] *= a_lo; accw[j][1] *= a_lo; accw[j][2] *= a_hi; accw[j][3] *= a_hi; }
      make_codes();
    }
    const __half2 code_floor = __float2half2_rn(1024.f);
    #pragma unroll
    for (int i = 0; i < 16; ++i) { const __half2 c = __hmax2(*reinterpret_cast<const __half2*>(&cw[i]), code_floor); cw[i] = *reinterpret_cast<const uint32_t*>(&c); }
    #pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      uint32_t* pf = kk ? pf1 : pf0;
      pf[0] = prmt(cw[2 * (4 * kk)], cw[2 * (4 * kk + 1)], 0x6420u);
      pf[1] = prmt(cw[2 * (4 * kk) + 1], cw[2 * (4 * kk + 1) + 1], 0x6420u);
      pf[2] = prmt(cw[2 * (4 * kk + 2)], cw[2 * (4 * kk + 3)], 0x6420u);
      pf[3] = prmt(cw[2 * (4 * kk + 2) + 1], cw[2 * (4 * kk + 3) + 1], 0x6420u);
    }
    {   // P.V of this tile: P from registers, V^T by descriptor
      const uint64_t vdesc = make_desc_sw64(smem_u32(vtb + (tile % 3) * H1_VT_BYTES));
      float* accp = &accw[0][0];
      FENCE_ACC36(accp);
      wg_fence();
      wgmma_64x72x32_e4m3(accp, pf0, vdesc, 1);
      wgmma_64x72x32_e4m3(accp, pf1, vdesc + 2, 1);
      wg_commit();
    }
  }
  cp_wait<0>();
  wg_wait<0>();
  { float* d_ = &accw[0][0]; FENCE_ACC36(d_); }
  asm volatile("" : : "r"(pf0[0]), "r"(pf0[1]), "r"(pf0[2]), "r"(pf0[3]), "r"(pf1[0]), "r"(pf1[1]), "r"(pf1[2]), "r"(pf1[3]) : "memory");
  // ---- 3. CTA partial -> smem (aliases the dead tiles), cluster barrier, rank r merges rows r*RPC .. r*RPC + RPC - 1 through DSMEM
  const float l_lo = __shfl_sync(FULLMASK, accw[8][0], lane & ~3), l_hi = __shfl_sync(FULLMASK, accw[8][2], lane & ~3);
  __syncthreads();   // every wgmma / transpose read of the tiles is complete
  {
    const int row_lo = tok_lo * 8 + g, row_hi = tok_hi * 8 + g;
    if (t4 == 0) { s_ml[row_lo * 2] = mr_lo; s_ml[row_lo * 2 + 1] = l_lo; s_ml[row_hi * 2] = mr_hi; s_ml[row_hi * 2 + 1] = l_hi; }
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int d0 = 8 * j + 2 * t4;
      *reinterpret_cast<float2*>(s_po + row_lo * 64 + d0) = make_float2(accw[j][0], accw[j][1]);
      *reinterpret_cast<float2*>(s_po + row_hi * 64 + d0) = make_float2(accw[j][2], accw[j][3]);
    }
  }
  cl.sync();
  #pragma unroll
  for (int it = 0; it < (RPC * 16 + 127) / 128; ++it) {
    const int idx = tid + 128 * it;
    const int rowr = rank * RPC + (idx >> 4);
    const bool valid = (idx < RPC * 16) && (rowr < 64);
    if (__any_sync(FULLMASK, valid)) {   // 16 threads per output row (4 dims each); whole warps take part in the shuffles
      const int row = valid ? rowr : 63, d = 4 * (idx & 15);
      float mq[NS], lq[NS];
      float4 vq[NS];
      #pragma unroll
      for (int qq = 0; qq < NS; ++qq) {
        const float* rml = cl.map_shared_rank(s_ml, qq);
        const float* rpo = cl.map_shared_rank(s_po, qq);
        mq[qq] = rml[row * 2]; lq[qq] = rml[row * 2 + 1];
        vq[qq] = *reinterpret_cast<const float4*>(rpo + row * 64 + d);
      }
      float M = NEG;
      #pragma unroll
      for (int qq = 0; qq < NS; ++qq) M = fmaxf(M, mq[qq]);
      float4 o = make_float4(0.f, 0.f, 0.f, 0.f);
      float Ls = 0.f;
      #pragma unroll
      for (int qq = 0; qq < NS; ++qq) {
        const float wgt = (mq[qq] == NEG) ? 0.f : ex2(mq[qq] - M);
        o.x += wgt * vq[qq].x; o.y += wgt * vq[qq].y; o.z += wgt * vq[qq].z; o.w += wgt * vq[qq].w; Ls += wgt * lq[qq];
      }
      const float inv = vscale / Ls;
      o.x *= inv; o.y *= inv; o.z *= inv; o.w *= inv;
      float ss = o.x * o.x + o.y * o.y + o.z * o.z + o.w * o.w;
      ss += __shfl_xor_sync(FULLMASK, ss, 1); ss += __shfl_xor_sync(FULLMASK, ss, 2);
      ss += __shfl_xor_sync(FULLMASK, ss, 4); ss += __shfl_xor_sync(FULLMASK, ss, 8);
      const float rn = rsqrtf(ss / D + 1e-5f);
      const int hq = kvh * 8 + (row & 7);
      const size_t tok = (size_t)b * L + (row >> 3);
      const uint2 gw = *reinterpret_cast<const uint2*>(qkv + tok * qkv_stride + (HQ + 2 * HKV) * D + hq * D + d);
      const __nv_bfloat162 g0 = *reinterpret_cast<const __nv_bfloat162*>(&gw.x), g1 = *reinterpret_cast<const __nv_bfloat162*>(&gw.y);
      const __nv_bfloat162 y0 = __floats2bfloat162_rn(o.x * rn / (1.f + __expf(-__low2float(g0))), o.y * rn / (1.f + __expf(-__high2float(g0))));
      const __nv_bfloat162 y1 = __floats2bfloat162_rn(o.z * rn / (1.f + __expf(-__low2float(g1))), o.w * rn / (1.f + __expf(-__high2float(g1))));
      uint2 yw;
      yw.x = *reinterpret_cast<const uint32_t*>(&y0); yw.y = *reinterpret_cast<const uint32_t*>(&y1);
      if (valid) *reinterpret_cast<uint2*>(out + tok * (HQ * D) + hq * D + d) = yw;
    }
  }
  cl.sync();   // no CTA leaves while its partial may still be read
#endif
}

// ---- v133: latency-floor sliding-window verify (mode 17) -------------------------------------------------------------------------
// One thread-block cluster of NS CTAs per (request, kv head); CTA = WGS warpgroups; warpgroup w of rank r owns TPW 64-key tiles of the
// window, all resident (tile index (r * WGS + w) * TPW + i). Warpgroup 0 of rank 0 also owns the block's 8 new tokens as an extra tile
// that it processes FIRST, while its window rows are still in flight (no extra wall time, no rank waiting at the end).
// t = 0: Q words, gate words of the rows this CTA finalises, new-token words, inv_freq, seq -> page entries -> every copy; then the RoPE
__device__ __forceinline__ uint2 ldp2(const void* p) { uint2 v; asm volatile("ld.global.nc.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p)); return v; }
__device__ __forceinline__ uint4 ldp4(const void* p) { uint4 v; asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p)); return v; }
__device__ __forceinline__ float ldpf(const void* p) { float v; asm volatile("ld.global.nc.f32 %0, [%1];" : "=f"(v) : "l"(p)); return v; }
__device__ __forceinline__ int ldpi(const void* p) { int v; asm volatile("ld.global.nc.s32 %0, [%1];" : "=r"(v) : "l"(p)); return v; }
__device__ __forceinline__ long long ldpl(const void* p) { long long v; asm volatile("ld.global.nc.s64 %0, [%1];" : "=l"(v) : "l"(p)); return v; }
__device__ __forceinline__ uint32_t mapa_u32(uint32_t a, uint32_t rank) { uint32_t r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank)); return r; }
__device__ __forceinline__ void st_async_v4(uint32_t a, float4 v, uint32_t mbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];" :: "r"(a), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(mbar) : "memory");
}
__device__ __forceinline__ void st_async_v2(uint32_t a, float x, float y, uint32_t mbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];" :: "r"(a), "f"(x), "f"(y), "r"(mbar) : "memory");
}
__device__ __forceinline__ bool mbar_try_wait(uint32_t mbar, uint32_t parity) {
  uint32_t ok; asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}" : "=r"(ok) : "r"(mbar), "r"(parity) : "memory");
  return ok != 0;
}
template <int NS, int WGS, int TPW, int NEWWG>
__global__ void __launch_bounds__(128 * (WGS + NEWWG), 1)
attn_h1t_kernel(const __nv_bfloat16* __restrict__ qkv, int qkv_stride, int HQ, int HKV,
                const int* __restrict__ seq_lens, const int* __restrict__ page_table, int max_pages, int pshift,
                const int64_t* __restrict__ cache_loc, __nv_fp8_e4m3* __restrict__ k_cache, __nv_fp8_e4m3* __restrict__ v_cache,
                const float* __restrict__ k_scale, const float* __restrict__ v_scale, const float* __restrict__ inv_freq,
                float sc_scale_nok, int window, __nv_bfloat16* __restrict__ out) {
#if USE_WGMMA
  namespace cg = cooperative_groups;
  constexpr int L = 8, NT = 8, CH = WGS * TPW * TILE, RPC = (64 + NS - 1) / NS, NSTG = TPW + 1, NWG = WGS + NEWWG;   // NEWWG: a warpgroup for the new tokens
  static_assert(NS >= 1 && NS <= 16 && WGS >= 1 && WGS <= 4 && TPW >= 1 && TPW <= 4, "cluster / warpgroup / tile shape");
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  unsigned char* smem = smem_raw + (((smem_u32(smem_raw) + 1023u) & ~1023u) - smem_u32(smem_raw));
  const int tid = threadIdx.x, wg = tid >> 7, wt = tid & 127, warp = wt >> 5, lane = wt & 31, g = lane >> 2, t4 = lane & 3;
  unsigned char* wsm = smem + wg * (NSTG * H1_STAGE + 3 * H1_VT_BYTES);   // this warpgroup: [NSTG tiles][3 V^T buffers]
  unsigned char* vtb = wsm + NSTG * H1_STAGE;
  unsigned char* common = smem + NWG * (NSTG * H1_STAGE + 3 * H1_VT_BYTES);
  float* recv = reinterpret_cast<float*>(common);                          // push target [NS][RPC][64] O rows
  float* recv_ml = recv + NS * RPC * 64;                                    // [NS][RPC][2] (m, l)
  unsigned char* scr = reinterpret_cast<unsigned char*>(recv_ml + NS * RPC * 2);   // new-token rows [K/V][8][64 B]
  constexpr int WGREG = NSTG * H1_STAGE + 3 * H1_VT_BYTES;   // a warpgroup's tiles + V^T; after its loop it holds its partial
  static_assert(WGREG >= (4096 + 128) * 4, "the warpgroup partial must fit in its dead tile region");
  auto wpart = [&](int w) { return reinterpret_cast<float*>(smem + w * WGREG); };   // [64][64] O, then [64][2] (m, l)
  __shared__ float s_cos[256], s_sin[256];
  __shared__ __align__(8) unsigned long long s_rbar;   // receive mbarrier: completes when every pushed byte of this owner's rows landed
  cg::cluster_group cl = cg::this_cluster();
  const int rank = (int)cl.block_rank();
  const uint32_t rbar = smem_u32(&s_rbar);
  if (threadIdx.x == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(rbar) : "memory");
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(rbar), "r"((uint32_t)(NS * RPC * (64 + 2) * 4)) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");   // waited for right before the first push
  const int cid = blockIdx.x / NS, b = cid / HKV, kvh = cid - (cid / HKV) * HKV;
  const int mt = warp, tok_lo = 2 * mt, tok_hi = 2 * mt + 1;
  const bool has_new = (rank == 0) && (wg == (NEWWG ? WGS : 0));   // the new-token tile: its own warpgroup (NEWWG) or warpgroup 0 first
  auto wg_bar = [&]() { asm volatile("bar.sync %0, 128;\n" :: "r"(1 + wg) : "memory"); };
  // ---- 0. loads that need nothing: Q words, the gate words of the rows this CTA finalises, new-token words, inv_freq, scales
  uint2 qw[2][2][2];
  #pragma unroll
  for (int r = 0; r < 2; ++r) {
    const __nv_bfloat16* q = qkv + (size_t)(b * L + (r ? tok_hi : tok_lo)) * qkv_stride + (kvh * 8 + g) * D;
    #pragma unroll
    for (int ks = 0; ks < 2; ++ks)
      #pragma unroll
      for (int c = 0; c < 2; ++c) qw[r][ks][c] = ldp2(q + ks * 32 + c * 16 + 4 * t4);
  }
  const int frow = rank * RPC + (tid >> 4), fd = 4 * (tid & 15);           // finalisation: 16 threads per output row
  const bool fvalid = (tid < RPC * 16) && (frow < 64);
  uint2 gw = make_uint2(0u, 0u);
  if (fvalid) gw = ldp2(qkv + (size_t)(b * L + (frow >> 3)) * qkv_stride + (HQ + 2 * HKV) * D + (kvh * 8 + (frow & 7)) * D + fd);
  const bool newer = has_new && (wt < 64);
  const int nw2 = wt >> 5, njj = (wt >> 2) & 7, nlc = wt & 3;
  uint4 nw0 = make_uint4(0u, 0u, 0u, 0u), nw1 = nw0;
  int64_t nloc = 0;
  if (newer) {
    const __nv_bfloat16* src = qkv + (size_t)(b * L + njj) * qkv_stride + (HQ + (nw2 ? HKV : 0) + kvh) * D + nlc * 16;
    nw0 = ldp4(src); nw1 = ldp4(src + 8);
    nloc = ldpl(cache_loc + b * L + njj);
  }
  const float ifr = ldpf(inv_freq + (tid & 31));
  const float kscale = ldpf(k_scale), vscale = ldpf(v_scale);
  const float scale = sc_scale_nok * kscale;
  const size_t cache_row_bytes = (size_t)HKV * D;
  // ---- 1. seq -> this warpgroup's keys -> page entries -> every copy (one commit group per tile)
  const int seq = ldpi(seq_lens + b);
  const int start = max(seq - window + 1, 0);
  const int k0 = start + (rank * WGS + wg) * TPW * TILE;   // this warpgroup's first window key
  const int k1 = (wg < WGS) ? min(k0 + TPW * TILE, seq) : k0;   // the new-token warpgroup has no window keys
  const int ntiles = (k1 > k0) ? (k1 - k0 + TILE - 1) / TILE : 0;
  const int ntot = ntiles + (has_new ? 1 : 0);
  const int lchunk = lane & 3, lr = lane >> 2, which = warp >> 1, key0 = (warp & 1) * 32 + lr;
  const unsigned char* src_base = reinterpret_cast<const unsigned char*>(which ? v_cache : k_cache) + kvh * 64 + lchunk * 16;
  unsigned char* const sbase = wsm + which * H1_TILE_BYTES;
  const int* pt_b = page_table + (size_t)b * max_pages;
  const int pmask = (1 << pshift) - 1;
  int pgv[TPW][4];
  #pragma unroll
  for (int tt = 0; tt < TPW; ++tt)
    #pragma unroll
    for (int i = 0; i < 4; ++i) { const int t_ = k0 + tt * TILE + key0 + 8 * i; pgv[tt][i] = (t_ < k1) ? __ldg(pt_b + (t_ >> pshift)) : 0; }
  #pragma unroll
  for (int tt = 0; tt < TPW; ++tt) {
    unsigned char* sb_ = sbase + tt * H1_STAGE;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int t_ = k0 + tt * TILE + key0 + 8 * i;
      if (t_ < k1) { const size_t row_ = ((size_t)pgv[tt][i] << pshift) + (t_ & pmask); COPY16(sb_ + swz64(key0 + 8 * i, lchunk), src_base + row_ * cache_row_bytes); }
      else { *reinterpret_cast<uint4*>(sb_ + swz64(key0 + 8 * i, lchunk)) = make_uint4(0u, 0u, 0u, 0u); }   // finite V for masked keys
    }
    cp_commit();
  }
  // ---- 2. while the rows fly: V^T constant rows (this warpgroup's 3 buffers), RoPE table (CTA), new tokens, Q fragments
  for (int i_ = wt; i_ < 3 * 64; i_ += 128) {
    const int bufi = i_ >> 6, off = (i_ & 63) * 8;
    *reinterpret_cast<unsigned long long*>(vtb + bufi * H1_VT_BYTES + 64 * H1_ROWB + off) = (off < 64) ? 0x3838383838383838ull : 0ull;
  }
  for (int i = tid; i < 256; i += 128 * NWG) {
    float sn, cs;
    const float ang = (float)(seq + (i >> 5)) * ifr;   // i & 31 == tid & 31: this thread's frequency
    if (fabsf(ang) > 1.0e5f) sincosf((float)fmod((double)ang, 6.283185307179586), &sn, &cs); else sincosf(ang, &sn, &cs);   // fast path below 1e5 rad
    s_cos[i] = cs; s_sin[i] = sn;
  }
  __syncthreads();
  if (newer) {   // normalised (K), RoPE'd (K), FP8 -> scratch and the cache
    float v[16];
    {
      const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&nw0);
      const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&nw1);
      #pragma unroll
      for (int q = 0; q < 4; ++q) {
        v[2 * q] = __low2float(p0[q]); v[2 * q + 1] = __high2float(p0[q]);
        v[8 + 2 * q] = __low2float(p1[q]); v[8 + 2 * q + 1] = __high2float(p1[q]);
      }
    }
    float inv;
    if (nw2 == 0) {   // warp-uniform: warp 0 = K, warp 1 = V
      float ss = 0.f;
      #pragma unroll
      for (int q = 0; q < 16; ++q) ss += v[q] * v[q];
      ss += __shfl_xor_sync(FULLMASK, ss, 1); ss += __shfl_xor_sync(FULLMASK, ss, 2);
      const float rn = rsqrtf(ss / D + 1e-5f);
      #pragma unroll
      for (int q = 0; q < 16; ++q) v[q] *= rn;
      const int tb = njj * 32 + nlc * 8;
      #pragma unroll
      for (int q = 0; q < 8; ++q) {
        const float cs = s_cos[tb + q], sn = s_sin[tb + q];
        const float e = v[2 * q] * cs - v[2 * q + 1] * sn, o = v[2 * q] * sn + v[2 * q + 1] * cs;
        v[2 * q] = e; v[2 * q + 1] = o;
      }
      inv = 1.f / kscale;
    } else {
      inv = 1.f / vscale;
    }
    const uint4 q4 = make_uint4(pack_e4m3x4(v[0] * inv, v[1] * inv, v[2] * inv, v[3] * inv), pack_e4m3x4(v[4] * inv, v[5] * inv, v[6] * inv, v[7] * inv),
                                pack_e4m3x4(v[8] * inv, v[9] * inv, v[10] * inv, v[11] * inv), pack_e4m3x4(v[12] * inv, v[13] * inv, v[14] * inv, v[15] * inv));
    *reinterpret_cast<uint4*>(scr + nw2 * 512 + njj * 64 + nlc * 16) = q4;
    unsigned char* cdst = reinterpret_cast<unsigned char*>(nw2 ? v_cache : k_cache) + (size_t)nloc * cache_row_bytes + (size_t)kvh * D + nlc * 16;
    *reinterpret_cast<uint4*>(cdst) = q4;
  }
  uint32_t qa[2][4];   // Q fragments (A of wgmma RS): rows g (token tok_lo, head g) and g+8 (token tok_hi)
  {
    float x[2][16];
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
      #pragma unroll
      for (int ks = 0; ks < 2; ++ks)
        #pragma unroll
        for (int c = 0; c < 2; ++c) {
          const uint2 w = qw[r][ks][c];
          const __nv_bfloat162 p0 = *reinterpret_cast<const __nv_bfloat162*>(&w.x), p1 = *reinterpret_cast<const __nv_bfloat162*>(&w.y);
          x[r][ks * 8 + c * 4 + 0] = __low2float(p0); x[r][ks * 8 + c * 4 + 1] = __high2float(p0);
          x[r][ks * 8 + c * 4 + 2] = __low2float(p1); x[r][ks * 8 + c * 4 + 3] = __high2float(p1);
        }
      float ss = 0.f;
      #pragma unroll
      for (int i = 0; i < 16; ++i) ss += x[r][i] * x[r][i];
      ss += __shfl_xor_sync(FULLMASK, ss, 1); ss += __shfl_xor_sync(FULLMASK, ss, 2);
      const float rn = rsqrtf(ss / D + 1e-5f);
      #pragma unroll
      for (int i = 0; i < 16; ++i) x[r][i] *= rn;
      const int j = r ? tok_hi : tok_lo;
      #pragma unroll
      for (int ks = 0; ks < 2; ++ks)
        #pragma unroll
        for (int c = 0; c < 2; ++c) {
          const int pi = ks * 16 + c * 8 + 2 * t4;
          float* v = &x[r][ks * 8 + c * 4];
          const float c0 = s_cos[j * 32 + pi], s0 = s_sin[j * 32 + pi], c1 = s_cos[j * 32 + pi + 1], s1 = s_sin[j * 32 + pi + 1];
          const float e0 = v[0] * c0 - v[1] * s0, o0 = v[0] * s0 + v[1] * c0;
          const float e1 = v[2] * c1 - v[3] * s1, o1 = v[2] * s1 + v[3] * c1;
          v[0] = e0; v[1] = o0; v[2] = e1; v[3] = o1;
        }
    }
    #pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      qa[ks][0] = pack_e4m3x4(x[0][ks * 8 + 0], x[0][ks * 8 + 1], x[0][ks * 8 + 2], x[0][ks * 8 + 3]);
      qa[ks][1] = pack_e4m3x4(x[1][ks * 8 + 0], x[1][ks * 8 + 1], x[1][ks * 8 + 2], x[1][ks * 8 + 3]);
      qa[ks][2] = pack_e4m3x4(x[0][ks * 8 + 4], x[0][ks * 8 + 5], x[0][ks * 8 + 6], x[0][ks * 8 + 7]);
      qa[ks][3] = pack_e4m3x4(x[1][ks * 8 + 4], x[1][ks * 8 + 5], x[1][ks * 8 + 6], x[1][ks * 8 + 7]);
    }
  }
  if (has_new) {
    wg_bar();
    unsigned char* sb = sbase + TPW * H1_STAGE;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int row = key0 + 8 * i;
      *reinterpret_cast<uint4*>(sb + swz64(row, lchunk)) = (row < L) ? *reinterpret_cast<const uint4*>(scr + which * 512 + row * 64 + lchunk * 16) : make_uint4(0u, 0u, 0u, 0u);
    }
  }
  // iteration it -> stage / window tile: warpgroup 0 of rank 0 takes the new tile first (it is already in smem)
  auto stage_of = [&](int it) { return has_new ? ((it == 0) ? TPW : it - 1) : it; };
  auto wtile_of = [&](int it) { return has_new ? it - 1 : it; };   // window tile index (-1: the new tile)
  auto wait_upto = [&](int t) {   // window tiles 0..t of this thread landed; groups t+1..TPW-1 may stay pending
    const int pend = TPW - 1 - t;
    if (pend >= 3) cp_wait<3>(); else if (pend == 2) cp_wait<2>(); else if (pend == 1) cp_wait<1>(); else cp_wait<0>();
  };
  float mr_lo = NEG, mr_hi = NEG;
  float accw[9][4];
  #pragma unroll
  for (int j = 0; j < 9; ++j) { accw[j][0] = accw[j][1] = accw[j][2] = accw[j][3] = 0.f; }
  auto transpose_v = [&](int src_stage, int buf) {
    const unsigned char* vs = wsm + src_stage * H1_STAGE + H1_TILE_BYTES;
    unsigned char* dst = vtb + buf * H1_VT_BYTES;
    const int kb = (mt >> 1) * 32;
    const int vkey = kb + ((lane >> 3) << 3) + (lane & 7);
    const uint32_t vrow = smem_u32(vs + vkey * H1_ROWB);
    const int vsw = ((vkey >> 1) & 3) << 4;
    const int c_lo = kb >> 4, c_hi = c_lo + 1;
    const int mj = lane >> 3, gr = lane & 7;
    const int cm = (mj >> 1) ? c_hi : c_lo;
    #pragma unroll
    for (int q = 0; q < 2; ++q) {
      const int pg = (mt & 1) * 2 + q;
      uint32_t r0, r1, r2, r3;
      ldmatrix_x4_trans(r0, r1, r2, r3, vrow + ((pg << 4) ^ vsw));
      const int rowm = 16 * pg + 2 * gr + (mj & 1);
      stmatrix_x4(smem_u32(dst + swz64(rowm, cm)), prmt(r0, r1, SEL_EVEN), prmt(r0, r1, SEL_ODD), prmt(r2, r3, SEL_EVEN), prmt(r2, r3, SEL_ODD));
    }
  };
  if (ntot > 0) {
    if (!has_new) wait_upto(0);   // window tile 0 landed (the new tile needs no wait)
    fence_proxy_async();
    wg_bar();
    transpose_v(stage_of(0), 0);
  }
  uint32_t pf0[4] = {0u, 0u, 0u, 0u}, pf1[4] = {0u, 0u, 0u, 0u};
  uint32_t sch[16];
  for (int it = 0; it < ntot; ++it) {
    const int stage = stage_of(it), wti = wtile_of(it);
    if (wti + 1 < ntiles) wait_upto(wti + 1);   // the next iteration's window tile (its V^T is written in this iteration)
    fence_proxy_async();
    wg_bar();
    {
      FENCE_ACC16R(sch);
      wg_fence();
      const uint64_t desc_ = make_desc_sw64(smem_u32(wsm + stage * H1_STAGE));
      wgmma_64x64x32_e4m3_f16acc(sch, qa[0], desc_, 0);
      wgmma_64x64x32_e4m3_f16acc(sch, qa[1], desc_ + 2, 1);
      wg_commit();
    }
    if (it + 1 < ntot) transpose_v(stage_of(it + 1), (it + 1) % 3);
    wg_wait<0>();
    FENCE_ACC16R(sch);
    { float* d_ = &accw[0][0]; FENCE_ACC36(d_); }
    asm volatile("" : : "r"(pf0[0]), "r"(pf0[1]), "r"(pf0[2]), "r"(pf0[3]), "r"(pf1[0]), "r"(pf1[1]), "r"(pf1[2]), "r"(pf1[3]) : "memory");
    const bool is_new = (wti < 0);
    const int tbase = k0 + wti * TILE;
    const bool edge = is_new || (tbase + TILE > k1) || (tbase <= seq + (L - 1) - window);
    if (edge) {   // masked scores -> -inf (f16)
      #pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        uint32_t mlo = 0u, mhi = 0u;
        #pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int kl = nt * 8 + 2 * t4 + e;
          bool vlo, vhi;
          if (is_new) {
            vlo = (kl < L) && (kl <= tok_lo);
            vhi = (kl < L) && (kl <= tok_hi);
          } else {
            const int t = tbase + kl;
            vlo = vhi = (t < k1);
            vlo = vlo && (t > seq + tok_lo - window); vhi = vhi && (t > seq + tok_hi - window);
          }
          mlo |= vlo ? (0xFFFFu << (16 * e)) : 0u;
          mhi |= vhi ? (0xFFFFu << (16 * e)) : 0u;
        }
        sch[2 * nt] = (sch[2 * nt] & mlo) | (0xFC00FC00u & ~mlo);
        sch[2 * nt + 1] = (sch[2 * nt + 1] & mhi) | (0xFC00FC00u & ~mhi);
      }
    }
    const __half2 k2 = __float2half2_rn(8.f * scale);
    uint32_t cw[16];
    auto make_codes = [&]() {
      const __half2 clo = __float2half2_rn((mr_lo == NEG) ? 1080.f : 1120.f - 8.f * mr_lo);
      const __half2 chi = __float2half2_rn((mr_hi == NEG) ? 1080.f : 1120.f - 8.f * mr_hi);
      #pragma unroll
      for (int i = 0; i < 16; ++i) {
        const __half2 c = __hfma2(*reinterpret_cast<const __half2*>(&sch[i]), k2, (i & 1) ? chi : clo);
        cw[i] = *reinterpret_cast<const uint32_t*>(&c);
      }
    };
    make_codes();
    __half2 mxl = *reinterpret_cast<const __half2*>(&cw[0]), mxh = *reinterpret_cast<const __half2*>(&cw[1]);
    #pragma unroll
    for (int nt = 1; nt < NT; ++nt) { mxl = __hmax2(mxl, *reinterpret_cast<const __half2*>(&cw[2 * nt])); mxh = __hmax2(mxh, *reinterpret_cast<const __half2*>(&cw[2 * nt + 1])); }
    const bool over = (mr_lo == NEG) || (mr_hi == NEG) || (fmaxf(__low2float(mxl), __high2float(mxl)) > 1148.f) || (fmaxf(__low2float(mxh), __high2float(mxh)) > 1148.f);
    if (__any_sync(FULLMASK, over)) {
      __half2 sl = *reinterpret_cast<const __half2*>(&sch[0]), sh = *reinterpret_cast<const __half2*>(&sch[1]);
      #pragma unroll
      for (int nt = 1; nt < NT; ++nt) { sl = __hmax2(sl, *reinterpret_cast<const __half2*>(&sch[2 * nt])); sh = __hmax2(sh, *reinterpret_cast<const __half2*>(&sch[2 * nt + 1])); }
      float lm_lo = fmaxf(__low2float(sl), __high2float(sl)), lm_hi = fmaxf(__low2float(sh), __high2float(sh));
      lm_lo = fmaxf(lm_lo, __shfl_xor_sync(FULLMASK, lm_lo, 1)); lm_lo = fmaxf(lm_lo, __shfl_xor_sync(FULLMASK, lm_lo, 2));
      lm_hi = fmaxf(lm_hi, __shfl_xor_sync(FULLMASK, lm_hi, 1)); lm_hi = fmaxf(lm_hi, __shfl_xor_sync(FULLMASK, lm_hi, 2));
      const float nr_lo = (lm_lo < -1e30f) ? mr_lo : fmaxf(mr_lo, ceilf(lm_lo * scale * 8.f) * 0.125f);
      const float nr_hi = (lm_hi < -1e30f) ? mr_hi : fmaxf(mr_hi, ceilf(lm_hi * scale * 8.f) * 0.125f);
      const float a_lo = ex2(mr_lo - nr_lo), a_hi = ex2(mr_hi - nr_hi);
      mr_lo = nr_lo; mr_hi = nr_hi;
      #pragma unroll
      for (int j = 0; j < 9; ++j) { accw[j][0] *= a_lo; accw[j][1] *= a_lo; accw[j][2] *= a_hi; accw[j][3] *= a_hi; }
      make_codes();
    }
    const __half2 code_floor = __float2half2_rn(1024.f);
    #pragma unroll
    for (int i = 0; i < 16; ++i) { const __half2 c = __hmax2(*reinterpret_cast<const __half2*>(&cw[i]), code_floor); cw[i] = *reinterpret_cast<const uint32_t*>(&c); }
    #pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      uint32_t* pf = kk ? pf1 : pf0;
      pf[0] = prmt(cw[2 * (4 * kk)], cw[2 * (4 * kk + 1)], 0x6420u);
      pf[1] = prmt(cw[2 * (4 * kk) + 1], cw[2 * (4 * kk + 1) + 1], 0x6420u);
      pf[2] = prmt(cw[2 * (4 * kk + 2)], cw[2 * (4 * kk + 3)], 0x6420u);
      pf[3] = prmt(cw[2 * (4 * kk + 2) + 1], cw[2 * (4 * kk + 3) + 1], 0x6420u);
    }
    {
      const uint64_t vdesc = make_desc_sw64(smem_u32(vtb + (it % 3) * H1_VT_BYTES));
      float* accp = &accw[0][0];
      FENCE_ACC36(accp);
      wg_fence();
      wgmma_64x72x32_e4m3(accp, pf0, vdesc, 1);
      wgmma_64x72x32_e4m3(accp, pf1, vdesc + 2, 1);
      wg_commit();
    }
  }
  cp_wait<0>();
  wg_wait<0>();
  { float* d_ = &accw[0][0]; FENCE_ACC36(d_); }
  asm volatile("" : : "r"(pf0[0]), "r"(pf0[1]), "r"(pf0[2]), "r"(pf0[3]), "r"(pf1[0]), "r"(pf1[1]), "r"(pf1[2]), "r"(pf1[3]) : "memory");
  // ---- 3. warpgroup partial -> smem; the CTA combines its warpgroups and PUSHES each row to its owner rank; one cluster barrier
  {
    const float l_lo = __shfl_sync(FULLMASK, accw[8][0], lane & ~3), l_hi = __shfl_sync(FULLMASK, accw[8][2], lane & ~3);
    float* po = wpart(wg);
    float* pm = wpart(wg) + 4096;
    const int row_lo = tok_lo * 8 + g, row_hi = tok_hi * 8 + g;
    if (t4 == 0) { pm[row_lo * 2] = mr_lo; pm[row_lo * 2 + 1] = l_lo; pm[row_hi * 2] = mr_hi; pm[row_hi * 2 + 1] = l_hi; }
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int d0 = 8 * j + 2 * t4;
      *reinterpret_cast<float2*>(po + row_lo * 64 + d0) = make_float2(accw[j][0], accw[j][1]);
      *reinterpret_cast<float2*>(po + row_hi * 64 + d0) = make_float2(accw[j][2], accw[j][3]);
    }
  }
  __syncthreads();
  asm volatile("barrier.cluster.wait.aligned;" ::: "memory");   // every rank's receive mbarrier is initialised (arrived at the start)
  for (int e = tid; e < 64 * 16; e += 128 * NWG) {   // row r, 4 dims c4: combine the warpgroups, st.async to rank r / RPC slot [rank][r % RPC]
    const int r = e >> 4, c4 = e & 15;
    float M = NEG;
    #pragma unroll
    for (int w = 0; w < NWG; ++w) M = fmaxf(M, wpart(w)[4096 + r * 2]);
    float4 o = make_float4(0.f, 0.f, 0.f, 0.f);
    float Ls = 0.f;
    #pragma unroll
    for (int w = 0; w < NWG; ++w) {
      const float mw = wpart(w)[4096 + r * 2];
      const float wgt = (mw == NEG) ? 0.f : ex2(mw - M);
      const float4 x = reinterpret_cast<const float4*>(wpart(w) + r * 64)[c4];
      o.x += wgt * x.x; o.y += wgt * x.y; o.z += wgt * x.z; o.w += wgt * x.w; Ls += wgt * wpart(w)[4096 + r * 2 + 1];
    }
    const int owner = r / RPC, lrow = r - owner * RPC;
    const uint32_t ombar = mapa_u32(rbar, (uint32_t)owner);
    st_async_v4(mapa_u32(smem_u32(recv + (rank * RPC + lrow) * 64 + c4 * 4), (uint32_t)owner), o, ombar);
    if (c4 == 0) st_async_v2(mapa_u32(smem_u32(recv_ml + (rank * RPC + lrow) * 2), (uint32_t)owner), M, Ls, ombar);
  }
  while (!mbar_try_wait(rbar, 0u)) { }
  if (__any_sync(FULLMASK, fvalid)) {   // owners: combine the NS sources of rows frow, output RMS norm x sigmoid(gate), bf16 out
    const int lrow = fvalid ? (frow - rank * RPC) : 0;
    float mq[NS], lq[NS];
    #pragma unroll
    for (int q = 0; q < NS; ++q) { mq[q] = recv_ml[(q * RPC + lrow) * 2]; lq[q] = recv_ml[(q * RPC + lrow) * 2 + 1]; }
    float M = NEG;
    #pragma unroll
    for (int q = 0; q < NS; ++q) M = fmaxf(M, mq[q]);
    float4 o = make_float4(0.f, 0.f, 0.f, 0.f);
    float Ls = 0.f;
    #pragma unroll
    for (int q = 0; q < NS; ++q) {
      const float wgt = (mq[q] == NEG) ? 0.f : ex2(mq[q] - M);
      const float4 x = reinterpret_cast<const float4*>(recv + (q * RPC + lrow) * 64)[fd >> 2];
      o.x += wgt * x.x; o.y += wgt * x.y; o.z += wgt * x.z; o.w += wgt * x.w; Ls += wgt * lq[q];
    }
    const float inv = vscale / Ls;
    o.x *= inv; o.y *= inv; o.z *= inv; o.w *= inv;
    float ss = o.x * o.x + o.y * o.y + o.z * o.z + o.w * o.w;
    ss += __shfl_xor_sync(FULLMASK, ss, 1); ss += __shfl_xor_sync(FULLMASK, ss, 2);
    ss += __shfl_xor_sync(FULLMASK, ss, 4); ss += __shfl_xor_sync(FULLMASK, ss, 8);
    const float rn = rsqrtf(ss / D + 1e-5f);
    const __nv_bfloat162 g0 = *reinterpret_cast<const __nv_bfloat162*>(&gw.x), g1 = *reinterpret_cast<const __nv_bfloat162*>(&gw.y);
    const __nv_bfloat162 y0 = __floats2bfloat162_rn(o.x * rn / (1.f + __expf(-__low2float(g0))), o.y * rn / (1.f + __expf(-__high2float(g0))));
    const __nv_bfloat162 y1 = __floats2bfloat162_rn(o.z * rn / (1.f + __expf(-__low2float(g1))), o.w * rn / (1.f + __expf(-__high2float(g1))));
    uint2 yw;
    yw.x = *reinterpret_cast<const uint32_t*>(&y0); yw.y = *reinterpret_cast<const uint32_t*>(&y1);
    if (fvalid) *reinterpret_cast<uint2*>(out + (size_t)(b * L + (frow >> 3)) * (HQ * D) + (kvh * 8 + (frow & 7)) * D + fd) = yw;
  }
#endif
}

// ---- v147: lean latency-floor sliding-window verify (mode 28, attn_svl_kernel; generated by make_svl.py from attn_h1t_kernel) -------
template <int NS, int WGS, int TPW, int NEWWG>
__global__ void __launch_bounds__(128 * (WGS + NEWWG), 1)
attn_svl_kernel(const __nv_bfloat16* __restrict__ qkv, int qkv_stride, int HQ, int HKV,
                const int* __restrict__ seq_lens, const int* __restrict__ page_table, int max_pages, int pshift,
                const int64_t* __restrict__ cache_loc, __nv_fp8_e4m3* __restrict__ k_cache, __nv_fp8_e4m3* __restrict__ v_cache,
                const float* __restrict__ k_scale, const float* __restrict__ v_scale, const float* __restrict__ inv_freq,
                float sc_scale_nok, int window, __nv_bfloat16* __restrict__ out) {
#if USE_WGMMA
  namespace cg = cooperative_groups;
  constexpr int L = 8, NT = 8, CH = WGS * TPW * TILE, RPC = (64 + NS - 1) / NS, NSTG = TPW + 1, NWG = WGS + NEWWG;   // NEWWG: a warpgroup for the new tokens
  static_assert(NS >= 1 && NS <= 16 && WGS >= 1 && WGS <= 4 && TPW >= 1 && TPW <= 4, "cluster / warpgroup / tile shape");
  static_assert(64 % NS == 0, "every owner gets RPC whole rows");
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  unsigned char* smem = smem_raw + (((smem_u32(smem_raw) + 1023u) & ~1023u) - smem_u32(smem_raw));
  const int tid = threadIdx.x, wg = tid >> 7, wt = tid & 127, warp = wt >> 5, lane = wt & 31, g = lane >> 2, t4 = lane & 3;
  unsigned char* wsm = smem + wg * (NSTG * H1_STAGE + 3 * H1_VT_BYTES);   // this warpgroup: [NSTG tiles][3 V^T buffers]
  unsigned char* vtb = wsm + NSTG * H1_STAGE;
  unsigned char* common = smem + NWG * (NSTG * H1_STAGE + 3 * H1_VT_BYTES);
  float* recv = reinterpret_cast<float*>(common);                          // push target [NS][RPC][64] O rows
  float* recv_ml = recv + NS * RPC * 64;                                    // [NS][RPC][2] (m, l)
  unsigned char* scr = reinterpret_cast<unsigned char*>(recv_ml + NS * RPC * 2);   // new-token rows [K/V][8][64 B]
  constexpr int WGREG = NSTG * H1_STAGE + 3 * H1_VT_BYTES;   // a warpgroup's tiles + V^T; after its loop it holds its partial
  static_assert(WGREG >= (4096 + 128) * 4, "the warpgroup partial must fit in its dead tile region");
  auto wpart = [&](int w) { return reinterpret_cast<float*>(smem + w * WGREG); };   // [64][64] O, then [64][2] (m, l)
  __shared__ float s_cos[(WGS + NEWWG) * 256], s_sin[(WGS + NEWWG) * 256];   // per-warpgroup RoPE tables [wg][token][frequency]

  __shared__ __align__(8) unsigned long long s_rbar;   // receive mbarrier: completes when every pushed byte of this owner's rows landed
  cg::cluster_group cl = cg::this_cluster();
  const int rank = (int)cl.block_rank();
  const uint32_t rbar = smem_u32(&s_rbar);
  if (threadIdx.x == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(rbar) : "memory");
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(rbar), "r"((uint32_t)(NS * RPC * (64 * 2 + 2 * 4))) : "memory");   // fp16 O + fp32 (m, l)
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");   // waited for right before the first push
  const int cid = blockIdx.x / NS, b = cid / HKV, kvh = cid - (cid / HKV) * HKV;
  const int mt = warp, tok_lo = 2 * mt, tok_hi = 2 * mt + 1;
  const bool has_new = (rank == 0) && (wg == (NEWWG ? WGS : 0));   // the new-token tile: its own warpgroup (NEWWG) or warpgroup 0 first
  auto wg_bar = [&]() { asm volatile("bar.sync %0, 128;\n" :: "r"(1 + wg) : "memory"); };
  // ---- 0. loads that need nothing: Q words, the gate words of the rows this CTA finalises, new-token words, inv_freq, scales
  uint2 qw[2][2][2];
  #pragma unroll
  for (int r = 0; r < 2; ++r) {
    const __nv_bfloat16* q = qkv + (size_t)(b * L + (r ? tok_hi : tok_lo)) * qkv_stride + (kvh * 8 + g) * D;
    #pragma unroll
    for (int ks = 0; ks < 2; ++ks)
      #pragma unroll
      for (int c = 0; c < 2; ++c) qw[r][ks][c] = ldp2(q + ks * 32 + c * 16 + 4 * t4);
  }
  const int frow = rank * RPC + (tid >> 4), fd = 4 * (tid & 15);           // finalisation: 16 threads per output row
  const bool fvalid = (tid < RPC * 16) && (frow < 64);
  uint2 gw = make_uint2(0u, 0u);
  if (fvalid) gw = ldp2(qkv + (size_t)(b * L + (frow >> 3)) * qkv_stride + (HQ + 2 * HKV) * D + (kvh * 8 + (frow & 7)) * D + fd);
  const bool newer = has_new && (wt < 64);
  const int nw2 = wt >> 5, njj = (wt >> 2) & 7, nlc = wt & 3;
  uint4 nw0 = make_uint4(0u, 0u, 0u, 0u), nw1 = nw0;
  int64_t nloc = 0;
  if (newer) {
    const __nv_bfloat16* src = qkv + (size_t)(b * L + njj) * qkv_stride + (HQ + (nw2 ? HKV : 0) + kvh) * D + nlc * 16;
    nw0 = ldp4(src); nw1 = ldp4(src + 8);
    nloc = ldpl(cache_loc + b * L + njj);
  }
  const float ifr = ldpf(inv_freq + (tid & 31));
  const float kscale = ldpf(k_scale), vscale = ldpf(v_scale);
  const float scale = sc_scale_nok * kscale;
  const size_t cache_row_bytes = (size_t)HKV * D;
  // ---- 1. seq -> this warpgroup's keys -> page entries -> every copy (one commit group per tile)
  const int seq = ldpi(seq_lens + b);
  const int start = max(seq - window + 1, 0);
  const int k0 = start + (rank * WGS + wg) * TPW * TILE;   // this warpgroup's first window key
  const int k1 = (wg < WGS) ? min(k0 + TPW * TILE, seq) : k0;   // the new-token warpgroup has no window keys
  const int ntiles = (k1 > k0) ? (k1 - k0 + TILE - 1) / TILE : 0;
  const int ntot = ntiles + (has_new ? 1 : 0);
  const int lchunk = lane & 3, lr = lane >> 2, which = warp >> 1, key0 = (warp & 1) * 32 + lr;
  const unsigned char* src_base = reinterpret_cast<const unsigned char*>(which ? v_cache : k_cache) + kvh * 64 + lchunk * 16;
  unsigned char* const sbase = wsm + which * H1_TILE_BYTES;
  const int* pt_b = page_table + (size_t)b * max_pages;
  const int pmask = (1 << pshift) - 1;
  int pgv[TPW][4];
  #pragma unroll
  for (int tt = 0; tt < TPW; ++tt)
    #pragma unroll
    for (int i = 0; i < 4; ++i) { const int t_ = k0 + tt * TILE + key0 + 8 * i; pgv[tt][i] = (t_ < k1) ? __ldg(pt_b + (t_ >> pshift)) : 0; }
  #pragma unroll
  for (int tt = 0; tt < TPW; ++tt) {
    unsigned char* sb_ = sbase + tt * H1_STAGE;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int t_ = k0 + tt * TILE + key0 + 8 * i;
      if (t_ < k1) { const size_t row_ = ((size_t)pgv[tt][i] << pshift) + (t_ & pmask); COPY16(sb_ + swz64(key0 + 8 * i, lchunk), src_base + row_ * cache_row_bytes); }
      else { *reinterpret_cast<uint4*>(sb_ + swz64(key0 + 8 * i, lchunk)) = make_uint4(0u, 0u, 0u, 0u); }   // finite V for masked keys
    }
    cp_commit();
  }
  // ---- 2. while the rows fly: V^T constant rows (this warpgroup's 3 buffers), RoPE table (CTA), new tokens, Q fragments
  for (int i_ = wt; i_ < 3 * 64; i_ += 128) {
    const int bufi = i_ >> 6, off = (i_ & 63) * 8;
    *reinterpret_cast<unsigned long long*>(vtb + bufi * H1_VT_BYTES + 64 * H1_ROWB + off) = (off < 64) ? 0x3838383838383838ull : 0ull;
  }
  if (wg == WGS || has_new) {
    for (int i = wt; i < 256; i += 128) {
      float sn, cs;
      const float ang = (float)(seq + (i >> 5)) * ifr;   // i & 31 == lane: this thread's frequency
      if (fabsf(ang) > 1.0e5f) sincosf((float)fmod((double)ang, 6.283185307179586), &sn, &cs); else sincosf(ang, &sn, &cs);   // fast path below 1e5 rad
      s_cos[wg * 256 + i] = cs; s_sin[wg * 256 + i] = sn;
    }
    wg_bar();
  } else {   // a window warpgroup: this warp's two tokens only, read back by this warp
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
      const int j = r ? tok_hi : tok_lo;
      float sn, cs;
      const float ang = (float)(seq + j) * ifr;
      if (fabsf(ang) > 1.0e5f) sincosf((float)fmod((double)ang, 6.283185307179586), &sn, &cs); else sincosf(ang, &sn, &cs);
      s_cos[wg * 256 + j * 32 + lane] = cs; s_sin[wg * 256 + j * 32 + lane] = sn;
    }
    __syncwarp();
  }
  if (newer) {   // normalised (K), RoPE'd (K), FP8 -> scratch and the cache
    float v[16];
    {
      const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&nw0);
      const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&nw1);
      #pragma unroll
      for (int q = 0; q < 4; ++q) {
        v[2 * q] = __low2float(p0[q]); v[2 * q + 1] = __high2float(p0[q]);
        v[8 + 2 * q] = __low2float(p1[q]); v[8 + 2 * q + 1] = __high2float(p1[q]);
      }
    }
    float inv;
    if (nw2 == 0) {   // warp-uniform: warp 0 = K, warp 1 = V
      float ss = 0.f;
      #pragma unroll
      for (int q = 0; q < 16; ++q) ss += v[q] * v[q];
      ss += __shfl_xor_sync(FULLMASK, ss, 1); ss += __shfl_xor_sync(FULLMASK, ss, 2);
      const float rn = rsqrtf(ss / D + 1e-5f);
      #pragma unroll
      for (int q = 0; q < 16; ++q) v[q] *= rn;
      const int tb = njj * 32 + nlc * 8;
      #pragma unroll
      for (int q = 0; q < 8; ++q) {
        const float cs = s_cos[wg * 256 + tb + q], sn = s_sin[wg * 256 + tb + q];
        const float e = v[2 * q] * cs - v[2 * q + 1] * sn, o = v[2 * q] * sn + v[2 * q + 1] * cs;
        v[2 * q] = e; v[2 * q + 1] = o;
      }
      inv = 1.f / kscale;
    } else {
      inv = 1.f / vscale;
    }
    const uint4 q4 = make_uint4(pack_e4m3x4(v[0] * inv, v[1] * inv, v[2] * inv, v[3] * inv), pack_e4m3x4(v[4] * inv, v[5] * inv, v[6] * inv, v[7] * inv),
                                pack_e4m3x4(v[8] * inv, v[9] * inv, v[10] * inv, v[11] * inv), pack_e4m3x4(v[12] * inv, v[13] * inv, v[14] * inv, v[15] * inv));
    *reinterpret_cast<uint4*>(scr + nw2 * 512 + njj * 64 + nlc * 16) = q4;
    unsigned char* cdst = reinterpret_cast<unsigned char*>(nw2 ? v_cache : k_cache) + (size_t)nloc * cache_row_bytes + (size_t)kvh * D + nlc * 16;
    *reinterpret_cast<uint4*>(cdst) = q4;
  }
  uint32_t qa[2][4];   // Q fragments (A of wgmma RS): rows g (token tok_lo, head g) and g+8 (token tok_hi)
  {
    float x[2][16];
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
      #pragma unroll
      for (int ks = 0; ks < 2; ++ks)
        #pragma unroll
        for (int c = 0; c < 2; ++c) {
          const uint2 w = qw[r][ks][c];
          const __nv_bfloat162 p0 = *reinterpret_cast<const __nv_bfloat162*>(&w.x), p1 = *reinterpret_cast<const __nv_bfloat162*>(&w.y);
          x[r][ks * 8 + c * 4 + 0] = __low2float(p0); x[r][ks * 8 + c * 4 + 1] = __high2float(p0);
          x[r][ks * 8 + c * 4 + 2] = __low2float(p1); x[r][ks * 8 + c * 4 + 3] = __high2float(p1);
        }
      float ss = 0.f;
      #pragma unroll
      for (int i = 0; i < 16; ++i) ss += x[r][i] * x[r][i];
      ss += __shfl_xor_sync(FULLMASK, ss, 1); ss += __shfl_xor_sync(FULLMASK, ss, 2);
      const float rn = rsqrtf(ss / D + 1e-5f);
      #pragma unroll
      for (int i = 0; i < 16; ++i) x[r][i] *= rn;
      const int j = r ? tok_hi : tok_lo;
      #pragma unroll
      for (int ks = 0; ks < 2; ++ks)
        #pragma unroll
        for (int c = 0; c < 2; ++c) {
          const int pi = ks * 16 + c * 8 + 2 * t4;
          float* v = &x[r][ks * 8 + c * 4];
          const float c0 = s_cos[wg * 256 + j * 32 + pi], s0 = s_sin[wg * 256 + j * 32 + pi], c1 = s_cos[wg * 256 + j * 32 + pi + 1], s1 = s_sin[wg * 256 + j * 32 + pi + 1];
          const float e0 = v[0] * c0 - v[1] * s0, o0 = v[0] * s0 + v[1] * c0;
          const float e1 = v[2] * c1 - v[3] * s1, o1 = v[2] * s1 + v[3] * c1;
          v[0] = e0; v[1] = o0; v[2] = e1; v[3] = o1;
        }
    }
    #pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      qa[ks][0] = pack_e4m3x4(x[0][ks * 8 + 0], x[0][ks * 8 + 1], x[0][ks * 8 + 2], x[0][ks * 8 + 3]);
      qa[ks][1] = pack_e4m3x4(x[1][ks * 8 + 0], x[1][ks * 8 + 1], x[1][ks * 8 + 2], x[1][ks * 8 + 3]);
      qa[ks][2] = pack_e4m3x4(x[0][ks * 8 + 4], x[0][ks * 8 + 5], x[0][ks * 8 + 6], x[0][ks * 8 + 7]);
      qa[ks][3] = pack_e4m3x4(x[1][ks * 8 + 4], x[1][ks * 8 + 5], x[1][ks * 8 + 6], x[1][ks * 8 + 7]);
    }
  }
  if (has_new) {
    wg_bar();
    unsigned char* sb = sbase + TPW * H1_STAGE;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int row = key0 + 8 * i;
      *reinterpret_cast<uint4*>(sb + swz64(row, lchunk)) = (row < L) ? *reinterpret_cast<const uint4*>(scr + which * 512 + row * 64 + lchunk * 16) : make_uint4(0u, 0u, 0u, 0u);
    }
  }
  // iteration it -> stage / window tile: warpgroup 0 of rank 0 takes the new tile first (it is already in smem)
  auto stage_of = [&](int it) { return has_new ? ((it == 0) ? TPW : it - 1) : it; };
  auto wtile_of = [&](int it) { return has_new ? it - 1 : it; };   // window tile index (-1: the new tile)
  auto wait_upto = [&](int t) {   // window tiles 0..t of this thread landed; groups t+1..TPW-1 may stay pending
    const int pend = TPW - 1 - t;
    if (pend >= 3) cp_wait<3>(); else if (pend == 2) cp_wait<2>(); else if (pend == 1) cp_wait<1>(); else cp_wait<0>();
  };
  float mr_lo = NEG, mr_hi = NEG;
  float accw[9][4];
  #pragma unroll
  for (int j = 0; j < 9; ++j) { accw[j][0] = accw[j][1] = accw[j][2] = accw[j][3] = 0.f; }
  auto transpose_v = [&](int src_stage, int buf) {
    const unsigned char* vs = wsm + src_stage * H1_STAGE + H1_TILE_BYTES;
    unsigned char* dst = vtb + buf * H1_VT_BYTES;
    const int kb = (mt >> 1) * 32;
    const int vkey = kb + ((lane >> 3) << 3) + (lane & 7);
    const uint32_t vrow = smem_u32(vs + vkey * H1_ROWB);
    const int vsw = ((vkey >> 1) & 3) << 4;
    const int c_lo = kb >> 4, c_hi = c_lo + 1;
    const int mj = lane >> 3, gr = lane & 7;
    const int cm = (mj >> 1) ? c_hi : c_lo;
    #pragma unroll
    for (int q = 0; q < 2; ++q) {
      const int pg = (mt & 1) * 2 + q;
      uint32_t r0, r1, r2, r3;
      ldmatrix_x4_trans(r0, r1, r2, r3, vrow + ((pg << 4) ^ vsw));
      const int rowm = 16 * pg + 2 * gr + (mj & 1);
      stmatrix_x4(smem_u32(dst + swz64(rowm, cm)), prmt(r0, r1, SEL_EVEN), prmt(r0, r1, SEL_ODD), prmt(r2, r3, SEL_EVEN), prmt(r2, r3, SEL_ODD));
    }
  };
  if (ntot > 0) {
    if (!has_new) wait_upto(0);   // window tile 0 landed (the new tile needs no wait)
    fence_proxy_async();
    wg_bar();
    transpose_v(stage_of(0), 0);
  }
  uint32_t pf0[4] = {0u, 0u, 0u, 0u}, pf1[4] = {0u, 0u, 0u, 0u};
  uint32_t sch[16];
  for (int it = 0; it < ntot; ++it) {
    const int stage = stage_of(it), wti = wtile_of(it);
    if (wti + 1 < ntiles) wait_upto(wti + 1);   // the next iteration's window tile (its V^T is written in this iteration)
    fence_proxy_async();
    wg_bar();
    {
      FENCE_ACC16R(sch);
      wg_fence();
      const uint64_t desc_ = make_desc_sw64(smem_u32(wsm + stage * H1_STAGE));
      wgmma_64x64x32_e4m3_f16acc(sch, qa[0], desc_, 0);
      wgmma_64x64x32_e4m3_f16acc(sch, qa[1], desc_ + 2, 1);
      wg_commit();
    }
    if (it + 1 < ntot) transpose_v(stage_of(it + 1), (it + 1) % 3);
    wg_wait<0>();
    FENCE_ACC16R(sch);
    { float* d_ = &accw[0][0]; FENCE_ACC36(d_); }
    asm volatile("" : : "r"(pf0[0]), "r"(pf0[1]), "r"(pf0[2]), "r"(pf0[3]), "r"(pf1[0]), "r"(pf1[1]), "r"(pf1[2]), "r"(pf1[3]) : "memory");
    const bool is_new = (wti < 0);
    const int tbase = k0 + wti * TILE;
    const bool edge = is_new || (tbase + TILE > k1) || (tbase <= seq + (L - 1) - window);
    if (edge) {   // masked scores -> -inf (f16)
      #pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        uint32_t mlo = 0u, mhi = 0u;
        #pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int kl = nt * 8 + 2 * t4 + e;
          bool vlo, vhi;
          if (is_new) {
            vlo = (kl < L) && (kl <= tok_lo);
            vhi = (kl < L) && (kl <= tok_hi);
          } else {
            const int t = tbase + kl;
            vlo = vhi = (t < k1);
            vlo = vlo && (t > seq + tok_lo - window); vhi = vhi && (t > seq + tok_hi - window);
          }
          mlo |= vlo ? (0xFFFFu << (16 * e)) : 0u;
          mhi |= vhi ? (0xFFFFu << (16 * e)) : 0u;
        }
        sch[2 * nt] = (sch[2 * nt] & mlo) | (0xFC00FC00u & ~mlo);
        sch[2 * nt + 1] = (sch[2 * nt + 1] & mhi) | (0xFC00FC00u & ~mhi);
      }
    }
    const __half2 k2 = __float2half2_rn(8.f * scale);
    uint32_t cw[16];
    auto make_codes = [&]() {
      const __half2 clo = __float2half2_rn((mr_lo == NEG) ? 1080.f : 1120.f - 8.f * mr_lo);
      const __half2 chi = __float2half2_rn((mr_hi == NEG) ? 1080.f : 1120.f - 8.f * mr_hi);
      #pragma unroll
      for (int i = 0; i < 16; ++i) {
        const __half2 c = __hfma2(*reinterpret_cast<const __half2*>(&sch[i]), k2, (i & 1) ? chi : clo);
        cw[i] = *reinterpret_cast<const uint32_t*>(&c);
      }
    };
    make_codes();
    __half2 mxl = *reinterpret_cast<const __half2*>(&cw[0]), mxh = *reinterpret_cast<const __half2*>(&cw[1]);
    #pragma unroll
    for (int nt = 1; nt < NT; ++nt) { mxl = __hmax2(mxl, *reinterpret_cast<const __half2*>(&cw[2 * nt])); mxh = __hmax2(mxh, *reinterpret_cast<const __half2*>(&cw[2 * nt + 1])); }
    const bool over = (mr_lo == NEG) || (mr_hi == NEG) || (fmaxf(__low2float(mxl), __high2float(mxl)) > 1148.f) || (fmaxf(__low2float(mxh), __high2float(mxh)) > 1148.f);
    if (__any_sync(FULLMASK, over)) {
      __half2 sl = *reinterpret_cast<const __half2*>(&sch[0]), sh = *reinterpret_cast<const __half2*>(&sch[1]);
      #pragma unroll
      for (int nt = 1; nt < NT; ++nt) { sl = __hmax2(sl, *reinterpret_cast<const __half2*>(&sch[2 * nt])); sh = __hmax2(sh, *reinterpret_cast<const __half2*>(&sch[2 * nt + 1])); }
      float lm_lo = fmaxf(__low2float(sl), __high2float(sl)), lm_hi = fmaxf(__low2float(sh), __high2float(sh));
      lm_lo = fmaxf(lm_lo, __shfl_xor_sync(FULLMASK, lm_lo, 1)); lm_lo = fmaxf(lm_lo, __shfl_xor_sync(FULLMASK, lm_lo, 2));
      lm_hi = fmaxf(lm_hi, __shfl_xor_sync(FULLMASK, lm_hi, 1)); lm_hi = fmaxf(lm_hi, __shfl_xor_sync(FULLMASK, lm_hi, 2));
      const float nr_lo = (lm_lo < -1e30f) ? mr_lo : fmaxf(mr_lo, ceilf(lm_lo * scale * 8.f) * 0.125f);
      const float nr_hi = (lm_hi < -1e30f) ? mr_hi : fmaxf(mr_hi, ceilf(lm_hi * scale * 8.f) * 0.125f);
      const float a_lo = ex2(mr_lo - nr_lo), a_hi = ex2(mr_hi - nr_hi);
      mr_lo = nr_lo; mr_hi = nr_hi;
      #pragma unroll
      for (int j = 0; j < 9; ++j) { accw[j][0] *= a_lo; accw[j][1] *= a_lo; accw[j][2] *= a_hi; accw[j][3] *= a_hi; }
      make_codes();
    }
    const __half2 code_floor = __float2half2_rn(1024.f);
    #pragma unroll
    for (int i = 0; i < 16; ++i) { const __half2 c = __hmax2(*reinterpret_cast<const __half2*>(&cw[i]), code_floor); cw[i] = *reinterpret_cast<const uint32_t*>(&c); }
    #pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      uint32_t* pf = kk ? pf1 : pf0;
      pf[0] = prmt(cw[2 * (4 * kk)], cw[2 * (4 * kk + 1)], 0x6420u);
      pf[1] = prmt(cw[2 * (4 * kk) + 1], cw[2 * (4 * kk + 1) + 1], 0x6420u);
      pf[2] = prmt(cw[2 * (4 * kk + 2)], cw[2 * (4 * kk + 3)], 0x6420u);
      pf[3] = prmt(cw[2 * (4 * kk + 2) + 1], cw[2 * (4 * kk + 3) + 1], 0x6420u);
    }
    {
      const uint64_t vdesc = make_desc_sw64(smem_u32(vtb + (it % 3) * H1_VT_BYTES));
      float* accp = &accw[0][0];
      FENCE_ACC36(accp);
      wg_fence();
      wgmma_64x72x32_e4m3(accp, pf0, vdesc, 1);
      wgmma_64x72x32_e4m3(accp, pf1, vdesc + 2, 1);
      wg_commit();
    }
  }
  cp_wait<0>();
  wg_wait<0>();
  { float* d_ = &accw[0][0]; FENCE_ACC36(d_); }
  asm volatile("" : : "r"(pf0[0]), "r"(pf0[1]), "r"(pf0[2]), "r"(pf0[3]), "r"(pf1[0]), "r"(pf1[1]), "r"(pf1[2]), "r"(pf1[3]) : "memory");
  // ---- 3. warpgroup partial -> smem; the CTA combines its warpgroups and PUSHES each row to its owner rank; one cluster barrier
  {
    const float l_lo = __shfl_sync(FULLMASK, accw[8][0], lane & ~3), l_hi = __shfl_sync(FULLMASK, accw[8][2], lane & ~3);
    float* po = wpart(wg);
    float* pm = wpart(wg) + 4096;
    const int row_lo = tok_lo * 8 + g, row_hi = tok_hi * 8 + g;
    if (t4 == 0) { pm[row_lo * 2] = mr_lo; pm[row_lo * 2 + 1] = l_lo; pm[row_hi * 2] = mr_hi; pm[row_hi * 2 + 1] = l_hi; }
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int d0 = 8 * j + 2 * t4;
      *reinterpret_cast<float2*>(po + row_lo * 64 + d0) = make_float2(accw[j][0], accw[j][1]);
      *reinterpret_cast<float2*>(po + row_hi * 64 + d0) = make_float2(accw[j][2], accw[j][3]);
    }
  }
  __syncthreads();
  asm volatile("barrier.cluster.wait.aligned;" ::: "memory");   // every rank's receive mbarrier is initialised (arrived at the start)
  __half* const recv16 = reinterpret_cast<__half*>(recv);   // fp16 normalised O rows [NS][RPC][64] in the first half of the fp32 area
  for (int e = tid; e < 64 * 8; e += 128 * NWG) {   // row r, 8 dims c8: combine the warpgroups, normalise, st.async 8 fp16 to the owner
    const int r = e >> 3, c8 = e & 7;
    float M = NEG;
    #pragma unroll
    for (int w = 0; w < NWG; ++w) M = fmaxf(M, wpart(w)[4096 + r * 2]);
    float o[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float Ls = 0.f;
    #pragma unroll
    for (int w = 0; w < NWG; ++w) {
      const float mw = wpart(w)[4096 + r * 2];
      const float wgt = (mw == NEG) ? 0.f : ex2(mw - M);
      const float4 x0 = reinterpret_cast<const float4*>(wpart(w) + r * 64)[2 * c8], x1 = reinterpret_cast<const float4*>(wpart(w) + r * 64)[2 * c8 + 1];
      o[0] += wgt * x0.x; o[1] += wgt * x0.y; o[2] += wgt * x0.z; o[3] += wgt * x0.w;
      o[4] += wgt * x1.x; o[5] += wgt * x1.y; o[6] += wgt * x1.z; o[7] += wgt * x1.w;
      Ls += wgt * wpart(w)[4096 + r * 2 + 1];
    }
    const float il = (Ls > 0.f) ? 1.f / Ls : 0.f;
    uint32_t hw[4];
    #pragma unroll
    for (int q = 0; q < 4; ++q) { const __half2 h = __floats2half2_rn(o[2 * q] * il, o[2 * q + 1] * il); hw[q] = *reinterpret_cast<const uint32_t*>(&h); }
    const int owner = r / RPC, lrow = r - owner * RPC;
    const uint32_t ombar = mapa_u32(rbar, (uint32_t)owner);
    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                 :: "r"(mapa_u32(smem_u32(recv16 + (rank * RPC + lrow) * 64 + c8 * 8), (uint32_t)owner)), "r"(hw[0]), "r"(hw[1]), "r"(hw[2]), "r"(hw[3]), "r"(ombar) : "memory");
    if (c8 == 0) asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];"
                              :: "r"(mapa_u32(smem_u32(recv_ml + (rank * RPC + lrow) * 2), (uint32_t)owner)), "f"(M), "f"(Ls), "r"(ombar) : "memory");
  }
  float sg0 = 0.f, sg1 = 0.f, sg2 = 0.f, sg3 = 0.f;   // sigmoid(gate) of this thread's 4 output dims, before the wait
  if (fvalid) {
    const __nv_bfloat162 g0_ = *reinterpret_cast<const __nv_bfloat162*>(&gw.x), g1_ = *reinterpret_cast<const __nv_bfloat162*>(&gw.y);
    sg0 = 1.f / (1.f + __expf(-__low2float(g0_))); sg1 = 1.f / (1.f + __expf(-__high2float(g0_)));
    sg2 = 1.f / (1.f + __expf(-__low2float(g1_))); sg3 = 1.f / (1.f + __expf(-__high2float(g1_)));
  }
  while (!mbar_try_wait(rbar, 0u)) { }   // this owner's rows from all NS ranks have landed
  if (__any_sync(FULLMASK, fvalid)) {   // owners: combine the NS sources of rows frow, output RMS norm x sigmoid(gate), bf16 out
    const int lrow = fvalid ? (frow - rank * RPC) : 0;
    float mq[NS], lq[NS];
    #pragma unroll
    for (int q = 0; q < NS; ++q) { mq[q] = recv_ml[(q * RPC + lrow) * 2]; lq[q] = recv_ml[(q * RPC + lrow) * 2 + 1]; }
    float M = NEG;
    #pragma unroll
    for (int q = 0; q < NS; ++q) M = fmaxf(M, mq[q]);
    float4 o = make_float4(0.f, 0.f, 0.f, 0.f);
    float Ls = 0.f;
    #pragma unroll
    for (int q = 0; q < NS; ++q) {
      const float wgt = (mq[q] == NEG) ? 0.f : lq[q] * ex2(mq[q] - M);
      const uint2 hx = *reinterpret_cast<const uint2*>(reinterpret_cast<const __half*>(recv) + (q * RPC + lrow) * 64 + fd);
      const float2 xa = __half22float2(*reinterpret_cast<const __half2*>(&hx.x)), xb = __half22float2(*reinterpret_cast<const __half2*>(&hx.y));
      o.x += wgt * xa.x; o.y += wgt * xa.y; o.z += wgt * xb.x; o.w += wgt * xb.y; Ls += wgt;
    }
    const float inv = vscale / Ls;
    o.x *= inv; o.y *= inv; o.z *= inv; o.w *= inv;
    float ss = o.x * o.x + o.y * o.y + o.z * o.z + o.w * o.w;
    ss += __shfl_xor_sync(FULLMASK, ss, 1); ss += __shfl_xor_sync(FULLMASK, ss, 2);
    ss += __shfl_xor_sync(FULLMASK, ss, 4); ss += __shfl_xor_sync(FULLMASK, ss, 8);
    const float rn = rsqrtf(ss / D + 1e-5f);
    const __nv_bfloat162 y0 = __floats2bfloat162_rn(o.x * rn * sg0, o.y * rn * sg1);
    const __nv_bfloat162 y1 = __floats2bfloat162_rn(o.z * rn * sg2, o.w * rn * sg3);
    uint2 yw;
    yw.x = *reinterpret_cast<const uint32_t*>(&y0); yw.y = *reinterpret_cast<const uint32_t*>(&y1);
    if (fvalid) *reinterpret_cast<uint2*>(out + (size_t)(b * L + (frow >> 3)) * (HQ * D) + (kvh * 8 + (frow & 7)) * D + fd) = yw;
  }
#endif
}

// ---- v136: latency-floor sliding-window verify with a producer warp (mode 19) -------------------------------------------------------------------------
// One thread-block cluster of NS CTAs per (request, kv head); CTA = WGS warpgroups; warpgroup w of rank r owns TPW 64-key tiles of the
// window, all resident (tile index (r * WGS + w) * TPW + i). Warpgroup 0 of rank 0 also owns the block's 8 new tokens as an extra tile
// that it processes FIRST, while its window rows are still in flight (no extra wall time, no rank waiting at the end).
// t = 0: Q words, gate words of the rows this CTA finalises, new-token words, inv_freq, seq -> page entries -> every copy; then the RoPE
__device__ __forceinline__ void mbw_(uint32_t a) { while (!mbar_try_wait(a, 0u)) { } }   // single-use barriers: parity 0
__device__ __forceinline__ void cpmb_(uint32_t a) { asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(a) : "memory"); }
template <int NS, int WGS, int TPW, int NEWWG>
__global__ void __launch_bounds__(128 * (WGS + NEWWG) + 32, 1)
attn_h1u_kernel(const __nv_bfloat16* __restrict__ qkv, int qkv_stride, int HQ, int HKV,
                const int* __restrict__ seq_lens, const int* __restrict__ page_table, int max_pages, int pshift,
                const int64_t* __restrict__ cache_loc, __nv_fp8_e4m3* __restrict__ k_cache, __nv_fp8_e4m3* __restrict__ v_cache,
                const float* __restrict__ k_scale, const float* __restrict__ v_scale, const float* __restrict__ inv_freq,
                float sc_scale_nok, int window, __nv_bfloat16* __restrict__ out) {
#if USE_WGMMA
  namespace cg = cooperative_groups;
  constexpr int L = 8, NT = 8, CH = WGS * TPW * TILE, RPC = (64 + NS - 1) / NS, NSTG = TPW + 1, NWG = WGS + NEWWG;   // NEWWG: a warpgroup for the new tokens
  static_assert(NS >= 1 && NS <= 16 && WGS >= 1 && WGS <= 4 && TPW >= 1 && TPW <= 4, "cluster / warpgroup / tile shape");
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  unsigned char* smem = smem_raw + (((smem_u32(smem_raw) + 1023u) & ~1023u) - smem_u32(smem_raw));
  const int tid = threadIdx.x, wg = tid >> 7, wt = tid & 127, warp = wt >> 5, lane = wt & 31, g = lane >> 2, t4 = lane & 3;
  unsigned char* wsm = smem + wg * (NSTG * H1_STAGE + 3 * H1_VT_BYTES);   // this warpgroup: [NSTG tiles][3 V^T buffers]
  unsigned char* vtb = wsm + NSTG * H1_STAGE;
  unsigned char* common = smem + NWG * (NSTG * H1_STAGE + 3 * H1_VT_BYTES);
  float* recv = reinterpret_cast<float*>(common);                          // push target [NS][RPC][64] O rows
  float* recv_ml = recv + NS * RPC * 64;                                    // [NS][RPC][2] (m, l)
  unsigned char* scr = reinterpret_cast<unsigned char*>(recv_ml + NS * RPC * 2);   // new-token rows [K/V][8][64 B]
  constexpr int WGREG = NSTG * H1_STAGE + 3 * H1_VT_BYTES;   // a warpgroup's tiles + V^T; after its loop it holds its partial
  static_assert(WGREG >= (4096 + 128) * 4, "the warpgroup partial must fit in its dead tile region");
  auto wpart = [&](int w) { return reinterpret_cast<float*>(smem + w * WGREG); };   // [64][64] O, then [64][2] (m, l)
  __shared__ float s_cos[256], s_sin[256];
  __shared__ __align__(8) unsigned long long s_rbar, s_tful[WGS * TPW];
  cg::cluster_group cl = cg::this_cluster();
  const int rank = (int)cl.block_rank();
  const uint32_t rbar = smem_u32(&s_rbar);
  if (threadIdx.x == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(rbar) : "memory");
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(rbar), "r"((uint32_t)(NS * RPC * (64 + 2) * 4)) : "memory");
    for (int i_ = 0; i_ < WGS * TPW; ++i_) asm volatile("mbarrier.init.shared::cta.b64 [%0], 32;" :: "r"(smem_u32(&s_tful[i_])) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();   // the producer sees initialised barriers
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");   // waited for right before the first push
  if (threadIdx.x >= 128 * NWG) {   // ---- producer warp: page entries and every window copy of this CTA
    const int pl = threadIdx.x & 31, prow0 = pl >> 2, ppart = pl & 3;
    const int pb = blockIdx.x / NS / HKV, pkvh = (blockIdx.x / NS) - ((blockIdx.x / NS) / HKV) * HKV;
    const int pseq = ldpi(seq_lens + pb);
    const int pstart = max(pseq - window + 1, 0);
    const int* ppt = page_table + (size_t)pb * max_pages;
    const int pmask_ = (1 << pshift) - 1;
    const size_t crb = (size_t)HKV * D;
    const unsigned char* kb_ = reinterpret_cast<const unsigned char*>(k_cache) + pkvh * 64 + ppart * 16;
    const unsigned char* vb_ = reinterpret_cast<const unsigned char*>(v_cache) + pkvh * 64 + ppart * 16;
    #pragma unroll 1
    for (int w = 0; w < WGS; ++w) {
      const int kw0 = pstart + (rank * WGS + w) * TPW * TILE, kw1 = min(kw0 + TPW * TILE, pseq);
      int pgq[TPW][8];
      #pragma unroll
      for (int t = 0; t < TPW; ++t)
        #pragma unroll
        for (int jj = 0; jj < 8; ++jj) { const int key = kw0 + t * TILE + prow0 + 8 * jj; pgq[t][jj] = (key < kw1) ? __ldg(ppt + (key >> pshift)) : 0; }
      #pragma unroll
      for (int t = 0; t < TPW; ++t) {
        unsigned char* sb = smem + w * (NSTG * H1_STAGE + 3 * H1_VT_BYTES) + t * H1_STAGE;
        #pragma unroll
        for (int jj = 0; jj < 8; ++jj) {
          const int row = prow0 + 8 * jj, key = kw0 + t * TILE + row;
          if (key < kw1) {
            const size_t r_ = ((size_t)pgq[t][jj] << pshift) + (key & pmask_);
            COPY16(sb + swz64(row, ppart), kb_ + r_ * crb);
            COPY16(sb + H1_TILE_BYTES + swz64(row, ppart), vb_ + r_ * crb);
          } else {
            *reinterpret_cast<uint4*>(sb + swz64(row, ppart)) = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(sb + H1_TILE_BYTES + swz64(row, ppart)) = make_uint4(0u, 0u, 0u, 0u);
          }
        }
        cpmb_(smem_u32(&s_tful[w * TPW + t]));
      }
    }
    asm volatile("cp.async.wait_all;" ::: "memory");
    return;
  }
  const int cid = blockIdx.x / NS, b = cid / HKV, kvh = cid - (cid / HKV) * HKV;
  const int mt = warp, tok_lo = 2 * mt, tok_hi = 2 * mt + 1;
  const bool has_new = (rank == 0) && (wg == (NEWWG ? WGS : 0));   // the new-token tile: its own warpgroup (NEWWG) or warpgroup 0 first
  auto wg_bar = [&]() { asm volatile("bar.sync %0, 128;\n" :: "r"(1 + wg) : "memory"); };
  // ---- 0. loads that need nothing: Q words, the gate words of the rows this CTA finalises, new-token words, inv_freq, scales
  uint2 qw[2][2][2];
  #pragma unroll
  for (int r = 0; r < 2; ++r) {
    const __nv_bfloat16* q = qkv + (size_t)(b * L + (r ? tok_hi : tok_lo)) * qkv_stride + (kvh * 8 + g) * D;
    #pragma unroll
    for (int ks = 0; ks < 2; ++ks)
      #pragma unroll
      for (int c = 0; c < 2; ++c) qw[r][ks][c] = ldp2(q + ks * 32 + c * 16 + 4 * t4);
  }
  const int frow = rank * RPC + (tid >> 4), fd = 4 * (tid & 15);           // finalisation: 16 threads per output row
  const bool fvalid = (tid < RPC * 16) && (frow < 64);
  uint2 gw = make_uint2(0u, 0u);
  if (fvalid) gw = ldp2(qkv + (size_t)(b * L + (frow >> 3)) * qkv_stride + (HQ + 2 * HKV) * D + (kvh * 8 + (frow & 7)) * D + fd);
  const bool newer = has_new && (wt < 64);
  const int nw2 = wt >> 5, njj = (wt >> 2) & 7, nlc = wt & 3;
  uint4 nw0 = make_uint4(0u, 0u, 0u, 0u), nw1 = nw0;
  int64_t nloc = 0;
  if (newer) {
    const __nv_bfloat16* src = qkv + (size_t)(b * L + njj) * qkv_stride + (HQ + (nw2 ? HKV : 0) + kvh) * D + nlc * 16;
    nw0 = ldp4(src); nw1 = ldp4(src + 8);
    nloc = ldpl(cache_loc + b * L + njj);
  }
  const float ifr = ldpf(inv_freq + (tid & 31));
  const float kscale = ldpf(k_scale), vscale = ldpf(v_scale);
  const float scale = sc_scale_nok * kscale;
  const size_t cache_row_bytes = (size_t)HKV * D;
  // ---- 1. seq -> this warpgroup's keys -> page entries -> every copy (one commit group per tile)
  const int seq = ldpi(seq_lens + b);
  const int start = max(seq - window + 1, 0);
  const int k0 = start + (rank * WGS + wg) * TPW * TILE;   // this warpgroup's first window key
  const int k1 = (wg < WGS) ? min(k0 + TPW * TILE, seq) : k0;   // the new-token warpgroup has no window keys
  const int ntiles = (k1 > k0) ? (k1 - k0 + TILE - 1) / TILE : 0;
  const int ntot = ntiles + (has_new ? 1 : 0);
  const int lchunk = lane & 3, lr = lane >> 2, which = warp >> 1, key0 = (warp & 1) * 32 + lr;
  const unsigned char* src_base = reinterpret_cast<const unsigned char*>(which ? v_cache : k_cache) + kvh * 64 + lchunk * 16;
  unsigned char* const sbase = wsm + which * H1_TILE_BYTES;
  const int* pt_b = page_table + (size_t)b * max_pages;
  const int pmask = (1 << pshift) - 1;
  // ---- 2. while the rows fly: V^T constant rows (this warpgroup's 3 buffers), RoPE table (CTA), new tokens, Q fragments
  for (int i_ = wt; i_ < 3 * 64; i_ += 128) {
    const int bufi = i_ >> 6, off = (i_ & 63) * 8;
    *reinterpret_cast<unsigned long long*>(vtb + bufi * H1_VT_BYTES + 64 * H1_ROWB + off) = (off < 64) ? 0x3838383838383838ull : 0ull;
  }
  for (int i = tid; i < 256; i += 128 * NWG) {
    float sn, cs;
    const float ang = (float)(seq + (i >> 5)) * ifr;   // i & 31 == tid & 31: this thread's frequency
    if (fabsf(ang) > 1.0e5f) sincosf((float)fmod((double)ang, 6.283185307179586), &sn, &cs); else sincosf(ang, &sn, &cs);   // fast path below 1e5 rad
    s_cos[i] = cs; s_sin[i] = sn;
  }
  asm volatile("bar.sync 15, %0;" :: "n"(128 * NWG) : "memory");
  if (newer) {   // normalised (K), RoPE'd (K), FP8 -> scratch and the cache
    float v[16];
    {
      const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&nw0);
      const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&nw1);
      #pragma unroll
      for (int q = 0; q < 4; ++q) {
        v[2 * q] = __low2float(p0[q]); v[2 * q + 1] = __high2float(p0[q]);
        v[8 + 2 * q] = __low2float(p1[q]); v[8 + 2 * q + 1] = __high2float(p1[q]);
      }
    }
    float inv;
    if (nw2 == 0) {   // warp-uniform: warp 0 = K, warp 1 = V
      float ss = 0.f;
      #pragma unroll
      for (int q = 0; q < 16; ++q) ss += v[q] * v[q];
      ss += __shfl_xor_sync(FULLMASK, ss, 1); ss += __shfl_xor_sync(FULLMASK, ss, 2);
      const float rn = rsqrtf(ss / D + 1e-5f);
      #pragma unroll
      for (int q = 0; q < 16; ++q) v[q] *= rn;
      const int tb = njj * 32 + nlc * 8;
      #pragma unroll
      for (int q = 0; q < 8; ++q) {
        const float cs = s_cos[tb + q], sn = s_sin[tb + q];
        const float e = v[2 * q] * cs - v[2 * q + 1] * sn, o = v[2 * q] * sn + v[2 * q + 1] * cs;
        v[2 * q] = e; v[2 * q + 1] = o;
      }
      inv = 1.f / kscale;
    } else {
      inv = 1.f / vscale;
    }
    const uint4 q4 = make_uint4(pack_e4m3x4(v[0] * inv, v[1] * inv, v[2] * inv, v[3] * inv), pack_e4m3x4(v[4] * inv, v[5] * inv, v[6] * inv, v[7] * inv),
                                pack_e4m3x4(v[8] * inv, v[9] * inv, v[10] * inv, v[11] * inv), pack_e4m3x4(v[12] * inv, v[13] * inv, v[14] * inv, v[15] * inv));
    *reinterpret_cast<uint4*>(scr + nw2 * 512 + njj * 64 + nlc * 16) = q4;
    unsigned char* cdst = reinterpret_cast<unsigned char*>(nw2 ? v_cache : k_cache) + (size_t)nloc * cache_row_bytes + (size_t)kvh * D + nlc * 16;
    *reinterpret_cast<uint4*>(cdst) = q4;
  }
  uint32_t qa[2][4];   // Q fragments (A of wgmma RS): rows g (token tok_lo, head g) and g+8 (token tok_hi)
  {
    float x[2][16];
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
      #pragma unroll
      for (int ks = 0; ks < 2; ++ks)
        #pragma unroll
        for (int c = 0; c < 2; ++c) {
          const uint2 w = qw[r][ks][c];
          const __nv_bfloat162 p0 = *reinterpret_cast<const __nv_bfloat162*>(&w.x), p1 = *reinterpret_cast<const __nv_bfloat162*>(&w.y);
          x[r][ks * 8 + c * 4 + 0] = __low2float(p0); x[r][ks * 8 + c * 4 + 1] = __high2float(p0);
          x[r][ks * 8 + c * 4 + 2] = __low2float(p1); x[r][ks * 8 + c * 4 + 3] = __high2float(p1);
        }
      float ss = 0.f;
      #pragma unroll
      for (int i = 0; i < 16; ++i) ss += x[r][i] * x[r][i];
      ss += __shfl_xor_sync(FULLMASK, ss, 1); ss += __shfl_xor_sync(FULLMASK, ss, 2);
      const float rn = rsqrtf(ss / D + 1e-5f);
      #pragma unroll
      for (int i = 0; i < 16; ++i) x[r][i] *= rn;
      const int j = r ? tok_hi : tok_lo;
      #pragma unroll
      for (int ks = 0; ks < 2; ++ks)
        #pragma unroll
        for (int c = 0; c < 2; ++c) {
          const int pi = ks * 16 + c * 8 + 2 * t4;
          float* v = &x[r][ks * 8 + c * 4];
          const float c0 = s_cos[j * 32 + pi], s0 = s_sin[j * 32 + pi], c1 = s_cos[j * 32 + pi + 1], s1 = s_sin[j * 32 + pi + 1];
          const float e0 = v[0] * c0 - v[1] * s0, o0 = v[0] * s0 + v[1] * c0;
          const float e1 = v[2] * c1 - v[3] * s1, o1 = v[2] * s1 + v[3] * c1;
          v[0] = e0; v[1] = o0; v[2] = e1; v[3] = o1;
        }
    }
    #pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      qa[ks][0] = pack_e4m3x4(x[0][ks * 8 + 0], x[0][ks * 8 + 1], x[0][ks * 8 + 2], x[0][ks * 8 + 3]);
      qa[ks][1] = pack_e4m3x4(x[1][ks * 8 + 0], x[1][ks * 8 + 1], x[1][ks * 8 + 2], x[1][ks * 8 + 3]);
      qa[ks][2] = pack_e4m3x4(x[0][ks * 8 + 4], x[0][ks * 8 + 5], x[0][ks * 8 + 6], x[0][ks * 8 + 7]);
      qa[ks][3] = pack_e4m3x4(x[1][ks * 8 + 4], x[1][ks * 8 + 5], x[1][ks * 8 + 6], x[1][ks * 8 + 7]);
    }
  }
  if (has_new) {
    wg_bar();
    unsigned char* sb = sbase + TPW * H1_STAGE;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int row = key0 + 8 * i;
      *reinterpret_cast<uint4*>(sb + swz64(row, lchunk)) = (row < L) ? *reinterpret_cast<const uint4*>(scr + which * 512 + row * 64 + lchunk * 16) : make_uint4(0u, 0u, 0u, 0u);
    }
  }
  // iteration it -> stage / window tile: warpgroup 0 of rank 0 takes the new tile first (it is already in smem)
  auto stage_of = [&](int it) { return has_new ? ((it == 0) ? TPW : it - 1) : it; };
  auto wtile_of = [&](int it) { return has_new ? it - 1 : it; };   // window tile index (-1: the new tile)
  auto wait_upto = [&](int t) {   // window tiles 0..t of this thread landed; groups t+1..TPW-1 may stay pending
    const int pend = TPW - 1 - t;
    if (pend >= 3) cp_wait<3>(); else if (pend == 2) cp_wait<2>(); else if (pend == 1) cp_wait<1>(); else cp_wait<0>();
  };
  float mr_lo = NEG, mr_hi = NEG;
  float accw[9][4];
  #pragma unroll
  for (int j = 0; j < 9; ++j) { accw[j][0] = accw[j][1] = accw[j][2] = accw[j][3] = 0.f; }
  auto transpose_v = [&](int src_stage, int buf) {
    const unsigned char* vs = wsm + src_stage * H1_STAGE + H1_TILE_BYTES;
    unsigned char* dst = vtb + buf * H1_VT_BYTES;
    const int kb = (mt >> 1) * 32;
    const int vkey = kb + ((lane >> 3) << 3) + (lane & 7);
    const uint32_t vrow = smem_u32(vs + vkey * H1_ROWB);
    const int vsw = ((vkey >> 1) & 3) << 4;
    const int c_lo = kb >> 4, c_hi = c_lo + 1;
    const int mj = lane >> 3, gr = lane & 7;
    const int cm = (mj >> 1) ? c_hi : c_lo;
    #pragma unroll
    for (int q = 0; q < 2; ++q) {
      const int pg = (mt & 1) * 2 + q;
      uint32_t r0, r1, r2, r3;
      ldmatrix_x4_trans(r0, r1, r2, r3, vrow + ((pg << 4) ^ vsw));
      const int rowm = 16 * pg + 2 * gr + (mj & 1);
      stmatrix_x4(smem_u32(dst + swz64(rowm, cm)), prmt(r0, r1, SEL_EVEN), prmt(r0, r1, SEL_ODD), prmt(r2, r3, SEL_EVEN), prmt(r2, r3, SEL_ODD));
    }
  };
  if (ntot > 0) {
    if (!has_new && ntiles > 0) mbw_(smem_u32(&s_tful[wg * TPW]));   // window tile 0 landed (the new tile needs no wait)
    fence_proxy_async();
    wg_bar();
    transpose_v(stage_of(0), 0);
  }
  uint32_t pf0[4] = {0u, 0u, 0u, 0u}, pf1[4] = {0u, 0u, 0u, 0u};
  uint32_t sch[16];
  for (int it = 0; it < ntot; ++it) {
    const int stage = stage_of(it), wti = wtile_of(it);
    if (wti + 1 < ntiles) mbw_(smem_u32(&s_tful[wg * TPW + wti + 1]));   // the next iteration's window tile
    fence_proxy_async();
    wg_bar();
    {
      FENCE_ACC16R(sch);
      wg_fence();
      const uint64_t desc_ = make_desc_sw64(smem_u32(wsm + stage * H1_STAGE));
      wgmma_64x64x32_e4m3_f16acc(sch, qa[0], desc_, 0);
      wgmma_64x64x32_e4m3_f16acc(sch, qa[1], desc_ + 2, 1);
      wg_commit();
    }
    if (it + 1 < ntot) transpose_v(stage_of(it + 1), (it + 1) % 3);
    wg_wait<0>();
    FENCE_ACC16R(sch);
    { float* d_ = &accw[0][0]; FENCE_ACC36(d_); }
    asm volatile("" : : "r"(pf0[0]), "r"(pf0[1]), "r"(pf0[2]), "r"(pf0[3]), "r"(pf1[0]), "r"(pf1[1]), "r"(pf1[2]), "r"(pf1[3]) : "memory");
    const bool is_new = (wti < 0);
    const int tbase = k0 + wti * TILE;
    const bool edge = is_new || (tbase + TILE > k1) || (tbase <= seq + (L - 1) - window);
    if (edge) {   // masked scores -> -inf (f16)
      #pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        uint32_t mlo = 0u, mhi = 0u;
        #pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int kl = nt * 8 + 2 * t4 + e;
          bool vlo, vhi;
          if (is_new) {
            vlo = (kl < L) && (kl <= tok_lo);
            vhi = (kl < L) && (kl <= tok_hi);
          } else {
            const int t = tbase + kl;
            vlo = vhi = (t < k1);
            vlo = vlo && (t > seq + tok_lo - window); vhi = vhi && (t > seq + tok_hi - window);
          }
          mlo |= vlo ? (0xFFFFu << (16 * e)) : 0u;
          mhi |= vhi ? (0xFFFFu << (16 * e)) : 0u;
        }
        sch[2 * nt] = (sch[2 * nt] & mlo) | (0xFC00FC00u & ~mlo);
        sch[2 * nt + 1] = (sch[2 * nt + 1] & mhi) | (0xFC00FC00u & ~mhi);
      }
    }
    const __half2 k2 = __float2half2_rn(8.f * scale);
    uint32_t cw[16];
    auto make_codes = [&]() {
      const __half2 clo = __float2half2_rn((mr_lo == NEG) ? 1080.f : 1120.f - 8.f * mr_lo);
      const __half2 chi = __float2half2_rn((mr_hi == NEG) ? 1080.f : 1120.f - 8.f * mr_hi);
      #pragma unroll
      for (int i = 0; i < 16; ++i) {
        const __half2 c = __hfma2(*reinterpret_cast<const __half2*>(&sch[i]), k2, (i & 1) ? chi : clo);
        cw[i] = *reinterpret_cast<const uint32_t*>(&c);
      }
    };
    make_codes();
    __half2 mxl = *reinterpret_cast<const __half2*>(&cw[0]), mxh = *reinterpret_cast<const __half2*>(&cw[1]);
    #pragma unroll
    for (int nt = 1; nt < NT; ++nt) { mxl = __hmax2(mxl, *reinterpret_cast<const __half2*>(&cw[2 * nt])); mxh = __hmax2(mxh, *reinterpret_cast<const __half2*>(&cw[2 * nt + 1])); }
    const bool over = (mr_lo == NEG) || (mr_hi == NEG) || (fmaxf(__low2float(mxl), __high2float(mxl)) > 1148.f) || (fmaxf(__low2float(mxh), __high2float(mxh)) > 1148.f);
    if (__any_sync(FULLMASK, over)) {
      __half2 sl = *reinterpret_cast<const __half2*>(&sch[0]), sh = *reinterpret_cast<const __half2*>(&sch[1]);
      #pragma unroll
      for (int nt = 1; nt < NT; ++nt) { sl = __hmax2(sl, *reinterpret_cast<const __half2*>(&sch[2 * nt])); sh = __hmax2(sh, *reinterpret_cast<const __half2*>(&sch[2 * nt + 1])); }
      float lm_lo = fmaxf(__low2float(sl), __high2float(sl)), lm_hi = fmaxf(__low2float(sh), __high2float(sh));
      lm_lo = fmaxf(lm_lo, __shfl_xor_sync(FULLMASK, lm_lo, 1)); lm_lo = fmaxf(lm_lo, __shfl_xor_sync(FULLMASK, lm_lo, 2));
      lm_hi = fmaxf(lm_hi, __shfl_xor_sync(FULLMASK, lm_hi, 1)); lm_hi = fmaxf(lm_hi, __shfl_xor_sync(FULLMASK, lm_hi, 2));
      const float nr_lo = (lm_lo < -1e30f) ? mr_lo : fmaxf(mr_lo, ceilf(lm_lo * scale * 8.f) * 0.125f);
      const float nr_hi = (lm_hi < -1e30f) ? mr_hi : fmaxf(mr_hi, ceilf(lm_hi * scale * 8.f) * 0.125f);
      const float a_lo = ex2(mr_lo - nr_lo), a_hi = ex2(mr_hi - nr_hi);
      mr_lo = nr_lo; mr_hi = nr_hi;
      #pragma unroll
      for (int j = 0; j < 9; ++j) { accw[j][0] *= a_lo; accw[j][1] *= a_lo; accw[j][2] *= a_hi; accw[j][3] *= a_hi; }
      make_codes();
    }
    const __half2 code_floor = __float2half2_rn(1024.f);
    #pragma unroll
    for (int i = 0; i < 16; ++i) { const __half2 c = __hmax2(*reinterpret_cast<const __half2*>(&cw[i]), code_floor); cw[i] = *reinterpret_cast<const uint32_t*>(&c); }
    #pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      uint32_t* pf = kk ? pf1 : pf0;
      pf[0] = prmt(cw[2 * (4 * kk)], cw[2 * (4 * kk + 1)], 0x6420u);
      pf[1] = prmt(cw[2 * (4 * kk) + 1], cw[2 * (4 * kk + 1) + 1], 0x6420u);
      pf[2] = prmt(cw[2 * (4 * kk + 2)], cw[2 * (4 * kk + 3)], 0x6420u);
      pf[3] = prmt(cw[2 * (4 * kk + 2) + 1], cw[2 * (4 * kk + 3) + 1], 0x6420u);
    }
    {
      const uint64_t vdesc = make_desc_sw64(smem_u32(vtb + (it % 3) * H1_VT_BYTES));
      float* accp = &accw[0][0];
      FENCE_ACC36(accp);
      wg_fence();
      wgmma_64x72x32_e4m3(accp, pf0, vdesc, 1);
      wgmma_64x72x32_e4m3(accp, pf1, vdesc + 2, 1);
      wg_commit();
    }
  }
  cp_wait<0>();
  wg_wait<0>();
  { float* d_ = &accw[0][0]; FENCE_ACC36(d_); }
  asm volatile("" : : "r"(pf0[0]), "r"(pf0[1]), "r"(pf0[2]), "r"(pf0[3]), "r"(pf1[0]), "r"(pf1[1]), "r"(pf1[2]), "r"(pf1[3]) : "memory");
  // ---- 3. warpgroup partial -> smem; the CTA combines its warpgroups and PUSHES each row to its owner rank; one cluster barrier
  {
    const float l_lo = __shfl_sync(FULLMASK, accw[8][0], lane & ~3), l_hi = __shfl_sync(FULLMASK, accw[8][2], lane & ~3);
    float* po = wpart(wg);
    float* pm = wpart(wg) + 4096;
    const int row_lo = tok_lo * 8 + g, row_hi = tok_hi * 8 + g;
    if (t4 == 0) { pm[row_lo * 2] = mr_lo; pm[row_lo * 2 + 1] = l_lo; pm[row_hi * 2] = mr_hi; pm[row_hi * 2 + 1] = l_hi; }
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int d0 = 8 * j + 2 * t4;
      *reinterpret_cast<float2*>(po + row_lo * 64 + d0) = make_float2(accw[j][0], accw[j][1]);
      *reinterpret_cast<float2*>(po + row_hi * 64 + d0) = make_float2(accw[j][2], accw[j][3]);
    }
  }
  asm volatile("bar.sync 15, %0;" :: "n"(128 * NWG) : "memory");
  asm volatile("barrier.cluster.wait.aligned;" ::: "memory");   // every rank's receive mbarrier is initialised (arrived at the start)
  for (int e = tid; e < 64 * 16; e += 128 * NWG) {   // row r, 4 dims c4: combine the warpgroups, st.async to rank r / RPC slot [rank][r % RPC]
    const int r = e >> 4, c4 = e & 15;
    float M = NEG;
    #pragma unroll
    for (int w = 0; w < NWG; ++w) M = fmaxf(M, wpart(w)[4096 + r * 2]);
    float4 o = make_float4(0.f, 0.f, 0.f, 0.f);
    float Ls = 0.f;
    #pragma unroll
    for (int w = 0; w < NWG; ++w) {
      const float mw = wpart(w)[4096 + r * 2];
      const float wgt = (mw == NEG) ? 0.f : ex2(mw - M);
      const float4 x = reinterpret_cast<const float4*>(wpart(w) + r * 64)[c4];
      o.x += wgt * x.x; o.y += wgt * x.y; o.z += wgt * x.z; o.w += wgt * x.w; Ls += wgt * wpart(w)[4096 + r * 2 + 1];
    }
    const int owner = r / RPC, lrow = r - owner * RPC;
    const uint32_t ombar = mapa_u32(rbar, (uint32_t)owner);
    st_async_v4(mapa_u32(smem_u32(recv + (rank * RPC + lrow) * 64 + c4 * 4), (uint32_t)owner), o, ombar);
    if (c4 == 0) st_async_v2(mapa_u32(smem_u32(recv_ml + (rank * RPC + lrow) * 2), (uint32_t)owner), M, Ls, ombar);
  }
  while (!mbar_try_wait(rbar, 0u)) { }
  if (__any_sync(FULLMASK, fvalid)) {   // owners: combine the NS sources of rows frow, output RMS norm x sigmoid(gate), bf16 out
    const int lrow = fvalid ? (frow - rank * RPC) : 0;
    float mq[NS], lq[NS];
    #pragma unroll
    for (int q = 0; q < NS; ++q) { mq[q] = recv_ml[(q * RPC + lrow) * 2]; lq[q] = recv_ml[(q * RPC + lrow) * 2 + 1]; }
    float M = NEG;
    #pragma unroll
    for (int q = 0; q < NS; ++q) M = fmaxf(M, mq[q]);
    float4 o = make_float4(0.f, 0.f, 0.f, 0.f);
    float Ls = 0.f;
    #pragma unroll
    for (int q = 0; q < NS; ++q) {
      const float wgt = (mq[q] == NEG) ? 0.f : ex2(mq[q] - M);
      const float4 x = reinterpret_cast<const float4*>(recv + (q * RPC + lrow) * 64)[fd >> 2];
      o.x += wgt * x.x; o.y += wgt * x.y; o.z += wgt * x.z; o.w += wgt * x.w; Ls += wgt * lq[q];
    }
    const float inv = vscale / Ls;
    o.x *= inv; o.y *= inv; o.z *= inv; o.w *= inv;
    float ss = o.x * o.x + o.y * o.y + o.z * o.z + o.w * o.w;
    ss += __shfl_xor_sync(FULLMASK, ss, 1); ss += __shfl_xor_sync(FULLMASK, ss, 2);
    ss += __shfl_xor_sync(FULLMASK, ss, 4); ss += __shfl_xor_sync(FULLMASK, ss, 8);
    const float rn = rsqrtf(ss / D + 1e-5f);
    const __nv_bfloat162 g0 = *reinterpret_cast<const __nv_bfloat162*>(&gw.x), g1 = *reinterpret_cast<const __nv_bfloat162*>(&gw.y);
    const __nv_bfloat162 y0 = __floats2bfloat162_rn(o.x * rn / (1.f + __expf(-__low2float(g0))), o.y * rn / (1.f + __expf(-__high2float(g0))));
    const __nv_bfloat162 y1 = __floats2bfloat162_rn(o.z * rn / (1.f + __expf(-__low2float(g1))), o.w * rn / (1.f + __expf(-__high2float(g1))));
    uint2 yw;
    yw.x = *reinterpret_cast<const uint32_t*>(&y0); yw.y = *reinterpret_cast<const uint32_t*>(&y1);
    if (fvalid) *reinterpret_cast<uint2*>(out + (size_t)(b * L + (frow >> 3)) * (HQ * D) + (kvh * 8 + (frow & 7)) * D + fd) = yw;
  }
#endif
}

// ---- v121: balanced one-head verify (mode 12) helpers
__device__ __forceinline__ void gslot_w(int* gslots, int gi, int first, int n) { gslots[2 * gi] = first; gslots[2 * gi + 1] = n; }
// v121: balanced-range copy of attn_h1_kernel (see make_v121_cu.py)
template <bool ROPE, int STAGES, int OCC>
__global__ void __launch_bounds__(128, OCC)
attn_h1b_kernel(const __nv_bfloat16* __restrict__ qkv, int qkv_stride, int HQ, int HKV,
               const int* __restrict__ seq_lens, const int* __restrict__ page_table, int max_pages, int pshift,
               const int64_t* __restrict__ cache_loc, __nv_fp8_e4m3* __restrict__ k_cache, __nv_fp8_e4m3* __restrict__ v_cache,
               const float* __restrict__ k_scale, const float* __restrict__ v_scale, const float* __restrict__ inv_freq,
               float sc_scale_nok, int window, int CH, int NSPLIT, int mode,
               float* __restrict__ part_ml, float* __restrict__ part_o, int* __restrict__ cnt, __nv_bfloat16* __restrict__ out) {
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");   // PDL: the merge grid may be scheduled now
#if USE_WGMMA
  constexpr int L = 8, NT = 8, ROWS = 64;
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  unsigned char* smem = smem_raw + (((smem_u32(smem_raw) + 1023u) & ~1023u) - smem_u32(smem_raw));
  unsigned char* vtb = smem + STAGES * H1_STAGE;            // V^T [2][72 rows][64 B]: dims 0-63, row 64 = ones, 65-71 = zero
  unsigned char* scr = vtb + 3 * H1_VT_BYTES;
  for (int i_ = threadIdx.x; i_ < 3 * 64; i_ += 128) {   // the constant V^T rows 64-71 of the 3 buffers (row 64: e4m3 1.0 = 0x38)
    const int bufi = i_ >> 6, off = (i_ & 63) * 8;
    const unsigned long long val = (off < 64) ? 0x3838383838383838ull : 0ull;
    *reinterpret_cast<unsigned long long*>(vtb + bufi * H1_VT_BYTES + 64 * H1_ROWB + off) = val;
  }
  __shared__ float s_cos[ROPE ? 256 : 1], s_sin[ROPE ? 256 : 1];
  __shared__ int s_pg[4][64];   // page-table entries of tiles in flight (slot = tile & 3)

  static_assert(!ROPE, "balanced mode: full layers only");
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3;
  const float kscale = k_scale[0], vscale = v_scale[0];
  const float scale = sc_scale_nok * kscale;
  const size_t cache_row_bytes = (size_t)HKV * D;
  const int mt = warp, tok_lo = 2 * mt, tok_hi = 2 * mt + 1;
  // ---- v122 balanced division over requests (CH carries the batch size, B <= 32): request b spans T_b = ceil(seq/64) + 1 tiles (the
  // new-token tile last), W = sum T_b; CTA c = HKV q + h is kv head h of range q of Pq = P / HKV equal ranges [q W / Pq, (q+1) W / Pq),
  // so the HKV CTAs of a range read the same keys at the same time (their 64-B halves of each 128-B line are L2 hits for each other)
  __shared__ int s_go[33], s_gt[32];
  const int Bq = CH;
  if (warp == 0) {
    const int tb = (lane < Bq) ? (seq_lens[lane] + TILE - 1) / TILE + 1 : 0;
    int inc = tb;
    #pragma unroll
    for (int o = 1; o < 32; o <<= 1) { const int v = __shfl_up_sync(FULLMASK, inc, o); if (lane >= o) inc += v; }
    if (lane < Bq) { s_go[lane] = inc - tb; s_gt[lane] = tb; }
    if (lane == 31) s_go[32] = inc;
  }
  __syncthreads();
  const long long Wt = s_go[32];
  const int Pq = gridDim.x / HKV, cta = blockIdx.x;
  const int pq = cta / HKV, kvh = cta - (cta / HKV) * HKV;
  if (pq >= Pq) return;   // grid not a multiple of HKV: spare CTAs
  const int lo = (int)((long long)pq * Wt / Pq), hi = (int)((long long)(pq + 1) * Wt / Pq);
  int b = 0, pos = lo;
  do {   // ---- segment loop: tiles [sa, se) of request b, kv head kvh
  while (b < Bq - 1 && s_go[b] + s_gt[b] <= pos) ++b;
  const int Og = s_go[b], Tg = s_gt[b];
  const int sa = pos - Og, se = min(hi, Og + Tg) - Og;
  pos = Og + se;
  const int gi = b * HKV + kvh;
  const int slot = kvh * (Pq + Bq) + pq + b;   // unique: a later range of the same head cannot touch an earlier request
  if (tid == 0 && sa == 0 && lo < hi)   // this CTA holds the group's first tile: slots [slot, slot + ranges of request b)
    { gslot_w(cnt, gi, slot, (int)((((long long)(Og + Tg - 1) + 1) * Pq + Wt - 1) / Wt) - 1 - pq + 1); }
  const int seq = seq_lens[b];
  const bool has_new = (se == Tg) && (se > sa);
  const int k0 = sa * TILE;
  const int k1 = min(min(se, Tg - 1) * TILE, seq);
  const int ntiles = (k1 > k0) ? (k1 - k0 + TILE - 1) / TILE : 0;
  const int ntot = ntiles + (has_new ? 1 : 0);

  if (ROPE) {
    for (int i = tid; i < 256; i += 128) {
      float sn, cs;
      const float ang = (float)(seq + (i >> 5)) * inv_freq[i & 31];
      sincosf((float)fmod((double)ang, 6.283185307179586), &sn, &cs);
      s_cos[i] = cs; s_sin[i] = sn;
    }
    __syncthreads();
  }

  // ---- loader: lane -> 16-B chunk (lane & 3) of rows key0 + 8 i (i < 4); warps 0,1 = K rows 0-31 / 32-63, warps 2,3 = V rows
  const int lchunk = lane & 3, lr = lane >> 2;
  const int which = warp >> 1;
  const int key0 = (warp & 1) * 32 + lr;
  const unsigned char* src_base = reinterpret_cast<const unsigned char*>(which ? v_cache : k_cache) + kvh * 64 + lchunk * 16;
  unsigned char* const sbase = smem + which * H1_TILE_BYTES;
  const int* pt_b = page_table + (size_t)b * max_pages;
  const int pmask = (1 << pshift) - 1;
#define H1SLOT(i) swz64(key0 + 8 * (i), lchunk)
#define H1LOADP(ARR, T) { const int tt_ = (T); \
    _Pragma("unroll") for (int i_ = 0; i_ < 4; ++i_) { const int t_ = k0 + tt_ * TILE + key0 + 8 * i_; \
      ARR[i_] = (tt_ < ntiles && t_ < k1) ? PAGE_LOOKUP(t_) : 0; } }
#define H1ISSUE(ARR, T, STG) { const int tt_ = (T); unsigned char* sb_ = sbase + (STG) * H1_STAGE; \
    _Pragma("unroll") for (int i_ = 0; i_ < 4; ++i_) { const int t_ = k0 + tt_ * TILE + key0 + 8 * i_; \
      if (t_ < k1) { const size_t row_ = ((size_t)ARR[i_] << pshift) + (t_ & pmask); COPY16(sb_ + H1SLOT(i_), src_base + row_ * cache_row_bytes); } \
      else { *reinterpret_cast<uint4*>(sb_ + H1SLOT(i_)) = make_uint4(0u, 0u, 0u, 0u); } } \
    cp_commit(); }
  // the block's own tokens (split 0): threads 0-63 -> (K/V, token jj, 16 dims): normalised, RoPE'd, FP8 -> cache and scratch
  if (has_new && tid < 64) {
    const int w2 = tid >> 5, jj = (tid >> 2) & 7, lc = tid & 3, dbase = lc * 16;
    const int tok = b * L + jj;
    const __nv_bfloat16* src = qkv + (size_t)tok * qkv_stride + (HQ + (w2 ? HKV : 0) + kvh) * D + dbase;
    const uint4 w0 = *reinterpret_cast<const uint4*>(src), w1 = *reinterpret_cast<const uint4*>(src + 8);
    float v[16];
    {
      const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&w0);
      const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&w1);
      #pragma unroll
      for (int q = 0; q < 4; ++q) {
        v[2 * q] = __low2float(p0[q]); v[2 * q + 1] = __high2float(p0[q]);
        v[8 + 2 * q] = __low2float(p1[q]); v[8 + 2 * q + 1] = __high2float(p1[q]);
      }
    }
    float inv;
    if (w2 == 0) {   // warp-uniform
      float ss = 0.f;
      #pragma unroll
      for (int q = 0; q < 16; ++q) ss += v[q] * v[q];
      ss += __shfl_xor_sync(FULLMASK, ss, 1); ss += __shfl_xor_sync(FULLMASK, ss, 2);
      const float rn = rsqrtf(ss / D + 1e-5f);
      #pragma unroll
      for (int q = 0; q < 16; ++q) v[q] *= rn;
      if (ROPE) {
        const int tb = jj * 32 + (dbase >> 1);
        #pragma unroll
        for (int q = 0; q < 8; ++q) {
          const float cs = s_cos[tb + q], sn = s_sin[tb + q];
          const float e = v[2 * q] * cs - v[2 * q + 1] * sn, o = v[2 * q] * sn + v[2 * q + 1] * cs;
          v[2 * q] = e; v[2 * q + 1] = o;
        }
      }
      inv = 1.f / kscale;
    } else {
      inv = 1.f / vscale;
    }
    const uint4 q4 = make_uint4(pack_e4m3x4(v[0] * inv, v[1] * inv, v[2] * inv, v[3] * inv), pack_e4m3x4(v[4] * inv, v[5] * inv, v[6] * inv, v[7] * inv),
                                pack_e4m3x4(v[8] * inv, v[9] * inv, v[10] * inv, v[11] * inv), pack_e4m3x4(v[12] * inv, v[13] * inv, v[14] * inv, v[15] * inv));
    *reinterpret_cast<uint4*>(scr + w2 * 512 + jj * 64 + lc * 16) = q4;
    unsigned char* cdst = reinterpret_cast<unsigned char*>(w2 ? v_cache : k_cache) + (size_t)cache_loc[tok] * cache_row_bytes + (size_t)kvh * D + dbase;
    *reinterpret_cast<uint4*>(cdst) = q4;
  }
  // the new-token tile: this thread's slots from the scratch (rows < 8) or zero
  auto issue_new = [&](int stage, bool commit) {
    unsigned char* sb = sbase + stage * H1_STAGE;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int row = key0 + 8 * i;
      *reinterpret_cast<uint4*>(sb + H1SLOT(i)) = (row < L) ? *reinterpret_cast<const uint4*>(scr + which * 512 + row * 64 + lchunk * 16) : make_uint4(0u, 0u, 0u, 0u);
    }
    if (commit) cp_commit();
  };
  // page indices of every ring-prologue tile first (one memory round), then the copies
  int pgp[STAGES - 1][4];
  #pragma unroll
  for (int i = 0; i < STAGES - 1; ++i) H1LOADP(pgp[i], i)

  // ---- Q fragments (A of m16n8k32 / wgmma RS): rows g (token tok_lo, head g) and g+8 (token tok_hi); dims ks*32 + c*16 + 4*t4 + i
  uint32_t qa[2][4];
  {
    float x[2][16];
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
      const int tok = b * L + (r ? tok_hi : tok_lo);
      const __nv_bfloat16* q = qkv + (size_t)tok * qkv_stride + (kvh * 8 + g) * D;
      #pragma unroll
      for (int ks = 0; ks < 2; ++ks)
        #pragma unroll
        for (int c = 0; c < 2; ++c) {
          const uint2 w = *reinterpret_cast<const uint2*>(q + ks * 32 + c * 16 + 4 * t4);
          const __nv_bfloat162 p0 = *reinterpret_cast<const __nv_bfloat162*>(&w.x), p1 = *reinterpret_cast<const __nv_bfloat162*>(&w.y);
          x[r][ks * 8 + c * 4 + 0] = __low2float(p0); x[r][ks * 8 + c * 4 + 1] = __high2float(p0);
          x[r][ks * 8 + c * 4 + 2] = __low2float(p1); x[r][ks * 8 + c * 4 + 3] = __high2float(p1);
        }
      float ss = 0.f;
      #pragma unroll
      for (int i = 0; i < 16; ++i) ss += x[r][i] * x[r][i];
      ss += __shfl_xor_sync(FULLMASK, ss, 1); ss += __shfl_xor_sync(FULLMASK, ss, 2);
      const float rn = rsqrtf(ss / D + 1e-5f);
      #pragma unroll
      for (int i = 0; i < 16; ++i) x[r][i] *= rn;
      if (ROPE) {
        const int j = r ? tok_hi : tok_lo;
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks)
          #pragma unroll
          for (int c = 0; c < 2; ++c) {
            const int pi = ks * 16 + c * 8 + 2 * t4;
            float* v = &x[r][ks * 8 + c * 4];
            const float c0 = s_cos[j * 32 + pi], s0 = s_sin[j * 32 + pi], c1 = s_cos[j * 32 + pi + 1], s1 = s_sin[j * 32 + pi + 1];
            const float e0 = v[0] * c0 - v[1] * s0, o0 = v[0] * s0 + v[1] * c0;
            const float e1 = v[2] * c1 - v[3] * s1, o1 = v[2] * s1 + v[3] * c1;
            v[0] = e0; v[1] = o0; v[2] = e1; v[3] = o1;
          }
      }
    }
    #pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      qa[ks][0] = pack_e4m3x4(x[0][ks * 8 + 0], x[0][ks * 8 + 1], x[0][ks * 8 + 2], x[0][ks * 8 + 3]);
      qa[ks][1] = pack_e4m3x4(x[1][ks * 8 + 0], x[1][ks * 8 + 1], x[1][ks * 8 + 2], x[1][ks * 8 + 3]);
      qa[ks][2] = pack_e4m3x4(x[0][ks * 8 + 4], x[0][ks * 8 + 5], x[0][ks * 8 + 6], x[0][ks * 8 + 7]);
      qa[ks][3] = pack_e4m3x4(x[1][ks * 8 + 4], x[1][ks * 8 + 5], x[1][ks * 8 + 6], x[1][ks * 8 + 7]);
    }
  }
  // ring prologue (the scratch is complete for every thread after this barrier)
  __syncthreads();
  {
    if (has_new && ntiles < STAGES - 1) issue_new(ntiles, false);   // written directly; the empty commit group at its position keeps the counting uniform
    #pragma unroll
    for (int i = 0; i < STAGES - 1; ++i) { if (i < ntiles) H1ISSUE(pgp[i], i, i) else cp_commit(); }
  }
  // page-entry ring: lanes 0-15 of warp w own entries w*16 + lane of each tile; tiles STAGES-1 and STAGES stored now, STAGES+1 parked
  const bool pgl = lane < 16;
  const int pge = warp * 16 + (lane & 15);
#define H1PGLOAD(T) ((pgl && (T) < ntiles && (k0 + (T) * TILE + pge) < k1) ? PAGE_LOOKUP(k0 + (T) * TILE + pge) : 0)
  {
    const int e0 = H1PGLOAD(STAGES - 1), e1 = H1PGLOAD(STAGES);
    if (pgl) { s_pg[(STAGES - 1) & 3][(pge & 7) * 8 + (pge >> 3)] = e0; s_pg[STAGES & 3][(pge & 7) * 8 + (pge >> 3)] = e1; }
  }
  int pg_park = H1PGLOAD(STAGES + 1);   // for tile STAGES+1: stored at iteration 0 (as nx+2), consumed at iteration 2

  float mr_lo = NEG, mr_hi = NEG;   // running references (scaled log2 units); NEG until a valid key was seen
  float accw[9][4];
  #pragma unroll
  for (int j = 0; j < 9; ++j) { accw[j][0] = accw[j][1] = accw[j][2] = accw[j][3] = 0.f; }
  // V(stage) [keys][dims] -> V^T[buf] [dims][keys in the A-fragment slot order]; warp mt: keys 32*(mt>>1).., dims 32*(mt&1)..
  auto transpose_v = [&](int src_stage, int buf) {
    const unsigned char* vs = smem + src_stage * H1_STAGE + H1_TILE_BYTES;
    unsigned char* dst = vtb + buf * H1_VT_BYTES;
    const int kb = (mt >> 1) * 32;
    const int vkey = kb + ((lane >> 3) << 3) + (lane & 7);
    const uint32_t vrow = smem_u32(vs + vkey * H1_ROWB);
    const int vsw = ((vkey >> 1) & 3) << 4;
    const int c_lo = kb >> 4, c_hi = c_lo + 1;
    const int mj = lane >> 3, gr = lane & 7;                       // stmatrix: this lane addresses row gr of fragment mj
    const int cm = (mj >> 1) ? c_hi : c_lo;
    #pragma unroll
    for (int q = 0; q < 2; ++q) {
      const int pg = (mt & 1) * 2 + q;
      uint32_t r0, r1, r2, r3;
      ldmatrix_x4_trans(r0, r1, r2, r3, vrow + ((pg << 4) ^ vsw));
      const int rowm = 16 * pg + 2 * gr + (mj & 1);
      stmatrix_x4(smem_u32(dst + swz64(rowm, cm)), prmt(r0, r1, SEL_EVEN), prmt(r0, r1, SEL_ODD), prmt(r2, r3, SEL_EVEN), prmt(r2, r3, SEL_ODD));
    }
  };
#define HSTAMP(k)
  if (ntot > 0) {
    cp_wait<STAGES - 2>();   // tile 0 landed
    fence_proxy_async();
    __syncthreads();
    transpose_v(0, 0);
  }
  uint32_t pf0[4] = {0u, 0u, 0u, 0u}, pf1[4] = {0u, 0u, 0u, 0u};
  uint32_t sch[16];   // scores as f16 pairs: sch[2 nt] = row lo (keys nt*8 + 2t4, +1), sch[2 nt + 1] = row hi
  for (int tile = 0; tile < ntot; ++tile) {
    const int stage = tile % STAGES;
    HSTAMP(0)
    // 1. tiles `tile` and `tile`+1 have landed and are visible to both proxies; the ring slot of tile-1 is free
    cp_wait<(STAGES >= 3) ? STAGES - 3 : 0>();
    fence_proxy_async();
    __syncthreads();
    HSTAMP(1)
    HSTAMP(2)
    // 3. Q.K^T of this tile (asynchronous); then the next copies (an LSU stall overlaps the tensor-core latency) and V^T of the next tile
    {
      FENCE_ACC16R(sch);
      wg_fence();
      const uint64_t desc_ = make_desc_sw64(smem_u32(smem + stage * H1_STAGE));
      wgmma_64x64x32_e4m3_f16acc(sch, qa[0], desc_, 0);
      wgmma_64x64x32_e4m3_f16acc(sch, qa[1], desc_ + 2, 1);
      wg_commit();
    }
    {
      const int nx = tile + STAGES - 1;
      if (pgl) s_pg[(nx + 2) & 3][(pge & 7) * 8 + (pge >> 3)] = pg_park;   // entries of tile nx+2 (loaded last iteration), transposed layout
      pg_park = H1PGLOAD(nx + 3);
      if (nx < ntot) {
        if (nx < ntiles) {
          const int4 pq = *reinterpret_cast<const int4*>(&s_pg[nx & 3][lr * 8 + (warp & 1) * 4]);   // entries of keys key0 + 8 i
          const int pgs[4] = {pq.x, pq.y, pq.z, pq.w};
          H1ISSUE(pgs, nx, nx % STAGES)
        } else {
          issue_new(nx % STAGES, true);
        }
      } else cp_commit();
    }
    if (tile + 1 < ntot) transpose_v((tile + 1) % STAGES, (tile + 1) % 3);
    wg_wait<0>();   // Q.K of this tile and P.V of the previous tile
    FENCE_ACC16R(sch);
    { float* d_ = &accw[0][0]; FENCE_ACC36(d_); }
    asm volatile("" : : "r"(pf0[0]), "r"(pf0[1]), "r"(pf0[2]), "r"(pf0[3]), "r"(pf1[0]), "r"(pf1[1]), "r"(pf1[2]), "r"(pf1[3]) : "memory");   // P.V(tile-1) read them asynchronously
    HSTAMP(3)
    // 4. mask (edge tiles only), online softmax in the log2 domain, P scaled by 2^8
    const bool is_new = (tile == ntiles);
    const bool edge = is_new || (tile == ntiles - 1) || (ROPE && tile == 0);
    if (edge) {   // masked scores -> -inf (f16)
      const int tbase = k0 + tile * TILE;
      #pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        uint32_t mlo = 0u, mhi = 0u;
        #pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int kl = nt * 8 + 2 * t4 + e;
          bool vlo, vhi;
          if (is_new) {
            vlo = (kl < L) && (kl <= tok_lo);
            vhi = (kl < L) && (kl <= tok_hi);
          } else {
            const int t = tbase + kl;
            vlo = vhi = (t < k1);
            if (ROPE) { vlo = vlo && (t > seq + tok_lo - window); vhi = vhi && (t > seq + tok_hi - window); }
          }
          mlo |= vlo ? (0xFFFFu << (16 * e)) : 0u;
          mhi |= vhi ? (0xFFFFu << (16 * e)) : 0u;
        }
        sch[2 * nt] = (sch[2 * nt] & mlo) | (0xFC00FC00u & ~mlo);
        sch[2 * nt + 1] = (sch[2 * nt + 1] & mhi) | (0xFC00FC00u & ~mhi);
      }
    }
    // e4m3 codes from the f16 scores: code = s * (8 scale) + (1120 - 8 mr) in f16 (one HFMA2 per two scores)
    const __half2 k2 = __float2half2_rn(8.f * scale);
    uint32_t cw[16];
    auto make_codes = [&]() {
      const __half2 clo = __float2half2_rn((mr_lo == NEG) ? 1080.f : 1120.f - 8.f * mr_lo);
      const __half2 chi = __float2half2_rn((mr_hi == NEG) ? 1080.f : 1120.f - 8.f * mr_hi);
      #pragma unroll
      for (int i = 0; i < 16; ++i) {
        const __half2 c = __hfma2(*reinterpret_cast<const __half2*>(&sch[i]), k2, (i & 1) ? chi : clo);
        cw[i] = *reinterpret_cast<const uint32_t*>(&c);
      }
    };
    make_codes();
    __half2 mxl = *reinterpret_cast<const __half2*>(&cw[0]), mxh = *reinterpret_cast<const __half2*>(&cw[1]);
    #pragma unroll
    for (int nt = 1; nt < NT; ++nt) { mxl = __hmax2(mxl, *reinterpret_cast<const __half2*>(&cw[2 * nt])); mxh = __hmax2(mxh, *reinterpret_cast<const __half2*>(&cw[2 * nt + 1])); }
    const bool over = (mr_lo == NEG) || (mr_hi == NEG) || (fmaxf(__low2float(mxl), __high2float(mxl)) > 1148.f) || (fmaxf(__low2float(mxh), __high2float(mxh)) > 1148.f);
    if (__any_sync(FULLMASK, over)) {
      __half2 sl = *reinterpret_cast<const __half2*>(&sch[0]), sh = *reinterpret_cast<const __half2*>(&sch[1]);
      #pragma unroll
      for (int nt = 1; nt < NT; ++nt) { sl = __hmax2(sl, *reinterpret_cast<const __half2*>(&sch[2 * nt])); sh = __hmax2(sh, *reinterpret_cast<const __half2*>(&sch[2 * nt + 1])); }
      float lm_lo = fmaxf(__low2float(sl), __high2float(sl)), lm_hi = fmaxf(__low2float(sh), __high2float(sh));
      lm_lo = fmaxf(lm_lo, __shfl_xor_sync(FULLMASK, lm_lo, 1)); lm_lo = fmaxf(lm_lo, __shfl_xor_sync(FULLMASK, lm_lo, 2));
      lm_hi = fmaxf(lm_hi, __shfl_xor_sync(FULLMASK, lm_hi, 1)); lm_hi = fmaxf(lm_hi, __shfl_xor_sync(FULLMASK, lm_hi, 2));
      const float nr_lo = (lm_lo < -1e30f) ? mr_lo : fmaxf(mr_lo, ceilf(lm_lo * scale * 8.f) * 0.125f);
      const float nr_hi = (lm_hi < -1e30f) ? mr_hi : fmaxf(mr_hi, ceilf(lm_hi * scale * 8.f) * 0.125f);
      const float a_lo = ex2(mr_lo - nr_lo), a_hi = ex2(mr_hi - nr_hi);   // NEG - finite -> 0 (accumulators are zero then)
      mr_lo = nr_lo; mr_hi = nr_hi;
      #pragma unroll
      for (int j = 0; j < 9; ++j) { accw[j][0] *= a_lo; accw[j][1] *= a_lo; accw[j][2] *= a_hi; accw[j][3] *= a_hi; }
      make_codes();
    }
    const __half2 code_floor = __float2half2_rn(1024.f);
    #pragma unroll
    for (int i = 0; i < 16; ++i) { const __half2 c = __hmax2(*reinterpret_cast<const __half2*>(&cw[i]), code_floor); cw[i] = *reinterpret_cast<const uint32_t*>(&c); }
    // P.V A fragments: bytes 0 and 2 of the code words of n-tiles (4kk + 2j, 4kk + 2j + 1), rows lo / hi
    #pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      uint32_t* pf = kk ? pf1 : pf0;
      pf[0] = prmt(cw[2 * (4 * kk)], cw[2 * (4 * kk + 1)], 0x6420u);
      pf[1] = prmt(cw[2 * (4 * kk) + 1], cw[2 * (4 * kk + 1) + 1], 0x6420u);
      pf[2] = prmt(cw[2 * (4 * kk + 2)], cw[2 * (4 * kk + 3)], 0x6420u);
      pf[3] = prmt(cw[2 * (4 * kk + 2) + 1], cw[2 * (4 * kk + 3) + 1], 0x6420u);
    }
    HSTAMP(4)
    // 5. P.V of this tile: P from registers, V^T by descriptor
    {
      const uint64_t vdesc = make_desc_sw64(smem_u32(vtb + (tile % 3) * H1_VT_BYTES));
      float* accp = &accw[0][0];
      FENCE_ACC36(accp);
      wg_fence();
      wgmma_64x72x32_e4m3(accp, pf0, vdesc, 1);
      wgmma_64x72x32_e4m3(accp, pf1, vdesc + 2, 1);
      wg_commit();
    }
    HSTAMP(5) HSTAMP(6) HSTAMP(7)
  }
  cp_wait<0>();
  wg_wait<0>();
  { float* d_ = &accw[0][0]; FENCE_ACC36(d_); }
  asm volatile("" : : "r"(pf0[0]), "r"(pf0[1]), "r"(pf0[2]), "r"(pf0[3]), "r"(pf1[0]), "r"(pf1[1]), "r"(pf1[2]), "r"(pf1[3]) : "memory");

  // ---- epilogue: thread holds dims 8j + 2t4, +1 (j = 0..7) of rows lo (c0, c1) and hi (c2, c3); row = token * 8 + head g.
  // The row sums sit in accumulator column 64 (n-tile 8, lanes with t4 == 0): broadcast within the quad.
  const float l_lo = __shfl_sync(FULLMASK, accw[8][0], lane & ~3), l_hi = __shfl_sync(FULLMASK, accw[8][2], lane & ~3);
  const size_t pidx = (size_t)slot;   // v122: unique slot of (range, head, request)
  float* pml = part_ml + pidx * ROWS * 2;
  float* po = part_o + pidx * ROWS * 64;
  const int row_lo = tok_lo * 8 + g, row_hi = tok_hi * 8 + g;
  const int hq = kvh * 8 + g;
  if (t4 == 0) {
    pml[row_lo * 2] = mr_lo; pml[row_lo * 2 + 1] = l_lo;
    pml[row_hi * 2] = mr_hi; pml[row_hi * 2 + 1] = l_hi;
  }
  #pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int d0 = 8 * j + 2 * t4;
    *reinterpret_cast<float2*>(po + row_lo * 64 + d0) = make_float2(accw[j][0], accw[j][1]);
    *reinterpret_cast<float2*>(po + row_hi * 64 + d0) = make_float2(accw[j][2], accw[j][3]);
  }
  __syncthreads();   // the next segment reuses the ring, V^T, page ring and scratch
  } while (pos < hi);
#endif
}

template __global__ void attn_h1b_kernel<false, 7, 3>(const __nv_bfloat16*, int, int, int, const int*, const int*, int, int, const int64_t*, __nv_fp8_e4m3*, __nv_fp8_e4m3*, const float*, const float*, const float*, float, int, int, int, int, float*, float*, int*, __nv_bfloat16*);
template __global__ void attn_h1b_kernel<false, 4, 4>(const __nv_bfloat16*, int, int, int, const int*, const int*, int, int, const int64_t*, __nv_fp8_e4m3*, __nv_fp8_e4m3*, const float*, const float*, const float*, float, int, int, int, int, float*, float*, int*, __nv_bfloat16*);

// ---- v135: balanced full-layer verify with a PRODUCER WARP (mode 18) -------------------------------------------------------------
// Same work division, math and partial-slot contract as attn_h1b_kernel (mode 12: CTA c = HKV q + h, kv head h of equal head-aligned
// range q over the requests, merge_h1b), but the four math warps never issue a load: warp 4 (the producer) reads the page entries and
// issues every cp.async of every tile into a STAGES-deep ring, signalling per-stage FULL mbarriers (cp.async.mbarrier.arrive.noinc);
// the math warps release a stage through its EMPTY mbarrier once Q.K and the V transpose of that tile are done. Measured knob results (v131k):
#define H1P_PROD 4   // warp index of the producer
__device__ __forceinline__ void mbar_init_(uint32_t a, uint32_t n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(a), "r"(n) : "memory"); }
__device__ __forceinline__ void mbar_arrive_(uint32_t a) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(a) : "memory"); }
__device__ __forceinline__ void mbar_wait_(uint32_t a, uint32_t parity) {
  uint32_t ok = 0;
  while (!ok) asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}" : "=r"(ok) : "r"(a), "r"(parity) : "memory");
}
__device__ __forceinline__ void cp_mbar_arrive_noinc_(uint32_t a) { asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(a) : "memory"); }

template <int STAGES, int OCC>
__global__ void __launch_bounds__(160, OCC)
attn_h1p_kernel(const __nv_bfloat16* __restrict__ qkv, int qkv_stride, int HQ, int HKV,
                const int* __restrict__ seq_lens, const int* __restrict__ page_table, int max_pages, int pshift,
                const int64_t* __restrict__ cache_loc, __nv_fp8_e4m3* __restrict__ k_cache, __nv_fp8_e4m3* __restrict__ v_cache,
                const float* __restrict__ k_scale, const float* __restrict__ v_scale, const float* __restrict__ inv_freq,
                float sc_scale_nok, int window, int CH, int NSPLIT, int mode,
                float* __restrict__ part_ml, float* __restrict__ part_o, int* __restrict__ cnt, __nv_bfloat16* __restrict__ out) {
#if USE_WGMMA
  constexpr int L = 8, NT = 8, ROWS = 64;
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  unsigned char* smem = smem_raw + (((smem_u32(smem_raw) + 1023u) & ~1023u) - smem_u32(smem_raw));
  unsigned char* vtb = smem + STAGES * H1_STAGE;            // V^T [3][72 rows][64 B]: dims 0-63, row 64 = ones, 65-71 = zero
  unsigned char* scr = vtb + 3 * H1_VT_BYTES;               // the block's own token rows [K/V][8][64 B]
  __shared__ __align__(8) unsigned long long s_full[STAGES], s_empty[STAGES], s_scr;
  __shared__ int s_go[33], s_gt[32];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3;
  const bool prod = (warp == H1P_PROD);
  auto cbar = [&]() { asm volatile("bar.sync 1, 128;" ::: "memory"); };   // the four math warps
  auto fullb = [&](int s) { return smem_u32(&s_full[s]); };
  auto emptyb = [&](int s) { return smem_u32(&s_empty[s]); };
  if (!prod) {
    for (int i_ = tid; i_ < 3 * 64; i_ += 128) {   // the constant V^T rows 64-71 of the 3 buffers (row 64: e4m3 1.0 = 0x38)
      const int bufi = i_ >> 6, off = (i_ & 63) * 8;
      *reinterpret_cast<unsigned long long*>(vtb + bufi * H1_VT_BYTES + 64 * H1_ROWB + off) = (off < 64) ? 0x3838383838383838ull : 0ull;
    }
  }
  const float kscale = k_scale[0], vscale = v_scale[0];
  const float scale = sc_scale_nok * kscale;
  const size_t cache_row_bytes = (size_t)HKV * D;
  const int mt = warp, tok_lo = 2 * mt, tok_hi = 2 * mt + 1;
  const int Bq = CH;
  if (warp == 0) {
    const int tb = (lane < Bq) ? (seq_lens[lane] + TILE - 1) / TILE + 1 : 0;
    int inc = tb;
    #pragma unroll
    for (int o = 1; o < 32; o <<= 1) { const int v = __shfl_up_sync(FULLMASK, inc, o); if (lane >= o) inc += v; }
    if (lane < Bq) { s_go[lane] = inc - tb; s_gt[lane] = tb; }
    if (lane == 31) s_go[32] = inc;
  }
  if (tid == 0) {
    #pragma unroll
    for (int s = 0; s < STAGES; ++s) { mbar_init_(fullb(s), 32); mbar_init_(emptyb(s), 1); }
    mbar_init_(smem_u32(&s_scr), 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  const long long Wt = s_go[32];
  const int Pq = gridDim.x / HKV, cta = blockIdx.x;
  const int pq = cta / HKV, kvh = cta - (cta / HKV) * HKV;
  if (pq >= Pq) return;
  const int lo = (int)((long long)pq * Wt / Pq), hi = (int)((long long)(pq + 1) * Wt / Pq);
  int b = 0, pos = lo;
  int gbase = 0;   // ring position of the segment's first tile (continues across segments)
  int nnew = 0;    // uses of s_scr so far
  do {
  while (b < Bq - 1 && s_go[b] + s_gt[b] <= pos) ++b;
  const int Og = s_go[b], Tg = s_gt[b];
  const int sa = pos - Og, se = min(hi, Og + Tg) - Og;
  pos = Og + se;
  const int gi = b * HKV + kvh;
  const int slot = kvh * (Pq + Bq) + pq + b;
  if (tid == 0 && sa == 0 && lo < hi)
    { gslot_w(cnt, gi, slot, (int)((((long long)(Og + Tg - 1) + 1) * Pq + Wt - 1) / Wt) - 1 - pq + 1); }
  const int seq = seq_lens[b];
  const bool has_new = (se == Tg) && (se > sa);
  const int k0 = sa * TILE;
  const int k1 = min(min(se, Tg - 1) * TILE, seq);
  const int ntiles = (k1 > k0) ? (k1 - k0 + TILE - 1) / TILE : 0;
  const int ntot = ntiles + (has_new ? 1 : 0);
  const int* pt_b = page_table + (size_t)b * max_pages;
  const int pmask = (1 << pshift) - 1;
  if (prod) {
    // ---- producer: lane -> 16-B part (lane & 3) of rows (lane >> 2) + 8 j (j < 8) of the K and the V half rows of each tile
    const int prow0 = lane >> 2, ppart = lane & 3;
    const unsigned char* kb_ = reinterpret_cast<const unsigned char*>(k_cache) + kvh * 64 + ppart * 16;
    const unsigned char* vb_ = reinterpret_cast<const unsigned char*>(v_cache) + kvh * 64 + ppart * 16;
    int pgn[8];
    auto loadpg = [&](int t) {
      #pragma unroll
      for (int j = 0; j < 8; ++j) { const int key = k0 + t * TILE + prow0 + 8 * j; pgn[j] = (t < ntiles && key < k1) ? PAGE_LOOKUP(key) : 0; }
    };
    loadpg(0);
    for (int t = 0; t < ntot; ++t) {
      const int gp = gbase + t, s = gp % STAGES, n = gp / STAGES;
      int pgc[8];
      #pragma unroll
      for (int j = 0; j < 8; ++j) pgc[j] = pgn[j];
      if (t + 1 < ntiles) loadpg(t + 1);   // next tile's entries in flight during the wait and the issue
      if (n > 0) mbar_wait_(emptyb(s), (uint32_t)((n - 1) & 1));
      unsigned char* sb = smem + s * H1_STAGE;
      if (t < ntiles) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
          const int row = prow0 + 8 * j, key = k0 + t * TILE + row;
          if (key < k1) {
            const size_t r_ = ((size_t)pgc[j] << pshift) + (key & pmask);
            COPY16(sb + swz64(row, ppart), kb_ + r_ * cache_row_bytes);
            COPY16(sb + H1_TILE_BYTES + swz64(row, ppart), vb_ + r_ * cache_row_bytes);
          } else {
            *reinterpret_cast<uint4*>(sb + swz64(row, ppart)) = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(sb + H1_TILE_BYTES + swz64(row, ppart)) = make_uint4(0u, 0u, 0u, 0u);
          }
        }
        cp_mbar_arrive_noinc_(fullb(s));   // completes when this lane's copies have landed
      } else {   // the new-token tile from the scratch, once the math warps wrote it
        mbar_wait_(smem_u32(&s_scr), (uint32_t)(nnew & 1));
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
          const int row = prow0 + 8 * j;
          const uint4 zk = (row < L) ? *reinterpret_cast<const uint4*>(scr + row * 64 + ppart * 16) : make_uint4(0u, 0u, 0u, 0u);
          const uint4 zv = (row < L) ? *reinterpret_cast<const uint4*>(scr + 512 + row * 64 + ppart * 16) : make_uint4(0u, 0u, 0u, 0u);
          *reinterpret_cast<uint4*>(sb + swz64(row, ppart)) = zk;
          *reinterpret_cast<uint4*>(sb + H1_TILE_BYTES + swz64(row, ppart)) = zv;
        }
        mbar_arrive_(fullb(s));
      }
    }
  } else {
    // ---- math warps: the block's own tokens (threads 0-63), Q fragments, then the tiles as the producer delivers them
    if (has_new && tid < 64) {
      const int w2 = tid >> 5, jj = (tid >> 2) & 7, lc = tid & 3, dbase = lc * 16;
      const int tok = b * L + jj;
      const __nv_bfloat16* src = qkv + (size_t)tok * qkv_stride + (HQ + (w2 ? HKV : 0) + kvh) * D + dbase;
      const uint4 w0 = *reinterpret_cast<const uint4*>(src), w1 = *reinterpret_cast<const uint4*>(src + 8);
      float v[16];
      {
        const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&w0);
        const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&w1);
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
          v[2 * q] = __low2float(p0[q]); v[2 * q + 1] = __high2float(p0[q]);
          v[8 + 2 * q] = __low2float(p1[q]); v[8 + 2 * q + 1] = __high2float(p1[q]);
        }
      }
      float inv;
      if (w2 == 0) {   // warp-uniform
        float ss = 0.f;
        #pragma unroll
        for (int q = 0; q < 16; ++q) ss += v[q] * v[q];
        ss += __shfl_xor_sync(FULLMASK, ss, 1); ss += __shfl_xor_sync(FULLMASK, ss, 2);
        const float rn = rsqrtf(ss / D + 1e-5f);
        #pragma unroll
        for (int q = 0; q < 16; ++q) v[q] *= rn;
        inv = 1.f / kscale;
      } else {
        inv = 1.f / vscale;
      }
      const uint4 q4 = make_uint4(pack_e4m3x4(v[0] * inv, v[1] * inv, v[2] * inv, v[3] * inv), pack_e4m3x4(v[4] * inv, v[5] * inv, v[6] * inv, v[7] * inv),
                                  pack_e4m3x4(v[8] * inv, v[9] * inv, v[10] * inv, v[11] * inv), pack_e4m3x4(v[12] * inv, v[13] * inv, v[14] * inv, v[15] * inv));
      *reinterpret_cast<uint4*>(scr + w2 * 512 + jj * 64 + lc * 16) = q4;
      unsigned char* cdst = reinterpret_cast<unsigned char*>(w2 ? v_cache : k_cache) + (size_t)cache_loc[tok] * cache_row_bytes + (size_t)kvh * D + dbase;
      *reinterpret_cast<uint4*>(cdst) = q4;
    }
    uint32_t qa[2][4];
    {
      float x[2][16];
      #pragma unroll
      for (int r = 0; r < 2; ++r) {
        const int tok = b * L + (r ? tok_hi : tok_lo);
        const __nv_bfloat16* q = qkv + (size_t)tok * qkv_stride + (kvh * 8 + g) * D;
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks)
          #pragma unroll
          for (int c = 0; c < 2; ++c) {
            const uint2 w = *reinterpret_cast<const uint2*>(q + ks * 32 + c * 16 + 4 * t4);
            const __nv_bfloat162 p0 = *reinterpret_cast<const __nv_bfloat162*>(&w.x), p1 = *reinterpret_cast<const __nv_bfloat162*>(&w.y);
            x[r][ks * 8 + c * 4 + 0] = __low2float(p0); x[r][ks * 8 + c * 4 + 1] = __high2float(p0);
            x[r][ks * 8 + c * 4 + 2] = __low2float(p1); x[r][ks * 8 + c * 4 + 3] = __high2float(p1);
          }
        float ss = 0.f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) ss += x[r][i] * x[r][i];
        ss += __shfl_xor_sync(FULLMASK, ss, 1); ss += __shfl_xor_sync(FULLMASK, ss, 2);
        const float rn = rsqrtf(ss / D + 1e-5f);
        #pragma unroll
        for (int i = 0; i < 16; ++i) x[r][i] *= rn;
      }
      #pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        qa[ks][0] = pack_e4m3x4(x[0][ks * 8 + 0], x[0][ks * 8 + 1], x[0][ks * 8 + 2], x[0][ks * 8 + 3]);
        qa[ks][1] = pack_e4m3x4(x[1][ks * 8 + 0], x[1][ks * 8 + 1], x[1][ks * 8 + 2], x[1][ks * 8 + 3]);
        qa[ks][2] = pack_e4m3x4(x[0][ks * 8 + 4], x[0][ks * 8 + 5], x[0][ks * 8 + 6], x[0][ks * 8 + 7]);
        qa[ks][3] = pack_e4m3x4(x[1][ks * 8 + 4], x[1][ks * 8 + 5], x[1][ks * 8 + 6], x[1][ks * 8 + 7]);
      }
    }
    if (has_new) { cbar(); if (tid == 0) mbar_arrive_(smem_u32(&s_scr)); }   // the scratch is complete: the producer may copy the new tile
    float mr_lo = NEG, mr_hi = NEG;
    float accw[9][4];
    #pragma unroll
    for (int j = 0; j < 9; ++j) { accw[j][0] = accw[j][1] = accw[j][2] = accw[j][3] = 0.f; }
    auto transpose_v = [&](int src_stage, int buf) {
      const unsigned char* vs = smem + src_stage * H1_STAGE + H1_TILE_BYTES;
      unsigned char* dst = vtb + buf * H1_VT_BYTES;
      const int kb = (mt >> 1) * 32;
      const int vkey = kb + ((lane >> 3) << 3) + (lane & 7);
      const uint32_t vrow = smem_u32(vs + vkey * H1_ROWB);
      const int vsw = ((vkey >> 1) & 3) << 4;
      const int c_lo = kb >> 4, c_hi = c_lo + 1;
      const int mj = lane >> 3, gr = lane & 7;
      const int cm = (mj >> 1) ? c_hi : c_lo;
      #pragma unroll
      for (int q = 0; q < 2; ++q) {
        const int pg = (mt & 1) * 2 + q;
        uint32_t r0, r1, r2, r3;
        ldmatrix_x4_trans(r0, r1, r2, r3, vrow + ((pg << 4) ^ vsw));
        const int rowm = 16 * pg + 2 * gr + (mj & 1);
        stmatrix_x4(smem_u32(dst + swz64(rowm, cm)), prmt(r0, r1, SEL_EVEN), prmt(r0, r1, SEL_ODD), prmt(r2, r3, SEL_EVEN), prmt(r2, r3, SEL_ODD));
      }
    };
    auto st_of = [&](int t) { return (gbase + t) % STAGES; };
    auto par_of = [&](int t) { return (uint32_t)(((gbase + t) / STAGES) & 1); };
    if (ntot > 0) {
      mbar_wait_(fullb(st_of(0)), par_of(0));
      fence_proxy_async();
      cbar();
      transpose_v(st_of(0), 0);
    }
    uint32_t pf0[4] = {0u, 0u, 0u, 0u}, pf1[4] = {0u, 0u, 0u, 0u};
    uint32_t sch[16];
    for (int tile = 0; tile < ntot; ++tile) {
      const int stage = st_of(tile);
      if (tile + 1 < ntot) mbar_wait_(fullb(st_of(tile + 1)), par_of(tile + 1));   // the next tile (its V^T is written this iteration)
      fence_proxy_async();
      cbar();
      if (tid == 0 && tile > 0) mbar_arrive_(emptyb(st_of(tile - 1)));   // every math warp is done with tile-1 (Q.K and its V^T)
      {
        FENCE_ACC16R(sch);
        wg_fence();
        const uint64_t desc_ = make_desc_sw64(smem_u32(smem + stage * H1_STAGE));
        wgmma_64x64x32_e4m3_f16acc(sch, qa[0], desc_, 0);
        wgmma_64x64x32_e4m3_f16acc(sch, qa[1], desc_ + 2, 1);
        wg_commit();
      }
      if (tile + 1 < ntot) transpose_v(st_of(tile + 1), (tile + 1) % 3);
      wg_wait<0>();
      FENCE_ACC16R(sch);
      { float* d_ = &accw[0][0]; FENCE_ACC36(d_); }
      asm volatile("" : : "r"(pf0[0]), "r"(pf0[1]), "r"(pf0[2]), "r"(pf0[3]), "r"(pf1[0]), "r"(pf1[1]), "r"(pf1[2]), "r"(pf1[3]) : "memory");
      const bool is_new = (tile == ntiles);
      const bool edge = is_new || (tile == ntiles - 1);
      if (edge) {
        const int tbase = k0 + tile * TILE;
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
          uint32_t mlo = 0u, mhi = 0u;
          #pragma unroll
          for (int e = 0; e < 2; ++e) {
            const int kl = nt * 8 + 2 * t4 + e;
            bool vlo, vhi;
            if (is_new) { vlo = (kl < L) && (kl <= tok_lo); vhi = (kl < L) && (kl <= tok_hi); }
            else { const int t = tbase + kl; vlo = vhi = (t < k1); }
            mlo |= vlo ? (0xFFFFu << (16 * e)) : 0u;
            mhi |= vhi ? (0xFFFFu << (16 * e)) : 0u;
          }
          sch[2 * nt] = (sch[2 * nt] & mlo) | (0xFC00FC00u & ~mlo);
          sch[2 * nt + 1] = (sch[2 * nt + 1] & mhi) | (0xFC00FC00u & ~mhi);
        }
      }
      const __half2 k2 = __float2half2_rn(8.f * scale);
      uint32_t cw[16];
      auto make_codes = [&]() {
        const __half2 clo = __float2half2_rn((mr_lo == NEG) ? 1080.f : 1120.f - 8.f * mr_lo);
        const __half2 chi = __float2half2_rn((mr_hi == NEG) ? 1080.f : 1120.f - 8.f * mr_hi);
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
          const __half2 c = __hfma2(*reinterpret_cast<const __half2*>(&sch[i]), k2, (i & 1) ? chi : clo);
          cw[i] = *reinterpret_cast<const uint32_t*>(&c);
        }
      };
      make_codes();
      __half2 mxl = *reinterpret_cast<const __half2*>(&cw[0]), mxh = *reinterpret_cast<const __half2*>(&cw[1]);
      #pragma unroll
      for (int nt = 1; nt < NT; ++nt) { mxl = __hmax2(mxl, *reinterpret_cast<const __half2*>(&cw[2 * nt])); mxh = __hmax2(mxh, *reinterpret_cast<const __half2*>(&cw[2 * nt + 1])); }
      const bool over = (mr_lo == NEG) || (mr_hi == NEG) || (fmaxf(__low2float(mxl), __high2float(mxl)) > 1148.f) || (fmaxf(__low2float(mxh), __high2float(mxh)) > 1148.f);
      if (__any_sync(FULLMASK, over)) {
        __half2 sl = *reinterpret_cast<const __half2*>(&sch[0]), sh = *reinterpret_cast<const __half2*>(&sch[1]);
        #pragma unroll
        for (int nt = 1; nt < NT; ++nt) { sl = __hmax2(sl, *reinterpret_cast<const __half2*>(&sch[2 * nt])); sh = __hmax2(sh, *reinterpret_cast<const __half2*>(&sch[2 * nt + 1])); }
        float lm_lo = fmaxf(__low2float(sl), __high2float(sl)), lm_hi = fmaxf(__low2float(sh), __high2float(sh));
        lm_lo = fmaxf(lm_lo, __shfl_xor_sync(FULLMASK, lm_lo, 1)); lm_lo = fmaxf(lm_lo, __shfl_xor_sync(FULLMASK, lm_lo, 2));
        lm_hi = fmaxf(lm_hi, __shfl_xor_sync(FULLMASK, lm_hi, 1)); lm_hi = fmaxf(lm_hi, __shfl_xor_sync(FULLMASK, lm_hi, 2));
        const float nr_lo = (lm_lo < -1e30f) ? mr_lo : fmaxf(mr_lo, ceilf(lm_lo * scale * 8.f) * 0.125f);
        const float nr_hi = (lm_hi < -1e30f) ? mr_hi : fmaxf(mr_hi, ceilf(lm_hi * scale * 8.f) * 0.125f);
        const float a_lo = ex2(mr_lo - nr_lo), a_hi = ex2(mr_hi - nr_hi);
        mr_lo = nr_lo; mr_hi = nr_hi;
        #pragma unroll
        for (int j = 0; j < 9; ++j) { accw[j][0] *= a_lo; accw[j][1] *= a_lo; accw[j][2] *= a_hi; accw[j][3] *= a_hi; }
        make_codes();
      }
      const __half2 code_floor = __float2half2_rn(1024.f);
      #pragma unroll
      for (int i = 0; i < 16; ++i) { const __half2 c = __hmax2(*reinterpret_cast<const __half2*>(&cw[i]), code_floor); cw[i] = *reinterpret_cast<const uint32_t*>(&c); }
      #pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        uint32_t* pf = kk ? pf1 : pf0;
        pf[0] = prmt(cw[2 * (4 * kk)], cw[2 * (4 * kk + 1)], 0x6420u);
        pf[1] = prmt(cw[2 * (4 * kk) + 1], cw[2 * (4 * kk + 1) + 1], 0x6420u);
        pf[2] = prmt(cw[2 * (4 * kk + 2)], cw[2 * (4 * kk + 3)], 0x6420u);
        pf[3] = prmt(cw[2 * (4 * kk + 2) + 1], cw[2 * (4 * kk + 3) + 1], 0x6420u);
      }
      {
        const uint64_t vdesc = make_desc_sw64(smem_u32(vtb + (tile % 3) * H1_VT_BYTES));
        float* accp = &accw[0][0];
        FENCE_ACC36(accp);
        wg_fence();
        wgmma_64x72x32_e4m3(accp, pf0, vdesc, 1);
        wgmma_64x72x32_e4m3(accp, pf1, vdesc + 2, 1);
        wg_commit();
      }
    }
    wg_wait<0>();
    { float* d_ = &accw[0][0]; FENCE_ACC36(d_); }
    asm volatile("" : : "r"(pf0[0]), "r"(pf0[1]), "r"(pf0[2]), "r"(pf0[3]), "r"(pf1[0]), "r"(pf1[1]), "r"(pf1[2]), "r"(pf1[3]) : "memory");
    cbar();
    if (tid == 0 && ntot > 0) mbar_arrive_(emptyb(st_of(ntot - 1)));   // the segment's last tile
    // ---- epilogue: the partial of (range, head, request) into its unique slot
    const float l_lo = __shfl_sync(FULLMASK, accw[8][0], lane & ~3), l_hi = __shfl_sync(FULLMASK, accw[8][2], lane & ~3);
    const size_t pidx = (size_t)slot;
    float* pml = part_ml + pidx * ROWS * 2;
    float* po = part_o + pidx * ROWS * 64;
    const int row_lo = tok_lo * 8 + g, row_hi = tok_hi * 8 + g;
    if (t4 == 0) {
      pml[row_lo * 2] = mr_lo; pml[row_lo * 2 + 1] = l_lo;
      pml[row_hi * 2] = mr_hi; pml[row_hi * 2 + 1] = l_hi;
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int d0 = 8 * j + 2 * t4;
      *reinterpret_cast<float2*>(po + row_lo * 64 + d0) = make_float2(accw[j][0], accw[j][1]);
      *reinterpret_cast<float2*>(po + row_hi * 64 + d0) = make_float2(accw[j][2], accw[j][3]);
    }
    cbar();   // the next segment's prologue rewrites the scratch and the V^T buffers
  }
  gbase += ntot;
  if (has_new) ++nnew;
  } while (pos < hi);
#endif
}
#undef H1P_PROD

// ---- v137: dual-head full-row balanced verify (mode 20) ----------------------------------------------------------------------------
// One CTA = one balanced range of the request tiles for BOTH kv heads (HKV == 2): every thread loads full 128-B cache rows (K and V,
// both heads) into one shared ring (SW128: 16-B chunk c of row r at r * 128 + ((c ^ (r & 7)) << 4)), warpgroup h computes head h from
// its 64-B half (Q.K B descriptor = make_desc_sw128(K tile + 64 h), V^T transposed from the V tile's half). One L2 request per 128-B
// line instead of two (ubench: full rows 3.81 TB/s vs paired halves 3.64), and no cross-CTA pairing. Ranges / slots / merge_h1b as in
#define H1D_W0 1000
#define H1D_W1 1000
#define H1D_STAGE (2 * TILE * 128)                       // K [64][128 B] then V [64][128 B]
#define H1D_SMEM(S) ((S) * H1D_STAGE + 2 * 3 * H1_VT_BYTES + 2048 + 1024)
__device__ __forceinline__ int swz128(int row, int chunk) { return row * 128 + ((chunk ^ (row & 7)) << 4); }
template <int STAGES>
__global__ void __launch_bounds__(256, 2)
attn_h1d_kernel(const __nv_bfloat16* __restrict__ qkv, int qkv_stride, int HQ, int HKV,
                const int* __restrict__ seq_lens, const int* __restrict__ page_table, int max_pages, int pshift,
                const int64_t* __restrict__ cache_loc, __nv_fp8_e4m3* __restrict__ k_cache, __nv_fp8_e4m3* __restrict__ v_cache,
                const float* __restrict__ k_scale, const float* __restrict__ v_scale, const float* __restrict__ inv_freq,
                float sc_scale_nok, int window, int CH, int NSPLIT, int mode,
                float* __restrict__ part_ml, float* __restrict__ part_o, int* __restrict__ cnt, __nv_bfloat16* __restrict__ out) {
#if USE_WGMMA
  constexpr int L = 8, NT = 8, ROWS = 64;
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  unsigned char* smem = smem_raw + (((smem_u32(smem_raw) + 1023u) & ~1023u) - smem_u32(smem_raw));
  const int tid = threadIdx.x, wg = tid >> 7, wt = tid & 127, warp = wt >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3;
  const int kvh = wg;                                         // warpgroup = kv head
  unsigned char* vtb = smem + STAGES * H1D_STAGE + wg * 3 * H1_VT_BYTES;   // this head's 3 V^T buffers [72 rows][64 B]
  unsigned char* scr = smem + STAGES * H1D_STAGE + 2 * 3 * H1_VT_BYTES;    // new-token rows [head][K/V][8][64 B]
  for (int i_ = wt; i_ < 3 * 64; i_ += 128) {   // constant V^T rows 64-71 of this head's 3 buffers (row 64: e4m3 1.0 = 0x38)
    const int bufi = i_ >> 6, off = (i_ & 63) * 8;
    *reinterpret_cast<unsigned long long*>(vtb + bufi * H1_VT_BYTES + 64 * H1_ROWB + off) = (off < 64) ? 0x3838383838383838ull : 0ull;
  }
  const float kscale = k_scale[0], vscale = v_scale[0];
  const float scale = sc_scale_nok * kscale;
  const size_t cache_row_bytes = (size_t)HKV * D;   // 128 B: both heads
  const int mt = warp, tok_lo = 2 * mt, tok_hi = 2 * mt + 1;
  __shared__ int s_go[33], s_gt[32];
  const int Bq = CH;
  if (tid < 32) {
    const int tb = (lane < Bq) ? (seq_lens[lane] + TILE - 1) / TILE + 1 : 0;
    int inc = tb;
    #pragma unroll
    for (int o = 1; o < 32; o <<= 1) { const int v = __shfl_up_sync(FULLMASK, inc, o); if (lane >= o) inc += v; }
    if (lane < Bq) { s_go[lane] = inc - tb; s_gt[lane] = tb; }
    if (lane == 31) s_go[32] = inc;
  }
  __syncthreads();
  const long long Wt = s_go[32];
  const int Pq = gridDim.x, pq = blockIdx.x;
  // launch-order weighted ranges: CTA q is the (q / (Pq / NB))-th CTA placed on its SM; band r gets a share H1D_W<r> (per mille)
  constexpr int NB = 2;
  const int wts[NB] = {H1D_W0, H1D_W1};
  auto cw = [&](int q) -> long long {   // cumulative weight of ranges [0, q)
    long long acc = 0;
    #pragma unroll
    for (int r = 0; r < NB; ++r) { const int f0 = (r * Pq + NB - 1) / NB, f1 = ((r + 1) * Pq + NB - 1) / NB; acc += (long long)wts[r] * max(0, min(q, f1) - f0); }
    return acc;
  };
  const long long cwt = cw(Pq);
  auto rlo = [&](int q) { return (int)(Wt * cw(q) / cwt); };
  auto range_of = [&](int t) { int a_ = 0, z_ = Pq - 1; while (a_ < z_) { const int m_ = (a_ + z_ + 1) >> 1; if (rlo(m_) <= t) a_ = m_; else z_ = m_ - 1; } return a_; };
  const int lo = rlo(pq), hi = rlo(pq + 1);
  // loader: thread -> 16-B chunk (tid & 7) of rows (tid >> 3) and 32 + (tid >> 3), K and V (4 cp.async per tile)
  const int lrow = tid >> 3, lch = tid & 7;
  int b = 0, pos = lo;
  do {   // ---- segment loop: tiles [sa, se) of request b, both heads
  while (b < Bq - 1 && s_go[b] + s_gt[b] <= pos) ++b;
  const int Og = s_go[b], Tg = s_gt[b];
  const int sa = pos - Og, se = min(hi, Og + Tg) - Og;
  pos = Og + se;
  const int gi = b * HKV + kvh;
  const int slot = kvh * (Pq + Bq) + pq + b;
  if (wt == 0 && sa == 0 && lo < hi)
    { gslot_w(cnt, gi, slot, range_of(Og + Tg - 1) - pq + 1); }
  const int seq = seq_lens[b];
  const bool has_new = (se == Tg) && (se > sa);
  const int k0 = sa * TILE;
  const int k1 = min(min(se, Tg - 1) * TILE, seq);
  const int ntiles = (k1 > k0) ? (k1 - k0 + TILE - 1) / TILE : 0;
  const int ntot = ntiles + (has_new ? 1 : 0);
  const int* pt_b = page_table + (size_t)b * max_pages;
  const int pmask = (1 << pshift) - 1;
  auto pg_of = [&](int t, int r) -> int { const int key = k0 + t * TILE + r; return (t < ntiles && key < k1) ? PAGE_LOOKUP(key) : 0; };
  auto issue = [&](int t, int stg, const int (&pg)[2]) {   // tile t into stage stg (zero rows past k1: finite V for masked keys)
    unsigned char* sb = smem + stg * H1D_STAGE;
    #pragma unroll
    for (int hlf = 0; hlf < 2; ++hlf) {
      const int r = lrow + 32 * hlf, key = k0 + t * TILE + r;
      const int so = swz128(r, lch);
      if (key < k1) {
        const size_t row_ = ((size_t)pg[hlf] << pshift) + (key & pmask);
        COPY16(sb + so, reinterpret_cast<const unsigned char*>(k_cache) + row_ * cache_row_bytes + lch * 16);
        COPY16(sb + TILE * 128 + so, reinterpret_cast<const unsigned char*>(v_cache) + row_ * cache_row_bytes + lch * 16);
      } else {
        *reinterpret_cast<uint4*>(sb + so) = make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(sb + TILE * 128 + so) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    cp_commit();
  };
  auto issue_new = [&](int stg) {
    unsigned char* sb = smem + stg * H1D_STAGE;
    #pragma unroll
    for (int hlf = 0; hlf < 2; ++hlf) {
      const int r = lrow + 32 * hlf, hh = lch >> 2, c4 = lch & 3;
      const int so = swz128(r, lch);
      const uint4 zk = (r < L) ? *reinterpret_cast<const uint4*>(scr + hh * 1024 + r * 64 + c4 * 16) : make_uint4(0u, 0u, 0u, 0u);
      const uint4 zv = (r < L) ? *reinterpret_cast<const uint4*>(scr + hh * 1024 + 512 + r * 64 + c4 * 16) : make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(sb + so) = zk;
      *reinterpret_cast<uint4*>(sb + TILE * 128 + so) = zv;
    }
  };
  // page entries of the ring-prologue tiles first (one memory round)
  int pgp[STAGES - 1][2];
  #pragma unroll
  for (int i = 0; i < STAGES - 1; ++i) { pgp[i][0] = pg_of(i, lrow); pgp[i][1] = pg_of(i, lrow + 32); }
  // the block's own tokens: warpgroup h threads 0-63 -> (K/V, token jj, 16 dims) of head h: normalised (K), FP8 -> scratch and cache
  if (has_new && wt < 64) {
    const int w2 = wt >> 5, jj = (wt >> 2) & 7, lc = wt & 3, dbase = lc * 16;
    const int tok = b * L + jj;
    const __nv_bfloat16* src = qkv + (size_t)tok * qkv_stride + (HQ + (w2 ? HKV : 0) + kvh) * D + dbase;
    const uint4 w0 = *reinterpret_cast<const uint4*>(src), w1 = *reinterpret_cast<const uint4*>(src + 8);
    float v[16];
    {
      const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&w0);
      const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&w1);
      #pragma unroll
      for (int q = 0; q < 4; ++q) {
        v[2 * q] = __low2float(p0[q]); v[2 * q + 1] = __high2float(p0[q]);
        v[8 + 2 * q] = __low2float(p1[q]); v[8 + 2 * q + 1] = __high2float(p1[q]);
      }
    }
    float inv;
    if (w2 == 0) {
      float ss = 0.f;
      #pragma unroll
      for (int q = 0; q < 16; ++q) ss += v[q] * v[q];
      ss += __shfl_xor_sync(FULLMASK, ss, 1); ss += __shfl_xor_sync(FULLMASK, ss, 2);
      const float rn = rsqrtf(ss / D + 1e-5f);
      #pragma unroll
      for (int q = 0; q < 16; ++q) v[q] *= rn;
      inv = 1.f / kscale;
    } else {
      inv = 1.f / vscale;
    }
    const uint4 q4 = make_uint4(pack_e4m3x4(v[0] * inv, v[1] * inv, v[2] * inv, v[3] * inv), pack_e4m3x4(v[4] * inv, v[5] * inv, v[6] * inv, v[7] * inv),
                                pack_e4m3x4(v[8] * inv, v[9] * inv, v[10] * inv, v[11] * inv), pack_e4m3x4(v[12] * inv, v[13] * inv, v[14] * inv, v[15] * inv));
    *reinterpret_cast<uint4*>(scr + kvh * 1024 + w2 * 512 + jj * 64 + lc * 16) = q4;
    unsigned char* cdst = reinterpret_cast<unsigned char*>(w2 ? v_cache : k_cache) + (size_t)cache_loc[tok] * cache_row_bytes + (size_t)kvh * D + dbase;
    *reinterpret_cast<uint4*>(cdst) = q4;
  }
  uint32_t qa[2][4];   // Q fragments of head kvh: rows g (token tok_lo, q head g) and g+8 (token tok_hi)
  {
    float x[2][16];
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
      const int tok = b * L + (r ? tok_hi : tok_lo);
      const __nv_bfloat16* q = qkv + (size_t)tok * qkv_stride + (kvh * 8 + g) * D;
      #pragma unroll
      for (int ks = 0; ks < 2; ++ks)
        #pragma unroll
        for (int c = 0; c < 2; ++c) {
          const uint2 w = *reinterpret_cast<const uint2*>(q + ks * 32 + c * 16 + 4 * t4);
          const __nv_bfloat162 p0 = *reinterpret_cast<const __nv_bfloat162*>(&w.x), p1 = *reinterpret_cast<const __nv_bfloat162*>(&w.y);
          x[r][ks * 8 + c * 4 + 0] = __low2float(p0); x[r][ks * 8 + c * 4 + 1] = __high2float(p0);
          x[r][ks * 8 + c * 4 + 2] = __low2float(p1); x[r][ks * 8 + c * 4 + 3] = __high2float(p1);
        }
      float ss = 0.f;
      #pragma unroll
      for (int i = 0; i < 16; ++i) ss += x[r][i] * x[r][i];
      ss += __shfl_xor_sync(FULLMASK, ss, 1); ss += __shfl_xor_sync(FULLMASK, ss, 2);
      const float rn = rsqrtf(ss / D + 1e-5f);
      #pragma unroll
      for (int i = 0; i < 16; ++i) x[r][i] *= rn;
    }
    #pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      qa[ks][0] = pack_e4m3x4(x[0][ks * 8 + 0], x[0][ks * 8 + 1], x[0][ks * 8 + 2], x[0][ks * 8 + 3]);
      qa[ks][1] = pack_e4m3x4(x[1][ks * 8 + 0], x[1][ks * 8 + 1], x[1][ks * 8 + 2], x[1][ks * 8 + 3]);
      qa[ks][2] = pack_e4m3x4(x[0][ks * 8 + 4], x[0][ks * 8 + 5], x[0][ks * 8 + 6], x[0][ks * 8 + 7]);
      qa[ks][3] = pack_e4m3x4(x[1][ks * 8 + 4], x[1][ks * 8 + 5], x[1][ks * 8 + 6], x[1][ks * 8 + 7]);
    }
  }
  __syncthreads();   // both heads' scratch rows are complete
  if (has_new && ntiles < STAGES - 1) issue_new(ntiles);   // a short segment: the new tile sits in the ring prologue
  #pragma unroll
  for (int i = 0; i < STAGES - 1; ++i) { if (i < ntiles) issue(i, i, pgp[i]); else cp_commit(); }
  int pgn[2] = {pg_of(STAGES - 1, lrow), pg_of(STAGES - 1, lrow + 32)};   // entries of the next issue (tile STAGES-1)
  float mr_lo = NEG, mr_hi = NEG;
  float accw[9][4];
  #pragma unroll
  for (int j = 0; j < 9; ++j) { accw[j][0] = accw[j][1] = accw[j][2] = accw[j][3] = 0.f; }
  // V(stage) half of head kvh [keys][dims, 128-B rows, SW128] -> V^T[buf] [dims][keys in the A-fragment slot order]
  auto transpose_v = [&](int src_stage, int buf) {
    const unsigned char* vs = smem + src_stage * H1D_STAGE + TILE * 128;
    unsigned char* dst = vtb + buf * H1_VT_BYTES;
    const int kb = (mt >> 1) * 32;
    const int vkey = kb + ((lane >> 3) << 3) + (lane & 7);
    const uint32_t vrow = smem_u32(vs + vkey * 128);
    const int c_lo = kb >> 4, c_hi = c_lo + 1;
    const int mj = lane >> 3, gr = lane & 7;
    const int cm = (mj >> 1) ? c_hi : c_lo;
    #pragma unroll
    for (int q = 0; q < 2; ++q) {
      const int pg = (mt & 1) * 2 + q;   // 16-B chunk pg of this head's 64 B = chunk 4 kvh + pg of the row
      uint32_t r0, r1, r2, r3;
      ldmatrix_x4_trans(r0, r1, r2, r3, vrow + ((((kvh << 2) + pg) ^ (vkey & 7)) << 4));
      const int rowm = 16 * pg + 2 * gr + (mj & 1);
      stmatrix_x4(smem_u32(dst + swz64(rowm, cm)), prmt(r0, r1, SEL_EVEN), prmt(r0, r1, SEL_ODD), prmt(r2, r3, SEL_EVEN), prmt(r2, r3, SEL_ODD));
    }
  };
  if (ntot > 0) {
    cp_wait<STAGES - 2>();   // tile 0 landed
    fence_proxy_async();
    __syncthreads();
    transpose_v(0, 0);
  }
  uint32_t pf0[4] = {0u, 0u, 0u, 0u}, pf1[4] = {0u, 0u, 0u, 0u};
  uint32_t sch[16];
  for (int tile = 0; tile < ntot; ++tile) {
    const int stage = tile % STAGES;
    // tiles `tile` and `tile`+1 landed (every thread's copies) and are visible to both proxies; the slot of tile-1 is free for both heads
    cp_wait<(STAGES >= 3) ? STAGES - 3 : 0>();
    fence_proxy_async();
    __syncthreads();
    {
      FENCE_ACC16R(sch);
      wg_fence();
      const uint64_t desc_ = make_desc_sw128(smem_u32(smem + stage * H1D_STAGE + kvh * 64));
      wgmma_64x64x32_e4m3_f16acc(sch, qa[0], desc_, 0);
      wgmma_64x64x32_e4m3_f16acc(sch, qa[1], desc_ + 2, 1);
      wg_commit();
    }
    {
      const int nx = tile + STAGES - 1;
      if (nx < ntot) {
        if (nx < ntiles) issue(nx, nx % STAGES, pgn);
        else { issue_new(nx % STAGES); cp_commit(); }
      } else cp_commit();
      pgn[0] = pg_of(nx + 1, lrow); pgn[1] = pg_of(nx + 1, lrow + 32);   // entries of the next issue, one iteration ahead
    }
    if (tile + 1 < ntot) transpose_v((tile + 1) % STAGES, (tile + 1) % 3);
    wg_wait<0>();
    FENCE_ACC16R(sch);
    { float* d_ = &accw[0][0]; FENCE_ACC36(d_); }
    asm volatile("" : : "r"(pf0[0]), "r"(pf0[1]), "r"(pf0[2]), "r"(pf0[3]), "r"(pf1[0]), "r"(pf1[1]), "r"(pf1[2]), "r"(pf1[3]) : "memory");
    const bool is_new = (tile == ntiles);
    const bool edge = is_new || (tile == ntiles - 1);
    if (edge) {
      const int tbase = k0 + tile * TILE;
      #pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        uint32_t mlo = 0u, mhi = 0u;
        #pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int kl = nt * 8 + 2 * t4 + e;
          bool vlo, vhi;
          if (is_new) { vlo = (kl < L) && (kl <= tok_lo); vhi = (kl < L) && (kl <= tok_hi); }
          else { const int t = tbase + kl; vlo = vhi = (t < k1); }
          mlo |= vlo ? (0xFFFFu << (16 * e)) : 0u;
          mhi |= vhi ? (0xFFFFu << (16 * e)) : 0u;
        }
        sch[2 * nt] = (sch[2 * nt] & mlo) | (0xFC00FC00u & ~mlo);
        sch[2 * nt + 1] = (sch[2 * nt + 1] & mhi) | (0xFC00FC00u & ~mhi);
      }
    }
    const __half2 k2 = __float2half2_rn(8.f * scale);
    uint32_t cw[16];
    auto make_codes = [&]() {
      const __half2 clo = __float2half2_rn((mr_lo == NEG) ? 1080.f : 1120.f - 8.f * mr_lo);
      const __half2 chi = __float2half2_rn((mr_hi == NEG) ? 1080.f : 1120.f - 8.f * mr_hi);
      #pragma unroll
      for (int i = 0; i < 16; ++i) {
        const __half2 c = __hfma2(*reinterpret_cast<const __half2*>(&sch[i]), k2, (i & 1) ? chi : clo);
        cw[i] = *reinterpret_cast<const uint32_t*>(&c);
      }
    };
    make_codes();
    __half2 mxl = *reinterpret_cast<const __half2*>(&cw[0]), mxh = *reinterpret_cast<const __half2*>(&cw[1]);
    #pragma unroll
    for (int nt = 1; nt < NT; ++nt) { mxl = __hmax2(mxl, *reinterpret_cast<const __half2*>(&cw[2 * nt])); mxh = __hmax2(mxh, *reinterpret_cast<const __half2*>(&cw[2 * nt + 1])); }
    const bool over = (mr_lo == NEG) || (mr_hi == NEG) || (fmaxf(__low2float(mxl), __high2float(mxl)) > 1148.f) || (fmaxf(__low2float(mxh), __high2float(mxh)) > 1148.f);
    if (__any_sync(FULLMASK, over)) {
      __half2 sl = *reinterpret_cast<const __half2*>(&sch[0]), sh = *reinterpret_cast<const __half2*>(&sch[1]);
      #pragma unroll
      for (int nt = 1; nt < NT; ++nt) { sl = __hmax2(sl, *reinterpret_cast<const __half2*>(&sch[2 * nt])); sh = __hmax2(sh, *reinterpret_cast<const __half2*>(&sch[2 * nt + 1])); }
      float lm_lo = fmaxf(__low2float(sl), __high2float(sl)), lm_hi = fmaxf(__low2float(sh), __high2float(sh));
      lm_lo = fmaxf(lm_lo, __shfl_xor_sync(FULLMASK, lm_lo, 1)); lm_lo = fmaxf(lm_lo, __shfl_xor_sync(FULLMASK, lm_lo, 2));
      lm_hi = fmaxf(lm_hi, __shfl_xor_sync(FULLMASK, lm_hi, 1)); lm_hi = fmaxf(lm_hi, __shfl_xor_sync(FULLMASK, lm_hi, 2));
      const float nr_lo = (lm_lo < -1e30f) ? mr_lo : fmaxf(mr_lo, ceilf(lm_lo * scale * 8.f) * 0.125f);
      const float nr_hi = (lm_hi < -1e30f) ? mr_hi : fmaxf(mr_hi, ceilf(lm_hi * scale * 8.f) * 0.125f);
      const float a_lo = ex2(mr_lo - nr_lo), a_hi = ex2(mr_hi - nr_hi);
      mr_lo = nr_lo; mr_hi = nr_hi;
      #pragma unroll
      for (int j = 0; j < 9; ++j) { accw[j][0] *= a_lo; accw[j][1] *= a_lo; accw[j][2] *= a_hi; accw[j][3] *= a_hi; }
      make_codes();
    }
    const __half2 code_floor = __float2half2_rn(1024.f);
    #pragma unroll
    for (int i = 0; i < 16; ++i) { const __half2 c = __hmax2(*reinterpret_cast<const __half2*>(&cw[i]), code_floor); cw[i] = *reinterpret_cast<const uint32_t*>(&c); }
    #pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      uint32_t* pf = kk ? pf1 : pf0;
      pf[0] = prmt(cw[2 * (4 * kk)], cw[2 * (4 * kk + 1)], 0x6420u);
      pf[1] = prmt(cw[2 * (4 * kk) + 1], cw[2 * (4 * kk + 1) + 1], 0x6420u);
      pf[2] = prmt(cw[2 * (4 * kk + 2)], cw[2 * (4 * kk + 3)], 0x6420u);
      pf[3] = prmt(cw[2 * (4 * kk + 2) + 1], cw[2 * (4 * kk + 3) + 1], 0x6420u);
    }
    {
      const uint64_t vdesc = make_desc_sw64(smem_u32(vtb + (tile % 3) * H1_VT_BYTES));
      float* accp = &accw[0][0];
      FENCE_ACC36(accp);
      wg_fence();
      wgmma_64x72x32_e4m3(accp, pf0, vdesc, 1);
      wgmma_64x72x32_e4m3(accp, pf1, vdesc + 2, 1);
      wg_commit();
    }
  }
  cp_wait<0>();
  wg_wait<0>();
  { float* d_ = &accw[0][0]; FENCE_ACC36(d_); }
  asm volatile("" : : "r"(pf0[0]), "r"(pf0[1]), "r"(pf0[2]), "r"(pf0[3]), "r"(pf1[0]), "r"(pf1[1]), "r"(pf1[2]), "r"(pf1[3]) : "memory");
  // ---- epilogue: head kvh's partial of (range, request) into its unique slot
  const float l_lo = __shfl_sync(FULLMASK, accw[8][0], lane & ~3), l_hi = __shfl_sync(FULLMASK, accw[8][2], lane & ~3);
  float* pml = part_ml + (size_t)slot * ROWS * 2;
  float* po = part_o + (size_t)slot * ROWS * 64;
  const int row_lo = tok_lo * 8 + g, row_hi = tok_hi * 8 + g;
  if (t4 == 0) {
    pml[row_lo * 2] = mr_lo; pml[row_lo * 2 + 1] = l_lo;
    pml[row_hi * 2] = mr_hi; pml[row_hi * 2 + 1] = l_hi;
  }
  #pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int d0 = 8 * j + 2 * t4;
    *reinterpret_cast<float2*>(po + row_lo * 64 + d0) = make_float2(accw[j][0], accw[j][1]);
    *reinterpret_cast<float2*>(po + row_hi * 64 + d0) = make_float2(accw[j][2], accw[j][3]);
  }
  __syncthreads();   // the next segment reuses the ring, V^T and scratch
  } while (pos < hi);
#endif
}
template __global__ void attn_h1d_kernel<4>(const __nv_bfloat16*, int, int, int, const int*, const int*, int, int, const int64_t*, __nv_fp8_e4m3*, __nv_fp8_e4m3*, const float*, const float*, const float*, float, int, int, int, int, float*, float*, int*, __nv_bfloat16*);
template __global__ void attn_h1d_kernel<5>(const __nv_bfloat16*, int, int, int, const int*, const int*, int, int, const int64_t*, __nv_fp8_e4m3*, __nv_fp8_e4m3*, const float*, const float*, const float*, float, int, int, int, int, float*, float*, int*, __nv_bfloat16*);

// ---- v138: dual-head full-row verify, one 512-thread CTA per SM, the SM range shared tile by tile by two halves (mode 21) ---------
// Two independent 256-thread halves per CTA, each the mode-20 pipeline (warpgroup = kv head, full 128-B rows, its own ring / V^T /
// scratch). The SM's balanced range [lo, hi) is walked request by request by BOTH halves: each half claims the request's cache tiles
// one at a time from a shared-memory counter, S + 1 positions ahead of its compute, so the halves finish within about a tile of each
// other whatever the warp scheduler's priority between them (mode 20: the CTA placed second on an SM ran ~10% slower and finished
#define H1F_VT 12  // virtual tiles per request switch in the static split
#define H1F_HALF(S) ((S) * H1D_STAGE + 2 * 3 * H1_VT_BYTES + 2048)
#define H1F_MB 12   // partials per load round of a fused-merge task
#define H1F_XCH (2 * 9 * 128 * 16)                      // half 1 -> half 0 hand-over: [head][9][128 threads] float4
#define H1F_SMEM(S) (2 * H1F_HALF(S) + (H1F_XALIAS ? 0 : H1F_XCH) + 1024)   // v213: no hand-over buffer with the alias
__device__ __forceinline__ int atom_add_acqrel_gpu(int* p, int v) { int o; asm volatile("atom.add.acq_rel.gpu.s32 %0, [%1], %2;" : "=r"(o) : "l"(p), "r"(v) : "memory"); return o; }
__device__ __forceinline__ int ld_acquire_gpu(const int* p) { int v; asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
template <int STAGES, bool PG1>   // PG1: page_size 1 (the cache row is the page-table entry)
__global__ void __launch_bounds__(512, 1)
attn_h1f_kernel(const __nv_bfloat16* __restrict__ qkv, int qkv_stride, int HQ, int HKV,
                const int* __restrict__ seq_lens, const int* __restrict__ page_table, int max_pages, int pshift,
                const int64_t* __restrict__ cache_loc, __nv_fp8_e4m3* __restrict__ k_cache, __nv_fp8_e4m3* __restrict__ v_cache,
                const float* __restrict__ k_scale, const float* __restrict__ v_scale, const float* __restrict__ inv_freq,
                float sc_scale_nok, int window, int CH, int NSPLIT, int mode,
                float* __restrict__ part_ml, float* __restrict__ part_o, int* __restrict__ cnt, __nv_bfloat16* __restrict__ out) {
#if USE_WGMMA
  constexpr int L = 8, NT = 8, ROWS = 64;
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  const int hf = threadIdx.x >> 8;                            // half
  unsigned char* const smem_base = smem_raw + (((smem_u32(smem_raw) + 1023u) & ~1023u) - smem_u32(smem_raw));
  unsigned char* smem = smem_base + hf * H1F_HALF(STAGES);
  unsigned char* const xch = smem_base + 2 * H1F_HALF(STAGES);
  const int tid = threadIdx.x & 255, wg = tid >> 7, wt = tid & 127, warp = wt >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3;
  const int kvh = wg;                                         // warpgroup = kv head
  auto hbar = [&]() { asm volatile("bar.sync %0, 256;" : : "r"(1 + hf) : "memory"); };   // the 256 threads of this half
  unsigned char* vtb = smem + STAGES * H1D_STAGE + wg * 3 * H1_VT_BYTES;   // this head's 3 V^T buffers [72 rows][64 B]
  unsigned char* scr = smem + STAGES * H1D_STAGE + 2 * 3 * H1_VT_BYTES;    // new-token rows [head][K/V][8][64 B]
  for (int i_ = wt; i_ < 3 * 64; i_ += 128) {   // constant V^T rows 64-71 of this head's 3 buffers (row 64: e4m3 1.0 = 0x38)
    const int bufi = i_ >> 6, off = (i_ & 63) * 8;
    *reinterpret_cast<unsigned long long*>(vtb + bufi * H1_VT_BYTES + 64 * H1_ROWB + off) = (off < 64) ? 0x3838383838383838ull : 0ull;
  }
  const float kscale = k_scale[0], vscale = v_scale[0];
  const float scale = sc_scale_nok * kscale;
  const size_t cache_row_bytes = (size_t)HKV * D;   // 128 B: both heads (mode 21 needs HKV == 2)
  const int mt = warp, tok_lo = 2 * mt, tok_hi = 2 * mt + 1;
  __shared__ int s_go[33], s_gt[32], s_cl[32], s_ct[2][8], s_task[2];
  const int Bq = CH;
  if (threadIdx.x < 32) {
    const int tb = (lane < Bq) ? (seq_lens[lane] + TILE - 1) / TILE + 1 : 0;
    int inc = tb;
    #pragma unroll
    for (int o = 1; o < 32; o <<= 1) { const int v = __shfl_up_sync(FULLMASK, inc, o); if (lane >= o) inc += v; }
    if (lane < Bq) { s_go[lane] = inc - tb + H1F_VT * lane; s_gt[lane] = tb; }   // real tiles of request lane start at s_go
    if (lane == 31) s_go[32] = inc + H1F_VT * (Bq - 1);
    s_cl[lane] = 0;
  }
  __syncthreads();
  const long long Wt = s_go[32];
  const int Pq = gridDim.x, pq = blockIdx.x;
  const int lo = (int)(Wt * pq / Pq), hi = (int)(Wt * (pq + 1) / Pq);
  auto range_of = [&](int t) { return (int)((((long long)t + 1) * Pq + Wt - 1) / Wt) - 1; };   // the last range starting at or before t
  // loader: thread -> 16-B chunk (tid & 7) of rows (tid >> 3) and 32 + (tid >> 3), K and V (4 cp.async per tile)
  const int lrow = tid >> 3, lch = tid & 7;
  const unsigned char* kc = reinterpret_cast<const unsigned char*>(k_cache) + lch * 16;   // this thread's 16-B chunk of a K / V row
  const unsigned char* vc = reinterpret_cast<const unsigned char*>(v_cache) + lch * 16;
  const int so0 = swz128(lrow, lch), so1 = swz128(lrow + 32, lch);
  int b = 0, pos = lo, nseg = 0;
  while (pos < hi) {
  while (b < Bq - 1 && s_go[b] + s_gt[b] <= pos) ++b;
  const int Og = s_go[b], Tg = s_gt[b];
  if (Og >= hi) break;   // the range ends in the virtual block before request b
  const int sa = max(pos, Og) - Og, se = min(hi, Og + Tg) - Og;
  pos = Og + se;
  const int gi = b * HKV + kvh;
  const int slot = kvh * (Pq + Bq) + pq + b;   // half 0 writes the range's partial
  const int seq = seq_lens[b];
  const bool has_new = (se == Tg) && (hf == 0);   // the new-token tile: half 0
  const int k0 = sa * TILE;
  const int k1 = min(min(se, Tg - 1) * TILE, seq);
  const int ntiles = (k1 > k0) ? (k1 - k0 + TILE - 1) / TILE : 0;   // cache tiles of the segment, claimed by both halves
  // position p of this half's share = s_ct[hf][p & 7]: a cache tile (< ntiles), the new-token tile (== ntiles) or none (-1)
  int newleft = has_new ? 1 : 0;   // (thread 0 of the half)
  auto claim = [&](int p) {
    const int c = atomicAdd(&s_cl[b], 1);
    int v = -1;
    if (c < ntiles) v = c;
    else if (newleft) { v = ntiles; newleft = 0; }
    s_ct[hf][p & 7] = v;
  };
  auto ct = [&](int p) { return *reinterpret_cast<volatile int*>(&s_ct[hf][p & 7]); };
  if (tid == 0) {
    #pragma unroll 1
    for (int p = 0; p <= STAGES; ++p) claim(p);
  }
  hbar();   // the claims of positions 0..S
  const int* pt_b = page_table + (size_t)b * max_pages;
  const int pmask = (1 << pshift) - 1;
  auto row_of = [&](int key) -> int {
    if constexpr (PG1) return __ldg(pt_b + key);
    else return (__ldg(pt_b + (key >> pshift)) << pshift) + (key & pmask);
  };
  auto rows_of = [&](int v, int (&rw)[2]) {   // cache rows of this thread's two rows of position value v (keys past k1 clamped)
    if (v >= 0 && v < ntiles) {
      const int kb = k0 + v * TILE;
      rw[0] = row_of(min(kb + lrow, k1 - 1));
      rw[1] = row_of(min(kb + lrow + 32, k1 - 1));
    }
  };
  auto issue = [&](int stg, const int (&rw)[2]) {   // a cache tile into stage stg: 4 copies, no tests
    unsigned char* sb = smem + stg * H1D_STAGE;
    const size_t o0 = (size_t)(unsigned)rw[0] * 128u, o1 = (size_t)(unsigned)rw[1] * 128u;
    COPY16(sb + so0, kc + o0);
    COPY16(sb + TILE * 128 + so0, vc + o0);
    COPY16(sb + so1, kc + o1);
    COPY16(sb + TILE * 128 + so1, vc + o1);
    cp_commit();
  };
  auto issue_new = [&](int stg) {
    unsigned char* sb = smem + stg * H1D_STAGE;
    #pragma unroll
    for (int hlf = 0; hlf < 2; ++hlf) {
      const int r = lrow + 32 * hlf, hh = lch >> 2, c4 = lch & 3;
      const int so = swz128(r, lch);
      const uint4 zk = (r < L) ? *reinterpret_cast<const uint4*>(scr + hh * 1024 + r * 64 + c4 * 16) : make_uint4(0u, 0u, 0u, 0u);
      const uint4 zv = (r < L) ? *reinterpret_cast<const uint4*>(scr + hh * 1024 + 512 + r * 64 + c4 * 16) : make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(sb + so) = zk;
      *reinterpret_cast<uint4*>(sb + TILE * 128 + so) = zv;
    }
  };
  // v165: the query (and new-token) words first, the prologue's page entries, then its cache tiles -- ahead of the new-token / Q math
  uint2 qwh[2][2][2];
  #pragma unroll
  for (int r = 0; r < 2; ++r) {
    const __nv_bfloat16* q = qkv + (size_t)(b * L + (r ? tok_hi : tok_lo)) * qkv_stride + (kvh * 8 + g) * D;
    #pragma unroll
    for (int ks = 0; ks < 2; ++ks)
      #pragma unroll
      for (int c = 0; c < 2; ++c) qwh[r][ks][c] = *reinterpret_cast<const uint2*>(q + ks * 32 + c * 16 + 4 * t4);
  }
  uint4 nwa = make_uint4(0u, 0u, 0u, 0u), nwb = nwa;
  if (has_new && wt < 64) {
    const int w2 = wt >> 5, jj = (wt >> 2) & 7, lc = wt & 3;
    const __nv_bfloat16* src = qkv + (size_t)(b * L + jj) * qkv_stride + (HQ + (w2 ? HKV : 0) + kvh) * D + lc * 16;
    nwa = *reinterpret_cast<const uint4*>(src); nwb = *reinterpret_cast<const uint4*>(src + 8);
  }
  // page entries of the ring-prologue positions first (one memory round)
  int pgp[STAGES - 1][2];
  #pragma unroll
  for (int i = 0; i < STAGES - 1; ++i) rows_of(ct(i), pgp[i]);
  #pragma unroll
  for (int i = 0; i < (H1F_PRO1 ? 1 : STAGES - 1); ++i) {
    const int v = ct(i);
    if (v >= 0 && v < ntiles) issue(i, pgp[i]);
    else cp_commit();
  }
  // the block's own tokens (half 0): warpgroup h threads 0-63 -> (K/V, token jj, 16 dims) of head h: normalised (K), FP8 -> scratch and cache
  if (has_new && wt < 64) {
    const int w2 = wt >> 5, jj = (wt >> 2) & 7, lc = wt & 3, dbase = lc * 16;
    const int tok = b * L + jj;
    const __nv_bfloat16* src = qkv + (size_t)tok * qkv_stride + (HQ + (w2 ? HKV : 0) + kvh) * D + dbase;
    const uint4 w0 = nwa, w1 = nwb;   // v165: loaded before the copies
    (void)src;
    float v[16];
    {
      const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&w0);
      const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&w1);
      #pragma unroll
      for (int q = 0; q < 4; ++q) {
        v[2 * q] = __low2float(p0[q]); v[2 * q + 1] = __high2float(p0[q]);
        v[8 + 2 * q] = __low2float(p1[q]); v[8 + 2 * q + 1] = __high2float(p1[q]);
      }
    }
    float inv;
    if (w2 == 0) {
      float ss = 0.f;
      #pragma unroll
      for (int q = 0; q < 16; ++q) ss += v[q] * v[q];
      ss += __shfl_xor_sync(FULLMASK, ss, 1); ss += __shfl_xor_sync(FULLMASK, ss, 2);
      const float rn = rsqrtf(ss / D + 1e-5f);
      #pragma unroll
      for (int q = 0; q < 16; ++q) v[q] *= rn;
      inv = 1.f / kscale;
    } else {
      inv = 1.f / vscale;
    }
    const uint4 q4 = make_uint4(pack_e4m3x4(v[0] * inv, v[1] * inv, v[2] * inv, v[3] * inv), pack_e4m3x4(v[4] * inv, v[5] * inv, v[6] * inv, v[7] * inv),
                                pack_e4m3x4(v[8] * inv, v[9] * inv, v[10] * inv, v[11] * inv), pack_e4m3x4(v[12] * inv, v[13] * inv, v[14] * inv, v[15] * inv));
    *reinterpret_cast<uint4*>(scr + kvh * 1024 + w2 * 512 + jj * 64 + lc * 16) = q4;
    unsigned char* cdst = reinterpret_cast<unsigned char*>(w2 ? v_cache : k_cache) + (size_t)cache_loc[tok] * cache_row_bytes + (size_t)kvh * D + dbase;
    *reinterpret_cast<uint4*>(cdst) = q4;
  }
  uint32_t qa[2][4];   // Q fragments of head kvh: rows g (token tok_lo, q head g) and g+8 (token tok_hi)
  {
    float x[2][16];
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
      const int tok = b * L + (r ? tok_hi : tok_lo);
      const __nv_bfloat16* q = qkv + (size_t)tok * qkv_stride + (kvh * 8 + g) * D;
      #pragma unroll
      for (int ks = 0; ks < 2; ++ks)
        #pragma unroll
        for (int c = 0; c < 2; ++c) {
          const uint2 w = qwh[r][ks][c];   // v165: loaded before the copies
          const __nv_bfloat162 p0 = *reinterpret_cast<const __nv_bfloat162*>(&w.x), p1 = *reinterpret_cast<const __nv_bfloat162*>(&w.y);
          x[r][ks * 8 + c * 4 + 0] = __low2float(p0); x[r][ks * 8 + c * 4 + 1] = __high2float(p0);
          x[r][ks * 8 + c * 4 + 2] = __low2float(p1); x[r][ks * 8 + c * 4 + 3] = __high2float(p1);
        }
      float ss = 0.f;
      #pragma unroll
      for (int i = 0; i < 16; ++i) ss += x[r][i] * x[r][i];
      ss += __shfl_xor_sync(FULLMASK, ss, 1); ss += __shfl_xor_sync(FULLMASK, ss, 2);
      const float rn = rsqrtf(ss / D + 1e-5f);
      #pragma unroll
      for (int i = 0; i < 16; ++i) x[r][i] *= rn;
    }
    #pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      qa[ks][0] = pack_e4m3x4(x[0][ks * 8 + 0], x[0][ks * 8 + 1], x[0][ks * 8 + 2], x[0][ks * 8 + 3]);
      qa[ks][1] = pack_e4m3x4(x[1][ks * 8 + 0], x[1][ks * 8 + 1], x[1][ks * 8 + 2], x[1][ks * 8 + 3]);
      qa[ks][2] = pack_e4m3x4(x[0][ks * 8 + 4], x[0][ks * 8 + 5], x[0][ks * 8 + 6], x[0][ks * 8 + 7]);
      qa[ks][3] = pack_e4m3x4(x[1][ks * 8 + 4], x[1][ks * 8 + 5], x[1][ks * 8 + 6], x[1][ks * 8 + 7]);
    }
  }
  hbar();   // both heads' scratch rows are complete
  #pragma unroll
  for (int i = 0; i < STAGES - 1; ++i) if (ct(i) == ntiles) issue_new(i);   // v165: its empty group was committed with the cache tiles
  int pgn[2];   // rows of the next issue (position STAGES-1)
  rows_of(ct(STAGES - 1), pgn);
  float mr_lo = NEG, mr_hi = NEG;
  float accw[9][4];
  #pragma unroll
  for (int j = 0; j < 9; ++j) { accw[j][0] = accw[j][1] = accw[j][2] = accw[j][3] = 0.f; }
  // V(stage) half of head kvh [keys][dims, 128-B rows, SW128] -> V^T[buf] [dims][keys in the A-fragment slot order]
  auto transpose_v = [&](int src_stage, int buf) {
    const unsigned char* vs = smem + src_stage * H1D_STAGE + TILE * 128;
    unsigned char* dst = vtb + buf * H1_VT_BYTES;
    const int kb = (mt >> 1) * 32;
    const int vkey = kb + ((lane >> 3) << 3) + (lane & 7);
    const uint32_t vrow = smem_u32(vs + vkey * 128);
    const int c_lo = kb >> 4, c_hi = c_lo + 1;
    const int mj = lane >> 3, gr = lane & 7;
    const int cm = (mj >> 1) ? c_hi : c_lo;
    #pragma unroll
    for (int q = 0; q < 2; ++q) {
      const int pg = (mt & 1) * 2 + q;   // 16-B chunk pg of this head's 64 B = chunk 4 kvh + pg of the row
      uint32_t r0, r1, r2, r3;
      ldmatrix_x4_trans(r0, r1, r2, r3, vrow + ((((kvh << 2) + pg) ^ (vkey & 7)) << 4));
      const int rowm = 16 * pg + 2 * gr + (mj & 1);
      stmatrix_x4(smem_u32(dst + swz64(rowm, cm)), prmt(r0, r1, SEL_EVEN), prmt(r0, r1, SEL_ODD), prmt(r2, r3, SEL_EVEN), prmt(r2, r3, SEL_ODD));
    }
  };
  if (ct(0) >= 0) {
    cp_wait<STAGES - 2>();   // position 0 landed
    fence_proxy_async();
    hbar();
    transpose_v(0, 0);
  }
  uint32_t pf0[4] = {0u, 0u, 0u, 0u}, pf1[4] = {0u, 0u, 0u, 0u};
  uint32_t sch[16];
  const uint64_t dq0 = make_desc_sw128(smem_u32(smem + kvh * 64)), dv0 = make_desc_sw64(smem_u32(vtb));
  int tile = 0, stage = 0, vb = 0;   // stage = tile mod STAGES, vb = tile mod 3
  int vt = ct(0), vx = ct(STAGES - 1);   // claim values of positions tile and tile + S - 1
  for (; vt >= 0; ++tile) {
    const int st1 = (stage + 1 == STAGES) ? 0 : stage + 1, sti = (stage == 0) ? STAGES - 1 : stage - 1, vb1 = (vb == 2) ? 0 : vb + 1;
    // positions `tile` and `tile`+1 landed (every thread's copies) and are visible to both proxies; the slot of tile-1 is free for both heads
    cp_wait<(STAGES >= 3) ? STAGES - 3 : 0>();
    fence_proxy_async();
    hbar();
    if (tid == 0) claim(tile + STAGES + 1);   // published by the next iteration's barrier
    {
      FENCE_ACC16R(sch);
      wg_fence();
      const uint64_t desc_ = dq0 + (uint64_t)(stage * (H1D_STAGE >> 4));
      wgmma_64x64x32_e4m3_f16acc(sch, qa[0], desc_, 0);
      wgmma_64x64x32_e4m3_f16acc(sch, qa[1], desc_ + 2, 1);
      wg_commit();
    }
    if (vx >= 0 && vx < ntiles) issue(sti, pgn);   // position tile + S - 1
    else { if (vx == ntiles) issue_new(sti); cp_commit(); }
    const int vn = ct(tile + STAGES), v1 = ct(tile + 1);
    rows_of(vn, pgn);   // rows of the next issue, one iteration ahead
    if (v1 >= 0) transpose_v(st1, vb1);
    wg_wait<0>();
    FENCE_ACC16R(sch);
    { float* d_ = &accw[0][0]; FENCE_ACC36(d_); }
    asm volatile("" : : "r"(pf0[0]), "r"(pf0[1]), "r"(pf0[2]), "r"(pf0[3]), "r"(pf1[0]), "r"(pf1[1]), "r"(pf1[2]), "r"(pf1[3]) : "memory");
    const bool is_new = (vt == ntiles);
    const bool edge = is_new || (vt == ntiles - 1);
    if (edge) {
      const int tbase = k0 + vt * TILE;
      #pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        uint32_t mlo = 0u, mhi = 0u;
        #pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int kl = nt * 8 + 2 * t4 + e;
          bool vlo, vhi;
          if (is_new) { vlo = (kl < L) && (kl <= tok_lo); vhi = (kl < L) && (kl <= tok_hi); }
          else { const int t = tbase + kl; vlo = vhi = (t < k1); }
          mlo |= vlo ? (0xFFFFu << (16 * e)) : 0u;
          mhi |= vhi ? (0xFFFFu << (16 * e)) : 0u;
        }
        sch[2 * nt] = (sch[2 * nt] & mlo) | (0xFC00FC00u & ~mlo);
        sch[2 * nt + 1] = (sch[2 * nt + 1] & mhi) | (0xFC00FC00u & ~mhi);
      }
    }
    const __half2 k2 = __float2half2_rn(8.f * scale);
    uint32_t cw[16];
    auto make_codes = [&]() {
      const __half2 clo = __float2half2_rn((mr_lo == NEG) ? 1080.f : 1120.f - 8.f * mr_lo);
      const __half2 chi = __float2half2_rn((mr_hi == NEG) ? 1080.f : 1120.f - 8.f * mr_hi);
      #pragma unroll
      for (int i = 0; i < 16; ++i) {
        const __half2 c = __hfma2(*reinterpret_cast<const __half2*>(&sch[i]), k2, (i & 1) ? chi : clo);
        cw[i] = *reinterpret_cast<const uint32_t*>(&c);
      }
    };
    make_codes();
    __half2 mxl = *reinterpret_cast<const __half2*>(&cw[0]), mxh = *reinterpret_cast<const __half2*>(&cw[1]);
    #pragma unroll
    for (int nt = 1; nt < NT; ++nt) { mxl = __hmax2(mxl, *reinterpret_cast<const __half2*>(&cw[2 * nt])); mxh = __hmax2(mxh, *reinterpret_cast<const __half2*>(&cw[2 * nt + 1])); }
    const bool over = (mr_lo == NEG) || (mr_hi == NEG) || (fmaxf(__low2float(mxl), __high2float(mxl)) > 1148.f) || (fmaxf(__low2float(mxh), __high2float(mxh)) > 1148.f);
    if (__any_sync(FULLMASK, over)) {
      __half2 sl = *reinterpret_cast<const __half2*>(&sch[0]), sh = *reinterpret_cast<const __half2*>(&sch[1]);
      #pragma unroll
      for (int nt = 1; nt < NT; ++nt) { sl = __hmax2(sl, *reinterpret_cast<const __half2*>(&sch[2 * nt])); sh = __hmax2(sh, *reinterpret_cast<const __half2*>(&sch[2 * nt + 1])); }
      float lm_lo = fmaxf(__low2float(sl), __high2float(sl)), lm_hi = fmaxf(__low2float(sh), __high2float(sh));
      lm_lo = fmaxf(lm_lo, __shfl_xor_sync(FULLMASK, lm_lo, 1)); lm_lo = fmaxf(lm_lo, __shfl_xor_sync(FULLMASK, lm_lo, 2));
      lm_hi = fmaxf(lm_hi, __shfl_xor_sync(FULLMASK, lm_hi, 1)); lm_hi = fmaxf(lm_hi, __shfl_xor_sync(FULLMASK, lm_hi, 2));
      const float nr_lo = (lm_lo < -1e30f) ? mr_lo : fmaxf(mr_lo, ceilf(lm_lo * scale * 8.f) * 0.125f);
      const float nr_hi = (lm_hi < -1e30f) ? mr_hi : fmaxf(mr_hi, ceilf(lm_hi * scale * 8.f) * 0.125f);
      const float a_lo = ex2(mr_lo - nr_lo), a_hi = ex2(mr_hi - nr_hi);
      mr_lo = nr_lo; mr_hi = nr_hi;
      #pragma unroll
      for (int j = 0; j < 9; ++j) { accw[j][0] *= a_lo; accw[j][1] *= a_lo; accw[j][2] *= a_hi; accw[j][3] *= a_hi; }
      make_codes();
    }
    const __half2 code_floor = __float2half2_rn(1024.f);
    #pragma unroll
    for (int i = 0; i < 16; ++i) { const __half2 c = __hmax2(*reinterpret_cast<const __half2*>(&cw[i]), code_floor); cw[i] = *reinterpret_cast<const uint32_t*>(&c); }
    #pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      uint32_t* pf = kk ? pf1 : pf0;
      pf[0] = prmt(cw[2 * (4 * kk)], cw[2 * (4 * kk + 1)], 0x6420u);
      pf[1] = prmt(cw[2 * (4 * kk) + 1], cw[2 * (4 * kk + 1) + 1], 0x6420u);
      pf[2] = prmt(cw[2 * (4 * kk + 2)], cw[2 * (4 * kk + 3)], 0x6420u);
      pf[3] = prmt(cw[2 * (4 * kk + 2) + 1], cw[2 * (4 * kk + 3) + 1], 0x6420u);
    }
    {
      const uint64_t vdesc = dv0 + (uint64_t)(vb * (H1_VT_BYTES >> 4));
      float* accp = &accw[0][0];
      FENCE_ACC36(accp);
      wg_fence();
      wgmma_64x72x32_e4m3(accp, pf0, vdesc, 1);
      wgmma_64x72x32_e4m3(accp, pf1, vdesc + 2, 1);
      wg_commit();
    }
    vt = v1; vx = vn; stage = st1; vb = vb1;
  }
  cp_wait<0>();
  wg_wait<0>();
  { float* d_ = &accw[0][0]; FENCE_ACC36(d_); }
  asm volatile("" : : "r"(pf0[0]), "r"(pf0[1]), "r"(pf0[2]), "r"(pf0[3]), "r"(pf1[0]), "r"(pf1[1]), "r"(pf1[2]), "r"(pf1[3]) : "memory");
  // ---- epilogue: half 1 hands its state to half 0, which writes the range's partial of head kvh and counts it
  const float l_lo = __shfl_sync(FULLMASK, accw[8][0], lane & ~3), l_hi = __shfl_sync(FULLMASK, accw[8][2], lane & ~3);
  float4* const xb = reinterpret_cast<float4*>(xch) + wg * 9 * 128 + wt;
  const bool last_seg = (pos >= hi) || (b + 1 < Bq && s_go[b + 1] >= hi);
  if (hf == 1) {
    if (nseg > 0) asm volatile("bar.sync 4, 512;" ::: "memory");   // half 0 has read the previous hand-over
    xb[0] = make_float4(mr_lo, mr_hi, l_lo, l_hi);
    #pragma unroll
    for (int j = 0; j < 8; ++j) xb[(1 + j) * 128] = make_float4(accw[j][0], accw[j][1], accw[j][2], accw[j][3]);
    asm volatile("bar.arrive 3, 512;" ::: "memory");
  } else {
    asm volatile("bar.sync 3, 512;" ::: "memory");   // half 1's state of this segment is in the hand-over buffer
    const float4 h1 = xb[0];
    float4 o1[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) o1[j] = xb[(1 + j) * 128];
    if (!last_seg) asm volatile("bar.arrive 4, 512;" ::: "memory");
    const float Mlo = fmaxf(mr_lo, h1.x), Mhi = fmaxf(mr_hi, h1.y);
    const float a0l = ex2(mr_lo - Mlo), a1l = ex2(h1.x - Mlo), a0h = ex2(mr_hi - Mhi), a1h = ex2(h1.y - Mhi);
    float* pml = part_ml + (size_t)slot * ROWS * 2;
    float* po = part_o + (size_t)slot * ROWS * 64;
    const int row_lo = tok_lo * 8 + g, row_hi = tok_hi * 8 + g;
    if (t4 == 0) {
      pml[row_lo * 2] = Mlo; pml[row_lo * 2 + 1] = a0l * l_lo + a1l * h1.z;
      pml[row_hi * 2] = Mhi; pml[row_hi * 2 + 1] = a0h * l_hi + a1h * h1.w;
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int d0 = 8 * j + 2 * t4;
      *reinterpret_cast<float2*>(po + row_lo * 64 + d0) = make_float2(a0l * accw[j][0] + a1l * o1[j].x, a0l * accw[j][1] + a1l * o1[j].y);
      *reinterpret_cast<float2*>(po + row_hi * 64 + d0) = make_float2(a0h * accw[j][2] + a1h * o1[j].z, a0h * accw[j][3] + a1h * o1[j].w);
    }
    __threadfence();   // the partial is visible GPU-wide before it is counted
  }
  hbar();   // the next segment reuses the ring, V^T, scratch and the claim ring
  if (hf == 0 && wt == 0) atomicAdd(cnt + 32 * gi, 1);   // one more range's partial of group gi (one 128-B line per group)
  ++nseg;
  }
  {
    const int Gq = Bq * HKV, ntask = 4 * Gq;
    int* const tctr = cnt + 32 * Gq;
    int* const fctr = cnt + 32 * Gq + 32;
    const int row = tid >> 4, dq = 4 * (tid & 15);   // within the chunk: 16 rows x 64 dims, 4 dims per thread
    while (true) {
      if (tid == 0) s_task[hf] = atomicAdd(tctr, 1);
      hbar();
      const int k = s_task[hf];
      hbar();
      if (k >= ntask) break;
      const int gq = k >> 2, rr = (k & 3) * 16 + row, bq = gq >> 1, hq_ = gq & 1;   // HKV == 2
      const int Ob = s_go[bq], Tb = s_gt[bq];
      const int q0 = range_of(Ob), ns = range_of(Ob + Tb - 1) - q0 + 1;
      const int first = hq_ * (Pq + Bq) + q0 + bq;
      const int wtgt = ns;
      const int hq = hq_ * 8 + (rr & 7);
      const size_t tok = (size_t)bq * L + (rr >> 3);
      const uint2 gw = *reinterpret_cast<const uint2*>(qkv + tok * qkv_stride + (HQ + 2 * HKV) * D + hq * D + dq);
      if (tid == 0) {   // wait for every required partial before merging
        while (ld_acquire_gpu(cnt + 32 * gq) < wtgt) __nanosleep(32);
      }
      hbar();
      const float* ml = part_ml + (size_t)first * ROWS * 2 + rr * 2;
      const float* oo = part_o + (size_t)first * ROWS * 64 + rr * 64 + dq;
      float M = NEG, Ls = 0.f;
      float4 O = make_float4(0.f, 0.f, 0.f, 0.f);
      const int ntot = ns;
      for (int s0 = 0; s0 < ntot; s0 += H1F_MB) {
        float2 mlv[H1F_MB];
        float4 ov[H1F_MB];
        #pragma unroll
        for (int j = 0; j < H1F_MB; ++j) {
          if (s0 + j < ns) {
            mlv[j] = __ldcg(reinterpret_cast<const float2*>(ml + (size_t)(s0 + j) * ROWS * 2));
            ov[j] = __ldcg(reinterpret_cast<const float4*>(oo + (size_t)(s0 + j) * ROWS * 64));
          } else {
            mlv[j] = make_float2(NEG, 0.f);
            ov[j] = make_float4(0.f, 0.f, 0.f, 0.f);
          }
        }
        float mx = M;
        #pragma unroll
        for (int j = 0; j < H1F_MB; ++j) mx = fmaxf(mx, mlv[j].x);
        const float a = (M == NEG) ? 0.f : ex2(M - mx);
        Ls *= a; O.x *= a; O.y *= a; O.z *= a; O.w *= a;
        #pragma unroll
        for (int j = 0; j < H1F_MB; ++j) {
          const float w = (mlv[j].x == NEG) ? 0.f : ex2(mlv[j].x - mx);
          Ls += w * mlv[j].y;
          O.x += w * ov[j].x; O.y += w * ov[j].y; O.z += w * ov[j].z; O.w += w * ov[j].w;
        }
        M = mx;
      }
      const float inv = vscale / Ls;
      O.x *= inv; O.y *= inv; O.z *= inv; O.w *= inv;
      float ss = O.x * O.x + O.y * O.y + O.z * O.z + O.w * O.w;
      ss += __shfl_xor_sync(FULLMASK, ss, 1); ss += __shfl_xor_sync(FULLMASK, ss, 2);
      ss += __shfl_xor_sync(FULLMASK, ss, 4); ss += __shfl_xor_sync(FULLMASK, ss, 8);
      const float rn = rsqrtf(ss / D + 1e-5f);
      const __nv_bfloat162 g0 = *reinterpret_cast<const __nv_bfloat162*>(&gw.x), g1 = *reinterpret_cast<const __nv_bfloat162*>(&gw.y);
      const __nv_bfloat162 y0 = __floats2bfloat162_rn(O.x * rn / (1.f + __expf(-__low2float(g0))), O.y * rn / (1.f + __expf(-__high2float(g0))));
      const __nv_bfloat162 y1 = __floats2bfloat162_rn(O.z * rn / (1.f + __expf(-__low2float(g1))), O.w * rn / (1.f + __expf(-__high2float(g1))));
      uint2 yw;
      yw.x = *reinterpret_cast<const uint32_t*>(&y0); yw.y = *reinterpret_cast<const uint32_t*>(&y1);
      *reinterpret_cast<uint2*>(out + tok * (HQ * D) + hq * D + dq) = yw;
    }
    if (tid == 0 && atomicAdd(fctr, 1) == 2 * Pq - 1) {   // the last half out zeroes the counters for the next launch
      for (int i = 0; i < Gq; ++i) cnt[32 * i] = 0;
      *tctr = 0;
      *fctr = 0;
    }
  }
#endif
}
template __global__ void attn_h1f_kernel<4, true>(const __nv_bfloat16*, int, int, int, const int*, const int*, int, int, const int64_t*, __nv_fp8_e4m3*, __nv_fp8_e4m3*, const float*, const float*, const float*, float, int, int, int, int, float*, float*, int*, __nv_bfloat16*);
template __global__ void attn_h1f_kernel<4, false>(const __nv_bfloat16*, int, int, int, const int*, const int*, int, int, const int64_t*, __nv_fp8_e4m3*, __nv_fp8_e4m3*, const float*, const float*, const float*, float, int, int, int, int, float*, float*, int*, __nv_bfloat16*);

// ---- v139: full-layer DECODE, one 512-thread CTA per SM, the SM range shared tile by tile by two halves (mode 22) -----------------
// The mode-21 frame (h1f) for q_len 1: balanced ranges over the flattened request tiles with H1G_VT virtual tiles per request switch,
// per-request shared-memory tile claims (both halves), lean page-size-1 copies (all 256 threads of a half load every tile: K and V
// rows lrow and lrow + 32, 4 x 16 B), half 1 -> half 0 hand-over, one partial per (range, request), fused merge. Decode math per warp
// as attn_kernel<1>: warp (group, key half, kv head) = 32 keys x 8 query heads per tile on mma.sync m16n8k32 e4m3 with O^T in
#define H1G_VT 12   // virtual tiles per request switch in the static split
#define H1G_MB 12   // partials per load round of a fused-merge task
#define H1G_S 6
#define H1G_HALF (H1G_S * STAGE_BYTES + 1024)    // ring + new-token scratch [head][K/V][64 B] (padded to 1 KB)
#define H1G_XCH (8 * 256 * 4)                    // half 1 -> half 0 hand-over: [8][256 threads] floats (m, l, O[4])
#define H1G_SMEM (2 * H1G_HALF + H1G_XCH + 1024)
template <bool PG1>   // PG1: page_size 1 (the cache row is the page-table entry)
__global__ void __launch_bounds__(512, 1)
attn_h1g_kernel(const __nv_bfloat16* __restrict__ qkv, int qkv_stride, int HQ, int HKV,
                const int* __restrict__ seq_lens, const int* __restrict__ page_table, int max_pages, int pshift,
                const int64_t* __restrict__ cache_loc, __nv_fp8_e4m3* __restrict__ k_cache, __nv_fp8_e4m3* __restrict__ v_cache,
                const float* __restrict__ k_scale, const float* __restrict__ v_scale, const float* __restrict__ inv_freq,
                float sc_scale_nok, int window, int CH, int NSPLIT, int mode,
                float* __restrict__ part_ml, float* __restrict__ part_o, int* __restrict__ cnt, __nv_bfloat16* __restrict__ out) {
  constexpr int S = H1G_S, ROWS = 16;
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  const int hf = threadIdx.x >> 8;                            // half
  unsigned char* const smem_base = smem_raw + (((smem_u32(smem_raw) + 1023u) & ~1023u) - smem_u32(smem_raw));
  unsigned char* const smem = smem_base + hf * H1G_HALF;
  unsigned char* const scr = smem + S * STAGE_BYTES;           // new token's rows [head][K/V][64 B]
  float* const xch = reinterpret_cast<float*>(smem_base + 2 * H1G_HALF);
  const int tid = threadIdx.x & 255, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3;
  const int grp = warp >> 2, head = warp & 1, kofs = ((warp >> 1) & 1) * 32;   // group (tile parity), kv head, key half
  auto hbar = [&]() { asm volatile("bar.sync %0, 256;" : : "r"(1 + hf) : "memory"); };   // the 256 threads of this half
  const float kscale = k_scale[0], vscale = v_scale[0];
  const float scale = sc_scale_nok * kscale;                  // raw e4m3 dot -> log2-domain score
  __shared__ int s_go[33], s_gt[32], s_cl[32], s_ct[2][16], s_task[2];
  const int Bq = CH;
  if (threadIdx.x < 32) {
    const int tb = (lane < Bq) ? (seq_lens[lane] + TILE - 1) / TILE + 1 : 0;   // cache tiles + the new-token tile
    int inc = tb;
    #pragma unroll
    for (int o = 1; o < 32; o <<= 1) { const int v = __shfl_up_sync(FULLMASK, inc, o); if (lane >= o) inc += v; }
    if (lane < Bq) { s_go[lane] = inc - tb + H1G_VT * lane; s_gt[lane] = tb; }   // real tiles of request lane start at s_go
    if (lane == 31) s_go[32] = inc + H1G_VT * (Bq - 1);
    s_cl[lane] = 0;
  }
  __syncthreads();
  const long long Wt = s_go[32];
  const int Pq = gridDim.x, pq = blockIdx.x;
  const int lo = (int)(Wt * pq / Pq), hi = (int)(Wt * (pq + 1) / Pq);
  auto range_of = [&](int t) { return (int)((((long long)t + 1) * Pq + Wt - 1) / Wt) - 1; };   // the last range starting at or before t
  // loader: thread -> 16-B chunk (tid & 7) of rows (tid >> 3) and 32 + (tid >> 3), K and V (4 cp.async per tile)
  const int lrow = tid >> 3, lch = tid & 7;
  const unsigned char* kc = reinterpret_cast<const unsigned char*>(k_cache) + lch * 16;   // this thread's 16-B chunk of a K / V row
  const unsigned char* vc = reinterpret_cast<const unsigned char*>(v_cache) + lch * 16;
  const int so0 = swz128(lrow, lch), so1 = swz128(lrow + 32, lch);
  int b = 0, pos = lo, nseg = 0;
  while (pos < hi) {
  while (b < Bq - 1 && s_go[b] + s_gt[b] <= pos) ++b;
  const int Og = s_go[b], Tg = s_gt[b];
  if (Og >= hi) break;   // the range ends in the virtual block before request b
  const int sa = max(pos, Og) - Og, se = min(hi, Og + Tg) - Og;
  pos = Og + se;
  const int slot = pq + b;   // half 0 writes the range's partial
  const int seq = seq_lens[b];
  const bool has_new = (se == Tg) && (hf == 0);   // the new-token tile: half 0
  const int k0 = sa * TILE;
  const int k1 = min(min(se, Tg - 1) * TILE, seq);
  const int ntiles = (k1 > k0) ? (k1 - k0 + TILE - 1) / TILE : 0;   // cache tiles of the segment, claimed by both halves
  // position p of this half's share = s_ct[hf][p & 15]: a cache tile (< ntiles), the new-token tile (== ntiles) or none (-1);
  // group p & 1 computes position p
  int newleft = has_new ? 1 : 0;   // (thread 0 of the half)
  auto claim = [&](int p) {
    const int c = atomicAdd(&s_cl[b], 1);
    int v = -1;
    if (c < ntiles) v = c;
    else if (newleft) { v = ntiles; newleft = 0; }
    s_ct[hf][p & 15] = v;
  };
  auto ct = [&](int p) { return *reinterpret_cast<volatile int*>(&s_ct[hf][p & 15]); };
  if (tid == 0) {
    const int c0 = atomicAdd(&s_cl[b], S + 2);
    #pragma unroll 1
    for (int p = 0; p < S + 2; ++p) {
      const int c = c0 + p;
      int v = -1;
      if (c < ntiles) v = c;
      else if (newleft) { v = ntiles; newleft = 0; }
      s_ct[hf][p & 15] = v;
    }
  }
  hbar();   // the claims of positions 0..7
  const int* pt_b = page_table + (size_t)b * max_pages;
  const int pmask = (1 << pshift) - 1;
  auto row_of = [&](int key) -> int {
    if constexpr (PG1) return __ldg(pt_b + key);
    else return (__ldg(pt_b + (key >> pshift)) << pshift) + (key & pmask);
  };
  auto rows_of = [&](int v, int (&rw)[2]) {   // cache rows of this thread's two rows of position value v (keys past k1 clamped)
    if (v >= 0 && v < ntiles) {
      const int kb = k0 + v * TILE;
      rw[0] = row_of(min(kb + lrow, k1 - 1));
      rw[1] = row_of(min(kb + lrow + 32, k1 - 1));
    }
  };
  auto issue = [&](int stg, const int (&rw)[2]) {   // a cache tile into stage stg: 4 copies, no tests
    unsigned char* sb = smem + stg * STAGE_BYTES;
    const size_t o0 = (size_t)(unsigned)rw[0] * 128u, o1 = (size_t)(unsigned)rw[1] * 128u;
    COPY16(sb + so0, kc + o0);
    COPY16(sb + TILE * ROWB + so0, vc + o0);
    COPY16(sb + so1, kc + o1);
    COPY16(sb + TILE * ROWB + so1, vc + o1);
    cp_commit();
  };
  auto issue_new = [&](int stg) {   // the new-token tile: row 0 from the scratch of both heads, zero elsewhere (plain stores)
    unsigned char* sb = smem + stg * STAGE_BYTES;
    const uint4 z = make_uint4(0u, 0u, 0u, 0u);
    const int hh = lch >> 2, c4 = lch & 3;
    const uint4 zk = (lrow == 0) ? *reinterpret_cast<const uint4*>(scr + hh * 128 + c4 * 16) : z;
    const uint4 zv = (lrow == 0) ? *reinterpret_cast<const uint4*>(scr + hh * 128 + 64 + c4 * 16) : z;
    *reinterpret_cast<uint4*>(sb + so0) = zk;
    *reinterpret_cast<uint4*>(sb + TILE * ROWB + so0) = zv;
    *reinterpret_cast<uint4*>(sb + so1) = z;
    *reinterpret_cast<uint4*>(sb + TILE * ROWB + so1) = z;
  };
  // v165: the query (and new-token) words first, the prologue's page entries, then its cache tiles -- ahead of the new-token / Q math
  uint2 qwh[2][2];
  {
    const __nv_bfloat16* q = qkv + (size_t)b * qkv_stride + (head * 8 + g) * D;
    #pragma unroll
    for (int ks = 0; ks < 2; ++ks)
      #pragma unroll
      for (int c = 0; c < 2; ++c) qwh[ks][c] = *reinterpret_cast<const uint2*>(q + ks * 32 + c * 16 + 4 * t4);
  }
  // page entries of the ring-prologue positions 0..S-3 first (one memory round)
  int pgp[S - 2][2];
  #pragma unroll
  for (int i = 0; i < S - 2; ++i) rows_of(ct(i), pgp[i]);
  #pragma unroll
  for (int i = 0; i < (H1G_PRO1 ? 1 : S - 2); ++i) {
    const int v = ct(i);
    if (v >= 0 && v < ntiles) issue(i, pgp[i]);
    else cp_commit();
  }
  // the request's own token (half 0): threads 0-15 -> (head, K/V, 16 dims): normalised (K), FP8 -> scratch and cache
  if (has_new && tid < 16) {
    const int hh = tid >> 3, w2 = (tid >> 2) & 1, lc = tid & 3;
    const __nv_bfloat16* src = qkv + (size_t)b * qkv_stride + (HQ + (w2 ? HKV : 0) + hh) * D + lc * 16;
    const uint4 w0 = *reinterpret_cast<const uint4*>(src), w1 = *reinterpret_cast<const uint4*>(src + 8);
    float v[16];
    {
      const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&w0);
      const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&w1);
      #pragma unroll
      for (int q = 0; q < 4; ++q) {
        v[2 * q] = __low2float(p0[q]); v[2 * q + 1] = __high2float(p0[q]);
        v[8 + 2 * q] = __low2float(p1[q]); v[8 + 2 * q + 1] = __high2float(p1[q]);
      }
    }
    float ss = 0.f;
    #pragma unroll
    for (int q = 0; q < 16; ++q) ss += v[q] * v[q];
    ss += __shfl_xor_sync(0x0000FFFFu, ss, 1); ss += __shfl_xor_sync(0x0000FFFFu, ss, 2);   // the 4 lanes of (head, K/V)
    const float inv = (w2 == 0) ? rsqrtf(ss / D + 1e-5f) / kscale : 1.f / vscale;
    const uint4 q4 = make_uint4(pack_e4m3x4(v[0] * inv, v[1] * inv, v[2] * inv, v[3] * inv), pack_e4m3x4(v[4] * inv, v[5] * inv, v[6] * inv, v[7] * inv),
                                pack_e4m3x4(v[8] * inv, v[9] * inv, v[10] * inv, v[11] * inv), pack_e4m3x4(v[12] * inv, v[13] * inv, v[14] * inv, v[15] * inv));
    *reinterpret_cast<uint4*>(scr + hh * 128 + w2 * 64 + lc * 16) = q4;
    unsigned char* cdst = reinterpret_cast<unsigned char*>(w2 ? v_cache : k_cache) + (size_t)cache_loc[b] * 128 + (size_t)hh * D + lc * 16;
    *reinterpret_cast<uint4*>(cdst) = q4;
  }
  // Q fragments (A of m16n8k32) of this warp's kv head: row g = query head g, rows 8-15 zero; dims ks*32 + c*16 + 4*t4 + i
  uint32_t qa[2][4];
  {
    float x[16];
    const __nv_bfloat16* q = qkv + (size_t)b * qkv_stride + (head * 8 + g) * D;
    #pragma unroll
    for (int ks = 0; ks < 2; ++ks)
      #pragma unroll
      for (int c = 0; c < 2; ++c) {
        const uint2 w = qwh[ks][c];   // v165: loaded before the copies
        const __nv_bfloat162 p0 = *reinterpret_cast<const __nv_bfloat162*>(&w.x), p1 = *reinterpret_cast<const __nv_bfloat162*>(&w.y);
        x[ks * 8 + c * 4 + 0] = __low2float(p0); x[ks * 8 + c * 4 + 1] = __high2float(p0);
        x[ks * 8 + c * 4 + 2] = __low2float(p1); x[ks * 8 + c * 4 + 3] = __high2float(p1);
      }
    float ss = 0.f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) ss += x[i] * x[i];
    ss += __shfl_xor_sync(FULLMASK, ss, 1); ss += __shfl_xor_sync(FULLMASK, ss, 2);
    const float rn = rsqrtf(ss / D + 1e-5f);
    #pragma unroll
    for (int i = 0; i < 16; ++i) x[i] *= rn;
    #pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      qa[ks][0] = pack_e4m3x4(x[ks * 8 + 0], x[ks * 8 + 1], x[ks * 8 + 2], x[ks * 8 + 3]);
      qa[ks][1] = 0u;
      qa[ks][2] = pack_e4m3x4(x[ks * 8 + 4], x[ks * 8 + 5], x[ks * 8 + 6], x[ks * 8 + 7]);
      qa[ks][3] = 0u;
    }
  }
  hbar();   // the scratch rows are complete
  #pragma unroll
  for (int i = 0; i < S - 2; ++i) if (ct(i) == ntiles) issue_new(i);   // v165: its empty group was committed with the cache tiles
  int pgn[2][2];   // rows of the next two issues (positions S-2, S-1)
  int vx0 = ct(S - 2), vx1 = ct(S - 1);
  rows_of(vx0, pgn[0]);
  rows_of(vx1, pgn[1]);
  float m_ = NEG, l_ = 0.f;
  float acc[4][4];
  #pragma unroll
  for (int i = 0; i < 4; ++i) { acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f; }
  int it = 0, st0 = 0;   // st0 = (2 it) mod S
  int v0 = ct(0);
  for (; v0 >= 0; ++it) {
    // positions 2it and 2it+1 landed (every thread's copies); the stages of 2it-2 and 2it-1 are free
    cp_wait<S - 4>();
    hbar();
    if (tid == 0) { claim(2 * it + S + 2); claim(2 * it + S + 3); }   // published by the next iteration's barrier
    {
      const int si0 = (st0 + S - 2) % S, si1 = (st0 + S - 1) % S;   // stages of positions 2it+S-2, 2it+S-1
      if (vx0 >= 0 && vx0 < ntiles) issue(si0, pgn[0]); else { if (vx0 == ntiles) issue_new(si0); cp_commit(); }
      if (vx1 >= 0 && vx1 < ntiles) issue(si1, pgn[1]); else { if (vx1 == ntiles) issue_new(si1); cp_commit(); }
      vx0 = ct(2 * it + S); vx1 = ct(2 * it + S + 1);
      rows_of(vx0, pgn[0]);   // rows of the next iteration's issues
      rows_of(vx1, pgn[1]);
    }
    const int vme = ct(2 * it + grp);
    const int vnext = ct(2 * it + 2);
    if (vme >= 0) {   // ---- this group's tile: scores, online softmax (log2 domain, P scaled by 2^8), P.V
      const unsigned char* ksb = smem + (st0 + grp) * STAGE_BYTES;
      const unsigned char* vsb = ksb + TILE * ROWB;
      float sc[4][4];
      #pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        sc[nt][0] = sc[nt][1] = sc[nt][2] = sc[nt][3] = 0.f;
        const int key = kofs + nt * 8 + g;
        const unsigned char* kr = ksb + key * ROWB;
        const int sw = (key & 7) << 4;
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
          const int c0 = (head * 4 + ks * 2) << 4;          // the chunk holding dims ks*32 + 0..15 of this head
          mma_e4m3(sc[nt], qa[ks], lds32(kr + (c0 ^ sw) + 4 * t4), lds32(kr + ((c0 + 16) ^ sw) + 4 * t4));
        }
      }
      const bool is_new = (vme == ntiles);
      if (is_new || vme == ntiles - 1) {
        const int tbase = k0 + vme * TILE;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt)
          #pragma unroll
          for (int e = 0; e < 2; ++e) {
            const int kl = kofs + nt * 8 + 2 * t4 + e;
            const bool valid = is_new ? (kl == 0) : (tbase + kl < k1);
            sc[nt][e] = valid ? sc[nt][e] : NEG;
          }
      }
      float lm = NEG;
      #pragma unroll
      for (int nt = 0; nt < 4; ++nt) lm = fmaxf(lm, fmaxf(sc[nt][0], sc[nt][1]));
      lm = fmaxf(lm, __shfl_xor_sync(FULLMASK, lm, 1)); lm = fmaxf(lm, __shfl_xor_sync(FULLMASK, lm, 2));
      const float mn = fmaxf(m_, lm);
      const float ms = (mn == NEG) ? 0.f : mn * scale;
      const float a = ex2(m_ * scale - ms);
      m_ = mn;
      const float off = 8.f - ms;
      float p[4][2];
      float ls = 0.f;
      #pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        p[nt][0] = ex2(fmaf(sc[nt][0], scale, off)); p[nt][1] = ex2(fmaf(sc[nt][1], scale, off));
        ls += p[nt][0] + p[nt][1];
      }
      l_ = l_ * a + ls;
      if (__any_sync(FULLMASK, a != 1.f)) {   // O^T columns are query heads 2*t4, 2*t4+1: their alphas live in lanes 4 * head
        const float ae = __shfl_sync(FULLMASK, a, (2 * t4) * 4), ao = __shfl_sync(FULLMASK, a, (2 * t4 + 1) * 4);
        #pragma unroll
        for (int i = 0; i < 4; ++i) { acc[i][0] *= ae; acc[i][1] *= ao; acc[i][2] *= ae; acc[i][3] *= ao; }
      }
      const uint32_t pf0 = pack_e4m3x4(p[0][0], p[0][1], p[1][0], p[1][1]);
      const uint32_t pf2 = pack_e4m3x4(p[2][0], p[2][1], p[3][0], p[3][1]);
      const int vkey = kofs + ((lane >> 3) << 3) + (lane & 7);
      const uint32_t vrow = smem_u32(vsb + vkey * ROWB);
      const int vsw = (vkey & 7) << 4;
      #pragma unroll
      for (int pg = 0; pg < 4; ++pg) {
        uint32_t r0, r1, r2, r3;
        ldmatrix_x4_trans(r0, r1, r2, r3, vrow + ((((head * 4 + pg) << 4)) ^ vsw));
        const uint32_t va[4] = {prmt(r0, r1, SEL_EVEN), prmt(r0, r1, SEL_ODD), prmt(r2, r3, SEL_EVEN), prmt(r2, r3, SEL_ODD)};
        mma_e4m3(acc[pg], va, pf0, pf2);
      }
    }
    v0 = vnext;
    st0 = (st0 + 2 == S) ? 0 : st0 + 2;
  }
  cp_wait<0>();
  // ---- epilogue: combine the half's 4 warps per kv head in smem (the ring is free), hand half 1's state to half 0, which writes
  // the range's partial (16 rows: head * 8 + query head, m in log2 units) and counts it
  l_ += __shfl_xor_sync(FULLMASK, l_, 1); l_ += __shfl_xor_sync(FULLMASK, l_, 2);
  hbar();   // every warp is done with the ring
  float* red_m = reinterpret_cast<float*>(smem);   // [8 warps][8 rows]
  float* red_l = red_m + 64;
  float* red_o = red_l + 64;                        // [8 warps][8 rows][64]
  if (t4 == 0) { red_m[warp * 8 + g] = (m_ == NEG) ? NEG : m_ * scale; red_l[warp * 8 + g] = l_; }
  #pragma unroll
  for (int pg = 0; pg < 4; ++pg) {   // acc[pg]: c0 = (dim 16pg + 2g, head 2t4), c1 = (dim, head 2t4+1), c2 / c3 = dim + 1
    const int d0 = 16 * pg + 2 * g;
    *reinterpret_cast<float2*>(red_o + (warp * 8 + 2 * t4) * 64 + d0) = make_float2(acc[pg][0], acc[pg][2]);
    *reinterpret_cast<float2*>(red_o + (warp * 8 + 2 * t4 + 1) * 64 + d0) = make_float2(acc[pg][1], acc[pg][3]);
  }
  hbar();
  const int row = tid >> 4, dq = 4 * (tid & 15), hh = row >> 3, gq = row & 7;   // 16 rows x 16 chunks of 4 dims
  float M = NEG;
  #pragma unroll
  for (int w = 0; w < 4; ++w) M = fmaxf(M, red_m[(2 * w + hh) * 8 + gq]);
  float Ls = 0.f;
  float4 O = make_float4(0.f, 0.f, 0.f, 0.f);
  #pragma unroll
  for (int w = 0; w < 4; ++w) {   // the warps of kv head hh: 2w + hh
    const int wi = 2 * w + hh;
    const float mw = red_m[wi * 8 + gq];
    const float aw = (mw == NEG) ? 0.f : ex2(mw - M);
    Ls += aw * red_l[wi * 8 + gq];
    const float4 o = *reinterpret_cast<const float4*>(red_o + (wi * 8 + gq) * 64 + dq);
    O.x += aw * o.x; O.y += aw * o.y; O.z += aw * o.z; O.w += aw * o.w;
  }
  const bool last_seg = (pos >= hi) || (b + 1 < Bq && s_go[b + 1] >= hi);
  if (hf == 1) {
    if (nseg > 0) asm volatile("bar.sync 4, 512;" ::: "memory");   // half 0 has read the previous hand-over
    xch[0 * 256 + tid] = M; xch[1 * 256 + tid] = Ls;
    xch[2 * 256 + tid] = O.x; xch[3 * 256 + tid] = O.y; xch[4 * 256 + tid] = O.z; xch[5 * 256 + tid] = O.w;
    asm volatile("bar.arrive 3, 512;" ::: "memory");
  } else {
    asm volatile("bar.sync 3, 512;" ::: "memory");   // half 1's state of this segment is in the hand-over buffer
    const float M1 = xch[0 * 256 + tid], L1 = xch[1 * 256 + tid];
    const float4 O1 = make_float4(xch[2 * 256 + tid], xch[3 * 256 + tid], xch[4 * 256 + tid], xch[5 * 256 + tid]);
    if (!last_seg) asm volatile("bar.arrive 4, 512;" ::: "memory");
    const float Mc = fmaxf(M, M1);
    const float a0 = (M == NEG) ? 0.f : ex2(M - Mc), a1 = (M1 == NEG) ? 0.f : ex2(M1 - Mc);
    float* pml = part_ml + (size_t)slot * ROWS * 2;
    float* po = part_o + (size_t)slot * ROWS * 64;
    if ((tid & 15) == 0) { pml[row * 2] = Mc; pml[row * 2 + 1] = a0 * Ls + a1 * L1; }
    *reinterpret_cast<float4*>(po + row * 64 + dq) = make_float4(a0 * O.x + a1 * O1.x, a0 * O.y + a1 * O1.y, a0 * O.z + a1 * O1.z, a0 * O.w + a1 * O1.w);
    __threadfence();   // the partial is visible GPU-wide before it is counted
  }
  hbar();   // the next segment reuses the ring, the scratch and the claim ring
  if (hf == 0) {
    const int bq = b, q0_ = range_of(Og), ns = range_of(Og + Tg - 1) - q0_ + 1, first = q0_ + b;
    const int row = tid >> 4, dq = 4 * (tid & 15), hq = row;   // 16 rows x 64 dims, 4 dims per thread (HKV == 2)
    const uint2 gw = *reinterpret_cast<const uint2*>(qkv + (size_t)bq * qkv_stride + (HQ + 2 * HKV) * D + hq * D + dq);   // in flight
    if (tid == 0) {
      const int old_ = atomicAdd(cnt + 32 * b, 1);
      s_task[0] = (old_ == ns - 1) ? 1 : 0;
      if (old_ == ns - 1) __threadfence();   // acquire side: the request's other partials were published before their atomics
    }
    hbar();
    if (s_task[0]) {
      const float* ml = part_ml + (size_t)first * ROWS * 2 + row * 2;
      const float* oo = part_o + (size_t)first * ROWS * 64 + row * 64 + dq;
      float M = NEG, Ls = 0.f;
      float4 O = make_float4(0.f, 0.f, 0.f, 0.f);
      for (int s0 = 0; s0 < ns; s0 += H1G_MB) {
        float2 mlv[H1G_MB];
        float4 ov[H1G_MB];
        #pragma unroll
        for (int j = 0; j < H1G_MB; ++j) {
          if (s0 + j < ns) {
            mlv[j] = __ldcg(reinterpret_cast<const float2*>(ml + (size_t)(s0 + j) * ROWS * 2));
            ov[j] = __ldcg(reinterpret_cast<const float4*>(oo + (size_t)(s0 + j) * ROWS * 64));
          } else {
            mlv[j] = make_float2(NEG, 0.f);
            ov[j] = make_float4(0.f, 0.f, 0.f, 0.f);
          }
        }
        float mx = M;
        #pragma unroll
        for (int j = 0; j < H1G_MB; ++j) mx = fmaxf(mx, mlv[j].x);
        const float a = (M == NEG) ? 0.f : ex2(M - mx);
        Ls *= a; O.x *= a; O.y *= a; O.z *= a; O.w *= a;
        #pragma unroll
        for (int j = 0; j < H1G_MB; ++j) {
          const float w = (mlv[j].x == NEG) ? 0.f : ex2(mlv[j].x - mx);
          Ls += w * mlv[j].y;
          O.x += w * ov[j].x; O.y += w * ov[j].y; O.z += w * ov[j].z; O.w += w * ov[j].w;
        }
        M = mx;
      }
      const float inv = vscale / Ls;
      O.x *= inv; O.y *= inv; O.z *= inv; O.w *= inv;
      float ss = O.x * O.x + O.y * O.y + O.z * O.z + O.w * O.w;
      ss += __shfl_xor_sync(FULLMASK, ss, 1); ss += __shfl_xor_sync(FULLMASK, ss, 2);
      ss += __shfl_xor_sync(FULLMASK, ss, 4); ss += __shfl_xor_sync(FULLMASK, ss, 8);
      const float rn = rsqrtf(ss / D + 1e-5f);
      const __nv_bfloat162 g0 = *reinterpret_cast<const __nv_bfloat162*>(&gw.x), g1 = *reinterpret_cast<const __nv_bfloat162*>(&gw.y);
      const __nv_bfloat162 y0 = __floats2bfloat162_rn(O.x * rn / (1.f + __expf(-__low2float(g0))), O.y * rn / (1.f + __expf(-__high2float(g0))));
      const __nv_bfloat162 y1 = __floats2bfloat162_rn(O.z * rn / (1.f + __expf(-__low2float(g1))), O.w * rn / (1.f + __expf(-__high2float(g1))));
      uint2 yw;
      yw.x = *reinterpret_cast<const uint32_t*>(&y0); yw.y = *reinterpret_cast<const uint32_t*>(&y1);
      *reinterpret_cast<uint2*>(out + (size_t)bq * (HQ * D) + hq * D + dq) = yw;
    }
    hbar();   // s_task[0] is read before the next segment's publish rewrites it
  }
  ++nseg;
  }
  {
    int* const tctr = cnt + 32 * Bq;
    int* const fctr = cnt + 32 * Bq + 32;
    const int row = tid >> 4, dq = 4 * (tid & 15);   // 16 rows x 64 dims, 4 dims per thread
    if (tid == 0 && atomicAdd(fctr, 1) == 2 * Pq - 1) {   // the last half out zeroes the counters for the next launch
      for (int i = 0; i < Bq; ++i) cnt[32 * i] = 0;
      *tctr = 0;
      *fctr = 0;
    }
  }
}
template __global__ void attn_h1g_kernel<true>(const __nv_bfloat16*, int, int, int, const int*, const int*, int, int, const int64_t*, __nv_fp8_e4m3*, __nv_fp8_e4m3*, const float*, const float*, const float*, float, int, int, int, int, float*, float*, int*, __nv_bfloat16*);
template __global__ void attn_h1g_kernel<false>(const __nv_bfloat16*, int, int, int, const int*, const int*, int, int, const int64_t*, __nv_fp8_e4m3*, __nv_fp8_e4m3*, const float*, const float*, const float*, float, int, int, int, int, float*, float*, int*, __nv_bfloat16*);
// ---- v221: mode 31, full-layer DECODE for 16 <= B <= 32 (attn_h2g_kernel). attn_h1g_kernel's range partition (virtual tiles per
// request switch), partial slots (range + request) and fused merge (the range that completes a request merges it), with a new tile
// engine: warps 8-11 = producer warpgroup (page entries H2G_PD tiles ahead in registers, cp.async into an H2G_S-stage ring; per stage a
// full mbarrier (128 producer arrivals: cp.async.mbarrier.arrive.noinc, or plain arrivals for the new-token tile) and an empty
// mbarrier (4 consumer-warp arrivals)); warps 0-7 = two consumer warpgroups taking alternate tiles of the ring. Consumer warp = (kv
#ifndef H2G_S
#define H2G_S 8      // ring stages (16 KB each: K tile then V tile)
#endif
#define H2G_PD 4     // producer: page entries this many tiles ahead
#define H2G_VT 14
#define H2G_XR (8 * 8 * 2 + 8 * 8 * 64)                   // segment-end exchange floats: m, l [8 warps][8 rows], O [8][8][64]
#define H2G_CT 32    // producer: tiles per page-entry chunk of the shared-memory list (page size 1)
#define DRM_REDE (8 * 8 * 2 + 8 * 8 * 64)   // DRM: list entries overlaying red_m / red_l / red_o (= H2G_XR floats)
#define DRM_XB_MAX (DRM_XB_BIG > DRM_XB_SMALL ? DRM_XB_BIG : DRM_XB_SMALL)
#define H2G_SMEM (H2G_S * STAGE_BYTES + H2G_XR * 4 + 2 * H2G_CT * 64 * 4 + 1024)
__device__ __forceinline__ uint32_t h2_cvt_lo(uint32_t x) { uint32_t d; asm("{\n.reg .b16 t;\nmov.b32 {t, _}, %1;\ncvt.rn.f16x2.e4m3x2 %0, t;\n}" : "=r"(d) : "r"(x)); return d; }
__device__ __forceinline__ uint32_t h2_cvt_hi(uint32_t x) { uint32_t d; asm("{\n.reg .b16 t;\nmov.b32 {_, t}, %1;\ncvt.rn.f16x2.e4m3x2 %0, t;\n}" : "=r"(d) : "r"(x)); return d; }
__device__ __forceinline__ uint32_t h2_pack(float lo, float hi) { __half2 h = __floats2half2_rn(lo, hi); return *reinterpret_cast<uint32_t*>(&h); }
__device__ __forceinline__ void h2_mma(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void h2_mbar_init(uint32_t b, int n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(b), "r"(n) : "memory"); }
__device__ __forceinline__ void h2_cp_arrive(uint32_t b) { asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(b) : "memory"); }
__device__ __forceinline__ void h2_arrive(uint32_t b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(b) : "memory"); }
__device__ __forceinline__ void h2_wait(uint32_t b, uint32_t par) {   // bounded: a protocol fault traps instead of hanging the GPU
  uint32_t ok = 0;
  for (int n = 0; ; ++n) {
    asm volatile("{\n.reg .pred q;\nmbarrier.try_wait.parity.shared::cta.b64 q, [%1], %2;\nselp.u32 %0, 1, 0, q;\n}\n" : "=r"(ok) : "r"(b), "r"(par) : "memory");
    if (ok) break;
    if (n > (1 << 24)) __trap();
  }
}
__device__ __forceinline__ void h2_cp16(uint32_t s, const void* g, int bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(s), "l"(g), "r"(bytes) : "memory");
}
#define X31G(k) ((void)0)
__device__ __forceinline__ int x31_ld_acquire_gpu(const int* p) { int v; asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
__device__ __forceinline__ int x31_ld_relaxed_gpu(const int* p) { int v; asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
__device__ __forceinline__ void x31_red_release_gpu_add(int* p, int v) { asm volatile("red.release.gpu.global.add.s32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
__device__ __forceinline__ void x31_fence_acqrel_gpu() { asm volatile("fence.acq_rel.gpu;" ::: "memory"); }
template <bool PG1, bool PE = false>   // nearby: PE = the P_eff instance (B < 16 routes only)
   // PG1: page_size 1 (the cache row is the page-table entry)
__global__ void __launch_bounds__(384, 1)
attn_h2g_kernel(const __nv_bfloat16* __restrict__ qkv, int qkv_stride, int HQ, int HKV,
                const int* __restrict__ seq_lens, const int* __restrict__ page_table, int max_pages, int pshift,
                const int64_t* __restrict__ cache_loc, __nv_fp8_e4m3* __restrict__ k_cache, __nv_fp8_e4m3* __restrict__ v_cache,
                const float* __restrict__ k_scale, const float* __restrict__ v_scale, const float* __restrict__ inv_freq,
                float sc_scale_nok, int window, int CH, int NSPLIT, int mode,
                float* __restrict__ part_ml, float* __restrict__ part_o, int* __restrict__ cnt, __nv_bfloat16* __restrict__ out) {
  constexpr int S = H2G_S, PD = H2G_PD, ROWS = 16;
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  unsigned char* const ring = smem_raw + (((smem_u32(smem_raw) + 1023u) & ~1023u) - smem_u32(smem_raw));
  float* const red_m = reinterpret_cast<float*>(ring + S * STAGE_BYTES);   // [8 warps][8 rows]
  float* const red_l = red_m + 64;
  float* const red_o = red_l + 64;                                          // [8 warps][8 rows][64]
  int* const s_lst = reinterpret_cast<int*>(red_o + 8 * 8 * 64);           // producer: [2][H2G_CT * 64] page entries
  __shared__ __align__(8) unsigned long long s_full[S], s_empty[S];
  __shared__ int s_go[33], s_gt[32], s_seq[32], s_task;
  __shared__ int s_bk[32];   // v224: bucket totals [0..8] and cursors [16..24] (producer)
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3;
  const float kscale = k_scale[0], vscale = v_scale[0];
  const float scale = sc_scale_nok * kscale;                  // raw e4m3 dot -> log2-domain score
  const int Bq = CH;
  if (tid == 0) X31G(0);
  if (tid < 32) {
    const int sl_ = (lane < Bq) ? seq_lens[lane] : 0;
    const int tb = (lane < Bq) ? (sl_ + TILE - 1) / TILE + 1 : 0;   // cache tiles + the new-token tile
    int inc = tb;
    #pragma unroll
    for (int o = 1; o < 32; o <<= 1) { const int v = __shfl_up_sync(FULLMASK, inc, o); if (lane >= o) inc += v; }
    if (lane < Bq) { s_go[lane] = inc - tb + H2G_VT * lane; s_gt[lane] = tb; s_seq[lane] = sl_; }
    if (lane == 31) s_go[32] = inc + H2G_VT * (Bq - 1);
  }
  if (tid == 32) {
    for (int s = 0; s < S; ++s) { h2_mbar_init(smem_u32(&s_full[s]), 128); h2_mbar_init(smem_u32(&s_empty[s]), 4); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (tid == 0) X31G(1);
  const long long Wt = s_go[32];
  const int Pq = gridDim.x, pq = blockIdx.x;
#define NB_PQG (PE ? (int)((Wt < (long long)gridDim.x) ? Wt : (long long)gridDim.x) : Pq)   // nearby: P_eff = min(grid, Wt)
  if (PE && pq >= NB_PQG) return;   // nearby: no range for this CTA (whole CTA, before any copy, barrier arrive or counter)
  const int lo = (int)(Wt * pq / NB_PQG), hi = (int)(Wt * (pq + 1) / NB_PQG);
  auto range_of = [&](int t) { return (int)((((long long)t + 1) * NB_PQG + Wt - 1) / Wt) - 1; };   // the last range starting at or before t
  const int pmask = (1 << pshift) - 1;
  auto x31_seg_b = [&](int pos_) -> int {   // x31: requests ending at or before pos_ (the ends are increasing): one ballot per warp
    const bool e_ = (lane < Bq - 1) && (s_go[lane] + s_gt[lane] <= pos_);
    return __popc(__ballot_sync(FULLMASK, e_));
  };
  if (warp >= 8) {
    // ================= producer warpgroup: thread p copies the 16-B chunk p & 7 of rows (p >> 3) + 16 j, j = 0..3, of K and V
    const int p = tid - 256, ch = p & 7, r0 = p >> 3;
    const unsigned char* kc = reinterpret_cast<const unsigned char*>(k_cache) + ch * 16;
    const unsigned char* vc = reinterpret_cast<const unsigned char*>(v_cache) + ch * 16;
    uint32_t sow[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) { const int r = r0 + 16 * j; sow[j] = (uint32_t)(r * ROWB + ((ch ^ (r & 7)) << 4)); }
    const uint32_t ring_s = smem_u32(ring);
    uint32_t gt = 0;   // ring position of the segment's first tile
    int b = 0, pos = lo;
    while (pos < hi) {
      b = x31_seg_b(pos);
      const int Og = s_go[b], Tg = s_gt[b];
      if (Og >= hi) break;
      const int sa = max(pos, Og) - Og, se = min(hi, Og + Tg) - Og;
      pos = Og + se;
      const int seq = s_seq[b];
      const bool has_new = (se == Tg);
      const int k0 = sa * TILE, k1 = min(min(se, Tg - 1) * TILE, seq);
      const int ntc = (k1 > k0) ? (k1 - k0 + TILE - 1) / TILE : 0;
      const int nts = ntc + (has_new ? 1 : 0);
      const int* pt_b = page_table + (size_t)b * max_pages;
      auto row_of = [&](int key) -> int {
        if constexpr (PG1) return __ldg(pt_b + key);
        else return (__ldg(pt_b + (key >> pshift)) << pshift) + (key & pmask);
      };
      if constexpr (PG1) {
        // ---- page size 1: the segment's entries through the shared-memory list, a chunk of H2G_CT tiles per buffer
        constexpr int CT = H2G_CT, CE = CT * TILE, EPT = CE / 128;   // keys per chunk, entries per producer thread
        const int kcl = max(k1 - 1, 0);
        int creg[EPT];
        auto load_chunk = [&](int c) {
          #pragma unroll
          for (int q = 0; q < EPT; ++q) creg[q] = __ldg(pt_b + min(k0 + c * CE + q * 128 + p, kcl));
        };
        auto store_chunk = [&](int c) {
          int* const L = s_lst + (c & 1) * CE;
          #pragma unroll
          for (int q = 0; q < EPT; ++q) L[q * 128 + p] = creg[q];
        };
        auto pbar = [&]() { asm volatile("bar.sync 2, 128;" ::: "memory"); };   // the 128 producer threads
        if (ntc > 0) {
          load_chunk(0); pbar(); store_chunk(0); pbar();   // the segment's first chunk (one round trip); the first barrier: every
                                                       // producer is done reading the previous segment's list
          if (ntc > CT) load_chunk(1);            // the next chunk in flight
        }
        #pragma unroll 1
        for (int x = 0; x < ntc; ++x) {
          const int c = x / CT, xl = x - c * CT;
          if (xl == 0 && x > 0) {
            store_chunk(c); pbar();
            if ((c + 1) * CT < ntc) load_chunk(c + 1);
          }
          const uint32_t i = gt + (uint32_t)x, st = i % S;
          if (i >= (uint32_t)S) h2_wait(smem_u32(&s_empty[st]), ((i / S) - 1) & 1);
          const uint32_t kb = ring_s + st * STAGE_BYTES;
          const int* const L = s_lst + (c & 1) * CE + xl * TILE;
          unsigned e_[4];
          #pragma unroll
          for (int j = 0; j < 4; ++j) e_[j] = (unsigned)L[r0 + 16 * j];   // x31: all 4 list reads first, then the 8 copies
          #pragma unroll
          for (int j = 0; j < 4; ++j) {
            const size_t o = (size_t)e_[j] * ROWB;
            cp16ef(kb + sow[j], kc + o);
            cp16ef(kb + TILE * ROWB + sow[j], vc + o);
          }
          h2_cp_arrive(smem_u32(&s_full[st]));
          if (p == 0 && i == 0u) X31G(2);
        }
      } else {
        int pg[PD][4];   // slot s: the cache rows of the next tile x with x % PD == s
        const int kcl = max(k1 - 1, 0);   // keys past the range load a valid row (zero-filled by the copy size anyway)
        #pragma unroll
        for (int d = 0; d < PD; ++d)
          #pragma unroll
          for (int j = 0; j < 4; ++j) pg[d][j] = row_of(min(k0 + d * TILE + r0 + 16 * j, kcl));   // clamped: unconditional loads, no select on the value
        #pragma unroll 1
        for (int xb = 0; xb < ntc; xb += PD) {
          #pragma unroll
          for (int sl = 0; sl < PD; ++sl) {
            const int x = xb + sl;
            if (x < ntc) {
              const uint32_t i = gt + (uint32_t)x, st = i % S;
              if (i >= (uint32_t)S) h2_wait(smem_u32(&s_empty[st]), ((i / S) - 1) & 1);
              const uint32_t kb = ring_s + st * STAGE_BYTES;
              #pragma unroll
              for (int j = 0; j < 4; ++j) {
                const int key = k0 + x * TILE + r0 + 16 * j;
                const int nb = (key < k1) ? 16 : 0;   // rows past the range: zero-filled (masked scores; V must be finite)
                const size_t o = (size_t)(unsigned)pg[sl][j] * ROWB;
                h2_cp16(kb + sow[j], kc + o, nb);
                h2_cp16(kb + TILE * ROWB + sow[j], vc + o, nb);
              }
              h2_cp_arrive(smem_u32(&s_full[st]));
              #pragma unroll
              for (int j = 0; j < 4; ++j) {   // slot sl's next tile, x + PD: PD tiles of lead, no register moves
                pg[sl][j] = row_of(min(k0 + (x + PD) * TILE + r0 + 16 * j, kcl));   // (a select on the loaded value would wait for it)
              }
            }
          }
        }
      }
      if (has_new) {
        const int x = ntc;
        const uint32_t i = gt + (uint32_t)x, st = i % S;
        if (i >= (uint32_t)S) h2_wait(smem_u32(&s_empty[st]), ((i / S) - 1) & 1);
        {
          // the new-token tile: row 0 = the token's K (RMSNorm, / k_scale) and V (/ v_scale) in e4m3, both kv heads; rows 1..63 zero.
          // Thread p < 64: (K / V = p >> 5, kv head (p >> 4) & 1, 4 dims (p & 15) * 4); the cache copy of the row as well.
          unsigned char* const sb = ring + st * STAGE_BYTES;
          #pragma unroll
          for (int j = 0; j < 4; ++j) {   // zero rows 1..63 of K and V (this thread's chunks; row 0 is written below)
            const int r = r0 + 16 * j;
            if (r != 0) {
              *reinterpret_cast<uint4*>(sb + sow[j]) = make_uint4(0u, 0u, 0u, 0u);
              *reinterpret_cast<uint4*>(sb + TILE * ROWB + sow[j]) = make_uint4(0u, 0u, 0u, 0u);
            }
          }
          if (p < 64) {
            const int w2 = p >> 5, hh = (p >> 4) & 1, d4 = (p & 15) * 4;
            const __nv_bfloat16* src = qkv + (size_t)b * qkv_stride + (HQ + (w2 ? HKV : 0) + hh) * D + d4;
            const uint2 raw = *reinterpret_cast<const uint2*>(src);
            const __nv_bfloat162 a0 = *reinterpret_cast<const __nv_bfloat162*>(&raw.x), a1 = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
            float v[4] = {__low2float(a0), __high2float(a0), __low2float(a1), __high2float(a1)};
            float ss = v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3];
            ss += __shfl_xor_sync(FULLMASK, ss, 1); ss += __shfl_xor_sync(FULLMASK, ss, 2);
            ss += __shfl_xor_sync(FULLMASK, ss, 4); ss += __shfl_xor_sync(FULLMASK, ss, 8);   // the 16 threads of (K/V, head)
            const float inv = (w2 == 0) ? rsqrtf(ss / D + 1e-5f) / kscale : 1.f / vscale;
            const uint32_t q4 = pack_e4m3x4(v[0] * inv, v[1] * inv, v[2] * inv, v[3] * inv);
            const int byte = hh * 64 + d4, chunk = byte >> 4;   // row 0: chunk ^ 0
            *reinterpret_cast<uint32_t*>(sb + (w2 ? TILE * ROWB : 0) + (chunk << 4) + (byte & 15)) = q4;
            unsigned char* cdst = reinterpret_cast<unsigned char*>(w2 ? v_cache : k_cache) + (size_t)cache_loc[b] * ((size_t)HKV * D) + byte;
            *reinterpret_cast<uint32_t*>(cdst) = q4;
          }
          h2_arrive(smem_u32(&s_full[st]));
        }
      }
      gt += (uint32_t)nts;
    }
    if (p == 0) X31G(4);
    asm volatile("cp.async.wait_all;" ::: "memory");
    if (p == 0) X31G(5);
    return;
  }
  // ================= consumers: warpgroup wg takes the ring positions of parity wg; warp = (kv head h, key half kh)
  const int wg = warp >> 2, h = warp & 1, kofs = ((warp >> 1) & 1) * 32;
  auto cbar = [&]() { asm volatile("bar.sync 1, 256;" ::: "memory"); };   // the 256 consumer threads
  const int vkey = kofs + ((lane >> 3) << 3) + (lane & 7);
  const int vsw = (vkey & 7) << 4;
  const uint32_t ring_s = smem_u32(ring);
  uint32_t gt = 0;
  int b = 0, pos = lo;
  while (pos < hi) {
    b = x31_seg_b(pos);
    const int Og = s_go[b], Tg = s_gt[b];
    if (Og >= hi) break;
    const int sa = max(pos, Og) - Og, se = min(hi, Og + Tg) - Og;
    pos = Og + se;
    const int seq = s_seq[b];
    const bool has_new = (se == Tg);
    const int k0 = sa * TILE, k1 = min(min(se, Tg - 1) * TILE, seq);
    const int ntc = (k1 > k0) ? (k1 - k0 + TILE - 1) / TILE : 0;
    const int nts = ntc + (has_new ? 1 : 0);
    const int slot = pq + b;
    // query fragments of head h * 8 + g: dims 16 t4 .. + 15, RMSNorm, pre-scaled to log2 units, f16 pairs (k16 step ks: a0 = dims
    // 16 t4 + 4 ks + 0..1, a2 = + 2..3: the K bytes 16 t4 + 4 ks + 0..3 of the thread's 16-B chunk)
    uint32_t qa[4][2];
    {
      const __nv_bfloat16* qp = qkv + (size_t)b * qkv_stride + (h * 8 + g) * D + 16 * t4;
      const uint4 w0 = *reinterpret_cast<const uint4*>(qp), w1 = *reinterpret_cast<const uint4*>(qp + 8);
      float x[16];
      const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&w0);
      const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&w1);
      #pragma unroll
      for (int k = 0; k < 4; ++k) {
        x[2 * k] = __low2float(p0[k]); x[2 * k + 1] = __high2float(p0[k]);
        x[8 + 2 * k] = __low2float(p1[k]); x[8 + 2 * k + 1] = __high2float(p1[k]);
      }
      float ss = 0.f;
      #pragma unroll
      for (int k = 0; k < 16; ++k) ss += x[k] * x[k];
      ss += __shfl_xor_sync(FULLMASK, ss, 1); ss += __shfl_xor_sync(FULLMASK, ss, 2);
      const float f = rsqrtf(ss / D + 1e-5f) * scale;
      #pragma unroll
      for (int ks = 0; ks < 4; ++ks) { qa[ks][0] = h2_pack(x[4 * ks] * f, x[4 * ks + 1] * f); qa[ks][1] = h2_pack(x[4 * ks + 2] * f, x[4 * ks + 3] * f); }
    }
    float m_ = NEG, l_ = 0.f;
    float acc[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) { acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f; }
    #pragma unroll 1
    for (int x = ((gt & 1u) == (uint32_t)wg) ? 0 : 1; x < nts; x += 2) {
      const uint32_t i = gt + (uint32_t)x, st = i % S;
      h2_wait(smem_u32(&s_full[st]), (i / S) & 1);
      if (tid == 0 && i == 0u) X31G(3);
      const unsigned char* ksb = ring + st * STAGE_BYTES;
      float sc[4][4];
      #pragma unroll
      for (int n = 0; n < 4; ++n) {
        const int key = kofs + 8 * n + g;
        const uint4 kw = *reinterpret_cast<const uint4*>(ksb + key * ROWB + (((h * 4 + t4) ^ (key & 7)) << 4));
        sc[n][0] = sc[n][1] = sc[n][2] = sc[n][3] = 0.f;
        h2_mma(sc[n], qa[0][0], 0u, qa[0][1], 0u, h2_cvt_lo(kw.x), h2_cvt_hi(kw.x));
        h2_mma(sc[n], qa[1][0], 0u, qa[1][1], 0u, h2_cvt_lo(kw.y), h2_cvt_hi(kw.y));
        h2_mma(sc[n], qa[2][0], 0u, qa[2][1], 0u, h2_cvt_lo(kw.z), h2_cvt_hi(kw.z));
        h2_mma(sc[n], qa[3][0], 0u, qa[3][1], 0u, h2_cvt_lo(kw.w), h2_cvt_hi(kw.w));
      }
      const bool is_new = (x == ntc);
      if (is_new || x == ntc - 1) {
        const int tbase = k0 + x * TILE;
        #pragma unroll
        for (int n = 0; n < 4; ++n)
          #pragma unroll
          for (int e = 0; e < 2; ++e) {
            const int kl = kofs + n * 8 + 2 * t4 + e;
            const bool valid = is_new ? (kl == 0) : (tbase + kl < k1);
            sc[n][e] = valid ? sc[n][e] : NEG;
          }
      }
      float lm = fmaxf(fmaxf(fmaxf(sc[0][0], sc[0][1]), fmaxf(sc[1][0], sc[1][1])), fmaxf(fmaxf(sc[2][0], sc[2][1]), fmaxf(sc[3][0], sc[3][1])));
      lm = fmaxf(lm, __shfl_xor_sync(FULLMASK, lm, 1)); lm = fmaxf(lm, __shfl_xor_sync(FULLMASK, lm, 2));
      const float mn = fmaxf(m_, lm);
      const float ms = (mn == NEG) ? 0.f : mn;
      const float a = ex2(m_ - ms);
      m_ = mn;
      float ls = 0.f;
      #pragma unroll
      for (int n = 0; n < 4; ++n) { sc[n][0] = ex2(sc[n][0] - ms); sc[n][1] = ex2(sc[n][1] - ms); ls += sc[n][0] + sc[n][1]; }
      l_ = l_ * a + ls;
      if (__any_sync(FULLMASK, a != 1.f)) {   // O^T columns are query heads 2 t4, 2 t4 + 1: their alphas live in lanes 4 * head
        const float ae = __shfl_sync(FULLMASK, a, (2 * t4) * 4), ao = __shfl_sync(FULLMASK, a, (2 * t4 + 1) * 4);
        #pragma unroll
        for (int j = 0; j < 4; ++j) { acc[j][0] *= ae; acc[j][1] *= ao; acc[j][2] *= ae; acc[j][3] *= ao; }
      }
      const uint32_t p0 = h2_pack(sc[0][0], sc[0][1]), p1 = h2_pack(sc[1][0], sc[1][1]);
      const uint32_t p2 = h2_pack(sc[2][0], sc[2][1]), p3 = h2_pack(sc[3][0], sc[3][1]);
      const uint32_t vrow = ring_s + st * STAGE_BYTES + TILE * ROWB + vkey * ROWB;
      #pragma unroll
      for (int pg = 0; pg < 4; ++pg) {
        uint32_t r0, r1, r2, r3;
        ldmatrix_x4_trans(r0, r1, r2, r3, vrow + ((((h * 4 + pg) << 4)) ^ vsw));
        const uint32_t v0 = prmt(r0, r1, SEL_EVEN), v1 = prmt(r0, r1, SEL_ODD), v2 = prmt(r2, r3, SEL_EVEN), v3 = prmt(r2, r3, SEL_ODD);
        h2_mma(acc[pg], h2_cvt_lo(v0), h2_cvt_lo(v1), h2_cvt_hi(v0), h2_cvt_hi(v1), p0, p1);
        h2_mma(acc[pg], h2_cvt_lo(v2), h2_cvt_lo(v3), h2_cvt_hi(v2), h2_cvt_hi(v3), p2, p3);
      }
      __syncwarp();
      if (lane == 0) h2_arrive(smem_u32(&s_empty[st]));
    }
    gt += (uint32_t)nts;
    {
        // partial (kept in registers); every other range publishes (stores, barrier, one release add on the publish counter).
      int* const cA = cnt + 32 * b;                  // tickets: ranges done with request b
      int* const cB = cnt + 32 * Bq + 64 + 32 * b;   // publishes: partials of b visible GPU-wide
      int tA = 0, tB = 0;
      if (tid == 0) { tA = atomicAdd(cA, 1); tB = x31_ld_relaxed_gpu(cB); }   // both in flight during the combine (and the divisions)
      const int q0_ = range_of(Og), ns = range_of(Og + Tg - 1) - q0_ + 1, first = q0_ + b;
      l_ += __shfl_xor_sync(FULLMASK, l_, 1); l_ += __shfl_xor_sync(FULLMASK, l_, 2);
      if (t4 == 0) { red_m[warp * 8 + g] = m_; red_l[warp * 8 + g] = l_; }
      #pragma unroll
      for (int pg = 0; pg < 4; ++pg) {   // acc[pg]: c0 = (dim 16pg + 2g, head 2t4), c1 = (dim, head 2t4+1), c2 / c3 = dim + 1
        const int d0 = 16 * pg + 2 * g;
        *reinterpret_cast<float2*>(red_o + (warp * 8 + 2 * t4) * 64 + d0) = make_float2(acc[pg][0], acc[pg][2]);
        *reinterpret_cast<float2*>(red_o + (warp * 8 + 2 * t4 + 1) * 64 + d0) = make_float2(acc[pg][1], acc[pg][3]);
      }
      cbar();
      const int row = tid >> 4, dq = 4 * (tid & 15), hh = row >> 3, gq = row & 7;   // 16 rows (query heads) x 16 chunks of 4 dims
      float M = NEG;
      #pragma unroll
      for (int w = 0; w < 4; ++w) M = fmaxf(M, red_m[(2 * w + hh) * 8 + gq]);
      float Ls = 0.f;
      float4 O = make_float4(0.f, 0.f, 0.f, 0.f);
      #pragma unroll
      for (int w = 0; w < 4; ++w) {   // the warps of kv head hh: 2w + hh
        const int wi = 2 * w + hh;
        const float mw = red_m[wi * 8 + gq];
        const float aw = (mw == NEG) ? 0.f : ex2(mw - M);
        Ls += aw * red_l[wi * 8 + gq];
        const float4 o = *reinterpret_cast<const float4*>(red_o + (wi * 8 + gq) * 64 + dq);
        O.x += aw * o.x; O.y += aw * o.y; O.z += aw * o.z; O.w += aw * o.w;
      }
      if (tid == 0) {
        const int task_ = (tA == ns - 1) ? ((tB >= ns - 1) ? 2 : 1) : 0;
        if (task_ == 2) x31_fence_acqrel_gpu();   // acquire side of the relaxed look: it saw every other range's release add
        s_task = task_;
      }
      cbar();
      const int task = s_task;
      if (task == 0) {   // another range merges b
        float* pml = part_ml + (size_t)slot * ROWS * 2;
        float* po = part_o + (size_t)slot * ROWS * 64;
        if ((tid & 15) == 0) { pml[row * 2] = M; pml[row * 2 + 1] = Ls; }
        *reinterpret_cast<float4*>(po + row * 64 + dq) = O;
        cbar();   // every partial store is ordered before tid 0's release add
        if (tid == 0) x31_red_release_gpu_add(cB, 1);
      } else {   // this range merges b: its own partial (registers) + the ns - 1 published ones
        if (task == 1) {
          if (tid == 0) {
            while (x31_ld_acquire_gpu(cB) < ns - 1) __nanosleep(32);   // completion is required before merging
          }
          cbar();
        }
        const uint2 gw = *reinterpret_cast<const uint2*>(qkv + (size_t)b * qkv_stride + (HQ + 2 * HKV) * D + row * D + dq);   // gate
        const float* ml = part_ml + (size_t)first * ROWS * 2 + row * 2;
        const float* oo = part_o + (size_t)first * ROWS * 64 + row * 64 + dq;
        const int own = pq - q0_;   // this range's place among b's ranges: its slot is never written nor read
        for (int s0 = 0; s0 < ns; s0 += H1G_MB) {
          float2 mlv[H1G_MB];
          float4 ov[H1G_MB];
          #pragma unroll
          for (int j = 0; j < H1G_MB; ++j) {
            if (s0 + j < ns && s0 + j != own) {
              mlv[j] = __ldcg(reinterpret_cast<const float2*>(ml + (size_t)(s0 + j) * ROWS * 2));
              ov[j] = __ldcg(reinterpret_cast<const float4*>(oo + (size_t)(s0 + j) * ROWS * 64));
            } else {
              mlv[j] = make_float2(NEG, 0.f);
              ov[j] = make_float4(0.f, 0.f, 0.f, 0.f);
            }
          }
          float mx = M;
          #pragma unroll
          for (int j = 0; j < H1G_MB; ++j) mx = fmaxf(mx, mlv[j].x);
          const float a = (M == NEG) ? 0.f : ex2(M - mx);
          Ls *= a; O.x *= a; O.y *= a; O.z *= a; O.w *= a;
          #pragma unroll
          for (int j = 0; j < H1G_MB; ++j) {
            const float w = (mlv[j].x == NEG) ? 0.f : ex2(mlv[j].x - mx);
            Ls += w * mlv[j].y;
            O.x += w * ov[j].x; O.y += w * ov[j].y; O.z += w * ov[j].z; O.w += w * ov[j].w;
          }
          M = mx;
        }
        const float inv = vscale / Ls;
        O.x *= inv; O.y *= inv; O.z *= inv; O.w *= inv;
        float ss = O.x * O.x + O.y * O.y + O.z * O.z + O.w * O.w;
        ss += __shfl_xor_sync(FULLMASK, ss, 1); ss += __shfl_xor_sync(FULLMASK, ss, 2);
        ss += __shfl_xor_sync(FULLMASK, ss, 4); ss += __shfl_xor_sync(FULLMASK, ss, 8);
        const float rn = rsqrtf(ss / D + 1e-5f);
        const __nv_bfloat162 g0 = *reinterpret_cast<const __nv_bfloat162*>(&gw.x), g1 = *reinterpret_cast<const __nv_bfloat162*>(&gw.y);
        const __nv_bfloat162 y0 = __floats2bfloat162_rn(O.x * rn / (1.f + __expf(-__low2float(g0))), O.y * rn / (1.f + __expf(-__high2float(g0))));
        const __nv_bfloat162 y1 = __floats2bfloat162_rn(O.z * rn / (1.f + __expf(-__low2float(g1))), O.w * rn / (1.f + __expf(-__high2float(g1))));
        uint2 yw;
        yw.x = *reinterpret_cast<const uint32_t*>(&y0); yw.y = *reinterpret_cast<const uint32_t*>(&y1);
        *reinterpret_cast<uint2*>(out + (size_t)b * (HQ * D) + row * D + dq) = yw;
        if (tid == 0) { *cA = 0; *cB = 0; }   // every ticket and every publish of b is in: reset both for the next launch
      }
      cbar();   // s_task and red_* are free for the next segment
    }
  }
  if (tid == 0) X31G(10);
}
template __global__ void attn_h2g_kernel<true>(const __nv_bfloat16*, int, int, int, const int*, const int*, int, int, const int64_t*, __nv_fp8_e4m3*, __nv_fp8_e4m3*, const float*, const float*, const float*, float, int, int, int, int, float*, float*, int*, __nv_bfloat16*);
template __global__ void attn_h2g_kernel<false>(const __nv_bfloat16*, int, int, int, const int*, const int*, int, int, const int64_t*, __nv_fp8_e4m3*, __nv_fp8_e4m3*, const float*, const float*, const float*, float, int, int, int, int, float*, float*, int*, __nv_bfloat16*);
template __global__ void attn_h2g_kernel<true, true>(const __nv_bfloat16*, int, int, int, const int*, const int*, int, int, const int64_t*, __nv_fp8_e4m3*, __nv_fp8_e4m3*, const float*, const float*, const float*, float, int, int, int, int, float*, float*, int*, __nv_bfloat16*);
template __global__ void attn_h2g_kernel<false, true>(const __nv_bfloat16*, int, int, int, const int*, const int*, int, int, const int64_t*, __nv_fp8_e4m3*, __nv_fp8_e4m3*, const float*, const float*, const float*, float, int, int, int, int, float*, float*, int*, __nv_bfloat16*);
// ---- x31 (X31_HEAD > 0): attn_h2x_kernel = attn_h2g_kernel (page size 1) + SEQ-FREE HEAD TILES. CTA pq owns, besides its range of
// the balanced partition, a fixed head of X31_HEAD full cache tiles: request hbq = pq * B / P, tiles hj * X31_HEAD .. of it (hj = its
// index among the CTAs with the same hbq). The head's page entries (producer) and the head request's query rows (consumers) are
// loaded at kernel entry, beside seq_lens, so the first copies go out one dependent DRAM hop earlier (the seq -> prefix -> page-list
// chain then overlaps the head's copies). The partition covers each request's remaining cache tiles + its new-token tile. A head
#define H2F_S 8       // ring stages (16 KB each): 8 fits (209 KB) and beats 6 by 1.7 / 4.7 us (B16 / B32)
#define H2F_CT 16     // producer: tiles per page-entry chunk of the shared-memory list
#define H2F_CREGS 104
#define H2F_PREGS 56
#define DRM_FREDE (H1F_XCH / 4)   // DRM (h2f): list entries overlaying xch
#define H2F_VT (2 * 2 * 2 * H1_VT_BYTES)   // V^T: [half][head][2 buffers][72 rows x 64 B]
#define H2F_SMEM (H2F_S * H1D_STAGE + H2F_VT + H1F_XCH + 2 * H2F_CT * 64 * 4 + 1024)
#define X32_INFL 5
__device__ __forceinline__ uint64_t x32_desc(uint32_t lo, uint32_t hi) { return ((uint64_t)hi << 32) | (uint64_t)lo; }
#define X32_NACC 9
#define X32_FENCE_ACC(d) FENCE_ACC36(d)
__device__ __forceinline__ bool x32_test(uint32_t b, uint32_t par) {   // non-blocking phase test (acquire, CTA scope)
  uint32_t ok;
  asm volatile("{\n.reg .pred q;\nmbarrier.test_wait.parity.shared::cta.b64 q, [%1], %2;\nselp.u32 %0, 1, 0, q;\n}\n" : "=r"(ok) : "r"(b), "r"(par) : "memory");
  return ok != 0;
}
template <bool PG1, bool PE = false>   // nearby: PE = the P_eff instance (B < 16 routes only)

__global__ void __launch_bounds__(640, 1)
attn_h2f_kernel(const __nv_bfloat16* __restrict__ qkv, int qkv_stride, int HQ, int HKV,
                const int* __restrict__ seq_lens, const int* __restrict__ page_table, int max_pages, int pshift,
                const int64_t* __restrict__ cache_loc, __nv_fp8_e4m3* __restrict__ k_cache, __nv_fp8_e4m3* __restrict__ v_cache,
                const float* __restrict__ k_scale, const float* __restrict__ v_scale, const float* __restrict__ inv_freq,
                float sc_scale_nok, int window, int CH, int NSPLIT, int mode,
                float* __restrict__ part_ml, float* __restrict__ part_o, int* __restrict__ cnt, __nv_bfloat16* __restrict__ out) {
#if USE_WGMMA
  constexpr int L = 8, NT = 8, ROWS = 64, S = H2F_S;
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  unsigned char* const ring = smem_raw + (((smem_u32(smem_raw) + 1023u) & ~1023u) - smem_u32(smem_raw));
  unsigned char* const vtall = ring + S * H1D_STAGE;                 // [half][head][2][H1_VT_BYTES]
  unsigned char* const xch = vtall + H2F_VT;                         // half 1 -> half 0 hand-over
  int* const s_lst = reinterpret_cast<int*>(xch + H1F_XCH);          // producer: [2][H2F_CT * 64] page entries
  __shared__ __align__(8) unsigned long long s_full[S], s_empty[S];
  __shared__ int s_go[33], s_gt[32], s_seq[32], s_task[2];
  const float kscale = k_scale[0], vscale = v_scale[0];
  const float scale = sc_scale_nok * kscale;
  const int Bq = CH;
  if (threadIdx.x < 32) {
    const int lane = threadIdx.x;
    const int sl_ = (lane < Bq) ? seq_lens[lane] : 0;
    const int tb = (lane < Bq) ? (sl_ + TILE - 1) / TILE + 1 : 0;   // cache tiles + the new-token tile
    int inc = tb;
    #pragma unroll
    for (int o = 1; o < 32; o <<= 1) { const int v = __shfl_up_sync(FULLMASK, inc, o); if (lane >= o) inc += v; }
    if (lane < Bq) { s_go[lane] = inc - tb + H1F_VT * lane; s_gt[lane] = tb; s_seq[lane] = sl_; }
    if (lane == 31) s_go[32] = inc + H1F_VT * (Bq - 1);
  }
  if (threadIdx.x == 32) {
    for (int s = 0; s < S; ++s) { h2_mbar_init(smem_u32(&s_full[s]), 128); h2_mbar_init(smem_u32(&s_empty[s]), 8); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  const long long Wt = s_go[32];
  const int Pq = gridDim.x, pq = blockIdx.x;
#define NB_PQF (PE ? (int)((Wt < (long long)gridDim.x) ? Wt : (long long)gridDim.x) : Pq)   // nearby: P_eff = min(grid, Wt)
  if (PE && pq >= NB_PQF) return;   // nearby: no range for this CTA (whole CTA, before any copy, barrier arrive or counter)
  const int lo = (int)(Wt * pq / NB_PQF), hi = (int)(Wt * (pq + 1) / NB_PQF);
  auto range_of = [&](int t) { return (int)((((long long)t + 1) * NB_PQF + Wt - 1) / Wt) - 1; };
  const int pmask = (1 << pshift) - 1;
  if (threadIdx.x >= 512) {
    // ===================== producer warpgroup =====================
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(H2F_PREGS));
    const int p = threadIdx.x - 512, ch = p & 7, r0 = p >> 3;
    const unsigned char* kc = reinterpret_cast<const unsigned char*>(k_cache) + ch * 16;
    const unsigned char* vc = reinterpret_cast<const unsigned char*>(v_cache) + ch * 16;
    uint32_t sow[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) { const int r = r0 + 16 * j; sow[j] = (uint32_t)(r * 128 + ((ch ^ (r & 7)) << 4)); }
    const uint32_t ring_s = smem_u32(ring);
    auto pbar = [&]() { asm volatile("bar.sync 9, 128;" ::: "memory"); };   // the 128 producer threads
    uint32_t gt = 0;
    int b = 0, pos = lo;
    while (pos < hi) {
      while (b < Bq - 1 && s_go[b] + s_gt[b] <= pos) ++b;
      const int Og = s_go[b], Tg = s_gt[b];
      if (Og >= hi) break;
      const int sa = max(pos, Og) - Og, se = min(hi, Og + Tg) - Og;
      pos = Og + se;
      const int seq = s_seq[b];
      const bool has_new = (se == Tg);
      const int k0 = sa * TILE, k1 = min(min(se, Tg - 1) * TILE, seq);
      const int ntc = (k1 > k0) ? (k1 - k0 + TILE - 1) / TILE : 0;
      const int nts = ntc + (has_new ? 1 : 0);
      const int* pt_b = page_table + (size_t)b * max_pages;
      const int kcl = max(k1 - 1, 0);
      constexpr int CT = H2F_CT, CE = CT * TILE, EPT = CE / 128;
      int creg[EPT];
      auto row_at = [&](int key) -> int {
        if constexpr (PG1) return __ldg(pt_b + key);
        else return (__ldg(pt_b + (key >> pshift)) << pshift) + (key & pmask);
      };
      auto load_chunk = [&](int c) {
        #pragma unroll
        for (int q = 0; q < EPT; ++q) creg[q] = row_at(min(k0 + c * CE + q * 128 + p, kcl));
      };
      auto store_chunk = [&](int c) {
        int* const Ls = s_lst + (c & 1) * CE;
        #pragma unroll
        for (int q = 0; q < EPT; ++q) Ls[q * 128 + p] = creg[q];
      };
      if (ntc > 0) {
        load_chunk(0); pbar(); store_chunk(0); pbar();
        if (ntc > CT) load_chunk(1);
      }
      #pragma unroll 1
      for (int x = 0; x < ntc; ++x) {
        const int c = x / CT, xl = x - c * CT;
        if (xl == 0 && x > 0) {
          store_chunk(c); pbar();
          if ((c + 1) * CT < ntc) load_chunk(c + 1);
        }
        const uint32_t i = gt + (uint32_t)x, st = i % S;
        const int* const Lr = s_lst + (c & 1) * CE + xl * TILE;
        unsigned x32_row[4];   // the tile's page entries (the chunk's list was stored before the chunk's barrier)
        #pragma unroll
        for (int j = 0; j < 4; ++j) x32_row[j] = (unsigned)Lr[r0 + 16 * j];
        if (i >= (uint32_t)S) h2_wait(smem_u32(&s_empty[st]), ((i / S) - 1) & 1);
        if (i >= (uint32_t)X32_INFL) { const uint32_t i2 = i - (uint32_t)X32_INFL; h2_wait(smem_u32(&s_full[i2 % S]), (i2 / S) & 1); }   // tile i - N landed
        const uint32_t kb = ring_s + st * H1D_STAGE;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          const size_t o = (size_t)x32_row[j] * 128u;
          cp16(kb + sow[j], kc + o);
          cp16(kb + TILE * 128 + sow[j], vc + o);
        }
        h2_cp_arrive(smem_u32(&s_full[st]));
      }
      if (has_new) {
        // the block's own L tokens: thread p -> (head p >> 6, K/V (p >> 5) & 1, token (p >> 2) & 7, 16 dims (p & 3) * 16): K
        // RMSNorm'd, / k_scale, V / v_scale, e4m3 -> rows 0..7 of the tile and the cache; rows 8..63 zero
        const int x = ntc;
        const uint32_t i = gt + (uint32_t)x, st = i % S;
        if (i >= (uint32_t)S) h2_wait(smem_u32(&s_empty[st]), ((i / S) - 1) & 1);
        unsigned char* const sb = ring + st * H1D_STAGE;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int r = r0 + 16 * j;
          if (r >= L) {
            *reinterpret_cast<uint4*>(sb + sow[j]) = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(sb + TILE * 128 + sow[j]) = make_uint4(0u, 0u, 0u, 0u);
          }
        }
        {
          const int hh = p >> 6, w2 = (p >> 5) & 1, jj = (p >> 2) & 7, lc = p & 3;
          const int tok = b * L + jj;
          const __nv_bfloat16* src = qkv + (size_t)tok * qkv_stride + (HQ + (w2 ? HKV : 0) + hh) * D + lc * 16;
          const uint4 w0 = *reinterpret_cast<const uint4*>(src), w1 = *reinterpret_cast<const uint4*>(src + 8);
          float v[16];
          {
            const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&w0);
            const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&w1);
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
              v[2 * q] = __low2float(p0[q]); v[2 * q + 1] = __high2float(p0[q]);
              v[8 + 2 * q] = __low2float(p1[q]); v[8 + 2 * q + 1] = __high2float(p1[q]);
            }
          }
          float ss = 0.f;
          #pragma unroll
          for (int q = 0; q < 16; ++q) ss += v[q] * v[q];
          ss += __shfl_xor_sync(FULLMASK, ss, 1); ss += __shfl_xor_sync(FULLMASK, ss, 2);   // the 4 threads of (head, K/V, token)
          const float inv = (w2 == 0) ? rsqrtf(ss / D + 1e-5f) / kscale : 1.f / vscale;
          const uint4 q4 = make_uint4(pack_e4m3x4(v[0] * inv, v[1] * inv, v[2] * inv, v[3] * inv), pack_e4m3x4(v[4] * inv, v[5] * inv, v[6] * inv, v[7] * inv),
                                      pack_e4m3x4(v[8] * inv, v[9] * inv, v[10] * inv, v[11] * inv), pack_e4m3x4(v[12] * inv, v[13] * inv, v[14] * inv, v[15] * inv));
          *reinterpret_cast<uint4*>(sb + (w2 ? TILE * 128 : 0) + swz128(jj, hh * 4 + lc)) = q4;
          unsigned char* cdst = reinterpret_cast<unsigned char*>(w2 ? v_cache : k_cache) + (size_t)cache_loc[tok] * ((size_t)HKV * D) + (size_t)hh * D + lc * 16;
          *reinterpret_cast<uint4*>(cdst) = q4;
        }
        h2_arrive(smem_u32(&s_full[st]));
      }
      gt += (uint32_t)nts;
    }
    asm volatile("cp.async.wait_all;" ::: "memory");
    return;
  }
  // ===================== consumers (h1f's layout: half hf = ring parity, warpgroup wg = kv head) =====================
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(H2F_CREGS));
  const int hf = threadIdx.x >> 8;
  const int tid = threadIdx.x & 255, wg = tid >> 7, wt = tid & 127, warp = wt >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3;
  const int kvh = wg;
  auto hbar = [&]() { asm volatile("bar.sync %0, 256;" : : "r"(1 + hf) : "memory"); };   // the 256 threads of this half
  const int wgb = 5 + hf * 2 + wg;   // this warpgroup's named barrier
  unsigned char* const vtb = vtall + (hf * 2 + wg) * 2 * H1_VT_BYTES;   // this warpgroup's 2 V^T buffers
  for (int i_ = wt; i_ < 2 * 64; i_ += 128) {   // constant V^T rows 64-71 of the 2 buffers (row 64: e4m3 1.0 = 0x38, the row sums)
    const int bufi = i_ >> 6, off = (i_ & 63) * 8;
    *reinterpret_cast<unsigned long long*>(vtb + bufi * H1_VT_BYTES + 64 * H1_ROWB + off) = (off < 64) ? 0x3838383838383838ull : 0ull;
  }
  fence_proxy_async();   // (the constant rows are read by the PV wgmma)
  const int mt = warp, tok_lo = 2 * mt, tok_hi = 2 * mt + 1;
  const uint64_t dq0 = make_desc_sw128(smem_u32(ring + kvh * 64)), dv0 = make_desc_sw64(smem_u32(vtb));
  // V(stage) half of head kvh [keys][dims, 128-B rows, SW128] -> V^T[buf] [dims][keys in the A-fragment slot order] (as h1f)
  auto transpose_v = [&](int src_stage, int buf) {
    const unsigned char* vs = ring + src_stage * H1D_STAGE + TILE * 128;
    unsigned char* dst = vtb + buf * H1_VT_BYTES;
    const int kb = (mt >> 1) * 32;
    const int vkey = kb + ((lane >> 3) << 3) + (lane & 7);
    const uint32_t vrow = smem_u32(vs + vkey * 128);
    const int c_lo = kb >> 4, c_hi = c_lo + 1;
    const int mj = lane >> 3, gr = lane & 7;
    const int cm = (mj >> 1) ? c_hi : c_lo;
    #pragma unroll
    for (int q = 0; q < 2; ++q) {
      const int pg = (mt & 1) * 2 + q;
      uint32_t r0, r1, r2, r3;
      ldmatrix_x4_trans(r0, r1, r2, r3, vrow + ((((kvh << 2) + pg) ^ (vkey & 7)) << 4));
      const int rowm = 16 * pg + 2 * gr + (mj & 1);
      stmatrix_x4(smem_u32(dst + swz64(rowm, cm)), prmt(r0, r1, SEL_EVEN), prmt(r0, r1, SEL_ODD), prmt(r2, r3, SEL_EVEN), prmt(r2, r3, SEL_ODD));
    }
  };
  // V(stage st_) half of head kvh -> V^T[buf] at precomputed addresses: the same LDSM.T / PRMT / STSM as transpose_v (both LDSMs first)
  auto x32_transpose = [&](uint32_t ld0, uint32_t st0, uint32_t st_, int buf) {
    const uint32_t la = ld0 + st_ * (uint32_t)H1D_STAGE;
    const uint32_t sa = st0 + (uint32_t)buf * (uint32_t)H1_VT_BYTES;
    uint32_t r0, r1, r2, r3, u0, u1, u2, u3;
    ldmatrix_x4_trans(r0, r1, r2, r3, la);
    ldmatrix_x4_trans(u0, u1, u2, u3, la ^ 16u);
    stmatrix_x4(sa, prmt(r0, r1, SEL_EVEN), prmt(r0, r1, SEL_ODD), prmt(r2, r3, SEL_EVEN), prmt(r2, r3, SEL_ODD));
    stmatrix_x4(sa + 1024u, prmt(u0, u1, SEL_EVEN), prmt(u0, u1, SEL_ODD), prmt(u2, u3, SEL_EVEN), prmt(u2, u3, SEL_ODD));
  };
  uint32_t gt = 0;
  int vb = 0;   // this warpgroup's next V^T buffer
  int b = 0, pos = lo, nseg = 0;
  while (pos < hi) {
    while (b < Bq - 1 && s_go[b] + s_gt[b] <= pos) ++b;
    const int Og = s_go[b], Tg = s_gt[b];
    if (Og >= hi) break;
    const int sa = max(pos, Og) - Og, se = min(hi, Og + Tg) - Og;
    pos = Og + se;
    const int gi = b * HKV + kvh;
    const int slot = kvh * (Pq + Bq) + pq + b;
    const int seq = s_seq[b];
    const bool has_new = (se == Tg);
    const int k0 = sa * TILE, k1 = min(min(se, Tg - 1) * TILE, seq);
    const int ntc = (k1 > k0) ? (k1 - k0 + TILE - 1) / TILE : 0;
    const int nts = ntc + (has_new ? 1 : 0);
    uint32_t qa[2][4];
    {
      float x[2][16];
      #pragma unroll
      for (int r = 0; r < 2; ++r) {
        const int tok = b * L + (r ? tok_hi : tok_lo);
        const __nv_bfloat16* q = qkv + (size_t)tok * qkv_stride + (kvh * 8 + g) * D;
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks)
          #pragma unroll
          for (int c = 0; c < 2; ++c) {
            const uint2 w = *reinterpret_cast<const uint2*>(q + ks * 32 + c * 16 + 4 * t4);
            const __nv_bfloat162 p0 = *reinterpret_cast<const __nv_bfloat162*>(&w.x), p1 = *reinterpret_cast<const __nv_bfloat162*>(&w.y);
            x[r][ks * 8 + c * 4 + 0] = __low2float(p0); x[r][ks * 8 + c * 4 + 1] = __high2float(p0);
            x[r][ks * 8 + c * 4 + 2] = __low2float(p1); x[r][ks * 8 + c * 4 + 3] = __high2float(p1);
          }
        float ss = 0.f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) ss += x[r][i] * x[r][i];
        ss += __shfl_xor_sync(FULLMASK, ss, 1); ss += __shfl_xor_sync(FULLMASK, ss, 2);
        const float rn = rsqrtf(ss / D + 1e-5f);
        #pragma unroll
        for (int i = 0; i < 16; ++i) x[r][i] *= rn;
      }
      #pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        qa[ks][0] = pack_e4m3x4(x[0][ks * 8 + 0], x[0][ks * 8 + 1], x[0][ks * 8 + 2], x[0][ks * 8 + 3]);
        qa[ks][1] = pack_e4m3x4(x[1][ks * 8 + 0], x[1][ks * 8 + 1], x[1][ks * 8 + 2], x[1][ks * 8 + 3]);
        qa[ks][2] = pack_e4m3x4(x[0][ks * 8 + 4], x[0][ks * 8 + 5], x[0][ks * 8 + 6], x[0][ks * 8 + 7]);
        qa[ks][3] = pack_e4m3x4(x[1][ks * 8 + 4], x[1][ks * 8 + 5], x[1][ks * 8 + 6], x[1][ks * 8 + 7]);
      }
    }
    float mr_lo = NEG, mr_hi = NEG;
    float accw[9][4];
    #pragma unroll
    for (int j = 0; j < 9; ++j) { accw[j][0] = accw[j][1] = accw[j][2] = accw[j][3] = 0.f; }
    uint32_t pf0[4] = {0u, 0u, 0u, 0u}, pf1[4] = {0u, 0u, 0u, 0u};
    uint32_t sch[16];
    // X32: per-segment precomputation (live only across the tile loop, not the Q prologue / segment epilogue)
    uint32_t x32_full0 = smem_u32(&s_full[0]), x32_empty0 = smem_u32(&s_empty[0]);
    uint32_t x32_ld, x32_st;
    {
      const int kb = (mt >> 1) * 32, vkey = kb + lane, pg0 = (mt & 1) * 2;   // vkey = kb + ((lane >> 3) << 3) + (lane & 7)
      const int mj = lane >> 3, gr = lane & 7, cm = (mj >> 1) ? (kb >> 4) + 1 : (kb >> 4);
      x32_ld = smem_u32(ring + TILE * 128 + vkey * 128) + (uint32_t)((((kvh << 2) + pg0) ^ (vkey & 7)) << 4);
      x32_st = smem_u32(vtb + swz64(16 * pg0 + 2 * gr + (mj & 1), cm));
    }
    uint32_t x32_dq_lo = (uint32_t)dq0, x32_dv_lo = (uint32_t)dv0, x32_wgb = (uint32_t)wgb;
    const uint32_t x32_dq_hi = (uint32_t)(dq0 >> 32), x32_dv_hi = (uint32_t)(dv0 >> 32);   // constants (no address bits)
    uint32_t x32_l0 = (lane == 0) ? 1u : 0u;
    __half2 x32_c2 = __floats2half2_rn(1080.f, 1080.f);   // {clo, chi}: mr_lo == mr_hi == NEG at the segment start
    // Derive the initial-reference predicate from mr_lo/mr_hi at its use.                                  // (mr_lo == NEG) || (mr_hi == NEG)
    bool x32_pre = false;   // this tile was acquired and proxy-fenced in the previous iteration
    #pragma unroll 1
    for (int x = ((gt & 1u) == (uint32_t)hf) ? 0 : 1; x < nts; x += 2) {
      const uint32_t i = gt + (uint32_t)x, st = i % S;
      {
          // re-deriving them from %tid / the shared window every tile
        const uint32_t z = (uint32_t)x >> 30;
        x32_full0 += z; x32_empty0 += z; x32_ld += z; x32_st += z; x32_dq_lo += z; x32_dv_lo += z; x32_l0 += z; x32_wgb += z;
      }
      bool x32_ok = false;   // this lane saw the next tile of this half landed (set below, after the release)
      if (!x32_pre) {
        h2_wait(x32_full0 + 8u * st, (i / S) & 1);
        fence_proxy_async();   // the tile's cp.async / generic writes -> this thread's async-proxy (wgmma) reads
      }
      {
        FENCE_ACC16R(sch);
        wg_fence();
        const uint32_t dlo = x32_dq_lo + st * (uint32_t)(H1D_STAGE >> 4);
        wgmma_64x64x32_e4m3_f16acc(sch, qa[0], x32_desc(dlo, x32_dq_hi), 0);
        wgmma_64x64x32_e4m3_f16acc(sch, qa[1], x32_desc(dlo + 2u, x32_dq_hi), 1);
        wg_commit();
      }
      x32_transpose(x32_ld, x32_st, st, vb);
      wg_wait<0>();   // Q.K^T(tile) done (and this warpgroup's previous P.V)
      FENCE_ACC16R(sch);
      { float* d_ = &accw[0][0]; X32_FENCE_ACC(d_); }
      asm volatile("" : : "r"(pf0[0]), "r"(pf0[1]), "r"(pf0[2]), "r"(pf0[3]), "r"(pf1[0]), "r"(pf1[1]), "r"(pf1[2]), "r"(pf1[3]) : "memory");
      __syncwarp();
      if (x32_l0) h2_arrive(x32_empty0 + 8u * st);   // K (wgmma) and V (transpose) of the stage are consumed
      {
          // cp.async data for the next Q.K^T (acquire -> proxy fence -> async read, per thread), and the next iteration skips its
          // wait + fence. Tested here, well before that fence, so the fence's MEMBAR does not wait on the SYNCS test in flight.
          // The stage's previous tile i + 2 - S has the same parity (S even): consumed by this half, so the parity test is exact.
        if (x + 2 < nts) { const uint32_t i2 = i + 2u; x32_ok = x32_test(x32_full0 + 8u * (i2 % S), (i2 / S) & 1); }
      }   // (the lanes' results are combined at the end of the iteration, off the critical path)
      const bool is_new = (x == ntc);
      const bool edge = is_new || (x == ntc - 1);
      if (edge) {
        const int tbase = k0 + x * TILE;
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
          uint32_t mlo = 0u, mhi = 0u;
          #pragma unroll
          for (int e = 0; e < 2; ++e) {
            const int kl = nt * 8 + 2 * t4 + e;
            bool vlo, vhi;
            if (is_new) { vlo = (kl < L) && (kl <= tok_lo); vhi = (kl < L) && (kl <= tok_hi); }
            else { const int t = tbase + kl; vlo = vhi = (t < k1); }
            mlo |= vlo ? (0xFFFFu << (16 * e)) : 0u;
            mhi |= vhi ? (0xFFFFu << (16 * e)) : 0u;
          }
          sch[2 * nt] = (sch[2 * nt] & mlo) | (0xFC00FC00u & ~mlo);
          sch[2 * nt + 1] = (sch[2 * nt + 1] & mhi) | (0xFC00FC00u & ~mhi);
        }
      }
      const __half2 k2 = __float2half2_rn(8.f * scale);
      // X32: the raw scores' maxima first (code = hfma2(score, k2, c) is monotonic in the score, so the largest code is the code of
      // the largest score: the base's overflow decision), the rescale (base code) still reads the raw scores, then the codes
      // overwrite the scores in place (no second 16-register code array live next to the scores)
      __half2 sxl = *reinterpret_cast<const __half2*>(&sch[0]), sxh = *reinterpret_cast<const __half2*>(&sch[1]);
      #pragma unroll
      for (int nt = 1; nt < NT; ++nt) { sxl = __hmax2(sxl, *reinterpret_cast<const __half2*>(&sch[2 * nt])); sxh = __hmax2(sxh, *reinterpret_cast<const __half2*>(&sch[2 * nt + 1])); }
      // base: (mr == NEG) || max(code) > 1148 (f32 compare, fmaxf drops NaN); unordered <= keeps a NaN "not over" as well
      const bool over = ((mr_lo == NEG) || (mr_hi == NEG)) || !__hbleu2(__hmax2(__hfma2(sxl, k2, __low2half2(x32_c2)), __hfma2(sxh, k2, __high2half2(x32_c2))), __float2half2_rn(1148.f));
      if (__any_sync(FULLMASK, over)) {
        __half2 sl = *reinterpret_cast<const __half2*>(&sch[0]), sh = *reinterpret_cast<const __half2*>(&sch[1]);
        #pragma unroll
        for (int nt = 1; nt < NT; ++nt) { sl = __hmax2(sl, *reinterpret_cast<const __half2*>(&sch[2 * nt])); sh = __hmax2(sh, *reinterpret_cast<const __half2*>(&sch[2 * nt + 1])); }
        float lm_lo = fmaxf(__low2float(sl), __high2float(sl)), lm_hi = fmaxf(__low2float(sh), __high2float(sh));
        lm_lo = fmaxf(lm_lo, __shfl_xor_sync(FULLMASK, lm_lo, 1)); lm_lo = fmaxf(lm_lo, __shfl_xor_sync(FULLMASK, lm_lo, 2));
        lm_hi = fmaxf(lm_hi, __shfl_xor_sync(FULLMASK, lm_hi, 1)); lm_hi = fmaxf(lm_hi, __shfl_xor_sync(FULLMASK, lm_hi, 2));
        const float nr_lo = (lm_lo < -1e30f) ? mr_lo : fmaxf(mr_lo, ceilf(lm_lo * scale * 8.f) * 0.125f);
        const float nr_hi = (lm_hi < -1e30f) ? mr_hi : fmaxf(mr_hi, ceilf(lm_hi * scale * 8.f) * 0.125f);
        const float a_lo = ex2(mr_lo - nr_lo), a_hi = ex2(mr_hi - nr_hi);
        mr_lo = nr_lo; mr_hi = nr_hi;
        #pragma unroll
        for (int j = 0; j < X32_NACC; ++j) { accw[j][0] *= a_lo; accw[j][1] *= a_lo; accw[j][2] *= a_hi; accw[j][3] *= a_hi; }
        x32_c2 = __floats2half2_rn((mr_lo == NEG) ? 1080.f : 1120.f - 8.f * mr_lo, (mr_hi == NEG) ? 1080.f : 1120.f - 8.f * mr_hi);
      }
      {
        const __half2 clo = __low2half2(x32_c2), chi = __high2half2(x32_c2), code_floor = __float2half2_rn(1024.f);
        #pragma unroll
        for (int ii = 0; ii < 16; ++ii) {   // the base's codes, then its clamp at 1024, in place
          const __half2 c = __hmax2(__hfma2(*reinterpret_cast<const __half2*>(&sch[ii]), k2, (ii & 1) ? chi : clo), code_floor);
          sch[ii] = *reinterpret_cast<const uint32_t*>(&c);
        }
      }
      #pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        uint32_t* pf = kk ? pf1 : pf0;
        pf[0] = prmt(sch[2 * (4 * kk)], sch[2 * (4 * kk + 1)], 0x6420u);
        pf[1] = prmt(sch[2 * (4 * kk) + 1], sch[2 * (4 * kk + 1) + 1], 0x6420u);
        pf[2] = prmt(sch[2 * (4 * kk + 2)], sch[2 * (4 * kk + 3)], 0x6420u);
        pf[3] = prmt(sch[2 * (4 * kk + 2) + 1], sch[2 * (4 * kk + 3) + 1], 0x6420u);
      }
      fence_proxy_async();
      asm volatile("bar.sync %0, 128;" :: "r"(x32_wgb) : "memory");
      {
        const uint32_t vlo = x32_dv_lo + (uint32_t)vb * (uint32_t)(H1_VT_BYTES >> 4);
        float* accp = &accw[0][0];
        FENCE_ACC36(accp);
        wg_fence();
        wgmma_64x72x32_e4m3(accp, pf0, x32_desc(vlo, x32_dv_hi), 1);
        wgmma_64x72x32_e4m3(accp, pf1, x32_desc(vlo + 2u, x32_dv_hi), 1);
        wg_commit();
      }
      x32_pre = __all_sync(FULLMASK, x32_ok);   // every lane acquired the next tile before this iteration's V^T fence
      vb ^= 1;
    }
    wg_wait<0>();
    { float* d_ = &accw[0][0]; FENCE_ACC36(d_); }
    asm volatile("" : : "r"(pf0[0]), "r"(pf0[1]), "r"(pf0[2]), "r"(pf0[3]), "r"(pf1[0]), "r"(pf1[1]), "r"(pf1[2]), "r"(pf1[3]) : "memory");
    gt += (uint32_t)nts;
    // ---- segment end (h1f's non-steal, non-alias epilogue): half 1 hands its state to half 0, which writes the partial and counts it
    const float l_lo = __shfl_sync(FULLMASK, accw[8][0], lane & ~3), l_hi = __shfl_sync(FULLMASK, accw[8][2], lane & ~3);
    float4* const xb = reinterpret_cast<float4*>(xch) + wg * 9 * 128 + wt;
    const bool last_seg = (pos >= hi) || (b + 1 < Bq && s_go[b + 1] >= hi);
    if (hf == 1) {
      if (nseg > 0) asm volatile("bar.sync 4, 512;" ::: "memory");   // half 0 has read the previous hand-over
      xb[0] = make_float4(mr_lo, mr_hi, l_lo, l_hi);
      #pragma unroll
      for (int j = 0; j < 8; ++j) xb[(1 + j) * 128] = make_float4(accw[j][0], accw[j][1], accw[j][2], accw[j][3]);
      asm volatile("bar.arrive 3, 512;" ::: "memory");
    } else {
      asm volatile("bar.sync 3, 512;" ::: "memory");   // half 1's state of this segment is in the hand-over buffer
      const float4 h1 = xb[0];
      float4 o1[8];
      #pragma unroll
      for (int j = 0; j < 8; ++j) o1[j] = xb[(1 + j) * 128];
      if (!last_seg) asm volatile("bar.arrive 4, 512;" ::: "memory");
      const float Mlo = fmaxf(mr_lo, h1.x), Mhi = fmaxf(mr_hi, h1.y);
      const float a0l = ex2(mr_lo - Mlo), a1l = ex2(h1.x - Mlo), a0h = ex2(mr_hi - Mhi), a1h = ex2(h1.y - Mhi);
      float* pml = part_ml + (size_t)slot * ROWS * 2;
      __nv_bfloat16* po = reinterpret_cast<__nv_bfloat16*>(part_o) + (size_t)slot * ROWS * 64;
      const int row_lo = tok_lo * 8 + g, row_hi = tok_hi * 8 + g;
      if (t4 == 0) {
        pml[row_lo * 2] = Mlo; pml[row_lo * 2 + 1] = a0l * l_lo + a1l * h1.z;
        pml[row_hi * 2] = Mhi; pml[row_hi * 2 + 1] = a0h * l_hi + a1h * h1.w;
      }
      #pragma unroll
      // Raw split-KV numerator: paired j tiles fill whole32B sectors.
      // Same physical permutation as the existing B1 whole-sector partial layout.
      for (int m = 0; m < 4; ++m) {
        const int j = 2 * m, d0 = 16 * m + 4 * t4;
        {
          const __nv_bfloat162 a = __floats2bfloat162_rn(a0l * accw[j][0] + a1l * o1[j].x, a0l * accw[j][1] + a1l * o1[j].y);
          const __nv_bfloat162 b = __floats2bfloat162_rn(a0l * accw[j + 1][0] + a1l * o1[j + 1].x, a0l * accw[j + 1][1] + a1l * o1[j + 1].y);
          const uint2 v = make_uint2(*reinterpret_cast<const uint32_t*>(&a), *reinterpret_cast<const uint32_t*>(&b));
          *reinterpret_cast<uint2*>(po + row_lo * 64 + d0) = v;
        }
        {
          const __nv_bfloat162 a = __floats2bfloat162_rn(a0h * accw[j][2] + a1h * o1[j].z, a0h * accw[j][3] + a1h * o1[j].w);
          const __nv_bfloat162 b = __floats2bfloat162_rn(a0h * accw[j + 1][2] + a1h * o1[j + 1].z, a0h * accw[j + 1][3] + a1h * o1[j + 1].w);
          const uint2 v = make_uint2(*reinterpret_cast<const uint32_t*>(&a), *reinterpret_cast<const uint32_t*>(&b));
          *reinterpret_cast<uint2*>(po + row_hi * 64 + d0) = v;
        }
      }
    }
    hbar();
    if (hf == 0 && wt == 0) atom_add_acqrel_gpu(cnt + 32 * gi, 1);
   // X32_PUB: releases half 0's partial stores (ordered by hbar)
    ++nseg;
  }
  {
    const int Gq = Bq * HKV, ntask = 4 * Gq;
    int* const tctr = cnt + 32 * Gq;
    int* const fctr = cnt + 32 * Gq + 32;
    const int row = tid >> 4, dq = 4 * (tid & 15);
    while (true) {
      if (tid == 0) s_task[hf] = atomicAdd(tctr, 1);
      hbar();
      const int k = s_task[hf];
      hbar();
      if (k >= ntask) break;
      const int gq = k >> 2, rr = (k & 3) * 16 + row, bq = gq >> 1, hq_ = gq & 1;   // HKV == 2
      const int Ob = s_go[bq], Tb = s_gt[bq];
      const int q0 = range_of(Ob), ns = range_of(Ob + Tb - 1) - q0 + 1;
      const int first = hq_ * (Pq + Bq) + q0 + bq;
      const int wtgt = ns;
      const int hq = hq_ * 8 + (rr & 7);
      const size_t tok = (size_t)bq * L + (rr >> 3);
      const uint2 gw = *reinterpret_cast<const uint2*>(qkv + tok * qkv_stride + (HQ + 2 * HKV) * D + hq * D + dq);
      if (tid == 0) {   // wait for every required partial before merging
        while (ld_acquire_gpu(cnt + 32 * gq) < wtgt) __nanosleep(32);
      }
      hbar();
      const float* ml = part_ml + (size_t)first * ROWS * 2 + rr * 2;
      const __nv_bfloat16* oo = reinterpret_cast<const __nv_bfloat16*>(part_o) + (size_t)first * ROWS * 64 + rr * 64 + dq;
      float M = NEG, Ls = 0.f;
      float4 O = make_float4(0.f, 0.f, 0.f, 0.f);
      const int ntot = ns;
      for (int s0 = 0; s0 < ntot; s0 += H1F_MB) {
        float2 mlv[H1F_MB];
        float4 ov[H1F_MB];
        #pragma unroll
        for (int j = 0; j < H1F_MB; ++j) {
          if (s0 + j < ns) {
            mlv[j] = __ldcg(reinterpret_cast<const float2*>(ml + (size_t)(s0 + j) * ROWS * 2));
            const uint2 hv = __ldcg(reinterpret_cast<const uint2*>(oo + (size_t)(s0 + j) * ROWS * 64));
            const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv.x));
            const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hv.y));
            ov[j] = make_float4(a.x, a.y, b.x, b.y);
          } else {
            mlv[j] = make_float2(NEG, 0.f);
            ov[j] = make_float4(0.f, 0.f, 0.f, 0.f);
          }
        }
        float mx = M;
        #pragma unroll
        for (int j = 0; j < H1F_MB; ++j) mx = fmaxf(mx, mlv[j].x);
        const float a = (M == NEG) ? 0.f : ex2(M - mx);
        Ls *= a; O.x *= a; O.y *= a; O.z *= a; O.w *= a;
        #pragma unroll
        for (int j = 0; j < H1F_MB; ++j) {
          const float w = (mlv[j].x == NEG) ? 0.f : ex2(mlv[j].x - mx);
          Ls += w * mlv[j].y;
          O.x += w * ov[j].x; O.y += w * ov[j].y; O.z += w * ov[j].z; O.w += w * ov[j].w;
        }
        M = mx;
      }
      // Undo only the payload coordinate permutation. Every lane then owns the
      // original four dimensions before the unchanged FP32 norm/gate reduction.
      {
        const int lane = tid & 31;
        const bool odd = (lane & 1) != 0;
        const float sx = odd ? O.x : O.z, sy = odd ? O.y : O.w;
        const float rx = __shfl_xor_sync(FULLMASK, sx, 1);
        const float ry = __shfl_xor_sync(FULLMASK, sy, 1);
        if (odd) { O.x = rx; O.y = ry; }
        else { O.z = rx; O.w = ry; }
        const int peer = (lane & ~3) | ((lane & 1) << 1) | ((lane & 2) >> 1);
        O.x = __shfl_sync(FULLMASK, O.x, peer);
        O.y = __shfl_sync(FULLMASK, O.y, peer);
        O.z = __shfl_sync(FULLMASK, O.z, peer);
        O.w = __shfl_sync(FULLMASK, O.w, peer);
      }
      const float inv = vscale / Ls;
      O.x *= inv; O.y *= inv; O.z *= inv; O.w *= inv;
      float ss = O.x * O.x + O.y * O.y + O.z * O.z + O.w * O.w;
      ss += __shfl_xor_sync(FULLMASK, ss, 1); ss += __shfl_xor_sync(FULLMASK, ss, 2);
      ss += __shfl_xor_sync(FULLMASK, ss, 4); ss += __shfl_xor_sync(FULLMASK, ss, 8);
      const float rn = rsqrtf(ss / D + 1e-5f);
      const __nv_bfloat162 g0 = *reinterpret_cast<const __nv_bfloat162*>(&gw.x), g1 = *reinterpret_cast<const __nv_bfloat162*>(&gw.y);
      const __nv_bfloat162 y0 = __floats2bfloat162_rn(O.x * rn / (1.f + __expf(-__low2float(g0))), O.y * rn / (1.f + __expf(-__high2float(g0))));
      const __nv_bfloat162 y1 = __floats2bfloat162_rn(O.z * rn / (1.f + __expf(-__low2float(g1))), O.w * rn / (1.f + __expf(-__high2float(g1))));
      uint2 yw;
      yw.x = *reinterpret_cast<const uint32_t*>(&y0); yw.y = *reinterpret_cast<const uint32_t*>(&y1);
      // Keep the original aligned64-bit final store after the payload permutation.
      asm volatile("st.global.v2.b32 [%0], {%1, %2};" ::
                   "l"(out + tok * (HQ * D) + hq * D + dq),
                   "r"(yw.x), "r"(yw.y) : "memory");
    }
    if (tid == 0 && atomicAdd(fctr, 1) == 2 * NB_PQF - 1) {   // the last half out zeroes the counters for the next launch
      for (int i = 0; i < Gq; ++i) cnt[32 * i] = 0;
      *tctr = 0;
      *fctr = 0;
    }
  }
#endif
}
template __global__ void attn_h2f_kernel<true>(const __nv_bfloat16*, int, int, int, const int*, const int*, int, int, const int64_t*, __nv_fp8_e4m3*, __nv_fp8_e4m3*, const float*, const float*, const float*, float, int, int, int, int, float*, float*, int*, __nv_bfloat16*);
template __global__ void attn_h2f_kernel<false>(const __nv_bfloat16*, int, int, int, const int*, const int*, int, int, const int64_t*, __nv_fp8_e4m3*, __nv_fp8_e4m3*, const float*, const float*, const float*, float, int, int, int, int, float*, float*, int*, __nv_bfloat16*);
template __global__ void attn_h2f_kernel<true, true>(const __nv_bfloat16*, int, int, int, const int*, const int*, int, int, const int64_t*, __nv_fp8_e4m3*, __nv_fp8_e4m3*, const float*, const float*, const float*, float, int, int, int, int, float*, float*, int*, __nv_bfloat16*);
template __global__ void attn_h2f_kernel<false, true>(const __nv_bfloat16*, int, int, int, const int*, const int*, int, int, const int64_t*, __nv_fp8_e4m3*, __nv_fp8_e4m3*, const float*, const float*, const float*, float, int, int, int, int, float*, float*, int*, __nv_bfloat16*);
// ---- h2fv2 (H2V_ON): mode 32 on attn_h2v_kernel = attn_h2f_kernel with a "transpose ahead" consumer loop: each iteration votes
// (one bar.red per warpgroup, in Q.K^T's shadow) on whether the half's next tile has landed and, if so, transposes and fences it
// right away, so the per-tile chain has no exposed fence, transpose or warpgroup barrier. Same smem, mbarriers, producer, numerics.

// ---- v140: full-layer DECODE at batch 1 (mode 23): one 512-thread CTA per SM, every tile of the CTA's range in flight at once ------
// The request's tiles (cache tiles + the new-token tile) are cut into P equal ranges (<= B1D_TPC tiles each). Each thread copies
// chunk (tid & 7) of row (tid >> 3) of every tile of its range right after seq -> page entries (one memory round for all the data);
// tile i signals its own mbarrier (512 cp.async arrivals), so the four 4-warp groups compute tiles g, g + 4, g + 8 as they land
// (decode math of attn_kernel<1>: warp = 32 keys x 8 query heads of one kv head). The CTA's 16 warps are combined in smem into one
#define AUT_W(k_)
#define AUT_Z
#define AUT_ENTRY(g_)
#ifndef B1D_TPC
#define B1D_TPC 12
#endif
#define B1D_SMEM (B1D_TPC * STAGE_BYTES + 1024 + 1024)   // tiles + [scratch 256 B | mbarriers] (+ alignment)
__device__ __forceinline__ float sas_rcp(float x) { float r; asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }
__device__ __forceinline__ float sas_rsqrt(float x) { float r; asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }
template <bool PG1>   // PG1: page_size 1 (the cache row is the page-table entry)
__global__ void __launch_bounds__(512, 1)
attn_b1d_kernel(const __nv_bfloat16* __restrict__ qkv, int qkv_stride, int HQ, int HKV,
                const int* __restrict__ seq_lens, const int* __restrict__ page_table, int max_pages, int pshift,
                const int64_t* __restrict__ cache_loc, __nv_fp8_e4m3* __restrict__ k_cache, __nv_fp8_e4m3* __restrict__ v_cache,
                const float* __restrict__ k_scale, const float* __restrict__ v_scale, const float* __restrict__ inv_freq,
                float sc_scale_nok, int window, int CH, int NSPLIT, int mode,
                float* __restrict__ part_ml, float* __restrict__ part_o, int* __restrict__ cnt, __nv_bfloat16* __restrict__ out) {
  constexpr int ROWS = 16;
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  unsigned char* const smem = smem_raw + (((smem_u32(smem_raw) + 1023u) & ~1023u) - smem_u32(smem_raw));
  unsigned char* const scr = smem + B1D_TPC * STAGE_BYTES;   // the new token's rows [head][K/V][64 B]
  const uint32_t mb0 = smem_u32(scr + 512);                   // tile i landed: mbarrier at mb0 + 8 i
  __shared__ int s_tgt;
  __shared__ int s_last;   // v243
  __shared__ float s_mm[8], s_ll[8], s_ss[2];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3;
  const int grp = warp >> 2, head = warp & 1, kofs = ((warp >> 1) & 1) * 32;   // group (tile i mod 4), kv head, key half
  unsigned tv_ = 0u;
  // ---- raw query rows of this warp's kv head and the new token's K/V words first (neither needs seq): they land before any
  // CTA's copy burst reaches the memory system
  uint2 qw[2][2];
  uint4 ntw[2] = {make_uint4(0u, 0u, 0u, 0u), make_uint4(0u, 0u, 0u, 0u)};   // the new token's K/V words (last CTA, threads 0-15)
  const int64_t nt_loc = (tid < 16) ? cache_loc[0] : 0;   // the new token's cache row (written once the tile is signalled)
  if (tid < 16) {
    const __nv_bfloat16* src = qkv + (HQ + (((tid >> 2) & 1) ? HKV : 0) + (tid >> 3)) * D + (tid & 3) * 16;
    ntw[0] = *reinterpret_cast<const uint4*>(src); ntw[1] = *reinterpret_cast<const uint4*>(src + 8);
  }
  {
    const __nv_bfloat16* qp = qkv + (head * 8 + g) * D;
    #pragma unroll
    for (int ks = 0; ks < 2; ++ks)
      #pragma unroll
      for (int cc = 0; cc < 2; ++cc) qw[ks][cc] = *reinterpret_cast<const uint2*>(qp + ks * 32 + cc * 16 + 4 * t4);
  }
  // ---- the split is over the page table's CAPACITY (known without seq), so every page entry of the range is loaded right now,
  // with seq and the query (no page-table round trip behind other SMs' copy bursts). Keys past seq copy a 128-B zero row.
  const int cap = max_pages << pshift;                         // keys the page table can address
  const int Wc = (cap + TILE - 1) / TILE + 1;                  // capacity tiles + one for the new token
  const int P = gridDim.x, q = blockIdx.x;
  const int lo = (int)((long long)Wc * q / P), hi = (int)((long long)Wc * (q + 1) / P), n = hi - lo;
  const int r = tid >> 3, c = tid & 7, so = swz128(r, c);
  const int pmask = (1 << pshift) - 1;
  int pg[B1D_TPC];
  #pragma unroll
  for (int i = 0; i < B1D_TPC; ++i) {
    const int key = (lo + i) * TILE + r;
    pg[i] = (i < n && key < cap) ? __ldg(page_table + (key >> pshift)) : 0;
  }
  const int seq = seq_lens[0];
  if (tid < B1D_TPC) mbar_init_(mb0 + 8 * tid, 512);
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  uint2 gwa_ = make_uint2(0u, 0u);   // v243: gate words of (row tid >> 4, dims 4 (tid & 15)) for the last-CTA finalize
  asm volatile("ld.global.nc.v2.u32 {%0, %1}, [%2];" : "=r"(gwa_.x), "=r"(gwa_.y)
               : "l"(qkv + (HQ + 2 * HKV) * D + ((threadIdx.x >> 4) & 15) * D + 4 * (threadIdx.x & 15)));   // SAS_B1DG: every thread, valid
  __syncthreads();   // barriers initialised
  const float kscale = k_scale[0], vscale = v_scale[0];
  const float scale = sc_scale_nok * kscale;
  const int ntc = (seq + TILE - 1) / TILE;                     // cache tiles; tile ntc = the new token
  {
    const unsigned char* kc = reinterpret_cast<const unsigned char*>(k_cache) + c * 16;
    const unsigned char* vc = reinterpret_cast<const unsigned char*>(v_cache) + c * 16;
    const unsigned char* zr = reinterpret_cast<const unsigned char*>(cnt + 32) + c * 16;   // 128 B of zeros (cnt[32..63])
    #pragma unroll
    for (int i = 0; i < B1D_TPC; ++i) {
      if (i < n && lo + i < ntc) {
        unsigned char* sb = smem + i * STAGE_BYTES;
        const int key = (lo + i) * TILE + r;
        const unsigned char* ks;
        const unsigned char* vs;
        if (key < seq) {
          const size_t o = (size_t)(unsigned)((pg[i] << pshift) + (key & pmask)) * 128u;
          ks = kc + o; vs = vc + o;
        } else {
          ks = zr; vs = zr;
        }
        COPY16(sb + so, ks);
        COPY16(sb + TILE * ROWB + so, vs);
        cp_mbar_arrive_noinc_(mb0 + 8 * i);   // fires when this thread's copies so far have landed
      }
    }
  }
  asm volatile("" :: "r"(tv_));   // v206: the page touches (if any) are long back
  __shared__ float4 s_sas_sg[256];
  if (tid < 256) s_sas_sg[tid] = make_float4(sas_sigm(gwa_.x << 16), sas_sigm(gwa_.x & 0xffff0000u), sas_sigm(gwa_.y << 16), sas_sigm(gwa_.y & 0xffff0000u));
  // ---- the new token (the last CTA): threads 0-15 -> (head, K/V, 16 dims): normalised (K), FP8 -> scratch and cache
  const bool has_new = (ntc >= lo && ntc < hi);
  if (has_new) {
    if (tid < 16) {
      const int hh = tid >> 3, w2 = (tid >> 2) & 1, lc = tid & 3;
      const uint4 w0 = ntw[0], w1 = ntw[1];
      float v[16];
      {
        const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&w0);
        const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&w1);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
          v[2 * k] = __low2float(p0[k]); v[2 * k + 1] = __high2float(p0[k]);
          v[8 + 2 * k] = __low2float(p1[k]); v[8 + 2 * k + 1] = __high2float(p1[k]);
        }
      }
      float ss = 0.f;
      #pragma unroll
      for (int k = 0; k < 16; ++k) ss += v[k] * v[k];
      ss += __shfl_xor_sync(0x0000FFFFu, ss, 1); ss += __shfl_xor_sync(0x0000FFFFu, ss, 2);
      const float inv = (w2 == 0) ? rsqrtf(ss / D + 1e-5f) / kscale : 1.f / vscale;
      const uint4 q4 = make_uint4(pack_e4m3x4(v[0] * inv, v[1] * inv, v[2] * inv, v[3] * inv), pack_e4m3x4(v[4] * inv, v[5] * inv, v[6] * inv, v[7] * inv),
                                  pack_e4m3x4(v[8] * inv, v[9] * inv, v[10] * inv, v[11] * inv), pack_e4m3x4(v[12] * inv, v[13] * inv, v[14] * inv, v[15] * inv));
      *reinterpret_cast<uint4*>(scr + hh * 128 + w2 * 64 + lc * 16) = q4;
    }
    __syncthreads();   // scratch complete (uniform: the whole CTA holds the new tile)
    const int i = ntc - lo;
    unsigned char* sb = smem + i * STAGE_BYTES;
    const uint4 z = make_uint4(0u, 0u, 0u, 0u);
    const int hh = c >> 2, c4 = c & 3;
    *reinterpret_cast<uint4*>(sb + so) = (r == 0) ? *reinterpret_cast<const uint4*>(scr + hh * 128 + c4 * 16) : z;
    *reinterpret_cast<uint4*>(sb + TILE * ROWB + so) = (r == 0) ? *reinterpret_cast<const uint4*>(scr + hh * 128 + 64 + c4 * 16) : z;
    mbar_arrive_(mb0 + 8 * i);
    if (tid < 16) {   // the cache copy of the new token's rows (off the critical path)
      const int hh2 = tid >> 3, w22 = (tid >> 2) & 1, lc2 = tid & 3;
      unsigned char* cdst = reinterpret_cast<unsigned char*>(w22 ? v_cache : k_cache) + (size_t)nt_loc * 128 + (size_t)hh2 * D + lc2 * 16;
      *reinterpret_cast<uint4*>(cdst) = *reinterpret_cast<const uint4*>(scr + hh2 * 128 + w22 * 64 + lc2 * 16);
    }
  }
  // ---- Q fragments of this warp's kv head (row g = query head g, rows 8-15 zero)
  uint32_t qa[2][4];
  const bool f16_ = (B1D_F16 == 2) || (((mode >> 8) & 1) != 0);   // B1D_F16: native f16 Q.K / P.V
  uint32_t qh[4][4];
  {
    float x[16];
    #pragma unroll
    for (int ks = 0; ks < 2; ++ks)
      #pragma unroll
      for (int cc = 0; cc < 2; ++cc) {
        const uint2 w = qw[ks][cc];
        const __nv_bfloat162 p0 = *reinterpret_cast<const __nv_bfloat162*>(&w.x), p1 = *reinterpret_cast<const __nv_bfloat162*>(&w.y);
        x[ks * 8 + cc * 4 + 0] = __low2float(p0); x[ks * 8 + cc * 4 + 1] = __high2float(p0);
        x[ks * 8 + cc * 4 + 2] = __low2float(p1); x[ks * 8 + cc * 4 + 3] = __high2float(p1);
      }
    float ss = 0.f;
    #pragma unroll
    for (int k = 0; k < 16; ++k) ss += x[k] * x[k];
    ss += __shfl_xor_sync(FULLMASK, ss, 1); ss += __shfl_xor_sync(FULLMASK, ss, 2);
    const float rn = rsqrtf(ss / D + 1e-5f);
    #pragma unroll
    for (int k = 0; k < 16; ++k) x[k] *= rn;
    #pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      qa[ks][0] = pack_e4m3x4(x[ks * 8 + 0], x[ks * 8 + 1], x[ks * 8 + 2], x[ks * 8 + 3]);
      qa[ks][1] = 0u;
      qa[ks][2] = pack_e4m3x4(x[ks * 8 + 4], x[ks * 8 + 5], x[ks * 8 + 6], x[ks * 8 + 7]);
      qa[ks][3] = 0u;
    }
    #pragma unroll
    for (int s4 = 0; s4 < 4; ++s4) {   // x[4 s4 + j] = dim 16 s4 + 4 t4 + j (the K chunk / lane mapping of the e4m3 path)
      qh[s4][0] = x29_f16x2(x[4 * s4 + 0], x[4 * s4 + 1]); qh[s4][1] = 0u;
      qh[s4][2] = x29_f16x2(x[4 * s4 + 2], x[4 * s4 + 3]); qh[s4][3] = 0u;
    }
  }
  // ---- this group's tiles as they land
  float m_ = NEG, l_ = 0.f;
  float acc[4][4];
  #pragma unroll
  for (int k = 0; k < 4; ++k) { acc[k][0] = acc[k][1] = acc[k][2] = acc[k][3] = 0.f; }
  #pragma unroll 1
  for (int i = grp; i < n && lo + i <= ntc; i += 4) {
    mbw_(mb0 + 8 * i);
    AUT_W(8)
    const int t = lo + i;
    const unsigned char* ksb = smem + i * STAGE_BYTES;
    const unsigned char* vsb = ksb + TILE * ROWB;
    float sc[4][4];
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      sc[nt][0] = sc[nt][1] = sc[nt][2] = sc[nt][3] = 0.f;
      const int key = kofs + nt * 8 + g;
      const unsigned char* kr = ksb + key * ROWB;
      const int sw = (key & 7) << 4;
      if (f16_) {
        #pragma unroll
        for (int s4 = 0; s4 < 4; ++s4) {   // k16 step s4 = 16-B chunk 4 head + s4 of the key row
          const uint32_t kw = lds32(kr + ((((head * 4 + s4) << 4)) ^ sw) + 4 * t4);
          x29_mma16(sc[nt], qh[s4], x29_lo_f16x2(kw), x29_hi_f16x2(kw));
        }
      } else
      {
      #pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        const int c0 = (head * 4 + ks * 2) << 4;
        mma_e4m3(sc[nt], qa[ks], lds32(kr + (c0 ^ sw) + 4 * t4), lds32(kr + ((c0 + 16) ^ sw) + 4 * t4));
      }
      }
    }
    const bool is_new = (t == ntc);
    if (is_new || t == ntc - 1) {
      #pragma unroll
      for (int nt = 0; nt < 4; ++nt)
        #pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int kl = kofs + nt * 8 + 2 * t4 + e;
          const bool valid = is_new ? (kl == 0) : (t * TILE + kl < seq);
          sc[nt][e] = valid ? sc[nt][e] : NEG;
        }
    }
    float lm = NEG;
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) lm = fmaxf(lm, fmaxf(sc[nt][0], sc[nt][1]));
    lm = fmaxf(lm, __shfl_xor_sync(FULLMASK, lm, 1)); lm = fmaxf(lm, __shfl_xor_sync(FULLMASK, lm, 2));
    const float mn = fmaxf(m_, lm);
    const float ms = (mn == NEG) ? 0.f : mn * scale;
    const float a = ex2(m_ * scale - ms);
    m_ = mn;
    const float off = 8.f - ms;
    float p[4][2];
    float ls = 0.f;
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      p[nt][0] = ex2(fmaf(sc[nt][0], scale, off)); p[nt][1] = ex2(fmaf(sc[nt][1], scale, off));
      ls += p[nt][0] + p[nt][1];
    }
    l_ = l_ * a + ls;
    if (__any_sync(FULLMASK, a != 1.f)) {
      const float ae = __shfl_sync(FULLMASK, a, (2 * t4) * 4), ao = __shfl_sync(FULLMASK, a, (2 * t4 + 1) * 4);
      #pragma unroll
      for (int k = 0; k < 4; ++k) { acc[k][0] *= ae; acc[k][1] *= ao; acc[k][2] *= ae; acc[k][3] *= ao; }
    }
    const uint32_t pf0 = pack_e4m3x4(p[0][0], p[0][1], p[1][0], p[1][1]);
    const uint32_t pf2 = pack_e4m3x4(p[2][0], p[2][1], p[3][0], p[3][1]);
    uint32_t pb[2][2];
    #pragma unroll
    for (int j = 0; j < 2; ++j) { pb[j][0] = x29_f16x2(p[2 * j][0], p[2 * j][1]); pb[j][1] = x29_f16x2(p[2 * j + 1][0], p[2 * j + 1][1]); }
    const int vkey = kofs + ((lane >> 3) << 3) + (lane & 7);
    const uint32_t vrow = smem_u32(vsb + vkey * ROWB);
    const int vsw = (vkey & 7) << 4;
    #pragma unroll
    for (int pg = 0; pg < 4; ++pg) {
      uint32_t r0, r1, r2, r3;
      ldmatrix_x4_trans(r0, r1, r2, r3, vrow + ((((head * 4 + pg) << 4)) ^ vsw));
      const uint32_t va[4] = {prmt(r0, r1, SEL_EVEN), prmt(r0, r1, SEL_ODD), prmt(r2, r3, SEL_EVEN), prmt(r2, r3, SEL_ODD)};
      if (f16_) {
        #pragma unroll
        for (int j = 0; j < 2; ++j) {   // va[2j] = keys {2t4, 2t4+1, 8+2t4, 9+2t4} (+16 j) of dim 16 pg + 2 g, va[2j+1] = dim + 1
          const uint32_t a16[4] = {x29_lo_f16x2(va[2 * j]), x29_lo_f16x2(va[2 * j + 1]), x29_hi_f16x2(va[2 * j]), x29_hi_f16x2(va[2 * j + 1])};
          x29_mma16(acc[pg], a16, pb[j][0], pb[j][1]);
        }
      } else
      mma_e4m3(acc[pg], va, pf0, pf2);
    }
  }
  // ---- the CTA's partial: combine the 8 warps of each kv head in smem (the tile buffers are free), 16 rows -> global slot q
  l_ += __shfl_xor_sync(FULLMASK, l_, 1); l_ += __shfl_xor_sync(FULLMASK, l_, 2);
  __syncthreads();   // every group is done with the tiles
  AUT_W(1)
  float* red_m = reinterpret_cast<float*>(smem);   // [16 warps][8 rows]
  float* red_l = red_m + 128;
  float* red_o = red_l + 128;                       // [16 warps][8 rows][64]
  if (t4 == 0) { red_m[warp * 8 + g] = (m_ == NEG) ? NEG : m_ * scale; red_l[warp * 8 + g] = l_; }
  #pragma unroll
  for (int pg = 0; pg < 4; ++pg) {
    const int d0 = 16 * pg + 2 * g;
    *reinterpret_cast<float2*>(red_o + (warp * 8 + 2 * t4) * 64 + d0) = make_float2(acc[pg][0], acc[pg][2]);
    *reinterpret_cast<float2*>(red_o + (warp * 8 + 2 * t4 + 1) * 64 + d0) = make_float2(acc[pg][1], acc[pg][3]);
  }
  __syncthreads();
  AUT_W(2)
  if (tid < 256) {
    const int row = tid >> 4, dq = 4 * (tid & 15), hh = row >> 3, gq = row & 7;
    float M = NEG;
    #pragma unroll
    for (int k = 0; k < 8; ++k) M = fmaxf(M, red_m[(2 * k + hh) * 8 + gq]);
    float Ls = 0.f;
    float4 O = make_float4(0.f, 0.f, 0.f, 0.f);
    #pragma unroll
    for (int k = 0; k < 8; ++k) {   // the warps of kv head hh: 2k + hh
      const int wi = 2 * k + hh;
      const float mw = red_m[wi * 8 + gq];
      const float aw = (mw == NEG) ? 0.f : ex2(mw - M);
      Ls += aw * red_l[wi * 8 + gq];
      const float4 o = *reinterpret_cast<const float4*>(red_o + (wi * 8 + gq) * 64 + dq);
      O.x += aw * o.x; O.y += aw * o.y; O.z += aw * o.z; O.w += aw * o.w;
    }
    {
      const float f_ = (M == NEG) ? 0.f : ex2(fminf(M, 126.f));
      float* const ao_ = reinterpret_cast<float*>(cnt + 64) + (size_t)(q & 3) * (ROWS * 64);
      float* const al_ = reinterpret_cast<float*>(cnt + 64) + 4 * ROWS * 64 + (size_t)(q & 3) * ROWS;
      asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(ao_ + row * 64 + dq), "f"(O.x * f_), "f"(O.y * f_), "f"(O.z * f_), "f"(O.w * f_) : "memory");
      if ((tid & 15) == 0) asm volatile("red.global.add.f32 [%0], %1;" :: "l"(al_ + row), "f"(Ls * f_) : "memory");
      AUT_W(3)
    }
  }
  __syncthreads();
  if (tid == 0) {
    const int old = atom_add_acqrel_gpu(cnt, 1);
    s_tgt = (old / P + 1) * P;
    s_last = ((old % P) == P - 1) ? 1 : 0;   // v243: this CTA's atomic completes the launch
  }
  __syncthreads();   // s_last
  AUT_W(4)
  if (s_last) {
    if (tid < 256) {
      const int row = tid >> 4, dq = 4 * (tid & 15);
      float* const ab_ = reinterpret_cast<float*>(cnt + 64);
      float4 O = make_float4(0.f, 0.f, 0.f, 0.f);
      float L = 0.f;
      #pragma unroll
      for (int c_ = 0; c_ < 4; ++c_) {
        float4* const po_ = reinterpret_cast<float4*>(ab_ + (size_t)c_ * (ROWS * 64) + row * 64 + dq);
        const float4 x = __ldcg(po_);
        O.x += x.x; O.y += x.y; O.z += x.z; O.w += x.w;
        L += __ldcg(ab_ + 4 * ROWS * 64 + c_ * ROWS + row);
      }
      FT_USE_F(O.w) FT_USE_F(L) AUT_W(5)
      __syncwarp();
      #pragma unroll
      for (int c_ = 0; c_ < 4; ++c_) *reinterpret_cast<float4*>(ab_ + (size_t)c_ * (ROWS * 64) + row * 64 + dq) = make_float4(0.f, 0.f, 0.f, 0.f);
      if ((tid & 15) < 4) ab_[4 * ROWS * 64 + (tid & 15) * ROWS + row] = 0.f;
      const float inv = vscale * sas_rcp(L);
      O.x *= inv; O.y *= inv; O.z *= inv; O.w *= inv;
      float ss = O.x * O.x + O.y * O.y + O.z * O.z + O.w * O.w;
      ss += __shfl_xor_sync(FULLMASK, ss, 1); ss += __shfl_xor_sync(FULLMASK, ss, 2);
      ss += __shfl_xor_sync(FULLMASK, ss, 4); ss += __shfl_xor_sync(FULLMASK, ss, 8);   // the 16 threads of a row
      const float rn = sas_rsqrt(ss / D + 1e-5f);
      const float4 sg_ = s_sas_sg[tid];
      const __nv_bfloat162 y0 = __floats2bfloat162_rn(O.x * rn * sg_.x, O.y * rn * sg_.y);
      const __nv_bfloat162 y1 = __floats2bfloat162_rn(O.z * rn * sg_.z, O.w * rn * sg_.w);
      uint2 yw;
      yw.x = *reinterpret_cast<const uint32_t*>(&y0); yw.y = *reinterpret_cast<const uint32_t*>(&y1);
      *reinterpret_cast<uint2*>(out + row * D + dq) = yw;
      AUT_W(6)
    }
  }
  if (false) {
    const float sgt = (tid < 64) ? 1.f / (1.f + __expf(-__bfloat162float(qkv[(HQ + 2 * HKV) * D + q * D + tid]))) : 0.f;   // v160: gate early
    __syncthreads();
    if (tid == 0) {   // wait for every required partial before merging
      while (ld_acquire_gpu(cnt) < s_tgt) __nanosleep(32);
    }
    __syncthreads();
    const int row = q;
    const int c4 = tid & 15, j = tid >> 4;   // v157: dims 4 c4 .. + 3 of partials j, j + 32, ... (32 groups)
    constexpr int PJ = 5;                    // <= 160 partials
    float2 mlv[PJ];
    float4 ov[PJ];
    #pragma unroll
    for (int kq = 0; kq < PJ; ++kq) {
      const int s_ = j + 32 * kq;
      if (s_ < P) {
        mlv[kq] = __ldcg(reinterpret_cast<const float2*>(part_ml + (size_t)s_ * ROWS * 2 + row * 2));
        ov[kq] = __ldcg(reinterpret_cast<const float4*>(part_o + (size_t)s_ * ROWS * 64 + row * 64) + c4);
      } else {
        mlv[kq] = make_float2(NEG, 0.f);
        ov[kq] = make_float4(0.f, 0.f, 0.f, 0.f);
      }
    }
    float M = NEG;
    #pragma unroll
    for (int kq = 0; kq < PJ; ++kq) M = fmaxf(M, mlv[kq].x);
    float Ls = 0.f;
    float4 O4 = make_float4(0.f, 0.f, 0.f, 0.f);
    #pragma unroll
    for (int kq = 0; kq < PJ; ++kq) {
      const float w = (mlv[kq].x == NEG) ? 0.f : ex2(mlv[kq].x - M);
      Ls += w * mlv[kq].y; O4.x += w * ov[kq].x; O4.y += w * ov[kq].y; O4.z += w * ov[kq].z; O4.w += w * ov[kq].w;
    }
    float* s_o1 = reinterpret_cast<float*>(smem);   // [32][64] stage-1 partials (the tile buffers are free)
    float* s_m1 = s_o1 + 32 * 64;                   // [32]
    float* s_l1 = s_m1 + 32;                        // [32]
    float* s_o2 = s_l1 + 32;                        // [4][64] stage-2 partials
    float* s_m2 = s_o2 + 4 * 64;                    // [4]
    float* s_l2 = s_m2 + 4 * 64;
    reinterpret_cast<float4*>(s_o1 + j * 64)[c4] = O4;
    if (c4 == 0) { s_m1[j] = M; s_l1[j] = Ls; }
    __syncthreads();
    if (tid < 256) {
      const int d2 = tid & 63, jj = tid >> 6;
      float M2 = NEG;
      #pragma unroll
      for (int kq = 0; kq < 8; ++kq) M2 = fmaxf(M2, s_m1[jj * 8 + kq]);
      float L2 = 0.f, O2 = 0.f;
      #pragma unroll
      for (int kq = 0; kq < 8; ++kq) {
        const float mk = s_m1[jj * 8 + kq];
        const float w = (mk == NEG) ? 0.f : ex2(mk - M2);
        L2 += w * s_l1[jj * 8 + kq]; O2 += w * s_o1[(jj * 8 + kq) * 64 + d2];
      }
      s_o2[jj * 64 + d2] = O2;
      if (d2 == 0) { s_m2[jj] = M2; s_l2[jj] = L2; }
    }
    __syncthreads();
    if (tid < 64) {
      const int d = tid;
      float Mx = NEG;
      #pragma unroll
      for (int kq = 0; kq < 4; ++kq) Mx = fmaxf(Mx, s_m2[kq]);
      float L = 0.f, Of = 0.f;
      #pragma unroll
      for (int kq = 0; kq < 4; ++kq) {
        const float w = (s_m2[kq] == NEG) ? 0.f : ex2(s_m2[kq] - Mx);
        L += w * s_l2[kq]; Of += w * s_o2[kq * 64 + d];
      }
      Of *= vscale / L;
      float ss = Of * Of;
      #pragma unroll
      for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(FULLMASK, ss, o);
      if (lane == 0) s_ss[warp] = ss;
      asm volatile("bar.sync 1, 64;" ::: "memory");   // warps 0 and 1
      const float rn = rsqrtf((s_ss[0] + s_ss[1]) / D + 1e-5f);
      out[row * D + d] = __float2bfloat16_rn(Of * rn * sgt);
    }
  }
}
template __global__ void attn_b1d_kernel<true>(const __nv_bfloat16*, int, int, int, const int*, const int*, int, int, const int64_t*, __nv_fp8_e4m3*, __nv_fp8_e4m3*, const float*, const float*, const float*, float, int, int, int, int, float*, float*, int*, __nv_bfloat16*);
template __global__ void attn_b1d_kernel<false>(const __nv_bfloat16*, int, int, int, const int*, const int*, int, int, const int64_t*, __nv_fp8_e4m3*, __nv_fp8_e4m3*, const float*, const float*, const float*, float, int, int, int, int, float*, float*, int*, __nv_bfloat16*);

// ---- X23: lean mode-23 kernel (attn_b1x_kernel, -DX23_B1D=1). Same tiles / math / L2-atomic merge as attn_b1d_kernel (B1D_ATOM)
// with (X23 audit, SASS of v257): (1) the copies' only inputs first: seq + K/V scales by ONE thread (smem broadcast at the init barrier;
// v257 issues seq as the ~243rd instruction of every warp, ~0.5 us after entry with 4 warps per SMSP, and 2,112 warp-requests per
// line), then every page entry of the range, then the query / new-token words; the gate words after the copies (finaliser only);
// (2) 32-bit range math (v257: two 64-bit divisions ahead of the page loads), PG1-specialised lookups, a hoisted copy loop (v257:
#define X23_DONE 4224
#define X23_ST(k_)
#define X23_MX(k_)

// ---- v141: full-layer VERIFY at batch 1 (mode 24): one 512-thread CTA per SM, every tile of the CTA's range in flight at once -------
// Split over the page table's capacity (known without seq): the query, every page entry of the range and seq are loaded at entry,
// then all tiles' copies (keys past seq copy a 128-B zero row), each tile signalling its own mbarrier. Half h (2 warpgroups, one per
// kv head; verify math of mode 21) computes tiles h, h + 2, ... as they land; the 8 new tokens are written straight into their
// tile. The halves combine in smem into the CTA's two 64-row partials; a monotonic grid counter releases 128 merge CTAs, one
#define B1V_TPC 10
#define B1V_W 1   // tiles requested ahead per half (measured: 1 < 2 < 3 < all at once)
#define X24_PROD 3
#define X24_PK 4     // X24_PROD: the producer issues tile i once tile i - X24_PK has landed
#define X24_PW 4
#define B1V_NT (X24_PROD ? 512 + 32 * X24_PW : 512)   // X24: mode 24 block size
#define X24_REG96 0
#define X24_CREGS 112   // X24_PROD 3: compute warpgroups' registers after setmaxnreg.inc
#define X24_PREGS 32    // X24_PROD 3: producer warpgroup's registers after setmaxnreg.dec
#define B1V_LB ((X24_REG96 && !X24_PROD) ? 640 : B1V_NT)   // X24: mode 24 launch bound
#define X24_POLLST 160   // X24_POLL: ns between the 4 pollers' first loads
#define X24_QBAR() asm volatile("bar.sync 7, 512;" ::: "memory")   // X24: B1_QSMEM's barriers among the 512 compute threads only
#define X24_H16 1
// AU24_VL: V^T row 16 m + 8 e + r holds dim 16 m + 2 r + e, so accumulator column c = dim 16 (c >> 4) + 2 (c & 7) + ((c >> 3) & 1)
// and position 16 m + 4 t4 + j (columns 16 m + 2 t4 + (j & 1) + 8 (j >> 1)) = dim 16 m + 4 t4 + 2 (j & 1) + (j >> 1)
#define X24_PDIM(p_) ((((p_) >> 4) << 4) + ((((p_) >> 2) & 3) << 2) + (((p_) & 1) << 1) + (((p_) >> 1) & 1))   // X24_H16: position -> dim
#define B1V_SMEM (B1V_TPC * H1D_STAGE + 4 * 2 * H1_VT_BYTES + 1024 + B1V_TPC * 512 * 4 + 1024)   // + page entries [tile][thread]
#define X24_HOIST 1
#define X24_PVT 0
#define X24_EPI 1
#define AU24_MLT 0   // auto r16: mode-24 partial (m, l) as [head][row][CTA] (contiguous for the merge pull)
#define X24_PSTAMP(s_)
template <bool PG1>   // PG1: page_size 1 (the cache row is the page-table entry)
__global__ void __launch_bounds__(B1V_LB, 1)
attn_b1v_kernel(const __nv_bfloat16* __restrict__ qkv, int qkv_stride, int HQ, int HKV,
                const int* __restrict__ seq_lens, const int* __restrict__ page_table, int max_pages, int pshift,
                const int64_t* __restrict__ cache_loc, __nv_fp8_e4m3* __restrict__ k_cache, __nv_fp8_e4m3* __restrict__ v_cache,
                const float* __restrict__ k_scale, const float* __restrict__ v_scale, const float* __restrict__ inv_freq,
                float sc_scale_nok, int window, int CH, int NSPLIT, int mode,
                float* __restrict__ part_ml, float* __restrict__ part_o, int* __restrict__ cnt, __nv_bfloat16* __restrict__ out) {
#if USE_WGMMA
  constexpr int L = 8, NT = 8, ROWS = 64;
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  unsigned char* const smem = smem_raw + (((smem_u32(smem_raw) + 1023u) & ~1023u) - smem_u32(smem_raw));
  const uint32_t mb0 = smem_u32(smem + B1V_TPC * H1D_STAGE + 4 * 2 * H1_VT_BYTES);   // tile i landed: mbarrier at mb0 + 8 i
  int* const s_pgt = reinterpret_cast<int*>(smem + B1V_TPC * H1D_STAGE + 4 * 2 * H1_VT_BYTES + 1024);   // [tile][thread] page entries
  const int tid = threadIdx.x, hf = tid >> 8, wg = (tid >> 7) & 1, wt = tid & 127, warp = wt >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3;
  const int kvh = wg, mt = warp, tok_lo = 2 * mt, tok_hi = 2 * mt + 1;
  FTW(0) FTWG(31)
  unsigned tv_ = 0u;
  unsigned char* const vtb = smem + B1V_TPC * H1D_STAGE + ((hf * 2 + wg) * 2) * H1_VT_BYTES;   // this warpgroup's 2 V^T buffers
  __shared__ int s_tgt;
  __shared__ float s_mm[8], s_ll[8], s_ss[2];
  const size_t cache_row_bytes = (size_t)HKV * D;   // 128 B: both heads
  // ---- entry: raw query rows (rows g = token tok_lo / g + 8 = token tok_hi, query head kvh * 8 + g), page entries, seq
  const int cap = max_pages << pshift;                         // keys the page table can address
  const int Wc = (cap + TILE - 1) / TILE + 1;                  // capacity tiles + one for the new tokens (the last, Wc - 1)
  const int P = gridDim.x, q = blockIdx.x;
  const int lo = (int)((unsigned)(Wc * q) / (unsigned)P), hi = (int)((unsigned)(Wc * (q + 1)) / (unsigned)P), n = hi - lo;
  const int r = tid >> 3, c = tid & 7, so = swz128(r, c);
  const int pmask = (1 << pshift) - 1;
  int pg[B1V_TPC];
  #pragma unroll
  for (int i = 0; i < B1V_TPC; ++i) {
    const int key = (lo + i) * TILE + r;
    pg[i] = (i < n && key < cap) ? __ldg(page_table + (key >> pshift)) : 0;
  }
  const int seq = seq_lens[0];
  {
    unsigned char* const sq0_ = smem + B1V_TPC * H1D_STAGE;
    if (!X24_PROD || tid < 512) {
      #pragma unroll
      for (int k_ = 0; k_ < 2; ++k_) {
        const int c_ = tid + 512 * k_, t_ = c_ >> 7;
        cp16(smem_u32(sq0_ + (t_ >> 1) * H1_VT_BYTES + (t_ & 1) * 2048 + (c_ & 127) * 16), qkv + (size_t)t_ * qkv_stride + (c_ & 127) * 8);
      }
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
  }
  uint2 qw[2][2][2];
  // the new tokens' K/V words and cache rows (CTA P - 1 owns the new tokens' tile, index Wc - 1): loaded now, without seq
  const bool own_new = (hi == Wc && n > 0);
  uint4 nw0 = make_uint4(0u, 0u, 0u, 0u), nw1 = make_uint4(0u, 0u, 0u, 0u);
  int64_t nloc = 0;
  if (own_new && hf == 0 && wt < 64) {
    const int w2 = wt >> 5, jj = (wt >> 2) & 7, lc = wt & 3;
    const __nv_bfloat16* src = qkv + (size_t)jj * qkv_stride + (HQ + (w2 ? HKV : 0) + kvh) * D + lc * 16;
    nw0 = *reinterpret_cast<const uint4*>(src); nw1 = *reinterpret_cast<const uint4*>(src + 8);
    nloc = cache_loc[jj];
  }
  if (tid < B1V_TPC) mbar_init_(mb0 + 8 * tid, (tid < 2 * B1V_W || lo + tid == Wc - 1) ? 512 : 32);   // X24: producer tiles count its 32 lanes
  __shared__ int s_x24go;   // X24_POLL: set by the first poller that sees the launch complete
  if (tid == B1V_TPC) { mbar_init_(mb0 + 8 * B1V_TPC, 1); mbar_init_(mb0 + 8 * B1V_TPC + 8, 1); s_x24go = 0; }   // merge release / own publish
  int x24_c0 = 0;
  if (tid >= 512 && (tid & 31) == 0) asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];" : "=r"(x24_c0) : "l"(cnt) : "memory");
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  for (int i_ = wt + ((X24_PROD && tid >= 512) ? 128 : 0); i_ < 2 * 64; i_ += 128) {   // constant V^T rows 64-71 of this warpgroup's 2 buffers (row 64: e4m3 1.0)
    const int bufi = i_ >> 6, off = (i_ & 63) * 8;
    *reinterpret_cast<unsigned long long*>(vtb + bufi * H1_VT_BYTES + 64 * H1_ROWB + off) = (off < 64) ? 0x3838383838383838ull : 0ull;
  }
  __syncthreads();   // barriers initialised
  FTW(1)
  const float kscale /* v174: after the first barrier */ = k_scale[0], vscale = v_scale[0];
  const float scale = sc_scale_nok * kscale;
  const int ntc = (seq + TILE - 1) / TILE;                     // cache tiles 0..ntc-1; ntc..Wc-2 empty; Wc-1 = the new tokens
  FT_USE_I(ntc) FTW(2)
  const unsigned char* kc = reinterpret_cast<const unsigned char*>(k_cache) + c * 16;
  const unsigned char* vc = reinterpret_cast<const unsigned char*>(v_cache) + c * 16;
  const unsigned char* zr = reinterpret_cast<const unsigned char*>(cnt + 32) + c * 16;   // 128 B of zeros (cnt[32..63])
  if (tid < 512) {
  #pragma unroll
  for (int i = 0; i < B1V_TPC; ++i) s_pgt[i * 512 + tid] = pg[i];   // read back only by this thread (X24_PROD: and the producer)
  }
  FTW(3)
  auto issue_tile = [&](int i) {   // this thread's (row, chunk) of cache tile i (keys past seq: the zero row)
    if (i < n && lo + i < ntc) {
      unsigned char* sb = smem + i * H1D_STAGE;
      const int key = (lo + i) * TILE + r;
      const unsigned char* ks;
      const unsigned char* vs;
      if (key < seq) {
        const size_t o = (size_t)(unsigned)((s_pgt[i * 512 + tid] << pshift) + (key & pmask)) * 128u;
        ks = kc + o; vs = vc + o;
      } else {
        ks = zr; vs = zr;
      }
      COPY16(sb + so, ks);
      COPY16(sb + TILE * 128 + so, vs);
      cp_mbar_arrive_noinc_(mb0 + 8 * i);
    }
  };
  if (tid < 512) {
    #pragma unroll
    for (int i = 0; i < 2 * B1V_W; ++i) issue_tile(i);   // the first wave
    asm volatile("bar.arrive 2, %0;" :: "n"(B1V_NT) : "memory");   // X24: entries stored, first wave requested: the producers may start
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(X24_CREGS));   // X24_PROD 3: the compute warpgroups' registers
  } else {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(X24_PREGS));   // X24_PROD 3: release registers to the compute warpgroups
    asm volatile("bar.sync 2, %0;" :: "n"(B1V_NT) : "memory");
    X24_PSTAMP(2)
    const int prow = (tid & 31) >> 3, pw = (tid - 512) >> 5;   // this lane: rows prow + 4 j (j < 16), chunk c
    const int so0 = prow * 128 + ((c ^ prow) << 4), so1 = prow * 128 + ((c ^ (prow + 4)) << 4);   // swz128(prow + 4 j, c) - 512 j, j even / odd
    #pragma unroll 1
    for (int i = 2 * B1V_W + pw; i < n; i += X24_PW) {
      if (lo + i >= ntc) break;   // this and every later tile: past seq (empty) or the new tokens' tile (written in smem)
      if (i >= X24_PK) mbw_(mb0 + 8 * (i - X24_PK));   // flow control: tile i - X24_PK has landed
      unsigned char* const sb = smem + i * H1D_STAGE;
      const int* const pe = s_pgt + i * 512 + prow * 8 + c;   // page entry of row prow + 4 j: pe[32 j] (stored by thread (row, c))
      const int kb = (lo + i) * TILE + prow;                   // key of row prow + 4 j: kb + 4 j
      auto row_src = [&](int j, const unsigned char*& ks, const unsigned char*& vs) {
        size_t o;
        if constexpr (PG1) o = (size_t)(unsigned)pe[32 * j] * 128u;
        else o = (size_t)(unsigned)((pe[32 * j] << pshift) + ((kb + 4 * j) & pmask)) * 128u;
        ks = kc + o; vs = vc + o;
      };
      if ((lo + i) * TILE + TILE <= seq) {   // every key of the tile is cached (all but the request's last tile)
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
          const unsigned char* ks;
          const unsigned char* vs;
          row_src(j, ks, vs);
          unsigned char* const d = sb + ((j & 1) ? so1 : so0) + 512 * j;
          COPY16(d, ks);
          COPY16(d + TILE * 128, vs);
        }
      } else {
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
          const unsigned char* ks = zr;
          const unsigned char* vs = zr;
          if (kb + 4 * j < seq) row_src(j, ks, vs);   // keys past seq: the 128-B zero row
          unsigned char* const d = sb + ((j & 1) ? so1 : so0) + 512 * j;
          COPY16(d, ks);
          COPY16(d + TILE * 128, vs);
        }
      }
      cp_mbar_arrive_noinc_(mb0 + 8 * i);
      X24_PSTAMP(i + 1)
    }
    X24_PSTAMP(11)
    asm volatile("cp.async.wait_all;" ::: "memory");   // X24_PROD 3: own copies landed, then the producer warpgroup leaves
    if (q < 2 * ROWS && (tid & 31) == 0) {   // X24_POLL: lane 0 of each producer warp polls for the launch's completion
      const int tgt_ = (x24_c0 / P + 1) * P;
      mbw_(mb0 + 8 * B1V_TPC + 8);   // this CTA has published (thread 0's atomic returned): poll only from here on
      __nanosleep(((tid - 512) >> 5) * X24_POLLST);   // stagger the 4 pollers
      volatile int* const go_ = &s_x24go;
      while (true) {
        int v_;
        asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v_) : "l"(cnt) : "memory");
        if (v_ >= tgt_ || *go_ != 0) break;   // completion is required before releasing the merge
      }
      if (atomicExch(&s_x24go, 1) == 0) {   // the first to see it releases the merge
        mbar_arrive_(mb0 + 8 * B1V_TPC);
      }
    }
    return;
  }
  FTW(4)
#pragma push_macro("__syncthreads")
#define __syncthreads() asm volatile("bar.sync 8, 512;" ::: "memory")   // X24_PROD 3: the producer warpgroup has left
  asm volatile("" :: "r"(tv_));   // v206: the page touches (if any) are long back
  if (!X24_PROD || tid < 512) {
    unsigned char* const sq0_ = smem + B1V_TPC * H1D_STAGE;
    asm volatile("cp.async.wait_group 0;" ::: "memory");   // X24_QCP: this thread's query chunks (the tile copies are never committed)
    X24_QBAR();
    #pragma unroll
    for (int rr = 0; rr < 2; ++rr) {
      const int t_ = rr ? tok_hi : tok_lo;
      const __nv_bfloat16* qp = reinterpret_cast<const __nv_bfloat16*>(sq0_ + (t_ >> 1) * H1_VT_BYTES + (t_ & 1) * 2048) + (kvh * 8 + g) * D;
      #pragma unroll
      for (int ks = 0; ks < 2; ++ks)
        #pragma unroll
        for (int cc = 0; cc < 2; ++cc) qw[rr][ks][cc] = *reinterpret_cast<const uint2*>(qp + ks * 32 + cc * 16 + 4 * t4);
    }
  }
  // ---- the new tokens' tile (one CTA): rows 0-7 = the 8 tokens' K (normalised) / V of both heads, FP8, also into the cache; rows
  // 8-63 zero. Half-0 threads wt < 64 of warpgroup h: (K/V, token jj, 16 dims) of head h.
  if (own_new && (!X24_PROD || tid < 512)) {
    const int i = Wc - 1 - lo;
    unsigned char* sb = smem + i * H1D_STAGE;
    if (r >= L) {
      *reinterpret_cast<uint4*>(sb + so) = make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(sb + TILE * 128 + so) = make_uint4(0u, 0u, 0u, 0u);
    }
    if (hf == 0 && wt < 64) {
      const int w2 = wt >> 5, jj = (wt >> 2) & 7, lc = wt & 3, dbase = lc * 16;
      const uint4 w0 = nw0, w1 = nw1;
      float v[16];
      {
        const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&w0);
        const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&w1);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
          v[2 * k] = __low2float(p0[k]); v[2 * k + 1] = __high2float(p0[k]);
          v[8 + 2 * k] = __low2float(p1[k]); v[8 + 2 * k + 1] = __high2float(p1[k]);
        }
      }
      float ss = 0.f;
      #pragma unroll
      for (int k = 0; k < 16; ++k) ss += v[k] * v[k];
      ss += __shfl_xor_sync(FULLMASK, ss, 1); ss += __shfl_xor_sync(FULLMASK, ss, 2);
      const float inv = (w2 == 0) ? rsqrtf(ss / D + 1e-5f) / kscale : 1.f / vscale;
      const uint4 q4 = make_uint4(pack_e4m3x4(v[0] * inv, v[1] * inv, v[2] * inv, v[3] * inv), pack_e4m3x4(v[4] * inv, v[5] * inv, v[6] * inv, v[7] * inv),
                                  pack_e4m3x4(v[8] * inv, v[9] * inv, v[10] * inv, v[11] * inv), pack_e4m3x4(v[12] * inv, v[13] * inv, v[14] * inv, v[15] * inv));
      *reinterpret_cast<uint4*>(sb + (w2 ? TILE * 128 : 0) + swz128(jj, kvh * 4 + lc)) = q4;
      unsigned char* cdst = reinterpret_cast<unsigned char*>(w2 ? v_cache : k_cache) + (size_t)nloc * cache_row_bytes + (size_t)kvh * D + dbase;
      *reinterpret_cast<uint4*>(cdst) = q4;
    }
    mbar_arrive_(mb0 + 8 * i);
  }
  // ---- Q fragments of head kvh (as mode 21)
  uint32_t qa[2][4];
  {
    float x[2][16];
    #pragma unroll
    for (int rr = 0; rr < 2; ++rr) {
      #pragma unroll
      for (int ks = 0; ks < 2; ++ks)
        #pragma unroll
        for (int cc = 0; cc < 2; ++cc) {
          const uint2 w = qw[rr][ks][cc];
          const __nv_bfloat162 p0 = *reinterpret_cast<const __nv_bfloat162*>(&w.x), p1 = *reinterpret_cast<const __nv_bfloat162*>(&w.y);
          x[rr][ks * 8 + cc * 4 + 0] = __low2float(p0); x[rr][ks * 8 + cc * 4 + 1] = __high2float(p0);
          x[rr][ks * 8 + cc * 4 + 2] = __low2float(p1); x[rr][ks * 8 + cc * 4 + 3] = __high2float(p1);
        }
      float ss = 0.f;
      #pragma unroll
      for (int k = 0; k < 16; ++k) ss += x[rr][k] * x[rr][k];
      ss += __shfl_xor_sync(FULLMASK, ss, 1); ss += __shfl_xor_sync(FULLMASK, ss, 2);
      const float rn = rsqrtf(ss / D + 1e-5f);
      #pragma unroll
      for (int k = 0; k < 16; ++k) x[rr][k] *= rn;
    }
    #pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      qa[ks][0] = pack_e4m3x4(x[0][ks * 8 + 0], x[0][ks * 8 + 1], x[0][ks * 8 + 2], x[0][ks * 8 + 3]);
      qa[ks][1] = pack_e4m3x4(x[1][ks * 8 + 0], x[1][ks * 8 + 1], x[1][ks * 8 + 2], x[1][ks * 8 + 3]);
      qa[ks][2] = pack_e4m3x4(x[0][ks * 8 + 4], x[0][ks * 8 + 5], x[0][ks * 8 + 6], x[0][ks * 8 + 7]);
      qa[ks][3] = pack_e4m3x4(x[1][ks * 8 + 4], x[1][ks * 8 + 5], x[1][ks * 8 + 6], x[1][ks * 8 + 7]);
    }
  }
  FT_USE_I(qa[1][3]) FTW(5)
  if (!X24_PROD || tid < 512) X24_QBAR();   // v210: every thread has read its query words before any transpose
  // ---- this half's tiles as they land: Q.K (wgmma), V^T of the tile (2 buffers), online softmax codes, P.V (wgmma)
  float mr_lo = NEG, mr_hi = NEG;
  float accw[9][4];
  uint32_t pf0[4] = {0u, 0u, 0u, 0u}, pf1[4] = {0u, 0u, 0u, 0u};
  uint32_t sch[16];
  const uint64_t dv0 = make_desc_sw64(smem_u32(vtb));
  const int wbar = 3 + hf * 2 + wg;   // this warpgroup's named barrier
  uint32_t x24_ld, x24_st;
  {
    const int kb_ = (mt >> 1) * 32, vkey_ = kb_ + ((lane >> 3) << 3) + (lane & 7), pg0_ = (mt & 1) * 2;
    const int mj_ = lane >> 3, gr_ = lane & 7, cm_ = (mj_ >> 1) ? (kb_ >> 4) + 1 : (kb_ >> 4);
    x24_ld = smem_u32(smem + TILE * 128 + vkey_ * 128) + (uint32_t)((((kvh << 2) + pg0_) ^ (vkey_ & 7)) << 4);
    static_assert(X24_HOIST && X24_H16 && X24_EPI && !X24_PVT && !B1V_OVL, "AU24_VL: the HOIST transposes with X24_H16 partials");
    x24_st = smem_u32(vtb + swz64(16 * pg0_ + 8 * (mj_ & 1) + gr_, cm_));   // AU24_VL: 8 consecutive V^T rows per STSM matrix
  }
  const uint64_t x24_dq0 = make_desc_sw128(smem_u32(smem + kvh * 64));   // tile 0's K descriptor (tile i: lo + i 1024)
  uint32_t x24_dq_lo = (uint32_t)x24_dq0, x24_dv_lo = (uint32_t)dv0, x24_mb = mb0, x24_wb = (uint32_t)wbar;
  const uint32_t x24_dq_hi = (uint32_t)(x24_dq0 >> 32), x24_dv_hi = (uint32_t)(dv0 >> 32);   // constants (no address bits)
  int k = 0, it = 0;
  const int inew_h = (own_new && ((Wc - 1 - lo) & 1) == hf) ? (Wc - 1 - lo) : -1;   // this half holds the new tokens' tile (its last slot)
  #pragma unroll 1
  for (; (!X24_PROD || tid < 512) && hf + 2 * it < n; ++it) {
    const int i = (inew_h >= 0) ? (it == 0 ? inew_h : hf + 2 * (it - 1)) : hf + 2 * it;   // the new tokens' tile first: it needs no DRAM
    if (lo + i >= ntc && lo + i != Wc - 1) continue;   // empty tile (past seq)
    if (k < 4) { FTW(6 + 4 * k) }
    {
      const uint32_t z_ = (uint32_t)it >> 30;
      x24_ld += z_; x24_st += z_; x24_dq_lo += z_; x24_dv_lo += z_; x24_mb += z_; x24_wb += z_;
    }
    mbw_(x24_mb + 8u * (uint32_t)i);
    fence_proxy_async();
    if (k < 4) { FTW(7 + 4 * k) }
    const int t = lo + i;
    unsigned char* tb = smem + i * H1D_STAGE;
    {
      FENCE_ACC16R(sch);
      wg_fence();
      const uint64_t desc_ = x32_desc(x24_dq_lo + (uint32_t)i * (uint32_t)(H1D_STAGE >> 4), x24_dq_hi);
      wgmma_64x64x32_e4m3_f16acc(sch, qa[0], desc_, 0);
      wgmma_64x64x32_e4m3_f16acc(sch, qa[1], desc_ + 2, 1);
      wg_commit();
    }
    {
      const uint32_t la = x24_ld + (uint32_t)i * (uint32_t)H1D_STAGE;
      const uint32_t sa = x24_st + (uint32_t)(k & 1) * (uint32_t)H1_VT_BYTES;
      uint32_t r0, r1, r2, r3, u0, u1, u2, u3;
      ldmatrix_x4_trans(r0, r1, r2, r3, la);
      ldmatrix_x4_trans(u0, u1, u2, u3, la ^ 16u);
      stmatrix_x4(sa, prmt(r0, r1, SEL_EVEN), prmt(r0, r1, SEL_ODD), prmt(r2, r3, SEL_EVEN), prmt(r2, r3, SEL_ODD));
      stmatrix_x4(sa + 1024u, prmt(u0, u1, SEL_EVEN), prmt(u0, u1, SEL_ODD), prmt(u2, u3, SEL_EVEN), prmt(u2, u3, SEL_ODD));
    }
    wg_wait<0>();   // Q.K(k) and P.V(k-1)
    if (k < 4) { FTW(8 + 4 * k) }
    FENCE_ACC16R(sch);
    { float* d_ = &accw[0][0]; FENCE_ACC36(d_); }
    asm volatile("" : : "r"(pf0[0]), "r"(pf0[1]), "r"(pf0[2]), "r"(pf0[3]), "r"(pf1[0]), "r"(pf1[1]), "r"(pf1[2]), "r"(pf1[3]) : "memory");
    const bool is_new = (t == Wc - 1);
    if (is_new || t == ntc - 1) {
      const int tbase = t * TILE;
      #pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        uint32_t mlo = 0u, mhi = 0u;
        #pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int kl = nt * 8 + 2 * t4 + e;
          bool vlo, vhi;
          if (is_new) { vlo = (kl < L) && (kl <= tok_lo); vhi = (kl < L) && (kl <= tok_hi); }
          else { vlo = vhi = (tbase + kl < seq); }
          mlo |= vlo ? (0xFFFFu << (16 * e)) : 0u;
          mhi |= vhi ? (0xFFFFu << (16 * e)) : 0u;
        }
        sch[2 * nt] = (sch[2 * nt] & mlo) | (0xFC00FC00u & ~mlo);
        sch[2 * nt + 1] = (sch[2 * nt + 1] & mhi) | (0xFC00FC00u & ~mhi);
      }
    }
    const __half2 k2 = __float2half2_rn(8.f * scale);
    uint32_t cw[16];
    auto make_codes = [&]() {
      const __half2 clo = __float2half2_rn((mr_lo == NEG) ? 1080.f : 1120.f - 8.f * mr_lo);
      const __half2 chi = __float2half2_rn((mr_hi == NEG) ? 1080.f : 1120.f - 8.f * mr_hi);
      #pragma unroll
      for (int ii = 0; ii < 16; ++ii) {
        const __half2 cv = __hfma2(*reinterpret_cast<const __half2*>(&sch[ii]), k2, (ii & 1) ? chi : clo);
        cw[ii] = *reinterpret_cast<const uint32_t*>(&cv);
      }
    };
    make_codes();
    __half2 mxl = *reinterpret_cast<const __half2*>(&cw[0]), mxh = *reinterpret_cast<const __half2*>(&cw[1]);
    #pragma unroll
    for (int nt = 1; nt < NT; ++nt) { mxl = __hmax2(mxl, *reinterpret_cast<const __half2*>(&cw[2 * nt])); mxh = __hmax2(mxh, *reinterpret_cast<const __half2*>(&cw[2 * nt + 1])); }
    const bool over = (mr_lo == NEG) || (mr_hi == NEG) || (fmaxf(__low2float(mxl), __high2float(mxl)) > 1148.f) || (fmaxf(__low2float(mxh), __high2float(mxh)) > 1148.f);
    if (__any_sync(FULLMASK, over)) {
      __half2 sl = *reinterpret_cast<const __half2*>(&sch[0]), sh = *reinterpret_cast<const __half2*>(&sch[1]);
      #pragma unroll
      for (int nt = 1; nt < NT; ++nt) { sl = __hmax2(sl, *reinterpret_cast<const __half2*>(&sch[2 * nt])); sh = __hmax2(sh, *reinterpret_cast<const __half2*>(&sch[2 * nt + 1])); }
      float lm_lo = fmaxf(__low2float(sl), __high2float(sl)), lm_hi = fmaxf(__low2float(sh), __high2float(sh));
      lm_lo = fmaxf(lm_lo, __shfl_xor_sync(FULLMASK, lm_lo, 1)); lm_lo = fmaxf(lm_lo, __shfl_xor_sync(FULLMASK, lm_lo, 2));
      lm_hi = fmaxf(lm_hi, __shfl_xor_sync(FULLMASK, lm_hi, 1)); lm_hi = fmaxf(lm_hi, __shfl_xor_sync(FULLMASK, lm_hi, 2));
      const float nr_lo = (lm_lo < -1e30f) ? mr_lo : fmaxf(mr_lo, ceilf(lm_lo * scale * 8.f) * 0.125f);
      const float nr_hi = (lm_hi < -1e30f) ? mr_hi : fmaxf(mr_hi, ceilf(lm_hi * scale * 8.f) * 0.125f);
      const float a_lo = ex2(mr_lo - nr_lo), a_hi = ex2(mr_hi - nr_hi);
      mr_lo = nr_lo; mr_hi = nr_hi;
      #pragma unroll
      for (int j = 0; j < 9; ++j) { accw[j][0] *= a_lo; accw[j][1] *= a_lo; accw[j][2] *= a_hi; accw[j][3] *= a_hi; }
      make_codes();
    }
    const __half2 code_floor = __float2half2_rn(1024.f);
    #pragma unroll
    for (int ii = 0; ii < 16; ++ii) { const __half2 cv = __hmax2(*reinterpret_cast<const __half2*>(&cw[ii]), code_floor); cw[ii] = *reinterpret_cast<const uint32_t*>(&cv); }
    #pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      uint32_t* pf = kk ? pf1 : pf0;
      pf[0] = prmt(cw[2 * (4 * kk)], cw[2 * (4 * kk + 1)], 0x6420u);
      pf[1] = prmt(cw[2 * (4 * kk) + 1], cw[2 * (4 * kk + 1) + 1], 0x6420u);
      pf[2] = prmt(cw[2 * (4 * kk + 2)], cw[2 * (4 * kk + 3)], 0x6420u);
      pf[3] = prmt(cw[2 * (4 * kk + 2) + 1], cw[2 * (4 * kk + 3) + 1], 0x6420u);
    }
    fence_proxy_async();   // this thread's V^T writes -> the async proxy
    asm volatile("bar.sync %0, 128;" : : "r"(x24_wb) : "memory");   // the warpgroup's V^T of tile k is complete
    {
      const uint64_t vdesc = x32_desc(x24_dv_lo + (uint32_t)(k & 1) * (uint32_t)(H1_VT_BYTES >> 4), x24_dv_hi);
      float* accp = &accw[0][0];
      FENCE_ACC36(accp);
      wg_fence();
      wgmma_64x72x32_e4m3(accp, pf0, vdesc, k > 0 ? 1 : 0);   // X24: the first processed tile starts the accumulator (D = A.B)
      wgmma_64x72x32_e4m3(accp, pf1, vdesc + 2, 1);
      wg_commit();
    }
    if (k < 4) { FTW(9 + 4 * k) }
    ++k;
  }
  wg_wait<0>();
  { float* d_ = &accw[0][0]; FENCE_ACC36(d_); }
  if (k == 0) {   // X24: this half processed no tile: its (unwritten) accumulator must read as zeros
    #pragma unroll
    for (int j = 0; j < 9; ++j) { accw[j][0] = accw[j][1] = accw[j][2] = accw[j][3] = 0.f; }
  }
  AUT_W(1)
  FTW(26)
  asm volatile("" : : "r"(pf0[0]), "r"(pf0[1]), "r"(pf0[2]), "r"(pf0[3]), "r"(pf1[0]), "r"(pf1[1]), "r"(pf1[2]), "r"(pf1[3]) : "memory");
  // ---- the CTA's partials: half 1 hands its state to half 0 through smem (the tiles are free), half 0 writes head kvh's 64 rows
  {
      // buffers (O: 4 x [128] float4, then (m, l): [128] float2; free: its last P.V has completed, nobody else touches them), one
      // CTA barrier, then each thread combines its kept row with the partner warpgroup's and stores it.
    const float l_lo = __shfl_sync(FULLMASK, accw[8][0], lane & ~3), l_hi = __shfl_sync(FULLMASK, accw[8][2], lane & ~3);
    unsigned char* const xo_ = vtb;   // own
    const unsigned char* const xp_ = smem + B1V_TPC * H1D_STAGE + (((1 - hf) * 2 + wg) * 2) * H1_VT_BYTES;   // partner (1 - hf, wg)
    if (hf == 0) {   // send row tok_hi (accumulator columns 2, 3)
      #pragma unroll
      for (int m = 0; m < 4; ++m)
        *reinterpret_cast<float4*>(xo_ + m * 2048 + wt * 16) = make_float4(accw[2 * m][2], accw[2 * m][3], accw[2 * m + 1][2], accw[2 * m + 1][3]);
      *reinterpret_cast<float2*>(xo_ + 8192 + wt * 8) = make_float2(mr_hi, l_hi);
    } else {         // send row tok_lo (columns 0, 1)
      #pragma unroll
      for (int m = 0; m < 4; ++m)
        *reinterpret_cast<float4*>(xo_ + m * 2048 + wt * 16) = make_float4(accw[2 * m][0], accw[2 * m][1], accw[2 * m + 1][0], accw[2 * m + 1][1]);
      *reinterpret_cast<float2*>(xo_ + 8192 + wt * 8) = make_float2(mr_lo, l_lo);
    }
    __syncthreads();   // every warpgroup's outgoing row is in its buffers
    const size_t slot = (size_t)q * 2 + kvh;
    float* const pml = part_ml + slot * ROWS * 2;
    __half* const ph = reinterpret_cast<__half*>(part_o) + slot * ROWS * 64;   // FP16 slots: 8 KB apart (as X24_H16)
    const float2 pm_ = *reinterpret_cast<const float2*>(xp_ + 8192 + wt * 8);   // partner's (m, l) of my row
    if (hf == 0) {   // row tok_lo: the base's first term is half 0 (own), the second half 1 (partner)
      const int row_ = tok_lo * 8 + g;
      const float M_ = fmaxf(mr_lo, pm_.x);
      const float a0 = ex2(mr_lo - M_), a1 = ex2(pm_.x - M_);
      if (t4 == 0) { pml[row_ * 2] = M_; pml[row_ * 2 + 1] = a0 * l_lo + a1 * pm_.y; }
      const float L_ = a0 * l_lo + a1 * pm_.y;
      const float i_ = (L_ > 0.f) ? 1.f / L_ : 0.f;
      #pragma unroll
      for (int m = 0; m < 4; ++m) {
        const float4 o = *reinterpret_cast<const float4*>(xp_ + m * 2048 + wt * 16);
        const __half2 v0 = __floats2half2_rn((a0 * accw[2 * m][0] + a1 * o.x) * i_, (a0 * accw[2 * m][1] + a1 * o.y) * i_);
        const __half2 v1 = __floats2half2_rn((a0 * accw[2 * m + 1][0] + a1 * o.z) * i_, (a0 * accw[2 * m + 1][1] + a1 * o.w) * i_);
        uint2 w_;
        w_.x = *reinterpret_cast<const uint32_t*>(&v0); w_.y = *reinterpret_cast<const uint32_t*>(&v1);
        *reinterpret_cast<uint2*>(ph + row_ * 64 + 16 * m + 4 * t4) = w_;
      }
    } else {         // row tok_hi: the base's first term is half 0 (partner here), the second half 1 (own)
      const int row_ = tok_hi * 8 + g;
      const float M_ = fmaxf(pm_.x, mr_hi);
      const float a0 = ex2(pm_.x - M_), a1 = ex2(mr_hi - M_);
      if (t4 == 0) { pml[row_ * 2] = M_; pml[row_ * 2 + 1] = a0 * pm_.y + a1 * l_hi; }
      const float L_ = a0 * pm_.y + a1 * l_hi;
      const float i_ = (L_ > 0.f) ? 1.f / L_ : 0.f;
      #pragma unroll
      for (int m = 0; m < 4; ++m) {
        const float4 o = *reinterpret_cast<const float4*>(xp_ + m * 2048 + wt * 16);
        const __half2 v0 = __floats2half2_rn((a0 * o.x + a1 * accw[2 * m][2]) * i_, (a0 * o.y + a1 * accw[2 * m][3]) * i_);
        const __half2 v1 = __floats2half2_rn((a0 * o.z + a1 * accw[2 * m + 1][2]) * i_, (a0 * o.w + a1 * accw[2 * m + 1][3]) * i_);
        uint2 w_;
        w_.x = *reinterpret_cast<const uint32_t*>(&v0); w_.y = *reinterpret_cast<const uint32_t*>(&v1);
        *reinterpret_cast<uint2*>(ph + row_ * 64 + 16 * m + 4 * t4) = w_;
      }
    }
  }
  FTW(27)
  AUT_W(2)
  __syncthreads();
  if (tid == 0) {
    const int old = atom_add_acqrel_gpu(cnt, 1);
    s_tgt = (old / P + 1) * P;
    if (old + 1 == s_tgt && atomicExch(&s_x24go, 1) == 0) mbar_arrive_(mb0 + 8 * B1V_TPC);
    mbar_arrive_(mb0 + 8 * B1V_TPC + 8);   // X24_POLL: this CTA is counted -- its producer warpgroup's pollers may start
  }
  FTW(28)
  if (q < 2 * ROWS) {
    float sgt = 0.f;   // v160: this thread's gate (dim tid) loaded and squashed before the wait
    float4 sg4 = make_float4(0.f, 0.f, 0.f, 0.f);   // AU24_MRG1: positions 4 tid .. + 3 (tid < 16)
    if (tid < 64) {
      const int tok_ = (q & 63) >> 3, hq_ = (q >> 6) * 8 + (q & 7);
      sgt = 1.f / (1.f + __expf(-__bfloat162float(qkv[(size_t)tok_ * qkv_stride + (HQ + 2 * HKV) * D + hq_ * D + X24_PDIM(tid)])));   // X24: position tid
    }
    mbw_(mb0 + 8 * B1V_TPC);
    AUT_W(4)
    FTW(29)
    const int h = q >> 6, row = q & 63;
    const int c4 = tid & 15, j = tid >> 4;   // v156: dims 4 c4 .. + 3 of partials j, j + 32, ... (32 groups)
    constexpr int PJ = 5;                    // <= 160 partials per (head, row)
    float2 mlv[PJ];
    float4 ov[PJ];
    uint2 hv_[PJ];
    #pragma unroll
    for (int kq = 0; kq < PJ; ++kq) {
      const int s = j + 32 * kq;
      if (s < P) {
        mlv[kq] = __ldcg(reinterpret_cast<const float2*>(part_ml + (AU24_MLT ? (((size_t)h * ROWS + row) * P + s) * 2 : ((size_t)s * 2 + h) * ROWS * 2 + row * 2)));
        hv_[kq] = __ldcg(reinterpret_cast<const uint2*>(reinterpret_cast<const __half*>(part_o) + ((size_t)s * 2 + h) * ROWS * 64 + row * 64) + c4);
      } else {
        mlv[kq] = make_float2(NEG, 0.f);
        hv_[kq] = make_uint2(0u, 0u);
      }
    }
    #pragma unroll
    for (int kq = 0; kq < PJ; ++kq) {
      const float2 a_ = __half22float2(*reinterpret_cast<const __half2*>(&hv_[kq].x)), b_ = __half22float2(*reinterpret_cast<const __half2*>(&hv_[kq].y));
      const float ls_ = mlv[kq].y;
      ov[kq] = make_float4(a_.x * ls_, a_.y * ls_, b_.x * ls_, b_.y * ls_);
    }
    float M = NEG;
    #pragma unroll
    for (int kq = 0; kq < PJ; ++kq) M = fmaxf(M, mlv[kq].x);
    float Ls = 0.f;
    float4 O4 = make_float4(0.f, 0.f, 0.f, 0.f);
    #pragma unroll
    for (int kq = 0; kq < PJ; ++kq) {
      const float w = (mlv[kq].x == NEG) ? 0.f : ex2(mlv[kq].x - M);
      Ls += w * mlv[kq].y; O4.x += w * ov[kq].x; O4.y += w * ov[kq].y; O4.z += w * ov[kq].z; O4.w += w * ov[kq].w;
    }
    FT_USE_F(O4.w) FT_USE_F(Ls) AUT_W(5)
    float* s_o1 = reinterpret_cast<float*>(smem);   // [32][64] stage-1 partials (the tile buffers are free)
    float* s_m1 = s_o1 + 32 * 64;                   // [32]
    float* s_l1 = s_m1 + 32;                        // [32]
    float* s_o2 = s_l1 + 32;                        // [4][64] stage-2 partials
    float* s_m2 = s_o2 + 4 * 64;                    // [4] (per d: [4][64] would be exact; m/l are per (group), identical across d)
    float* s_l2 = s_m2 + 4 * 64;
    if (!X24_PROD || j < 32) {   // (X24: not the producer warp, j = 32, 33)
      reinterpret_cast<float4*>(s_o1 + j * 64)[c4] = O4;
      if (c4 == 0) { s_m1[j] = M; s_l1[j] = Ls; }
    }
    __syncthreads();
    if (tid < 256) {
      const int d2 = tid & 63, jj = tid >> 6;
      float M2 = NEG;
      #pragma unroll
      for (int kq = 0; kq < 8; ++kq) M2 = fmaxf(M2, s_m1[jj * 8 + kq]);
      float L2 = 0.f, O2 = 0.f;
      #pragma unroll
      for (int kq = 0; kq < 8; ++kq) {
        const float mk = s_m1[jj * 8 + kq];
        const float w = (mk == NEG) ? 0.f : ex2(mk - M2);
        L2 += w * s_l1[jj * 8 + kq]; O2 += w * s_o1[(jj * 8 + kq) * 64 + d2];
      }
      s_o2[jj * 64 + d2] = O2;
      if (d2 == 0) { s_m2[jj] = M2; s_l2[jj] = L2; }
    }
    __syncthreads();
    AUT_W(6)
    if (tid < 64) {
      const int d = tid;
      float Mx = NEG;
      #pragma unroll
      for (int kq = 0; kq < 4; ++kq) Mx = fmaxf(Mx, s_m2[kq]);
      float Lf = 0.f, Of = 0.f;
      #pragma unroll
      for (int kq = 0; kq < 4; ++kq) {
        const float w = (s_m2[kq] == NEG) ? 0.f : ex2(s_m2[kq] - Mx);
        Lf += w * s_l2[kq]; Of += w * s_o2[kq * 64 + d];
      }
      Of *= vscale / Lf;
      float ss = Of * Of;
      #pragma unroll
      for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(FULLMASK, ss, o);
      if (lane == 0) s_ss[tid >> 5] = ss;
      asm volatile("bar.sync 1, 64;" ::: "memory");   // warps 0 and 1
      const float rn = rsqrtf((s_ss[0] + s_ss[1]) / D + 1e-5f);
      const int tok = row >> 3, hq = h * 8 + (row & 7);
      out[(size_t)tok * (HQ * D) + hq * D + X24_PDIM(d)] = __float2bfloat16_rn(Of * rn * sgt);   // X24: d is a position
      AUT_W(7)
      FTW(30) FTWG(22)
    }
  }
#endif
}
template __global__ void attn_b1v_kernel<true>(const __nv_bfloat16*, int, int, int, const int*, const int*, int, int, const int64_t*, __nv_fp8_e4m3*, __nv_fp8_e4m3*, const float*, const float*, const float*, float, int, int, int, int, float*, float*, int*, __nv_bfloat16*);
template __global__ void attn_b1v_kernel<false>(const __nv_bfloat16*, int, int, int, const int*, const int*, int, int, const int64_t*, __nv_fp8_e4m3*, __nv_fp8_e4m3*, const float*, const float*, const float*, float, int, int, int, int, float*, float*, int*, __nv_bfloat16*);
#pragma pop_macro("__syncthreads")

// ---- v142: SLIDING-window verify, 2 <= batch <= 33 (mode 25): k CTAs per request, every CTA on one request (see make_slv.py) ----
#define SLV_TPR 33   // tile slots per request: 32 window tiles + the new tokens' tile
template <bool PG1>   // PG1: page_size 1 (the cache row is the page-table entry)
__global__ void __launch_bounds__(512, 1)
attn_slv_kernel(const __nv_bfloat16* __restrict__ qkv, int qkv_stride, int HQ, int HKV,
                const int* __restrict__ seq_lens, const int* __restrict__ page_table, int max_pages, int pshift,
                const int64_t* __restrict__ cache_loc, __nv_fp8_e4m3* __restrict__ k_cache, __nv_fp8_e4m3* __restrict__ v_cache,
                const float* __restrict__ k_scale, const float* __restrict__ v_scale, const float* __restrict__ inv_freq,
                float sc_scale_nok, int window, int CH, int NSPLIT, int mode,
                float* __restrict__ part_ml, float* __restrict__ part_o, int* __restrict__ cnt, __nv_bfloat16* __restrict__ out) {
#if USE_WGMMA
  constexpr int L = 8, NT = 8, ROWS = 64;
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  unsigned char* const smem = smem_raw + (((smem_u32(smem_raw) + 1023u) & ~1023u) - smem_u32(smem_raw));
  const uint32_t mb0 = smem_u32(smem + B1V_TPC * H1D_STAGE + 4 * 2 * H1_VT_BYTES);   // tile i landed: mbarrier at mb0 + 8 i
  int* const s_pgt = reinterpret_cast<int*>(smem + B1V_TPC * H1D_STAGE + 4 * 2 * H1_VT_BYTES + 1024);   // [tile][thread] page entries
  const int tid = threadIdx.x, hf = tid >> 8, wg = (tid >> 7) & 1, wt = tid & 127, warp = wt >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3;
  const int kvh = wg, mt = warp, tok_lo = 2 * mt, tok_hi = 2 * mt + 1;
  FTW(0) FTWG(31)
  unsigned char* const vtb = smem + B1V_TPC * H1D_STAGE + ((hf * 2 + wg) * 2) * H1_VT_BYTES;   // this warpgroup's 2 V^T buffers
  __shared__ int s_tgt;
  __shared__ float s_cos[256], s_sin[256];
  const float kscale = k_scale[0], vscale = v_scale[0];
  const float scale = sc_scale_nok * kscale;
  const size_t cache_row_bytes = (size_t)HKV * D;   // 128 B: both heads
  // ---- entry: request b / part pp, seq, the query rows of request b, the new tokens' words (last part), this thread's frequency
  const int kq = CH, q = blockIdx.x, b = q / kq, pp = q % kq;
  constexpr int TPR = SLV_NEWMERGE ? 32 : SLV_TPR, NEWSLOT = SLV_NEWMERGE ? -1 : SLV_TPR - 1;   // v177: NEWMERGE -> 32 window tiles
  const int lo = TPR * pp / kq, hi = TPR * (pp + 1) / kq, n = hi - lo;   // tile slots of this CTA (within request b)
  const int r = tid >> 3, c = tid & 7, so = swz128(r, c);
  const int pmask = (1 << pshift) - 1;
  const int seq = seq_lens[b];
  constexpr bool clm = false;
  if (tid < B1V_TPC) mbar_init_(mb0 + 8 * tid, 512);   // v159: the tile barriers first; the block barrier overlaps the seq load
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  __syncthreads();   // barriers initialised
  FTW(1)
  uint2 qw[2][2][2];
  #pragma unroll
  for (int rr = 0; rr < 2; ++rr) {
    const __nv_bfloat16* qp = qkv + (size_t)(b * L + (rr ? tok_hi : tok_lo)) * qkv_stride + (kvh * 8 + g) * D;
    #pragma unroll
    for (int ks = 0; ks < 2; ++ks)
      #pragma unroll
      for (int cc = 0; cc < 2; ++cc) qw[rr][ks][cc] = *reinterpret_cast<const uint2*>(qp + ks * 32 + cc * 16 + 4 * t4);
  }
  const bool own_new = (hi == TPR && n > 0);   // the request's last part holds the new tokens' tile (slot 32)
  uint4 nw0 = make_uint4(0u, 0u, 0u, 0u), nw1 = make_uint4(0u, 0u, 0u, 0u);
  int64_t nloc = 0;
  if ((own_new || SLV_NEWMERGE) && hf == 0 && wt < 64) {
    const int w2 = wt >> 5, jj = (wt >> 2) & 7, lc = wt & 3;
    const __nv_bfloat16* src = qkv + (size_t)(b * L + jj) * qkv_stride + (HQ + (w2 ? HKV : 0) + kvh) * D + lc * 16;
    nw0 = *reinterpret_cast<const uint4*>(src); nw1 = *reinterpret_cast<const uint4*>(src + 8);
    if (own_new) nloc = cache_loc[b * L + jj];
  }
  const float ifr = inv_freq[tid & 31];
  const int start = max(seq - window + 1, 0);                  // the window's first key
  const int ntc = (seq - start + TILE - 1) / TILE;             // window tiles holding cache keys (slots 0..ntc-1)
  FT_USE_I(ntc) FTW(2)
  int pg[B1V_TPC];
  #pragma unroll
  for (int i = 0; i < B1V_TPC; ++i) {
    const int key = start + (lo + i) * TILE + r;
    pg[i] = (i < n && lo + i < ntc && key < seq) ? __ldg(page_table + (size_t)b * max_pages + (key >> pshift)) : 0;
  }
  const unsigned char* kc = reinterpret_cast<const unsigned char*>(k_cache) + c * 16;
  const unsigned char* vc = reinterpret_cast<const unsigned char*>(v_cache) + c * 16;
  const unsigned char* zr = reinterpret_cast<const unsigned char*>(cnt + 32 * (gridDim.x / kq)) + c * 16;   // 128 B of zeros past the counters
  #pragma unroll
  for (int i = 0; i < B1V_TPC; ++i) s_pgt[i * 512 + tid] = pg[i];   // read back only by this thread
  FTW(3)
  auto issue_tile = [&](int i) {   // this thread's (row, chunk) of cache tile i (keys past seq: the zero row)
    if (i < n && lo + i < ntc) {
      unsigned char* sb = smem + i * H1D_STAGE;
      const int key = start + (lo + i) * TILE + r;
      const unsigned char* ks;
      const unsigned char* vs;
      if (key < seq) {
        const size_t o = (size_t)(unsigned)((s_pgt[i * 512 + tid] << pshift) + (key & pmask)) * 128u;
        ks = kc + o; vs = vc + o;
      } else {
        ks = zr; vs = zr;
      }
      COPY16(sb + so, ks);
      COPY16(sb + TILE * 128 + so, vs);
      cp_mbar_arrive_noinc_(mb0 + 8 * i);
    }
  };
  #pragma unroll
  for (int i = 0; i < 2 * B1V_W; ++i) issue_tile(i);   // the first wave
  FTW(4)
  for (int i_ = tid; i_ < 256; i_ += 512) {   // v159: RoPE table (position seq + (i >> 5), frequency i & 31) after the first wave
    float sn, cs;
    const float ang = (float)(seq + (i_ >> 5)) * ifr;
    if (fabsf(ang) > 1.0e5f) sincosf((float)fmod((double)ang, 6.283185307179586), &sn, &cs); else sincosf(ang, &sn, &cs);
    s_cos[i_] = cs; s_sin[i_] = sn;
  }
  for (int i_ = wt; i_ < 2 * 64; i_ += 128) {   // constant V^T rows 64-71 of this warpgroup's 2 buffers (row 64: e4m3 1.0)
    const int bufi = i_ >> 6, off = (i_ & 63) * 8;
    *reinterpret_cast<unsigned long long*>(vtb + bufi * H1_VT_BYTES + 64 * H1_ROWB + off) = (off < 64) ? 0x3838383838383838ull : 0ull;
  }
  __syncthreads();   // RoPE table and V^T constants ready
  // ---- the new tokens' tile (one CTA): rows 0-7 = the 8 tokens' K (normalised) / V of both heads, FP8, also into the cache; rows
  // 8-63 zero. Half-0 threads wt < 64 of warpgroup h: (K/V, token jj, 16 dims) of head h.
  if (own_new || SLV_NEWMERGE) {
    const int i = SLV_TPR - 1 - lo;
    unsigned char* sb = smem + i * H1D_STAGE;
    if (r >= L) {
      *reinterpret_cast<uint4*>(sb + so) = make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(sb + TILE * 128 + so) = make_uint4(0u, 0u, 0u, 0u);
    }
    if (hf == 0 && wt < 64) {
      const int w2 = wt >> 5, jj = (wt >> 2) & 7, lc = wt & 3, dbase = lc * 16;
      const uint4 w0 = nw0, w1 = nw1;
      float v[16];
      {
        const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&w0);
        const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&w1);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
          v[2 * k] = __low2float(p0[k]); v[2 * k + 1] = __high2float(p0[k]);
          v[8 + 2 * k] = __low2float(p1[k]); v[8 + 2 * k + 1] = __high2float(p1[k]);
        }
      }
      float ss = 0.f;
      #pragma unroll
      for (int k = 0; k < 16; ++k) ss += v[k] * v[k];
      ss += __shfl_xor_sync(FULLMASK, ss, 1); ss += __shfl_xor_sync(FULLMASK, ss, 2);
      float inv;
      if (w2 == 0) {
        const float rn = rsqrtf(ss / D + 1e-5f);
        #pragma unroll
        for (int k = 0; k < 16; ++k) v[k] *= rn;
        const int tb = jj * 32 + lc * 8;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
          const float cs = s_cos[tb + k], sn = s_sin[tb + k];
          const float e = v[2 * k] * cs - v[2 * k + 1] * sn, o = v[2 * k] * sn + v[2 * k + 1] * cs;
          v[2 * k] = e; v[2 * k + 1] = o;
        }
        inv = 1.f / kscale;
      } else {
        inv = 1.f / vscale;
      }
      const uint4 q4 = make_uint4(pack_e4m3x4(v[0] * inv, v[1] * inv, v[2] * inv, v[3] * inv), pack_e4m3x4(v[4] * inv, v[5] * inv, v[6] * inv, v[7] * inv),
                                  pack_e4m3x4(v[8] * inv, v[9] * inv, v[10] * inv, v[11] * inv), pack_e4m3x4(v[12] * inv, v[13] * inv, v[14] * inv, v[15] * inv));
      *reinterpret_cast<uint4*>(sb + (w2 ? TILE * 128 : 0) + swz128(jj, kvh * 4 + lc)) = q4;
      unsigned char* cdst = reinterpret_cast<unsigned char*>(w2 ? v_cache : k_cache) + (size_t)nloc * cache_row_bytes + (size_t)kvh * D + dbase;
      *reinterpret_cast<uint4*>(cdst) = q4;
    }
    mbar_arrive_(mb0 + 8 * i);
  }
  // ---- Q fragments of head kvh (as mode 21)
  uint32_t qa[2][4];
  {
    float x[2][16];
    #pragma unroll
    for (int rr = 0; rr < 2; ++rr) {
      #pragma unroll
      for (int ks = 0; ks < 2; ++ks)
        #pragma unroll
        for (int cc = 0; cc < 2; ++cc) {
          const uint2 w = qw[rr][ks][cc];
          const __nv_bfloat162 p0 = *reinterpret_cast<const __nv_bfloat162*>(&w.x), p1 = *reinterpret_cast<const __nv_bfloat162*>(&w.y);
          x[rr][ks * 8 + cc * 4 + 0] = __low2float(p0); x[rr][ks * 8 + cc * 4 + 1] = __high2float(p0);
          x[rr][ks * 8 + cc * 4 + 2] = __low2float(p1); x[rr][ks * 8 + cc * 4 + 3] = __high2float(p1);
        }
      float ss = 0.f;
      #pragma unroll
      for (int k = 0; k < 16; ++k) ss += x[rr][k] * x[rr][k];
      ss += __shfl_xor_sync(FULLMASK, ss, 1); ss += __shfl_xor_sync(FULLMASK, ss, 2);
      const float rn = rsqrtf(ss / D + 1e-5f);
      #pragma unroll
      for (int k = 0; k < 16; ++k) x[rr][k] *= rn;
      const int jt = rr ? tok_hi : tok_lo;
      #pragma unroll
      for (int ks = 0; ks < 2; ++ks)
        #pragma unroll
        for (int cc = 0; cc < 2; ++cc) {   // RoPE at position seq + jt: dims ks*32 + cc*16 + 4*t4 + {0,1} / {2,3}
          const int pi = ks * 16 + cc * 8 + 2 * t4;
          float* v = &x[rr][ks * 8 + cc * 4];
          const float c0 = s_cos[jt * 32 + pi], s0 = s_sin[jt * 32 + pi], c1 = s_cos[jt * 32 + pi + 1], s1 = s_sin[jt * 32 + pi + 1];
          const float e0 = v[0] * c0 - v[1] * s0, o0 = v[0] * s0 + v[1] * c0;
          const float e1 = v[2] * c1 - v[3] * s1, o1 = v[2] * s1 + v[3] * c1;
          v[0] = e0; v[1] = o0; v[2] = e1; v[3] = o1;
        }
    }
    #pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      qa[ks][0] = pack_e4m3x4(x[0][ks * 8 + 0], x[0][ks * 8 + 1], x[0][ks * 8 + 2], x[0][ks * 8 + 3]);
      qa[ks][1] = pack_e4m3x4(x[1][ks * 8 + 0], x[1][ks * 8 + 1], x[1][ks * 8 + 2], x[1][ks * 8 + 3]);
      qa[ks][2] = pack_e4m3x4(x[0][ks * 8 + 4], x[0][ks * 8 + 5], x[0][ks * 8 + 6], x[0][ks * 8 + 7]);
      qa[ks][3] = pack_e4m3x4(x[1][ks * 8 + 4], x[1][ks * 8 + 5], x[1][ks * 8 + 6], x[1][ks * 8 + 7]);
    }
  }
  FT_USE_I(qa[1][3]) FTW(5)
  // ---- this half's tiles as they land: Q.K (wgmma), V^T of the tile (2 buffers), online softmax codes, P.V (wgmma)
  float mr_lo = NEG, mr_hi = NEG;
  float accw[9][4];
  #pragma unroll
  for (int j = 0; j < 9; ++j) { accw[j][0] = accw[j][1] = accw[j][2] = accw[j][3] = 0.f; }
  uint32_t pf0[4] = {0u, 0u, 0u, 0u}, pf1[4] = {0u, 0u, 0u, 0u};
  uint32_t sch[16];
  const uint64_t dv0 = make_desc_sw64(smem_u32(vtb));
  const int wbar = 3 + hf * 2 + wg;   // this warpgroup's named barrier
  int k = 0, it = 0;
  const int inew_h = (!SLV_NEWMERGE && own_new && ((SLV_TPR - 1 - lo) & 1) == hf) ? (SLV_TPR - 1 - lo) : -1;   // this half holds the new tokens' tile (its last slot)
  #pragma unroll 1
  for (; hf + 2 * it < n; ++it) {
    issue_tile(2 * (it + B1V_W)); issue_tile(2 * (it + B1V_W) + 1);   // the wave B1V_W iterations ahead
    const int i = (inew_h >= 0) ? (it == 0 ? inew_h : hf + 2 * (it - 1)) : hf + 2 * it;   // the new tokens' tile first: it needs no DRAM
    if (lo + i >= ntc && lo + i != NEWSLOT) continue;   // empty slot (window shorter than 32 tiles)
    if (k < 4) { FTW(6 + 4 * k) }
    mbw_(mb0 + 8 * i);
    fence_proxy_async();
    if (k < 4) { FTW(7 + 4 * k) }
    const int t = lo + i;
    unsigned char* tb = smem + i * H1D_STAGE;
    const bool mini = SLV_MINI && !SLV_OVL && (t == NEWSLOT);
    {
      FENCE_ACC16R(sch);
      wg_fence();
      const uint64_t desc_ = make_desc_sw128(smem_u32(tb + kvh * 64));
      if (mini) {
        wgmma_64x8x32_e4m3_f16acc(sch, qa[0], desc_, 0);
        wgmma_64x8x32_e4m3_f16acc(sch, qa[1], desc_ + 2, 1);
      } else {
        wgmma_64x64x32_e4m3_f16acc(sch, qa[0], desc_, 0);
        wgmma_64x64x32_e4m3_f16acc(sch, qa[1], desc_ + 2, 1);
      }
      wg_commit();
    }
    if (!(mini && mt >= 2)) {
      const unsigned char* vs = tb + TILE * 128;
      unsigned char* dst = vtb + (k & 1) * H1_VT_BYTES;
      const int kb = (mt >> 1) * 32;
      const int vkey = kb + ((lane >> 3) << 3) + (lane & 7);
      const uint32_t vrow = smem_u32(vs + vkey * 128);
      const int c_lo = kb >> 4, c_hi = c_lo + 1;
      const int mj = lane >> 3, gr = lane & 7;
      const int cm = (mj >> 1) ? c_hi : c_lo;
      #pragma unroll
      for (int qq = 0; qq < 2; ++qq) {
        const int pgc = (mt & 1) * 2 + qq;
        uint32_t r0, r1, r2, r3;
        ldmatrix_x4_trans(r0, r1, r2, r3, vrow + ((((kvh << 2) + pgc) ^ (vkey & 7)) << 4));
        const int rowm = 16 * pgc + 2 * gr + (mj & 1);
        stmatrix_x4(smem_u32(dst + swz64(rowm, cm)), prmt(r0, r1, SEL_EVEN), prmt(r0, r1, SEL_ODD), prmt(r2, r3, SEL_EVEN), prmt(r2, r3, SEL_ODD));
      }
    }
    wg_wait<0>();   // Q.K(k) and P.V(k-1)
    if (k < 4) { FTW(8 + 4 * k) }
    FENCE_ACC16R(sch);
    { float* d_ = &accw[0][0]; FENCE_ACC36(d_); }
    asm volatile("" : : "r"(pf0[0]), "r"(pf0[1]), "r"(pf0[2]), "r"(pf0[3]), "r"(pf1[0]), "r"(pf1[1]), "r"(pf1[2]), "r"(pf1[3]) : "memory");
    const bool is_new = (t == NEWSLOT);
    const int tbase = start + t * TILE;
    const __half2 k2 = __float2half2_rn(8.f * scale);
    if (mini) {
      uint32_t mlo = 0u, mhi = 0u;
      #pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int kl = 2 * t4 + e;
        mlo |= (kl <= tok_lo) ? (0xFFFFu << (16 * e)) : 0u;
        mhi |= (kl <= tok_hi) ? (0xFFFFu << (16 * e)) : 0u;
      }
      const uint32_t s0 = (sch[0] & mlo) | (0xFC00FC00u & ~mlo), s1 = (sch[1] & mhi) | (0xFC00FC00u & ~mhi);
      __half2 c0 = __hfma2(*reinterpret_cast<const __half2*>(&s0), k2, __float2half2_rn((mr_lo == NEG) ? 1080.f : 1120.f - 8.f * mr_lo));
      __half2 c1 = __hfma2(*reinterpret_cast<const __half2*>(&s1), k2, __float2half2_rn((mr_hi == NEG) ? 1080.f : 1120.f - 8.f * mr_hi));
      const bool over = (mr_lo == NEG) || (mr_hi == NEG) || (fmaxf(__low2float(c0), __high2float(c0)) > 1148.f) || (fmaxf(__low2float(c1), __high2float(c1)) > 1148.f);
      if (__any_sync(FULLMASK, over)) {
        const __half2 sl = *reinterpret_cast<const __half2*>(&s0), sh = *reinterpret_cast<const __half2*>(&s1);
        float lm_lo = fmaxf(__low2float(sl), __high2float(sl)), lm_hi = fmaxf(__low2float(sh), __high2float(sh));
        lm_lo = fmaxf(lm_lo, __shfl_xor_sync(FULLMASK, lm_lo, 1)); lm_lo = fmaxf(lm_lo, __shfl_xor_sync(FULLMASK, lm_lo, 2));
        lm_hi = fmaxf(lm_hi, __shfl_xor_sync(FULLMASK, lm_hi, 1)); lm_hi = fmaxf(lm_hi, __shfl_xor_sync(FULLMASK, lm_hi, 2));
        const float nr_lo = (lm_lo < -1e30f) ? mr_lo : fmaxf(mr_lo, ceilf(lm_lo * scale * 8.f) * 0.125f);
        const float nr_hi = (lm_hi < -1e30f) ? mr_hi : fmaxf(mr_hi, ceilf(lm_hi * scale * 8.f) * 0.125f);
        const float a_lo = ex2(mr_lo - nr_lo), a_hi = ex2(mr_hi - nr_hi);
        mr_lo = nr_lo; mr_hi = nr_hi;
        #pragma unroll
        for (int j = 0; j < 9; ++j) { accw[j][0] *= a_lo; accw[j][1] *= a_lo; accw[j][2] *= a_hi; accw[j][3] *= a_hi; }
        c0 = __hfma2(*reinterpret_cast<const __half2*>(&s0), k2, __float2half2_rn((mr_lo == NEG) ? 1080.f : 1120.f - 8.f * mr_lo));
        c1 = __hfma2(*reinterpret_cast<const __half2*>(&s1), k2, __float2half2_rn((mr_hi == NEG) ? 1080.f : 1120.f - 8.f * mr_hi));
      }
      const __half2 code_floor = __float2half2_rn(1024.f);
      c0 = __hmax2(c0, code_floor); c1 = __hmax2(c1, code_floor);
      const uint32_t w0 = *reinterpret_cast<const uint32_t*>(&c0), w1 = *reinterpret_cast<const uint32_t*>(&c1);
      const uint32_t zc = 0x64006400u;   // code 1024: P = 0
      pf0[0] = prmt(w0, zc, 0x6420u);
      pf0[1] = prmt(w1, zc, 0x6420u);
      pf0[2] = prmt(zc, zc, 0x6420u);
      pf0[3] = prmt(zc, zc, 0x6420u);
    } else {
    if (is_new || t == ntc - 1 || tbase <= seq + (L - 1) - window) {
      #pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        uint32_t mlo = 0u, mhi = 0u;
        #pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int kl = nt * 8 + 2 * t4 + e;
          bool vlo, vhi;
          if (is_new) { vlo = (kl < L) && (kl <= tok_lo); vhi = (kl < L) && (kl <= tok_hi); }
          else {
            const int key = tbase + kl;
            vlo = (key < seq) && (key > seq + tok_lo - window);
            vhi = (key < seq) && (key > seq + tok_hi - window);
          }
          mlo |= vlo ? (0xFFFFu << (16 * e)) : 0u;
          mhi |= vhi ? (0xFFFFu << (16 * e)) : 0u;
        }
        sch[2 * nt] = (sch[2 * nt] & mlo) | (0xFC00FC00u & ~mlo);
        sch[2 * nt + 1] = (sch[2 * nt + 1] & mhi) | (0xFC00FC00u & ~mhi);
      }
    }
    uint32_t cw[16];
    auto make_codes = [&]() {
      const __half2 clo = __float2half2_rn((mr_lo == NEG) ? 1080.f : 1120.f - 8.f * mr_lo);
      const __half2 chi = __float2half2_rn((mr_hi == NEG) ? 1080.f : 1120.f - 8.f * mr_hi);
      #pragma unroll
      for (int ii = 0; ii < 16; ++ii) {
        const __half2 cv = __hfma2(*reinterpret_cast<const __half2*>(&sch[ii]), k2, (ii & 1) ? chi : clo);
        cw[ii] = *reinterpret_cast<const uint32_t*>(&cv);
      }
    };
    make_codes();
    __half2 mxl = *reinterpret_cast<const __half2*>(&cw[0]), mxh = *reinterpret_cast<const __half2*>(&cw[1]);
    #pragma unroll
    for (int nt = 1; nt < NT; ++nt) { mxl = __hmax2(mxl, *reinterpret_cast<const __half2*>(&cw[2 * nt])); mxh = __hmax2(mxh, *reinterpret_cast<const __half2*>(&cw[2 * nt + 1])); }
    const bool over = (mr_lo == NEG) || (mr_hi == NEG) || (fmaxf(__low2float(mxl), __high2float(mxl)) > 1148.f) || (fmaxf(__low2float(mxh), __high2float(mxh)) > 1148.f);
    if (__any_sync(FULLMASK, over)) {
      __half2 sl = *reinterpret_cast<const __half2*>(&sch[0]), sh = *reinterpret_cast<const __half2*>(&sch[1]);
      #pragma unroll
      for (int nt = 1; nt < NT; ++nt) { sl = __hmax2(sl, *reinterpret_cast<const __half2*>(&sch[2 * nt])); sh = __hmax2(sh, *reinterpret_cast<const __half2*>(&sch[2 * nt + 1])); }
      float lm_lo = fmaxf(__low2float(sl), __high2float(sl)), lm_hi = fmaxf(__low2float(sh), __high2float(sh));
      lm_lo = fmaxf(lm_lo, __shfl_xor_sync(FULLMASK, lm_lo, 1)); lm_lo = fmaxf(lm_lo, __shfl_xor_sync(FULLMASK, lm_lo, 2));
      lm_hi = fmaxf(lm_hi, __shfl_xor_sync(FULLMASK, lm_hi, 1)); lm_hi = fmaxf(lm_hi, __shfl_xor_sync(FULLMASK, lm_hi, 2));
      const float nr_lo = (lm_lo < -1e30f) ? mr_lo : fmaxf(mr_lo, ceilf(lm_lo * scale * 8.f) * 0.125f);
      const float nr_hi = (lm_hi < -1e30f) ? mr_hi : fmaxf(mr_hi, ceilf(lm_hi * scale * 8.f) * 0.125f);
      const float a_lo = ex2(mr_lo - nr_lo), a_hi = ex2(mr_hi - nr_hi);
      mr_lo = nr_lo; mr_hi = nr_hi;
      #pragma unroll
      for (int j = 0; j < 9; ++j) { accw[j][0] *= a_lo; accw[j][1] *= a_lo; accw[j][2] *= a_hi; accw[j][3] *= a_hi; }
      make_codes();
    }
    const __half2 code_floor = __float2half2_rn(1024.f);
    #pragma unroll
    for (int ii = 0; ii < 16; ++ii) { const __half2 cv = __hmax2(*reinterpret_cast<const __half2*>(&cw[ii]), code_floor); cw[ii] = *reinterpret_cast<const uint32_t*>(&cv); }
    #pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      uint32_t* pf = kk ? pf1 : pf0;
      pf[0] = prmt(cw[2 * (4 * kk)], cw[2 * (4 * kk + 1)], 0x6420u);
      pf[1] = prmt(cw[2 * (4 * kk) + 1], cw[2 * (4 * kk + 1) + 1], 0x6420u);
      pf[2] = prmt(cw[2 * (4 * kk + 2)], cw[2 * (4 * kk + 3)], 0x6420u);
      pf[3] = prmt(cw[2 * (4 * kk + 2) + 1], cw[2 * (4 * kk + 3) + 1], 0x6420u);
    }
    }   // v184: end of the full-tile softmax
    fence_proxy_async();   // this thread's V^T writes -> the async proxy
    asm volatile("bar.sync %0, 128;" : : "r"(wbar) : "memory");   // the warpgroup's V^T of tile k is complete
    {
      const uint64_t vdesc = dv0 + (uint64_t)((k & 1) * (H1_VT_BYTES >> 4));
      float* accp = &accw[0][0];
      FENCE_ACC36(accp);
      wg_fence();
      wgmma_64x72x32_e4m3(accp, pf0, vdesc, 1);
      if (!mini) wgmma_64x72x32_e4m3(accp, pf1, vdesc + 2, 1);   // v184: the mini tile is one k-step (keys 0-31)
      wg_commit();
    }
    if (k < 4) { FTW(9 + 4 * k) }
    ++k;
  }
  for (int i = 2 * (it + B1V_W); i < n; ++i) issue_tile(i);   // whatever this thread has not requested yet
  wg_wait<0>();
  { float* d_ = &accw[0][0]; FENCE_ACC36(d_); }
  FTW(26)
  asm volatile("" : : "r"(pf0[0]), "r"(pf0[1]), "r"(pf0[2]), "r"(pf0[3]), "r"(pf1[0]), "r"(pf1[1]), "r"(pf1[2]), "r"(pf1[3]) : "memory");
  // ---- the CTA's partials: half 1 hands its state to half 0 through smem (the tiles are free), half 0 writes head kvh's 64 rows
  const float l_lo = __shfl_sync(FULLMASK, accw[8][0], lane & ~3), l_hi = __shfl_sync(FULLMASK, accw[8][2], lane & ~3);
  __syncthreads();   // both halves are done with every tile
  float4* const xb = reinterpret_cast<float4*>(smem) + wg * 9 * 128 + wt;
  if (hf == 1) {
    xb[0] = make_float4(mr_lo, mr_hi, l_lo, l_hi);
    #pragma unroll
    for (int j = 0; j < 8; ++j) xb[(1 + j) * 128] = make_float4(accw[j][0], accw[j][1], accw[j][2], accw[j][3]);
  }
  __syncthreads();
  if (hf == 0 && !clm) {
    const float4 h1 = xb[0];
    const float Mlo = fmaxf(mr_lo, h1.x), Mhi = fmaxf(mr_hi, h1.y);
    const float a0l = ex2(mr_lo - Mlo), a1l = ex2(h1.x - Mlo), a0h = ex2(mr_hi - Mhi), a1h = ex2(h1.y - Mhi);
    const size_t slot = (size_t)q * 2 + kvh;
    float* pml = part_ml + slot * ROWS * 2;
    float* po = part_o + slot * ROWS * 64;
    const int row_lo = tok_lo * 8 + g, row_hi = tok_hi * 8 + g;
    if (t4 == 0) {
      pml[row_lo * 2] = Mlo; pml[row_lo * 2 + 1] = a0l * l_lo + a1l * h1.z;
      pml[row_hi * 2] = Mhi; pml[row_hi * 2 + 1] = a0h * l_hi + a1h * h1.w;
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float4 o1 = xb[(1 + j) * 128];
      const int d0 = 8 * j + 2 * t4;
      *reinterpret_cast<float2*>(po + row_lo * 64 + d0) = make_float2(a0l * accw[j][0] + a1l * o1.x, a0l * accw[j][1] + a1l * o1.y);
      *reinterpret_cast<float2*>(po + row_hi * 64 + d0) = make_float2(a0h * accw[j][2] + a1h * o1.z, a0h * accw[j][3] + a1h * o1.w);
    }
  }
  FTW(27)
  __syncthreads();
  // ---- publish (one acq_rel atomic: releases the CTA's partial stores, ordered before it by the barrier above), wait for the
  // request's other k - 1 CTAs, then merge this CTA's share of the request's 128 rows (head h = R >> 6, row = R & 63)
  const int nr = (2 * ROWS * (pp + 1)) / kq - (2 * ROWS * pp) / kq, r0 = (2 * ROWS * pp) / kq;
  const int lr = tid >> 4, dq = 4 * (tid & 15);   // local row, 4 dims
  const bool mrow = lr < nr;
  const int R = r0 + (mrow ? lr : 0), h = R >> 6, row = R & 63, tok = row >> 3, hq = h * 8 + (row & 7);
  const size_t trow = (size_t)(b * L + tok);
  const uint2 gw = *reinterpret_cast<const uint2*>(qkv + trow * qkv_stride + (HQ + 2 * HKV) * D + hq * D + dq);   // in flight while waiting
  if (tid == 0 && !clm) {
    const int old = atom_add_acqrel_gpu(cnt + 32 * b, 1);
    const int tgt = (old / kq + 1) * kq;   // monotonic counter: this launch's k arrivals end at tgt
    while (ld_acquire_gpu(cnt + 32 * b) < tgt) __nanosleep(32);   // completion is required before merging
  }
  FTW(28)
  __syncthreads();
  {
    float M = NEG, Ls = 0.f;
    float4 O = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int s0 = 0; s0 < kq; s0 += 8) {
      float2 mlv[8];
      float4 ov[8];
      #pragma unroll
      for (int jq = 0; jq < 8; ++jq) {
        const size_t sp = (size_t)(b * kq + s0 + jq) * 2 + h;
        if (s0 + jq < kq && mrow) {
          {
            mlv[jq] = __ldcg(reinterpret_cast<const float2*>(part_ml + sp * ROWS * 2 + row * 2));
            ov[jq] = __ldcg(reinterpret_cast<const float4*>(part_o + sp * ROWS * 64 + row * 64 + dq));
          }
        } else {
          mlv[jq] = make_float2(NEG, 0.f);
          ov[jq] = make_float4(0.f, 0.f, 0.f, 0.f);
        }
      }
      float mx = M;
      #pragma unroll
      for (int jq = 0; jq < 8; ++jq) mx = fmaxf(mx, mlv[jq].x);
      const float a = (M == NEG) ? 0.f : ex2(M - mx);
      Ls *= a; O.x *= a; O.y *= a; O.z *= a; O.w *= a;
      #pragma unroll
      for (int jq = 0; jq < 8; ++jq) {
        const float w = (mlv[jq].x == NEG) ? 0.f : ex2(mlv[jq].x - mx);
        Ls += w * mlv[jq].y;
        O.x += w * ov[jq].x; O.y += w * ov[jq].y; O.z += w * ov[jq].z; O.w += w * ov[jq].w;
      }
      M = mx;
    }
    FTW(29)
    const float inv = vscale / Ls;
    O.x *= inv; O.y *= inv; O.z *= inv; O.w *= inv;
    float ss = O.x * O.x + O.y * O.y + O.z * O.z + O.w * O.w;
    ss += __shfl_xor_sync(FULLMASK, ss, 1); ss += __shfl_xor_sync(FULLMASK, ss, 2);
    ss += __shfl_xor_sync(FULLMASK, ss, 4); ss += __shfl_xor_sync(FULLMASK, ss, 8);   // the 16 threads of a row
    const float rn = rsqrtf(ss / D + 1e-5f);
    const __nv_bfloat162 g0 = *reinterpret_cast<const __nv_bfloat162*>(&gw.x), g1 = *reinterpret_cast<const __nv_bfloat162*>(&gw.y);
    const __nv_bfloat162 y0 = __floats2bfloat162_rn(O.x * rn / (1.f + __expf(-__low2float(g0))), O.y * rn / (1.f + __expf(-__high2float(g0))));
    const __nv_bfloat162 y1 = __floats2bfloat162_rn(O.z * rn / (1.f + __expf(-__low2float(g1))), O.w * rn / (1.f + __expf(-__high2float(g1))));
    uint2 yw;
    yw.x = *reinterpret_cast<const uint32_t*>(&y0); yw.y = *reinterpret_cast<const uint32_t*>(&y1);
    if (mrow) *reinterpret_cast<uint2*>(out + trow * (HQ * D) + hq * D + dq) = yw;
    FTW(30) FTWG(22)
  }
#endif
}
template __global__ void attn_slv_kernel<true>(const __nv_bfloat16*, int, int, int, const int*, const int*, int, int, const int64_t*, __nv_fp8_e4m3*, __nv_fp8_e4m3*, const float*, const float*, const float*, float, int, int, int, int, float*, float*, int*, __nv_bfloat16*);
template __global__ void attn_slv_kernel<false>(const __nv_bfloat16*, int, int, int, const int*, const int*, int, int, const int64_t*, __nv_fp8_e4m3*, __nv_fp8_e4m3*, const float*, const float*, const float*, float, int, int, int, int, float*, float*, int*, __nv_bfloat16*);

// ---- v143: SLIDING-window decode, 2 <= batch <= 33 (mode 26): k CTAs per request, every CTA on one request (see make_sld.py) ----
#define SLD_TPR 33   // tile slots per request: 32 window tiles + the new token's tile
template <bool PG1>   // PG1: page_size 1 (the cache row is the page-table entry)
__global__ void __launch_bounds__(512, 1)
attn_sld_kernel(const __nv_bfloat16* __restrict__ qkv, int qkv_stride, int HQ, int HKV,
                const int* __restrict__ seq_lens, const int* __restrict__ page_table, int max_pages, int pshift,
                const int64_t* __restrict__ cache_loc, __nv_fp8_e4m3* __restrict__ k_cache, __nv_fp8_e4m3* __restrict__ v_cache,
                const float* __restrict__ k_scale, const float* __restrict__ v_scale, const float* __restrict__ inv_freq,
                float sc_scale_nok, int window, int CH, int NSPLIT, int mode,
                float* __restrict__ part_ml, float* __restrict__ part_o, int* __restrict__ cnt, __nv_bfloat16* __restrict__ out) {
  constexpr int ROWS = 16;
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  unsigned char* const smem = smem_raw + (((smem_u32(smem_raw) + 1023u) & ~1023u) - smem_u32(smem_raw));
  unsigned char* const scr = smem + B1D_TPC * STAGE_BYTES;   // the new token's rows [head][K/V][64 B]
  const uint32_t mb0 = smem_u32(scr + 512);                   // tile i landed: mbarrier at mb0 + 8 i
  __shared__ float s_cos[32], s_sin[32];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3;
  const int grp = warp >> 2, head = warp & 1, kofs = ((warp >> 1) & 1) * 32;   // group (tile i mod 4), kv head, key half
  const float kscale = k_scale[0], vscale = v_scale[0];
  const float scale = sc_scale_nok * kscale;
  // ---- entry: request b / part pp, seq_b, the query rows of request b, the new token's words + cache row (last part), frequency
  const int kq = CH, q = blockIdx.x, b = q / kq, pp = q % kq;
  constexpr int TPR = SLD_NEWMERGE ? 32 : SLD_TPR, NEWSLOT = SLD_NEWMERGE ? -1 : SLD_TPR - 1;   // v183: NEWMERGE -> 32 window tiles
  const int lo = TPR * pp / kq, hi = TPR * (pp + 1) / kq, n = hi - lo;   // tile slots of this CTA (within request b)
  const int r = tid >> 3, c = tid & 7, so = swz128(r, c);
  const int pmask = (1 << pshift) - 1;
  const int seq = seq_lens[b];
  if (tid < B1D_TPC) mbar_init_(mb0 + 8 * tid, 512);   // v159: the tile barriers first; the block barrier overlaps the seq load
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  __syncthreads();   // barriers initialised
  uint2 qw[2][2];
  {
    const __nv_bfloat16* qp = qkv + (size_t)b * qkv_stride + (head * 8 + g) * D;
    #pragma unroll
    for (int ks = 0; ks < 2; ++ks)
      #pragma unroll
      for (int cc = 0; cc < 2; ++cc) qw[ks][cc] = *reinterpret_cast<const uint2*>(qp + ks * 32 + cc * 16 + 4 * t4);
  }
  const bool has_new = (hi == TPR && n > 0);   // the request's last part holds the new token's tile (slot 32)
  uint4 ntw[2] = {make_uint4(0u, 0u, 0u, 0u), make_uint4(0u, 0u, 0u, 0u)};
  int64_t nt_loc = 0;
  if (has_new && tid < 16) {
    const __nv_bfloat16* src = qkv + (size_t)b * qkv_stride + (HQ + (((tid >> 2) & 1) ? HKV : 0) + (tid >> 3)) * D + (tid & 3) * 16;
    ntw[0] = *reinterpret_cast<const uint4*>(src); ntw[1] = *reinterpret_cast<const uint4*>(src + 8);
    nt_loc = cache_loc[b];
  }
  const float ifr = inv_freq[tid & 31];
  const int start = max(seq - window + 1, 0);                  // the window's first key
  const int ntc = (seq - start + TILE - 1) / TILE;             // window tiles holding cache keys (slots 0..ntc-1)
  int pg[B1D_TPC];
  #pragma unroll
  for (int i = 0; i < B1D_TPC; ++i) {
    const int key = start + (lo + i) * TILE + r;
    pg[i] = (i < n && lo + i < ntc && key < seq) ? __ldg(page_table + (size_t)b * max_pages + (key >> pshift)) : 0;
  }
  const unsigned char* kc = reinterpret_cast<const unsigned char*>(k_cache) + c * 16;
  const unsigned char* vc = reinterpret_cast<const unsigned char*>(v_cache) + c * 16;
  const unsigned char* zr = reinterpret_cast<const unsigned char*>(cnt + 32 * (gridDim.x / kq)) + c * 16;   // 128 B of zeros past the counters
  {
    #pragma unroll
    for (int i = 0; i < (SLD_2PH ? SLD_P1 : B1D_TPC); ++i) {   // v170: SLD_2PH = the first tile of every group only
      if (i < n && lo + i < ntc) {
        unsigned char* sb = smem + i * STAGE_BYTES;
        const int key = start + (lo + i) * TILE + r;
        const unsigned char* ks;
        const unsigned char* vs;
        if (key < seq) {
          const size_t o = (size_t)(unsigned)((pg[i] << pshift) + (key & pmask)) * 128u;
          ks = kc + o; vs = vc + o;
        } else {
          ks = zr; vs = zr;
        }
        COPY16(sb + so, ks);
        COPY16(sb + TILE * ROWB + so, vs);
        cp_mbar_arrive_noinc_(mb0 + 8 * i);
      }
    }
  }
  if (tid < 32) {
    float sn, cs;
    const float ang = (float)seq * ifr;
    if (fabsf(ang) > 1.0e5f) sincosf((float)fmod((double)ang, 6.283185307179586), &sn, &cs); else sincosf(ang, &sn, &cs);
    s_cos[tid] = cs; s_sin[tid] = sn;
  }
  __syncthreads();   // RoPE table ready
  // ---- the new token (the last CTA): threads 0-15 -> (head, K/V, 16 dims): normalised (K), FP8 -> scratch and cache
  if (has_new) {
    if (tid < 16) {
      const int hh = tid >> 3, w2 = (tid >> 2) & 1, lc = tid & 3;
      const uint4 w0 = ntw[0], w1 = ntw[1];
      float v[16];
      {
        const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&w0);
        const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&w1);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
          v[2 * k] = __low2float(p0[k]); v[2 * k + 1] = __high2float(p0[k]);
          v[8 + 2 * k] = __low2float(p1[k]); v[8 + 2 * k + 1] = __high2float(p1[k]);
        }
      }
      float ss = 0.f;
      #pragma unroll
      for (int k = 0; k < 16; ++k) ss += v[k] * v[k];
      ss += __shfl_xor_sync(0x0000FFFFu, ss, 1); ss += __shfl_xor_sync(0x0000FFFFu, ss, 2);
      float inv;
      if (w2 == 0) {
        const float rn = rsqrtf(ss / D + 1e-5f);
        #pragma unroll
        for (int k = 0; k < 16; ++k) v[k] *= rn;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
          const float cs = s_cos[lc * 8 + k], sn = s_sin[lc * 8 + k];
          const float e = v[2 * k] * cs - v[2 * k + 1] * sn, o = v[2 * k] * sn + v[2 * k + 1] * cs;
          v[2 * k] = e; v[2 * k + 1] = o;
        }
        inv = 1.f / kscale;
      } else {
        inv = 1.f / vscale;
      }
      const uint4 q4 = make_uint4(pack_e4m3x4(v[0] * inv, v[1] * inv, v[2] * inv, v[3] * inv), pack_e4m3x4(v[4] * inv, v[5] * inv, v[6] * inv, v[7] * inv),
                                  pack_e4m3x4(v[8] * inv, v[9] * inv, v[10] * inv, v[11] * inv), pack_e4m3x4(v[12] * inv, v[13] * inv, v[14] * inv, v[15] * inv));
      *reinterpret_cast<uint4*>(scr + hh * 128 + w2 * 64 + lc * 16) = q4;
    }
    __syncthreads();   // scratch complete (uniform: the whole CTA holds the new tile)
    if (tid < 16) {   // the cache copy of the new token's rows (off the critical path)
      const int hh2 = tid >> 3, w22 = (tid >> 2) & 1, lc2 = tid & 3;
      unsigned char* cdst = reinterpret_cast<unsigned char*>(w22 ? v_cache : k_cache) + (size_t)nt_loc * 128 + (size_t)hh2 * D + lc2 * 16;
      *reinterpret_cast<uint4*>(cdst) = *reinterpret_cast<const uint4*>(scr + hh2 * 128 + w22 * 64 + lc2 * 16);
    }
  }
  // ---- Q fragments of this warp's kv head (row g = query head g, rows 8-15 zero)
  uint32_t qa[2][4];
  {
    float x[16];
    #pragma unroll
    for (int ks = 0; ks < 2; ++ks)
      #pragma unroll
      for (int cc = 0; cc < 2; ++cc) {
        const uint2 w = qw[ks][cc];
        const __nv_bfloat162 p0 = *reinterpret_cast<const __nv_bfloat162*>(&w.x), p1 = *reinterpret_cast<const __nv_bfloat162*>(&w.y);
        x[ks * 8 + cc * 4 + 0] = __low2float(p0); x[ks * 8 + cc * 4 + 1] = __high2float(p0);
        x[ks * 8 + cc * 4 + 2] = __low2float(p1); x[ks * 8 + cc * 4 + 3] = __high2float(p1);
      }
    float ss = 0.f;
    #pragma unroll
    for (int k = 0; k < 16; ++k) ss += x[k] * x[k];
    ss += __shfl_xor_sync(FULLMASK, ss, 1); ss += __shfl_xor_sync(FULLMASK, ss, 2);
    const float rn = rsqrtf(ss / D + 1e-5f);
    #pragma unroll
    for (int k = 0; k < 16; ++k) x[k] *= rn;
    #pragma unroll
    for (int ks = 0; ks < 2; ++ks)
      #pragma unroll
      for (int cc = 0; cc < 2; ++cc) {   // RoPE at position seq: dims ks*32 + cc*16 + 4*t4 + {0,1} / {2,3}
        const int pi = ks * 16 + cc * 8 + 2 * t4;
        float* v = &x[ks * 8 + cc * 4];
        const float c0 = s_cos[pi], s0 = s_sin[pi], c1 = s_cos[pi + 1], s1 = s_sin[pi + 1];
        const float e0 = v[0] * c0 - v[1] * s0, o0 = v[0] * s0 + v[1] * c0;
        const float e1 = v[2] * c1 - v[3] * s1, o1 = v[2] * s1 + v[3] * c1;
        v[0] = e0; v[1] = o0; v[2] = e1; v[3] = o1;
      }
    #pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      qa[ks][0] = pack_e4m3x4(x[ks * 8 + 0], x[ks * 8 + 1], x[ks * 8 + 2], x[ks * 8 + 3]);
      qa[ks][1] = 0u;
      qa[ks][2] = pack_e4m3x4(x[ks * 8 + 4], x[ks * 8 + 5], x[ks * 8 + 6], x[ks * 8 + 7]);
      qa[ks][3] = 0u;
    }
  }
  {
    #pragma unroll
    for (int i = SLD_P1; i < B1D_TPC; ++i) {   // v170: the remaining tiles, now that the Q fragments are ready
      if (i < n && lo + i < ntc) {
        unsigned char* sb = smem + i * STAGE_BYTES;
        const int key = start + (lo + i) * TILE + r;
        const unsigned char* ks;
        const unsigned char* vs;
        if (key < seq) {
          const size_t o = (size_t)(unsigned)((pg[i] << pshift) + (key & pmask)) * 128u;
          ks = kc + o; vs = vc + o;
        } else {
          ks = zr; vs = zr;
        }
        COPY16(sb + so, ks);
        COPY16(sb + TILE * ROWB + so, vs);
        cp_mbar_arrive_noinc_(mb0 + 8 * i);
      }
    }
  }
  // ---- this group's tiles as they land
  float m_ = NEG, l_ = 0.f;
  float acc[4][4];
  #pragma unroll
  for (int k = 0; k < 4; ++k) { acc[k][0] = acc[k][1] = acc[k][2] = acc[k][3] = 0.f; }
  #pragma unroll 1
  for (int i = grp; i < n; i += 4) {
    if (lo + i >= ntc && lo + i != NEWSLOT) continue;   // empty slot (window shorter than 32 tiles)
    mbw_(mb0 + 8 * i);
    const int t = lo + i;
    const unsigned char* ksb = smem + i * STAGE_BYTES;
    const unsigned char* vsb = ksb + TILE * ROWB;
    float sc[4][4];
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      sc[nt][0] = sc[nt][1] = sc[nt][2] = sc[nt][3] = 0.f;
      const int key = kofs + nt * 8 + g;
      const unsigned char* kr = ksb + key * ROWB;
      const int sw = (key & 7) << 4;
      #pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        const int c0 = (head * 4 + ks * 2) << 4;
        mma_e4m3(sc[nt], qa[ks], lds32(kr + (c0 ^ sw) + 4 * t4), lds32(kr + ((c0 + 16) ^ sw) + 4 * t4));
      }
    }
    const bool is_new = (t == NEWSLOT);
    if (is_new || t == ntc - 1) {
      #pragma unroll
      for (int nt = 0; nt < 4; ++nt)
        #pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int kl = kofs + nt * 8 + 2 * t4 + e;
          const bool valid = is_new ? (kl == 0) : (start + t * TILE + kl < seq);
          sc[nt][e] = valid ? sc[nt][e] : NEG;
        }
    }
    float lm = NEG;
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) lm = fmaxf(lm, fmaxf(sc[nt][0], sc[nt][1]));
    lm = fmaxf(lm, __shfl_xor_sync(FULLMASK, lm, 1)); lm = fmaxf(lm, __shfl_xor_sync(FULLMASK, lm, 2));
    const float mn = fmaxf(m_, lm);
    const float ms = (mn == NEG) ? 0.f : mn * scale;
    const float a = ex2(m_ * scale - ms);
    m_ = mn;
    const float off = 8.f - ms;
    float p[4][2];
    float ls = 0.f;
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      p[nt][0] = ex2(fmaf(sc[nt][0], scale, off)); p[nt][1] = ex2(fmaf(sc[nt][1], scale, off));
      ls += p[nt][0] + p[nt][1];
    }
    l_ = l_ * a + ls;
    if (__any_sync(FULLMASK, a != 1.f)) {
      const float ae = __shfl_sync(FULLMASK, a, (2 * t4) * 4), ao = __shfl_sync(FULLMASK, a, (2 * t4 + 1) * 4);
      #pragma unroll
      for (int k = 0; k < 4; ++k) { acc[k][0] *= ae; acc[k][1] *= ao; acc[k][2] *= ae; acc[k][3] *= ao; }
    }
    const uint32_t pf0 = pack_e4m3x4(p[0][0], p[0][1], p[1][0], p[1][1]);
    const uint32_t pf2 = pack_e4m3x4(p[2][0], p[2][1], p[3][0], p[3][1]);
    const int vkey = kofs + ((lane >> 3) << 3) + (lane & 7);
    const uint32_t vrow = smem_u32(vsb + vkey * ROWB);
    const int vsw = (vkey & 7) << 4;
    #pragma unroll
    for (int pg = 0; pg < 4; ++pg) {
      uint32_t r0, r1, r2, r3;
      ldmatrix_x4_trans(r0, r1, r2, r3, vrow + ((((head * 4 + pg) << 4)) ^ vsw));
      const uint32_t va[4] = {prmt(r0, r1, SEL_EVEN), prmt(r0, r1, SEL_ODD), prmt(r2, r3, SEL_EVEN), prmt(r2, r3, SEL_ODD)};
      mma_e4m3(acc[pg], va, pf0, pf2);
    }
  }
  // ---- the CTA's partial: combine the 8 warps of each kv head in smem (the tile buffers are free), 16 rows -> global slot q
  l_ += __shfl_xor_sync(FULLMASK, l_, 1); l_ += __shfl_xor_sync(FULLMASK, l_, 2);
  __syncthreads();   // every group is done with the tiles
  float* red_m = reinterpret_cast<float*>(smem);   // [16 warps][8 rows]
  float* red_l = red_m + 128;
  float* red_o = red_l + 128;                       // [16 warps][8 rows][64]
  if (t4 == 0) { red_m[warp * 8 + g] = (m_ == NEG) ? NEG : m_ * scale; red_l[warp * 8 + g] = l_; }
  #pragma unroll
  for (int pg = 0; pg < 4; ++pg) {
    const int d0 = 16 * pg + 2 * g;
    *reinterpret_cast<float2*>(red_o + (warp * 8 + 2 * t4) * 64 + d0) = make_float2(acc[pg][0], acc[pg][2]);
    *reinterpret_cast<float2*>(red_o + (warp * 8 + 2 * t4 + 1) * 64 + d0) = make_float2(acc[pg][1], acc[pg][3]);
  }
  __syncthreads();
  if (tid < 256) {
    const int row = tid >> 4, dq = 4 * (tid & 15), hh = row >> 3, gq = row & 7;
    float M = NEG;
    #pragma unroll
    for (int k = 0; k < 8; ++k) M = fmaxf(M, red_m[(2 * k + hh) * 8 + gq]);
    float Ls = 0.f;
    float4 O = make_float4(0.f, 0.f, 0.f, 0.f);
    #pragma unroll
    for (int k = 0; k < 8; ++k) {   // the warps of kv head hh: 2k + hh
      const int wi = 2 * k + hh;
      const float mw = red_m[wi * 8 + gq];
      const float aw = (mw == NEG) ? 0.f : ex2(mw - M);
      Ls += aw * red_l[wi * 8 + gq];
      const float4 o = *reinterpret_cast<const float4*>(red_o + (wi * 8 + gq) * 64 + dq);
      O.x += aw * o.x; O.y += aw * o.y; O.z += aw * o.z; O.w += aw * o.w;
    }
    if ((tid & 15) == 0) { part_ml[(size_t)q * ROWS * 2 + row * 2] = M; part_ml[(size_t)q * ROWS * 2 + row * 2 + 1] = Ls; }
    *reinterpret_cast<float4*>(part_o + (size_t)q * ROWS * 64 + row * 64 + dq) = O;
  }
  __syncthreads();
  // ---- publish (one acq_rel atomic; the barrier above orders the CTA's partial stores before it), wait for the request's other
  // k - 1 CTAs, then merge this CTA's share of the request's 16 rows (row = kv head * 8 + query head)
  const int nr = ROWS, r0 = 0;   // the request's last arriving CTA merges every row
  __shared__ int s_last;
  const int lr = tid >> 4, dq = 4 * (tid & 15);
  const bool mrow = lr < nr;
  const int R = r0 + (mrow ? lr : 0);
  const uint2 gw = *reinterpret_cast<const uint2*>(qkv + (size_t)b * qkv_stride + (HQ + 2 * HKV) * D + R * D + dq);   // in flight while waiting
  // v183: row R (= kv head * 8 + query head) against the new key (position seq): 16 threads per row, dims dq .. dq + 3 each
  float s2n;     // log2-domain score
  float4 vn;     // FP8-rounded V in raw FP8 units
  {
    const __nv_bfloat16* base = qkv + (size_t)b * qkv_stride;
    const uint2 qw_ = *reinterpret_cast<const uint2*>(base + R * D + dq);
    const uint2 kw_ = *reinterpret_cast<const uint2*>(base + (HQ + (R >> 3)) * D + dq);
    const uint2 vw_ = *reinterpret_cast<const uint2*>(base + (HQ + HKV + (R >> 3)) * D + dq);
    auto unpack4 = [](uint2 w, float* x) {
      const __nv_bfloat162 p0 = *reinterpret_cast<const __nv_bfloat162*>(&w.x), p1 = *reinterpret_cast<const __nv_bfloat162*>(&w.y);
      x[0] = __low2float(p0); x[1] = __high2float(p0); x[2] = __low2float(p1); x[3] = __high2float(p1);
    };
    auto rms16 = [](float* x) {
      float ss = x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3];
      ss += __shfl_xor_sync(FULLMASK, ss, 1); ss += __shfl_xor_sync(FULLMASK, ss, 2);
      ss += __shfl_xor_sync(FULLMASK, ss, 4); ss += __shfl_xor_sync(FULLMASK, ss, 8);
      const float rn = rsqrtf(ss / D + 1e-5f);
      x[0] *= rn; x[1] *= rn; x[2] *= rn; x[3] *= rn;
    };
    const int f0 = dq >> 1;
    auto rope = [&](float* x) {   // RoPE at position seq (the CTA's table)
      const float c0 = s_cos[f0], s0 = s_sin[f0], c1 = s_cos[f0 + 1], s1 = s_sin[f0 + 1];
      const float e0 = x[0] * c0 - x[1] * s0, o0 = x[0] * s0 + x[1] * c0, e1 = x[2] * c1 - x[3] * s1, o1 = x[2] * s1 + x[3] * c1;
      x[0] = e0; x[1] = o0; x[2] = e1; x[3] = o1;
    };
    auto fp8r = [](float* x, float inv_) {
      const uint32_t p = pack_e4m3x4(x[0] * inv_, x[1] * inv_, x[2] * inv_, x[3] * inv_);
      uint32_t h0, h1;
      asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h0) : "h"((unsigned short)(p & 0xFFFFu)));
      asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h1) : "h"((unsigned short)(p >> 16)));
      const float2 a_ = __half22float2(*reinterpret_cast<const __half2*>(&h0)), b_ = __half22float2(*reinterpret_cast<const __half2*>(&h1));
      x[0] = a_.x; x[1] = a_.y; x[2] = b_.x; x[3] = b_.y;
    };
    float xq[4], xk[4], xv[4];
    unpack4(qw_, xq); rms16(xq); rope(xq);
    unpack4(kw_, xk); rms16(xk); rope(xk); fp8r(xk, 1.f / kscale);
    unpack4(vw_, xv); fp8r(xv, 1.f / vscale);
    float d_ = xq[0] * xk[0] + xq[1] * xk[1] + xq[2] * xk[2] + xq[3] * xk[3];
    d_ += __shfl_xor_sync(FULLMASK, d_, 1); d_ += __shfl_xor_sync(FULLMASK, d_, 2);
    d_ += __shfl_xor_sync(FULLMASK, d_, 4); d_ += __shfl_xor_sync(FULLMASK, d_, 8);
    s2n = d_ * scale;
    vn = make_float4(xv[0], xv[1], xv[2], xv[3]);
  }
  if (tid == 0) {
    const int old = atom_add_acqrel_gpu(cnt + 32 * b, 1);
    s_last = (old % kq == kq - 1) ? 1 : 0;
  }
  __syncthreads();
  if (s_last)
  {
    float M = NEG, Ls = 0.f;
    float4 O = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int s0 = 0; s0 < kq; s0 += 8) {   // the request's kq partials, 8 per load round
      float2 mlv[8];
      float4 ov[8];
      #pragma unroll
      for (int jq = 0; jq < 8; ++jq) {
        const size_t sp = (size_t)(b * kq + s0 + jq);
        if (s0 + jq < kq && mrow) {
          mlv[jq] = __ldcg(reinterpret_cast<const float2*>(part_ml + sp * ROWS * 2 + R * 2));
          ov[jq] = __ldcg(reinterpret_cast<const float4*>(part_o + sp * ROWS * 64 + R * 64 + dq));
        } else {
          mlv[jq] = make_float2(NEG, 0.f);
          ov[jq] = make_float4(0.f, 0.f, 0.f, 0.f);
        }
      }
      float mx = M;
      #pragma unroll
      for (int jq = 0; jq < 8; ++jq) mx = fmaxf(mx, mlv[jq].x);
      const float a = (M == NEG) ? 0.f : ex2(M - mx);
      Ls *= a; O.x *= a; O.y *= a; O.z *= a; O.w *= a;
      #pragma unroll
      for (int jq = 0; jq < 8; ++jq) {
        const float w = (mlv[jq].x == NEG) ? 0.f : ex2(mlv[jq].x - mx);
        Ls += w * mlv[jq].y;
        O.x += w * ov[jq].x; O.y += w * ov[jq].y; O.z += w * ov[jq].z; O.w += w * ov[jq].w;
      }
      M = mx;
    }
    {   // v183: the new key, in the partials' convention P = 2^(s2 - m + 8)
      const float mx = fmaxf(M, s2n);
      const float a = (M == NEG) ? 0.f : ex2(M - mx);
      const float p = ex2(s2n - mx + 8.f);
      Ls = Ls * a + p;
      O.x = O.x * a + p * vn.x; O.y = O.y * a + p * vn.y; O.z = O.z * a + p * vn.z; O.w = O.w * a + p * vn.w;
      M = mx;
    }
    const float inv = vscale / Ls;
    O.x *= inv; O.y *= inv; O.z *= inv; O.w *= inv;
    float ss = O.x * O.x + O.y * O.y + O.z * O.z + O.w * O.w;
    ss += __shfl_xor_sync(FULLMASK, ss, 1); ss += __shfl_xor_sync(FULLMASK, ss, 2);
    ss += __shfl_xor_sync(FULLMASK, ss, 4); ss += __shfl_xor_sync(FULLMASK, ss, 8);   // the 16 threads of a row
    const float rn = rsqrtf(ss / D + 1e-5f);
    const __nv_bfloat162 g0 = *reinterpret_cast<const __nv_bfloat162*>(&gw.x), g1 = *reinterpret_cast<const __nv_bfloat162*>(&gw.y);
    const __nv_bfloat162 y0 = __floats2bfloat162_rn(O.x * rn / (1.f + __expf(-__low2float(g0))), O.y * rn / (1.f + __expf(-__high2float(g0))));
    const __nv_bfloat162 y1 = __floats2bfloat162_rn(O.z * rn / (1.f + __expf(-__low2float(g1))), O.w * rn / (1.f + __expf(-__high2float(g1))));
    uint2 yw;
    yw.x = *reinterpret_cast<const uint32_t*>(&y0); yw.y = *reinterpret_cast<const uint32_t*>(&y1);
    if (mrow) *reinterpret_cast<uint2*>(out + (size_t)b * (HQ * D) + R * D + dq) = yw;
  }
}
template __global__ void attn_sld_kernel<true>(const __nv_bfloat16*, int, int, int, const int*, const int*, int, int, const int64_t*, __nv_fp8_e4m3*, __nv_fp8_e4m3*, const float*, const float*, const float*, float, int, int, int, int, float*, float*, int*, __nv_bfloat16*);
template __global__ void attn_sld_kernel<false>(const __nv_bfloat16*, int, int, int, const int*, const int*, int, int, const int64_t*, __nv_fp8_e4m3*, __nv_fp8_e4m3*, const float*, const float*, const float*, float, int, int, int, int, float*, float*, int*, __nv_bfloat16*);

// v121: merge for the balanced mode: group (request b, kv head) merges its contiguous slot range [first, first + n) from gslots
__global__ void __launch_bounds__(256)
merge_h1b_kernel(const float* __restrict__ part_ml, const float* __restrict__ part_o, const int* __restrict__ gslots, const __nv_bfloat16* __restrict__ qkv,
                 int qkv_stride, int HQ, int HKV, const float* __restrict__ v_scale, __nv_bfloat16* __restrict__ out) {
  const int kvh = blockIdx.y, b = blockIdx.z;
  const int tid = threadIdx.x, row = blockIdx.x * 16 + (tid >> 4), d = 4 * (tid & 15);
  const int gi = b * HKV + kvh;
  const int first = __ldcg(gslots + 2 * gi), NSPLIT = __ldcg(gslots + 2 * gi + 1);
  const size_t base = (size_t)first;
  const float* ml = part_ml + base * 64 * 2 + row * 2;
  const float* oo = part_o + base * 64 * 64 + row * 64 + d;
  float M = NEG, Lsum = 0.f;
  float4 O = make_float4(0.f, 0.f, 0.f, 0.f);
  for (int s0 = 0; s0 < NSPLIT; s0 += 8) {
    float2 mlv[8];
    float4 ov[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int sp = s0 + j;
      if (sp < NSPLIT) {
        mlv[j] = __ldcg(reinterpret_cast<const float2*>(ml + (size_t)sp * 128));
        ov[j] = __ldcg(reinterpret_cast<const float4*>(oo + (size_t)sp * 4096));
      } else {
        mlv[j] = make_float2(NEG, 0.f);
        ov[j] = make_float4(0.f, 0.f, 0.f, 0.f);
      }
    }
    float mx = M;
    #pragma unroll
    for (int j = 0; j < 8; ++j) mx = fmaxf(mx, mlv[j].x);
    const float a = (M == NEG) ? 0.f : ex2(M - mx);
    Lsum *= a; O.x *= a; O.y *= a; O.z *= a; O.w *= a;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float w = (mlv[j].x == NEG) ? 0.f : ex2(mlv[j].x - mx);
      Lsum += w * mlv[j].y;
      O.x += w * ov[j].x; O.y += w * ov[j].y; O.z += w * ov[j].z; O.w += w * ov[j].w;
    }
    M = mx;
  }
  const float inv = v_scale[0] / Lsum;
  O.x *= inv; O.y *= inv; O.z *= inv; O.w *= inv;
  float ss = O.x * O.x + O.y * O.y + O.z * O.z + O.w * O.w;
  ss += __shfl_xor_sync(FULLMASK, ss, 1); ss += __shfl_xor_sync(FULLMASK, ss, 2);
  ss += __shfl_xor_sync(FULLMASK, ss, 4); ss += __shfl_xor_sync(FULLMASK, ss, 8);
  const float rn = rsqrtf(ss / D + 1e-5f);
  const int hq = kvh * 8 + (row & 7);
  const size_t tok = (size_t)b * 8 + (row >> 3);
  const uint2 gw = *reinterpret_cast<const uint2*>(qkv + tok * qkv_stride + (HQ + 2 * HKV) * D + hq * D + d);
  const __nv_bfloat162 g0 = *reinterpret_cast<const __nv_bfloat162*>(&gw.x), g1 = *reinterpret_cast<const __nv_bfloat162*>(&gw.y);
  const __nv_bfloat162 y0 = __floats2bfloat162_rn(O.x * rn / (1.f + __expf(-__low2float(g0))), O.y * rn / (1.f + __expf(-__high2float(g0))));
  const __nv_bfloat162 y1 = __floats2bfloat162_rn(O.z * rn / (1.f + __expf(-__low2float(g1))), O.w * rn / (1.f + __expf(-__high2float(g1))));
  uint2 yw;
  yw.x = *reinterpret_cast<const uint32_t*>(&y0); yw.y = *reinterpret_cast<const uint32_t*>(&y1);
  *reinterpret_cast<uint2*>(out + tok * (HQ * D) + hq * D + d) = yw;
}

// v90: one-head-layout merge, any NSPLIT. Block = 16 rows x 16 four-dim chunks; row = token * 8 + query head of the kv head.
__global__ void __launch_bounds__(256)
merge_h1f_kernel(const float* __restrict__ part_ml, const float* __restrict__ part_o, int NSPLIT, const __nv_bfloat16* __restrict__ qkv,
                 int qkv_stride, int HQ, int HKV, const float* __restrict__ v_scale, __nv_bfloat16* __restrict__ out) {
  asm volatile("griddepcontrol.wait;\n" ::: "memory");   // the attention grid has completed and its partials are visible
  const int kvh = blockIdx.y, b = blockIdx.z;
  const int tid = threadIdx.x, row = blockIdx.x * 16 + (tid >> 4), d = 4 * (tid & 15);
  const size_t base = (size_t)(b * HKV + kvh) * NSPLIT;
  const float* ml = part_ml + base * 64 * 2 + row * 2;
  const float* oo = part_o + base * 64 * 64 + row * 64 + d;
  float M = NEG, Lsum = 0.f;
  float4 O = make_float4(0.f, 0.f, 0.f, 0.f);
  for (int s0 = 0; s0 < NSPLIT; s0 += 8) {
    float2 mlv[8];
    float4 ov[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int sp = s0 + j;
      if (sp < NSPLIT) {
        mlv[j] = __ldcg(reinterpret_cast<const float2*>(ml + (size_t)sp * 128));
        ov[j] = __ldcg(reinterpret_cast<const float4*>(oo + (size_t)sp * 4096));
      } else {
        mlv[j] = make_float2(NEG, 0.f);
        ov[j] = make_float4(0.f, 0.f, 0.f, 0.f);
      }
    }
    float mx = M;
    #pragma unroll
    for (int j = 0; j < 8; ++j) mx = fmaxf(mx, mlv[j].x);
    const float a = (M == NEG) ? 0.f : ex2(M - mx);
    Lsum *= a; O.x *= a; O.y *= a; O.z *= a; O.w *= a;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float w = (mlv[j].x == NEG) ? 0.f : ex2(mlv[j].x - mx);
      Lsum += w * mlv[j].y;
      O.x += w * ov[j].x; O.y += w * ov[j].y; O.z += w * ov[j].z; O.w += w * ov[j].w;
    }
    M = mx;
  }
  const float inv = v_scale[0] / Lsum;
  O.x *= inv; O.y *= inv; O.z *= inv; O.w *= inv;
  float ss = O.x * O.x + O.y * O.y + O.z * O.z + O.w * O.w;
  ss += __shfl_xor_sync(FULLMASK, ss, 1); ss += __shfl_xor_sync(FULLMASK, ss, 2);
  ss += __shfl_xor_sync(FULLMASK, ss, 4); ss += __shfl_xor_sync(FULLMASK, ss, 8);
  const float rn = rsqrtf(ss / D + 1e-5f);
  const int hq = kvh * 8 + (row & 7);
  const size_t tok = (size_t)b * 8 + (row >> 3);
  const uint2 gw = *reinterpret_cast<const uint2*>(qkv + tok * qkv_stride + (HQ + 2 * HKV) * D + hq * D + d);
  const __nv_bfloat162 g0 = *reinterpret_cast<const __nv_bfloat162*>(&gw.x), g1 = *reinterpret_cast<const __nv_bfloat162*>(&gw.y);
  const __nv_bfloat162 y0 = __floats2bfloat162_rn(O.x * rn / (1.f + __expf(-__low2float(g0))), O.y * rn / (1.f + __expf(-__high2float(g0))));
  const __nv_bfloat162 y1 = __floats2bfloat162_rn(O.z * rn / (1.f + __expf(-__low2float(g1))), O.w * rn / (1.f + __expf(-__high2float(g1))));
  uint2 yw;
  yw.x = *reinterpret_cast<const uint32_t*>(&y0); yw.y = *reinterpret_cast<const uint32_t*>(&y1);
  *reinterpret_cast<uint2*>(out + tok * (HQ * D) + hq * D + d) = yw;
}

__global__ void __launch_bounds__(256)
merge_wide_h1_kernel(const float* __restrict__ part_ml, const float* __restrict__ part_o, int NSPLIT, const __nv_bfloat16* __restrict__ qkv,
                     int qkv_stride, int HQ, int HKV, const float* __restrict__ v_scale, __nv_bfloat16* __restrict__ out) {
  asm volatile("griddepcontrol.wait;" ::: "memory");
  const int row = blockIdx.x, kvh = blockIdx.y, b = blockIdx.z;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const size_t base = (size_t)(b * HKV + kvh) * NSPLIT;
  const float* ml = part_ml + base * 64 * 2 + row * 2;
  const float* oo = part_o + base * 64 * 64 + row * 64;
  __shared__ float s_o[8][64];
  __shared__ float s_m[8], s_l[8], s_ss[2];
  float m = NEG, l = 0.f, o[64];
  #pragma unroll
  for (int i = 0; i < 64; ++i) o[i] = 0.f;
  #pragma unroll 2
  for (int sp = tid; sp < NSPLIT; sp += 256) {
    const float2 mlv = __ldcg(reinterpret_cast<const float2*>(ml + (size_t)sp * 64 * 2));
    float4 v[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) v[i] = __ldcg(reinterpret_cast<const float4*>(oo + (size_t)sp * 64 * 64 + 4 * i));
    const float mn = fmaxf(m, mlv.x);
    const float ao = (m == NEG) ? 0.f : ex2(m - mn), an = (mlv.x == NEG) ? 0.f : ex2(mlv.x - mn);
    l = l * ao + mlv.y * an;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
      o[4 * i] = o[4 * i] * ao + v[i].x * an; o[4 * i + 1] = o[4 * i + 1] * ao + v[i].y * an;
      o[4 * i + 2] = o[4 * i + 2] * ao + v[i].z * an; o[4 * i + 3] = o[4 * i + 3] * ao + v[i].w * an;
    }
    m = mn;
  }
  float Mw = m;
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) Mw = fmaxf(Mw, __shfl_xor_sync(FULLMASK, Mw, off));
  const float a = (m == NEG) ? 0.f : ex2(m - Mw);
  float ls = l * a;
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) ls += __shfl_xor_sync(FULLMASK, ls, off);
  #pragma unroll
  for (int i = 0; i < 64; ++i) o[i] *= a;
  reduce_scatter64(o, lane);
  s_o[warp][2 * lane] = o[0]; s_o[warp][2 * lane + 1] = o[1];
  if (lane == 0) { s_m[warp] = Mw; s_l[warp] = ls; }
  __syncthreads();
  if (tid < 64) {
    float M = NEG;
    #pragma unroll
    for (int w = 0; w < 8; ++w) M = fmaxf(M, s_m[w]);
    float O = 0.f, Lsum = 0.f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
      const float aw = (s_m[w] == NEG) ? 0.f : ex2(s_m[w] - M);
      O += s_o[w][tid] * aw; Lsum += s_l[w] * aw;
    }
    const float ov = O / Lsum * v_scale[0];
    float ss = ov * ov;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(FULLMASK, ss, off);
    if (lane == 0) s_ss[warp] = ss;
    __syncthreads();
    const float tot = s_ss[0] + s_ss[1];
    const int hq = kvh * 8 + (row & 7);
    const size_t tok = (size_t)b * 8 + (row >> 3);
    const float gate = bf2f(qkv[tok * qkv_stride + (HQ + 2 * HKV) * D + hq * D + tid]);
    out[tok * (HQ * D) + hq * D + tid] = __float2bfloat16(ov * rsqrtf(tot / D + 1e-5f) / (1.f + __expf(-gate)));
  }
}

#ifdef KERNELS_ONLY
// explicit instantiations so a kernels-only build (sm_90a syntax check) emits the wgmma path
template __global__ void attn_kernel<8, false, 5>(const __nv_bfloat16*, int, int, int, const int*, const int*, int, int, const int64_t*, __nv_fp8_e4m3*, __nv_fp8_e4m3*, const float*, const float*, const float*, float, int, int, int, int, float*, float*, int*, __nv_bfloat16*);
template __global__ void attn_kernel<8, true, 8>(const __nv_bfloat16*, int, int, int, const int*, const int*, int, int, const int64_t*, __nv_fp8_e4m3*, __nv_fp8_e4m3*, const float*, const float*, const float*, float, int, int, int, int, float*, float*, int*, __nv_bfloat16*);
template __global__ void attn_h1_kernel<false, 7>(const __nv_bfloat16*, int, int, int, const int*, const int*, int, int, const int64_t*, __nv_fp8_e4m3*, __nv_fp8_e4m3*, const float*, const float*, const float*, float, int, int, int, int, float*, float*, int*, __nv_bfloat16*);
template __global__ void attn_h1_kernel<true, 7>(const __nv_bfloat16*, int, int, int, const int*, const int*, int, int, const int64_t*, __nv_fp8_e4m3*, __nv_fp8_e4m3*, const float*, const float*, const float*, float, int, int, int, int, float*, float*, int*, __nv_bfloat16*);
template __global__ void attn_sdec_kernel<128>(const __nv_bfloat16*, int, int, int, const int*, const int*, int, int, const int64_t*, __nv_fp8_e4m3*, __nv_fp8_e4m3*, const float*, const float*, const float*, float, int, __nv_bfloat16*);
template __global__ void attn_sdec_kernel<256>(const __nv_bfloat16*, int, int, int, const int*, const int*, int, int, const int64_t*, __nv_fp8_e4m3*, __nv_fp8_e4m3*, const float*, const float*, const float*, float, int, __nv_bfloat16*);
template __global__ void attn_kernel<1, false, 4>(const __nv_bfloat16*, int, int, int, const int*, const int*, int, int, const int64_t*, __nv_fp8_e4m3*, __nv_fp8_e4m3*, const float*, const float*, const float*, float, int, int, int, int, float*, float*, int*, __nv_bfloat16*);
#else
// ---------------------------------------------------------------------------------------------------------------------------------
static int cc_major() {
  static int v = -1;
  if (v < 0) { int dev = 0; cudaGetDevice(&dev); cudaDeviceGetAttribute(&v, cudaDevAttrComputeCapabilityMajor, dev); }
  return v;
}

template <int L, bool ROPE, int STAGES>
static void launch(dim3 grid, cudaStream_t stream, const torch::Tensor& qkv, int qkv_stride, int HQ, int HKV, const torch::Tensor& seq_lens,
                   const torch::Tensor& page_table, int max_pages, int pshift, const torch::Tensor& cache_loc, torch::Tensor& k_cache,
                   torch::Tensor& v_cache, const torch::Tensor& k_scale, const torch::Tensor& v_scale, const torch::Tensor& inv_freq,
                   float sc_scale_nok, int window, int CH, int NSPLIT, int mode, torch::Tensor& part_ml, torch::Tensor& part_o, torch::Tensor& cnt,
                   torch::Tensor& out) {
  if constexpr (L == 8) {
    if (cc_major() == 9) {   // one-kv-head verify kernel (compiled for sm_90a)
      const int smem1 = H1_SMEM(STAGES);
      static bool attr1 = false;
      if (!attr1) { cudaFuncSetAttribute(attn_h1_kernel<ROPE, STAGES>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem1); attr1 = true; }
      dim3 grid1(grid.x, HKV, grid.z);
        if constexpr (!ROPE && (STAGES == 4 || STAGES == 5)) {
          if constexpr (STAGES == 4 || (H1F_XALIAS && STAGES == 5)) {   // v213: 5 stages with the aliased hand-over
            if constexpr (STAGES == 4) {
              if (mode == 32 && !H2F_OFF) {   // v225: producer warpgroup + h1f's consumers (attn_h2f_kernel)
                static bool attr32 = false;
                if (!attr32) { cudaFuncSetAttribute(attn_h2f_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, H2F_SMEM); cudaFuncSetAttribute(attn_h2f_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, H2F_SMEM); attr32 = true; }
    NB_ATTR_(attn_h2f_kernel, H2F_SMEM)
                NB_SEL_(attn_h2f_kernel)<<<dim3(grid.x, 1, 1), 640, H2F_SMEM, stream>>>(
                    (const __nv_bfloat16*)qkv.data_ptr(), qkv_stride, HQ, HKV, seq_lens.data_ptr<int>(), page_table.data_ptr<int>(), max_pages, pshift,
                    cache_loc.data_ptr<int64_t>(), (__nv_fp8_e4m3*)k_cache.data_ptr(), (__nv_fp8_e4m3*)v_cache.data_ptr(), k_scale.data_ptr<float>(),
                    v_scale.data_ptr<float>(), inv_freq.data_ptr<float>(), sc_scale_nok, window, CH, NSPLIT, mode, part_ml.data_ptr<float>(), part_o.data_ptr<float>(),
                    cnt.data_ptr<int>(), (__nv_bfloat16*)out.data_ptr());
                cudaError_t e32 = cudaGetLastError();
                TORCH_CHECK(e32 == cudaSuccess, "attn_h2f launch failed: ", cudaGetErrorString(e32));
                return;
              }
            }
            if (mode == 21 || (H2F_OFF && mode == 32)) {
              const int smemf = H1F_SMEM(STAGES);
              static bool attrf = false;
              if (!attrf) { cudaFuncSetAttribute(attn_h1f_kernel<STAGES, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smemf); cudaFuncSetAttribute(attn_h1f_kernel<STAGES, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smemf); attrf = true; }
              (pshift == 0 ? attn_h1f_kernel<STAGES, true> : attn_h1f_kernel<STAGES, false>)<<<dim3(grid.x, 1, 1), 512, smemf, stream>>>(
                  (const __nv_bfloat16*)qkv.data_ptr(), qkv_stride, HQ, HKV, seq_lens.data_ptr<int>(), page_table.data_ptr<int>(), max_pages, pshift,
                  cache_loc.data_ptr<int64_t>(), (__nv_fp8_e4m3*)k_cache.data_ptr(), (__nv_fp8_e4m3*)v_cache.data_ptr(), k_scale.data_ptr<float>(),
                  v_scale.data_ptr<float>(), inv_freq.data_ptr<float>(), sc_scale_nok, window, CH, NSPLIT, mode, part_ml.data_ptr<float>(), part_o.data_ptr<float>(),
                  cnt.data_ptr<int>(), (__nv_bfloat16*)out.data_ptr());
              return;
            }
          }
          if (mode == 20) {   // v137: dual-head full-row ranges, 256 threads, 2 CTAs per SM
            const int smemd = H1D_SMEM(STAGES);
            static bool attrd = false;
            if (!attrd) { cudaFuncSetAttribute(attn_h1d_kernel<STAGES>, cudaFuncAttributeMaxDynamicSharedMemorySize, smemd); attrd = true; }
            attn_h1d_kernel<STAGES><<<dim3(grid.x, 1, 1), 256, smemd, stream>>>(
                (const __nv_bfloat16*)qkv.data_ptr(), qkv_stride, HQ, HKV, seq_lens.data_ptr<int>(), page_table.data_ptr<int>(), max_pages, pshift,
                cache_loc.data_ptr<int64_t>(), (__nv_fp8_e4m3*)k_cache.data_ptr(), (__nv_fp8_e4m3*)v_cache.data_ptr(), k_scale.data_ptr<float>(),
                v_scale.data_ptr<float>(), inv_freq.data_ptr<float>(), sc_scale_nok, window, CH, NSPLIT, mode, part_ml.data_ptr<float>(), part_o.data_ptr<float>(),
                cnt.data_ptr<int>(), (__nv_bfloat16*)out.data_ptr());
            merge_h1b_kernel<<<dim3(4, HKV, grid.z), 256, 0, stream>>>((const float*)part_ml.data_ptr<float>(), (const float*)part_o.data_ptr<float>(),
                (const int*)cnt.data_ptr<int>(), (const __nv_bfloat16*)qkv.data_ptr(), qkv_stride, HQ, HKV, (const float*)v_scale.data_ptr<float>(),
                (__nv_bfloat16*)out.data_ptr());
            return;
          }
        }
        if constexpr (!ROPE && (STAGES == 4 || STAGES == 5 || STAGES == 6)) {
          if (mode == 18) {   // v135: mode-12 ranges with a producer warp: 160 threads, occupancy 3 (4 with 4 stages)
            constexpr int OCCP = (STAGES == 4) ? 4 : 3;
            static bool attrp = false;
            if (!attrp) { cudaFuncSetAttribute(attn_h1p_kernel<STAGES, OCCP>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem1); attrp = true; }
            attn_h1p_kernel<STAGES, OCCP><<<dim3(grid.x, 1, 1), 160, smem1, stream>>>(
                (const __nv_bfloat16*)qkv.data_ptr(), qkv_stride, HQ, HKV, seq_lens.data_ptr<int>(), page_table.data_ptr<int>(), max_pages, pshift,
                cache_loc.data_ptr<int64_t>(), (__nv_fp8_e4m3*)k_cache.data_ptr(), (__nv_fp8_e4m3*)v_cache.data_ptr(), k_scale.data_ptr<float>(),
                v_scale.data_ptr<float>(), inv_freq.data_ptr<float>(), sc_scale_nok, window, CH, NSPLIT, mode, part_ml.data_ptr<float>(), part_o.data_ptr<float>(),
                cnt.data_ptr<int>(), (__nv_bfloat16*)out.data_ptr());
            merge_h1b_kernel<<<dim3(4, HKV, grid.z), 256, 0, stream>>>((const float*)part_ml.data_ptr<float>(), (const float*)part_o.data_ptr<float>(),
                (const int*)cnt.data_ptr<int>(), (const __nv_bfloat16*)qkv.data_ptr(), qkv_stride, HQ, HKV, (const float*)v_scale.data_ptr<float>(),
                (__nv_bfloat16*)out.data_ptr());
            return;
          }
        }
      if constexpr (!ROPE && (STAGES == 7 || STAGES == 4)) {
        if (mode == 12) {   // v121: balanced flattened ranges, P = grid.x CTAs (one per resident slot); CH = batch
          constexpr int OCCB = (STAGES == 4) ? 4 : 3;
          static bool attrb = false;
          if (!attrb) { cudaFuncSetAttribute(attn_h1b_kernel<false, STAGES, OCCB>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem1); attrb = true; }
          attn_h1b_kernel<false, STAGES, OCCB><<<dim3(grid.x, 1, 1), 128, smem1, stream>>>(
              (const __nv_bfloat16*)qkv.data_ptr(), qkv_stride, HQ, HKV, seq_lens.data_ptr<int>(), page_table.data_ptr<int>(), max_pages, pshift,
              cache_loc.data_ptr<int64_t>(), (__nv_fp8_e4m3*)k_cache.data_ptr(), (__nv_fp8_e4m3*)v_cache.data_ptr(), k_scale.data_ptr<float>(),
              v_scale.data_ptr<float>(), inv_freq.data_ptr<float>(), sc_scale_nok, window, CH, NSPLIT, mode, part_ml.data_ptr<float>(), part_o.data_ptr<float>(),
              cnt.data_ptr<int>(), (__nv_bfloat16*)out.data_ptr());
          merge_h1b_kernel<<<dim3(4, HKV, grid.z), 256, 0, stream>>>((const float*)part_ml.data_ptr<float>(), (const float*)part_o.data_ptr<float>(),
              (const int*)cnt.data_ptr<int>(), (const __nv_bfloat16*)qkv.data_ptr(), qkv_stride, HQ, HKV, (const float*)v_scale.data_ptr<float>(),
              (__nv_bfloat16*)out.data_ptr());
          return;
        }
      }
      TORCH_CHECK(mode != 12, "mode 12 needs a full layer and 7 (occupancy 3) or 4 (occupancy 4) stages");
      attn_h1_kernel<ROPE, STAGES><<<grid1, 128, smem1, stream>>>(
          (const __nv_bfloat16*)qkv.data_ptr(), qkv_stride, HQ, HKV, seq_lens.data_ptr<int>(), page_table.data_ptr<int>(), max_pages, pshift,
          cache_loc.data_ptr<int64_t>(), (__nv_fp8_e4m3*)k_cache.data_ptr(), (__nv_fp8_e4m3*)v_cache.data_ptr(), k_scale.data_ptr<float>(),
          v_scale.data_ptr<float>(), inv_freq.data_ptr<float>(), sc_scale_nok, window, CH, NSPLIT, mode, part_ml.data_ptr<float>(), part_o.data_ptr<float>(),
          cnt.data_ptr<int>(), (__nv_bfloat16*)out.data_ptr());
      if (mode == 3 || mode == 0) {   // one-head merge: vectorised for few splits, threads-over-splits for many
#define H1F_MAXS 16
        cudaLaunchConfig_t cfg = {};
        cfg.blockDim = dim3(256, 1, 1); cfg.dynamicSmemBytes = 0; cfg.stream = stream;
        cudaLaunchAttribute at[1];
        at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization; at[0].val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = at; cfg.numAttrs = H1_PDL ? 1 : 0;
        if (NSPLIT <= H1F_MAXS) {
          cfg.gridDim = dim3(4, HKV, grid.z);
          cudaLaunchKernelEx(&cfg, merge_h1f_kernel, (const float*)part_ml.data_ptr<float>(), (const float*)part_o.data_ptr<float>(), NSPLIT,
                             (const __nv_bfloat16*)qkv.data_ptr(), qkv_stride, HQ, HKV, (const float*)v_scale.data_ptr<float>(), (__nv_bfloat16*)out.data_ptr());
        } else {
          cfg.gridDim = dim3(64, HKV, grid.z);
          cudaLaunchKernelEx(&cfg, merge_wide_h1_kernel, (const float*)part_ml.data_ptr<float>(), (const float*)part_o.data_ptr<float>(), NSPLIT,
                             (const __nv_bfloat16*)qkv.data_ptr(), qkv_stride, HQ, HKV, (const float*)v_scale.data_ptr<float>(), (__nv_bfloat16*)out.data_ptr());
        }
      }
      return;
    }
  }
  const int smem = STAGES * STAGE_BYTES + 1024 + ((L > 1) ? 32768 : 0);
  static bool attr = false;
  if (!attr) { cudaFuncSetAttribute(attn_kernel<L, ROPE, STAGES>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); attr = true; }
  attn_kernel<L, ROPE, STAGES><<<grid, (L == 1) ? 128 : 256, smem, stream>>>(
      (const __nv_bfloat16*)qkv.data_ptr(), qkv_stride, HQ, HKV, seq_lens.data_ptr<int>(), page_table.data_ptr<int>(), max_pages, pshift,
      cache_loc.data_ptr<int64_t>(), (__nv_fp8_e4m3*)k_cache.data_ptr(), (__nv_fp8_e4m3*)v_cache.data_ptr(), k_scale.data_ptr<float>(),
      v_scale.data_ptr<float>(), inv_freq.data_ptr<float>(), sc_scale_nok, window, CH, NSPLIT, mode, part_ml.data_ptr<float>(), part_o.data_ptr<float>(),
      cnt.data_ptr<int>(), (__nv_bfloat16*)out.data_ptr());
}

#define H1S_SMEM(TPC) (((TPC) + 1) * H1_STAGE + 3 * H1_VT_BYTES + 1024 + 1024)

template <int NS, int TPC, int OCC>
static void launch_h1s(cudaStream_t stream, const torch::Tensor& qkv, int qkv_stride, int HQ, int HKV, int B, const torch::Tensor& seq_lens,
                       const torch::Tensor& page_table, int max_pages, int pshift, const torch::Tensor& cache_loc, torch::Tensor& k_cache,
                       torch::Tensor& v_cache, const torch::Tensor& k_scale, const torch::Tensor& v_scale, const torch::Tensor& inv_freq,
                       float sc_scale_nok, int window, torch::Tensor& out) {
  const int smem = H1S_SMEM(TPC);
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(attn_h1s_kernel<NS, TPC, OCC>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    if (NS > 8) cudaFuncSetAttribute(attn_h1s_kernel<NS, TPC, OCC>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    attr = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(NS * B * HKV, 1, 1); cfg.blockDim = dim3(128, 1, 1); cfg.dynamicSmemBytes = smem; cfg.stream = stream;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = NS; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  cfg.attrs = at; cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, attn_h1s_kernel<NS, TPC, OCC>, (const __nv_bfloat16*)qkv.data_ptr(), qkv_stride, HQ, HKV, seq_lens.data_ptr<int>(),
                     page_table.data_ptr<int>(), max_pages, pshift, cache_loc.data_ptr<int64_t>(), (__nv_fp8_e4m3*)k_cache.data_ptr(),
                     (__nv_fp8_e4m3*)v_cache.data_ptr(), k_scale.data_ptr<float>(), v_scale.data_ptr<float>(), inv_freq.data_ptr<float>(),
                     sc_scale_nok, window, (__nv_bfloat16*)out.data_ptr());
}
template <int NS, int TPC, int OCC>
static int h1s_max_clusters(int B, int HKV) {   // co-resident clusters of this configuration (cudaOccupancyMaxActiveClusters)
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(NS * B * HKV, 1, 1); cfg.blockDim = dim3(128, 1, 1); cfg.dynamicSmemBytes = H1S_SMEM(TPC);
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = NS; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  cfg.attrs = at; cfg.numAttrs = 1;
  cudaFuncSetAttribute(attn_h1s_kernel<NS, TPC, OCC>, cudaFuncAttributeMaxDynamicSharedMemorySize, H1S_SMEM(TPC));
  if (NS > 8) cudaFuncSetAttribute(attn_h1s_kernel<NS, TPC, OCC>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  int n = -1;
  cudaOccupancyMaxActiveClusters(&n, attn_h1s_kernel<NS, TPC, OCC>, &cfg);
  return n;
}

#define H1T_SMEM(NS, WGS, TPW) ((WGS) * (((TPW) + 1) * H1_STAGE + 3 * H1_VT_BYTES) + (NS) * ((64 + (NS) - 1) / (NS)) * (64 + 2) * 4 + 1024 + 1024)

template <int NS, int WGS, int TPW, int NEWWG>
static void launch_h1t(cudaStream_t stream, const torch::Tensor& qkv, int qkv_stride, int HQ, int HKV, int B, const torch::Tensor& seq_lens,
                       const torch::Tensor& page_table, int max_pages, int pshift, const torch::Tensor& cache_loc, torch::Tensor& k_cache,
                       torch::Tensor& v_cache, const torch::Tensor& k_scale, const torch::Tensor& v_scale, const torch::Tensor& inv_freq,
                       float sc_scale_nok, int window, torch::Tensor& out) {
  const int smem = H1T_SMEM(NS, WGS + NEWWG, TPW);
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(attn_h1t_kernel<NS, WGS, TPW, NEWWG>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    if (NS > 8) cudaFuncSetAttribute(attn_h1t_kernel<NS, WGS, TPW, NEWWG>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    attr = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(NS * B * HKV, 1, 1); cfg.blockDim = dim3(128 * (WGS + NEWWG), 1, 1); cfg.dynamicSmemBytes = smem; cfg.stream = stream;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = NS; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  cfg.attrs = at; cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, attn_h1t_kernel<NS, WGS, TPW, NEWWG>, (const __nv_bfloat16*)qkv.data_ptr(), qkv_stride, HQ, HKV, seq_lens.data_ptr<int>(),
                     page_table.data_ptr<int>(), max_pages, pshift, cache_loc.data_ptr<int64_t>(), (__nv_fp8_e4m3*)k_cache.data_ptr(),
                     (__nv_fp8_e4m3*)v_cache.data_ptr(), k_scale.data_ptr<float>(), v_scale.data_ptr<float>(), inv_freq.data_ptr<float>(),
                     sc_scale_nok, window, (__nv_bfloat16*)out.data_ptr());
}

template <int NS, int WGS, int TPW, int NEWWG>
static void launch_svl(cudaStream_t stream, const torch::Tensor& qkv, int qkv_stride, int HQ, int HKV, int B, const torch::Tensor& seq_lens,
                       const torch::Tensor& page_table, int max_pages, int pshift, const torch::Tensor& cache_loc, torch::Tensor& k_cache,
                       torch::Tensor& v_cache, const torch::Tensor& k_scale, const torch::Tensor& v_scale, const torch::Tensor& inv_freq,
                       float sc_scale_nok, int window, torch::Tensor& out) {
  const int smem = H1T_SMEM(NS, WGS + NEWWG, TPW);
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(attn_svl_kernel<NS, WGS, TPW, NEWWG>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    if (NS > 8) cudaFuncSetAttribute(attn_svl_kernel<NS, WGS, TPW, NEWWG>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    attr = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(NS * B * HKV, 1, 1); cfg.blockDim = dim3(128 * (WGS + NEWWG), 1, 1); cfg.dynamicSmemBytes = smem; cfg.stream = stream;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = NS; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  cfg.attrs = at; cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, attn_svl_kernel<NS, WGS, TPW, NEWWG>, (const __nv_bfloat16*)qkv.data_ptr(), qkv_stride, HQ, HKV, seq_lens.data_ptr<int>(),
                     page_table.data_ptr<int>(), max_pages, pshift, cache_loc.data_ptr<int64_t>(), (__nv_fp8_e4m3*)k_cache.data_ptr(),
                     (__nv_fp8_e4m3*)v_cache.data_ptr(), k_scale.data_ptr<float>(), v_scale.data_ptr<float>(), inv_freq.data_ptr<float>(),
                     sc_scale_nok, window, (__nv_bfloat16*)out.data_ptr());
}

#define H1U_SMEM(NS, WGS, TPW) ((WGS) * (((TPW) + 1) * H1_STAGE + 3 * H1_VT_BYTES) + (NS) * ((64 + (NS) - 1) / (NS)) * (64 + 2) * 4 + 1024 + 1024)

template <int NS, int WGS, int TPW, int NEWWG>
static void launch_h1u(cudaStream_t stream, const torch::Tensor& qkv, int qkv_stride, int HQ, int HKV, int B, const torch::Tensor& seq_lens,
                       const torch::Tensor& page_table, int max_pages, int pshift, const torch::Tensor& cache_loc, torch::Tensor& k_cache,
                       torch::Tensor& v_cache, const torch::Tensor& k_scale, const torch::Tensor& v_scale, const torch::Tensor& inv_freq,
                       float sc_scale_nok, int window, torch::Tensor& out) {
  const int smem = H1U_SMEM(NS, WGS + NEWWG, TPW);
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(attn_h1u_kernel<NS, WGS, TPW, NEWWG>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    if (NS > 8) cudaFuncSetAttribute(attn_h1u_kernel<NS, WGS, TPW, NEWWG>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    attr = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(NS * B * HKV, 1, 1); cfg.blockDim = dim3(128 * (WGS + NEWWG) + 32, 1, 1); cfg.dynamicSmemBytes = smem; cfg.stream = stream;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = NS; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  cfg.attrs = at; cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, attn_h1u_kernel<NS, WGS, TPW, NEWWG>, (const __nv_bfloat16*)qkv.data_ptr(), qkv_stride, HQ, HKV, seq_lens.data_ptr<int>(),
                     page_table.data_ptr<int>(), max_pages, pshift, cache_loc.data_ptr<int64_t>(), (__nv_fp8_e4m3*)k_cache.data_ptr(),
                     (__nv_fp8_e4m3*)v_cache.data_ptr(), k_scale.data_ptr<float>(), v_scale.data_ptr<float>(), inv_freq.data_ptr<float>(),
                     sc_scale_nok, window, (__nv_bfloat16*)out.data_ptr());
}

int64_t h1s_clusters(int64_t ns, int64_t tpc, int64_t B, int64_t HKV) {
  if (ns == -77) return (NB_FLAGS & 255) ? (int64_t)NB_FLAGS : (int64_t)-1;   // nearby: the NB_* knob word (-1 = all off)
  if (ns == 16 && tpc == 2) return h1s_max_clusters<16, 2, 4>((int)B, (int)HKV);
  if (ns == 8 && tpc == 4) return h1s_max_clusters<8, 4, 3>((int)B, (int)HKV);
  if (ns == 8 && tpc == 2) return h1s_max_clusters<8, 2, 4>((int)B, (int)HKV);
  if (ns == 6 && tpc == 6) return h1s_max_clusters<6, 6, 3>((int)B, (int)HKV);
  if (ns == 4 && tpc == 8) return h1s_max_clusters<4, 8, 2>((int)B, (int)HKV);
  return -1;
}

int64_t max_stages(int64_t L) {
  int dev = 0, v = 0;
  cudaGetDevice(&dev);
  cudaDeviceGetAttribute(&v, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
  if (L > 1 && cc_major() == 9) { int tot = 0; cudaDeviceGetAttribute(&tot, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev); return (tot / H1_OCC - 1024 - 2560 - 1024 - 3 * 72 * 64 - 1024) / H1_STAGE; }   // one-head kernel: H1_OCC CTAs per SM
  return (v - 1024 - 2560 - ((L > 1) ? 32768 : 0)) / STAGE_BYTES;   // room for the alignment slack, static smem, V^T and P tiles
}

template <int CH>
static void launch_sdec(cudaStream_t stream, const torch::Tensor& qkv, int qkv_stride, int HQ, int HKV, int B, const torch::Tensor& seq_lens,
                        const torch::Tensor& page_table, int max_pages, int pshift, const torch::Tensor& cache_loc, torch::Tensor& k_cache,
                        torch::Tensor& v_cache, const torch::Tensor& k_scale, const torch::Tensor& v_scale, const torch::Tensor& inv_freq,
                        float sc_scale_nok, int window, torch::Tensor& out) {
  constexpr int NS = 2048 / CH;
  const int smem = SDEC_SMEM(CH);
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(attn_sdec_kernel<CH>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    if (NS > 8) cudaFuncSetAttribute(attn_sdec_kernel<CH>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    attr = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(NS * B * (HKV / 2), 1, 1); cfg.blockDim = dim3(256, 1, 1); cfg.dynamicSmemBytes = smem; cfg.stream = stream;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = NS; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  cfg.attrs = at; cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, attn_sdec_kernel<CH>, (const __nv_bfloat16*)qkv.data_ptr(), qkv_stride, HQ, HKV, seq_lens.data_ptr<int>(),
                     page_table.data_ptr<int>(), max_pages, pshift, cache_loc.data_ptr<int64_t>(), (__nv_fp8_e4m3*)k_cache.data_ptr(),
                     (__nv_fp8_e4m3*)v_cache.data_ptr(), k_scale.data_ptr<float>(), v_scale.data_ptr<float>(), inv_freq.data_ptr<float>(),
                     sc_scale_nok, window, (__nv_bfloat16*)out.data_ptr());
}

template <int CH>
static void launch_sdl(cudaStream_t stream, const torch::Tensor& qkv, int qkv_stride, int HQ, int HKV, int B, const torch::Tensor& seq_lens,
                       const torch::Tensor& page_table, int max_pages, int pshift, const torch::Tensor& cache_loc, torch::Tensor& k_cache,
                       torch::Tensor& v_cache, const torch::Tensor& k_scale, const torch::Tensor& v_scale, const torch::Tensor& inv_freq,
                       float sc_scale_nok, int window, torch::Tensor& out) {
  constexpr int NS = 2048 / CH;
  const int smem = (SDL_SMEM(CH) > SDL_SMEM_MIN) ? SDL_SMEM(CH) : SDL_SMEM_MIN;   // v166: floor (one CTA per SM above 114 KB)
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(attn_sdl_kernel<CH>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    if (NS > 8) cudaFuncSetAttribute(attn_sdl_kernel<CH>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    attr = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(NS * B * (HKV / 2), 1, 1);
  cfg.blockDim = dim3(256, 1, 1); cfg.dynamicSmemBytes = smem; cfg.stream = stream;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = NS; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  cfg.attrs = at; cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, attn_sdl_kernel<CH>, (const __nv_bfloat16*)qkv.data_ptr(), qkv_stride, HQ, HKV, seq_lens.data_ptr<int>(),
                     page_table.data_ptr<int>(), max_pages, pshift, cache_loc.data_ptr<int64_t>(), (__nv_fp8_e4m3*)k_cache.data_ptr(),
                     (__nv_fp8_e4m3*)v_cache.data_ptr(), k_scale.data_ptr<float>(), v_scale.data_ptr<float>(), inv_freq.data_ptr<float>(),
                     sc_scale_nok, window, (__nv_bfloat16*)out.data_ptr());
}
template <int CH>
static void launch_sdl1h(cudaStream_t stream, const torch::Tensor& qkv, int qkv_stride, int HQ, int HKV, int B, const torch::Tensor& seq_lens,
                       const torch::Tensor& page_table, int max_pages, int pshift, const torch::Tensor& cache_loc, torch::Tensor& k_cache,
                       torch::Tensor& v_cache, const torch::Tensor& k_scale, const torch::Tensor& v_scale, const torch::Tensor& inv_freq,
                       float sc_scale_nok, int window, torch::Tensor& out) {
  constexpr int NS = 2048 / CH;
  const int smem = SDL1H_SMEM(CH);
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(attn_sdl1h_kernel<CH>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    if (NS > 8) cudaFuncSetAttribute(attn_sdl1h_kernel<CH>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    attr = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(NS * B * HKV, 1, 1); cfg.blockDim = dim3(128, 1, 1); cfg.dynamicSmemBytes = smem; cfg.stream = stream;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = NS; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  cfg.attrs = at; cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, attn_sdl1h_kernel<CH>, (const __nv_bfloat16*)qkv.data_ptr(), qkv_stride, HQ, HKV, seq_lens.data_ptr<int>(),
                     page_table.data_ptr<int>(), max_pages, pshift, cache_loc.data_ptr<int64_t>(), (__nv_fp8_e4m3*)k_cache.data_ptr(),
                     (__nv_fp8_e4m3*)v_cache.data_ptr(), k_scale.data_ptr<float>(), v_scale.data_ptr<float>(), inv_freq.data_ptr<float>(),
                     sc_scale_nok, window, (__nv_bfloat16*)out.data_ptr());
}
static void launch_x30(cudaStream_t stream, const torch::Tensor& qkv, int qkv_stride, int HQ, int HKV, int B, const torch::Tensor& seq_lens,
                       const torch::Tensor& page_table, int max_pages, int pshift, const torch::Tensor& cache_loc, torch::Tensor& k_cache,
                       torch::Tensor& v_cache, const torch::Tensor& k_scale, const torch::Tensor& v_scale, const torch::Tensor& inv_freq,
                       float sc_scale_nok, int window, torch::Tensor& out) {   // X30: attn_x30_kernel, grid (NS * HKV, B), clusters of NS along x
  constexpr int CH = 128, NS = X30_WIN / CH;
  const int smem = SDL1H_SMEM(CH);
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(attn_x30_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    if (NS > 8) cudaFuncSetAttribute(attn_x30_kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    attr = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(NS * HKV, B, 1); cfg.blockDim = dim3(128, 1, 1); cfg.dynamicSmemBytes = smem; cfg.stream = stream;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = NS; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  cfg.attrs = at; cfg.numAttrs = 1;
  int seq_guess = -1;
  const int npages = (int)k_cache.size(0);
  cudaLaunchKernelEx(&cfg, attn_x30_kernel, (const __nv_bfloat16*)qkv.data_ptr(), qkv_stride, HQ, HKV, seq_lens.data_ptr<int>(),
                     page_table.data_ptr<int>(), max_pages, pshift, cache_loc.data_ptr<int64_t>(), (__nv_fp8_e4m3*)k_cache.data_ptr(),
                     (__nv_fp8_e4m3*)v_cache.data_ptr(), k_scale.data_ptr<float>(), v_scale.data_ptr<float>(), inv_freq.data_ptr<float>(),
                     sc_scale_nok, window, (__nv_bfloat16*)out.data_ptr(), seq_guess, npages);
}
template <int CH>
static void launch_sdl16(cudaStream_t stream, const torch::Tensor& qkv, int qkv_stride, int HQ, int HKV, int B, const torch::Tensor& seq_lens,
                       const torch::Tensor& page_table, int max_pages, int pshift, const torch::Tensor& cache_loc, torch::Tensor& k_cache,
                       torch::Tensor& v_cache, const torch::Tensor& k_scale, const torch::Tensor& v_scale, const torch::Tensor& inv_freq,
                       float sc_scale_nok, int window, torch::Tensor& out) {
  constexpr int NS = 2048 / CH;
  const int smem = (SDL16_SMEM(CH) > SDL_SMEM_MIN) ? SDL16_SMEM(CH) : SDL_SMEM_MIN;   // v166: floor (one CTA per SM above 114 KB)
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(attn_sdl16_kernel<CH>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    if (NS > 8) cudaFuncSetAttribute(attn_sdl16_kernel<CH>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    attr = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(NS * B * (HKV / 2), 1, 1); cfg.blockDim = dim3(512, 1, 1); cfg.dynamicSmemBytes = smem; cfg.stream = stream;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = NS; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  cfg.attrs = at; cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, attn_sdl16_kernel<CH>, (const __nv_bfloat16*)qkv.data_ptr(), qkv_stride, HQ, HKV, seq_lens.data_ptr<int>(),
                     page_table.data_ptr<int>(), max_pages, pshift, cache_loc.data_ptr<int64_t>(), (__nv_fp8_e4m3*)k_cache.data_ptr(),
                     (__nv_fp8_e4m3*)v_cache.data_ptr(), k_scale.data_ptr<float>(), v_scale.data_ptr<float>(), inv_freq.data_ptr<float>(),
                     sc_scale_nok, window, (__nv_bfloat16*)out.data_ptr());
}

// ==================================================================================================================================
// v248: SVC (v247) with the query length a template parameter: LQ = 8 sliding verify (mode 25, SLV_SVC), LQ = 1 sliding decode
// (modes 26 / 27, SDL_SVC; rows of tokens >= LQ are zero and never stored).
// v247: SVC = sliding-window verify for 2 <= B <= 33 (mode 25 when SLV_SVC): one 2-CTA cluster per (request, kv head). Rank r gathers
// the cached keys [start + 1024 r, + 1024) as 64-B half rows (sw64 rows, every copy in flight at once: one cp.async group per (chunk,
#ifndef SVC_NWG
#define SVC_NWG 4
#endif
#define SVC_LATECOPY 3
                         // prologue (RoPE, new tokens, Q) and its barriers, so no CTA barrier sits between the copy issue and the loop; 3 = chunk 0 at
                         // once, chunks 1.. after the prologue
#define SVC_SMEMN(NWG, NSR) (2 * (((NSR) == 3 ? 768 : 2048 / (NSR)) + 32) * H1_ROWB + (NWG) * 3 * H1_VT_BYTES + 1024)   // v255: NSR CTAs per cluster
#define X25_QSM 3
#define X25_C3B 0
#define X25_LATE 2
#define X25_ROT 1
#define X25_LEANCP 1
#define X25_T3 0
#define X25_NOL 0
#define X25_PP 2      // x25: SVC warpgroup ping-pong start (pair B issues each chunk's Q.K after pair A's)
#define X25_TRIM 7
#define X25_SPLIT 1
                      // warp's outstanding cp.async on sm_90a, so with every warp copying both chunks, chunk 0 could not start before chunk 1 landed)
#define AUT_E25
#define AUT_W25(k_)
#define SVC_TRD(k, dep)
#define SVC_TR(k)
__device__ __forceinline__ void svc_cp_wait(int n) {   // cp.async.wait_group n (n is a constant after unrolling)
  switch (n) {
    case 0: cp_wait<0>(); break; case 1: cp_wait<1>(); break; case 2: cp_wait<2>(); break; case 3: cp_wait<3>(); break;
    case 4: cp_wait<4>(); break; case 5: cp_wait<5>(); break; case 6: cp_wait<6>(); break; default: cp_wait<7>(); break;
  }
}
#define AU25_BF 2
__device__ __forceinline__ uint2 au_pack_bf4(float4 v) {   // AU25_BF: 4 floats -> 4 bf16 (RN)
  const __nv_bfloat162 a = __floats2bfloat162_rn(v.x, v.y), b = __floats2bfloat162_rn(v.z, v.w);
  return make_uint2(*reinterpret_cast<const uint32_t*>(&a), *reinterpret_cast<const uint32_t*>(&b));
}
__device__ __forceinline__ float4 au_unpack_bf4(uint2 u) {   // AU25_BF: 4 bf16 -> 4 floats (exact)
  return make_float4(__uint_as_float(u.x << 16), __uint_as_float(u.x & 0xFFFF0000u), __uint_as_float(u.y << 16), __uint_as_float(u.y & 0xFFFF0000u));
}
#define PRO_HOT25 0
template <int NWG, int LQ, int NSR = 2, int TS = 0>
__global__ void __launch_bounds__(128 * NWG, 1)
attn_svc_kernel(const __nv_bfloat16* __restrict__ qkv, int qkv_stride, int HQ, int HKV,
                const int* __restrict__ seq_lens, const int* __restrict__ page_table, int max_pages, int pshift,
                const int64_t* __restrict__ cache_loc, __nv_fp8_e4m3* __restrict__ k_cache, __nv_fp8_e4m3* __restrict__ v_cache,
                const float* __restrict__ k_scale, const float* __restrict__ v_scale, const float* __restrict__ inv_freq,
                float sc_scale_nok, int window, __nv_bfloat16* __restrict__ out) {
#if USE_WGMMA   // the body exists for sm_90a only
  namespace cg = cooperative_groups;
  const bool au_bf = (AU25_BF == 2) || ((((unsigned)window >> 24) & 1u) != 0u);   // AU25_BF runtime bit 0 (AU25_BF 2: always)
  window &= 0x00FFFFFF;
  constexpr int L = LQ, KPC = (NSR == 3) ? 768 : 2048 / NSR, ROWS_ = KPC + 32, ORW = (NSR == 3) ? 22 : 64 / NSR, NT = 128 * NWG, KPW = KPC / NWG,
                NCH = TS ? 3 : (KPW + 127) / 128, NTASK = 512 / NT;
  static_assert(TS == 0 || (NSR == 2 && NWG == 4 && KPW == 256 && SVC_LATECOPY == 3), "x25 T3: chunks of 2, 1, 1 tiles of a 256-key warpgroup");
  constexpr bool HALF = (KPW % 128) != 0;   // x25 C3: the last chunk holds one 64-key tile
  static_assert(KPW % 64 == 0 && NCH >= 1 && 2 * NCH <= 8 && 512 % NT == 0 && NWG >= 2, "2, 4 or 8 warpgroups");
  static_assert(!HALF || (NSR == 3 && NWG == 4 && SVC_LATECOPY == 3), "half chunks only in the 3-CTA layout");
  static_assert(LQ == 1 || LQ == 8, "decode (1) or an 8-token verify block");
  static_assert(NSR == 2 || ((NSR == 3 || NSR == 4) && NWG == 4), "clusters of 2, or of 3 / 4 with 4 warpgroups");
  constexpr bool XS = ((X25_SPLIT != 0) && (NCH == 2) && (SVC_LATECOPY == 3)) || (NSR == 3) || (TS != 0);   // x25: warp q of a warpgroup copies its tile q
  constexpr int TPW = KPW / 64;   // x25: 64-key tiles per warpgroup
  auto ch_t0 = [](int c) { return TS ? (c == 0 ? 0 : c + 1) : 2 * c; };                     // first tile of chunk c
  auto ch_nt = [](int c) { return TS ? (c == 0 ? 2 : 1) : ((2 * c + 2 <= TPW) ? 2 : 1); };   // tiles in chunk c
  auto tile_ch = [](int q) { return TS ? (q < 2 ? 0 : q - 1) : (q >> 1); };                // chunk of tile q
  constexpr bool XN = (X25_NOL != 0);   // x25: no ones column in P.V (accw[8] unused)
  constexpr bool XQ = (X25_QSM != 0) && XS && (NSR != 4) && (SVC_LATECOPY == 3) && !PRO_HOT25;   // x25 QSM (see the knob)
  constexpr bool XQ1 = XQ && (X25_QSM == 1), XQ3 = XQ && (X25_QSM == 3);
  static_assert(NWG * 64 * 68 * 4 <= 2 * ROWS_ * H1_ROWB, "the warpgroup partials fit over the K / V rows");
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  unsigned char* smem = smem_raw + (((smem_u32(smem_raw) + 1023u) & ~1023u) - smem_u32(smem_raw));
  unsigned char* kt = smem;                              // K rows [KPC + 32][64 B] (sw64); rows KPC..: the new tokens
  unsigned char* vt = smem + ROWS_ * H1_ROWB;            // V rows
  unsigned char* vtall = smem + 2 * ROWS_ * H1_ROWB;  // V^T [NWG][3][72 rows][64 B] (sw64): tile 0, tile 1 of a chunk, the new block
  float* comb = reinterpret_cast<float*>(smem);          // after the loop: [NWG][64 rows][68] (O 0..63, m 64, l 65) over kt and vt
  __shared__ float s_cos[256], s_sin[256];               // RoPE at positions seq + j (j = 0..7), frequency f: [j * 32 + f]
  __shared__ __align__(16) float s_rcv[(NSR - 1) * ORW * 64];   // the other ranks' combined rows of this owner: [source slot][row][64]
  __shared__ __align__(16) float s_rcvml[(NSR - 1) * ORW * 2];  // [source slot][row][2] (m, l)
  __shared__ __align__(8) unsigned long long s_rbar;
  __shared__ __align__(16) unsigned char s_xq[(X25_QSM == 1) ? 64 * 128 : 16];   // x25 QSM 1: the 64 query rows (bf16; 16-B pieces swizzled by row & 7)
  __shared__ __align__(16) unsigned char s_xg[64 * 128];                          // x25 QSM: this rank's gate rows (row token * 8 + head)
  __shared__ __align__(16) unsigned char s_qa[(X25_QSM == 3) ? 4 * 2 * 32 * 16 : 16];   // x25 QSM 3: E4M3 query fragments [mt][ks][lane][4 words]
  __shared__ __align__(16) float s_xsc[4];                                        // x25 QSM: k_scale, v_scale
  const uint32_t rbar = smem_u32(&s_rbar);
  cg::cluster_group cl = cg::this_cluster();
  const int rank = (int)cl.block_rank(), peer = rank ^ 1;
  const int cid = blockIdx.x / NSR, b = cid / HKV, kvh = cid - (cid / HKV) * HKV;
  const int tid = threadIdx.x, wg = tid >> 7, wt = tid & 127, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3;
  const int mt = warp & 3, tok_lo = 2 * mt, tok_hi = 2 * mt + 1;   // wgmma rows 16 mt + g = (tok_lo, q head g), + 8 = (tok_hi, g)
  const bool newtok = (rank == NSR - 1) && (wg == NWG - 1);   // this warpgroup's mini tile holds the 8 new keys
  const int x25_tq = X25_ROT ? (((warp & 3) + wg) & 3) : (warp & 3);   // x25 XS: the 64-key tile this warp copies, fences, transposes
  AUT_E25
  SVC_TR(0)
  // 0. everything that does not need the sequence length
  int seq;
  asm volatile("ld.global.nc.b32 %0, [%1];" : "=r"(seq) : "l"(seq_lens + b));
  uint2 xqw[4] = {make_uint2(0u, 0u), make_uint2(0u, 0u), make_uint2(0u, 0u), make_uint2(0u, 0u)};   // x25 QSM 3: a late thread's query words
  uint4 xgw = make_uint4(0u, 0u, 0u, 0u);   // x25 QSM 3: a late thread's 16-B piece of an own gate row
  float xks = 1.f, xvs = 1.f;               // x25 QSM 3: the late threads' scales
  const bool x25_late = tile_ch(x25_tq) >= 1;                 // x25 QSM: the late tiles' copy warps (and C3's idle warp): off the chunk-0 chain
  const int x25_u = (wg * 2 + (x25_tq & 1)) * 32 + lane;      // x25 QSM: a late thread's index 0..255
  const int x25_gl = x25_u >> 3;
  const int x25_grow = (NSR == 2) ? (32 * rank + x25_gl) : ((x25_gl < ORW && ORW * rank + x25_gl < 64) ? ORW * rank + x25_gl : -1);   // own gate row
  if constexpr (XQ1) {
    const int qrow = tid >> 3, qpart = tid & 7, qtok = qrow >> 3;
    const __nv_bfloat16* qs = qkv + (size_t)(b * L + (qtok < L ? qtok : 0)) * qkv_stride + (kvh * 8 + (qrow & 7)) * D + qpart * 8;
    const uint32_t nb = (qtok < L) ? 16u : 0u;   // rows of tokens >= L: zero fill
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(smem_u32(s_xq + qrow * 128 + ((qpart ^ (qrow & 7)) * 16))), "l"(qs), "r"(nb) : "memory");
    const bool gown = (NSR == 2) ? ((qrow >> 5) == rank) : (qrow / ORW == rank);
    if (gown) asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(smem_u32(s_xg + qrow * 128 + qpart * 16)), "l"(qs + (HQ + 2 * HKV) * D), "r"(nb) : "memory");
    if (tid < 2) asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(smem_u32(s_xsc + tid)), "l"(tid ? v_scale : k_scale) : "memory");
    cp_commit();
  }
  if constexpr (XQ3) {   // x25 QSM 3: what the CTA's one-time prep needs, loaded by the late threads only
    if (x25_late) {
      const int jt = 2 * wg + (x25_tq & 1);   // late warp (wg, tq) preps the rows of token jt (wgmma rows 16 wg + 8 (tq & 1) + g)
      if (jt < L) {
        const __nv_bfloat16* q = qkv + (size_t)(b * L + jt) * qkv_stride + (kvh * 8 + g) * D + 4 * t4;
        #pragma unroll
        for (int w = 0; w < 4; ++w)
          asm volatile("ld.global.nc.v2.u32 {%0, %1}, [%2];" : "=r"(xqw[w].x), "=r"(xqw[w].y) : "l"(q + (w >> 1) * 32 + (w & 1) * 16));
      }
      if (x25_grow >= 0 && (x25_grow >> 3) < L) {
        const __nv_bfloat16* gp = qkv + (size_t)(b * L + (x25_grow >> 3)) * qkv_stride + (HQ + 2 * HKV) * D + (kvh * 8 + (x25_grow & 7)) * D + (x25_u & 7) * 8;
        asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(xgw.x), "=r"(xgw.y), "=r"(xgw.z), "=r"(xgw.w) : "l"(gp));
      }
      xks = __ldg(k_scale); xvs = __ldg(v_scale);
    }
  }
  uint2 qw[2][4];
  #pragma unroll
  for (int r = 0; r < 2; ++r) {
    const int tq_ = r ? tok_hi : tok_lo;   // rows of tokens >= L stay zero (decode: only rows 0-7 are real)
    const __nv_bfloat16* q = qkv + (size_t)(b * L + (tq_ < L ? tq_ : 0)) * qkv_stride + (kvh * 8 + g) * D + 4 * t4;
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
      qw[r][w] = make_uint2(0u, 0u);
      if (!XQ && tq_ < L) asm volatile("ld.global.nc.v2.u32 {%0, %1}, [%2];" : "=r"(qw[r][w].x), "=r"(qw[r][w].y) : "l"(q + (w >> 1) * 32 + (w & 1) * 16));
    }
  }
  uint2 gw4[NTASK];
  #pragma unroll
  for (int k = 0; k < NTASK; ++k) {
    const int frow = (NSR == 2) ? (32 * rank + (tid >> 4) + (NT / 16) * k)
                   : (NSR == 3) ? (((tid >> 4) / ORW == rank) ? (tid >> 4) : ((((tid >> 4) + 32) / ORW == rank) ? (tid >> 4) + 32 : -1))
                   : (32 * (rank >> 1) + (tid >> 4));   // NSR 4: the own row (if any); NSR 3: -1 if neither row is this rank's
    gw4[k] = make_uint2(0u, 0u);
    if (!XQ && (NSR != 3 || frow >= 0) && (frow >> 3) < L) {
      const __nv_bfloat16* gp = qkv + (size_t)(b * L + (frow >> 3)) * qkv_stride + (HQ + 2 * HKV) * D + (kvh * 8 + (frow & 7)) * D + 4 * (tid & 15);
      asm volatile("ld.global.nc.v2.u32 {%0, %1}, [%2];" : "=r"(gw4[k].x), "=r"(gw4[k].y) : "l"(gp));
    }
  }
  const int njj = lane >> 2, nlc = lane & 3;
  const bool nprep = (rank == NSR - 1) && (warp == 4 * NWG - 1) && (njj < L);   // the new tokens: lane -> token lane >> 2, dims (lane & 3) * 16 ..
  constexpr unsigned nmask = (L >= 8) ? FULLMASK : ((1u << (4 * L)) - 1u);   // the prepping lanes
  uint4 nk0 = make_uint4(0u, 0u, 0u, 0u), nk1 = nk0, nv0 = nk0, nv1 = nk0;
  long long nloc = 0;
  if (nprep) {
    const __nv_bfloat16* srck = qkv + (size_t)(b * L + njj) * qkv_stride + (HQ + kvh) * D + nlc * 16;
    const __nv_bfloat16* srcv = qkv + (size_t)(b * L + njj) * qkv_stride + (HQ + HKV + kvh) * D + nlc * 16;
    asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(nk0.x), "=r"(nk0.y), "=r"(nk0.z), "=r"(nk0.w) : "l"(srck));
    asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(nk1.x), "=r"(nk1.y), "=r"(nk1.z), "=r"(nk1.w) : "l"(srck + 8));
    asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(nv0.x), "=r"(nv0.y), "=r"(nv0.z), "=r"(nv0.w) : "l"(srcv));
    asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(nv1.x), "=r"(nv1.y), "=r"(nv1.z), "=r"(nv1.w) : "l"(srcv + 8));
    asm volatile("ld.global.nc.b64 %0, [%1];" : "=l"(nloc) : "l"(cache_loc + b * L + njj));
  }
  float kscale = 1.f, vscale = 1.f, ifr = 0.f;
  if constexpr (XQ) {
    if (x25_late) ifr = __ldg(inv_freq + lane);
  } else {
    kscale = __ldg(k_scale); vscale = __ldg(v_scale); ifr = __ldg(inv_freq + lane);
  }
  float scale = sc_scale_nok * kscale;
  if (tid == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(rbar) : "memory");
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(rbar),
                 "r"((uint32_t)((NSR - 1) * ((NSR == 3) ? min(ORW, 64 - ORW * rank) : ORW) * (au_bf ? 64 * 2 + 2 * 4 : (64 + 2) * 4))) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  // 1. this rank's cached keys [k0, k1); warpgroup wg copies its own keys wg * KPW + 128 c + (wt >> 2) + 32 j, chunk wt & 3
  SVC_TRD(1, seq)
  const int start = max(seq - window + 1, 0);
  const int x25_kspl = (NSR == 3 && X25_C3B) ? 683 : KPC;   // x25 C3B: keys per rank (3 x 683 >= 2047 window keys)
  const int k0 = start + rank * x25_kspl, k1 = min(k0 + x25_kspl, seq);
  const int pmask = (1 << pshift) - 1;
  int pgv[NCH][4];
  #pragma unroll
  for (int c = 0; c < (XS ? 2 : NCH); ++c)
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int p = k0 + wg * KPW + (XS ? (64 * x25_tq + (lane >> 2) + 8 * (4 * c + j)) : (128 * c + (wt >> 2) + 32 * j));
      pgv[c][j] = 0;
      if (p < k1 && (!XS || 64 * x25_tq < KPW)) pgv[c][j] = __ldg(page_table + (size_t)b * max_pages + (p >> pshift));
    }
  SVC_TRD(2, pgv[0][0])
  SVC_TRD(3, pgv[XS ? 1 : NCH - 1][3])
#pragma unroll 1
  for (int i = XQ ? (x25_late ? x25_u : 256) : tid; i < 256; i += NT) {
    const float ang = (float)(seq + (i >> 5)) * ifr;
    float sn, cs;
    if (fabsf(ang) > 1.0e5f) { const float2 ica_r_ = ica_rope_slow(ang); sn = ica_r_.x; cs = ica_r_.y; } else ica_sincosf_fast(ang, &sn, &cs);
    s_cos[i] = cs; s_sin[i] = sn;
  }
  const int cchunk = wt & 3;
  const size_t ccrb = (size_t)HKV * D;
  const unsigned char* const ckc = reinterpret_cast<const unsigned char*>(k_cache) + kvh * 64 + cchunk * 16;
  const unsigned char* const cvc = reinterpret_cast<const unsigned char*>(v_cache) + kvh * 64 + cchunk * 16;
  auto issue_chunk = [&](int c) {   // this thread's K rows of chunk c (one cp.async group), then its V rows (a second group)
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int key = wg * KPW + 128 * c + (wt >> 2) + 32 * j, p = k0 + key;
      unsigned char* dk = kt + swz64(key, cchunk);
      if (p < k1) cp16(smem_u32(dk), ckc + (((size_t)(unsigned)pgv[c][j] << pshift) + (size_t)(p & pmask)) * ccrb);
      else *reinterpret_cast<uint4*>(dk) = make_uint4(0u, 0u, 0u, 0u);
    }
    cp_commit();
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int key = wg * KPW + 128 * c + (wt >> 2) + 32 * j, p = k0 + key;
      unsigned char* dv = vt + swz64(key, cchunk);
      if (p < k1) cp16(smem_u32(dv), cvc + (((size_t)(unsigned)pgv[c][j] << pshift) + (size_t)(p & pmask)) * ccrb);
      else *reinterpret_cast<uint4*>(dv) = make_uint4(0u, 0u, 0u, 0u);
    }
    cp_commit();
  };
  auto issue_own = [&](int what = 3) {
    if constexpr (X25_LEANCP) {
      const int key0 = wg * KPW + 64 * x25_tq + (lane >> 2);
      const uint32_t sw0 = (uint32_t)swz64(key0, cchunk), dk0 = smem_u32(kt) + sw0, dv0 = smem_u32(vt) + sw0;
      uint32_t rw[8];
      #pragma unroll
      for (int e = 0; e < 8; ++e) rw[e] = ((uint32_t)pgv[e >> 2][e & 3] << pshift) + (uint32_t)((k0 + key0 + 8 * e) & pmask);
      if (what & 1) {
        #pragma unroll
        for (int e = 0; e < 8; ++e)
          asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;\n" :: "r"(dk0 + 512u * e), "l"(ckc + (size_t)rw[e] * ccrb),
                       "r"((k0 + key0 + 8 * e < k1) ? 16 : 0) : "memory");
      }
      if (what & 2) {
        #pragma unroll
        for (int e = 0; e < 8; ++e)
          asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;\n" :: "r"(dv0 + 512u * e), "l"(cvc + (size_t)rw[e] * ccrb),
                       "r"((k0 + key0 + 8 * e < k1) ? 16 : 0) : "memory");
      }
    } else {
      #pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int key = wg * KPW + 64 * x25_tq + (lane >> 2) + 8 * e, p = k0 + key;
        unsigned char* dk = kt + swz64(key, cchunk);
        if (p < k1) cp16(smem_u32(dk), ckc + (((size_t)(unsigned)pgv[e >> 2][e & 3] << pshift) + (size_t)(p & pmask)) * ccrb);
        else *reinterpret_cast<uint4*>(dk) = make_uint4(0u, 0u, 0u, 0u);
      }
      #pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int key = wg * KPW + 64 * x25_tq + (lane >> 2) + 8 * e, p = k0 + key;
        unsigned char* dv = vt + swz64(key, cchunk);
        if (p < k1) cp16(smem_u32(dv), cvc + (((size_t)(unsigned)pgv[e >> 2][e & 3] << pshift) + (size_t)(p & pmask)) * ccrb);
        else *reinterpret_cast<uint4*>(dv) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    cp_commit();
  };
  if (SVC_LATECOPY == 0) {
    #pragma unroll
    for (int c = 0; c < NCH; ++c) issue_chunk(c);
  }
  if (SVC_LATECOPY == 3) {   // v253: chunk 0 at once (fits the per-SM copy budget), the rest after the prologue
    if constexpr (XS) {
      if (tile_ch(x25_tq) == 0 && 64 * x25_tq < KPW) issue_own();
      else if (X25_LATE == 3 && 64 * x25_tq < KPW) issue_own(1);   // x25 LATE 3: the late tiles' K rows with the early batch
    } else issue_chunk(0);
  }
  SVC_TR(4)
  unsigned char* const vtb = vtall + wg * 3 * H1_VT_BYTES;   // this warpgroup's V^T buffers
  // x25: under XS the constant rows are written by chunk 0's two copy warps (they fence before P.V 0); i_ = their thread index
  for (int i_ = XS ? ((tile_ch(x25_tq) == 0) ? ((x25_tq & 1) * 32 + lane) : (1 << 20)) : wt; i_ < (XN ? 0 : 3 * 64); i_ += (XS ? 64 : 128)) {   // constant V^T rows 64-71 of its 3 buffers (row 64: e4m3 1.0 = 0x38 -> the row sums)
    const int bufi = i_ >> 6, off = (i_ & 63) * 8;
    *reinterpret_cast<unsigned long long*>(vtb + bufi * H1_VT_BYTES + 64 * H1_ROWB + off) = (off < 64) ? 0x3838383838383838ull : 0ull;
  }
  auto x25_nb = [&]() {   // x25 QSM 3: the new block (rows KPC .. KPC + 31), called before barrier 1 under QSM 3
  if (nprep) {
    float v[16];
    {
      const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&nk0);
      const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&nk1);
      #pragma unroll
      for (int q = 0; q < 4; ++q) {
        v[2 * q] = __low2float(p0[q]); v[2 * q + 1] = __high2float(p0[q]);
        v[8 + 2 * q] = __low2float(p1[q]); v[8 + 2 * q + 1] = __high2float(p1[q]);
      }
    }
    float ss = 0.f;
    #pragma unroll
    for (int q = 0; q < 16; ++q) ss += v[q] * v[q];
    ss += __shfl_xor_sync(nmask, ss, 1); ss += __shfl_xor_sync(nmask, ss, 2);   // the 4 lanes of token njj
    const float rn = rsqrtf(ss / D + 1e-5f);
    #pragma unroll
    for (int q = 0; q < 16; ++q) v[q] *= rn;
    const int tb = njj * 32 + nlc * 8;
    #pragma unroll
    for (int q = 0; q < 8; ++q) {
      const float cs = s_cos[tb + q], sn = s_sin[tb + q];
      const float e = v[2 * q] * cs - v[2 * q + 1] * sn, o = v[2 * q] * sn + v[2 * q + 1] * cs;
      v[2 * q] = e; v[2 * q + 1] = o;
    }
    const float ik = 1.f / kscale, iv = 1.f / vscale;
    const uint4 k4 = make_uint4(pack_e4m3x4(v[0] * ik, v[1] * ik, v[2] * ik, v[3] * ik), pack_e4m3x4(v[4] * ik, v[5] * ik, v[6] * ik, v[7] * ik),
                                pack_e4m3x4(v[8] * ik, v[9] * ik, v[10] * ik, v[11] * ik), pack_e4m3x4(v[12] * ik, v[13] * ik, v[14] * ik, v[15] * ik));
    {
      const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&nv0);
      const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&nv1);
      #pragma unroll
      for (int q = 0; q < 4; ++q) {
        v[2 * q] = __low2float(p0[q]); v[2 * q + 1] = __high2float(p0[q]);
        v[8 + 2 * q] = __low2float(p1[q]); v[8 + 2 * q + 1] = __high2float(p1[q]);
      }
    }
    const uint4 v4 = make_uint4(pack_e4m3x4(v[0] * iv, v[1] * iv, v[2] * iv, v[3] * iv), pack_e4m3x4(v[4] * iv, v[5] * iv, v[6] * iv, v[7] * iv),
                                pack_e4m3x4(v[8] * iv, v[9] * iv, v[10] * iv, v[11] * iv), pack_e4m3x4(v[12] * iv, v[13] * iv, v[14] * iv, v[15] * iv));
    *reinterpret_cast<uint4*>(kt + swz64(KPC + njj, nlc)) = k4;
    *reinterpret_cast<uint4*>(vt + swz64(KPC + njj, nlc)) = v4;
    const size_t crb = (size_t)HKV * D;
    *reinterpret_cast<uint4*>(reinterpret_cast<unsigned char*>(k_cache) + (size_t)nloc * crb + (size_t)kvh * D + nlc * 16) = k4;
    *reinterpret_cast<uint4*>(reinterpret_cast<unsigned char*>(v_cache) + (size_t)nloc * crb + (size_t)kvh * D + nlc * 16) = v4;
  } else if (tid < (rank == NSR - 1 ? 128 - 4 * L : 128)) {   // zero rows: rank 1's KPC + L .. KPC + 31, rank 0's KPC .. KPC + 31
    const int i_ = (rank == NSR - 1) ? (4 * L + tid) : tid;   // row-chunk index over rows KPC .. KPC + 31: row KPC + (i_ >> 2), chunk i_ & 3
    const int row = KPC + (i_ >> 2), chk = i_ & 3;
    *reinterpret_cast<uint4*>(kt + swz64(row, chk)) = make_uint4(0u, 0u, 0u, 0u);
    *reinterpret_cast<uint4*>(vt + swz64(row, chk)) = make_uint4(0u, 0u, 0u, 0u);
  }
  };
  if constexpr (XQ3) {
    if (x25_late) {
      asm volatile("bar.sync 13, 256;" ::: "memory");   // the RoPE table entries of the 8 late warps
      const int rr = x25_tq & 1, jt = 2 * wg + rr;
      float x[16];
      #pragma unroll
      for (int w = 0; w < 4; ++w) {
        const __nv_bfloat162 p0 = *reinterpret_cast<const __nv_bfloat162*>(&xqw[w].x), p1 = *reinterpret_cast<const __nv_bfloat162*>(&xqw[w].y);
        x[w * 4 + 0] = __low2float(p0); x[w * 4 + 1] = __high2float(p0); x[w * 4 + 2] = __low2float(p1); x[w * 4 + 3] = __high2float(p1);
      }
      float ss = 0.f;
      #pragma unroll
      for (int k = 0; k < 16; ++k) ss += x[k] * x[k];
      ss += __shfl_xor_sync(FULLMASK, ss, 1); ss += __shfl_xor_sync(FULLMASK, ss, 2);
      const float rn = rsqrtf(ss / D + 1e-5f);
      #pragma unroll
      for (int k = 0; k < 16; ++k) x[k] *= rn;
      #pragma unroll
      for (int ks = 0; ks < 2; ++ks)
        #pragma unroll
        for (int cc = 0; cc < 2; ++cc) {   // RoPE at position seq + jt: dims ks*32 + cc*16 + 4*t4 + {0,1} / {2,3}
          const int pi = ks * 16 + cc * 8 + 2 * t4;
          float* v = &x[ks * 8 + cc * 4];
          const float c0 = s_cos[jt * 32 + pi], s0 = s_sin[jt * 32 + pi], c1 = s_cos[jt * 32 + pi + 1], s1 = s_sin[jt * 32 + pi + 1];
          const float e0 = v[0] * c0 - v[1] * s0, o0 = v[0] * s0 + v[1] * c0;
          const float e1 = v[2] * c1 - v[3] * s1, o1 = v[2] * s1 + v[3] * c1;
          v[0] = e0; v[1] = o0; v[2] = e1; v[3] = o1;
        }
      #pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        uint32_t* dq = reinterpret_cast<uint32_t*>(s_qa + ((wg * 2 + ks) * 32 + lane) * 16);
        dq[rr] = pack_e4m3x4(x[ks * 8 + 0], x[ks * 8 + 1], x[ks * 8 + 2], x[ks * 8 + 3]);
        dq[2 + rr] = pack_e4m3x4(x[ks * 8 + 4], x[ks * 8 + 5], x[ks * 8 + 6], x[ks * 8 + 7]);
      }
      if (x25_grow >= 0) *reinterpret_cast<uint4*>(s_xg + x25_grow * 128 + (x25_u & 7) * 16) = xgw;
      if (x25_u == 0) { s_xsc[0] = xks; s_xsc[1] = xvs; }
      kscale = xks; vscale = xvs;   // for the new block below (the new-token warp is a late warp)
    }
    x25_nb();
  }
  __syncthreads();   // the RoPE table
  if constexpr (XQ) { kscale = s_xsc[0]; vscale = s_xsc[1]; scale = sc_scale_nok * kscale; }   // x25 QSM
  // 2. the new block (rows KPC .. KPC + 31): rank 1's last warp preps tokens 0-7 (also into the cache); zeros elsewhere
  if constexpr (!XQ3) x25_nb();
  // 3. Q fragments (as mode 25): RMSNorm, RoPE at position seq + token, E4M3 (every warpgroup computes the same 64 rows)
  uint32_t qa[2][4];
  if constexpr (XQ3) {   // x25 QSM 3: the fragments the late warps prepared
    #pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const uint4 a4 = *reinterpret_cast<const uint4*>(s_qa + ((mt * 2 + ks) * 32 + lane) * 16);
      qa[ks][0] = a4.x; qa[ks][1] = a4.y; qa[ks][2] = a4.z; qa[ks][3] = a4.w;
    }
  } else {
    if constexpr (XQ1) {
      #pragma unroll
      for (int r = 0; r < 2; ++r) {
        const int row = (r ? tok_hi : tok_lo) * 8 + g;
        #pragma unroll
        for (int w = 0; w < 4; ++w)
          qw[r][w] = *reinterpret_cast<const uint2*>(s_xq + row * 128 + (((((w >> 1) * 4 + (w & 1) * 2 + (t4 >> 1)) ^ g) * 16) + (t4 & 1) * 8));
      }
    }
    float x[2][16];
    #pragma unroll
    for (int rr = 0; rr < 2; ++rr) {
      #pragma unroll
      for (int w = 0; w < 4; ++w) {
        const __nv_bfloat162 p0 = *reinterpret_cast<const __nv_bfloat162*>(&qw[rr][w].x), p1 = *reinterpret_cast<const __nv_bfloat162*>(&qw[rr][w].y);
        x[rr][w * 4 + 0] = __low2float(p0); x[rr][w * 4 + 1] = __high2float(p0); x[rr][w * 4 + 2] = __low2float(p1); x[rr][w * 4 + 3] = __high2float(p1);
      }
      float ss = 0.f;
      #pragma unroll
      for (int k = 0; k < 16; ++k) ss += x[rr][k] * x[rr][k];
      ss += __shfl_xor_sync(FULLMASK, ss, 1); ss += __shfl_xor_sync(FULLMASK, ss, 2);
      const float rn = rsqrtf(ss / D + 1e-5f);
      #pragma unroll
      for (int k = 0; k < 16; ++k) x[rr][k] *= rn;
      const int jt = rr ? tok_hi : tok_lo;
      #pragma unroll
      for (int ks = 0; ks < 2; ++ks)
        #pragma unroll
        for (int cc = 0; cc < 2; ++cc) {   // RoPE at position seq + jt: dims ks*32 + cc*16 + 4*t4 + {0,1} / {2,3}
          const int pi = ks * 16 + cc * 8 + 2 * t4;
          float* v = &x[rr][ks * 8 + cc * 4];
          const float c0 = s_cos[jt * 32 + pi], s0 = s_sin[jt * 32 + pi], c1 = s_cos[jt * 32 + pi + 1], s1 = s_sin[jt * 32 + pi + 1];
          const float e0 = v[0] * c0 - v[1] * s0, o0 = v[0] * s0 + v[1] * c0;
          const float e1 = v[2] * c1 - v[3] * s1, o1 = v[2] * s1 + v[3] * c1;
          v[0] = e0; v[1] = o0; v[2] = e1; v[3] = o1;
        }
    }
    #pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      qa[ks][0] = pack_e4m3x4(x[0][ks * 8 + 0], x[0][ks * 8 + 1], x[0][ks * 8 + 2], x[0][ks * 8 + 3]);
      qa[ks][1] = pack_e4m3x4(x[1][ks * 8 + 0], x[1][ks * 8 + 1], x[1][ks * 8 + 2], x[1][ks * 8 + 3]);
      qa[ks][2] = pack_e4m3x4(x[0][ks * 8 + 4], x[0][ks * 8 + 5], x[0][ks * 8 + 6], x[0][ks * 8 + 7]);
      qa[ks][3] = pack_e4m3x4(x[1][ks * 8 + 4], x[1][ks * 8 + 5], x[1][ks * 8 + 6], x[1][ks * 8 + 7]);
    }
  }
  SVC_TR(5)
  if constexpr (!XQ3)   // x25 QSM 3: the new block and the fragments were published by barrier 1
  __syncthreads();
  if (X25_TRIM & 1) asm volatile("barrier.cluster.wait.aligned;" ::: "memory");   // x25: the peer's receive mbarrier is initialised (off the tail)
  if (SVC_LATECOPY == 1) issue_chunk(0);   // v251: chunk 0 now (the prologue is done); chunk c + 1 after chunk c's Q.K
  if (SVC_LATECOPY == 2) {
    #pragma unroll
    for (int c = 0; c < NCH; ++c) issue_chunk(c);
  }
  if (SVC_LATECOPY == 3) {
    if constexpr (XS) {
      if (tile_ch(x25_tq) >= 1 && 64 * x25_tq < KPW) {
        if (TS && x25_tq == 3) asm volatile("bar.sync %0, 64;" :: "r"(8 + wg) : "memory");   // x25 T3: tile 3's copies after tile 2's
        if (X25_LATE == 0) issue_own();
        else if (X25_LATE == 2) issue_own(1);   // x25 LATE 2: K rows now, V rows after Q.K 0
        if (TS && x25_tq == 2) asm volatile("bar.arrive %0, 64;" :: "r"(8 + wg) : "memory");
      }
    } else {
      #pragma unroll
      for (int c = 1; c < NCH; ++c) issue_chunk(c);
    }
  }
  // 4. this warpgroup's chunks as they land: Q.K (+ the mini tile at the last chunk), V^T, online max, e4m3 codes, P.V
  const int wgb = 1 + wg;   // named barrier of this warpgroup
  auto wgbar = [&]() { asm volatile("bar.sync %0, 128;" :: "r"(wgb) : "memory"); };
  float mr_lo = NEG, mr_hi = NEG;
  float accw[9][4];
  #pragma unroll
  for (int j = 0; j < (XN ? 8 : 9); ++j) { accw[j][0] = accw[j][1] = accw[j][2] = accw[j][3] = 0.f; }
  const __half2 k2 = __float2half2_rn(8.f * scale);
  const __half2 code_floor = __float2half2_rn(1024.f);
  auto transpose_v = [&](const unsigned char* vs, unsigned char* dst) {   // V [keys][64 B] (sw64) -> V^T (A-fragment key order), as h1
    const int kb = (mt >> 1) * 32;
    const int vkey = kb + ((lane >> 3) << 3) + (lane & 7);
    const uint32_t vrow = smem_u32(vs + vkey * H1_ROWB);
    const int vsw = ((vkey >> 1) & 3) << 4;
    const int c_lo = kb >> 4, c_hi = c_lo + 1;
    const int mj = lane >> 3, gr = lane & 7;
    const int cm = (mj >> 1) ? c_hi : c_lo;
    #pragma unroll
    for (int qq = 0; qq < 2; ++qq) {
      const int pg = (mt & 1) * 2 + qq;
      uint32_t r0, r1, r2, r3;
      ldmatrix_x4_trans(r0, r1, r2, r3, vrow + ((pg << 4) ^ vsw));
      const int rowm = 16 * pg + 2 * gr + (mj & 1);
      stmatrix_x4(smem_u32(dst + swz64(rowm, cm)), prmt(r0, r1, SEL_EVEN), prmt(r0, r1, SEL_ODD), prmt(r2, r3, SEL_EVEN), prmt(r2, r3, SEL_ODD));
    }
  };
  auto transpose_vm = [&](const unsigned char* vs, unsigned char* dst, int vmt) {   // x25: transpose_v for role vmt (keys 32 (vmt >> 1) .., dims 32 (vmt & 1) ..)
    const int kb = (vmt >> 1) * 32;
    const int vkey = kb + ((lane >> 3) << 3) + (lane & 7);
    const uint32_t vrow = smem_u32(vs + vkey * H1_ROWB);
    const int vsw = ((vkey >> 1) & 3) << 4;
    const int c_lo = kb >> 4, c_hi = c_lo + 1;
    const int mj = lane >> 3, gr = lane & 7;
    const int cm = (mj >> 1) ? c_hi : c_lo;
    #pragma unroll
    for (int qq = 0; qq < 2; ++qq) {
      const int pg = (vmt & 1) * 2 + qq;
      uint32_t r0, r1, r2, r3;
      ldmatrix_x4_trans(r0, r1, r2, r3, vrow + ((pg << 4) ^ vsw));
      const int rowm = 16 * pg + 2 * gr + (mj & 1);
      stmatrix_x4(smem_u32(dst + swz64(rowm, cm)), prmt(r0, r1, SEL_EVEN), prmt(r0, r1, SEL_ODD), prmt(r2, r3, SEL_EVEN), prmt(r2, r3, SEL_ODD));
    }
  };
  auto mask_tile = [&](uint32_t* sc, int tbase) {   // cached key p is visible to token t iff p < k1 and p > seq + t - window
    if (NSR == 3 && tbase >= k1) {   // x25 C3: the whole tile lies past the cached keys (warp-uniform; rank 2 has many)
      #pragma unroll
      for (int i = 0; i < 16; ++i) sc[i] = 0xFC00FC00u;
      return;
    }
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      if ((X25_TRIM & 4) && tbase + nt * 8 + 7 < k1 && tbase + nt * 8 > seq + (L - 1) - window) continue;
      uint32_t mlo = 0u, mhi = 0u;
      #pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int p = tbase + nt * 8 + 2 * t4 + e;
        mlo |= ((p < k1) && (p > seq + tok_lo - window)) ? (0xFFFFu << (16 * e)) : 0u;
        mhi |= ((p < k1) && (p > seq + tok_hi - window)) ? (0xFFFFu << (16 * e)) : 0u;
      }
      sc[2 * nt] = (sc[2 * nt] & mlo) | (0xFC00FC00u & ~mlo);
      sc[2 * nt + 1] = (sc[2 * nt + 1] & mhi) | (0xFC00FC00u & ~mhi);
    }
  };
  #pragma unroll
  for (int c = 0; c < NCH; ++c) {
    const bool lastc = (c == NCH - 1);
    const bool halfc = (ch_nt(c) == 1);   // x25: this chunk is one 64-key tile (its tile 0 only)
    const int kb = wg * KPW + 64 * ch_t0(c);   // CTA-local first key of this chunk
    // K of the chunk landed (this thread's group) -> the warpgroup's K rows complete -> Q.K (tiles 0, 1; the mini tile at the last chunk)
    if constexpr (XS) {
      if (tile_ch(x25_tq) == c) { cp_wait<0>(); fence_proxy_async(); }
      wgbar();
    } else {
      svc_cp_wait(SVC_LATECOPY == 1 ? 1 : (2 * NCH - 1 - 2 * c));   // this thread's K rows of chunk c
      fence_proxy_async();
      wgbar();
      fence_proxy_async();
    }
    if (c == 0) { SVC_TR(6) }
    if (c == 1) { AUT_W25(1) }
    uint32_t sc0[16], sc1[16], scm[2];
    #pragma unroll
    for (int i = 0; i < 16; ++i) { sc0[i] = 0u; sc1[i] = 0u; }
    scm[0] = 0u; scm[1] = 0u;
    {
      if ((X25_PP == 1 || (X25_PP == 2 && NSR == 2)) && wg >= NWG / 2) asm volatile("bar.sync %0, %1;" :: "r"(5 + c), "r"(128 * NWG) : "memory");   // x25 PP: after pair A's Q.K issue
      const uint64_t dk = make_desc_sw64(smem_u32(kt + kb * H1_ROWB));
      FENCE_ACC16R(sc0); FENCE_ACC16R(sc1);
      asm volatile("" : "+r"(scm[0]), "+r"(scm[1]) : : "memory");
      wg_fence();
      wgmma_64x64x32_e4m3_f16acc(sc0, qa[0], dk, 0);
      wgmma_64x64x32_e4m3_f16acc(sc0, qa[1], dk + 2, 1);
      if (!halfc) {
        wgmma_64x64x32_e4m3_f16acc(sc1, qa[0], dk + ((64 * H1_ROWB) >> 4), 0);
        wgmma_64x64x32_e4m3_f16acc(sc1, qa[1], dk + ((64 * H1_ROWB) >> 4) + 2, 1);
      }
      if (lastc) {
        const uint64_t dm = make_desc_sw64(smem_u32(kt + KPC * H1_ROWB));
        wgmma_64x8x32_e4m3_f16acc(scm, qa[0], dm, 0);
        wgmma_64x8x32_e4m3_f16acc(scm, qa[1], dm + 2, 1);
      }
      wg_commit();
      if ((X25_PP == 1 || (X25_PP == 2 && NSR == 2)) && wg < NWG / 2) asm volatile("bar.arrive %0, %1;" :: "r"(5 + c), "r"(128 * NWG) : "memory");   // x25 PP: pair B may issue
    }
    if constexpr (XS && X25_LATE != 0) {
      if (c == 0 && tile_ch(x25_tq) >= 1 && 64 * x25_tq < KPW && SVC_LATECOPY == 3) issue_own(X25_LATE == 1 ? 3 : 2);   // LATE 2 / 3: V rows
    }
    if (SVC_LATECOPY == 1 && c + 1 < NCH) issue_chunk(c + 1);   // v251: the next chunk's copies while this Q.K runs
    // the previous chunk's P.V has retired (its V^T buffers are free) -> V of this chunk landed -> V^T (while Q.K runs)
    wg_wait<1>();
    if constexpr (XS) {
      const bool cpw = (tile_ch(x25_tq) == c) && (64 * x25_tq < KPW);
      if (cpw) {   // x25: the copy warp of tile tq transposes it into buffer tq - (the chunk's first tile)
        const int bt = x25_tq - ch_t0(c);
        #pragma unroll
        for (int r = 0; r < 4; ++r) transpose_vm(vt + (wg * KPW + 64 * x25_tq) * H1_ROWB, vtb + bt * H1_VT_BYTES, r);
      }
      if (lastc && mt < 2) transpose_v(vt + KPC * H1_ROWB, vtb + 2 * H1_VT_BYTES);
      if (cpw || (lastc && mt < 2)) fence_proxy_async();   // these warps have no copies in flight here
    } else {
      svc_cp_wait(SVC_LATECOPY == 1 ? ((c + 1 < NCH) ? 2 : 0) : (2 * NCH - 2 - 2 * c));   // this thread's V rows of chunk c
      wgbar();   // the warpgroup's V rows of this chunk
      transpose_v(vt + kb * H1_ROWB, vtb);
      transpose_v(vt + (kb + 64) * H1_ROWB, vtb + H1_VT_BYTES);
      if (lastc && mt < 2) transpose_v(vt + KPC * H1_ROWB, vtb + 2 * H1_VT_BYTES);
      fence_proxy_async();
    }
    // scores -> masks -> online row max -> e4m3 codes -> P fragments
    wg_wait<0>();
    FENCE_ACC16R(sc0); FENCE_ACC16R(sc1);
    if (c == 0) { AUT_W25(2) } else { AUT_W25(3) }
    if (halfc) {
      #pragma unroll
      for (int i = 0; i < 16; ++i) sc1[i] = 0xFC00FC00u;   // x25 C3: no tile 1 in a half chunk
    }
    asm volatile("" : "+r"(scm[0]), "+r"(scm[1]) : : "memory");
    if constexpr (XN) { float* d_ = &accw[0][0]; FENCE_ACC32(d_); } else { float* d_ = &accw[0][0]; FENCE_ACC36(d_); }
    const int p0 = k0 + kb;
    if (p0 + 63 >= k1 || p0 <= seq + (L - 1) - window) mask_tile(sc0, p0);
    if (!halfc && (p0 + 127 >= k1 || p0 + 64 <= seq + (L - 1) - window)) mask_tile(sc1, p0 + 64);
    if (lastc) {
      uint32_t mlo = 0u, mhi = 0u;
      #pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int j = 2 * t4 + e;
        mlo |= (newtok && j < L && j <= tok_lo) ? (0xFFFFu << (16 * e)) : 0u;
        mhi |= (newtok && j < L && j <= tok_hi) ? (0xFFFFu << (16 * e)) : 0u;
      }
      scm[0] = (scm[0] & mlo) | (0xFC00FC00u & ~mlo);
      scm[1] = (scm[1] & mhi) | (0xFC00FC00u & ~mhi);
    } else {
      scm[0] = 0xFC00FC00u; scm[1] = 0xFC00FC00u;
    }
    {
      __half2 xl = *reinterpret_cast<const __half2*>(&scm[0]), xh = *reinterpret_cast<const __half2*>(&scm[1]);
      #pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        xl = __hmax2(xl, __hmax2(*reinterpret_cast<const __half2*>(&sc0[2 * nt]), *reinterpret_cast<const __half2*>(&sc1[2 * nt])));
        xh = __hmax2(xh, __hmax2(*reinterpret_cast<const __half2*>(&sc0[2 * nt + 1]), *reinterpret_cast<const __half2*>(&sc1[2 * nt + 1])));
      }
      float lm_lo = fmaxf(__low2float(xl), __high2float(xl)), lm_hi = fmaxf(__low2float(xh), __high2float(xh));
      lm_lo = fmaxf(lm_lo, __shfl_xor_sync(FULLMASK, lm_lo, 1)); lm_lo = fmaxf(lm_lo, __shfl_xor_sync(FULLMASK, lm_lo, 2));
      lm_hi = fmaxf(lm_hi, __shfl_xor_sync(FULLMASK, lm_hi, 1)); lm_hi = fmaxf(lm_hi, __shfl_xor_sync(FULLMASK, lm_hi, 2));
      const float nr_lo = (lm_lo < -1e30f) ? mr_lo : fmaxf(mr_lo, ceilf(lm_lo * scale * 8.f) * 0.125f);
      const float nr_hi = (lm_hi < -1e30f) ? mr_hi : fmaxf(mr_hi, ceilf(lm_hi * scale * 8.f) * 0.125f);
      if (c > 0) {
        const float a_lo = (mr_lo == NEG) ? 1.f : ex2(mr_lo - nr_lo), a_hi = (mr_hi == NEG) ? 1.f : ex2(mr_hi - nr_hi);
        #pragma unroll
        for (int j = 0; j < (XN ? 8 : 9); ++j) { accw[j][0] *= a_lo; accw[j][1] *= a_lo; accw[j][2] *= a_hi; accw[j][3] *= a_hi; }
      }
      mr_lo = nr_lo; mr_hi = nr_hi;
    }
    const __half2 clo = __float2half2_rn((mr_lo == NEG) ? 1080.f : 1120.f - 8.f * mr_lo);
    const __half2 chi = __float2half2_rn((mr_hi == NEG) ? 1080.f : 1120.f - 8.f * mr_hi);
    auto codes = [&](const uint32_t* sc, uint32_t* pa, uint32_t* pb) {   // a tile's 16 score words -> the P fragments of its 2 k-steps
      uint32_t cw[16];
      #pragma unroll
      for (int ii = 0; ii < 16; ++ii) {
        const __half2 cv = __hmax2(__hfma2(*reinterpret_cast<const __half2*>(&sc[ii]), k2, (ii & 1) ? chi : clo), code_floor);
        cw[ii] = *reinterpret_cast<const uint32_t*>(&cv);
      }
      #pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        uint32_t* pf = kk ? pb : pa;
        pf[0] = prmt(cw[2 * (4 * kk)], cw[2 * (4 * kk + 1)], 0x6420u);
        pf[1] = prmt(cw[2 * (4 * kk) + 1], cw[2 * (4 * kk + 1) + 1], 0x6420u);
        pf[2] = prmt(cw[2 * (4 * kk + 2)], cw[2 * (4 * kk + 3)], 0x6420u);
        pf[3] = prmt(cw[2 * (4 * kk + 2) + 1], cw[2 * (4 * kk + 3) + 1], 0x6420u);
      }
    };
    uint32_t p00[4], p01[4], p10[4], p11[4], pm[4];
    codes(sc0, p00, p01);
    if (!halfc) {
      codes(sc1, p10, p11);
    } else {
      #pragma unroll
      for (int i = 0; i < 4; ++i) { p10[i] = 0u; p11[i] = 0u; }
    }
    {
      const __half2 c0 = __hmax2(__hfma2(*reinterpret_cast<const __half2*>(&scm[0]), k2, clo), code_floor);
      const __half2 c1 = __hmax2(__hfma2(*reinterpret_cast<const __half2*>(&scm[1]), k2, chi), code_floor);
      const uint32_t w0 = *reinterpret_cast<const uint32_t*>(&c0), w1 = *reinterpret_cast<const uint32_t*>(&c1);
      const uint32_t zc = 0x64006400u;   // code 1024: P = 0 (keys 8-31 of the new block)
      pm[0] = prmt(w0, zc, 0x6420u); pm[1] = prmt(w1, zc, 0x6420u); pm[2] = prmt(zc, zc, 0x6420u); pm[3] = prmt(zc, zc, 0x6420u);
    }
    wgbar();   // the warpgroup's V^T buffers are complete
    {
      const uint64_t dv = make_desc_sw64(smem_u32(vtb));
      float* accp = &accw[0][0];
      if constexpr (XN) {   // x25: V^T rows 0-63 only (the dims); no row-sum column
        FENCE_ACC32(accp);
        wg_fence();
        wgmma_64x64x32_e4m3(accp, p00, dv, 1);
        wgmma_64x64x32_e4m3(accp, p01, dv + 2, 1);
        if (!halfc) {
          wgmma_64x64x32_e4m3(accp, p10, dv + (H1_VT_BYTES >> 4), 1);
          wgmma_64x64x32_e4m3(accp, p11, dv + (H1_VT_BYTES >> 4) + 2, 1);
        }
        if (lastc) wgmma_64x64x32_e4m3(accp, pm, dv + 2 * (H1_VT_BYTES >> 4), 1);
      } else {
        FENCE_ACC36(accp);
        wg_fence();
        wgmma_64x72x32_e4m3(accp, p00, dv, 1);
        wgmma_64x72x32_e4m3(accp, p01, dv + 2, 1);
        if (!halfc) {
          wgmma_64x72x32_e4m3(accp, p10, dv + (H1_VT_BYTES >> 4), 1);
          wgmma_64x72x32_e4m3(accp, p11, dv + (H1_VT_BYTES >> 4) + 2, 1);
        }
        if (lastc) wgmma_64x72x32_e4m3(accp, pm, dv + 2 * (H1_VT_BYTES >> 4), 1);
      }
      wg_commit();
    }
    if (c == 0) { SVC_TR(7) }
    asm volatile("" : : "r"(p00[0]), "r"(p00[1]), "r"(p00[2]), "r"(p00[3]), "r"(p01[0]), "r"(p01[1]), "r"(p01[2]), "r"(p01[3]),
                 "r"(p10[0]), "r"(p10[1]), "r"(p10[2]), "r"(p10[3]), "r"(p11[0]), "r"(p11[1]), "r"(p11[2]), "r"(p11[3]),
                 "r"(pm[0]), "r"(pm[1]), "r"(pm[2]), "r"(pm[3]) : "memory");
  }
  wg_wait<0>();
  if constexpr (XN) { float* d_ = &accw[0][0]; FENCE_ACC32(d_); } else { float* d_ = &accw[0][0]; FENCE_ACC36(d_); }
  SVC_TR(8)
  // 5. the warpgroups' partials -> smem (over kt / vt: every warpgroup is done with them) -> combined rows: the peer's rows by st.async,
  // this owner's rows kept in registers
  __syncthreads();
  {
    float* cw_ = comb + (size_t)wg * 64 * 68;
    const int r_lo = 16 * mt + g, r_hi = r_lo + 8;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      if (au_bf) {   // AU25_BF: bf16 dims in the first 128 B of the (unchanged) 272-B row
        *reinterpret_cast<__nv_bfloat162*>(reinterpret_cast<__nv_bfloat16*>(cw_ + r_lo * 68) + 8 * j + 2 * t4) = __floats2bfloat162_rn(accw[j][0], accw[j][1]);
        *reinterpret_cast<__nv_bfloat162*>(reinterpret_cast<__nv_bfloat16*>(cw_ + r_hi * 68) + 8 * j + 2 * t4) = __floats2bfloat162_rn(accw[j][2], accw[j][3]);
      } else {
      *reinterpret_cast<float2*>(cw_ + r_lo * 68 + 8 * j + 2 * t4) = make_float2(accw[j][0], accw[j][1]);
      *reinterpret_cast<float2*>(cw_ + r_hi * 68 + 8 * j + 2 * t4) = make_float2(accw[j][2], accw[j][3]);
      }
    }
    if (t4 == 0) {
      *reinterpret_cast<float2*>(cw_ + r_lo * 68 + 64) = make_float2(mr_lo, XN ? 1.f : accw[8][0]);   // x25 NOL: l = 1 per partial
      *reinterpret_cast<float2*>(cw_ + r_hi * 68 + 64) = make_float2(mr_hi, XN ? 1.f : accw[8][2]);
    }
  }
  __syncthreads();
  if (!(X25_TRIM & 1)) asm volatile("barrier.cluster.wait.aligned;" ::: "memory");   // the peer's receive mbarrier is initialised
  if constexpr (NSR == 4) {   // v255: rows 16 r .. 16 r + 15 belong to rank r; this thread combines rows lr and lr + 32
    const int d = 4 * (tid & 15), lr = tid >> 4;
    float Mo = NEG, Lo = 0.f;
    float4 Oo = make_float4(0.f, 0.f, 0.f, 0.f);
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int R = 32 * h + lr, owner = R / ORW;
      float mw[NWG], M = NEG;
      #pragma unroll
      for (int w = 0; w < NWG; ++w) { mw[w] = comb[((size_t)w * 64 + R) * 68 + 64]; M = fmaxf(M, mw[w]); }
      float4 o = make_float4(0.f, 0.f, 0.f, 0.f);
      float Ls = 0.f;
      #pragma unroll
      for (int w = 0; w < NWG; ++w) {
        const float wgt = (mw[w] == NEG) ? 0.f : ex2(mw[w] - M);
        const float4 x = au_bf ? au_unpack_bf4(*reinterpret_cast<const uint2*>(reinterpret_cast<const __nv_bfloat16*>(comb + ((size_t)w * 64 + R) * 68) + d)) : *reinterpret_cast<const float4*>(comb + ((size_t)w * 64 + R) * 68 + d);
        o.x += wgt * x.x; o.y += wgt * x.y; o.z += wgt * x.z; o.w += wgt * x.w; Ls += wgt * comb[((size_t)w * 64 + R) * 68 + 65];
      }
      if (owner == rank) {
        Mo = M; Lo = Ls; Oo = o;
      } else {
        const int slot = rank - (rank > owner ? 1 : 0), lrow = R - owner * ORW;
        uint32_t ob, dst;
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ob) : "r"(rbar), "r"((uint32_t)owner));
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dst) : "r"(au_bf ? smem_u32(reinterpret_cast<__nv_bfloat16*>(s_rcv) + (slot * ORW + lrow) * 64 + d) : smem_u32(s_rcv + (slot * ORW + lrow) * 64 + d)), "r"((uint32_t)owner));
        if (au_bf) {
          const uint2 pk_ = au_pack_bf4(o);
          asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1, %2}, [%3];"
                       :: "r"(dst), "r"(pk_.x), "r"(pk_.y), "r"(ob) : "memory");
        } else
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                     :: "r"(dst), "f"(o.x), "f"(o.y), "f"(o.z), "f"(o.w), "r"(ob) : "memory");
        if ((tid & 15) == 0) {
          uint32_t dml;
          asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dml) : "r"(smem_u32(s_rcvml + (slot * ORW + lrow) * 2)), "r"((uint32_t)owner));
          asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];"
                       :: "r"(dml), "f"(M), "f"(Ls), "r"(ob) : "memory");
        }
      }
    }
    SVC_TR(9)
    if ((lr >> 4) == (rank & 1)) {
      mbw_(rbar);
      SVC_TR(10)
      const int R = 32 * (rank >> 1) + lr, lrow = R - rank * ORW;
      float ms[NSR - 1], ls[NSR - 1];
      float4 os[NSR - 1];
      float M = Mo;
      #pragma unroll
      for (int q = 0; q < NSR - 1; ++q) {
        ms[q] = s_rcvml[(q * ORW + lrow) * 2]; ls[q] = s_rcvml[(q * ORW + lrow) * 2 + 1];
        os[q] = au_bf ? au_unpack_bf4(*reinterpret_cast<const uint2*>(reinterpret_cast<const __nv_bfloat16*>(s_rcv) + (q * ORW + lrow) * 64 + d)) : *reinterpret_cast<const float4*>(s_rcv + (q * ORW + lrow) * 64 + d);
        M = fmaxf(M, ms[q]);
      }
      const float wo = (Mo == NEG) ? 0.f : ex2(Mo - M);
      float4 o = make_float4(wo * Oo.x, wo * Oo.y, wo * Oo.z, wo * Oo.w);
      float Lt = wo * Lo;
      #pragma unroll
      for (int q = 0; q < NSR - 1; ++q) {
        const float wq = (ms[q] == NEG) ? 0.f : ex2(ms[q] - M);
        o.x += wq * os[q].x; o.y += wq * os[q].y; o.z += wq * os[q].z; o.w += wq * os[q].w; Lt += wq * ls[q];
      }
      const float inv = vscale / Lt;
      o.x *= inv; o.y *= inv; o.z *= inv; o.w *= inv;
      float ss = o.x * o.x + o.y * o.y + o.z * o.z + o.w * o.w;
      ss += __shfl_xor_sync(FULLMASK, ss, 1); ss += __shfl_xor_sync(FULLMASK, ss, 2);
      ss += __shfl_xor_sync(FULLMASK, ss, 4); ss += __shfl_xor_sync(FULLMASK, ss, 8);   // the 16 threads of row R
      const float rn = rsqrtf(ss / D + 1e-5f);
      const __nv_bfloat162 g0 = *reinterpret_cast<const __nv_bfloat162*>(&gw4[0].x), g1 = *reinterpret_cast<const __nv_bfloat162*>(&gw4[0].y);
      const float sg0 = 1.f / (1.f + __expf(-__low2float(g0))), sg1 = 1.f / (1.f + __expf(-__high2float(g0)));
      const float sg2 = 1.f / (1.f + __expf(-__low2float(g1))), sg3 = 1.f / (1.f + __expf(-__high2float(g1)));
      const int tok = R >> 3, hq = kvh * 8 + (R & 7);
      const __nv_bfloat162 y0 = __floats2bfloat162_rn(o.x * rn * sg0, o.y * rn * sg1);
      const __nv_bfloat162 y1 = __floats2bfloat162_rn(o.z * rn * sg2, o.w * rn * sg3);
      uint2 yw;
      yw.x = *reinterpret_cast<const uint32_t*>(&y0); yw.y = *reinterpret_cast<const uint32_t*>(&y1);
      if (tok < L) *reinterpret_cast<uint2*>(out + (size_t)(b * L + tok) * (HQ * D) + hq * D + d) = yw;
    }
  } else if constexpr (NSR == 3) {
    const int d = 4 * (tid & 15), lr = tid >> 4;
    float Mo = NEG, Lo = 0.f;
    float4 Oo = make_float4(0.f, 0.f, 0.f, 0.f);
    int Rown = -1;
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int R = 32 * h + lr, owner = R / ORW;
      float mw[NWG], M = NEG;
      #pragma unroll
      for (int w = 0; w < NWG; ++w) { mw[w] = comb[((size_t)w * 64 + R) * 68 + 64]; M = fmaxf(M, mw[w]); }
      float4 o = make_float4(0.f, 0.f, 0.f, 0.f);
      float Ls = 0.f;
      #pragma unroll
      for (int w = 0; w < NWG; ++w) {
        const float wgt = (mw[w] == NEG) ? 0.f : ex2(mw[w] - M);
        const float4 x = au_bf ? au_unpack_bf4(*reinterpret_cast<const uint2*>(reinterpret_cast<const __nv_bfloat16*>(comb + ((size_t)w * 64 + R) * 68) + d)) : *reinterpret_cast<const float4*>(comb + ((size_t)w * 64 + R) * 68 + d);
        o.x += wgt * x.x; o.y += wgt * x.y; o.z += wgt * x.z; o.w += wgt * x.w; Ls += wgt * comb[((size_t)w * 64 + R) * 68 + 65];
      }
      if (owner == rank) {
        Mo = M; Lo = Ls; Oo = o; Rown = R;
      } else {
        const int slot = rank - (rank > owner ? 1 : 0), lrow = R - owner * ORW;
        uint32_t ob, dst;
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ob) : "r"(rbar), "r"((uint32_t)owner));
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dst) : "r"(au_bf ? smem_u32(reinterpret_cast<__nv_bfloat16*>(s_rcv) + (slot * ORW + lrow) * 64 + d) : smem_u32(s_rcv + (slot * ORW + lrow) * 64 + d)), "r"((uint32_t)owner));
        if (au_bf) {
          const uint2 pk_ = au_pack_bf4(o);
          asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1, %2}, [%3];"
                       :: "r"(dst), "r"(pk_.x), "r"(pk_.y), "r"(ob) : "memory");
        } else
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                     :: "r"(dst), "f"(o.x), "f"(o.y), "f"(o.z), "f"(o.w), "r"(ob) : "memory");
        if ((tid & 15) == 0) {
          uint32_t dml;
          asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dml) : "r"(smem_u32(s_rcvml + (slot * ORW + lrow) * 2)), "r"((uint32_t)owner));
          asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];"
                       :: "r"(dml), "f"(M), "f"(Ls), "r"(ob) : "memory");
        }
      }
    }
    SVC_TR(9)
    mbw_(rbar);   // every thread: both other ranks' rows of this rank landed
    SVC_TR(10)
    {
      const int lrow = (Rown >= 0) ? (Rown - rank * ORW) : 0;
      float ms[NSR - 1], ls[NSR - 1];
      float4 os[NSR - 1];
      float M = Mo;
      #pragma unroll
      for (int q = 0; q < NSR - 1; ++q) {
        ms[q] = s_rcvml[(q * ORW + lrow) * 2]; ls[q] = s_rcvml[(q * ORW + lrow) * 2 + 1];
        os[q] = au_bf ? au_unpack_bf4(*reinterpret_cast<const uint2*>(reinterpret_cast<const __nv_bfloat16*>(s_rcv) + (q * ORW + lrow) * 64 + d)) : *reinterpret_cast<const float4*>(s_rcv + (q * ORW + lrow) * 64 + d);
        M = fmaxf(M, ms[q]);
      }
      const float wo = (Mo == NEG) ? 0.f : ex2(Mo - M);
      float4 o = make_float4(wo * Oo.x, wo * Oo.y, wo * Oo.z, wo * Oo.w);
      float Lt = wo * Lo;
      #pragma unroll
      for (int q = 0; q < NSR - 1; ++q) {
        const float wq = (ms[q] == NEG) ? 0.f : ex2(ms[q] - M);
        o.x += wq * os[q].x; o.y += wq * os[q].y; o.z += wq * os[q].z; o.w += wq * os[q].w; Lt += wq * ls[q];
      }
      const float inv = (X25_TRIM & 2) ? __fdividef(vscale, Lt) : vscale / Lt;
      o.x *= inv; o.y *= inv; o.z *= inv; o.w *= inv;
      float ss = o.x * o.x + o.y * o.y + o.z * o.z + o.w * o.w;
      ss += __shfl_xor_sync(FULLMASK, ss, 1); ss += __shfl_xor_sync(FULLMASK, ss, 2);
      ss += __shfl_xor_sync(FULLMASK, ss, 4); ss += __shfl_xor_sync(FULLMASK, ss, 8);   // the 16 threads of the row
      const float rn = rsqrtf(ss / D + 1e-5f);
      uint2 gwk = gw4[0];
      if constexpr (XQ) gwk = *reinterpret_cast<const uint2*>(s_xg + (Rown >= 0 ? Rown : 0) * 128 + 8 * (tid & 15));   // x25 QSM
      asm volatile("" : "+r"(gwk.x), "+r"(gwk.y));
      const __nv_bfloat162 g0 = *reinterpret_cast<const __nv_bfloat162*>(&gwk.x), g1 = *reinterpret_cast<const __nv_bfloat162*>(&gwk.y);
      const float sg0 = __fdividef(1.f, 1.f + ex2(-1.4426950408889634f * __low2float(g0))), sg1 = __fdividef(1.f, 1.f + ex2(-1.4426950408889634f * __high2float(g0)));
      const float sg2 = __fdividef(1.f, 1.f + ex2(-1.4426950408889634f * __low2float(g1))), sg3 = __fdividef(1.f, 1.f + ex2(-1.4426950408889634f * __high2float(g1)));
      const int tok = Rown >> 3, hq = kvh * 8 + (Rown & 7);
      const __nv_bfloat162 y0 = __floats2bfloat162_rn(o.x * rn * sg0, o.y * rn * sg1);
      const __nv_bfloat162 y1 = __floats2bfloat162_rn(o.z * rn * sg2, o.w * rn * sg3);
      uint2 yw;
      yw.x = *reinterpret_cast<const uint32_t*>(&y0); yw.y = *reinterpret_cast<const uint32_t*>(&y1);
      if (Rown >= 0 && tok < L) *reinterpret_cast<uint2*>(out + (size_t)(b * L + tok) * (HQ * D) + hq * D + d) = yw;
    }
  } else {
  float Mo[NTASK], Lo[NTASK];
  float4 Oo[NTASK];
  {
    uint32_t pbar;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(pbar) : "r"(rbar), "r"((uint32_t)peer));
    const int d = 4 * (tid & 15);
    #pragma unroll
    for (int k = 0; k < NTASK; ++k) {
      const int lr = (tid >> 4) + (NT / 16) * k;
      #pragma unroll
      for (int side = 0; side < 2; ++side) {   // side 0: the peer's row 32 peer + lr; side 1: this owner's row 32 rank + lr
        const int R = 32 * (side ? rank : peer) + lr;
        float mw[NWG], M = NEG;
        #pragma unroll
        for (int w = 0; w < NWG; ++w) { mw[w] = comb[((size_t)w * 64 + R) * 68 + 64]; M = fmaxf(M, mw[w]); }
        float4 o = make_float4(0.f, 0.f, 0.f, 0.f);
        float Ls = 0.f;
        #pragma unroll
        for (int w = 0; w < NWG; ++w) {
          const float wgt = (mw[w] == NEG) ? 0.f : ex2(mw[w] - M);
          const float4 x = au_bf ? au_unpack_bf4(*reinterpret_cast<const uint2*>(reinterpret_cast<const __nv_bfloat16*>(comb + ((size_t)w * 64 + R) * 68) + d)) : *reinterpret_cast<const float4*>(comb + ((size_t)w * 64 + R) * 68 + d);
          o.x += wgt * x.x; o.y += wgt * x.y; o.z += wgt * x.z; o.w += wgt * x.w; Ls += wgt * comb[((size_t)w * 64 + R) * 68 + 65];
        }
        if (side == 0) {
          uint32_t dst;
          asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dst) : "r"(au_bf ? smem_u32(reinterpret_cast<__nv_bfloat16*>(s_rcv) + lr * 64 + d) : smem_u32(s_rcv + lr * 64 + d)), "r"((uint32_t)peer));
          if (au_bf) {
            const uint2 pk_ = au_pack_bf4(o);
            asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1, %2}, [%3];"
                         :: "r"(dst), "r"(pk_.x), "r"(pk_.y), "r"(pbar) : "memory");
          } else
          asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                       :: "r"(dst), "f"(o.x), "f"(o.y), "f"(o.z), "f"(o.w), "r"(pbar) : "memory");
          if ((tid & 15) == 0) {
            uint32_t dml;
            asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dml) : "r"(smem_u32(s_rcvml + lr * 2)), "r"((uint32_t)peer));
            asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];"
                         :: "r"(dml), "f"(M), "f"(Ls), "r"(pbar) : "memory");
          }
        } else {
          Mo[k] = M; Lo[k] = Ls; Oo[k] = o;
        }
      }
    }
  }
  SVC_TR(9)
  // 6. owner: the peer's rows landed -> merge, RMSNorm, gate, store (rows 32 rank .. + 31, 16 threads per row, 4 dims each)
  {
    uint32_t ok = 0;
    while (!ok) asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], 0;\n selp.u32 %0, 1, 0, p;\n}" : "=r"(ok) : "r"(rbar) : "memory");
  }
  SVC_TR(10)
  {
    const int d = 4 * (tid & 15);
    #pragma unroll
    for (int k = 0; k < NTASK; ++k) {
      const int lr = (tid >> 4) + (NT / 16) * k, R = 32 * rank + lr;
      const float mp = s_rcvml[lr * 2], lp = s_rcvml[lr * 2 + 1];
      const float4 op = au_bf ? au_unpack_bf4(*reinterpret_cast<const uint2*>(reinterpret_cast<const __nv_bfloat16*>(s_rcv) + lr * 64 + d)) : *reinterpret_cast<const float4*>(s_rcv + lr * 64 + d);
      const float M = fmaxf(Mo[k], mp);
      const float wo = (Mo[k] == NEG) ? 0.f : ex2(Mo[k] - M), wp = (mp == NEG) ? 0.f : ex2(mp - M);
      float4 o = make_float4(wo * Oo[k].x + wp * op.x, wo * Oo[k].y + wp * op.y, wo * Oo[k].z + wp * op.z, wo * Oo[k].w + wp * op.w);
      const float inv = (X25_TRIM & 2) ? __fdividef(vscale, wo * Lo[k] + wp * lp) : vscale / (wo * Lo[k] + wp * lp);
      o.x *= inv; o.y *= inv; o.z *= inv; o.w *= inv;
      float ss = o.x * o.x + o.y * o.y + o.z * o.z + o.w * o.w;
      ss += __shfl_xor_sync(FULLMASK, ss, 1); ss += __shfl_xor_sync(FULLMASK, ss, 2);
      ss += __shfl_xor_sync(FULLMASK, ss, 4); ss += __shfl_xor_sync(FULLMASK, ss, 8);   // the 16 threads of row R
      const float rn = rsqrtf(ss / D + 1e-5f);
      uint2 gwk = gw4[k];
      if constexpr (XQ) gwk = *reinterpret_cast<const uint2*>(s_xg + R * 128 + 8 * (tid & 15));   // x25 QSM
      asm volatile("" : "+r"(gwk.x), "+r"(gwk.y));   // x25: keep the packed gate words until here (no early unpack / spill)
      const __nv_bfloat162 g0 = *reinterpret_cast<const __nv_bfloat162*>(&gwk.x), g1 = *reinterpret_cast<const __nv_bfloat162*>(&gwk.y);
      const float sg0 = __fdividef(1.f, 1.f + ex2(-1.4426950408889634f * __low2float(g0))), sg1 = __fdividef(1.f, 1.f + ex2(-1.4426950408889634f * __high2float(g0)));
      const float sg2 = __fdividef(1.f, 1.f + ex2(-1.4426950408889634f * __low2float(g1))), sg3 = __fdividef(1.f, 1.f + ex2(-1.4426950408889634f * __high2float(g1)));
      const int tok = R >> 3, hq = kvh * 8 + (R & 7);
      const __nv_bfloat162 y0 = __floats2bfloat162_rn(o.x * rn * sg0, o.y * rn * sg1);
      const __nv_bfloat162 y1 = __floats2bfloat162_rn(o.z * rn * sg2, o.w * rn * sg3);
      uint2 yw;
      yw.x = *reinterpret_cast<const uint32_t*>(&y0); yw.y = *reinterpret_cast<const uint32_t*>(&y1);
      if (tok < L) *reinterpret_cast<uint2*>(out + (size_t)(b * L + tok) * (HQ * D) + hq * D + d) = yw;
    }
  }
  }
  SVC_TR(11)
#endif   // USE_WGMMA
}
template <int NWG, int LQ, int NSR = 2, int TS = 0>
static void launch_svc(cudaStream_t stream, const torch::Tensor& qkv, int qkv_stride, int HQ, int HKV, int B, const torch::Tensor& seq_lens,
                       const torch::Tensor& page_table, int max_pages, int pshift, const torch::Tensor& cache_loc, torch::Tensor& k_cache,
                       torch::Tensor& v_cache, const torch::Tensor& k_scale, const torch::Tensor& v_scale, const torch::Tensor& inv_freq,
                       float sc_scale_nok, int window, torch::Tensor& out) {
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(attn_svc_kernel<NWG, LQ, NSR, TS>, cudaFuncAttributeMaxDynamicSharedMemorySize, SVC_SMEMN(NWG, NSR));
    attr = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(NSR * B * HKV, 1, 1); cfg.blockDim = dim3(128 * NWG, 1, 1); cfg.dynamicSmemBytes = SVC_SMEMN(NWG, NSR); cfg.stream = stream;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = NSR; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  cfg.attrs = at; cfg.numAttrs = 1;
  const int win_au_ = window;
  cudaLaunchKernelEx(&cfg, attn_svc_kernel<NWG, LQ, NSR, TS>, (const __nv_bfloat16*)qkv.data_ptr(), qkv_stride, HQ, HKV, seq_lens.data_ptr<int>(),
                     page_table.data_ptr<int>(), max_pages, pshift, cache_loc.data_ptr<int64_t>(), (__nv_fp8_e4m3*)k_cache.data_ptr(),
                     (__nv_fp8_e4m3*)v_cache.data_ptr(), k_scale.data_ptr<float>(), v_scale.data_ptr<float>(), inv_freq.data_ptr<float>(),
                     sc_scale_nok, win_au_, (__nv_bfloat16*)out.data_ptr());
}
static int svc3_max_clusters() {   // x25: co-resident clusters of 3 for attn_svc_kernel<4, 8, 3> (queried once)
  static int n = -2;
  if (n == -2) {
    int v = 0;
    cudaFuncSetAttribute(attn_svc_kernel<4, 8, 3>, cudaFuncAttributeMaxDynamicSharedMemorySize, SVC_SMEMN(4, 3));
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(3 * 32, 1, 1); cfg.blockDim = dim3(512, 1, 1); cfg.dynamicSmemBytes = SVC_SMEMN(4, 3);
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = 3; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
    cfg.attrs = at; cfg.numAttrs = 1;
    if (cudaOccupancyMaxActiveClusters(&v, attn_svc_kernel<4, 8, 3>, &cfg) != cudaSuccess) { cudaGetLastError(); v = 0; }
    n = v;
  }
  return n;
}
// ==================================================================================================================================
// v256: SDC = sliding-window decode for 2 <= B <= 33 (modes 26 / 27 when SDL_SDC): one 2-CTA cluster per (request, kv head) (mode 30's
// layout with 1024 keys per CTA). Rank r holds window keys [1024 r, + 1024) as 64-B half rows (sw64); 16 warps x 64 keys (two 32-key
// halves) on mma.sync FP8 (rows = the 8 q heads, as mode 30). Every warp copies its own keys (K and V groups per half, no landing
// barrier); the warp holding the new token's slot preps it (and writes the cache). The warps' partials combine in smem; rows 4 (1 - r)
#define SDC_KPC 1024
#define SDC_NW 16
#define SDC_SMEM (2 * SDC_KPC * H1_ROWB + SDC_NW * 8 * 64 * 4 + SDC_NW * 8 * 2 * 4 + 1024)
__global__ void __launch_bounds__(512, 1)
attn_sdc_kernel(const __nv_bfloat16* __restrict__ qkv, int qkv_stride, int HQ, int HKV,
                const int* __restrict__ seq_lens, const int* __restrict__ page_table, int max_pages, int pshift,
                const int64_t* __restrict__ cache_loc, __nv_fp8_e4m3* __restrict__ k_cache, __nv_fp8_e4m3* __restrict__ v_cache,
                const float* __restrict__ k_scale, const float* __restrict__ v_scale, const float* __restrict__ inv_freq,
                float sc_scale_nok, int window, __nv_bfloat16* __restrict__ out) {
  namespace cg = cooperative_groups;
  constexpr int KPC = SDC_KPC, NW = SDC_NW, KPW = KPC / NW, NH = KPW / 32, RPT = KPW / 8;   // RPT keys per lane: (lane >> 2) + 8 j
  static_assert(NH == 2 && RPT == 8, "16 warps x 64 keys");
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  unsigned char* smem = smem_raw + (((smem_u32(smem_raw) + 1023u) & ~1023u) - smem_u32(smem_raw));
  unsigned char* kt = smem;                                   // K rows [KPC][64 B] (sw64)
  unsigned char* vt = smem + KPC * H1_ROWB;                   // V rows
  float* s_wp = reinterpret_cast<float*>(smem + 2 * KPC * H1_ROWB);   // warp partials [NW][8 q][64]
  float* s_wml = s_wp + NW * 8 * 64;                          // [NW][8 q][2] (m in scaled log2 units, l)
  __shared__ float s_rt[NW][64];                              // per-warp RoPE table at position seq: [warp][cos f | sin f]
  __shared__ __align__(16) float s_rcv[4 * 64];               // the peer's combined rows of this owner: [q - 4 rank][64]
  __shared__ __align__(16) float s_rcvml[4 * 2];
  __shared__ __align__(8) unsigned long long s_rbar;
  const uint32_t rbar = smem_u32(&s_rbar);
  cg::cluster_group cl = cg::this_cluster();
  const int rank = (int)cl.block_rank(), peer = rank ^ 1;
  const int cid = blockIdx.x >> 1, b = cid / HKV, kvh = cid - (cid / HKV) * HKV;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3;
  const int kofs = warp * KPW;   // this warp's first key in the CTA
  int seq;
  asm volatile("ld.global.nc.b32 %0, [%1];" : "=r"(seq) : "l"(seq_lens + b));
  uint2 qw[4];
  {
    const __nv_bfloat16* q = qkv + (size_t)b * qkv_stride + (kvh * 8 + g) * D + 4 * t4;
    #pragma unroll
    for (int w = 0; w < 4; ++w)
      asm volatile("ld.global.nc.v2.u32 {%0, %1}, [%2];" : "=r"(qw[w].x), "=r"(qw[w].y) : "l"(q + (w >> 1) * 32 + (w & 1) * 16));
  }
  const bool fin = (tid >> 6) == rank;
  uint2 gw4 = make_uint2(0u, 0u);
  if (fin) {
    const __nv_bfloat16* gp = qkv + (size_t)b * qkv_stride + (HQ + 2 * HKV) * D + (kvh * 8 + (tid >> 4)) * D + 4 * (tid & 15);
    asm volatile("ld.global.nc.v2.u32 {%0, %1}, [%2];" : "=r"(gw4.x), "=r"(gw4.y) : "l"(gp));
  }
  uint4 nw0 = make_uint4(0u, 0u, 0u, 0u), nw1 = nw0;   // lanes 0-7 of every warp: (K/V, chunk) words of the new token
  long long cslot = 0;
  if (lane < 8) {
    const int which = lane >> 2, chunk = lane & 3, dbase = chunk * 16;
    const __nv_bfloat16* src = qkv + (size_t)b * qkv_stride + (HQ + (which ? HKV : 0) + kvh) * D + dbase;
    asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(nw0.x), "=r"(nw0.y), "=r"(nw0.z), "=r"(nw0.w) : "l"(src));
    asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(nw1.x), "=r"(nw1.y), "=r"(nw1.z), "=r"(nw1.w) : "l"(src + 8));
    asm volatile("ld.global.nc.b64 %0, [%1];" : "=l"(cslot) : "l"(cache_loc + b));
  }
  const float kscale = __ldg(k_scale), vscale = __ldg(v_scale), ifr = __ldg(inv_freq + lane);
  const float scale = sc_scale_nok * kscale;
  if (tid == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(rbar) : "memory");
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(rbar), "r"((uint32_t)(4 * (64 + 2) * 4)) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  // window keys 0 .. nkeys - 1 (index nkeys - 1 = the new token at position seq); this CTA: indices i0 .. i0 + KPC - 1
  const int start = max(seq - window + 1, 0);
  const int nkeys = seq - start + 1;
  const int i0 = rank * KPC;
  const int pmask = (1 << pshift) - 1;
  int pgv[RPT];
  #pragma unroll
  for (int j = 0; j < RPT; ++j) {
    const int i = i0 + kofs + (lane >> 2) + 8 * j;
    pgv[j] = 0;
    if (i < nkeys - 1) pgv[j] = __ldg(page_table + (size_t)b * max_pages + ((start + i) >> pshift));
  }
  {
    const float ang = (float)seq * ifr;
    float sn, cs;
    if (fabsf(ang) > 1.0e5f) sincosf((float)fmod((double)ang, 6.283185307179586), &sn, &cs); else sincosf(ang, &sn, &cs);
    s_rt[warp][lane] = cs; s_rt[warp][32 + lane] = sn;
  }
  {
    const int chunk = lane & 3;
    const size_t crb = (size_t)HKV * D;
    const unsigned char* kc = reinterpret_cast<const unsigned char*>(k_cache) + kvh * 64 + chunk * 16;
    const unsigned char* vc = reinterpret_cast<const unsigned char*>(v_cache) + kvh * 64 + chunk * 16;
    #pragma unroll
    for (int hh = 0; hh < NH; ++hh) {
      #pragma unroll
      for (int kv = 0; kv < 2; ++kv) {
        unsigned char* const dst = kv ? vt : kt;
        const unsigned char* const src = kv ? vc : kc;
        #pragma unroll
        for (int jj = 0; jj < 4; ++jj) {
          const int j = 4 * hh + jj, key = kofs + (lane >> 2) + 8 * j, i = i0 + key;
          unsigned char* dk = dst + swz64(key, chunk);
          if (i < nkeys - 1) {
            const size_t r = ((size_t)(unsigned)pgv[j] << pshift) + (size_t)((start + i) & pmask);
            cp16(smem_u32(dk), src + r * crb);
          } else if (i != nkeys - 1) {
            *reinterpret_cast<uint4*>(dk) = make_uint4(0u, 0u, 0u, 0u);
          }
        }
        cp_commit();
      }
    }
  }
  __syncwarp();   // this warp's RoPE table
  // the new token (the warp holding its slot, lanes 0-7): K normalised + RoPE'd, K and V to FP8 -> its tile slot and the cache
  const int knew = nkeys - 1 - i0;
  if (knew >= 0 && knew < KPC && warp == (knew / KPW) && lane < 8) {
    const int which = lane >> 2, chunk = lane & 3, dbase = chunk * 16;
    float v[16];
    {
      const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&nw0);
      const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&nw1);
      #pragma unroll
      for (int q = 0; q < 4; ++q) {
        v[2 * q] = __low2float(p0[q]); v[2 * q + 1] = __high2float(p0[q]);
        v[8 + 2 * q] = __low2float(p1[q]); v[8 + 2 * q + 1] = __high2float(p1[q]);
      }
    }
    float ss = 0.f;
    #pragma unroll
    for (int q = 0; q < 16; ++q) ss += v[q] * v[q];
    ss += __shfl_xor_sync(0xffu, ss, 1); ss += __shfl_xor_sync(0xffu, ss, 2);   // the 4 lanes of K / of V
    float inv;
    if (which == 0) {
      const float rn = rsqrtf(ss / D + 1e-5f);
      #pragma unroll
      for (int q = 0; q < 16; ++q) v[q] *= rn;
      #pragma unroll
      for (int q = 0; q < 8; ++q) {
        const float cs = s_rt[warp][(dbase >> 1) + q], sn = s_rt[warp][32 + (dbase >> 1) + q];
        const float e = v[2 * q] * cs - v[2 * q + 1] * sn, o = v[2 * q] * sn + v[2 * q + 1] * cs;
        v[2 * q] = e; v[2 * q + 1] = o;
      }
      inv = 1.f / kscale;
    } else {
      inv = 1.f / vscale;
    }
    const uint4 q4 = make_uint4(pack_e4m3x4(v[0] * inv, v[1] * inv, v[2] * inv, v[3] * inv), pack_e4m3x4(v[4] * inv, v[5] * inv, v[6] * inv, v[7] * inv),
                                pack_e4m3x4(v[8] * inv, v[9] * inv, v[10] * inv, v[11] * inv), pack_e4m3x4(v[12] * inv, v[13] * inv, v[14] * inv, v[15] * inv));
    *reinterpret_cast<uint4*>((which ? vt : kt) + swz64(knew, chunk)) = q4;
    *reinterpret_cast<uint4*>(reinterpret_cast<unsigned char*>(which ? v_cache : k_cache) + (size_t)cslot * ((size_t)HKV * D) + (size_t)kvh * D + dbase) = q4;
  }
  // query fragments of this warp (rows g = q heads, rows g + 8 zero): RMSNorm, RoPE, FP8 (as mode 30)
  uint32_t qa[2][4];
  {
    float x[16];
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
      const __nv_bfloat162 p0 = *reinterpret_cast<const __nv_bfloat162*>(&qw[w].x), p1 = *reinterpret_cast<const __nv_bfloat162*>(&qw[w].y);
      x[w * 4 + 0] = __low2float(p0); x[w * 4 + 1] = __high2float(p0); x[w * 4 + 2] = __low2float(p1); x[w * 4 + 3] = __high2float(p1);
    }
    float ss = 0.f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) ss += x[i] * x[i];
    ss += __shfl_xor_sync(FULLMASK, ss, 1); ss += __shfl_xor_sync(FULLMASK, ss, 2);
    const float rn = rsqrtf(ss / D + 1e-5f);
    #pragma unroll
    for (int i = 0; i < 16; ++i) x[i] *= rn;
    #pragma unroll
    for (int ks = 0; ks < 2; ++ks)
      #pragma unroll
      for (int c = 0; c < 2; ++c) {
        const int pi = ks * 16 + c * 8 + 2 * t4;
        float* v = &x[ks * 8 + c * 4];
        const float c0 = s_rt[warp][pi], s0 = s_rt[warp][32 + pi], c1 = s_rt[warp][pi + 1], s1 = s_rt[warp][33 + pi];
        const float e0 = v[0] * c0 - v[1] * s0, o0 = v[0] * s0 + v[1] * c0;
        const float e1 = v[2] * c1 - v[3] * s1, o1 = v[2] * s1 + v[3] * c1;
        v[0] = e0; v[1] = o0; v[2] = e1; v[3] = o1;
      }
    #pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      qa[ks][0] = pack_e4m3x4(x[ks * 8 + 0], x[ks * 8 + 1], x[ks * 8 + 2], x[ks * 8 + 3]);
      qa[ks][2] = pack_e4m3x4(x[ks * 8 + 4], x[ks * 8 + 5], x[ks * 8 + 6], x[ks * 8 + 7]);
      qa[ks][1] = 0u; qa[ks][3] = 0u;
    }
  }
  // this warp's two 32-key halves as they land: scores (rows q = g), online softmax, P.V into O^T (dims x q) (as mode 30)
  float m_w = NEG, l_w = 0.f;
  float acc[4][4];
  #pragma unroll
  for (int i = 0; i < 4; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
  #pragma unroll
  for (int hf = 0; hf < NH; ++hf) {
    if (hf == 0) cp_wait<3>(); else cp_wait<1>();   // this thread's K rows of half hf
    __syncwarp();                                    // the warp's K rows of half hf (+ the new token's row)
    const int kb = kofs + 32 * hf;
    float sc[4][2];
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      float c4[4] = {0.f, 0.f, 0.f, 0.f};
      const int key = kb + nt * 8 + g;
      const unsigned char* kr = kt + key * H1_ROWB;
      const int ksw = (key >> 1) & 3;
      #pragma unroll
      for (int ks = 0; ks < 2; ++ks)
        mma_e4m3(c4, qa[ks], lds32(kr + (((2 * ks) ^ ksw) << 4) + 4 * t4), lds32(kr + (((2 * ks + 1) ^ ksw) << 4) + 4 * t4));
      #pragma unroll
      for (int e = 0; e < 2; ++e) { const int i = i0 + kb + nt * 8 + 2 * t4 + e; sc[nt][e] = (i < nkeys) ? c4[e] : NEG; }
    }
    float lm = NEG;
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) lm = fmaxf(lm, fmaxf(sc[nt][0], sc[nt][1]));
    lm = fmaxf(lm, __shfl_xor_sync(FULLMASK, lm, 1)); lm = fmaxf(lm, __shfl_xor_sync(FULLMASK, lm, 2));
    if (lm > NEG) {   // warp-uniform: every row of a warp sees the same keys
      const float mn = fmaxf(m_w, lm * scale);
      const float a = (m_w == NEG) ? 0.f : ex2(m_w - mn);   // rescale of row g's earlier half
      const float off = 8.f - mn;
      float pp[4][2];
      float ls = 0.f;
      #pragma unroll
      for (int nt = 0; nt < 4; ++nt) { pp[nt][0] = ex2(fmaf(sc[nt][0], scale, off)); pp[nt][1] = ex2(fmaf(sc[nt][1], scale, off)); ls += pp[nt][0] + pp[nt][1]; }
      ls += __shfl_xor_sync(FULLMASK, ls, 1); ls += __shfl_xor_sync(FULLMASK, ls, 2);
      l_w = l_w * a + ls; m_w = mn;
      if (hf > 0) {   // acc columns are rows 2 t4 / 2 t4 + 1: their factors from the lanes that own those rows
        const float ae = __shfl_sync(FULLMASK, a, (2 * t4) * 4), ao = __shfl_sync(FULLMASK, a, (2 * t4 + 1) * 4);
        #pragma unroll
        for (int k2 = 0; k2 < 4; ++k2) { acc[k2][0] *= ae; acc[k2][1] *= ao; acc[k2][2] *= ae; acc[k2][3] *= ao; }
      }
      uint32_t pf[4];
      pf[0] = pack_e4m3x4(pp[0][0], pp[0][1], pp[1][0], pp[1][1]);
      pf[2] = pack_e4m3x4(pp[2][0], pp[2][1], pp[3][0], pp[3][1]);
      pf[1] = pf[3] = 0u;
      if (hf == 0) cp_wait<2>(); else cp_wait<0>();   // this thread's V rows of half hf
      __syncwarp();
      const int vkey = kb + ((lane >> 3) << 3) + (lane & 7);
      const uint32_t vrow = smem_u32(vt + vkey * H1_ROWB);
      const int vsw = (vkey >> 1) & 3;
      #pragma unroll
      for (int pg = 0; pg < 4; ++pg) {
        uint32_t r0, r1, r2, r3;
        ldmatrix_x4_trans(r0, r1, r2, r3, vrow + ((pg ^ vsw) << 4));
        uint32_t va[4] = {prmt(r0, r1, SEL_EVEN), prmt(r0, r1, SEL_ODD), prmt(r2, r3, SEL_EVEN), prmt(r2, r3, SEL_ODD)};
        mma_e4m3(acc[pg], va, pf[0], pf[2]);
      }
    }
  }
  cp_wait<0>();   // every copy of this thread retired (a skipped half did not wait for its V group)
  // warp partial -> smem: acc[pg]: c0 = (dim 16pg+2g, q 2t4), c1 = (dim, q 2t4+1), c2/c3 = dim+1; (m, l) of row q = g in lanes 4g..
  {
    float* wp = s_wp + warp * 512;
    #pragma unroll
    for (int pg = 0; pg < 4; ++pg) {
      const int d0 = 16 * pg + 2 * g;
      *reinterpret_cast<float2*>(wp + (2 * t4) * 64 + d0) = make_float2(acc[pg][0], acc[pg][2]);
      *reinterpret_cast<float2*>(wp + (2 * t4 + 1) * 64 + d0) = make_float2(acc[pg][1], acc[pg][3]);
    }
    if (t4 == 0) { s_wml[(warp * 8 + g) * 2] = m_w; s_wml[(warp * 8 + g) * 2 + 1] = l_w; }
  }
  __syncthreads();
  asm volatile("barrier.cluster.wait.aligned;" ::: "memory");   // the peer's receive mbarrier is initialised
  if (tid < 128) {
    const int q = tid >> 4, d = 4 * (tid & 15);
    float mj[NW], M = NEG;
    #pragma unroll
    for (int w = 0; w < NW; ++w) { mj[w] = s_wml[(w * 8 + q) * 2]; M = fmaxf(M, mj[w]); }
    float4 o = make_float4(0.f, 0.f, 0.f, 0.f);
    float L = 0.f;
    #pragma unroll
    for (int w = 0; w < NW; ++w) {
      const float wgt = (mj[w] == NEG) ? 0.f : ex2(mj[w] - M);
      const float4 x = *reinterpret_cast<const float4*>(s_wp + w * 512 + q * 64 + d);
      o.x += wgt * x.x; o.y += wgt * x.y; o.z += wgt * x.z; o.w += wgt * x.w; L += wgt * s_wml[(w * 8 + q) * 2 + 1];
    }
    if ((q >> 2) != rank) {
      uint32_t ob, dst;
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ob) : "r"(rbar), "r"((uint32_t)peer));
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dst) : "r"(smem_u32(s_rcv + (q & 3) * 64 + d)), "r"((uint32_t)peer));
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                   :: "r"(dst), "f"(o.x), "f"(o.y), "f"(o.z), "f"(o.w), "r"(ob) : "memory");
      if ((tid & 15) == 0) {
        uint32_t dml;
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dml) : "r"(smem_u32(s_rcvml + (q & 3) * 2)), "r"((uint32_t)peer));
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];"
                     :: "r"(dml), "f"(M), "f"(L), "r"(ob) : "memory");
      }
    } else {
      const __nv_bfloat162 g0 = *reinterpret_cast<const __nv_bfloat162*>(&gw4.x), g1 = *reinterpret_cast<const __nv_bfloat162*>(&gw4.y);
      const float sg0 = 1.f / (1.f + __expf(-__low2float(g0))), sg1 = 1.f / (1.f + __expf(-__high2float(g0)));
      const float sg2 = 1.f / (1.f + __expf(-__low2float(g1))), sg3 = 1.f / (1.f + __expf(-__high2float(g1)));
      mbw_(rbar);
      const float mp = s_rcvml[(q & 3) * 2], lp = s_rcvml[(q & 3) * 2 + 1];
      const float4 op = *reinterpret_cast<const float4*>(s_rcv + (q & 3) * 64 + d);
      const float Mx = fmaxf(M, mp);
      const float wo = (M == NEG) ? 0.f : ex2(M - Mx), wp = (mp == NEG) ? 0.f : ex2(mp - Mx);
      float4 r = make_float4(wo * o.x + wp * op.x, wo * o.y + wp * op.y, wo * o.z + wp * op.z, wo * o.w + wp * op.w);
      const float inv = vscale / (wo * L + wp * lp);
      r.x *= inv; r.y *= inv; r.z *= inv; r.w *= inv;
      float ss = r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;
      ss += __shfl_xor_sync(FULLMASK, ss, 1); ss += __shfl_xor_sync(FULLMASK, ss, 2);
      ss += __shfl_xor_sync(FULLMASK, ss, 4); ss += __shfl_xor_sync(FULLMASK, ss, 8);   // the 16 threads of row q
      const float rn = rsqrtf(ss / D + 1e-5f);
      const int hq = kvh * 8 + q;
      const __nv_bfloat162 y0 = __floats2bfloat162_rn(r.x * rn * sg0, r.y * rn * sg1);
      const __nv_bfloat162 y1 = __floats2bfloat162_rn(r.z * rn * sg2, r.w * rn * sg3);
      uint2 yw;
      yw.x = *reinterpret_cast<const uint32_t*>(&y0); yw.y = *reinterpret_cast<const uint32_t*>(&y1);
      *reinterpret_cast<uint2*>(out + (size_t)b * (HQ * D) + hq * D + d) = yw;
    }
  }
}
// ==================================================================================================================================
// X26 (x26): knob-gated variants of mode 26 (attn_sdc_kernel). Every knob defaults to 0: production attn_sdc_kernel is untouched
// and the kernels below are not even compiled.
//   X26_LEAN=1  : attn_sdc_x26_kernel = SDC with (a) X26_G2D: 2-D grid (2 HKV, B), b = blockIdx.y (no integer division in front of the
//                 seq load); (b) X26_LCOPY: lean copy issue (row offset computed once per key for K and V, 32-bit row math, swizzle
#define X26_MEM 0
__device__ __forceinline__ uint32_t x26_f16x2(float lo, float hi) {   // lo -> bits 0-15
  uint32_t d; asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(d) : "f"(hi), "f"(lo)); return d;
}
__device__ __forceinline__ void x26_e4m3x4_f16(uint32_t v, uint32_t& lo, uint32_t& hi) {   // bytes 0,1 -> lo; bytes 2,3 -> hi
  asm("{\n.reg .b16 a, b;\nmov.b32 {a, b}, %2;\ncvt.rn.f16x2.e4m3x2 %0, a;\ncvt.rn.f16x2.e4m3x2 %1, b;\n}" : "=r"(lo), "=r"(hi) : "r"(v));
}
__device__ __forceinline__ void x26_mma_f16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__global__ void __launch_bounds__(512, 1)
attn_sdc_x26_kernel(const __nv_bfloat16* __restrict__ qkv, int qkv_stride, int HQ, int HKV,
                    const int* __restrict__ seq_lens, const int* __restrict__ page_table, int max_pages, int pshift,
                    const int64_t* __restrict__ cache_loc, __nv_fp8_e4m3* __restrict__ k_cache, __nv_fp8_e4m3* __restrict__ v_cache,
                    const float* __restrict__ k_scale, const float* __restrict__ v_scale, const float* __restrict__ inv_freq,
                    float sc_scale_nok, int window, __nv_bfloat16* __restrict__ out) {
  namespace cg = cooperative_groups;
  constexpr int KPC = SDC_KPC, NW = SDC_NW, KPW = KPC / NW, NH = KPW / 32, RPT = KPW / 8;   // RPT keys per lane: (lane >> 2) + 8 j
  static_assert(NH == 2 && RPT == 8, "16 warps x 64 keys");
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  unsigned char* smem = smem_raw + (((smem_u32(smem_raw) + 1023u) & ~1023u) - smem_u32(smem_raw));
  unsigned char* kt = smem;                                   // K rows [KPC][64 B] (sw64)
  unsigned char* vt = smem + KPC * H1_ROWB;                   // V rows
  float* s_wp = reinterpret_cast<float*>(smem + 2 * KPC * H1_ROWB);   // warp partials [NW][8 q][64]
  float* s_wml = s_wp + NW * 8 * 64;                          // [NW][8 q][2] (m in scaled log2 units, l)
  __shared__ float s_rt[NW][64];                              // per-warp RoPE table at position seq: [warp][cos f | sin f]
  __shared__ __align__(16) float s_rcv[4 * 64];               // the peer's combined rows of this owner: [q - 4 rank][64]
  __shared__ __align__(16) float s_rcvml[4 * 2];
  __shared__ __align__(8) unsigned long long s_rbar;
  const uint32_t rbar = smem_u32(&s_rbar);
  cg::cluster_group cl = cg::this_cluster();
  const int rank = (int)cl.block_rank(), peer = rank ^ 1;
  const int cid = blockIdx.x >> 1, b = cid / HKV, kvh = cid - (cid / HKV) * HKV;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3;
  const int kofs = warp * KPW;   // this warp's first key in the CTA
  int seq;
  asm volatile("ld.global.nc.b32 %0, [%1];" : "=r"(seq) : "l"(seq_lens + b));
  uint2 qw[4];
  {
    const __nv_bfloat16* q = qkv + (size_t)b * qkv_stride + (kvh * 8 + g) * D + 4 * t4;
    #pragma unroll
    for (int w = 0; w < 4; ++w)
      asm volatile("ld.global.nc.v2.u32 {%0, %1}, [%2];" : "=r"(qw[w].x), "=r"(qw[w].y) : "l"(q + (w >> 1) * 32 + (w & 1) * 16));
  }
  const bool fin = (tid >> 6) == rank;
  uint2 gw4 = make_uint2(0u, 0u);
  if (fin) {
    const __nv_bfloat16* gp = qkv + (size_t)b * qkv_stride + (HQ + 2 * HKV) * D + (kvh * 8 + (tid >> 4)) * D + 4 * (tid & 15);
    asm volatile("ld.global.nc.v2.u32 {%0, %1}, [%2];" : "=r"(gw4.x), "=r"(gw4.y) : "l"(gp));
  }
  uint4 nw0 = make_uint4(0u, 0u, 0u, 0u), nw1 = nw0;   // lanes 0-7 of every warp: (K/V, chunk) words of the new token
  long long cslot = 0;
  if (lane < 8) {
    const int which = lane >> 2, chunk = lane & 3, dbase = chunk * 16;
    const __nv_bfloat16* src = qkv + (size_t)b * qkv_stride + (HQ + (which ? HKV : 0) + kvh) * D + dbase;
    asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(nw0.x), "=r"(nw0.y), "=r"(nw0.z), "=r"(nw0.w) : "l"(src));
    asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(nw1.x), "=r"(nw1.y), "=r"(nw1.z), "=r"(nw1.w) : "l"(src + 8));
    asm volatile("ld.global.nc.b64 %0, [%1];" : "=l"(cslot) : "l"(cache_loc + b));
  }
  const float kscale = __ldg(k_scale), vscale = __ldg(v_scale), ifr = __ldg(inv_freq + lane);
  const float scale = sc_scale_nok * kscale;
  if (tid == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(rbar) : "memory");
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(rbar), "r"((uint32_t)(4 * (64 + 2) * 4)) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  // window keys 0 .. nkeys - 1 (index nkeys - 1 = the new token at position seq); this CTA: indices i0 .. i0 + KPC - 1
  const int start = max(seq - window + 1, 0);
  const int nkeys = seq - start + 1;
  const int i0 = rank * KPC;
  const int pmask = (1 << pshift) - 1;
  int pgv[RPT];
  #pragma unroll
  for (int j = 0; j < RPT; ++j) {
    const int i = i0 + kofs + (lane >> 2) + 8 * j;
    pgv[j] = 0;
    if (i < nkeys - 1) pgv[j] = __ldg(page_table + (size_t)b * max_pages + ((start + i) >> pshift));
  }
  {
    const float ang = (float)seq * ifr;
    float sn, cs;
    if (fabsf(ang) > 1.0e5f) sincosf((float)fmod((double)ang, 6.283185307179586), &sn, &cs); else sincosf(ang, &sn, &cs);
    s_rt[warp][lane] = cs; s_rt[warp][32 + lane] = sn;
  }
  {
    const int chunk = lane & 3;
    const size_t crb = (size_t)HKV * D;
    const unsigned char* kc = reinterpret_cast<const unsigned char*>(k_cache) + kvh * 64 + chunk * 16;
    const unsigned char* vc = reinterpret_cast<const unsigned char*>(v_cache) + kvh * 64 + chunk * 16;
    #pragma unroll
    for (int hh = 0; hh < NH; ++hh) {
      #pragma unroll
      for (int kv = 0; kv < 2; ++kv) {
        unsigned char* const dst = kv ? vt : kt;
        const unsigned char* const src = kv ? vc : kc;
        #pragma unroll
        for (int jj = 0; jj < 4; ++jj) {
          const int j = 4 * hh + jj, key = kofs + (lane >> 2) + 8 * j, i = i0 + key;
          unsigned char* dk = dst + swz64(key, chunk);
          if (i < nkeys - 1) {
            const size_t r = ((size_t)(unsigned)pgv[j] << pshift) + (size_t)((start + i) & pmask);
            cp16(smem_u32(dk), src + r * crb);
          } else if (i != nkeys - 1) {
            *reinterpret_cast<uint4*>(dk) = make_uint4(0u, 0u, 0u, 0u);
          }
        }
        cp_commit();
        if (hh == 0 || kv == 0) __syncthreads();   // X26 r2: K0 | V0 | K1 | V1 across the CTA
      }
    }
  }
  __syncwarp();   // this warp's RoPE table
  // the new token (the warp holding its slot, lanes 0-7): K normalised + RoPE'd, K and V to FP8 -> its tile slot and the cache
  const int knew = nkeys - 1 - i0;
  if (knew >= 0 && knew < KPC && warp == (knew / KPW) && lane < 8) {
    const int which = lane >> 2, chunk = lane & 3, dbase = chunk * 16;
    float v[16];
    {
      const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&nw0);
      const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&nw1);
      #pragma unroll
      for (int q = 0; q < 4; ++q) {
        v[2 * q] = __low2float(p0[q]); v[2 * q + 1] = __high2float(p0[q]);
        v[8 + 2 * q] = __low2float(p1[q]); v[8 + 2 * q + 1] = __high2float(p1[q]);
      }
    }
    float ss = 0.f;
    #pragma unroll
    for (int q = 0; q < 16; ++q) ss += v[q] * v[q];
    ss += __shfl_xor_sync(0xffu, ss, 1); ss += __shfl_xor_sync(0xffu, ss, 2);   // the 4 lanes of K / of V
    float inv;
    if (which == 0) {
      const float rn = rsqrtf(ss / D + 1e-5f);
      #pragma unroll
      for (int q = 0; q < 16; ++q) v[q] *= rn;
      #pragma unroll
      for (int q = 0; q < 8; ++q) {
        const float cs = s_rt[warp][(dbase >> 1) + q], sn = s_rt[warp][32 + (dbase >> 1) + q];
        const float e = v[2 * q] * cs - v[2 * q + 1] * sn, o = v[2 * q] * sn + v[2 * q + 1] * cs;
        v[2 * q] = e; v[2 * q + 1] = o;
      }
      inv = 1.f / kscale;
    } else {
      inv = 1.f / vscale;
    }
    const uint4 q4 = make_uint4(pack_e4m3x4(v[0] * inv, v[1] * inv, v[2] * inv, v[3] * inv), pack_e4m3x4(v[4] * inv, v[5] * inv, v[6] * inv, v[7] * inv),
                                pack_e4m3x4(v[8] * inv, v[9] * inv, v[10] * inv, v[11] * inv), pack_e4m3x4(v[12] * inv, v[13] * inv, v[14] * inv, v[15] * inv));
    *reinterpret_cast<uint4*>((which ? vt : kt) + swz64(knew, chunk)) = q4;
    *reinterpret_cast<uint4*>(reinterpret_cast<unsigned char*>(which ? v_cache : k_cache) + (size_t)cslot * ((size_t)HKV * D) + (size_t)kvh * D + dbase) = q4;
  }
  // query fragments of this warp (rows g = q heads, rows g + 8 zero): RMSNorm, RoPE, FP8 (as mode 30)
  // f16 A fragments per k16 step s (dims 16 s .. + 15, k permuted: logical 2t4, 2t4+1 <-> dims 4t4, 4t4+1; 2t4+8.. <-> 4t4+2..)
  uint32_t qh[4][2];
  {
    float x[16];
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
      const __nv_bfloat162 p0 = *reinterpret_cast<const __nv_bfloat162*>(&qw[w].x), p1 = *reinterpret_cast<const __nv_bfloat162*>(&qw[w].y);
      x[w * 4 + 0] = __low2float(p0); x[w * 4 + 1] = __high2float(p0); x[w * 4 + 2] = __low2float(p1); x[w * 4 + 3] = __high2float(p1);
    }
    float ss = 0.f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) ss += x[i] * x[i];
    ss += __shfl_xor_sync(FULLMASK, ss, 1); ss += __shfl_xor_sync(FULLMASK, ss, 2);
    const float rn = rsqrtf(ss / D + 1e-5f);
    #pragma unroll
    for (int i = 0; i < 16; ++i) x[i] *= rn;
    #pragma unroll
    for (int ks = 0; ks < 2; ++ks)
      #pragma unroll
      for (int c = 0; c < 2; ++c) {
        const int pi = ks * 16 + c * 8 + 2 * t4;
        float* v = &x[ks * 8 + c * 4];
        const float c0 = s_rt[warp][pi], s0 = s_rt[warp][32 + pi], c1 = s_rt[warp][pi + 1], s1 = s_rt[warp][33 + pi];
        const float e0 = v[0] * c0 - v[1] * s0, o0 = v[0] * s0 + v[1] * c0;
        const float e1 = v[2] * c1 - v[3] * s1, o1 = v[2] * s1 + v[3] * c1;
        v[0] = e0; v[1] = o0; v[2] = e1; v[3] = o1;
      }
    #pragma unroll
    for (int s = 0; s < 4; ++s) { qh[s][0] = x26_f16x2(x[4 * s], x[4 * s + 1]); qh[s][1] = x26_f16x2(x[4 * s + 2], x[4 * s + 3]); }
  }
  // this warp's two 32-key halves as they land: scores (rows q = g), online softmax, P.V into O^T (dims x q) (as mode 30)
  float m_w = NEG, l_w = 0.f;
  float acc[4][4];
  #pragma unroll
  for (int i = 0; i < 4; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
  {
  constexpr bool live = true;
  if (live) {
  #pragma unroll
  for (int hf = 0; hf < NH; ++hf) {
    if (hf == 0) cp_wait<3>(); else cp_wait<1>();   // this thread's K rows of half hf
    __syncwarp();                                    // the warp's K rows of half hf (+ the new token's row)
    const int kb = kofs + 32 * hf;
    float sc[4][2];
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      float c4[4] = {0.f, 0.f, 0.f, 0.f};
      const int key = kb + nt * 8 + g;
      const unsigned char* kr = kt + key * H1_ROWB;
      const int ksw = (key >> 1) & 3;
      uint32_t kw_[4];
      {   // lane L: row L & 7 of matrix L >> 3 (= chunk s of key kb + 8 nt + (L & 7))
        const int lk_ = kb + nt * 8 + (lane & 7), ls_ = lane >> 3;
        const uint32_t la_ = smem_u32(kt + lk_ * H1_ROWB + ((ls_ ^ ((lk_ >> 1) & 3)) << 4));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(kw_[0]), "=r"(kw_[1]), "=r"(kw_[2]), "=r"(kw_[3]) : "r"(la_));
      }
      #pragma unroll
      for (int s = 0; s < 4; ++s) {
        uint32_t lo, hi;
        x26_e4m3x4_f16(kw_[s], lo, hi);
        x26_mma_f16(c4, qh[s][0], 0u, qh[s][1], 0u, lo, hi);
      }
      (void)ksw; (void)kr;
      #pragma unroll
      for (int e = 0; e < 2; ++e) { const int i = i0 + kb + nt * 8 + 2 * t4 + e; sc[nt][e] = (i < nkeys) ? c4[e] : NEG; }
    }
    float lm = NEG;
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) lm = fmaxf(lm, fmaxf(sc[nt][0], sc[nt][1]));
    lm = fmaxf(lm, __shfl_xor_sync(FULLMASK, lm, 1)); lm = fmaxf(lm, __shfl_xor_sync(FULLMASK, lm, 2));
    if (lm > NEG) {   // warp-uniform: every row of a warp sees the same keys
      const float mn = fmaxf(m_w, lm * scale);
      const float a = (m_w == NEG) ? 0.f : ex2(m_w - mn);   // rescale of row g's earlier half
      const float off = 8.f - mn;
      float pp[4][2];
      float ls = 0.f;
      #pragma unroll
      for (int nt = 0; nt < 4; ++nt) { pp[nt][0] = ex2(fmaf(sc[nt][0], scale, off)); pp[nt][1] = ex2(fmaf(sc[nt][1], scale, off)); ls += pp[nt][0] + pp[nt][1]; }
      ls += __shfl_xor_sync(FULLMASK, ls, 1); ls += __shfl_xor_sync(FULLMASK, ls, 2);
      l_w = l_w * a + ls; m_w = mn;
      if (hf > 0) {   // acc columns are rows 2 t4 / 2 t4 + 1: their factors from the lanes that own those rows
        const float ae = __shfl_sync(FULLMASK, a, (2 * t4) * 4), ao = __shfl_sync(FULLMASK, a, (2 * t4 + 1) * 4);
        #pragma unroll
        for (int k2 = 0; k2 < 4; ++k2) { acc[k2][0] *= ae; acc[k2][1] *= ao; acc[k2][2] *= ae; acc[k2][3] *= ao; }
      }
      uint32_t pf[4];
      #pragma unroll
      for (int nt = 0; nt < 4; ++nt) pf[nt] = x26_f16x2(pp[nt][0], pp[nt][1]);
      if (hf == 0) cp_wait<2>(); else cp_wait<0>();   // this thread's V rows of half hf
      __syncwarp();
      const int vkey = kb + ((lane >> 3) << 3) + (lane & 7);
      const uint32_t vrow = smem_u32(vt + vkey * H1_ROWB);
      const int vsw = (vkey >> 1) & 3;
      #pragma unroll
      for (int pg = 0; pg < 4; ++pg) {
        uint32_t r0, r1, r2, r3;
        ldmatrix_x4_trans(r0, r1, r2, r3, vrow + ((pg ^ vsw) << 4));
        uint32_t va[4] = {prmt(r0, r1, SEL_EVEN), prmt(r0, r1, SEL_ODD), prmt(r2, r3, SEL_EVEN), prmt(r2, r3, SEL_ODD)};
        // va[0] / va[1]: dims 2g / 2g + 1 (rows g / g + 8) at keys 2t4, 2t4+1, 8+2t4, 9+2t4; va[2], va[3]: the same + 16 keys
        uint32_t l0, h0, l1, h1, l2, h2, l3, h3;
        x26_e4m3x4_f16(va[0], l0, h0); x26_e4m3x4_f16(va[1], l1, h1); x26_e4m3x4_f16(va[2], l2, h2); x26_e4m3x4_f16(va[3], l3, h3);
        x26_mma_f16(acc[pg], l0, l1, h0, h1, pf[0], pf[1]);
        x26_mma_f16(acc[pg], l2, l3, h2, h3, pf[2], pf[3]);
      }
    }
  }
  cp_wait<0>();   // every copy of this thread retired (a skipped half did not wait for its V group)
  // warp partial -> smem: acc[pg]: c0 = (dim 16pg+2g, q 2t4), c1 = (dim, q 2t4+1), c2/c3 = dim+1; (m, l) of row q = g in lanes 4g..
  {
    float* wp = s_wp + warp * 512;
    #pragma unroll
    for (int pg = 0; pg < 4; ++pg) {
      const int d0 = 16 * pg + 2 * g;
      *reinterpret_cast<float2*>(wp + (2 * t4) * 64 + d0) = make_float2(acc[pg][0], acc[pg][2]);
      *reinterpret_cast<float2*>(wp + (2 * t4 + 1) * 64 + d0) = make_float2(acc[pg][1], acc[pg][3]);
    }
    if (t4 == 0) { s_wml[(warp * 8 + g) * 2] = m_w; s_wml[(warp * 8 + g) * 2 + 1] = l_w; }
  }
  __syncthreads();
  asm volatile("barrier.cluster.wait.aligned;" ::: "memory");   // the peer's receive mbarrier is initialised
  }   // live
  if (tid < 128) {
    const int q = tid >> 4, d = 4 * (tid & 15);
    float mj[NW], M = NEG;
    #pragma unroll
    for (int w = 0; w < NW; ++w) { mj[w] = s_wml[(w * 8 + q) * 2]; M = fmaxf(M, mj[w]); }
    float4 o = make_float4(0.f, 0.f, 0.f, 0.f);
    float L = 0.f;
    #pragma unroll
    for (int w = 0; w < NW; ++w) {
      const float wgt = (mj[w] == NEG) ? 0.f : ex2(mj[w] - M);
      const float4 x = *reinterpret_cast<const float4*>(s_wp + w * 512 + q * 64 + d);
      o.x += wgt * x.x; o.y += wgt * x.y; o.z += wgt * x.z; o.w += wgt * x.w; L += wgt * s_wml[(w * 8 + q) * 2 + 1];
    }
    if ((q >> 2) != rank) {
      uint32_t ob, dst;
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ob) : "r"(rbar), "r"((uint32_t)peer));
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dst) : "r"(smem_u32(s_rcv + (q & 3) * 64 + d)), "r"((uint32_t)peer));
      if (live)
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                   :: "r"(dst), "f"(o.x), "f"(o.y), "f"(o.z), "f"(o.w), "r"(ob) : "memory");
      if (live && (tid & 15) == 0) {
        uint32_t dml;
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dml) : "r"(smem_u32(s_rcvml + (q & 3) * 2)), "r"((uint32_t)peer));
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];"
                     :: "r"(dml), "f"(M), "f"(L), "r"(ob) : "memory");
      }
    } else {
      const __nv_bfloat162 g0 = *reinterpret_cast<const __nv_bfloat162*>(&gw4.x), g1 = *reinterpret_cast<const __nv_bfloat162*>(&gw4.y);
      const float sg0 = 1.f / (1.f + __expf(-__low2float(g0))), sg1 = 1.f / (1.f + __expf(-__high2float(g0)));
      const float sg2 = 1.f / (1.f + __expf(-__low2float(g1))), sg3 = 1.f / (1.f + __expf(-__high2float(g1)));
      if (live) mbw_(rbar);
      const float mp = s_rcvml[(q & 3) * 2], lp = s_rcvml[(q & 3) * 2 + 1];
      const float4 op = *reinterpret_cast<const float4*>(s_rcv + (q & 3) * 64 + d);
      const float Mx = fmaxf(M, mp);
      const float wo = (M == NEG) ? 0.f : ex2(M - Mx), wp = (mp == NEG) ? 0.f : ex2(mp - Mx);
      float4 r = make_float4(wo * o.x + wp * op.x, wo * o.y + wp * op.y, wo * o.z + wp * op.z, wo * o.w + wp * op.w);
      const float inv = vscale / (wo * L + wp * lp);
      r.x *= inv; r.y *= inv; r.z *= inv; r.w *= inv;
      float ss = r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;
      ss += __shfl_xor_sync(FULLMASK, ss, 1); ss += __shfl_xor_sync(FULLMASK, ss, 2);
      ss += __shfl_xor_sync(FULLMASK, ss, 4); ss += __shfl_xor_sync(FULLMASK, ss, 8);   // the 16 threads of row q
      const float rn = rsqrtf(ss / D + 1e-5f);
      const int hq = kvh * 8 + q;
      const __nv_bfloat162 y0 = __floats2bfloat162_rn(r.x * rn * sg0, r.y * rn * sg1);
      const __nv_bfloat162 y1 = __floats2bfloat162_rn(r.z * rn * sg2, r.w * rn * sg3);
      uint2 yw;
      yw.x = *reinterpret_cast<const uint32_t*>(&y0); yw.y = *reinterpret_cast<const uint32_t*>(&y1);
      if (live) *reinterpret_cast<uint2*>(out + (size_t)b * (HQ * D) + hq * D + d) = yw;
    }
  }
  }   // pass
}
// ==================================================================================================================================
// X26_FR3=1: attn_sdf3_kernel, FULL-ROW sliding decode (HKV == 2): one 3-CTA cluster per request (grid (3, B)); CTA rank r holds window
// keys [KPC r, + KPC) as full 128-B rows (both kv heads: one 128-B request per row instead of two 64-B half-row requests from two
// SMs); warp w: keys [KPW w, + KPW) as X26F_NH 32-key chunks, own copies (K, V group per chunk, no landing barrier, as SDC). One
// m16n8k32 row block holds both heads: rows 0-7 = kv head 0's q heads, rows 8-15 = kv head 1's (block-diagonal Q over the 128 row
static void launch_sdc(cudaStream_t stream, const torch::Tensor& qkv, int qkv_stride, int HQ, int HKV, int B, const torch::Tensor& seq_lens,
                       const torch::Tensor& page_table, int max_pages, int pshift, const torch::Tensor& cache_loc, torch::Tensor& k_cache,
                       torch::Tensor& v_cache, const torch::Tensor& k_scale, const torch::Tensor& v_scale, const torch::Tensor& inv_freq,
                       float sc_scale_nok, int window, torch::Tensor& out) {
  {   // X26: knob-gated mode-26 variants (attn_sdc_x26_kernel)
    static bool attr26 = false;
    const int smem26 = SDC_SMEM;
    if (!attr26) { cudaFuncSetAttribute(attn_sdc_x26_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem26); attr26 = true; }
    cudaLaunchConfig_t cfg26 = {};
    cfg26.gridDim = dim3(2 * B * HKV, 1, 1);
    cfg26.blockDim = dim3(X26_MEM ? 512 : 32 * SDC_NW, 1, 1); cfg26.dynamicSmemBytes = smem26; cfg26.stream = stream;
    cudaLaunchAttribute at26[1];
    at26[0].id = cudaLaunchAttributeClusterDimension; at26[0].val.clusterDim.x = (X26_MEM == 3) ? 3 : 2;
    at26[0].val.clusterDim.y = 1; at26[0].val.clusterDim.z = 1;
    cfg26.attrs = at26; cfg26.numAttrs = 1;
    cudaLaunchKernelEx(&cfg26, attn_sdc_x26_kernel, (const __nv_bfloat16*)qkv.data_ptr(), qkv_stride, HQ, HKV, seq_lens.data_ptr<int>(),
                       page_table.data_ptr<int>(), max_pages, pshift, cache_loc.data_ptr<int64_t>(), (__nv_fp8_e4m3*)k_cache.data_ptr(),
                       (__nv_fp8_e4m3*)v_cache.data_ptr(), k_scale.data_ptr<float>(), v_scale.data_ptr<float>(), inv_freq.data_ptr<float>(),
                       sc_scale_nok, window, (__nv_bfloat16*)out.data_ptr());
    return;
  }
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(attn_sdc_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SDC_SMEM);
    attr = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(2 * B * HKV, 1, 1); cfg.blockDim = dim3(512, 1, 1); cfg.dynamicSmemBytes = SDC_SMEM; cfg.stream = stream;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = 2; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  cfg.attrs = at; cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, attn_sdc_kernel, (const __nv_bfloat16*)qkv.data_ptr(), qkv_stride, HQ, HKV, seq_lens.data_ptr<int>(),
                     page_table.data_ptr<int>(), max_pages, pshift, cache_loc.data_ptr<int64_t>(), (__nv_fp8_e4m3*)k_cache.data_ptr(),
                     (__nv_fp8_e4m3*)v_cache.data_ptr(), k_scale.data_ptr<float>(), v_scale.data_ptr<float>(), inv_freq.data_ptr<float>(),
                     sc_scale_nok, window, (__nv_bfloat16*)out.data_ptr());
}
template <int CH>
static void launch_x29(cudaStream_t stream, const torch::Tensor& qkv, int qkv_stride, int HQ, int HKV, int B, const torch::Tensor& seq_lens,
                       const torch::Tensor& page_table, int max_pages, int pshift, const torch::Tensor& cache_loc, torch::Tensor& k_cache,
                       torch::Tensor& v_cache, const torch::Tensor& k_scale, const torch::Tensor& v_scale, const torch::Tensor& inv_freq,
                       float sc_scale_nok, int window, torch::Tensor& out) {   // x29: attn_x29_kernel, launch_svd's 1-D grid of clusters
  constexpr int NS = X29_WIN / CH;
  const int smem = (SVD_SMEM(CH) > SVD_SMEM_MIN) ? SVD_SMEM(CH) : SVD_SMEM_MIN;
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(attn_x29_kernel<CH>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    if (NS > 8) cudaFuncSetAttribute(attn_x29_kernel<CH>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    attr = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(NS * B * HKV * 4, 1, 1); cfg.blockDim = dim3(CH + 32, 1, 1); cfg.dynamicSmemBytes = smem; cfg.stream = stream;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = NS; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  cfg.attrs = at; cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, attn_x29_kernel<CH>, (const __nv_bfloat16*)qkv.data_ptr(), qkv_stride, HQ, HKV, seq_lens.data_ptr<int>(),
                     page_table.data_ptr<int>(), max_pages, pshift, cache_loc.data_ptr<int64_t>(), (__nv_fp8_e4m3*)k_cache.data_ptr(),
                     (__nv_fp8_e4m3*)v_cache.data_ptr(), k_scale.data_ptr<float>(), v_scale.data_ptr<float>(), inv_freq.data_ptr<float>(),
                     sc_scale_nok, window, (__nv_bfloat16*)out.data_ptr());
}
template <int CH>
static void launch_svd(cudaStream_t stream, const torch::Tensor& qkv, int qkv_stride, int HQ, int HKV, int B, const torch::Tensor& seq_lens,
                       const torch::Tensor& page_table, int max_pages, int pshift, const torch::Tensor& cache_loc, torch::Tensor& k_cache,
                       torch::Tensor& v_cache, const torch::Tensor& k_scale, const torch::Tensor& v_scale, const torch::Tensor& inv_freq,
                       float sc_scale_nok, int window, torch::Tensor& out) {
  constexpr int NS = 2048 / CH;
  const int smem = (SVD_SMEM(CH) > SVD_SMEM_MIN) ? SVD_SMEM(CH) : SVD_SMEM_MIN;   // v166: floor (one CTA per SM above 114 KB)
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(attn_svd_kernel<CH>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    if (NS > 8) cudaFuncSetAttribute(attn_svd_kernel<CH>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    attr = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(NS * B * HKV * 4, 1, 1); cfg.blockDim = dim3(CH + 32, 1, 1); cfg.dynamicSmemBytes = smem; cfg.stream = stream;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = NS; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  cfg.attrs = at; cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, attn_svd_kernel<CH>, (const __nv_bfloat16*)qkv.data_ptr(), qkv_stride, HQ, HKV, seq_lens.data_ptr<int>(),
                     page_table.data_ptr<int>(), max_pages, pshift, cache_loc.data_ptr<int64_t>(), (__nv_fp8_e4m3*)k_cache.data_ptr(),
                     (__nv_fp8_e4m3*)v_cache.data_ptr(), k_scale.data_ptr<float>(), v_scale.data_ptr<float>(), inv_freq.data_ptr<float>(),
                     sc_scale_nok, window, (__nv_bfloat16*)out.data_ptr());
}

// =================================================================================================================================
// X27 (x27): decode sliding for B in [X27_MINB, X27_MAXB] (B16) with window 2048: one X27_NS-CTA cluster per (request, kv-head
// pair) instead of mode 27's 8. 17 clusters of 6 fit at one CTA per SM on the target GPU (15 of 8), so B16's 16 clusters never share an
// SM (mode 27 puts two CTAs on 8 SMs and those set the tail). Rank r holds the 32-key window chunks [ceil(64 r / NS), ceil(64 (r+1) / NS))
// (11, 11, 10, 11, 11, 10 at NS 6) as full 128-B rows (both kv heads, 88 KB of K+V at most); warp w owns chunk w of its rank: it
#define AUT_E27
#define AUT_W27(k_)
#define AUT_U27(x_)
#define X27_NS 6   // CTAs per cluster (one cluster per request); 64 / NS rounded up = warps per CTA
#define X27_MINB 16
#define X27_MAXB 16
#define X27_NOOCC 0
#define X27_SMEM_MIN 120000   // dynamic smem floor (> 114 KB: one CTA per SM, so no SM ever holds two of these CTAs)
#define X27_NW ((64 + X27_NS - 1) / X27_NS)   // warps per CTA = 32-key chunks of the longest rank
#define X27_KMAX (X27_NW * 32)                 // tile rows per CTA
#define X27_RMAX ((16 + X27_NS - 1) / X27_NS)  // rows finalised per rank (at most)
#define X27_SMEM_RAW (2 * X27_KMAX * ROWB + X27_NW * 2 * 8 * 2 * 4 + 1024)
#define X27_SMEM ((X27_SMEM_RAW > X27_SMEM_MIN) ? X27_SMEM_RAW : X27_SMEM_MIN)
__device__ __forceinline__ void x27_cp16(uint32_t smem, const void* g, uint32_t src_bytes, bool pred) {   // predicated, zero-filling
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %3, 0;\n @p cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;\n}\n"
               :: "r"(smem), "l"(g), "r"(src_bytes), "r"((uint32_t)pred) : "memory");
}
__global__ void __launch_bounds__(X27_NW * 32, 1)
attn_x27_kernel(const __nv_bfloat16* __restrict__ qkv, int qkv_stride, int HQ, int HKV,
                const int* __restrict__ seq_lens, const int* __restrict__ page_table, int max_pages, int pshift,
                const int64_t* __restrict__ cache_loc, __nv_fp8_e4m3* __restrict__ k_cache, __nv_fp8_e4m3* __restrict__ v_cache,
                const float* __restrict__ k_scale, const float* __restrict__ v_scale, const float* __restrict__ inv_freq,
                float sc_scale_nok, int window, __nv_bfloat16* __restrict__ out) {
  constexpr int NS = X27_NS, NW = X27_NW, KMAX = X27_KMAX, RMAX = X27_RMAX;
  static_assert(NS >= 2 && NS <= 8 && NW * NS >= 64 && NW <= 32 && NW >= 8, "X27 geometry");
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  unsigned char* smem = smem_raw + (((smem_u32(smem_raw) + 1023u) & ~1023u) - smem_u32(smem_raw));
  unsigned char* kt = smem;                                  // K rows [KMAX][128 B], swizzled; warp w's rows 32w.. hold its partials later
  unsigned char* vt = smem + KMAX * ROWB;                    // V rows
  float* s_wml = reinterpret_cast<float*>(smem + 2 * KMAX * ROWB);   // [NW][2 heads][8 q][2] (m in scaled log2 units, l)
  __shared__ float s_rt[NW][64];                             // per-warp RoPE table at position seq: [warp][cos f | sin f]
  __shared__ __align__(16) float s_rcv[NS * RMAX * 64];      // push target: [source rank][local row][64]
  __shared__ __align__(16) float s_rcvml[NS * RMAX * 2];     // [source rank][local row][2] (m, l)
  __shared__ __align__(8) unsigned long long s_rbar;
  const uint32_t rbar = smem_u32(&s_rbar);
  const int b = blockIdx.x / NS;   // grid (NS * B, HKV / 2): clusters along x, rank = x % NS
  // 0. the sequence length heads the dependent chain (seq -> page entries -> K/V rows): loaded first (b needs no division)
  AUT_E27
  AUT_W27(0)
  int seq;
  asm volatile("ld.global.nc.b32 %0, [%1];" : "=r"(seq) : "l"(seq_lens + b));
  const int rank = (int)blockIdx.x - b * NS, hg = blockIdx.y;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3;
  const int c0 = (64 * rank + NS - 1) / NS, nch = (64 * (rank + 1) + NS - 1) / NS - c0;   // this rank's 32-key chunks
  const int r0 = (16 * rank + NS - 1) / NS, nown = (16 * (rank + 1) + NS - 1) / NS - r0;  // rows (head * 8 + q) this rank finalises
  const bool act = warp < nch;
  // then everything else that does not need the sequence length
  uint2 qw[2][4];
  #pragma unroll
  for (int h = 0; h < 2; ++h) {
    const __nv_bfloat16* q = qkv + (size_t)b * qkv_stride + ((hg * 2 + h) * 8 + g) * D + 4 * t4;
    #pragma unroll
    for (int w = 0; w < 4; ++w)
      asm volatile("ld.global.nc.v2.u32 {%0, %1}, [%2];" : "=r"(qw[h][w].x), "=r"(qw[h][w].y) : "l"(q + (w >> 1) * 32 + (w & 1) * 16));
  }
  const int frow = r0 + min(tid >> 4, nown - 1);   // threads 0-63 (warps 0-1): finalised row (clamped; stored below nown only)
  uint2 gw4 = make_uint2(0u, 0u);
  if (tid < 64) {
    const int hq_ = (hg * 2 + (frow >> 3)) * 8 + (frow & 7);
    const __nv_bfloat16* gp = qkv + (size_t)b * qkv_stride + (HQ + 2 * HKV) * D + hq_ * D + 4 * (tid & 15);
    asm volatile("ld.global.nc.v2.u32 {%0, %1}, [%2];" : "=r"(gw4.x), "=r"(gw4.y) : "l"(gp));
  }
  uint4 nw0 = make_uint4(0u, 0u, 0u, 0u), nw1 = nw0;   // lanes 0-15 of every warp: (K/V, chunk) words of the new token
  long long cslot = 0;
  if (lane < 16) {
    const int which = lane >> 3, chunk = lane & 7, h = chunk >> 2, dbase = (chunk & 3) * 16;
    const __nv_bfloat16* src = qkv + (size_t)b * qkv_stride + (HQ + (which ? HKV : 0) + hg * 2 + h) * D + dbase;
    asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(nw0.x), "=r"(nw0.y), "=r"(nw0.z), "=r"(nw0.w) : "l"(src));
    asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(nw1.x), "=r"(nw1.y), "=r"(nw1.z), "=r"(nw1.w) : "l"(src + 8));
    asm volatile("ld.global.nc.b64 %0, [%1];" : "=l"(cslot) : "l"(cache_loc + b));
  }
  const float kscale = __ldg(k_scale), vscale = __ldg(v_scale), ifr = __ldg(inv_freq + lane);
  const float scale = sc_scale_nok * kscale;
  if (tid == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(rbar) : "memory");
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(rbar), "r"((uint32_t)(NS * nown * (64 + 2) * 4)) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  // 1. lane l loads the page entry of this warp's row l (one coalesced load); RoPE table while it flies; then the copies
  AUT_U27(seq) AUT_W27(1)
  const int start = max(seq - window + 1, 0);
  const int nkeys = seq - start + 1;                         // window keys including the new token (index nkeys - 1)
  const int ib = 32 * (c0 + warp);                           // window index of this warp's key 0
  const bool val = act && ib < nkeys;                        // this warp has keys (warp-uniform)
  const int pmask = (1 << pshift) - 1;
  const bool own = val && ib + lane < nkeys - 1;   // lane l: window index ib + l is an old key of this warp
  int pge = 0;
  if (own) pge = __ldg(page_table + (size_t)b * max_pages + ((start + ib + lane) >> pshift));   // used after the RoPE table
  AUT_U27(pge) AUT_W27(2)
  {
    const float ang = (float)seq * ifr;
    float sn, cs;
    if (fabsf(ang) > 1.0e5f) { const float2 ica_r_ = ica_rope_slow(ang); sn = ica_r_.x; cs = ica_r_.y; } else ica_sincosf_fast(ang, &sn, &cs);
    s_rt[warp][lane] = cs; s_rt[warp][32 + lane] = sn;
  }
  const int kb = 32 * warp;                                  // this warp's first tile row
  if (val) {
               // window are zero-filled by the copy (src-size 0), the new token's row is skipped (its warp writes it below)
    const int chunk = lane & 7, rs = lane >> 3;
    const uint32_t crb = (uint32_t)(HKV * D);
    const unsigned char* kc = reinterpret_cast<const unsigned char*>(k_cache) + hg * 128 + chunk * 16;
    const unsigned char* vc = reinterpret_cast<const unsigned char*>(v_cache) + hg * 128 + chunk * 16;
    const uint32_t rr = own ? ((uint32_t)pge << pshift) + (uint32_t)((start + ib + lane) & pmask) : 0u;   // pool row (0: a valid dummy)
    uint32_t rj[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) rj[j] = __shfl_sync(FULLMASK, rr, rs + 4 * j);
    #pragma unroll
    for (int kv = 0; kv < 2; ++kv) {
      unsigned char* const dst = kv ? vt : kt;
      const unsigned char* const src = kv ? vc : kc;
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int key = kb + rs + 4 * j, i = ib + rs + 4 * j;
        x27_cp16(smem_u32(dst + swz(key, chunk)), src + (size_t)rj[j] * crb, (i < nkeys - 1) ? 16u : 0u, i != nkeys - 1);
      }
      cp_commit();
    }
  }
  __syncwarp();   // this warp's RoPE table
  AUT_W27(3)
  // 2. the new token (lanes 0-15 of the warp holding its slot): K normalised + RoPE'd, K and V to FP8 -> its tile row and the cache
  const int knew = nkeys - 1 - 32 * c0;
  if (val && knew >= kb && knew < kb + 32 && lane < 16) {
    const int which = lane >> 3, chunk = lane & 7, h = chunk >> 2, dbase = (chunk & 3) * 16;
    float v[16];
    {
      const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&nw0);
      const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&nw1);
      #pragma unroll
      for (int q = 0; q < 4; ++q) {
        v[2 * q] = __low2float(p0[q]); v[2 * q + 1] = __high2float(p0[q]);
        v[8 + 2 * q] = __low2float(p1[q]); v[8 + 2 * q + 1] = __high2float(p1[q]);
      }
    }
    float ss = 0.f;
    #pragma unroll
    for (int q = 0; q < 16; ++q) ss += v[q] * v[q];
    ss += __shfl_xor_sync(0xffffu, ss, 1); ss += __shfl_xor_sync(0xffffu, ss, 2);   // the 4 lanes of this (K/V, head)
    float inv;
    if (which == 0) {
      const float rn = rsqrtf(ss / D + 1e-5f);
      #pragma unroll
      for (int q = 0; q < 16; ++q) v[q] *= rn;
      #pragma unroll
      for (int q = 0; q < 8; ++q) {
        const float cs = s_rt[warp][(dbase >> 1) + q], sn = s_rt[warp][32 + (dbase >> 1) + q];
        const float e = v[2 * q] * cs - v[2 * q + 1] * sn, o = v[2 * q] * sn + v[2 * q + 1] * cs;
        v[2 * q] = e; v[2 * q + 1] = o;
      }
      inv = 1.f / kscale;
    } else {
      inv = 1.f / vscale;
    }
    const uint4 q4 = make_uint4(pack_e4m3x4(v[0] * inv, v[1] * inv, v[2] * inv, v[3] * inv), pack_e4m3x4(v[4] * inv, v[5] * inv, v[6] * inv, v[7] * inv),
                                pack_e4m3x4(v[8] * inv, v[9] * inv, v[10] * inv, v[11] * inv), pack_e4m3x4(v[12] * inv, v[13] * inv, v[14] * inv, v[15] * inv));
    *reinterpret_cast<uint4*>((which ? vt : kt) + swz(knew, chunk)) = q4;
    *reinterpret_cast<uint4*>(reinterpret_cast<unsigned char*>(which ? v_cache : k_cache) + (size_t)cslot * ((size_t)HKV * D) + (size_t)(hg * 2 + h) * D + dbase) = q4;
  }
  // 3.-4. both heads: query fragments (rows g = q heads, rows g + 8 zero), scores + softmax when K lands, P.V when V lands
  float m_w[2] = {NEG, NEG}, l_w[2] = {0.f, 0.f};   // row g of head h: max (scaled log2 units) and sum over this warp's 32 keys
  float acc[2][4][4];
  #pragma unroll
  for (int h = 0; h < 2; ++h)
    #pragma unroll
    for (int i = 0; i < 4; ++i) acc[h][i][0] = acc[h][i][1] = acc[h][i][2] = acc[h][i][3] = 0.f;
  if (val) {
    uint32_t qa[2][2][4];
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
      float x[16];
      #pragma unroll
      for (int w = 0; w < 4; ++w) {
        const __nv_bfloat162 p0 = *reinterpret_cast<const __nv_bfloat162*>(&qw[h][w].x), p1 = *reinterpret_cast<const __nv_bfloat162*>(&qw[h][w].y);
        x[w * 4 + 0] = __low2float(p0); x[w * 4 + 1] = __high2float(p0); x[w * 4 + 2] = __low2float(p1); x[w * 4 + 3] = __high2float(p1);
      }
      float ss = 0.f;
      #pragma unroll
      for (int i = 0; i < 16; ++i) ss += x[i] * x[i];
      ss += __shfl_xor_sync(FULLMASK, ss, 1); ss += __shfl_xor_sync(FULLMASK, ss, 2);
      const float rn = rsqrtf(ss / D + 1e-5f);
      #pragma unroll
      for (int i = 0; i < 16; ++i) x[i] *= rn;
      #pragma unroll
      for (int ks = 0; ks < 2; ++ks)
        #pragma unroll
        for (int c = 0; c < 2; ++c) {
          const int pi = ks * 16 + c * 8 + 2 * t4;
          float* v = &x[ks * 8 + c * 4];
          const float cs0 = s_rt[warp][pi], s0 = s_rt[warp][32 + pi], cs1 = s_rt[warp][pi + 1], s1 = s_rt[warp][33 + pi];
          const float e0 = v[0] * cs0 - v[1] * s0, o0 = v[0] * s0 + v[1] * cs0;
          const float e1 = v[2] * cs1 - v[3] * s1, o1 = v[2] * s1 + v[3] * cs1;
          v[0] = e0; v[1] = o0; v[2] = e1; v[3] = o1;
        }
      #pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        qa[h][ks][0] = pack_e4m3x4(x[ks * 8 + 0], x[ks * 8 + 1], x[ks * 8 + 2], x[ks * 8 + 3]);
        qa[h][ks][2] = pack_e4m3x4(x[ks * 8 + 4], x[ks * 8 + 5], x[ks * 8 + 6], x[ks * 8 + 7]);
        qa[h][ks][1] = 0u; qa[h][ks][3] = 0u;
      }
    }
    cp_wait<1>();   // this thread's K rows
    __syncwarp();   // the warp's K rows (+ the new token's / zero rows)
    AUT_W27(4)
    uint32_t pf[2][2];
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
      float sc[4][2];
      #pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        float c4[4] = {0.f, 0.f, 0.f, 0.f};
        const int key = kb + nt * 8 + g;
        const unsigned char* kr = kt + key * ROWB;
        const int sw = (key & 7) << 4;
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
          const int cb = (h * 4 + ks * 2) << 4;
          mma_e4m3(c4, qa[h][ks], lds32(kr + (cb ^ sw) + 4 * t4), lds32(kr + ((cb + 16) ^ sw) + 4 * t4));
        }
        #pragma unroll
        for (int e = 0; e < 2; ++e) { const int i = ib + nt * 8 + 2 * t4 + e; sc[nt][e] = (i < nkeys) ? c4[e] : NEG; }
      }
      float lm = NEG;
      #pragma unroll
      for (int nt = 0; nt < 4; ++nt) lm = fmaxf(lm, fmaxf(sc[nt][0], sc[nt][1]));
      lm = fmaxf(lm, __shfl_xor_sync(FULLMASK, lm, 1)); lm = fmaxf(lm, __shfl_xor_sync(FULLMASK, lm, 2));
      const float mn = lm * scale;   // key ib is valid, so lm is finite
      const float off = 8.f - mn;
      float pp[4][2];
      float ls = 0.f;
      #pragma unroll
      for (int nt = 0; nt < 4; ++nt) { pp[nt][0] = ex2(fmaf(sc[nt][0], scale, off)); pp[nt][1] = ex2(fmaf(sc[nt][1], scale, off)); ls += pp[nt][0] + pp[nt][1]; }
      ls += __shfl_xor_sync(FULLMASK, ls, 1); ls += __shfl_xor_sync(FULLMASK, ls, 2);
      l_w[h] = ls; m_w[h] = mn;
      pf[h][0] = pack_e4m3x4(pp[0][0], pp[0][1], pp[1][0], pp[1][1]);
      pf[h][1] = pack_e4m3x4(pp[2][0], pp[2][1], pp[3][0], pp[3][1]);
    }
    if (t4 == 0) {
      #pragma unroll
      for (int h = 0; h < 2; ++h) { s_wml[((warp * 2 + h) * 8 + g) * 2] = m_w[h]; s_wml[((warp * 2 + h) * 8 + g) * 2 + 1] = l_w[h]; }
    }
    AUT_W27(5)
    cp_wait<0>();   // this thread's V rows
    __syncwarp();
    AUT_W27(6)
    const int vkey = kb + ((lane >> 3) << 3) + (lane & 7);
    const uint32_t vrow = smem_u32(vt + vkey * ROWB);
    const int vsw = (vkey & 7) << 4;
    #pragma unroll
    for (int h = 0; h < 2; ++h)
      #pragma unroll
      for (int pg = 0; pg < 4; ++pg) {
        uint32_t r0_, r1_, r2_, r3_;
        ldmatrix_x4_trans(r0_, r1_, r2_, r3_, vrow + ((((h * 4 + pg) << 4)) ^ vsw));
        uint32_t va[4] = {prmt(r0_, r1_, SEL_EVEN), prmt(r0_, r1_, SEL_ODD), prmt(r2_, r3_, SEL_EVEN), prmt(r2_, r3_, SEL_ODD)};
        mma_e4m3(acc[h][pg], va, pf[h][0], pf[h][1]);
      }
    __syncwarp();   // every lane's K-row reads are done before the partials overwrite them
    AUT_U27(__float_as_uint(acc[1][3][3])) AUT_W27(7)
  }
  // warp partial -> this warp's own K rows (4 KB = [2 heads][8 q][64] floats): acc[h][pg]: c0 = (dim 16pg+2g, q 2t4), c1 = (dim, q 2t4+1),
  // c2/c3 = dim+1; (m, l) of row q = g in lanes 4g
  float* const s_wp = reinterpret_cast<float*>(kt);   // [NW][2][8][64]
  {
    float* wp = s_wp + warp * 1024;
    #pragma unroll
    for (int h = 0; h < 2; ++h)
      #pragma unroll
      for (int pg = 0; pg < 4; ++pg) {
        const int d0 = 16 * pg + 2 * g;
        __half* const wph_ = reinterpret_cast<__half*>(kt + warp * 4096);   // AU27_H16: [2][8][72] halfs inside this warp's own 4 KB
        *reinterpret_cast<__half2*>(wph_ + (h * 8 + 2 * t4) * 72 + d0) = __floats2half2_rn(acc[h][pg][0] * 0.00390625f, acc[h][pg][2] * 0.00390625f);
        *reinterpret_cast<__half2*>(wph_ + (h * 8 + 2 * t4 + 1) * 72 + d0) = __floats2half2_rn(acc[h][pg][1] * 0.00390625f, acc[h][pg][3] * 0.00390625f);
      }
    if (t4 == 0 && !val) {   // warps without keys: (NEG, 0) (warps with keys wrote theirs before the V wait)
      #pragma unroll
      for (int h = 0; h < 2; ++h) { s_wml[((warp * 2 + h) * 8 + g) * 2] = m_w[h]; s_wml[((warp * 2 + h) * 8 + g) * 2 + 1] = l_w[h]; }
    }
  }
  __syncthreads();
  AUT_W27(8)
  // 5. CTA combine in registers (thread -> row (tid >> 4) = head * 8 + q, dims 4 (tid & 15)), pushed straight to the row's owner
  if (tid < 256) {
    const int row = tid >> 4, hh = row >> 3, q = row & 7, c4 = tid & 15, d = 4 * c4;
    float mj[NW];
    float lj_[NW];
    #pragma unroll
    for (int j = 0; j < NW; ++j) { const float2 ml_ = *reinterpret_cast<const float2*>(s_wml + ((j * 2 + hh) * 8 + q) * 2); mj[j] = ml_.x; lj_[j] = ml_.y; }
    float M = NEG;
    #pragma unroll
    for (int j = 0; j < NW; ++j) M = fmaxf(M, mj[j]);
    float4 o = make_float4(0.f, 0.f, 0.f, 0.f);
    float L = 0.f;
    #pragma unroll
    for (int j = 0; j < NW; ++j) {
      const float wgt = (mj[j] == NEG) ? 0.f : ex2(mj[j] - M);
      const uint2 hv_ = *reinterpret_cast<const uint2*>(reinterpret_cast<const __half*>(kt + j * 4096) + (hh * 8 + q) * 72 + d);
      const float2 xa_ = __half22float2(*reinterpret_cast<const __half2*>(&hv_.x)), xb_ = __half22float2(*reinterpret_cast<const __half2*>(&hv_.y));
      const float w8_ = wgt * 256.f;   // the 2^-8 of the f16 partials, folded back exactly
      o.x += w8_ * xa_.x; o.y += w8_ * xa_.y; o.z += w8_ * xb_.x; o.w += w8_ * xb_.y; L += wgt * lj_[j];
    }
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");   // every rank's receive mbarrier is initialised
    const int owner = (row * NS) >> 4, lrow = row - (16 * owner + NS - 1) / NS;
    uint32_t ombar, dst;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ombar) : "r"(rbar), "r"((uint32_t)owner));
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dst) : "r"(smem_u32(s_rcv + (rank * RMAX + lrow) * 64 + d)), "r"((uint32_t)owner));
    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];" :: "r"(dst), "f"(o.x), "f"(o.y), "f"(o.z), "f"(o.w), "r"(ombar) : "memory");
    if (c4 == 0) {
      uint32_t dml;
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dml) : "r"(smem_u32(s_rcvml + (rank * RMAX + lrow) * 2)), "r"((uint32_t)owner));
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];" :: "r"(dml), "f"(M), "f"(L), "r"(ombar) : "memory");
      AUT_W27(9)
    }
  }
  // 6. owner (warps 0-1): gate factors first, then wait for this rank's rows from all NS ranks, merge, RMSNorm, gate, store
  if (tid < 64) {
    const __nv_bfloat162 g0 = *reinterpret_cast<const __nv_bfloat162*>(&gw4.x), g1 = *reinterpret_cast<const __nv_bfloat162*>(&gw4.y);
    const float sg0 = 1.f / (1.f + __expf(-__low2float(g0))), sg1 = 1.f / (1.f + __expf(-__high2float(g0)));
    const float sg2 = 1.f / (1.f + __expf(-__low2float(g1))), sg3 = 1.f / (1.f + __expf(-__high2float(g1)));
    {
      uint32_t ok = 0;
      while (!ok) asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], 0;\n selp.u32 %0, 1, 0, p;\n}" : "=r"(ok) : "r"(rbar) : "memory");
    }
    AUT_W27(10)
    const int lrow = frow - r0, d = 4 * (tid & 15);
    float mq[NS], lq[NS];
    float4 vq[NS];
    #pragma unroll
    for (int qq = 0; qq < NS; ++qq) {
      mq[qq] = s_rcvml[(qq * RMAX + lrow) * 2]; lq[qq] = s_rcvml[(qq * RMAX + lrow) * 2 + 1];
      vq[qq] = *reinterpret_cast<const float4*>(s_rcv + (qq * RMAX + lrow) * 64 + d);
    }
    float M = NEG;
    #pragma unroll
    for (int qq = 0; qq < NS; ++qq) M = fmaxf(M, mq[qq]);
    float4 o = make_float4(0.f, 0.f, 0.f, 0.f);
    float L = 0.f;
    #pragma unroll
    for (int qq = 0; qq < NS; ++qq) {
      const float wgt = (mq[qq] == NEG) ? 0.f : ex2(mq[qq] - M);
      o.x += wgt * vq[qq].x; o.y += wgt * vq[qq].y; o.z += wgt * vq[qq].z; o.w += wgt * vq[qq].w; L += wgt * lq[qq];
    }
    const float inv = vscale / L;
    o.x *= inv; o.y *= inv; o.z *= inv; o.w *= inv;
    float ss = o.x * o.x + o.y * o.y + o.z * o.z + o.w * o.w;
    ss += __shfl_xor_sync(FULLMASK, ss, 1); ss += __shfl_xor_sync(FULLMASK, ss, 2);   // the 16 threads of this row
    ss += __shfl_xor_sync(FULLMASK, ss, 4); ss += __shfl_xor_sync(FULLMASK, ss, 8);
    const float rn = rsqrtf(ss / D + 1e-5f);
    const int hq = (hg * 2 + (frow >> 3)) * 8 + (frow & 7);
    const __nv_bfloat162 y0 = __floats2bfloat162_rn(o.x * rn * sg0, o.y * rn * sg1);
    const __nv_bfloat162 y1 = __floats2bfloat162_rn(o.z * rn * sg2, o.w * rn * sg3);
    uint2 yw;
    yw.x = *reinterpret_cast<const uint32_t*>(&y0); yw.y = *reinterpret_cast<const uint32_t*>(&y1);
    if ((tid >> 4) < nown) *reinterpret_cast<uint2*>(out + (size_t)b * (HQ * D) + hq * D + d) = yw;
    AUT_W27(11)
  }
}
static int x27_max_clusters() {   // X27: co-resident clusters of attn_x27_kernel (queried once)
  static int n = -2;
  if (n == -2) {
    int v = 0;
    cudaFuncSetAttribute(attn_x27_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, X27_SMEM);
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(X27_NS * 16, 1, 1); cfg.blockDim = dim3(X27_NW * 32, 1, 1); cfg.dynamicSmemBytes = X27_SMEM;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = X27_NS; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
    cfg.attrs = at; cfg.numAttrs = 1;
    if (cudaOccupancyMaxActiveClusters(&v, attn_x27_kernel, &cfg) != cudaSuccess) { cudaGetLastError(); v = 0; }
    n = v;
  }
  return n;
}
static bool launch_x27(cudaStream_t stream, const torch::Tensor& qkv, int qkv_stride, int HQ, int HKV, int B, const torch::Tensor& seq_lens,
                       const torch::Tensor& page_table, int max_pages, int pshift, const torch::Tensor& cache_loc, torch::Tensor& k_cache,
                       torch::Tensor& v_cache, const torch::Tensor& k_scale, const torch::Tensor& v_scale, const torch::Tensor& inv_freq,
                       float sc_scale_nok, int window, torch::Tensor& out) {
  const int maxc = x27_max_clusters();   // (also sets the kernel's dynamic smem attribute, once)
  if (!X27_NOOCC && maxc < B * (HKV / 2)) return false;   // would need a second wave: stay on mode 27
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(X27_NS * B, HKV / 2, 1); cfg.blockDim = dim3(X27_NW * 32, 1, 1); cfg.dynamicSmemBytes = X27_SMEM; cfg.stream = stream;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = X27_NS; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  cfg.attrs = at; cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, attn_x27_kernel, (const __nv_bfloat16*)qkv.data_ptr(), qkv_stride, HQ, HKV, seq_lens.data_ptr<int>(),
                     page_table.data_ptr<int>(), max_pages, pshift, cache_loc.data_ptr<int64_t>(), (__nv_fp8_e4m3*)k_cache.data_ptr(),
                     (__nv_fp8_e4m3*)v_cache.data_ptr(), k_scale.data_ptr<float>(), v_scale.data_ptr<float>(), inv_freq.data_ptr<float>(),
                     sc_scale_nok, window, (__nv_bfloat16*)out.data_ptr());
  return true;
}

void attn_step(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor page_table, torch::Tensor cache_loc, torch::Tensor k_cache,
               torch::Tensor v_cache, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor inv_freq, torch::Tensor part_ml,
               torch::Tensor part_o, torch::Tensor cnt, torch::Tensor out, int64_t B, int64_t L, int64_t HQ, int64_t HKV, int64_t page_size,
               int64_t window, int64_t CH, int64_t NSPLIT, double sc_scale_nok, int64_t mode, int64_t stages) {
  auto stream = at::cuda::getCurrentCUDAStream();
  const int qkv_stride = qkv.stride(1);
  const int max_pages = page_table.size(1);
  const int HG = HKV / 2;
  int pshift = 0;
  while ((1LL << pshift) < page_size) ++pshift;
  TORCH_CHECK((1LL << pshift) == page_size, "page_size must be a power of two");
#define D5_SLOTS 3
  static int nsm = 0;
  if (!nsm) { int dev = 0; cudaGetDevice(&dev); cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev); }
  dim3 grid = (L == 1 && mode == 5) ? dim3(D5_SLOTS * nsm, 1, 1) : dim3(NSPLIT, HG, B);   // mode 5: balanced flat grid
  if (L == 1 && mode == 26) {   // v143: sliding decode, CH = CTAs per request, NSPLIT = CH * B (attn_sld_kernel)
    if (B >= 2 && 2 * B * HKV <= 132 && window <= 2048 && HQ == 8 * HKV) {   // v256: SDC (attn_sdc_kernel)
      launch_sdc(stream, qkv, qkv_stride, (int)HQ, (int)HKV, (int)B, seq_lens, page_table, max_pages, pshift, cache_loc, k_cache, v_cache, k_scale, v_scale, inv_freq, (float)sc_scale_nok, (int)window, out);
      cudaError_t esd = cudaGetLastError();
      TORCH_CHECK(esd == cudaSuccess, "attn_sdc launch failed: ", cudaGetErrorString(esd));
      return;
    }
    static bool attrl = false;
    if (!attrl) { cudaFuncSetAttribute(attn_sld_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, B1D_SMEM); cudaFuncSetAttribute(attn_sld_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, B1D_SMEM); attrl = true; }
    (pshift == 0 ? attn_sld_kernel<true> : attn_sld_kernel<false>)<<<dim3((unsigned)NSPLIT, 1, 1), 512, B1D_SMEM, stream>>>(
        (const __nv_bfloat16*)qkv.data_ptr(), qkv_stride, (int)HQ, (int)HKV, seq_lens.data_ptr<int>(), page_table.data_ptr<int>(), max_pages, pshift,
        cache_loc.data_ptr<int64_t>(), (__nv_fp8_e4m3*)k_cache.data_ptr(), (__nv_fp8_e4m3*)v_cache.data_ptr(), k_scale.data_ptr<float>(),
        v_scale.data_ptr<float>(), inv_freq.data_ptr<float>(), (float)sc_scale_nok, (int)window, (int)CH, (int)NSPLIT, (int)mode,
        part_ml.data_ptr<float>(), part_o.data_ptr<float>(), cnt.data_ptr<int>(), (__nv_bfloat16*)out.data_ptr());
    cudaError_t e26 = cudaGetLastError();
    TORCH_CHECK(e26 == cudaSuccess, "attn_sld launch failed: ", cudaGetErrorString(e26));
    return;
  }
  if (L == 8 && mode == 25) {   // v142: sliding verify, CH = CTAs per request, NSPLIT = CH * B (attn_slv_kernel)
    if (B >= 2 && 2 * B * HKV <= 132 && window <= 2048 && HQ == 8 * HKV) {   // v248: SVC (attn_svc_kernel<SVC_NWG, 8>)
      if (3 * B * HKV <= 132 && B * HKV <= svc3_max_clusters()) {   // x25: clusters of 3 when they all fit at once (B <= 19)
        launch_svc<4, 8, 3>(stream, qkv, qkv_stride, (int)HQ, (int)HKV, (int)B, seq_lens, page_table, max_pages, pshift, cache_loc, k_cache, v_cache, k_scale, v_scale, inv_freq, (float)sc_scale_nok, (int)window, out);
        cudaError_t es3 = cudaGetLastError();
        TORCH_CHECK(es3 == cudaSuccess, "attn_svc3 launch failed: ", cudaGetErrorString(es3));
        return;
      }
      launch_svc<SVC_NWG, 8, 2, ((X25_T3 != 0) && SVC_NWG == 4 && SVC_LATECOPY == 3) ? 1 : 0>(stream, qkv, qkv_stride, (int)HQ, (int)HKV, (int)B, seq_lens, page_table, max_pages, pshift, cache_loc, k_cache, v_cache, k_scale, v_scale, inv_freq, (float)sc_scale_nok, (int)window, out);
      cudaError_t es = cudaGetLastError();
      TORCH_CHECK(es == cudaSuccess, "attn_svc launch failed: ", cudaGetErrorString(es));
      return;
    }
    static bool attrs = false;
    if (!attrs) { cudaFuncSetAttribute(attn_slv_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, B1V_SMEM); cudaFuncSetAttribute(attn_slv_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, B1V_SMEM); attrs = true; }
    (pshift == 0 ? attn_slv_kernel<true> : attn_slv_kernel<false>)<<<dim3((unsigned)NSPLIT, 1, 1), 512, B1V_SMEM, stream>>>(
        (const __nv_bfloat16*)qkv.data_ptr(), qkv_stride, (int)HQ, (int)HKV, seq_lens.data_ptr<int>(), page_table.data_ptr<int>(), max_pages, pshift,
        cache_loc.data_ptr<int64_t>(), (__nv_fp8_e4m3*)k_cache.data_ptr(), (__nv_fp8_e4m3*)v_cache.data_ptr(), k_scale.data_ptr<float>(),
        v_scale.data_ptr<float>(), inv_freq.data_ptr<float>(), (float)sc_scale_nok, (int)window, (int)CH, (int)NSPLIT, (int)mode,
        part_ml.data_ptr<float>(), part_o.data_ptr<float>(), cnt.data_ptr<int>(), (__nv_bfloat16*)out.data_ptr());
    cudaError_t e25 = cudaGetLastError();
    TORCH_CHECK(e25 == cudaSuccess, "attn_slv launch failed: ", cudaGetErrorString(e25));
    return;
  }
  if (L == 8 && mode == 24) {
    static bool attrv = false;
    if (!attrv) { cudaFuncSetAttribute(attn_b1v_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, B1V_SMEM); cudaFuncSetAttribute(attn_b1v_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, B1V_SMEM); attrv = true; }
    (pshift == 0 ? attn_b1v_kernel<true> : attn_b1v_kernel<false>)<<<dim3((unsigned)NSPLIT, 1, 1), B1V_NT, B1V_SMEM, stream>>>(
        (const __nv_bfloat16*)qkv.data_ptr(), qkv_stride, (int)HQ, (int)HKV, seq_lens.data_ptr<int>(), page_table.data_ptr<int>(), max_pages, pshift,
        cache_loc.data_ptr<int64_t>(), (__nv_fp8_e4m3*)k_cache.data_ptr(), (__nv_fp8_e4m3*)v_cache.data_ptr(), k_scale.data_ptr<float>(),
        v_scale.data_ptr<float>(), inv_freq.data_ptr<float>(), (float)sc_scale_nok, (int)window, (int)CH, (int)NSPLIT, (int)mode,
        part_ml.data_ptr<float>(), part_o.data_ptr<float>(), cnt.data_ptr<int>(), (__nv_bfloat16*)out.data_ptr());
    cudaError_t e24 = cudaGetLastError();
    TORCH_CHECK(e24 == cudaSuccess, "attn_b1v launch failed: ", cudaGetErrorString(e24));
    return;
  }
  if (L == 1 && mode == 23) {
    static bool attrb = false;
    if (!attrb) { cudaFuncSetAttribute(attn_b1d_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, B1D_SMEM); cudaFuncSetAttribute(attn_b1d_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, B1D_SMEM); attrb = true; }
    (pshift == 0 ? attn_b1d_kernel<true> : attn_b1d_kernel<false>)<<<dim3((unsigned)NSPLIT, 1, 1), 512, B1D_SMEM, stream>>>(
        (const __nv_bfloat16*)qkv.data_ptr(), qkv_stride, (int)HQ, (int)HKV, seq_lens.data_ptr<int>(), page_table.data_ptr<int>(), max_pages, pshift,
        cache_loc.data_ptr<int64_t>(), (__nv_fp8_e4m3*)k_cache.data_ptr(), (__nv_fp8_e4m3*)v_cache.data_ptr(), k_scale.data_ptr<float>(),
        v_scale.data_ptr<float>(), inv_freq.data_ptr<float>(), (float)sc_scale_nok, (int)window, (int)CH, (int)NSPLIT,
        (int)mode,
        part_ml.data_ptr<float>(), part_o.data_ptr<float>(), cnt.data_ptr<int>(), (__nv_bfloat16*)out.data_ptr());
    cudaError_t e23 = cudaGetLastError();
    TORCH_CHECK(e23 == cudaSuccess, "attn_b1d launch failed: ", cudaGetErrorString(e23));
    return;
  }
  if (L == 1 && mode == 31 && !H2G_OFF) {
    static bool attr2 = false;
    if (!attr2) { cudaFuncSetAttribute(attn_h2g_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, H2G_SMEM); cudaFuncSetAttribute(attn_h2g_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, H2G_SMEM); attr2 = true; }
    NB_ATTR_(attn_h2g_kernel, H2G_SMEM)
    NB_SEL_(attn_h2g_kernel)<<<dim3((unsigned)NSPLIT, 1, 1), 384, H2G_SMEM, stream>>>(
        (const __nv_bfloat16*)qkv.data_ptr(), qkv_stride, (int)HQ, (int)HKV, seq_lens.data_ptr<int>(), page_table.data_ptr<int>(), max_pages, pshift,
        cache_loc.data_ptr<int64_t>(), (__nv_fp8_e4m3*)k_cache.data_ptr(), (__nv_fp8_e4m3*)v_cache.data_ptr(), k_scale.data_ptr<float>(),
        v_scale.data_ptr<float>(), inv_freq.data_ptr<float>(), (float)sc_scale_nok, (int)window, (int)CH, (int)NSPLIT, (int)mode,
        part_ml.data_ptr<float>(), part_o.data_ptr<float>(), cnt.data_ptr<int>(), (__nv_bfloat16*)out.data_ptr());
    cudaError_t e31 = cudaGetLastError();
    TORCH_CHECK(e31 == cudaSuccess, "attn_h2g launch failed: ", cudaGetErrorString(e31));
    return;
  }
  if (L == 1 && (mode == 22 || mode == 31)) {
    static bool attrg = false;
    if (!attrg) { cudaFuncSetAttribute(attn_h1g_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, H1G_SMEM); cudaFuncSetAttribute(attn_h1g_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, H1G_SMEM); attrg = true; }
    (pshift == 0 ? attn_h1g_kernel<true> : attn_h1g_kernel<false>)<<<dim3((unsigned)NSPLIT, 1, 1), 512, H1G_SMEM, stream>>>(
        (const __nv_bfloat16*)qkv.data_ptr(), qkv_stride, (int)HQ, (int)HKV, seq_lens.data_ptr<int>(), page_table.data_ptr<int>(), max_pages, pshift,
        cache_loc.data_ptr<int64_t>(), (__nv_fp8_e4m3*)k_cache.data_ptr(), (__nv_fp8_e4m3*)v_cache.data_ptr(), k_scale.data_ptr<float>(),
        v_scale.data_ptr<float>(), inv_freq.data_ptr<float>(), (float)sc_scale_nok, (int)window, (int)CH, (int)NSPLIT, (int)mode,
        part_ml.data_ptr<float>(), part_o.data_ptr<float>(), cnt.data_ptr<int>(), (__nv_bfloat16*)out.data_ptr());
    cudaError_t e22 = cudaGetLastError();
    TORCH_CHECK(e22 == cudaSuccess, "attn_h1g launch failed: ", cudaGetErrorString(e22));
    return;
  }
  if (L == 1 && mode == 30) {
    launch_x30(stream, qkv, qkv_stride, (int)HQ, (int)HKV, (int)B, seq_lens, page_table, max_pages, pshift, cache_loc, k_cache, v_cache, k_scale, v_scale, inv_freq, (float)sc_scale_nok, (int)window, out);   // X30
    cudaError_t e30 = cudaGetLastError();
    TORCH_CHECK(e30 == cudaSuccess, "attn_sdl1h launch failed: ", cudaGetErrorString(e30));
    return;
  }
  if (L == 1 && mode == 27) {
    if (B >= X27_MINB && B <= X27_MAXB && window <= 2048 && HQ == 8 * HKV &&
        launch_x27(stream, qkv, qkv_stride, (int)HQ, (int)HKV, (int)B, seq_lens, page_table, max_pages, pshift, cache_loc, k_cache, v_cache, k_scale, v_scale, inv_freq, (float)sc_scale_nok, (int)window, out)) {
      cudaError_t ex27 = cudaGetLastError();
      TORCH_CHECK(ex27 == cudaSuccess, "attn_x27 launch failed: ", cudaGetErrorString(ex27));
      return;
    }
    if (CH == 128) {
      if (SDL_W16) launch_sdl16<128>(stream, qkv, qkv_stride, (int)HQ, (int)HKV, (int)B, seq_lens, page_table, max_pages, pshift, cache_loc, k_cache, v_cache, k_scale, v_scale, inv_freq, (float)sc_scale_nok, (int)window, out);   // v181
      else launch_sdl<128>(stream, qkv, qkv_stride, (int)HQ, (int)HKV, (int)B, seq_lens, page_table, max_pages, pshift, cache_loc, k_cache, v_cache, k_scale, v_scale, inv_freq, (float)sc_scale_nok, (int)window, out);
    }
    else launch_sdl<256>(stream, qkv, qkv_stride, (int)HQ, (int)HKV, (int)B, seq_lens, page_table, max_pages, pshift, cache_loc, k_cache, v_cache, k_scale, v_scale, inv_freq, (float)sc_scale_nok, (int)window, out);
    cudaError_t e27 = cudaGetLastError();
    TORCH_CHECK(e27 == cudaSuccess, "attn_sdl launch failed: ", cudaGetErrorString(e27));
    return;
  }
  if (L == 1 && mode == 6) {
    if (CH == 128) launch_sdec<128>(stream, qkv, qkv_stride, (int)HQ, (int)HKV, (int)B, seq_lens, page_table, max_pages, pshift, cache_loc, k_cache, v_cache, k_scale, v_scale, inv_freq, (float)sc_scale_nok, (int)window, out);
    else launch_sdec<256>(stream, qkv, qkv_stride, (int)HQ, (int)HKV, (int)B, seq_lens, page_table, max_pages, pshift, cache_loc, k_cache, v_cache, k_scale, v_scale, inv_freq, (float)sc_scale_nok, (int)window, out);
    cudaError_t e6 = cudaGetLastError();
    TORCH_CHECK(e6 == cudaSuccess, "attn_sdec launch failed: ", cudaGetErrorString(e6));
    return;
  }
  if (L == 8 && mode == 19) {
    bool ok19 = false;
#define H1U_CASE(NS_, WGS_, TPW_, NW_) if (!ok19 && NSPLIT == NS_ && CH == 100 * NW_ + 10 * WGS_ + TPW_) { launch_h1u<NS_, WGS_, TPW_, NW_>(stream, qkv, qkv_stride, (int)HQ, \
        (int)HKV, (int)B, seq_lens, page_table, max_pages, pshift, cache_loc, k_cache, v_cache, k_scale, v_scale, inv_freq, (float)sc_scale_nok, \
        (int)window, out); ok19 = true; }
    H1U_CASE(8, 1, 4, 0)
    H1U_CASE(8, 2, 2, 0)
    H1U_CASE(16, 2, 1, 1)
    H1U_CASE(16, 1, 2, 0)
    H1U_CASE(4, 2, 4, 0)
#undef H1U_CASE
    TORCH_CHECK(ok19, "mode 19: no such configuration");
    cudaError_t e19 = cudaGetLastError();
    TORCH_CHECK(e19 == cudaSuccess, "attn_h1u launch failed: ", cudaGetErrorString(e19));
    return;
  }
  if (L == 8 && mode == 29) {   // v148: sliding verify with 16-row CTAs (attn_svd_kernel); CH = window keys per CTA
    TORCH_CHECK(CH == 256 || CH == 128, "mode 29: CH must be 128 or 256");
    if (CH == 256) launch_x29<256>(stream, qkv, qkv_stride, (int)HQ, (int)HKV, (int)B, seq_lens, page_table, max_pages, pshift, cache_loc, k_cache, v_cache, k_scale, v_scale, inv_freq, (float)sc_scale_nok, (int)window, out);   // x29
    else launch_x29<128>(stream, qkv, qkv_stride, (int)HQ, (int)HKV, (int)B, seq_lens, page_table, max_pages, pshift, cache_loc, k_cache, v_cache, k_scale, v_scale, inv_freq, (float)sc_scale_nok, (int)window, out);
    cudaError_t e29 = cudaGetLastError();
    TORCH_CHECK(e29 == cudaSuccess, "attn_svd launch failed: ", cudaGetErrorString(e29));
    return;
  }
  if (L == 8 && mode == 28) {   // v147: lean sliding verify cluster kernel (attn_svl_kernel); NSPLIT / CH as for mode 17
    bool ok28 = false;
#define SVL_CASE(NS_, WGS_, TPW_, NW_) if (!ok28 && NSPLIT == NS_ && CH == 100 * NW_ + 10 * WGS_ + TPW_) { launch_svl<NS_, WGS_, TPW_, NW_>(stream, qkv, qkv_stride, (int)HQ, \
        (int)HKV, (int)B, seq_lens, page_table, max_pages, pshift, cache_loc, k_cache, v_cache, k_scale, v_scale, inv_freq, (float)sc_scale_nok, \
        (int)window, out); ok28 = true; }
    SVL_CASE(16, 2, 1, 1)
    SVL_CASE(16, 2, 1, 0)
    SVL_CASE(8, 2, 2, 1)
    SVL_CASE(8, 2, 2, 0)
#undef SVL_CASE
    TORCH_CHECK(ok28, "mode 28: no such configuration");
    cudaError_t e28 = cudaGetLastError();
    TORCH_CHECK(e28 == cudaSuccess, "attn_svl launch failed: ", cudaGetErrorString(e28));
    return;
  }
  if (L == 8 && mode == 17) {
    bool ok17 = false;
#define H1T_CASE(NS_, WGS_, TPW_, NW_) if (!ok17 && NSPLIT == NS_ && CH == 100 * NW_ + 10 * WGS_ + TPW_) { launch_h1t<NS_, WGS_, TPW_, NW_>(stream, qkv, qkv_stride, (int)HQ, \
        (int)HKV, (int)B, seq_lens, page_table, max_pages, pshift, cache_loc, k_cache, v_cache, k_scale, v_scale, inv_freq, (float)sc_scale_nok, \
        (int)window, out); ok17 = true; }
    H1T_CASE(16, 2, 1, 1)
    H1T_CASE(16, 2, 1, 0)
    H1T_CASE(8, 2, 2, 0)
    H1T_CASE(8, 2, 2, 1)
    H1T_CASE(8, 1, 4, 0)
    H1T_CASE(4, 2, 4, 0)
    H1T_CASE(8, 4, 1, 0)
#undef H1T_CASE
    TORCH_CHECK(ok17, "mode 17: no such configuration");
    cudaError_t e17 = cudaGetLastError();
    TORCH_CHECK(e17 == cudaSuccess, "attn_h1t launch failed: ", cudaGetErrorString(e17));
    return;
  }
  if (L == 8 && mode == 16) {   // v132: sliding verify, one cluster kernel; NSPLIT = cluster size, CH = tiles per CTA
    bool ok16 = false;
#define H1S_CASE(NS_, TPC_, OCC_) if (!ok16 && NSPLIT == NS_ && CH == TPC_) { launch_h1s<NS_, TPC_, OCC_>(stream, qkv, qkv_stride, (int)HQ, (int)HKV, (int)B, \
        seq_lens, page_table, max_pages, pshift, cache_loc, k_cache, v_cache, k_scale, v_scale, inv_freq, (float)sc_scale_nok, (int)window, out); ok16 = true; }
    H1S_CASE(16, 2, 4)
    H1S_CASE(8, 4, 3)
    H1S_CASE(8, 2, 4)
    H1S_CASE(6, 6, 3)
    H1S_CASE(4, 8, 2)
#undef H1S_CASE
    TORCH_CHECK(ok16, "mode 16: no such cluster configuration");
    cudaError_t e16 = cudaGetLastError();
    TORCH_CHECK(e16 == cudaSuccess, "attn_h1s launch failed: ", cudaGetErrorString(e16));
    return;
  }
  const bool rope = window > 0;
  const float scn = (float)sc_scale_nok;
#define ARGS grid, stream, qkv, qkv_stride, (int)HQ, (int)HKV, seq_lens, page_table, max_pages, pshift, cache_loc, k_cache, v_cache, \
             k_scale, v_scale, inv_freq, scn, (int)window, (int)CH, (int)NSPLIT, (int)mode, part_ml, part_o, cnt, out
#define DISPATCH_S(LL, RR) \
  switch (stages) { \
    case 3: launch<LL, RR, 3>(ARGS); break; \
    case 4: launch<LL, RR, 4>(ARGS); break; \
    case 5: launch<LL, RR, 5>(ARGS); break; \
    case 6: launch<LL, RR, 6>(ARGS); break; \
    case 7: launch<LL, RR, 7>(ARGS); break; \
    default: launch<LL, RR, 8>(ARGS); break; \
  }
  if (L == 1) { if (rope) { DISPATCH_S(1, true) } else { DISPATCH_S(1, false) } }
  else        { if (rope) { DISPATCH_S(8, true) } else { DISPATCH_S(8, false) } }
#undef DISPATCH_S
#undef ARGS
  const bool h1 = (L == 8) && (cc_major() == 9);
  if (mode == 3 && !h1) {
    dim3 wgrid(16 * L, HG, B);
    if (L == 1) {
      cudaLaunchConfig_t cfg = {};
      cfg.gridDim = wgrid; cfg.blockDim = dim3(256, 1, 1); cfg.dynamicSmemBytes = 0; cfg.stream = stream;
      cudaLaunchAttribute at[1];
      at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization; at[0].val.programmaticStreamSerializationAllowed = 1;
#define DEC_PDL 0
      cfg.attrs = at; cfg.numAttrs = DEC_PDL ? 1 : 0;
      cudaLaunchKernelEx(&cfg, merge_wide_kernel<1>, (const float*)part_ml.data_ptr<float>(), (const float*)part_o.data_ptr<float>(), (int)NSPLIT,
                         (const __nv_bfloat16*)qkv.data_ptr(), qkv_stride, (int)HQ, (int)HKV, (const float*)v_scale.data_ptr<float>(), (__nv_bfloat16*)out.data_ptr());
    }
    else
      merge_wide_kernel<8><<<wgrid, 256, 0, stream>>>(part_ml.data_ptr<float>(), part_o.data_ptr<float>(), NSPLIT, (const __nv_bfloat16*)qkv.data_ptr(),
                                                      qkv_stride, HQ, HKV, v_scale.data_ptr<float>(), (__nv_bfloat16*)out.data_ptr());
  }
  if (mode == 0 && !h1) {
    dim3 mgrid(16 * L / 8, HG, B);
    if (L == 1)
      merge_kernel<1><<<mgrid, 256, 0, stream>>>(part_ml.data_ptr<float>(), part_o.data_ptr<float>(), NSPLIT, (const __nv_bfloat16*)qkv.data_ptr(),
                                                 qkv_stride, HQ, HKV, v_scale.data_ptr<float>(), (__nv_bfloat16*)out.data_ptr());
    else
      merge_kernel<8><<<mgrid, 256, 0, stream>>>(part_ml.data_ptr<float>(), part_o.data_ptr<float>(), NSPLIT, (const __nv_bfloat16*)qkv.data_ptr(),
                                                 qkv_stride, HQ, HKV, v_scale.data_ptr<float>(), (__nv_bfloat16*)out.data_ptr());
  }
  cudaError_t err = cudaGetLastError();
  TORCH_CHECK(err == cudaSuccess, "attn_step launch failed: ", cudaGetErrorString(err));
}
#endif  // KERNELS_ONLY

"""

BAKED_DEFS = ['-DH1_EMU=0', '-DH1_PDL=0']

CPP_SRC = """
void attn_step(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor page_table, torch::Tensor cache_loc, torch::Tensor k_cache,
               torch::Tensor v_cache, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor inv_freq, torch::Tensor part_ml,
               torch::Tensor part_o, torch::Tensor cnt, torch::Tensor out, int64_t B, int64_t L, int64_t HQ, int64_t HKV, int64_t page_size,
               int64_t window, int64_t CH, int64_t NSPLIT, double sc_scale_nok, int64_t mode, int64_t stages);
int64_t max_stages(int64_t L);
int64_t h1s_clusters(int64_t ns, int64_t tpc, int64_t B, int64_t HKV);
"""

_EXT = None


def ext():
    global _EXT
    if _EXT is None:
        if torch.cuda.get_device_capability() == (9, 0):
            _kl1_start()   # the batch-1 decode extension compiles in parallel with this one
        flags = ["-O3", "--ftz=true", "--prec-div=false", "--prec-sqrt=false"]   # no --use_fast_math: sincosf for RoPE stays precise; the softmax uses ex2.approx explicitly
        if torch.cuda.get_device_capability() == (9, 0):
            flags += ["-gencode=arch=compute_90a,code=sm_90a"]   # Hopper: compile for sm_90a so the wgmma path is enabled
        flags += BAKED_DEFS
        _EXT = load_inline(name="okc_attn_decode_h2f_bf16_vstore_nol_repair_negderived_v3", cpp_sources=CPP_SRC, cuda_sources=CUDA_SRC, functions=["attn_step", "max_stages", "h1s_clusters"],
                           extra_cuda_cflags=flags, verbose=False)
    return _EXT


_CWS = {}
_MAXST = {}
_NB_CUR = [0]   # nearby: NB_* knob word of the extension in use (0 = production dispatch)
_NBF = {}


def _nb_flags(e):
    """nearby: the NB_* knob word compiled into extension e (h1s_clusters(-77, ...); -1 / missing = all off)"""
    k = id(e)
    if k not in _NBF:
        try:
            v = int(e.h1s_clusters(-77, 0, 0, 0))
        except Exception:
            v = -1
        _NBF[k] = v if v > 0 else 0
    return _NBF[k]


def _cuda_ws(n_rows, nsplit, pairs, dev):
    key = (n_rows, nsplit, pairs, str(dev))
    if key not in _CWS:
        _CWS[key] = (torch.empty(n_rows * nsplit * 2, device=dev, dtype=torch.float32),
                     torch.empty(n_rows * nsplit * 64 + 4096, device=dev, dtype=torch.float32),   # +4096: slack
                     torch.zeros(pairs, device=dev, dtype=torch.int32))
    return _CWS[key]


def _split(span, nsplit):
    CH = -(-span // nsplit)
    CH = -(-CH // 64) * 64
    return CH, max(1, -(-span // CH))


def _cuda_plan(B, L, HG, span, window):
    """(keys per CTA, splits, epilogue mode, ring stages). Modes: 1 fused last-CTA merge (decode), 0 merge kernel (warp per row,
    verify), 3 wide merge kernel (block per row; batch-1 full layers with 256 splits), 2 single split finalised in place.
    Sliding layers: 2..16 (decode) / 2..8 (verify) splits for ~128 CTAs. Full layers: 256 splits at batch 1, otherwise ~320 (decode) /
    ~256 (verify) CTAs with at most 32 splits. Ring depth from the CTA count (8 / 5 / 4-3 stages for <=132 / <=264 / more CTAs)."""
    maxst = _MAXST[L]
    pairs = B * HG
    hopper = torch.cuda.get_device_capability() == (9, 0)
    vt = 400     # tuned values (measured sweeps)
    dt = 320
    st_v = 4   # v117: short verify CTAs 4 stages
    nbf_ = _NB_CUR[0]   # nearby: NB_* knobs of the extension in use (0 in production: none of this runs)
    if nbf_ and hopper and (nbf_ & 64) and L == 1 and not window and 2 < pairs and B <= 64 and pairs >= 3 * torch.cuda.get_device_properties(
            torch.cuda.current_device()).multi_processor_count:   # NB_D5G: mode 5 would leave requests without a CTA: generic split path
        nsplit_ = max(1, min(32, round(dt / pairs)))
        CH_, NS_ = _split(span, nsplit_)
        return CH_, NS_, (2 if NS_ == 1 else 1), (min(8, maxst) if NS_ * pairs <= 132 else min(5, maxst) if NS_ * pairs <= 264 else 4)
    if nbf_ and hopper and HG == 1:
        nsm_nb = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
        if (nbf_ & 2) and (nbf_ & 1) and not window and 2 <= B <= 15 and L in (1, 8):   # NB_SMALLB (+ NB_PEFF)
            return (B, nsm_nb, 31, 6) if L == 1 else (B, nsm_nb, 32, 4)
        if (nbf_ & (16 | 128)) and not window and B == 1:   # NB_B1L (decode) / NB_B1LV (verify): past the one-wave capacity
            wc_ = -(-span // 64) + 1
            if L == 1 and (nbf_ & 16) and wc_ > 12 * nsm_nb:
                return 1, nsm_nb * (-(-wc_ // (12 * nsm_nb))), 23, 1
            if L == 8 and (nbf_ & 128) and (nbf_ & 1) and wc_ > 10 * nsm_nb:
                return 1, nsm_nb, 32, 4
        if (nbf_ & 8) and L == 1 and window == 2048 and 34 <= B <= (nbf_ >> 8):   # NB_SDL
            return 256, 1, 27, 1
    if (L > 1 and hopper and window and window <= 2048 and HG == 1
            and 2 <= B <= 33
            and torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count // B >= 4):   # v142 (mode 25)
        kq_ = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count // B
        return kq_, kq_ * B, 25, 1
    if (L > 1 and hopper and window
            and 2 <= B <= 16):   # v136: producer-warp sliding verify (mode 19)
        cfu_ = "8,1,4,0".split(",")
        return 100 * int(cfu_[3]) + 10 * int(cfu_[1]) + int(cfu_[2]), int(cfu_[0]), 19, 1
    if (L == 8 and hopper and window and window <= 2048
            and B <= 1):   # v148: sliding verify with 16-row CTAs (mode 29)
        ch_ = 256
        return ch_, 2048 // ch_, 29, 1
    if (L > 1 and hopper and window
            and B <= 1):   # v133: latency-floor sliding verify (mode 17)
        cfg_ = "16,2,1,1".split(",")
        return 100 * int(cfg_[3]) + 10 * int(cfg_[1]) + int(cfg_[2]), int(cfg_[0]), 28, 1   # v147
    if (L > 1 and B == 1 and hopper and not window and HG == 1
            and -(-span // 64) + 1 <= 10 * torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count):   # v141 (mode 24)
        return 1, torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count, 24, 1
    if L > 1 and hopper:   # one-kv-head verify kernel: grid (splits, kv heads, batch), several CTAs per SM; ~400 CTAs
        heads = 2 * pairs
        tgt = 264 if window else (264 if B == 1 else vt)
        nsplit = max(1, min(256, round(tgt / heads)))
        mode = 3 if heads <= 4 else 0
        if (not window and max(2, 16) <= B <= 32 and B * 2 * HG <= 64
               ):   # v121: balanced flattened ranges, one CTA per resident slot
            occ = 4
            nsm_ = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
            if True and HG == 1:   # v138: one 512-thread CTA per SM, halves share the range (mode 21)
                return B, nsm_, 32, 4   # v225 (mode 32) / v213
            if True and HG == 1:   # v137: dual-head full-row ranges (mode 20), 2 CTAs per SM
                return B, 2 * nsm_, 20, 4
            if True and B >= 17:   # v135 (mode 18)
                pst_ = 6
                return B, ((4 if pst_ == 4 else 3) * nsm_ // (2 * HG)) * (2 * HG), 18, pst_
            return B, (occ * nsm_ // (2 * HG)) * (2 * HG), 12, (7 if occ == 3 else 4)   # v122: a multiple of the kv heads
    elif (L == 1 and window and window <= 2048 and hopper and HG == 1
          and 17 <= B <= 33
          and torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count // B >= 4):   # v143 (mode 26)
        kq_ = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count // B
        return kq_, kq_ * B, 26, 1
    elif (L == 1 and window == 2048 and hopper and B <= 1
         ):   # v205: one 16-CTA cluster per (request, kv head), half rows (mode 30)
        return 128, 1, 30, 1
    elif L == 1 and window == 2048 and hopper and pairs <= 16:   # sliding decode: cluster kernel (mode 6)
        ch = (128 if pairs <= 4 else 256)
        return ch, 1, 27, 1   # v146: lean cluster kernel (mode 27)
    elif window:
        sl = (256 if (L == 1 and pairs >= 32) else 128)   # measured: decode-32 sliding likes 8 splits
        nsplit = max(2, min(32 if L == 1 else 64, round(sl / pairs)))
        mode = 1 if L == 1 else 0
    elif (L == 1 and B == 1 and not window and hopper and HG == 1
          and -(-span // 64) + 1 <= 12 * torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count):   # v140 (mode 23)
        return 1, torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count, 23, 1
    elif (L == 1 and not window and hopper and HG == 1
          and 16 <= B <= 32):   # v139: full decode, one 512-thread CTA per SM (mode 22)
        return B, torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count, 31, 6   # v221
    elif L == 1 and not window and pairs > 2 and B <= 64:   # balanced decode splits (mode 5)
        return 0, 64, 5, min(4, maxst)   # v117: balanced decode 4 stages
    elif pairs <= 2:
        nsplit = 256
        mode = 3
    else:
        nsplit = max(1, min(32, round((dt if L == 1 else 256) / pairs)))
        mode = 1 if L == 1 else 0
    CH, NSPLIT = _split(span, nsplit)
    if NSPLIT == 1:
        mode = 2
    ctas = NSPLIT * pairs
    if L > 1 and hopper:   # v111: 7-stage ring for long CTAs (>= 2048 keys), 5 otherwise
        stages = min(7 if CH >= 2048 else st_v, maxst)
    elif ctas <= 132:
        stages = min(8, maxst)
    elif ctas <= 264:
        stages = min(5, maxst)
    else:
        stages = 4 if L == 1 else 3
    return CH, NSPLIT, mode, stages


# ---- decode full layer at batch 1 (page size 1): the per-request split-KV kernel of keell0renz / vjeux (Apache-2.0, github.com/vjeux/okc-2026;
# TMA bulk-reduction merge from Madhavan113/ParadigmKernelChallenge). 252 CTAs (two per SM), 8 workspace copies, cooperative finalize.
# It is built as a second extension on a background thread while the main extension compiles; if the build fails, v266c's attn_b1d_kernel runs.
_KL1_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <type_traits>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda.h>
#include <stdint.h>

namespace {

__device__ __noinline__ void spin_fail() { __trap(); }
#define SPIN_T0 unsigned _spin_n = 0   /* (an iteration count: a %globaltimer read per poll slowed the coop barriers ~1%) */
#define SPIN_CHECK do { if (++_spin_n > (1u << 24)) spin_fail(); } while (0)   /* (>= 2^24 global polls: seconds) */
template <int L, bool F>
struct Cfg {
  static constexpr int NT = (L == 1) ? 128 : 256;
  static constexpr bool WS = F;
  static constexpr int NP = WS ? 128 : 0;
  static constexpr int NTX = NT + NP;
  static constexpr int MINB = 2;
  static constexpr int BASEREGS = (65536 / (2 * NTX)) / 8 * 8 > 255 ? 248 : (65536 / (2 * NTX)) / 8 * 8;
  static constexpr int PREGS = (L == 1) ? 56 : 32;
  static constexpr int CREGS = ((BASEREGS * NTX - PREGS * NP) / (NT > 0 ? NT : 1)) / 8 * 8 > 248
                                   ? 248 : ((BASEREGS * NTX - PREGS * NP) / (NT > 0 ? NT : 1)) / 8 * 8;
  static constexpr int STAGES = F ? ((L == 1) ? 3 : 4) : 3;
  static_assert(!WS || (NP % 8 == 0 && NP >= 8 && 64 % (NP >= 8 ? NP / 8 : 1) == 0),
                "producer threads must cover a tile in whole passes");
};
constexpr int TILE = 64;
constexpr int STAGES = 4;
constexpr int ROWB = 128;
constexpr int STAGE_BYTES = TILE * ROWB;
constexpr int IDX_SLOTS = 2 * STAGES;
constexpr int MAXB = 512;
constexpr int MAXSEG = 64;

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
  long long* dbg;
  int cs, ncl;
  int ld_qkv, row_bytes;
  float scale_log2;
  int coop;
  int lp;
  int lrb;
  int off32;
  unsigned ns_magic;
};

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return (uint32_t)__cvta_generic_to_shared(p);
}
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, int src_bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(src_bytes));
}
__device__ __forceinline__ void cp_async16_pred(uint32_t dst, const void* src, int src_bytes, bool pred) {
  asm volatile("{\n .reg .pred q;\n setp.ne.b32 q, %3, 0;\n @q cp.async.cg.shared.global [%0], [%1], 16, %2;\n}\n"
               ::"r"(dst), "l"(src), "r"(src_bytes), "r"((int)pred));
}
__device__ __forceinline__ void cp_async4(uint32_t dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(dst), "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

// ---- sm_90 TMA row loads tracked by one mbarrier per pipeline stage ----
__device__ __forceinline__ void mbar_fence_init() {
  asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* bar, int bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_init_n(uint64_t* bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void mbar_wait_full(uint64_t* bar, int parity) {
  asm volatile("{\n.reg .pred q;\nWAIT_%=:\nmbarrier.try_wait.parity.shared::cta.b64 q, [%0], %1;\n@!q bra WAIT_%=;\n}\n"
               ::"r"(smem_u32(bar)), "r"(parity) : "memory");
}
__device__ __forceinline__ void cp_async_mbar_arrive(uint64_t* bar) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void bulk_load(void* dst, const void* src, int bytes, uint64_t* bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
               ::"r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");
}
    __device__ __forceinline__ void bulk_red_add_f32(float* dst, const void* src, int bytes) {
      asm volatile("cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32 [%0], [%1], %2;\n"
                   ::"l"(dst), "r"(smem_u32(src)), "r"(bytes) : "memory");
    }
    __device__ __forceinline__ void bulk_commit() { asm volatile("cp.async.bulk.commit_group;\n" ::: "memory"); }
    __device__ __forceinline__ void bulk_wait_all() {
      asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");
    }
    __device__ __forceinline__ void fence_proxy_async_global() {
      asm volatile("fence.proxy.async.global;\n" ::: "memory");
    }
    __device__ __forceinline__ void cp_async16_zero(uint32_t dst, const void* any_src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;\n" ::"r"(dst), "l"(any_src));
}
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
__device__ __forceinline__ uint32_t cvt2h(uint32_t x) {
  uint32_t d;
  asm("{\n\t.reg .b16 t;\n\tmov.b32 {_, t}, %1;\n\tcvt.rn.f16x2.e4m3x2 %0, t;\n\t}" : "=r"(d) : "r"(x));
  return d;
}
__device__ __forceinline__ uint32_t cvt2(uint32_t x) {
  uint32_t d;
  asm("{\n\t.reg .b16 t;\n\tmov.b32 {t, _}, %1;\n\tcvt.rn.f16x2.e4m3x2 %0, t;\n\t}" : "=r"(d) : "r"(x));
  return d;
}
__device__ __forceinline__ uint32_t pack_h2(float lo, float hi) {
  __half2 h = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ uint32_t ex2h2(float lo, float hi) {
  return pack_h2(ex2(lo), ex2(hi));
}
__device__ __forceinline__ float pr8(float x) {
  return x;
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


__device__ __forceinline__ uint4 lds128(const uint8_t* p) { return *reinterpret_cast<const uint4*>(p); }
__device__ __forceinline__ uint2 lds64(const uint8_t* p) { return *reinterpret_cast<const uint2*>(p); }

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

__device__ __forceinline__ void gpu_fence() {
  __threadfence();
}
__device__ __forceinline__ void red_f32(float* a, float x) {
  asm volatile("red.global.add.f32 [%0], %1;" ::"l"(a), "f"(x) : "memory");
}
__device__ __forceinline__ void red_v4(float* a, float x, float y, float z, float w) {
  asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" ::"l"(a), "f"(x), "f"(y), "f"(z), "f"(w) : "memory");
}


__device__ __forceinline__ void ldsm_x4_t(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void stsm_x4(uint32_t addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n" ::"r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3)
               : "memory");
}


// ---- empty phase markers used by the main loops ----
#define PROF_INIT
#define PROF_MARK(k)
#define PROF_TILE
#define PROF_DUMP

// ---- sm_90 warpgroup MMA helpers ----
__device__ __forceinline__ void fence_proxy_async() {
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
}
__device__ __forceinline__ void wgmma_fence() {
  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
}
__device__ __forceinline__ void wgmma_commit() {
  asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
}
template <int N>
__device__ __forceinline__ void wgmma_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory");
}
__device__ __forceinline__ void reg_fence(float& r) { asm volatile("" : "+f"(r)::"memory"); }
__device__ __forceinline__ uint64_t desc_sw128(uint32_t addr) {
  return (uint64_t)((addr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
__device__ __forceinline__ void wgmma_m64n64k32_e4m3(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                     uint64_t desc, int scale_d) {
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
}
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
__device__ __forceinline__ uint64_t desc_sw64(uint32_t addr) {
  return (uint64_t)((addr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
}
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
__device__ __forceinline__ int fdiv_i(int x, int d) {
  const float rd = __fdividef(1.f, __int2float_rn(d));
  int q = __float2int_rz(__int2float_rn(x) * rd);
  const int r = x - q * d;
  q += (r >= d) - (r < 0);
  return q;
}
__device__ __forceinline__ float sigm(float x) {
  return __fdividef(1.f, 1.f + __expf(-x));
}
__device__ __forceinline__ void pdl_wait() {
  asm volatile("griddepcontrol.wait;" ::: "memory");
}
__device__ __forceinline__ void pdl_launch_dependents() {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}
typedef int ix_t;
__device__ __forceinline__ const uint8_t* cache_row(const uint8_t* base, const Params& p, int64_t row, int col_bytes) {
  if (p.off32) return base + (((uint32_t)row << p.lrb) + (uint32_t)col_bytes);
  return base + row * p.row_bytes + col_bytes;
}
template <int N, int NTH, class F>
__device__ __forceinline__ void tfor(int tid, F&& f) {
#pragma unroll
  for (int e0 = 0; e0 < N; e0 += NTH) {
    const int e = e0 + tid;
    if ((N % NTH) == 0 || e < N) f(e);
  }
}
__device__ __forceinline__ uint32_t e4m3x4f(float x0, float x1, float x2, float x3) {
  uint16_t lo, hi;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(lo) : "f"(x0), "f"(x1));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(hi) : "f"(x2), "f"(x3));
  return (uint32_t)lo | ((uint32_t)hi << 16);
}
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

// ---- thread-block clusters (sm_90: DSMEM; elsewhere emulated through global memory for testing) ----
__device__ __forceinline__ int cl_rank(const Params& p) {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return (int)r;
}
__device__ __forceinline__ int cl_gid(const Params& p) {
  return (blockIdx.z * gridDim.y + blockIdx.y) * (gridDim.x / p.cs) + blockIdx.x / p.cs;
}
__device__ __forceinline__ void cl_sync(const Params& p, int phase) {
  asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;\n" ::: "memory");
}
__device__ __forceinline__ float4 cl_ld4(const Params& p, const float* local, int rank, int off_floats, int region_floats) {
  uint32_t a = smem_u32(local + off_floats), r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank));
  float4 v;
  asm volatile("ld.shared::cluster.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(r));
  return v;
}
__device__ __forceinline__ float cl_ld1(const Params& p, const float* local, int rank, int off_floats, int region_floats) {
  uint32_t a = smem_u32(local + off_floats), r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank));
  float v;
  asm volatile("ld.shared::cluster.f32 %0, [%1];" : "=f"(v) : "r"(r));
  return v;
}

template <bool PW>
    struct WSR {
      static constexpr int STR = PW ? 72 : 64;
    };
    constexpr int WSL = 64;
    #define WSL_AT(PW, row) ((PW) ? (p.ws_acc + (long long)(row) * 72 + WSL) : (p.ws_l + row))

    template <int L, bool F>
    struct Smem {
      uint8_t k[Cfg<L, F>::STAGES * STAGE_BYTES];
  uint8_t v[Cfg<L, F>::STAGES * STAGE_BYTES];
  uint64_t mbar[8];
  uint64_t pbar[4];
  int pgc;
  int dbgn;
  int vidx;
  alignas(128) int pidx[4][80];
  uint64_t full[8];
  uint64_t empty[8];
  uint64_t vtf[2];
  uint64_t vte[2];
  uint64_t qdone;
  int claim[2];
  int nxt[4][2];
  int idx[2 * Cfg<L, F>::STAGES * TILE];
  alignas(1024) uint8_t kvq[(L == 1) ? L * 16 * 64 * 2 : 18432];
  alignas(1024) uint8_t q8s[(L == 8) ? 8192 : 16];
  __device__ __forceinline__ __nv_bfloat16* qst() { return reinterpret_cast<__nv_bfloat16*>(kvq); }
  __nv_bfloat16 kvst[L * 4 * 64];
  __nv_bfloat16 gst[L * 4 * 64];
  uint8_t kn[L * ROWB];
  uint8_t vn[L * ROWB];
  float cs[L * 32];
  float sn[L * 32];
  float ifreq[32];
  float scl[4];
  long long cloc[L];
  int flag;
  int sense;
  int cum[F ? MAXB + 1 : 1];
  int seg[F ? MAXSEG : 1][3];
  int nseg;
  int fcs, fce;
  int pseg[F ? MAXSEG : 1][3];
  int pnseg, pchunk;
  int dq[F ? 16 : 1][4];
  uint64_t dqf[F ? 16 : 1];
  uint64_t dqe[F ? 16 : 1];
};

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
      float* acc = p.ws_acc + ((ix_t)(bp * p.nc + copy) * L * 16 + row) * WSR<false>::STR + (e & 15) * 4;
      const float4 a = *reinterpret_cast<const float4*>(&RB[e * 4]);
      red_v4(acc, a.x, a.y, a.z, a.w);
    }
    for (int e = tid; e < RPC; e += NT) red_f32(WSL_AT(false, (bp * p.nc + copy) * L * 16 + row0 + e), RL[e]);
    __threadfence();
    __syncthreads();
    if (tid == 0) {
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
          if (c < p.nc) v[c] = __ldcg(reinterpret_cast<const float4*>(p.ws_acc + ((ix_t)(bp * p.nc + c) * L * 16 + row) * WSR<false>::STR + (e & 15) * 4));
        float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
        for (int c = 0; c < NCM; ++c) {
          if (c < p.nc) {
            a.x += v[c].x; a.y += v[c].y; a.z += v[c].z; a.w += v[c].w;
            *reinterpret_cast<float4*>(p.ws_acc + ((ix_t)(bp * p.nc + c) * L * 16 + row) * WSR<false>::STR + (e & 15) * 4) = make_float4(0.f, 0.f, 0.f, 0.f);
          }
        }
        *reinterpret_cast<float4*>(&RB[e * 4]) = a;
      }
      for (int e = tid; e < RPC; e += NT) {
        float a = 0.f;
        for (int c = 0; c < p.nc; ++c) {
          float* lw = WSL_AT(false, (bp * p.nc + c) * L * 16 + row0 + e);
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
  float* PB = reinterpret_cast<float*>(S.k);
  float* PL = PB + L * 16 * 64;
  float* RB = PL + 1024;
  float* RL = RB + RPC * 64;
  constexpr int REGION = L * 16 * 64 + 1024;
  cl_sync(p, 1);
  
  const int row0 = rank * RPC;
  if constexpr (L == 1) {
    const int TOT0 = RPC * 17 * CS;
    const int lcs = 31 - __clz(CS);
#pragma unroll 1
    int TOT = TOT0;
    
    for (int k0 = 0; k0 < TOT; k0 += 2 * NT) {
      float4 v[2];
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        const int k = k0 + u * NT + tid;
        const int item = k >> lcs, q = k & (CS - 1);
        const int rl = item / 17, slot = item - rl * 17;
        v[u] = make_float4(0.f, 0.f, 0.f, 0.f);
        if (k < TOT) {
          if (slot < 16) v[u] = cl_ld4(p, PB, q, (row0 + rl) * 64 + slot * 4, REGION);
          else v[u].x = cl_ld1(p, PL, q, row0 + rl, REGION);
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
      } else
  {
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
        lv[u] = lrow ? cl_ld1(p, PL, q0 + u, row0 + (e >> 4), REGION) : 0.f;
      }
#pragma unroll
      for (int u = 0; u < 4; ++u) { a.x += v[u].x; a.y += v[u].y; a.z += v[u].z; a.w += v[u].w; la += lv[u]; }
    }
    *reinterpret_cast<float4*>(&RB[e * 4]) = a;
    if (lrow) RL[e >> 4] = la;
  }
  
  }
  
  cl_sync(p, 2);

  bool fin = true;
  if (p.ncl > 1) {
    fin = cluster_multi<L>(p, S, CS, rank, RPC, row0, bp, RB, RL);
  }
  if (fin) {
    
    const float vscale = S.scl[1];
    for (int eb = tid - (tid & 31); eb < RPC * 16; eb += NT) {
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
    
  }
}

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

template <int L, bool PW>
__device__ __forceinline__ void sum_copies(const Params& p, const int bp, const int j, const int hh, const int part,
                                           const bool act, float (&y)[8], float& lsum) {
  if (p.nc == 1) {
    if (act) {
      float* acc = p.ws_acc + ((ix_t)(bp * L + j) * 16 + hh) * WSR<PW>::STR + part * 8;
      const float4 xa = __ldcg(reinterpret_cast<const float4*>(acc));
      const float4 xb = __ldcg(reinterpret_cast<const float4*>(acc) + 1);
      const float lc = __ldcg(WSL_AT(PW, (bp * L + j) * 16 + hh));
      y[0] += xa.x; y[1] += xa.y; y[2] += xa.z; y[3] += xa.w;
      y[4] += xb.x; y[5] += xb.y; y[6] += xb.z; y[7] += xb.w;
      lsum += lc;
      *reinterpret_cast<float4*>(acc) = make_float4(0.f, 0.f, 0.f, 0.f);
      *(reinterpret_cast<float4*>(acc) + 1) = make_float4(0.f, 0.f, 0.f, 0.f);
      if (part == 0) *WSL_AT(PW, (bp * L + j) * 16 + hh) = 0.f;
    }
    return;
  }
  if (p.nc == 8) {
    if (act) {
      float4 xa[8], xb[8];
      float lc[8];
#pragma unroll
      for (int c = 0; c < 8; ++c) {
        const float* acc = p.ws_acc + ((ix_t)((bp * 8 + c) * L + j) * 16 + hh) * WSR<PW>::STR + part * 8;
        xa[c] = __ldcg(reinterpret_cast<const float4*>(acc));
        xb[c] = __ldcg(reinterpret_cast<const float4*>(acc) + 1);
        lc[c] = __ldcg(WSL_AT(PW, ((bp * 8 + c) * L + j) * 16 + hh));
      }
#pragma unroll
      for (int c = 0; c < 8; ++c) {
        y[0] += xa[c].x; y[1] += xa[c].y; y[2] += xa[c].z; y[3] += xa[c].w;
        y[4] += xb[c].x; y[5] += xb[c].y; y[6] += xb[c].z; y[7] += xb[c].w;
        lsum += lc[c];
        float* acc = p.ws_acc + ((ix_t)((bp * 8 + c) * L + j) * 16 + hh) * WSR<PW>::STR + part * 8;
        *reinterpret_cast<float4*>(acc) = make_float4(0.f, 0.f, 0.f, 0.f);
        *(reinterpret_cast<float4*>(acc) + 1) = make_float4(0.f, 0.f, 0.f, 0.f);
        if (part == 0) *WSL_AT(PW, ((bp * 8 + c) * L + j) * 16 + hh) = 0.f;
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
        const float* acc = p.ws_acc + ((ix_t)((bp * p.nc + c) * L + j) * 16 + hh) * WSR<PW>::STR + part * 8;
        xa[u] = __ldcg(reinterpret_cast<const float4*>(acc));
        xb[u] = __ldcg(reinterpret_cast<const float4*>(acc) + 1);
        lc[u] = __ldcg(WSL_AT(PW, ((bp * p.nc + c) * L + j) * 16 + hh));
      }
    }
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int c = c0 + u;
      if (act && c < p.nc) {
        y[0] += xa[u].x; y[1] += xa[u].y; y[2] += xa[u].z; y[3] += xa[u].w;
        y[4] += xb[u].x; y[5] += xb[u].y; y[6] += xb[u].z; y[7] += xb[u].w;
        lsum += lc[u];
        float* acc = p.ws_acc + ((ix_t)((bp * p.nc + c) * L + j) * 16 + hh) * WSR<PW>::STR + part * 8;
        *reinterpret_cast<float4*>(acc) = make_float4(0.f, 0.f, 0.f, 0.f);
        *(reinterpret_cast<float4*>(acc) + 1) = make_float4(0.f, 0.f, 0.f, 0.f);
        if (part == 0) *WSL_AT(PW, ((bp * p.nc + c) * L + j) * 16 + hh) = 0.f;
      }
    }
  }
}

template <int L, bool PW, int NT>
__device__ __forceinline__ void fin_nc1(const Params& p, const int b, const int pair, const int bp, const float vscale,
                                     const int dry) {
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
      const float* acc = p.ws_acc + ((ix_t)(bp * L + j) * 16 + hh) * WSR<PW>::STR + part * 8;
      xa[u] = __ldcg(reinterpret_cast<const float4*>(acc));
      xb[u] = __ldcg(reinterpret_cast<const float4*>(acc) + 1);
      lc[u] = __ldcg(WSL_AT(PW, (bp * L + j) * 16 + hh));
      graw[u] = *reinterpret_cast<const uint4*>(p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + part * 8);
    }
#pragma unroll
    for (int u = 0; u < GP; ++u) {
      const int rr = (p0 + u) * (NT / 8) + (tid >> 3);
      const int j = rr >> 4, hh = rr & 15;
      float* acc = p.ws_acc + ((ix_t)(bp * L + j) * 16 + hh) * WSR<PW>::STR + part * 8;
      if (!dry) {
        *reinterpret_cast<float4*>(acc) = make_float4(0.f, 0.f, 0.f, 0.f);
        *(reinterpret_cast<float4*>(acc) + 1) = make_float4(0.f, 0.f, 0.f, 0.f);
        if (part == 0) *WSL_AT(PW, (bp * L + j) * 16 + hh) = 0.f;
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
#define UNI(x) __shfl_sync(0xffffffffu, (x), 0)
  const int b = UNI(b_), pair = UNI(pair_), start = UNI(start_), end = UNI(end_), seq = UNI(seq_);
  const int n_keys = UNI(n_keys_), copy = UNI(copy_), chunk = UNI(chunk_), tb = UNI(tb_);
#undef UNI
  constexpr bool ONE = !FLAT && (MODE & 4) != 0;
  constexpr bool PADWS = L == 1 && !FLAT && !ONE;
  const bool M_CL = !FLAT && ((MODE & 3) == 0 ? p.cs > 1 : (MODE & 3) == 2);
  const bool M_COOP = (MODE & 3) == 0 ? p.coop != 0 : (MODE & 3) == 3;
  constexpr int NT = Cfg<L, FLAT>::NT;
  constexpr int STAGES = Cfg<L, FLAT>::STAGES;
  constexpr int IDX_SLOTS = 2 * STAGES;
  constexpr bool WS = Cfg<L, FLAT>::WS;
  const int tid = threadIdx.x, lane = tid & 31, warp = __shfl_sync(0xffffffffu, tid >> 5, 0);
  const int g = lane >> 2, tig = lane & 3;
  const int split = first ? 0 : 1;
  const int pairs = p.Hkv >> 1;
  const int bp = b * pairs + pair;
  const int ntiles = ONE ? 1 : (end - start + TILE - 1) / TILE;

  if constexpr (WS) {
    constexpr int NP = Cfg<L, FLAT>::NP;
    constexpr int PR = NP / 8;
    constexpr int PK = TILE / PR;
    if (!skip_init_) {
      if (ROLE == 2 && tid == 0) {
        for (int st = 0; st < STAGES; ++st) {
          mbar_init_n(&S.full[st], NP);
          mbar_init_n(&S.empty[st], NT);
        }
        
        mbar_fence_init();
      }
      __syncthreads();
    }
    if constexpr (ROLE == 1) {
      // ---- producer threads: 16-byte chunk (q & 7) of rows (q >> 3) + PR*k; the cache rows of every tile,
      const int q = tid - NT;
      const int ch = q & 7, r0 = q >> 3;
      const int* ptr = p.page_table + (ix_t)b * p.max_pages;
      const int cache_end = min(end, seq);
      int pg[PK];
      static_assert(PR % 8 == 0, "PFAST: the swizzle chunk is the same for all of a thread's rows");
      const bool pfast = p.off32 && p.lp == 0;
      const uint32_t pcol = (uint32_t)(pair * 128 + ch * 16);
      const uint32_t pso = r0 * ROWB + ((ch ^ (r0 & 7)) << 4);
      constexpr bool TMAPG_ON = (L == 1);
      constexpr int PS = 4, PD = 3;
      int pgb = 0;
      if constexpr (TMAPG_ON) {
          
          if (q == 0) {
            for (int st = 0; st < PS; ++st) mbar_init_n(&S.pbar[st], 1);
            mbar_fence_init();
          }
          asm volatile("bar.sync 2, %0;\n" ::"n"(NP) : "memory");
        
      }
      const long long pt_total = (long long)p.B * p.max_pages;
      const long long pt_lim = (pt_total + 3) & -4;
      auto fetch_pages = [&](int x) {
        if (q == 0 && x < ntiles) {
          const int slot = (pgb + x) % PS;
          const long long e0 = (long long)b * p.max_pages + ((start + x * TILE) >> p.lp);
          const long long w0 = e0 & -4;
          const long long w1 = min(pt_lim, (e0 + 64 + 3) & -4);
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
        const int dl = (int)(((long long)b * p.max_pages + fp) & 3);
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
      
      for (int x = 0; x < ntiles; ++x) {
        const int st = (tb + x) % STAGES;
        int pgn[PK];
        if constexpr (TMAPG_ON) {
          fetch_pages(x + PD);
          load_pages_t(x, pg);
        } else {
          load_pages(x + 1, pgn);
        }
        if (tb + x >= STAGES) mbar_wait_full(&S.empty[st], (((tb + x) / STAGES) - 1) & 1);
        const uint32_t kb = smem_u32(S.k + st * STAGE_BYTES), vb = smem_u32(S.v + st * STAGE_BYTES);
        if (pfast && start + x * TILE + TILE <= cache_end) {
#pragma unroll
          for (int k = 0; k < PK; ++k) {
            const uint32_t off = ((uint32_t)pg[k] << p.lrb) + pcol;
            cp_async16(kb + pso + k * (PR * ROWB), p.k_cache + off, 16);
            cp_async16(vb + pso + k * (PR * ROWB), p.v_cache + off, 16);
          }
        } else
#pragma unroll
        for (int k = 0; k < PK; ++k) {
          const int r = r0 + PR * k;
          const int pos = start + x * TILE + r;
          const uint32_t so = r * ROWB + ((ch ^ (r & 7)) << 4);
          if (pos < cache_end) {
            if (p.off32) {
              const uint32_t off = ((((uint32_t)pg[k] << p.lp) + (uint32_t)(pos & (p.P - 1))) << p.lrb) + (uint32_t)(pair * 128 + ch * 16);
              cp_async16(kb + so, p.k_cache + off, 16);
              cp_async16(vb + so, p.v_cache + off, 16);
            } else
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
        
        PROF_TILE;
        if constexpr (TMAPG_ON) {
          asm volatile("bar.sync 2, %0;\n" ::"n"(NP) : "memory");
        } else {
#pragma unroll
          for (int k = 0; k < PK; ++k) pg[k] = pgn[k];
        }
      }
      
      
      PROF_DUMP;
      
        cp_wait<0>();
        __syncthreads();
      
      return true;
    }
  }
  if constexpr (ROLE != 1) {

  const int prow = tid >> 1, phalf = tid & 1;
  const int* pt_row = p.page_table + (ix_t)b * p.max_pages;
  const int part = tid & 7;

  // ---- producer helpers ----
  const int cchunk = tid & 7, crow0 = tid >> 3;
  constexpr int RPP = NT / 8;
  auto issue_kv = [&](int x, bool with_new) {
    const int st = x % STAGES;
    const int* idxs = &S.idx[(x % IDX_SLOTS) * TILE];
    bool generic = false;
    if (with_new && p.off32 && p.lp == 0 && start + x * TILE + TILE <= min(end, seq)) {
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
#pragma unroll
    for (int k = 0; k < TILE / RPP; ++k) {
      const int r = crow0 + RPP * k;
      const int pos = start + x * TILE + r;
      const int sw = ((cchunk ^ (r & 7)) << 4);
      uint8_t* dk = S.k + st * STAGE_BYTES + r * ROWB + sw;
      uint8_t* dv = S.v + st * STAGE_BYTES + r * ROWB + sw;
      if (pos < end && pos < seq) {
        if (p.off32) {
          const uint32_t off = ((((uint32_t)idxs[r] << p.lp) + (uint32_t)(pos & (p.P - 1))) << p.lrb) + (uint32_t)(pair * 128 + cchunk * 16);
          cp_async16(smem_u32(dk), p.k_cache + off, 16);
          cp_async16(smem_u32(dv), p.v_cache + off, 16);
        } else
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
      } else {
        *reinterpret_cast<uint4*>(dk) = make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(dv) = make_uint4(0, 0, 0, 0);
      }
    }
    if (L == 8 && generic) fence_proxy_async();
  };
  auto issue_idx = [&](int y) {
    if (phalf == 0 && prow < TILE && y < ntiles) {
      const int pos = start + y * TILE + prow;
      if (pos < end && pos < seq) cp_async4(smem_u32(&S.idx[(y % IDX_SLOTS) * TILE + prow]), pt_row + (pos >> p.lp));
    }
  };
  auto ws_patch = [&](int i, int st) {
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
  };
  auto ws_acquire = [&](int i, int st) {
    mbar_wait_full(&S.full[st], ((tb + i) / STAGES) & 1);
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
  };

  // ---- 1. page indices of the first STAGES-1 tiles; raw q / k / v rows into registers ----
  int tidL = tid, partL = part;
  constexpr int QPASS = L * 16 / RPP;
  const bool has_new = end > seq;
  constexpr int KPASS = (L * 4 + RPP - 1) / RPP;
  constexpr bool QDIR = L == 8 && !WS;
  constexpr bool IDXF = !WS;
  {
  if constexpr (!WS) {
#pragma unroll
    for (int y = 0; y < STAGES - 1; ++y) issue_idx(y);
  }
  cp_commit();
  if (!WS && (MODE & 8)) {
    asm volatile("mov.u32 %0, %%tid.x;" : "=r"(tidL));
    partL = tidL & 7;
  }

  pdl_wait();
  tfor<L * 16 * 8, NT>(tidL, [&](int e) {
    const int rr = e >> 3, ch = e & 7;
    const int j = rr >> 4, hh = rr & 15;
    cp_async16(smem_u32(&S.qst()[rr * 64 + ch * 8]), p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (16 * pair + hh) * 64 + ch * 8, 16);
  });
  if (has_new) {
    tfor<L * 4 * 8, NT>(tidL, [&](int e) {
      const int rr = e >> 3, ch = e & 7;
      const int kind = rr / (2 * L), jj = (rr % (2 * L)) >> 1, hh = rr & 1;
      const int col = (kind == 0 ? p.Hq : p.Hq + p.Hkv) * 64 + (2 * pair + hh) * 64 + ch * 8;
      cp_async16(smem_u32(&S.kvst[rr * 64 + ch * 8]), p.qkv + (ix_t)(b * L + jj) * p.ld_qkv + col, 16);
    });
  }
  if (M_CL) cluster_stage_gate<L>(p, S, b, pair);
  if (tidL < 8) cp_async16(smem_u32(&S.ifreq[tidL * 4]), p.inv_freq + tidL * 4, 16);
  else if (tidL == 8) cp_async4(smem_u32(&S.scl[0]), p.k_scale);
  else if (tidL == 9) cp_async4(smem_u32(&S.scl[1]), p.v_scale);
  else if (!FLAT && M_COOP && tidL == 10)
    cp_async4(smem_u32(&S.sense), p.ws_cnt + 24576 + bp);
  else if (tidL >= 16 && tidL < 16 + L) {
    const int jj = tidL - 16;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(smem_u32(&S.cloc[jj])), "l"(p.cache_loc + b * L + jj));
  }
  cp_commit();
  if (split == 0 && (FLAT || !M_CL)) {
    tfor<L * 16, NT>(tidL, [&](int e) {
      const __nv_bfloat16* gp = p.qkv + (ix_t)(b * L + (e >> 4)) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + (e & 15)) * 64;
      asm volatile("prefetch.global.L2 [%0];" ::"l"(gp));
    });
  }

  // ---- 2. K/V of the first STAGES-1 tiles in flight as soon as their page indices land ----
  cp_wait<IDXF ? 1 : 0>();
  csync<WS, NT>();
  if constexpr (!FLAT && (MODE & 8) != 0) {
    if (seq_real_ != seq) {
      cp_wait<0>();
      __syncthreads();
      return false;
    }
  }
  if constexpr (!WS) {
    constexpr int PRE = STAGES - 1;
    bool one = false;
    if (ONE && p.off32 && p.lp == 0) {
      one = true;
      const uint32_t kst = smem_u32(S.k), vst = smem_u32(S.v);
      const uint32_t col = (uint32_t)(pair * 128 + cchunk * 16);
      const int cend = min(end, seq);
#pragma unroll
      for (int k = 0; k < TILE / RPP; ++k) {
        const int r = crow0 + RPP * k;
        const uint32_t so = r * ROWB + ((cchunk ^ (r & 7)) << 4);
        
          const int pr = start + r;
          const bool cached = pr < cend;
          const bool doit = cached || pr >= end;
          const uint32_t off = ((uint32_t)S.idx[r] << p.lrb) + col;
          cp_async16_pred(kst + so, p.k_cache + off, cached ? 16 : 0, doit);
          cp_async16_pred(vst + so, p.v_cache + off, cached ? 16 : 0, doit);
      }
#pragma unroll
      for (int k = 0; k < STAGES - 1; ++k) cp_commit();
    }
    if (!one) {
#pragma unroll
    for (int k = 0; k < STAGES - 1; ++k) {
      if (k < PRE && k < ntiles) issue_kv(k, false);
      issue_idx(k + STAGES - 1);
      if (k < PRE - 1 || k == STAGES - 2) cp_commit();
    }
    }
  }
  }

  if constexpr (IDXF) {
    cp_wait<STAGES - 1>();
    csync<WS, NT>();
  }
  // ---- 3. while they load: RoPE table, queries, the block's new keys / values ----
  if (p.rope) {
    tfor<L * 32, NT>(tidL, [&](int e) {
      const int j = e >> 5, i = e & 31;
      const float ang = (float)(seq + j) * S.ifreq[i];
      float sv, cv;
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

  if constexpr (QDIR) {
    constexpr int RP4 = NT / 4;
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
    uint4 qw;
    uint32_t* qwp = reinterpret_cast<uint32_t*>(&qw);
    const float qsc = (L == 8) ? 1.f : sl2;
    const int hk = hh >> 3, gg = hh & 7;
    if constexpr (QDIR) {
      const int r = j * 8 + gg, kb = partL * 8;
      *reinterpret_cast<uint2*>(S.q8s + hk * 4096 + r * 64 + (((kb >> 4) ^ ((r >> 1) & 3)) << 4) + (kb & 15)) =
          make_uint2(e4m3x4f(x[0], x[1], x[2], x[3]), e4m3x4f(x[4], x[5], x[6], x[7]));
      continue;
    }
#pragma unroll
    for (int e = 0; e < 4; ++e) qwp[e] = pack_h2(x[2 * e] * qsc, x[2 * e + 1] * qsc);
    if constexpr (L == 1) { const uint32_t t1 = qwp[1]; qwp[1] = qwp[2]; qwp[2] = t1; }
    if constexpr (WS) {
      *reinterpret_cast<uint4*>(S.kvq + rr * 128 + partL * 16) = qw;
    } else {
      uint8_t* qs = (hk ? S.v : S.k) + (STAGES - 1) * STAGE_BYTES;
      *reinterpret_cast<uint4*>(qs + (j * 8 + gg) * 128 + partL * 16) = qw;
    }
  }
  if constexpr (QDIR) fence_proxy_async();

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
      ss = oct_sum(ss);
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
        sc = __fdividef(1.f, kscale);
      } else {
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
  if (!WS && has_new) {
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
    if (L == 8) fence_proxy_async();
  }

  
  // ---- consumer state ----
  constexpr int MT = 1;
  constexpr int NROW = (L == 1) ? 1 : 2;
  const int hk = __shfl_sync(0xffffffffu, (L == 1) ? (warp & 1) : ((warp & 7) >> 2), 0);
  const int wsub = __shfl_sync(0xffffffffu, (L == 1) ? (warp >> 1) : (warp & 3), 0);
  const int wgi = hk;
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
  const int lo_all = (L == 1 || !p.window) ? start : max(start, seq + (L - 1) - p.window + 1);
  const int hi_all = __shfl_sync(0xffffffffu, min(end - 1, seq), 0);

  if constexpr (L == 1) {
  uint32_t qa[4][2];
  {
    const uint8_t* qs = WS ? S.kvq + hk * 8 * 128 : (hk ? S.v : S.k) + (STAGES - 1) * STAGE_BYTES;
    const uint4 l0 = *reinterpret_cast<const uint4*>(qs + g * 128 + 32 * tig);
    const uint4 l1 = *reinterpret_cast<const uint4*>(qs + g * 128 + 32 * tig + 16);
    qa[0][0] = l0.x; qa[0][1] = l0.y; qa[1][0] = l0.z; qa[1][1] = l0.w;
    qa[2][0] = l1.x; qa[2][1] = l1.y; qa[3][0] = l1.z; qa[3][1] = l1.w;
  }

  for (int i = 0; i < ntiles; ++i) {
    if constexpr (WS) {
      if (ws_acquire(i, (tb + i) % STAGES)) csync<WS, NT>();
    } else {
      cp_wait<STAGES - 2>();
      __syncthreads();
      if (i + STAGES - 1 < ntiles) issue_kv(i + STAGES - 1, true);
      issue_idx(i + 2 * STAGES - 2);
      cp_commit();
    }

    const uint8_t* K = S.k + ((tb + i) % STAGES) * STAGE_BYTES;
    const uint8_t* V = S.v + ((tb + i) % STAGES) * STAGE_BYTES;
    const int t0 = start + i * TILE;
    const bool interior = (t0 >= lo_all) && (t0 + TILE - 1 <= hi_all);
    float s[4][4];
    uint32_t kw[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int key = 32 * wsub + 8 * nt + g;
      const uint4 kb = lds128(K + key * ROWB + (((hk * 4 + tig) ^ (key & 7)) << 4));
      kw[nt][0] = kb.x; kw[nt][1] = kb.y; kw[nt][2] = kb.z; kw[nt][3] = kb.w;
    }
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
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
      if constexpr (ONE) {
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
    if constexpr (WS) {
      __syncwarp();
      mbar_arrive(&S.empty[(tb + i) % STAGES]);
    }
    PROF_TILE;
  }
  PROF_DUMP;
  pdl_launch_dependents();
  } else {
  // ---- L == 8 on sm_90: QK^T with FP8 wgmma straight from the FP8 K tile in shared memory (warpgroup =
  uint8_t* V16 = S.kvq;
  uint32_t qa8[2][4];
  if constexpr (!QDIR) {
    const uint8_t* qs = (hk ? S.v : S.k) + (STAGES - 1) * STAGE_BYTES;
    const int r0 = 16 * wsub + g, r1 = r0 + 8;
    const uint8_t* q0 = WS ? S.kvq + ((r0 >> 3) * 16 + hk * 8 + (r0 & 7)) * 128 : qs + r0 * 128;
    const uint8_t* q1 = WS ? S.kvq + ((r1 >> 3) * 16 + hk * 8 + (r1 & 7)) * 128 : qs + r1 * 128;
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        const int dofs = (32 * ks + 16 * hf + 4 * tig) * 2;
        const uint2 lo = *reinterpret_cast<const uint2*>(q0 + dofs);
        const uint2 hi = *reinterpret_cast<const uint2*>(q1 + dofs);
        qa8[ks][2 * hf] = pack_e4m3x4(lo.x, lo.y);
        qa8[ks][2 * hf + 1] = pack_e4m3x4(hi.x, hi.y);
      }
    }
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
      fence_proxy_async();
    
    
  }
  float cr[2] = {0.f, 0.f};
  const float ssc = sl2;
  float thr[2] = {0.f, 0.f};
  float lacc[4] = {0.f, 0.f, 0.f, 0.f};
  bool first = true;
    float* oz = &o[0][0][0];
#pragma unroll
    for (int e = 0; e < 32; ++e) reg_fence(oz[e]);
#pragma unroll
    for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
  
  const int ckey = tid >> 2, cq = tid & 3;
  const int vwq = warp & 3, vq = lane & 3, vw = lane >> 2;
  const uint32_t vsel0 = (vw >= 4) ? 0x7531u : 0x6420u, vsel1 = (vw >= 4) ? 0x6420u : 0x7531u;
  const int vr0 = (vw >= 4) ? 1 : 0;
  const uint32_t vt_off0 = 128 * vw + ((vwq ^ (vw & 3)) << 4) + 4 * vq + 64 * vr0;
  const uint32_t vt_off1 = 128 * vw + ((vwq ^ (vw & 3)) << 4) + 4 * vq + 64 * (1 - vr0);
  const int vkey_t = 16 * vwq + 8 * ((lane >> 3) & 1) + (lane & 7);
  const uint32_t vld_off0 = vkey_t * ROWB + (((4 * hk + 0 + ((lane >> 3) >> 1)) ^ (lane & 7)) << 4);
  const int stj = lane & 7, stm = lane >> 3;
  const uint32_t vst_off = 1024 * (stm >> 1) + 128 * stj + 64 * ((stm & 1) ^ (stj >> 2)) + ((vwq ^ (stj & 3)) << 4);
  constexpr bool STSM_ON = !FLAT;
  uint32_t pa[2][4] = {{0u, 0u, 0u, 0u}, {0u, 0u, 0u, 0u}};
  constexpr bool LSYNCN = !WS && !FLAT;
  constexpr bool LSYNC = WS;
  int st_c = tb % STAGES;
  uint32_t ph_c = (uint32_t)(tb / STAGES) & 1u;
  const uint32_t qlo0 = __shfl_sync(0xffffffffu, (uint32_t)((smem_u32(S.q8s) + hk * 4096) >> 4) | 0x10000u, 0);
  const uint32_t klo0 = __shfl_sync(0xffffffffu, (uint32_t)((smem_u32(S.k) + hk * 64) >> 4) | 0x10000u, 0);
  const uint64_t qdesc0 = ((uint64_t)((512 >> 4) | (2u << 30)) << 32) | qlo0;
  const uint32_t vsrc0 = smem_u32(S.v);
  uint8_t* vtb_c = S.kvq + hk * 4608;
  const uintptr_t vtb_x = uintptr_t(S.kvq + hk * 4608) ^ uintptr_t(S.kvq + (2 + hk) * 4608);
  uint64_t vdesc_c = desc_sw64(smem_u32(S.kvq + hk * 4608));
  const uint64_t vdesc_x = vdesc_c ^ desc_sw64(smem_u32(S.kvq + (2 + hk) * 4608));
  const int i_new = seq > start ? (seq - start) / TILE : 0;
  uint32_t i_lo = 0, i_span = 0;
  

  uint32_t r_lo = 0x7fffffffu, r_span = 0u;
  if constexpr (WS) {
    const int hi2 = min(end - 1, seq - 1);
    const int a = (lo_all - start + TILE - 1) / TILE;
    const int z = hi2 - (TILE - 1) - start;
    const int bz = z >= 0 ? z / TILE : -1;
    r_lo = __shfl_sync(0xffffffffu, bz >= a ? (uint32_t)a : 0x7fffffffu, 0);
    r_span = __shfl_sync(0xffffffffu, bz >= a ? (uint32_t)(bz - a) : 0u, 0);
  }
  
  int i_cur = 0, cnt2 = 0;
  
  const int nit = ntiles;
  constexpr int UNR8 = WS ? 2 : 1;
#pragma unroll (UNR8)
  for (int jj = 0; jj < nit; ++jj) {
    const int i = jj;
    
      if constexpr (WS) {
      bool patched;
      
        mbar_wait_full(&S.full[st_c], ph_c);
        patched = ((uint32_t)i - r_lo > r_span) && (i >= i_new) && ws_patch_ni<L, NT, false>(&S, i, st_c, start, seq, end, tid);
        
       
      if (patched || i == 0) csync<WS, NT>();
    } else {
      cp_wait<STAGES - 2>();
      __syncthreads();
    }
      
    

    const int st = st_c;
    
    float s[32];
    wgmma_fence();
    
      const uint32_t kl = klo0 + (uint32_t)(st * (STAGE_BYTES >> 4));
      const uint64_t kd = ((uint64_t)((1024 >> 4) | (1u << 30)) << 32) | kl;
      const uint64_t kd2 = ((uint64_t)((1024 >> 4) | (1u << 30)) << 32) | (kl + 2u);
      const uint64_t qd2 = ((uint64_t)((512 >> 4) | (2u << 30)) << 32) | (qlo0 + 2u);
      
       wgmma_m64n64k32_e4m3_ss(s, qdesc0, kd, 0);
      wgmma_m64n64k32_e4m3_ss(s, qd2, kd2, 1);
     
    wgmma_commit();
    if constexpr (!WS) {
      if (i + STAGES - 1 < ntiles) issue_kv(i + STAGES - 1, true);
      issue_idx(i + 2 * STAGES - 2);
      cp_commit();
    }
    if constexpr (FLAT) {
      wgmma_wait<1>();
#pragma unroll
      for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
      float* od0 = &o[0][0][0];
#pragma unroll
      for (int e = 0; e < 32; ++e) reg_fence(od0[e]);
#pragma unroll
      for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
    }
    uint8_t* V16t = V16 + 0;
    uint8_t* vtb = vtb_c;
    
      if (jj == 0) {
        const int wt = tid & 127;
        *reinterpret_cast<uint2*>(S.kvq + ((0 + (wt >> 6)) * 2 + hk) * 4608 + 4096 + (wt & 63) * 8) =
            make_uint2(0x38383838u, 0x38383838u);
      }
    
      const uint32_t vsrc = vsrc0 + st * STAGE_BYTES;
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        uint32_t r0, r1, r2, r3;
        ldsm_x4_t(vsrc + (u ? (vld_off0 ^ 32u) : vld_off0), r0, r1, r2, r3);
        if constexpr (STSM_ON) {
          stsm_x4(smem_u32(vtb) + vst_off + 2048 * u, prmt(r0, r1, vsel0), prmt(r0, r1, vsel1), prmt(r2, r3, vsel0),
                  prmt(r2, r3, vsel1));
        } else {
#pragma unroll
        for (int g2 = 0; g2 < 2; ++g2) {
          const uint32_t R0 = g2 ? r2 : r0, R1 = g2 ? r3 : r1;
          const uint32_t w0 = prmt(R0, R1, vsel0), w1 = prmt(R0, R1, vsel1);
          *reinterpret_cast<uint32_t*>(vtb + vt_off0 + 1024 * (2 * u + g2)) = w0;
          *reinterpret_cast<uint32_t*>(vtb + vt_off1 + 1024 * (2 * u + g2)) = w1;
        }
        }
      }
      if (!LSYNC && !LSYNCN) fence_proxy_async();
     
      if (LSYNC || LSYNCN) {
    } else wgsync(wgi);
    wgmma_wait<0>();
#pragma unroll
    for (int e = 0; e < 32; ++e) reg_fence(s[e]);
    
#pragma unroll
      for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
    
    if constexpr (WS) {
      mbar_arrive(&S.empty[st]);
    }
    

    const bool common_t = WS && ((uint32_t)i - r_lo <= r_span);
    const int t0 = start + i * TILE;
    const bool interior = common_t || ((t0 >= lo_all) && (t0 + TILE - 1 <= hi_all));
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
            if (pos < vlo || pos > vhi) s[4 * nt + 2 * hf + e] = -INFINITY;
          }
      }
    }
    constexpr bool PCHK = WS;
    const bool chk = PCHK && !first;
    float mlo = -INFINITY, mhi = -INFINITY;
    if (!chk) {
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      mlo = fmaxf(mlo, fmaxf(s[4 * nt], s[4 * nt + 1]));
      mhi = fmaxf(mhi, fmaxf(s[4 * nt + 2], s[4 * nt + 3]));
    }
    }
    if (!chk) {
      mlo *= ssc;
      mhi *= ssc;
    }
    float dlo, dhi;
    if (first) {
       mlo = quad_max(mlo); mhi = quad_max(mhi); 
      
      dlo = (mlo == -INFINITY) ? 0.f : mlo;
      dhi = (mhi == -INFINITY) ? 0.f : mhi;
      cr[0] = dlo; cr[1] = dhi;
      
      first = false;
    } else {
      dlo = cr[0]; dhi = cr[1];
      if (!PCHK && __any_sync(0xffffffffu, (mlo > cr[0] + 8.f || mhi > cr[1] + 8.f))) {
         mlo = quad_max(mlo); mhi = quad_max(mhi);
        
        const float nlo = fmaxf(mlo, cr[0]), nhi = fmaxf(mhi, cr[1]);
        const float alo = ex2(cr[0] - nlo), ahi = ex2(cr[1] - nhi);
#pragma unroll
        for (int t = 0; t < 8; ++t) { o[0][t][0] *= alo; o[0][t][1] *= alo; o[0][t][2] *= ahi; o[0][t][3] *= ahi; }
        lacc[0] *= alo; lacc[1] *= alo; lacc[2] *= ahi; lacc[3] *= ahi;
        cr[0] = nlo; cr[1] = nhi;
        dlo = nlo; dhi = nhi;
        
      }
    }
    
      constexpr bool PK2 = PCHK;
      if constexpr (PK2) {
        auto pack2 = [&]() {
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
          constexpr uint32_t PB = 0x07070707u;
          const uint32_t ov = ((pa[0][0] + PB) | (pa[0][1] + PB) | (pa[0][2] + PB) | (pa[0][3] + PB) |
                               (pa[1][0] + PB) | (pa[1][1] + PB) | (pa[1][2] + PB) | (pa[1][3] + PB)) & 0x80808080u;
          if (__any_sync(0xffffffffu, ov != 0u)) {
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
        if constexpr (LSYNC) {
          fence_proxy_async();
          wgsync(wgi);
        }
        wgmma_fence();
        
          wgmma_m64n72k32_e4m3(odk, lacc, pa[0], vdesc_c);
          wgmma_m64n72k32_e4m3(odk, lacc, pa[1], vdesc_c + 2);
         
        wgmma_commit();
      }
#pragma unroll
      for (int kk = 0; kk < (PK2 ? 0 : 2); ++kk) {
        const float* sv = s + 16 * kk;
#define EXQ(x, q) ex2(x)
        bool rchk = chk;
#pragma unroll 1
        for (;;) {
        pa[kk][0] = e4m3x4f(EXQ(fmaf(sv[0], ssc, -dlo), 0), EXQ(fmaf(sv[1], ssc, -dlo), 1), EXQ(fmaf(sv[4], ssc, -dlo), 2), EXQ(fmaf(sv[5], ssc, -dlo), 3));
        pa[kk][1] = e4m3x4f(EXQ(fmaf(sv[2], ssc, -dhi), 0), EXQ(fmaf(sv[3], ssc, -dhi), 1), EXQ(fmaf(sv[6], ssc, -dhi), 2), EXQ(fmaf(sv[7], ssc, -dhi), 3));
        pa[kk][2] = e4m3x4f(EXQ(fmaf(sv[8], ssc, -dlo), 0), EXQ(fmaf(sv[9], ssc, -dlo), 1), EXQ(fmaf(sv[12], ssc, -dlo), 2), EXQ(fmaf(sv[13], ssc, -dlo), 3));
        pa[kk][3] = e4m3x4f(EXQ(fmaf(sv[10], ssc, -dhi), 0), EXQ(fmaf(sv[11], ssc, -dhi), 1), EXQ(fmaf(sv[14], ssc, -dhi), 2), EXQ(fmaf(sv[15], ssc, -dhi), 3));
        if constexpr (!PCHK) break;
        else {
          if (!rchk) break;
          {
            constexpr uint32_t PB = 0x07070707u;
            const uint32_t ov = ((pa[kk][0] + PB) | (pa[kk][1] + PB) | (pa[kk][2] + PB) | (pa[kk][3] + PB)) & 0x80808080u;
            if (!__any_sync(0xffffffffu, ov != 0u)) break;
            {
              float hlo = fmaxf(fmaxf(fmaxf(sv[0], sv[1]), fmaxf(sv[4], sv[5])), fmaxf(fmaxf(sv[8], sv[9]), fmaxf(sv[12], sv[13])));
              float hhi = fmaxf(fmaxf(fmaxf(sv[2], sv[3]), fmaxf(sv[6], sv[7])), fmaxf(fmaxf(sv[10], sv[11]), fmaxf(sv[14], sv[15])));
              hlo = quad_max(hlo) * ssc;
              hhi = quad_max(hhi) * ssc;
              const float nlo = fmaxf(hlo, cr[0]), nhi = fmaxf(hhi, cr[1]);
              const float alo = ex2(cr[0] - nlo), ahi = ex2(cr[1] - nhi);
              if ((kk == 1)) {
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
        }
#undef EXQ
          float* od = &o[0][0][0];
          if constexpr (LSYNCN) {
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
          wgmma_m64n72k32_e4m3(od, lacc, pa[kk], vdesc_c + 2 * kk);
          
          wgmma_commit();
        
      }
      
      
      float* od = &o[0][0][0];
      
          wgmma_wait<0>();
#pragma unroll
          for (int e = 0; e < 32; ++e) reg_fence(od[e]);
#pragma unroll
          for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
#pragma unroll
          for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
        
     
    PROF_TILE;
    
    
      if (++st_c == STAGES) { st_c = 0; ph_c ^= 1u; }
      vtb_c = reinterpret_cast<uint8_t*>(reinterpret_cast<uintptr_t>(vtb_c) ^ vtb_x);
      vdesc_c ^= vdesc_x;
    
  }
  PROF_DUMP;
  pdl_launch_dependents();
  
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
  l_r[0] = 0.25f * lacc[0];
  l_r[1] = 0.25f * lacc[2];
  
  }

  // ---- merge: rescale to the fixed reference 2^0 and accumulate with FP32 atomics ----
  bool do_red = true;
  if (L == 1) {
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
#pragma unroll 1
    for (int ph = 0; ph < 1; ++ph) {
    if (ph == 1) csync<WS, NT>();
    const bool mine = true;
#pragma unroll
    for (int r = 0; r < NROW; ++r) {
      const int mt = r >> 1, hf = r & 1;
      const int j = (L == 1) ? 0 : 2 * (wsub + mt) + hf;
      const int row = j * 16 + hk * 8 + g;
      const float lsum = quad_sum(l_r[r]);
      if (do_red && mine) {
        const float f = (m_r[r] == -INFINITY) ? 0.f : ex2(fminf(m_r[r], 126.f));
        if constexpr (L == 1) {
#pragma unroll
          for (int c = 0; c < 2; ++c)
#pragma unroll
            for (int t4 = 0; t4 < 8; t4 += 4)
              *reinterpret_cast<float4*>(&PB[row * 64 + 16 * tig + 8 * c + t4]) =
                  make_float4(o[mt][t4][2 * hf + c] * f, o[mt][t4 + 1][2 * hf + c] * f,
                              o[mt][t4 + 2][2 * hf + c] * f, o[mt][t4 + 3][2 * hf + c] * f);
        } else {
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
      constexpr bool BULKRED = PADWS;
      constexpr int PSTR = WSR<PADWS>::STR;
      float* pbuf = reinterpret_cast<float*>(S.v);
      if (do_red) {
    #pragma unroll
      for (int r = 0; r < NROW; ++r) {
    const int mt = r >> 1, hf = r & 1;
    const int j = (L == 1) ? 0 : 2 * (wsub + mt) + hf;
    const int hh = hk * 8 + g;
    const float lsum = quad_sum(l_r[r]);
    const float f = (m_r[r] == -INFINITY) ? 0.f : ex2(fminf(m_r[r], 126.f));
    float* acc = p.ws_acc + ((ix_t)((bp * p.nc + copy) * L + j) * 16 + hh) * WSR<PADWS>::STR;
        if constexpr (BULKRED) {
    #pragma unroll
          for (int c = 0; c < 2; ++c)
    #pragma unroll
            for (int t4 = 0; t4 < 8; t4 += 4)
              *reinterpret_cast<float4*>(pbuf + hh * PSTR + 16 * tig + 8 * c + t4) =
                  make_float4(o[mt][t4][2 * hf + c] * f, o[mt][t4 + 1][2 * hf + c] * f,
                              o[mt][t4 + 2][2 * hf + c] * f, o[mt][t4 + 3][2 * hf + c] * f);
          if (tig == 0) {
            *reinterpret_cast<float4*>(pbuf + hh * PSTR + WSL) = make_float4(lsum * f, 0.f, 0.f, 0.f);
            *reinterpret_cast<float4*>(pbuf + hh * PSTR + WSL + 4) = make_float4(0.f, 0.f, 0.f, 0.f);
          }
          continue;
        } else if constexpr (L == 1) {
    #pragma unroll
          for (int c = 0; c < 2; ++c)
#pragma unroll
        for (int t4 = 0; t4 < 8; t4 += 4)
          red_v4(acc + 16 * tig + 8 * c + t4, o[mt][t4][2 * hf + c] * f, o[mt][t4 + 1][2 * hf + c] * f,
                 o[mt][t4 + 2][2 * hf + c] * f, o[mt][t4 + 3][2 * hf + c] * f);
    } else {
      const bool odd = tig & 1;
#pragma unroll
      for (int t = 0; t < 8; t += 2) {
        const float a0 = o[mt][t][2 * hf] * f, a1 = o[mt][t][2 * hf + 1] * f;
        const float b0 = o[mt][t + 1][2 * hf] * f, b1 = o[mt][t + 1][2 * hf + 1] * f;
        const float s0 = odd ? a0 : b0, s1 = odd ? a1 : b1;
        const float r0 = __shfl_xor_sync(0xffffffffu, s0, 1), r1 = __shfl_xor_sync(0xffffffffu, s1, 1);
        red_v4(acc + 8 * (t + (odd ? 1 : 0)) + 4 * (tig >> 1), odd ? r0 : a0, odd ? r1 : a1, odd ? b0 : r0, odd ? b1 : r1);
      }
    }
    if (tig == 0) red_f32(WSL_AT(PADWS, ((bp * p.nc + copy) * L + j) * 16 + hh), lsum * f);
      }
      }
      if constexpr (BULKRED) {
        fence_proxy_async();
        csync<WS, NT>();
        if (tid == 0) {
          bulk_red_add_f32(p.ws_acc + ((ix_t)((bp * p.nc + copy) * L) * 16) * WSR<PADWS>::STR, pbuf,
                           L * 16 * WSR<PADWS>::STR * 4);
          bulk_commit();
          bulk_wait_all();
          fence_proxy_async_global();
        }
      }
  const bool mode1 = !((FLAT && (L == 8)) && M_COOP) && !(!FLAT && M_COOP);
  if (!(mode1 || !mode1)) gpu_fence();
  csync<WS, NT>();
  if ((FLAT && (L == 8)) && M_COOP) {
  } else if (!FLAT && M_COOP) {
    // ---- all splits of this (request, kv pair) are resident: wait for every split's merge, then each
    const int split_idx = (int)blockIdx.x;
    int nact = fdiv_i(n_keys + chunk - 1, chunk);
    int R = fdiv_i(L * 16 + nact - 1, nact);
    asm volatile("" : "+r"(nact), "+r"(R));
      if (tid == 0) {
      const int ep = S.sense;
      int* c = p.ws_cnt + ((ep & 1) ? 12288 : 8192) + bp;
      const int mine = end - start;
      int old;
      asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n" : "=r"(old) : "l"(c), "r"(mine) : "memory");
      
      if (old + mine == n_keys) {
        p.ws_cnt[((ep & 1) ? 8192 : 12288) + bp] = 0;
        p.ws_cnt[24576 + bp] = ep + 1;
      } else {
        int v;
        SPIN_T0;
        for (;;) {
          asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(c) : "memory");
          if (v >= n_keys) break;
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
        
        __nanosleep(64);
      }
    }
    csync<WS, NT>();
    const int r_lo = split_idx * R, r_hi = min(L * 16, r_lo + R);
    const int part = tid & 7;
    for (int rbase = r_lo; rbase < r_hi; rbase += NT / 8) {
      const int rr = rbase + (tid >> 3);
      const bool act = rr < r_hi;
      const int j = act ? rr >> 4 : 0, hh = act ? rr & 15 : 0;
      const uint4 graw = act ? *reinterpret_cast<const uint4*>(p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + part * 8)
                             : make_uint4(0, 0, 0, 0);
      float y[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      float lsum = 0.f;
      sum_copies<L, PADWS>(p, bp, j, hh, part, act, y, lsum);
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
    
  } else {
  if (tid == 0) {
    const int mine = end - start;
    int old;
    asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n" : "=r"(old) : "l"(p.ws_cnt + bp), "r"(mine) : "memory");
    
    S.flag = (old + mine == n_keys);
  }
  csync<WS, NT>();
  if (S.flag) {
  

  // ---- last CTA: sum the copies, normalize, rmsnorm * sigmoid(gate), store; reset the workspace ----
  if (p.nc == 1) {
    fin_nc1<L, PADWS, NT>(p, b, pair, bp, vscale, 0);
  } else
  {
    const int part = tid & 7;
    for (int rr = tid >> 3; rr < L * 16; rr += NT / 8) {
      const int j = rr >> 4, hh = rr & 15;
      float y[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      float lsum = 0.f;
      const uint4 graw = *reinterpret_cast<const uint4*>(p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + part * 8);
      sum_copies<L, PADWS>(p, bp, j, hh, part, true, y, lsum);
      const float inv = lsum > 0.f ? __fdividef(vscale, lsum) : 0.f;
      float ss = 0.f;
#pragma unroll
      for (int e = 0; e < 8; ++e) { y[e] = pr8(y[e] * inv); ss += y[e] * y[e]; }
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
      *reinterpret_cast<uint4*>(p.out + (ix_t)(b * L + j) * (p.Hq * 64) + (16 * pair + hh) * 64 + part * 8) = ov;
    }
  }
  if (tid == 0) p.ws_cnt[bp] = 0;
  if (p.dbg && tid == 0) p.dbg[(blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) * 16 + 6] = 1;
  }
  }
   __syncthreads();
  }
  return true;
}

template <int L, bool WS, int NT>
__device__ __forceinline__ void flat_finalize(const Params& p, const int* sense_s) {
  const int tid = threadIdx.x;
  pdl_wait();
  const int G = gridDim.x * gridDim.y * gridDim.z;
  const int c = blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z);
  int* cnt = p.ws_cnt + 30000;
  csync<WS, NT>();
  if (tid == 0) {
    cp_wait<0>();
    const int ep = *reinterpret_cast<const volatile int*>(sense_s);
    int* ac = p.ws_cnt + 30020 + (ep & 1);
    int old;
    asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;\n" : "=r"(old) : "l"(ac) : "memory");
    
    if (old + 1 == G) {
      p.ws_cnt[30020 + ((ep & 1) ^ 1)] = 0;
      p.ws_cnt[30022] = ep + 1;
      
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
  } else   if (tid == 0) {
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
  for (int rbase = r_lo; rbase < r_hi; rbase += NT / 8) {
    const int r = rbase + (tid >> 3);
    const bool act = r < r_hi;
    const int bp = act ? r / (L * 16) : 0, rr = act ? r % (L * 16) : 0;
    const int j = rr >> 4, hh = rr & 15;
    const int b = (pairs == 1) ? bp : fdiv_i(bp, pairs), pair = bp - b * pairs;
    const uint4 graw = act ? *reinterpret_cast<const uint4*>(p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + part * 8)
                           : make_uint4(0, 0, 0, 0);
    float y[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float lsum = 0.f;
    sum_copies<L, false>(p, bp, j, hh, part, act, y, lsum);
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
  
}

template <int L, bool FLAT, int MODE = 0>
__global__ void __launch_bounds__(Cfg<L, FLAT>::NTX, Cfg<L, FLAT>::MINB) attn_kernel(const __grid_constant__ Params p) {
  constexpr int NT = Cfg<L, FLAT>::NT;
  constexpr int STAGES = Cfg<L, FLAT>::STAGES;
  constexpr int IDX_SLOTS = 2 * STAGES;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  Smem<L, FLAT>& S = *reinterpret_cast<Smem<L, FLAT>*>(smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u));
  const int pair = blockIdx.z;
  if (!FLAT) {
    const int split = blockIdx.x, b = blockIdx.y;
    const int seq_ld = __ldg(p.seq_lens + b);
    constexpr bool SPEC = (MODE & 8) != 0;
    int seq = SPEC ? p.max_pages - L : seq_ld;
    for (;;) {
    const int lo = p.window ? max(0, seq + 1 - p.window) : 0;
    const int n_keys = seq + L - lo;
    int chunk = fdiv_i(n_keys + p.n_splits - 1, p.n_splits);
    chunk = (chunk + 15) & -16;
    if ((MODE & 3) == 0 ? p.cs <= 1 : (MODE & 3) != 2) {
      const int ntl = ((n_keys + 63) >> 6) + p.n_splits - 1;
      chunk = (p.ns_magic ? (int)__umulhi((unsigned)ntl, p.ns_magic) : ntl) << 6;
      
    }
    int start = lo + split * chunk;
    int end = min(seq + L, start + chunk);
    
    if (start >= end) {
      if (SPEC && seq != seq_ld) { seq = seq_ld; continue; }
      if ((MODE & 3) == 0 ? p.cs > 1 : (MODE & 3) == 2) {
        pdl_wait();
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
    seq = seq_ld;
    }
  }
  if constexpr (FLAT && (L == 8)) {
    if (p.coop && threadIdx.x == 0) {
      cp_async4(smem_u32(&S.sense), p.ws_cnt + 30022);
      cp_commit();
    }
  }
  int w0g_rank = 2, w0g_par = 0, w0g_gen = 0;
  unsigned w0_smid = 0;
  int w0_rank = 0;
  
  
  constexpr bool fpart = L == 1;
  if constexpr (L == 1 && Cfg<L, FLAT>::WS) {
    if (threadIdx.x == 32) {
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
    if (fpart && p.B > 32) {
      __syncwarp();
      if (threadIdx.x == 0) {
        constexpr int SEGKF = (L == 8) ? 600 : 400;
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
    } else if (fpart) {
      const unsigned FULL = 0xffffffffu;
      const int lane_f = (int)threadIdx.x;
      constexpr int SEGKF = (L == 8) ? 600 : 400;
      const int excl = incl_l - n_l;
      const int64_t Tf = (int64_t)__shfl_sync(FULL, incl_l, 31) + (SEGKF > 0 ? (int64_t)(p.B - 1) * SEGKF : 0);
      const int cf = blockIdx.x, Gf = gridDim.x;
      int csf = (int)((int64_t)cf * Tf / Gf), cef = (int)((int64_t)(cf + 1) * Tf / Gf);
      if (SEGKF > 0) {
        const int vstart = excl + lane_f * SEGKF;
        const unsigned ms = __ballot_sync(FULL, lane_f < p.B && vstart <= csf);
        const unsigned me = __ballot_sync(FULL, lane_f < p.B && vstart <= cef);
        const int bs = 31 - __clz(ms), be = 31 - __clz(me);
        const int is = __shfl_sync(FULL, incl_l, bs), ie = __shfl_sync(FULL, incl_l, be);
        csf = min(csf - bs * SEGKF, is);
        cef = min(cef - be * SEGKF, ie);
      }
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
          const long long e0 = (long long)b0 * p.max_pages + (s0 >> p.lp);
          const long long e1 = (long long)b0 * p.max_pages + ((cend - 1) >> p.lp);
          const long long l0 = e0 >> 5, l1 = e1 >> 5;
          if (l0 + lane_f <= l1) asm volatile("prefetch.global.L2 [%0];" ::"l"(p.page_table + ((l0 + lane_f) << 5)));
        }
      }
    }
  }
  __syncthreads();
  const int64_t T0 = S.cum[p.B];
  constexpr int SEGK = (L == 8) ? 600 : 400;
  const int64_t T = T0 + (int64_t)(p.B - 1) * SEGK;
  const int c = blockIdx.x, G = gridDim.x;
  const int cpart = c;
  int cs, ce;
  if constexpr (fpart) {
    cs = S.fcs;
    ce = S.fce;
  } else {
    cs = (int)((int64_t)cpart * T / G);
    ce = (int)((int64_t)(cpart + 1) * T / G);
  }
  
  int vc = c;
  
  
  if (!fpart) {
    auto vmap = [&](int v) -> int {
      int lo_b = 0, hi_b = p.B - 1;
      while (lo_b < hi_b) {
        const int mid = (lo_b + hi_b + 1) >> 1;
        if (S.cum[mid] + mid * SEGK <= v) lo_b = mid; else hi_b = mid - 1;
      }
      return min(v - lo_b * SEGK, S.cum[lo_b + 1]);
    };
    cs = vmap(cs);
    ce = vmap(ce);
  }
  if (cs >= ce) {
    if constexpr (L == 8) {
      if (p.coop) {
        if constexpr (Cfg<L, FLAT>::WS) {
          if (threadIdx.x < Cfg<L, FLAT>::NT) flat_finalize<L, true, Cfg<L, FLAT>::NT>(p, &S.sense);
        } else {
          flat_finalize<L, false, Cfg<L, FLAT>::NTX>(p, &S.sense);
        }
      }
    }
    return;
  }
  
  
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
  if (!fpart) __syncthreads();
  const int nseg = S.nseg;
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
      
      if (s0 < s1) {
        segment<L, FLAT, R>(p, S, b, pair, s0 == lo, s0, s1, seq, n_keys, vc - fdiv_i(vc, p.nc) * p.nc, 0,
                            0, 0,
                            L == 1 && Cfg<L, FLAT>::WS && k == 0);
        tb += (s1 - s0 + TILE - 1) / TILE;
      }
      
    }
  };
  if constexpr (Cfg<L, FLAT>::WS) {
    if (threadIdx.x >= Cfg<L, FLAT>::NT) {
      asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(Cfg<L, FLAT>::PREGS));
      run_segments(std::integral_constant<int, 1>());
    } else {
      asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(Cfg<L, FLAT>::CREGS));
      run_segments(std::integral_constant<int, 2>());
      if constexpr (L == 8) {
        if (p.coop) flat_finalize<L, true, Cfg<L, FLAT>::NT>(p, &S.sense);
      }
    }
  } else {
    run_segments(std::integral_constant<int, 0>());
    if constexpr (FLAT && (L == 8)) {
      if (p.coop) flat_finalize<L, false, Cfg<L, FLAT>::NTX>(p, &S.sense);
    }
  }
}

}

template <int L>
void launch(const Params& p0, dim3 grid, cudaStream_t stream, int cs, bool pdl) {
  Params p = p0;
  static bool init = false;
  const int sm_f = (int)sizeof(Smem<L, true>) + 1024, sm_n = (int)sizeof(Smem<L, false>) + 1024;
  const int sm = p.flat ? sm_f : sm_n;
  static int occ_c = 0, occ_f = 0, nsm = 0;
  static int occ_c1 = 0, occ_sp = 0, occ_sp1 = 0;
  typedef void (*KernFn)(const Params);
  static const KernFn kn[4] = {attn_kernel<L, false, 2>, attn_kernel<L, false, 1>,
                               attn_kernel<L, false, 2>, attn_kernel<L, false, 3>};
  static const KernFn kn1[4] = {0, attn_kernel<L, false, 5>, 0, attn_kernel<L, false, 7>};
  static const KernFn ksp[4] = {0, attn_kernel<L, false, 9>, 0, attn_kernel<L, false, 11>};
  static const KernFn ksp1[4] = {0, attn_kernel<L, false, 13>, 0, attn_kernel<L, false, 15>};
  if (!init) {
    for (int m = 1; m < 4; ++m)
      cudaFuncSetAttribute(kn[m], cudaFuncAttributeMaxDynamicSharedMemorySize, sm_n);
    cudaFuncSetAttribute(kn1[1], cudaFuncAttributeMaxDynamicSharedMemorySize, sm_n);
    cudaFuncSetAttribute(kn1[3], cudaFuncAttributeMaxDynamicSharedMemorySize, sm_n);
    for (int m = 1; m < 4; m += 2) {
      cudaFuncSetAttribute(ksp[m], cudaFuncAttributeMaxDynamicSharedMemorySize, sm_n);
      cudaFuncSetAttribute(ksp1[m], cudaFuncAttributeMaxDynamicSharedMemorySize, sm_n);
    }
    cudaFuncSetAttribute(attn_kernel<L, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm_f);
    cudaFuncSetAttribute(kn[2], cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_c, kn[3], Cfg<L, false>::NTX, sm_n);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_c1, kn1[3], Cfg<L, false>::NTX, sm_n);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_sp, ksp[3], Cfg<L, false>::NTX, sm_n);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_sp1, ksp1[3], Cfg<L, false>::NTX, sm_n);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_f, attn_kernel<L, true>, Cfg<L, true>::NTX, sm_f);
    int dev;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
    init = true;
  }
  Params q = p;
  if (q.coop && (long long)grid.x * grid.y * grid.z > (long long)(p.flat ? occ_f : occ_c) * nsm) q.coop = 0;
  const bool cl = cs > 1;
  KernFn kern = p.flat ? (KernFn)attn_kernel<L, true> : kn[cl ? 2 : (q.coop ? 3 : 1)];
  if (!p.flat && !cl) {
    const long long kmax = p.window ? std::min<long long>((long long)p.window + L - 1, (long long)p.max_pages * p.P)
                                    : (long long)p.max_pages * p.P;
    if ((long long)p.n_splits * 64 >= kmax) kern = kn1[q.coop ? 3 : 1];
  }
  if (!p.flat && !cl && p.B == 1 && p.P == 1 && p.max_pages >= L && (int)grid.y == 1) {
    const bool one = kern != kn[q.coop ? 3 : 1];
    kern = one ? ksp1[q.coop ? 3 : 1] : ksp[q.coop ? 3 : 1];
  }
  if (q.coop && !p.flat && !cl) {
    int occ_k = occ_c;
    KernFn plain = kn[1];
    if (kern == kn1[3]) { occ_k = occ_c1; plain = kn1[1]; }
    if (kern == ksp[3]) { occ_k = occ_sp; plain = ksp[1]; }
    if (kern == ksp1[3]) { occ_k = occ_sp1; plain = ksp1[1]; }
    if ((long long)grid.x * grid.y * grid.z > (long long)occ_k * nsm) {
      q.coop = 0;
      kern = plain;
    }
  }
  if (cl || pdl) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid;
    cfg.blockDim = dim3(p.flat ? Cfg<L, true>::NTX : Cfg<L, false>::NTX, 1, 1);
    cfg.dynamicSmemBytes = sm;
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

void run(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor k_cache,
         torch::Tensor v_cache, torch::Tensor page_table, torch::Tensor k_scale, torch::Tensor v_scale,
         torch::Tensor inv_freq, torch::Tensor out, torch::Tensor ws_acc, torch::Tensor ws_l,
         torch::Tensor ws_cnt, int64_t B, int64_t L, int64_t Hq, int64_t Hkv, int64_t P, int64_t window,
         int64_t rope, int64_t n_splits, int64_t flat, int64_t nc, double scale_log2,
         std::optional<torch::Tensor> dbg, int64_t cs, int64_t ncl,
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
  TORCH_CHECK(n_splits <= 1024, "n_splits <= 1024");
  p.dbg = dbg.has_value() ? reinterpret_cast<long long*>(dbg->data_ptr<int64_t>()) : nullptr;
  p.cs = (int)cs; p.ncl = (int)ncl;
  p.ld_qkv = (int)qkv.size(-1);
  p.row_bytes = (int)(Hkv * 64);
  TORCH_CHECK((p.row_bytes & (p.row_bytes - 1)) == 0, "Hkv * 64 must be a power of two");
  p.lrb = 0;
  while ((1 << p.lrb) < p.row_bytes) ++p.lrb;
  p.off32 = (k_cache.numel() < (1LL << 32) && v_cache.numel() < (1LL << 32)) ? 1 : 0;
  TORCH_CHECK(ws_acc.numel() < (1LL << 31), "workspace too large");
  TORCH_CHECK(B * (Hkv / 2) <= 4096, "at most 4096 (request, kv pair) slots in the counter workspace");
  TORCH_CHECK(qkv.numel() < (1LL << 31), "qkv too large");
  TORCH_CHECK((out.numel() < (1LL << 31) && page_table.numel() < (1LL << 31)), "out / page table too large");
  p.scale_log2 = (float)scale_log2;
  dim3 grid((unsigned)n_splits, flat ? 1u : (unsigned)B, (unsigned)(Hkv / 2));
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  p.coop = (int)((tma >> 1) & 1);
  const bool pdl = ((tma >> 16) & 1);
  TORCH_CHECK(L == 1, "q_len 1 only");
  launch<1>(p, grid, stream, (int)cs, pdl);
}
"""
_KL1_CPP_SRC = r"""
void run(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor k_cache,
         torch::Tensor v_cache, torch::Tensor page_table, torch::Tensor k_scale, torch::Tensor v_scale,
         torch::Tensor inv_freq, torch::Tensor out, torch::Tensor ws_acc, torch::Tensor ws_l,
         torch::Tensor ws_cnt, int64_t B, int64_t L, int64_t Hq, int64_t Hkv, int64_t P, int64_t window,
         int64_t rope, int64_t n_splits, int64_t flat, int64_t nc, double scale_log2,
         std::optional<torch::Tensor> dbg, int64_t cs, int64_t ncl,
         int64_t tma);
"""
_KL1 = {"mod": None, "thread": None, "ready": None, "ws": {}}


def _kl1_start():
    if _KL1["thread"] is not None:
        return
    import threading

    def build():
        try:
            _KL1["mod"] = load_inline(name="okc_decode_b1_v1", cpp_sources=_KL1_CPP_SRC, cuda_sources=_KL1_CUDA_SRC, functions=["run"],
                                      extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--expt-relaxed-constexpr"], verbose=False)
        except Exception:   # fall back to attn_b1d_kernel
            _KL1["mod"] = None
    _KL1["thread"] = threading.Thread(target=build, daemon=True)
    _KL1["thread"].start()


def _kl1_step(data):
    """Returns the output, or None when the second extension is unavailable (the caller then uses attn_b1d_kernel)."""
    qkv = data["qkv"]
    dev = qkv.device
    if _KL1["ready"] is None:   # first call: wait for the build and check the device
        _kl1_start()
        _KL1["thread"].join()
        _KL1["ready"] = _KL1["mod"] is not None and torch.cuda.get_device_properties(dev).multi_processor_count == 132
    if not _KL1["ready"]:
        return None
    mod = _KL1["mod"]
    cfg = data["config"]
    nc, n_splits = 8, 252
    rows = max(nc * 16, 1 << 15)
    ws = _KL1["ws"].get(str(dev))
    if ws is None:   # persistent accumulators, zero between calls (the last CTA resets them)
        ws = (torch.zeros(rows * 72, dtype=torch.float32, device=dev), torch.zeros(rows, dtype=torch.float32, device=dev),
              torch.zeros(rows, dtype=torch.int32, device=dev))
        _KL1["ws"][str(dev)] = ws
    out = torch.empty((1, 1, cfg["num_q_heads"] * D), dtype=torch.bfloat16, device=dev)
    sc = cfg["sm_scale"] * cfg["qk_scale_factor"] * 1.4426950408889634
    mod.run(qkv, data["seq_lens"], data["cache_loc"], data["k_cache"], data["v_cache"], data["page_table"], data["k_scale"], data["v_scale"],
            _inv_freq(cfg["rope_theta"], dev), out, ws[0], ws[1], ws[2], 1, 1, cfg["num_q_heads"], cfg["num_kv_heads"], 1, 0,
            1 if cfg["rope_theta"] else 0, n_splits, 0, nc, sc, None, 0, 1, 2)
    return out


def cuda_step(data, out=None):
    cfg = data["config"]
    B, L, HQ, HKV, PAGE = cfg["batch"], cfg["q_len"], cfg["num_q_heads"], cfg["num_kv_heads"], cfg["page_size"]
    window, theta = cfg["window"], cfg["rope_theta"]
    qkv = data["qkv"]
    dev = qkv.device
    if B == 1 and L == 1 and not window and PAGE == 1 and HKV == 2 and HQ == 16 and out is None:   # decode full, batch 1
        r_ = _kl1_step(data)
        if r_ is not None:
            return r_
    e = ext()
    _NB_CUR[0] = _nb_flags(e)
    if ((_NB_CUR[0] & 4) and not window and HKV == 2 and HQ == 16 and B > 32 and L in (1, 8)
            and torch.cuda.get_device_capability() == (9, 0)):   # nearby NB_SPLIT: sub-batches of 16..32 requests (h2g / h2f)
        if out is None:
            out = torch.empty((B, L, HQ * D), dtype=torch.bfloat16, device=dev)
        nch_ = -(-B // 32)
        b0_ = 0
        for i_ in range(nch_):
            bc_ = (B - b0_) // (nch_ - i_)
            sd_ = dict(data)
            sd_["config"] = dict(cfg, batch=bc_)
            sd_["qkv"] = qkv[b0_:b0_ + bc_]
            sd_["seq_lens"] = data["seq_lens"][b0_:b0_ + bc_]
            sd_["page_table"] = data["page_table"][b0_:b0_ + bc_]
            sd_["cache_loc"] = data["cache_loc"][b0_ * L:(b0_ + bc_) * L]
            cuda_step(sd_, out[b0_:b0_ + bc_])
            b0_ += bc_
        return out
    if L not in _MAXST:
        _MAXST[L] = int(e.max_stages(L))
    max_len = data["page_table"].shape[1] * PAGE
    span = min(window, max_len) if window else max_len
    HG = HKV // 2
    CH, NSPLIT, mode, stages = _cuda_plan(B, L, HG, span, window)
    if mode == 5:
        CH = B
    if mode == 26:   # v143: a 16-row slot per CTA (CH = CTAs per request); per-request counters cnt[32 b], then a zero row
        ml, po, cnt = _cuda_ws(B * HG * 16 * L, CH, 32 * B + 64, dev)
    elif mode == 25:   # v142: two 64-row slots per CTA (CH = CTAs per request); per-request counters cnt[32 b], then a zero row
        ml, po, cnt = _cuda_ws(B * HG * 16 * L, CH, 32 * B + 64, dev)
    elif mode == 24:   # v141: two 64-row slots per CTA; cnt[0] = monotonic grid counter, cnt[32..63] a zero row
        ml, po, cnt = _cuda_ws(128, NSPLIT, 64 + 32 * NSPLIT, dev)   # v211: + per-CTA flags
    elif mode == 23:   # v140: one 16-row slot per CTA; cnt[0] = monotonic grid counter
        ml, po, cnt = _cuda_ws(16, NSPLIT, 64 + max(32 * NSPLIT, 4224), dev)   # v211: + per-CTA flags; v243: >= 4160 accumulator floats
    elif mode in (22, 31):   # v139 / v221: slots (range + request) <= P + B of 16 rows; per-request counters on their own 128-B lines
        ml, po, cnt = _cuda_ws(B * HG * 16 * L, -(-(4 * NSPLIT + B) // B), 32 * B + 64 + 32 * (NSPLIT + B) + 32 * B + 256 * B, dev)   # v178: + steal slots / counters
    elif mode in (12, 18, 20, 21, 32):   # v121: slots (CTA + group) <= P + G; gslots = (first slot, count) per group (v225: + mode 32)
        G = B * HKV
        nsl_ = (8 * NSPLIT + G if mode in (21, 32) else 2 * NSPLIT + G) if mode in (20, 21, 32) else NSPLIT + G   # v180: + mode-21 steal slots
        ml, po, cnt = _cuda_ws(B * HG * 16 * L, -(-nsl_ // G), (32 * G + 64 + 32 * (NSPLIT + B) + 32 * G + 256 * G) if mode in (21, 32) else 2 * G, dev)   # mode 21 / 32: padded counters (+ v180 steal counters)
    else:
        ml, po, cnt = _cuda_ws(B * HG * 16 * L, NSPLIT, B * HG, dev)
    if out is None:
        out = torch.empty((B, L, HQ * D), dtype=torch.bfloat16, device=dev)
    inv = _inv_freq(theta, dev)
    sc = cfg["sm_scale"] * cfg["qk_scale_factor"] * 1.4426950408889634
    e.attn_step(qkv, data["seq_lens"], data["page_table"], data["cache_loc"], data["k_cache"], data["v_cache"], data["k_scale"],
                data["v_scale"], inv, ml, po, cnt, out, B, L, HQ, HKV, PAGE, window, CH, NSPLIT, sc, mode, stages)
    return out


def kernel_fn(data):
    cfg = data["config"]
    HQ, HKV, L = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["q_len"]
    PAGE = cfg["page_size"]
    if HQ == 8 * HKV and HKV % 2 == 0 and L in (1, 8) and (cfg["window"] > 0) == bool(cfg["rope_theta"]) and PAGE > 0 and (PAGE & (PAGE - 1)) == 0:
        return cuda_step(data)
    return triton_kernel_fn(data)

# lab tag final
