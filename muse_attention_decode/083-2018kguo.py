# okc: problem=muse_attention_decode
"""vjx2 (attnx s2, Oct 27): vjx1 with every vjeux path on a flagged build of lib/vj_attn.py (VJX2_FLAGS below):
the lib-default build fails the decode layer's queued-replay soak at verify-32 sliding (decode s17 race1.txt);
see lab/vjx/s2/ for the bisect and gates.
vjx1 (prex lane, Oct 27): vjeux v298 (lib/vj_attn.py, verbatim, Apache-2.0) on every shape except sliding
8-token verify at batch <= 16, which stays on ours (paired h2h: vjeux +10% at verify-1 sliding, +2.9% at verify-16 sliding;
vjeux faster on the other 10 shapes, +4.7% implied overall).
attnx J (fbb+slvo+fb2): lab/debug code compiled out (lab/attnx/J/mk_j.py).
attnx A: v38 + full verify b1 as _attn_vq_kernel (prologue folded in) + f16-partial PDL combine.
v38: v37p + lib/attn_slv.py OST at nb 2 (sliding verify b17..32): o parked in smem across block 1, so ptxas no
longer serializes slv_kernel<2>'s 22 wgmmas at 96 regs (b32 paired 0.968-0.972).
v37: v34 + lib/attn_sliding.py GM decode merge (cluster-free red.add + acq_rel ticket, v4 finalizer) at sliding decode b16 and b25..33.
v34: v33 + lib/attn_fbb.py (one-kernel full decode at batch 2..64).
v33: v32 + lib/attn_slv.py tail: sigmoid(gate) before the receive wait, reciprocal multiplies (no IEEE division slow paths).
v32: v30 + lib/attn_sliding.py SL_DH16 (sliding decode merge in the absolute frame: f16 o/l rows, no max; owner adds).
v30: plain lib bundle (attn v28 line + fb2 full decode b1 now dispatched from lib/attn_decode.py).
lib/attn_verify.py for full-layer 8-token verify at batch 9..32 (e4m3 P.V overlapped with softmax, length-balanced
schedule, grouped combine) and lib/attn_sliding.py's batch-1 decode fixes (early cache_loc, st.async push merge,
16-CTA clusters at batch <= 4). Env OKC_AB_NO_AVF=1 (local A/B only) disables attn_verify_full."""

import os

import torch
import torch

# v37p: parallel CUDA builds (as decode v57c). load_inline returns at once with a proxy whose first attribute access waits
# for its build; builds run in a thread pool (nvcc/ninja are subprocesses: the GIL is free; torch locks each build dir by
# name), deduped by extension name (one name = one source here). The tail of this file starts every build a scored shape
# needs at import. Same sources and flags: identical binaries; a build error surfaces at the module's first use.
import concurrent.futures as _pb_cf
import threading as _pb_th
import torch.utils.cpp_extension as _pb_ce
_PB_POOL = _pb_cf.ThreadPoolExecutor(8)
_pb_load_inline = _pb_ce.load_inline
_PB_BY_NAME = {}
_PB_LOCK = _pb_th.Lock()


class _PBMod:
    __slots__ = ("_pb_f",)

    def __init__(self, f):
        object.__setattr__(self, "_pb_f", f)

    def __getattr__(self, n):
        return getattr(object.__getattribute__(self, "_pb_f").result(), n)


def _pb_load(*a, **k):
    name = k.get("name", a[0] if a else None)
    with _PB_LOCK:
        if name not in _PB_BY_NAME:
            _PB_BY_NAME[name] = _PBMod(_PB_POOL.submit(_pb_load_inline, *a, **k))
        return _PB_BY_NAME[name]


_pb_ce.load_inline = _pb_load

# ---- begin lib/attn_decode.py (bundled from okc/lib) ----
"""Gated attention decode for Muse Spark Open on H200: decode steps and 8-token verify blocks over a
paged FP8 cache (page size 1 or larger), any GQA ratio with head_dim 64.

Used by: muse_attention_decode (owner), muse_decode_layer. Not for prefill (q_len > 8).
Measured Oct 23 on our H200, local judge (official adds ~4 us fixed cost per shape, both sides):
  attention problem 2.16x local / v2 1.58x official; full decode b16/b32 97/184 us (SGLang 200/384); full verify b16/b32
  134/260 us (201/388); sliding b1 decode 3.4 us after overhead (SGLang 16).

Pipeline (three kernels chained with programmatic dependent launch):
  1. _prologue_kernel   per-head RMSNorm of q and k, interleaved RoPE, q as E4M3, k/v as E4M3 into the cache
  2. decode (q_len 1):  _attn_fd_kernel, prologue fused in; both KV heads' query rows packed
                        block-diagonally into one MMA tile against whole 128-byte K/V rows
     verify (q_len 8):  _attn_verify_kernel, masks peeled to edge blocks, 5-stage pipeline; full layers at
                        batch >= 16 use the CUDA kernel below instead (av_verify: whole-row warp-specialized
                        producer, two per-head wgmma consumers; compiled with nvcc on first use)
  3. _combine_kernel    merge the KV splits, RMSNorm(head) * sigmoid(gate)

Entry point: gated_attention_decode(...) with plain tensors (see its docstring).
"""
import math
import os

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

# ---- begin lib/attn_sliding.py (bundled from okc/lib) ----
"""One-launch sliding-window gated attention for Muse Spark Open on H200 (attention family B).

Used by: muse_attention_decode (sliding layers), muse_decode_layer. Scope: 16 query heads, 2 KV
heads, head_dim 64, q_len 1 or 8, window <= 2048, FP8 E4M3 paged cache (any page size).
Everything else returns None and the caller falls back (lib/attn_decode.py).

One kernel per call, one thread-block cluster of 8 CTAs per request:
  1. each CTA takes 1/8 of the window: loads its page-table slots, then issues every K/V row
     (whole 128-byte rows, both KV heads) with cp.async before doing anything else;
  2. while those loads fly: per-head RMSNorm of q and k, interleaved RoPE, q as E4M3 (block-diagonal
     over the two KV heads), the new tokens' K/V as E4M3 into the cache (rank 0) and into shared
     memory (the CTA whose slice holds them), so no CTA reads a cache row written in this launch;
  3. tensor cores: S = Q_bd . K^T with m16n8k32 E4M3, online softmax, O += P . V with m16n8k16 f16
     (V's columns are permuted so each thread reads 16 contiguous bytes per key);
  4. the 8 CTAs merge their partials through distributed shared memory (no second kernel, no global
     round trip), then RMSNorm(head) * sigmoid(gate) and the bf16 store.
"""
import torch

_SL_SRC = r"""
#ifndef SL_STAMP
#define SL_STAMP 0   // lab stamps (clock64 into dbg) only in _sl_ext(st=True) builds
#endif
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cooperative_groups.h>
#include <stdint.h>
namespace cg = cooperative_groups;

#define SL_HQ 16
#define SL_HKV 2
#define SL_QKVW 2304
#define SL_ROWB 144
#define SL_RSTR 68   // receive row stride in floats: 16-byte aligned rows for float4 remote stores
#define SL_PSTR 66   // partial row stride in floats: float2-aligned, 2-way bank conflicts at most

__device__ __forceinline__ float sl_ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }

__device__ __forceinline__ void sl_mma_e4m3(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void sl_mma_f16(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t sl_h2(float lo, float hi) {
  __half2 h = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ uint32_t sl_fp8x2_h2(uint32_t pair) {  // low byte -> low half
  __half2_raw r = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(pair & 0xFFFFu), __NV_E4M3);
  return (uint32_t)r.x | ((uint32_t)r.y << 16);
}
__device__ __forceinline__ uint32_t sl_f4_fp8(float a, float b, float c, float d) {
  uint32_t lo = __nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
  uint32_t hi = __nv_cvt_float2_to_fp8x2(make_float2(c, d), __NV_SATFINITE, __NV_E4M3);
  return (lo & 0xFFFFu) | (hi << 16);
}
__device__ __forceinline__ void sl_cp16(void* smem, const void* g) {
  uint32_t s = (uint32_t)__cvta_generic_to_shared(smem);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(s), "l"(g));
}

#ifndef SL_PDLW  // SL_PDLW 1 (env SL_PDLW=1, decode layer): decode instances with 8-CTA groups (batch > 4) launch as PDL
#define SL_PDLW 0   // dependents of the qkv projection; qkv is read only after griddepcontrol.wait (sl_kernel SLPW).
#endif              // SL_PDLW 2 (decode s16 = decode s15 APDL): every instance is a PDL dependent; decode (any C, GM too)
                    // waits after the K/V chain is issued, verify (L > 1) waits at entry
#ifndef SL_DH16
// decode (q_len 1) merge in the absolute frame (QK-norm score bound, checked on the host): warps stage f16 o / l rows +
// the f32 weight l 2^m, the CTA sums w (o / l) with no max, pushes the sums and the summed weight, and the owner just
// adds its C sources (no max, no exp). Paired raw vs the max-based merge: b1 -3.6..-4.2%, b4 -4.3..-4.9%,
// b16 -3.8..-3.9% (attn lane, Oct 26: muse_attention_decode/lab/sld5.py SL_H16=2, lab/prof/sld5c.txt)
#define SL_DH16 1
#endif
// GM decode merge (attn lane, Oct 26 s2; muse_attention_decode/lab/sl32_ab.py, prof/sl_gm*.txt): no cluster; every
// CTA red.adds its absolute-frame partial (o sums [16][64], weight sums [16]) into its request's accumulator, takes an
// acq_rel ticket, and the last arriver norm-gates, writes out and re-zeroes. Without the cluster the C CTAs of a
// request need not be co-scheduled, so batch 25..33 (2 CTAs/SM) fits one wave. Accumulators are self-maintaining
// module globals: one sliding decode call at a time per device (as lib/attn_fbb.py's workspace).
__device__ float slgm_acc[64 * 1040];
__device__ int slgm_tick[64];
#ifndef SL_MBAR
#define SL_MBAR 1   // decode: pushes signal the owner's mbarrier (st.async) instead of a closing cluster barrier
#endif
__device__ __forceinline__ uint32_t sl_s32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ uint32_t sl_mapa(uint32_t a, int r) {
  uint32_t o; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(o) : "r"(a), "r"(r)); return o;
}
__device__ __forceinline__ void sl_st4(uint32_t ra, float4 v, uint32_t rb) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
               :: "r"(ra), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(rb) : "memory");
}
__device__ __forceinline__ void sl_st1(uint32_t ra, float v, uint32_t rb) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];"
               :: "r"(ra), "r"(__float_as_uint(v)), "r"(rb) : "memory");
}

struct SlTile {
  uint32_t qa[4][4];
  float o[16][4];   // full C fragment per n-tile: rows g (head 0 columns) and g+8 (head 1 columns)
  float m[2], l[2];
};

template <int L, int C, int KMAX>
__device__ __forceinline__ void sl_init_tile(SlTile& T, const uint8_t* qs, int j, int g, int t4) {
  #pragma unroll
  for (int ks = 0; ks < 4; ++ks) {
    const uint8_t* r0 = qs + (j * 16 + g) * SL_ROWB + ks * 32 + t4 * 4;
    const uint8_t* r1 = r0 + 8 * SL_ROWB;
    T.qa[ks][0] = *reinterpret_cast<const uint32_t*>(r0);
    T.qa[ks][1] = *reinterpret_cast<const uint32_t*>(r1);
    T.qa[ks][2] = *reinterpret_cast<const uint32_t*>(r0 + 16);
    T.qa[ks][3] = *reinterpret_cast<const uint32_t*>(r1 + 16);
  }
  #pragma unroll
  for (int nd = 0; nd < 16; ++nd) { T.o[nd][0] = T.o[nd][1] = T.o[nd][2] = T.o[nd][3] = 0.f; }
  T.m[0] = T.m[1] = -INFINITY;
  T.l[0] = T.l[1] = 0.f;
}

// keys [kb, kb + KC) of this CTA's slice, against query token j's 16 rows
template <int L, int KC>
__device__ __forceinline__ void sl_chunk(SlTile& T, const uint8_t* ks_, const uint8_t* vs_, int kb, int j, int nk,
                                         int start, int seq, int window, float qk, int g, int t4) {
  constexpr int NT = KC / 8;
  float s[NT][4];
  #pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
    const uint8_t* kr = ks_ + (kb + nt * 8 + g) * SL_ROWB + t4 * 4;
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      uint32_t b0 = *reinterpret_cast<const uint32_t*>(kr + ks * 32);
      uint32_t b1 = *reinterpret_cast<const uint32_t*>(kr + ks * 32 + 16);
      sl_mma_e4m3(s[nt], T.qa[ks], b0, b1);
    }
  }
  const int p = seq + j;
  #pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
      int kl = kb + nt * 8 + t4 * 2 + (c & 1);
      int t = start + kl;
      bool ok = kl < nk;
      if (L > 1) ok = ok && t <= p && t > p - window;
      s[nt][c] = ok ? s[nt][c] * qk : -INFINITY;
    }
  }
  float mx0 = -INFINITY, mx1 = -INFINITY;
  #pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    mx0 = fmaxf(mx0, fmaxf(s[nt][0], s[nt][1]));
    mx1 = fmaxf(mx1, fmaxf(s[nt][2], s[nt][3]));
  }
  mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
  mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
  mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
  mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
  float mn0 = fmaxf(T.m[0], mx0), mn1 = fmaxf(T.m[1], mx1);
  float mu0 = mn0 == -INFINITY ? 0.f : mn0, mu1 = mn1 == -INFINITY ? 0.f : mn1;
  float a0 = sl_ex2(T.m[0] - mu0), a1 = sl_ex2(T.m[1] - mu1);
  float ls0 = 0.f, ls1 = 0.f;
  #pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    s[nt][0] = sl_ex2(s[nt][0] - mu0); s[nt][1] = sl_ex2(s[nt][1] - mu0);
    s[nt][2] = sl_ex2(s[nt][2] - mu1); s[nt][3] = sl_ex2(s[nt][3] - mu1);
    ls0 += s[nt][0] + s[nt][1];
    ls1 += s[nt][2] + s[nt][3];
  }
  T.l[0] = T.l[0] * a0 + ls0; T.l[1] = T.l[1] * a1 + ls1;
  T.m[0] = mn0; T.m[1] = mn1;
  #pragma unroll
  for (int nd = 0; nd < 16; ++nd) { T.o[nd][0] *= a0; T.o[nd][1] *= a0; T.o[nd][2] *= a1; T.o[nd][3] *= a1; }
  #pragma unroll
  for (int kk = 0; kk < KC / 16; ++kk) {
    uint32_t pa[4] = {sl_h2(s[2 * kk][0], s[2 * kk][1]), sl_h2(s[2 * kk][2], s[2 * kk][3]),
                      sl_h2(s[2 * kk + 1][0], s[2 * kk + 1][1]), sl_h2(s[2 * kk + 1][2], s[2 * kk + 1][3])};
    const int k0 = kb + kk * 16 + t4 * 2;
    uint4 v0 = *reinterpret_cast<const uint4*>(vs_ + k0 * SL_ROWB + g * 16);
    uint4 v1 = *reinterpret_cast<const uint4*>(vs_ + (k0 + 1) * SL_ROWB + g * 16);
    uint4 v8 = *reinterpret_cast<const uint4*>(vs_ + (k0 + 8) * SL_ROWB + g * 16);
    uint4 v9 = *reinterpret_cast<const uint4*>(vs_ + (k0 + 9) * SL_ROWB + g * 16);
    const uint32_t w0[4] = {v0.x, v0.y, v0.z, v0.w}, w1[4] = {v1.x, v1.y, v1.z, v1.w};
    const uint32_t w8[4] = {v8.x, v8.y, v8.z, v8.w}, w9[4] = {v9.x, v9.y, v9.z, v9.w};
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
      uint32_t lo01 = __byte_perm(w0[q], w1[q], 0x5140), hi01 = __byte_perm(w0[q], w1[q], 0x7362);
      uint32_t lo89 = __byte_perm(w8[q], w9[q], 0x5140), hi89 = __byte_perm(w8[q], w9[q], 0x7362);
      uint32_t pb0[4] = {sl_fp8x2_h2(lo01), sl_fp8x2_h2(lo01 >> 16), sl_fp8x2_h2(hi01), sl_fp8x2_h2(hi01 >> 16)};
      uint32_t pb1[4] = {sl_fp8x2_h2(lo89), sl_fp8x2_h2(lo89 >> 16), sl_fp8x2_h2(hi89), sl_fp8x2_h2(hi89 >> 16)};
      #pragma unroll
      for (int e = 0; e < 4; ++e) sl_mma_f16(T.o[q * 4 + e], pa, pb0[e], pb1[e]);
    }
  }
}

template <int L>
__device__ __forceinline__ void sl_store_partial(const SlTile& T, float* pbuf, float* pm, float* pl, int split, int j,
                                                 int g, int t4, float vsc) {
  constexpr int R = 16 * L;
  float l0 = T.l[0], l1 = T.l[1];
  l0 += __shfl_xor_sync(0xffffffffu, l0, 1); l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 1); l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
  const int rh = t4 < 2 ? 0 : 1;
  const int qrow = j * 16 + g + 8 * rh;
  float* dst = pbuf + ((size_t)split * R + qrow) * SL_PSTR;
  #pragma unroll
  for (int nd = 0; nd < 16; ++nd) {
    // compile-time register indices only (a runtime index would push T.o into local memory)
    const float o0 = rh ? T.o[nd][2] : T.o[nd][0], o1 = rh ? T.o[nd][3] : T.o[nd][1];
    dst[((t4 & 1) * 2 + 0) * 16 + nd] = o0 * vsc;
    dst[((t4 & 1) * 2 + 1) * 16 + nd] = o1 * vsc;
  }
  if (t4 == 0) {
    pm[split * R + j * 16 + g] = T.m[0]; pl[split * R + j * 16 + g] = l0;
    pm[split * R + j * 16 + g + 8] = T.m[1]; pl[split * R + j * 16 + g + 8] = l1;
  }
}

// ---- verify (q_len 8): one m16 tile per (KV head h, token pair i), rows g -> token 2i, g+8 -> token 2i+1,
// both for q head h*8+g. No block-diagonal waste: QK uses the head's 64 bytes of each K row (2 k32 steps),
// P.V the head's 64 columns (8 n-tiles; column n=g of n-tile nd is head dim g*8+nd).
struct SlVTile {
  uint32_t qa[2][4];
  float o[8][4];
  float m[2], l[2];
};

__device__ __forceinline__ void sl_vinit(SlVTile& T, const uint8_t* qs, int h, int i, int g, int t4) {
  #pragma unroll
  for (int ks = 0; ks < 2; ++ks) {
    const uint8_t* r0 = qs + ((2 * i) * 16 + h * 8 + g) * SL_ROWB + h * 64 + ks * 32 + t4 * 4;
    const uint8_t* r1 = qs + ((2 * i + 1) * 16 + h * 8 + g) * SL_ROWB + h * 64 + ks * 32 + t4 * 4;
    T.qa[ks][0] = *reinterpret_cast<const uint32_t*>(r0);
    T.qa[ks][1] = *reinterpret_cast<const uint32_t*>(r1);
    T.qa[ks][2] = *reinterpret_cast<const uint32_t*>(r0 + 16);
    T.qa[ks][3] = *reinterpret_cast<const uint32_t*>(r1 + 16);
  }
  #pragma unroll
  for (int nd = 0; nd < 8; ++nd) T.o[nd][0] = T.o[nd][1] = T.o[nd][2] = T.o[nd][3] = 0.f;
  T.m[0] = T.m[1] = -INFINITY;
  T.l[0] = T.l[1] = 0.f;
}

template <int KC>
__device__ __forceinline__ void sl_vchunk(SlVTile& T, const uint8_t* ks_, const uint8_t* vs_, int kb, int h, int i,
                                          int nk, int start, int seq, int window, float qk, int g, int t4) {
  constexpr int NT = KC / 8;
  float s[NT][4];
  #pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
    const uint8_t* kr = ks_ + (kb + nt * 8 + g) * SL_ROWB + h * 64 + t4 * 4;
    #pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      uint32_t b0 = *reinterpret_cast<const uint32_t*>(kr + ks * 32);
      uint32_t b1 = *reinterpret_cast<const uint32_t*>(kr + ks * 32 + 16);
      sl_mma_e4m3(s[nt], T.qa[ks], b0, b1);
    }
  }
  const int p0 = seq + 2 * i, p1 = p0 + 1;
  // only chunks that touch a window / causal / slice edge need per-element masks
  const int t_lo = start + kb, t_hi = start + kb + KC - 1;
  const bool interior = kb + KC <= nk && t_hi <= p0 && t_lo > p1 - window;
  #pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
      const int kl = kb + nt * 8 + t4 * 2 + (c & 1);
      const int t = start + kl;
      const int p = (c < 2) ? p0 : p1;
      const bool ok = interior || (kl < nk && t <= p && t > p - window);
      s[nt][c] = ok ? s[nt][c] * qk : -INFINITY;
    }
  }
  float mx0 = -INFINITY, mx1 = -INFINITY;
  #pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    mx0 = fmaxf(mx0, fmaxf(s[nt][0], s[nt][1]));
    mx1 = fmaxf(mx1, fmaxf(s[nt][2], s[nt][3]));
  }
  mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
  mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
  mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
  mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
  const float mn0 = fmaxf(T.m[0], mx0), mn1 = fmaxf(T.m[1], mx1);
  const float mu0 = mn0 == -INFINITY ? 0.f : mn0, mu1 = mn1 == -INFINITY ? 0.f : mn1;
  const float a0 = sl_ex2(T.m[0] - mu0), a1 = sl_ex2(T.m[1] - mu1);
  float ls0 = 0.f, ls1 = 0.f;
  #pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    s[nt][0] = sl_ex2(s[nt][0] - mu0); s[nt][1] = sl_ex2(s[nt][1] - mu0);
    s[nt][2] = sl_ex2(s[nt][2] - mu1); s[nt][3] = sl_ex2(s[nt][3] - mu1);
    ls0 += s[nt][0] + s[nt][1];
    ls1 += s[nt][2] + s[nt][3];
  }
  T.l[0] = T.l[0] * a0 + ls0; T.l[1] = T.l[1] * a1 + ls1;
  T.m[0] = mn0; T.m[1] = mn1;
  #pragma unroll
  for (int nd = 0; nd < 8; ++nd) { T.o[nd][0] *= a0; T.o[nd][1] *= a0; T.o[nd][2] *= a1; T.o[nd][3] *= a1; }
  #pragma unroll
  for (int kk = 0; kk < KC / 16; ++kk) {
    uint32_t pa[4] = {sl_h2(s[2 * kk][0], s[2 * kk][1]), sl_h2(s[2 * kk][2], s[2 * kk][3]),
                      sl_h2(s[2 * kk + 1][0], s[2 * kk + 1][1]), sl_h2(s[2 * kk + 1][2], s[2 * kk + 1][3])};
    const int k0 = kb + kk * 16 + t4 * 2;
    const uint8_t* vb = vs_ + h * 64 + g * 8;
    const uint2 v0 = *reinterpret_cast<const uint2*>(vb + k0 * SL_ROWB);
    const uint2 v1 = *reinterpret_cast<const uint2*>(vb + (k0 + 1) * SL_ROWB);
    const uint2 v8 = *reinterpret_cast<const uint2*>(vb + (k0 + 8) * SL_ROWB);
    const uint2 v9 = *reinterpret_cast<const uint2*>(vb + (k0 + 9) * SL_ROWB);
    const uint32_t w0[2] = {v0.x, v0.y}, w1[2] = {v1.x, v1.y}, w8[2] = {v8.x, v8.y}, w9[2] = {v9.x, v9.y};
    #pragma unroll
    for (int q = 0; q < 2; ++q) {
      uint32_t lo01 = __byte_perm(w0[q], w1[q], 0x5140), hi01 = __byte_perm(w0[q], w1[q], 0x7362);
      uint32_t lo89 = __byte_perm(w8[q], w9[q], 0x5140), hi89 = __byte_perm(w8[q], w9[q], 0x7362);
      uint32_t pb0[4] = {sl_fp8x2_h2(lo01), sl_fp8x2_h2(lo01 >> 16), sl_fp8x2_h2(hi01), sl_fp8x2_h2(hi01 >> 16)};
      uint32_t pb1[4] = {sl_fp8x2_h2(lo89), sl_fp8x2_h2(lo89 >> 16), sl_fp8x2_h2(hi89), sl_fp8x2_h2(hi89 >> 16)};
      #pragma unroll
      for (int e = 0; e < 4; ++e) sl_mma_f16(T.o[q * 4 + e], pa, pb0[e], pb1[e]);
    }
  }
}

__device__ __forceinline__ void sl_vstore(const SlVTile& T, float* pbuf, float* pm, float* pl, int h, int i, int g,
                                          int t4, float vsc, bool compact = false) {
  float l0 = T.l[0], l1 = T.l[1];
  l0 += __shfl_xor_sync(0xffffffffu, l0, 1); l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 1); l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
  // compact (one KV head per cluster): row = token * 8 + head-in-group
  const int r0 = compact ? (2 * i) * 8 + g : (2 * i) * 16 + h * 8 + g;
  const int r1 = compact ? (2 * i + 1) * 8 + g : (2 * i + 1) * 16 + h * 8 + g;
  #pragma unroll
  for (int nd = 0; nd < 8; ++nd) {
    #pragma unroll
    for (int c = 0; c < 2; ++c) {
      const int d = (t4 * 2 + c) * 8 + nd;
      pbuf[r0 * SL_PSTR + d] = T.o[nd][c] * vsc;
      pbuf[r1 * SL_PSTR + d] = T.o[nd][2 + c] * vsc;
    }
  }
  if (t4 == 0) { pm[r0] = T.m[0]; pl[r0] = l0; pm[r1] = T.m[1]; pl[r1] = l1; }
}

template <int L, int C, int KMAX, int NW, int HS = 1, bool GMT = false>
__global__ void __launch_bounds__(NW * 32, 1)
sl_kernel(const __nv_bfloat16* __restrict__ qkv, const int64_t* __restrict__ positions,
          const int64_t* __restrict__ cache_loc, const int* __restrict__ seq_lens, const int* __restrict__ page_table,
          int pt_stride, uint8_t* __restrict__ k_cache, uint8_t* __restrict__ v_cache,
          const float* __restrict__ k_scale_p, const float* __restrict__ v_scale_p, const float* __restrict__ inv_freq,
          __nv_bfloat16* __restrict__ out, int page_size, int window, int rope, float scale_log2,
          long long* __restrict__ dbg) {
  extern __shared__ __align__(128) uint8_t smem[];
  if constexpr (SL_PDLW >= 2 && L > 1) asm volatile("griddepcontrol.wait;" ::: "memory");  // verify reads qkv first
  // PDL: let a dependent launched with programmatic serialization (decode layer's o projection) start
  // streaming its weights now; it waits (griddepcontrol.wait) before reading this kernel's output.
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
// lab stamps exist only in SL_STAMP builds (_sl_ext(st=True), when a dbg tensor is passed). attnx C (Oct 27) compiled
// them out of the 16-CTA instance (sliding decode b1 0.964 vs A/A 0.994, lab/attnx/C/r12_c1_confirm_gates.txt); the
// tool lane's debug audit (lab/research/debug_audit.md) out of every instance (GM decode b16/b32).
#define SL_T(k) do { if (SL_STAMP && dbg && blockIdx.x == 0 && threadIdx.x == 0) dbg[k] = clock64(); } while (0)
  SL_T(0);
  constexpr int R = 16 * L;
  constexpr int NT_ = NW * 32;
  constexpr int NS = (L == 1) ? NW : 1;
  constexpr int KC = (L == 1) ? KMAX / NW : 32;
  // HSP (verify, HS == 2): one cluster per (request, KV head): 4 token-pair tiles x NW/4 key quarters, 64 rows
  constexpr bool HSP = L > 1 && HS == 2;
  constexpr int KH = (L == 1) ? 1 : (HSP ? NW / 4 : NW / 8);  // verify: key parts per tile
  constexpr int RR = HSP ? 64 : 16 * L;                     // rows per partial set
  uint8_t* qs = smem;
  uint8_t* ks_ = smem + L * 16 * SL_ROWB + KMAX * 4;
  uint8_t* vs_ = ks_ + KMAX * SL_ROWB;
  // decode push-merge receive buffer (not aliased: peers may push while this CTA still computes):
  // rows r with r % C == rank, from every source CTA: [C src][R / C][SL_RSTR], then m [C][R/C], l [C][R/C]
  constexpr int RPC = (R + C - 1) / C;
  float* rcv_o = reinterpret_cast<float*>(vs_ + KMAX * SL_ROWB);
  float* rcv_m = rcv_o + C * RPC * SL_RSTR;
  float* rcv_l = rcv_m + C * RPC;
  // per-split partials [NS][R][SL_PSTR]: decode aliases the K rows (written after compute); verify keeps
  // [KH][R][SL_PSTR] in its own region after the receive buffer
  float* pbuf = (L == 1) ? reinterpret_cast<float*>(ks_) : rcv_l + C * RPC;
  float* pm = pbuf + (L == 1 ? NS : KH) * RR * SL_PSTR;
  float* pl = pm + (L == 1 ? NS : KH) * RR;
  // the CTA's merged partial [R][SL_PSTR] (decode merges its warps first; verify has one split)
  float* pcb = (NS == 1) ? pbuf : pl + NS * R;
  float* pcm = (NS == 1) ? pm : pcb + R * SL_PSTR;
  float* pcl = (NS == 1) ? pl : pcm + R;

  constexpr bool GM = GMT && SL_DH16 && L == 1;
  static_assert(!GM || NT_ == R * 16, "GM finalizer: one thread per 4 output dims");
  cg::cluster_group cluster = cg::this_cluster();
  const int rank = GM ? (int)(blockIdx.x % C) : (int)cluster.block_rank();
  // decode receive barrier: one arrival (expect_tx by thread 0) + the bytes every source pushes here
  __shared__ __align__(8) uint64_t sl_rbar;
  constexpr bool MB = SL_MBAR && (L == 1 || HSP) && !GM;
  if (MB) {
    if (threadIdx.x == 0) {
      const int nown = ((HSP ? 64 : 16 * L) - rank + C - 1) / C;  // rows r < R with r % C == rank
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(sl_s32(&sl_rbar)) : "memory");
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(sl_s32(&sl_rbar)), "r"(C * nown * 264) : "memory");
    }
    asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");  // waited on just before the pushes
  }
  const int b = blockIdx.x / (C * HS);
  const int hc = HSP ? (blockIdx.x / C) % 2 : 0;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, t4 = lane & 3;

  const int gr = tid >> 3, l8 = tid & 7;
  constexpr int UNITS = SL_HQ + 2 * SL_HKV;
  constexpr int GS = NT_ / 8;
  constexpr int MAXIT = (L * UNITS + GS - 1) / GS;
  uint4 raws[MAXIT];
  float poss[MAXIT];
  __nv_bfloat162 hs_gate = __floats2bfloat162_rn(0.f, 0.f);
  if (HSP) {  // independent of the seq -> slot -> row chain: issue first (own head's 8 q + k + v per token)
    #pragma unroll
    for (int it = 0; it < MAXIT; ++it) {
      const int u = gr + it * GS;
      if (u < L * 10) {
        const int j = u / 10, w0 = u % 10;
        const int w = w0 < 8 ? hc * 8 + w0 : (w0 == 8 ? SL_HQ + hc : SL_HQ + SL_HKV + hc);
        raws[it] = *reinterpret_cast<const uint4*>(qkv + (int64_t)(b * L + j) * SL_QKVW + w * 64 + l8 * 8);
        poss[it] = (float)positions[b * L + j];
      }
    }
    if (warp < 64 / C) {  // the final merge's rows: warp w owns row rank + C w
      const int r = rank + C * warp;
      hs_gate = *reinterpret_cast<const __nv_bfloat162*>(qkv + (int64_t)(b * L + r / 8) * SL_QKVW +
                                                        (SL_HQ + 2 * SL_HKV) * 64 + (hc * 8 + r % 8) * 64 + 2 * lane);
    }
  }
  // decode: independent of the seq -> slot -> row chain, so issue these loads first
  uint4 pre_raw = make_uint4(0, 0, 0, 0);
  float pre_pos = 0.f, pre_inv[4] = {0.f, 0.f, 0.f, 0.f};
  __nv_bfloat162 pre_gate = __floats2bfloat162_rn(0.f, 0.f);
  uint2 gm_g4 = make_uint2(0u, 0u);   // GM: gate dims 4 tid .. + 3 (row tid / 16)
  int64_t pre_loc = 0;
  // SLPW (decx/pdl, batch > 4): PDL dependent of the qkv projection; everything before the wait below (seq, page-table
  // slots, the cached K/V rows) is independent of it. The cache row this launch writes comes from pre_raw (after the wait).
  // Not the GM (cluster-free) instance: GM + SLPW corrupted every queued replay in lab/soak.py (decx comb, b16 / b32)
  constexpr bool SLPW = SL_PDLW >= 2 ? L == 1 : (SL_PDLW && L == 1 && C == 8 && !GMT);
  auto qkv_loads = [&]() {
    if (gr < UNITS) pre_raw = *reinterpret_cast<const uint4*>(qkv + (int64_t)b * SL_QKVW + gr * 64 + l8 * 8);
    const int r0 = rank + C * warp;
    if (GM)
      gm_g4 = *reinterpret_cast<const uint2*>(qkv + (int64_t)b * SL_QKVW + (SL_HQ + 2 * SL_HKV) * 64 + tid * 4);
    else if (r0 < 16)
      pre_gate = *reinterpret_cast<const __nv_bfloat162*>(qkv + (int64_t)b * SL_QKVW + (SL_HQ + 2 * SL_HKV) * 64 +
                                                         r0 * 64 + 2 * lane);
  };
  if (L == 1) {
    if (!SLPW) qkv_loads();
    pre_pos = (float)positions[b];
    if (rank == 0) pre_loc = cache_loc[b];  // rank 0 writes the new token's cache row: no cold load mid-prologue
  }
  #pragma unroll
  for (int i = 0; i < 4; ++i) pre_inv[i] = inv_freq[l8 * 4 + i];
  // RoPE table: (cos, sin) per (token, frequency), computed once per CTA instead of once per head
  float tab_p = 0.f, tab_inv = 0.f;
  if (rope && tid < L * 32) {
    tab_p = (float)positions[b * L + tid / 32];
    tab_inv = inv_freq[tid % 32];
  }
  const float ksc = *k_scale_p, vsc = *v_scale_p;
  const int seq = seq_lens[b];
  const int ntot = seq + L;
  const int lo = max(0, seq - window + 1);
  const int n = ntot - lo;
  const int chunk = (((n + C - 1) / C) + 15) / 16 * 16;
  const int start = lo + rank * chunk;
  const int end = min(start + chunk, ntot);
  const int nk = max(end - start, 0);
  const int ncached = max(min(end, seq) - start, 0);
  if (SL_STAMP && dbg && blockIdx.x == 0 && threadIdx.x == 0 && nk >= 0) dbg[9] = clock64();  // seq known

  // 1. page-table slots, then every K/V row of the slice in flight (16-byte cp.async; small TMA
  //    bulk copies were slower: one engine per SM, per-request overhead)
  int* slots = reinterpret_cast<int*>(smem + L * 16 * SL_ROWB);
  const int* ptb = page_table + (int64_t)b * pt_stride;
  if (L == 1 && NT_ >= KMAX) {
    // warp w copies keys [32 w, 32 w + 32) (the keys it attends): lane l looks up key 32 w + l's slot,
    // then each cp.async instruction moves two whole keys (K and V, 8 x 16 B each): 4 cache lines,
    // coalesced. (One key per thread made every instruction touch 32 lines and the issue phase
    // ran ~7K cycles.)
    constexpr int KW = KMAX / NW;  // keys per warp (<= 32)
    const int kw = warp * KW;
    int my_slot = 0;
    if (lane < KW && kw + lane < ncached) {
      const int t = start + kw + lane;
      my_slot = page_size == 1 ? ptb[t] : ptb[t / page_size] * page_size + t % page_size;
    }
    if (SL_STAMP && dbg && blockIdx.x == 0 && threadIdx.x == 0 && my_slot >= 0) dbg[10] = clock64();  // slot known
    const int part = (lane >> 3) & 1, piece = lane & 7;
    #pragma unroll
    for (int it = 0; it < KW / 2; ++it) {
      const int kl = it * 2 + (lane >> 4);
      const int slot = __shfl_sync(0xffffffffu, my_slot, kl);
      const int key = kw + kl;
      if (key < ncached)
        sl_cp16((part ? vs_ : ks_) + key * SL_ROWB + piece * 16,
                (part ? v_cache : k_cache) + (int64_t)slot * 128 + piece * 16);
    }
  } else {
  for (int i = tid; i < ncached; i += NT_) {
    const int t = start + i;
    slots[i] = page_size == 1 ? ptb[t] : ptb[t / page_size] * page_size + t % page_size;
  }
  __syncthreads();
  SL_T(1);
  for (int i = tid; i < ncached * 16; i += NT_) {
    const int key = i >> 4, part = (i >> 3) & 1, piece = i & 7;
    const int64_t row = (int64_t)slots[key] * 128 + piece * 16;
    sl_cp16((part ? vs_ : ks_) + key * SL_ROWB + piece * 16, (part ? v_cache : k_cache) + row);
  }
  }
  asm volatile("cp.async.commit_group;");
  if constexpr (SLPW) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    qkv_loads();
  }
  SL_T(2);
  // V rows past the slice up to the 64-key chunk boundary: zero (p is 0 there, garbage could be NaN)
  const int nk_pad = (nk + KC - 1) / KC * KC;
  for (int i = tid; i < (nk_pad - nk) * 8; i += NT_)
    *reinterpret_cast<uint4*>(vs_ + (nk + i / 8) * SL_ROWB + (i % 8) * 16) = make_uint4(0, 0, 0, 0);

  {
    constexpr int KH2 = (L == 1) ? 0 : NW / 8;
    constexpr int RPC2 = (16 * L + C - 1) / C;
    float2* tab = reinterpret_cast<float2*>(smem + L * 16 * SL_ROWB + KMAX * 4 + 2 * KMAX * SL_ROWB +
                                            C * RPC2 * (SL_RSTR + 2) * 4 + KH2 * 16 * L * (SL_PSTR + 2) * 4);
    if (rope && tid < L * 32) {
      float sn, cs;
      sincosf(tab_p * tab_inv, &sn, &cs);
      tab[tid] = make_float2(cs, sn);
    }
  }
  __syncthreads();
  // 3. prologue, overlapping the loads: 16 groups of 8 threads, one 64-wide head per group step
  // q heads for every CTA; the new tokens' k / v only where they are written (rank 0) or attended (owner)
  const bool need_kv = rank == 0 || (seq - start < nk && seq + L - 1 - start >= 0);
  const int units = HSP ? 10 : (need_kv ? UNITS : SL_HQ);
  if (L > 1 && !HSP) {
    #pragma unroll
    for (int it = 0; it < MAXIT; ++it) {
      const int u = gr + it * GS;
      if (u < L * units) {
        const int j = u / units, w0 = u % units;
        const int w = HSP ? (w0 < 8 ? hc * 8 + w0 : (w0 == 8 ? SL_HQ + hc : SL_HQ + SL_HKV + hc)) : w0;
        raws[it] = *reinterpret_cast<const uint4*>(qkv + (int64_t)(b * L + j) * SL_QKVW + w * 64 + l8 * 8);
        poss[it] = (float)positions[b * L + j];
      }
    }
  }
  if (SL_STAMP && dbg && blockIdx.x == 0 && threadIdx.x == 0) dbg[11] = clock64();  // prologue starts
  #pragma unroll
  for (int it = 0; it < MAXIT; ++it) {
    const int u = gr + it * GS;
    if (u >= L * units) continue;  // warp-uniform: the bound is a multiple of 4 groups
    const int j = u / units, w0 = u % units;
    const int w = HSP ? (w0 < 8 ? hc * 8 + w0 : (w0 == 8 ? SL_HQ + hc : SL_HQ + SL_HKV + hc)) : w0;
    const uint4 raw = (L == 1) ? pre_raw : raws[it];
    const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
    float x[8];
    #pragma unroll
    for (int i = 0; i < 4; ++i) { float2 f = __bfloat1622float2(h2[i]); x[2 * i] = f.x; x[2 * i + 1] = f.y; }
    // the 8-lane reduction runs on every unit (v included): a full-mask shuffle inside a branch that
    // splits a warp would hang
    float ss = 0.f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) ss += x[i] * x[i];
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    if (w < SL_HQ + SL_HKV) {
      const float r = rsqrtf(ss / 64.f + 1e-5f);
      #pragma unroll
      for (int i = 0; i < 8; ++i) x[i] *= r;
      if (rope) {
        constexpr int KH2 = (L == 1) ? 0 : NW / 8;
        constexpr int RPC2 = (16 * L + C - 1) / C;
        const float2* tab = reinterpret_cast<const float2*>(smem + L * 16 * SL_ROWB + KMAX * 4 + 2 * KMAX * SL_ROWB +
                                                            C * RPC2 * (SL_RSTR + 2) * 4 + KH2 * 16 * L * (SL_PSTR + 2) * 4);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float2 cssn = tab[j * 32 + l8 * 4 + i];
          const float cs = cssn.x, sn = cssn.y;
          const float e = x[2 * i], o = x[2 * i + 1];
          x[2 * i] = e * cs - o * sn;
          x[2 * i + 1] = e * sn + o * cs;
        }
      }
    }
    if (w < SL_HQ) {
      uint8_t* row = qs + (j * 16 + w) * SL_ROWB;
      const int on = (w < 8 ? 0 : 64) + l8 * 8, off = (w < 8 ? 64 : 0) + l8 * 8;
      *reinterpret_cast<uint2*>(row + on) = make_uint2(sl_f4_fp8(x[0], x[1], x[2], x[3]), sl_f4_fp8(x[4], x[5], x[6], x[7]));
      *reinterpret_cast<uint2*>(row + off) = make_uint2(0u, 0u);
    } else {
      const bool isk = w < SL_HQ + SL_HKV;
      const int hk = isk ? w - SL_HQ : w - SL_HQ - SL_HKV;
      const float sc = isk ? ksc : vsc;
      #pragma unroll
      for (int i = 0; i < 8; ++i) x[i] = x[i] / sc;
      const uint2 val = make_uint2(sl_f4_fp8(x[0], x[1], x[2], x[3]), sl_f4_fp8(x[4], x[5], x[6], x[7]));
      const int ll = seq + j - start;
      if (ll >= 0 && ll < nk) *reinterpret_cast<uint2*>((isk ? ks_ : vs_) + ll * SL_ROWB + hk * 64 + l8 * 8) = val;
      if (rank == 0) {
        const int64_t slot = (L == 1) ? pre_loc : cache_loc[b * L + j];
        *reinterpret_cast<uint2*>((isk ? k_cache : v_cache) + slot * 128 + hk * 64 + l8 * 8) = val;
      }
    }
  }
  SL_T(3);
  asm volatile("cp.async.wait_all;");
  __syncthreads();
  SL_T(4);

  // 4. attention
  const float qk = scale_log2 * ksc;
  if (L == 1) {
    SlTile T;
    sl_init_tile<L, C, KMAX>(T, qs, 0, g, t4);
    const int kb = warp * KC;
    if (kb < nk) sl_chunk<L, KC>(T, ks_, vs_, kb, 0, nk, start, seq, window, qk, g, t4);
    __syncthreads();
    SL_T(5);
#if SL_DH16
    {
      float l0 = T.l[0], l1 = T.l[1];
      l0 += __shfl_xor_sync(0xffffffffu, l0, 1); l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
      l1 += __shfl_xor_sync(0xffffffffu, l1, 1); l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
      const int rh = t4 < 2 ? 0 : 1;   // t4 < 2 hold KV head 0's columns (row g), t4 >= 2 head 1's (row g + 8)
      const float ll = rh ? l1 : l0, mm = rh ? T.m[1] : T.m[0];
      const float il = ll > 0.f ? vsc / ll : 0.f;
      // [NW][R][36 words]: 64 f16 (o / l x v_scale) + the f32 weight l 2^m at word 32 (fits the K rows exactly)
      uint32_t* hrow = reinterpret_cast<uint32_t*>(pbuf) + (warp * R + g + 8 * rh) * 36;
      #pragma unroll
      for (int c = 0; c < 2; ++c) {
        uint32_t hv[8];
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
          const float x0 = rh ? T.o[2 * p][2 + c] : T.o[2 * p][c], x1 = rh ? T.o[2 * p + 1][2 + c] : T.o[2 * p + 1][c];
          hv[p] = sl_h2(x0 * il, x1 * il);
        }
        uint4* d4 = reinterpret_cast<uint4*>(hrow + ((t4 & 1) * 2 + c) * 8);
        d4[0] = make_uint4(hv[0], hv[1], hv[2], hv[3]);
        d4[1] = make_uint4(hv[4], hv[5], hv[6], hv[7]);
      }
      if ((t4 & 1) == 0) hrow[32] = __float_as_uint(ll > 0.f ? ll * sl_ex2(mm) : 0.f);
    }
#else
    sl_store_partial<L>(T, pbuf, pm, pl, warp, 0, g, t4, vsc);
#endif
    __syncthreads();
    if (MB) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");  // every peer's barrier is initialized
    // merge this CTA's NW warp partials: thread -> row tid / 16, dims 4 * (tid % 16) .. + 3
    if (tid < R * 16) {
      const int row = tid / 16, q4 = (tid % 16) * 4;
#if SL_DH16
      const float M = 0.f;   // absolute frame end to end: weights add
      float den = 0.f, num[4] = {0.f, 0.f, 0.f, 0.f};
      #pragma unroll
      for (int w = 0; w < NW; ++w) {
        const uint32_t* hrow = reinterpret_cast<const uint32_t*>(pbuf) + (w * R + row) * 36;
        const float wt = __uint_as_float(hrow[32]);
        const uint2 hv = *reinterpret_cast<const uint2*>(hrow + q4 / 2);
        const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&hv.x));
        const float2 bb = __half22float2(*reinterpret_cast<const __half2*>(&hv.y));
        num[0] += wt * a.x; num[1] += wt * a.y; num[2] += wt * bb.x; num[3] += wt * bb.y;
        den += wt;
      }
#else
      float M = -INFINITY;
      #pragma unroll
      for (int w = 0; w < NW; ++w) M = fmaxf(M, pm[w * R + row]);
      float den = 0.f, num[4] = {0.f, 0.f, 0.f, 0.f};
      #pragma unroll
      for (int w = 0; w < NW; ++w) {
        const float mw = pm[w * R + row];
        const float wt = mw == -INFINITY ? 0.f : sl_ex2(mw - M);
        den += pl[w * R + row] * wt;
        const float* src = pbuf + ((size_t)w * R + row) * SL_PSTR + q4;
        #pragma unroll
        for (int e = 0; e < 4; ++e) num[e] += src[e] * wt;
      }
#endif
      // push to the CTA that owns this row (fire-and-forget remote stores, hidden by the barrier)
      const int dst_cta = row % C, idx = row / C;
      if (GM) {
        float* ga = slgm_acc + b * 1040;
        asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(ga + row * 64 + q4), "f"(num[0]), "f"(num[1]),
                     "f"(num[2]), "f"(num[3]) : "memory");
        if (q4 == 0) asm volatile("red.global.add.f32 [%0], %1;" :: "l"(ga + 1024 + row), "f"(den) : "memory");
      } else if (MB) {
        const uint32_t rb = sl_mapa(sl_s32(&sl_rbar), dst_cta);
        sl_st4(sl_mapa(sl_s32(rcv_o + (rank * RPC + idx) * SL_RSTR + q4), dst_cta), make_float4(num[0], num[1], num[2], num[3]), rb);
        if (q4 == 0) {
          sl_st1(sl_mapa(sl_s32(rcv_m + rank * RPC + idx), dst_cta), M, rb);
          sl_st1(sl_mapa(sl_s32(rcv_l + rank * RPC + idx), dst_cta), den, rb);
        }
      } else {
      float* ro = cluster.map_shared_rank(rcv_o, dst_cta) + (rank * RPC + idx) * SL_RSTR + q4;
      *reinterpret_cast<float4*>(ro) = make_float4(num[0], num[1], num[2], num[3]);
      if (q4 == 0) {
        cluster.map_shared_rank(rcv_m, dst_cta)[rank * RPC + idx] = M;
        cluster.map_shared_rank(rcv_l, dst_cta)[rank * RPC + idx] = den;
      }
      }
    }
  } else {
    // verify: warp -> tile (KV head, token pair) = warp % 8, key half warp / 8 (alternate KC-key chunks)
    const int tile = HSP ? warp % 4 : warp % 8, half = HSP ? warp / 4 : warp / 8;
    const int h = HSP ? hc : tile / 4, i = tile % 4;
    SlVTile T;
    sl_vinit(T, qs, h, i, g, t4);
    if (SL_STAMP && dbg && blockIdx.x == 0 && threadIdx.x == 0) dbg[12] = clock64();
    int ci = 0;
    for (int kb = half * KC; kb < nk; kb += KH * KC) {
      sl_vchunk<KC>(T, ks_, vs_, kb, h, i, nk, start, seq, window, qk, g, t4);
      if (SL_STAMP && dbg && blockIdx.x == 0 && threadIdx.x == 0 && ci < 3) dbg[13 + ci] = clock64();
      ++ci;
    }
    sl_vstore(T, pbuf + (size_t)half * RR * SL_PSTR, pm + half * RR, pl + half * RR, h, i, g, t4, vsc, HSP);
    __syncthreads();
    if (MB) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");  // every peer's barrier is initialized
    for (int it = tid; it < RR * 16; it += NT_) {
      const int row = it / 16, q4 = (it % 16) * 4;
      float M = -INFINITY;
      #pragma unroll
      for (int hh = 0; hh < KH; ++hh) M = fmaxf(M, pm[hh * RR + row]);
      float den = 0.f, num[4] = {0.f, 0.f, 0.f, 0.f};
      #pragma unroll
      for (int hh = 0; hh < KH; ++hh) {
        const float mw = pm[hh * RR + row];
        const float wt = mw == -INFINITY ? 0.f : sl_ex2(mw - M);
        den += pl[hh * RR + row] * wt;
        const float* src = pbuf + ((size_t)hh * RR + row) * SL_PSTR + q4;
        #pragma unroll
        for (int e = 0; e < 4; ++e) num[e] += src[e] * wt;
      }
      const int dst_cta = row % C, idx = row / C;
      if (MB) {
        const uint32_t rb = sl_mapa(sl_s32(&sl_rbar), dst_cta);
        sl_st4(sl_mapa(sl_s32(rcv_o + (rank * RPC + idx) * SL_RSTR + q4), dst_cta), make_float4(num[0], num[1], num[2], num[3]), rb);
        if (q4 == 0) {
          sl_st1(sl_mapa(sl_s32(rcv_m + rank * RPC + idx), dst_cta), M, rb);
          sl_st1(sl_mapa(sl_s32(rcv_l + rank * RPC + idx), dst_cta), den, rb);
        }
      } else {
      *reinterpret_cast<float4*>(cluster.map_shared_rank(rcv_o, dst_cta) + (rank * RPC + idx) * SL_RSTR + q4) =
          make_float4(num[0], num[1], num[2], num[3]);
      if (q4 == 0) {
        cluster.map_shared_rank(rcv_m, dst_cta)[rank * RPC + idx] = M;
        cluster.map_shared_rank(rcv_l, dst_cta)[rank * RPC + idx] = den;
      }
      }
    }
  }
  if (GM) {
    // ticket: one acq_rel atom, cumulative over the CTA's reds through the bar.sync (a membar.gl + atomicAdd and a
    // second fence cost +0.4 us at b32); the finalizer thread reads back exactly the 4 dims it pushed (one v4 load;
    // the per-warp row loop was +0.8 us, mostly cold instruction fetch after the judge's L2 flush)
    __shared__ int gm_last;
    __syncthreads();
    if (tid == 0) {
      int old;
      asm volatile("atom.add.acq_rel.gpu.s32 %0, [%1], 1;" : "=r"(old) : "l"(slgm_tick + b) : "memory");
      gm_last = old == C - 1;
    }
    __syncthreads();
    if (!gm_last) return;
    float* ga = slgm_acc + b * 1040;
    const int row = tid >> 4, q4 = (tid & 15) * 4;
    const float4 ov = __ldcg(reinterpret_cast<const float4*>(ga + row * 64 + q4));
    const float den = __ldcg(ga + 1024 + row);
    __syncwarp();
    *reinterpret_cast<float4*>(ga + row * 64 + q4) = make_float4(0.f, 0.f, 0.f, 0.f);
    if (q4 == 0) ga[1024 + row] = 0.f;
    const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&gm_g4);
    const float2 ga0 = __bfloat1622float2(g2[0]), ga1 = __bfloat1622float2(g2[1]);
    const float s0 = __frcp_rn(1.f + __expf(-ga0.x)), s1 = __frcp_rn(1.f + __expf(-ga0.y));
    const float s2 = __frcp_rn(1.f + __expf(-ga1.x)), s3 = __frcp_rn(1.f + __expf(-ga1.y));
    const float id = __frcp_rn(den);   // absolute-frame sums can exceed f32 when squared: normalize first
    const float n0 = ov.x * id, n1 = ov.y * id, n2 = ov.z * id, n3 = ov.w * id;
    float ss = n0 * n0 + n1 * n1 + n2 * n2 + n3 * n3;
    #pragma unroll
    for (int o = 8; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
    __nv_bfloat162 r2[2] = {__floats2bfloat162_rn(n0 * rn * s0, n1 * rn * s1), __floats2bfloat162_rn(n2 * rn * s2, n3 * rn * s3)};
    *reinterpret_cast<uint2*>(out + (int64_t)b * (SL_HQ * 64) + tid * 4) = *reinterpret_cast<const uint2*>(r2);
    if (tid == 0) slgm_tick[b] = 0;
    return;
  }
  float2 sgv = make_float2(0.f, 0.f);   // decode: sigmoid(gate) before the receive wait
  if (L == 1 && SL_DH16) {
    const float2 gf = __bfloat1622float2(pre_gate);
    sgv = make_float2(__frcp_rn(1.f + __expf(-gf.x)), __frcp_rn(1.f + __expf(-gf.y)));
  }
  if (MB) {
    // all C sources' partials of this CTA's rows have landed (nobody touches a peer's memory after its pushes)
    uint32_t ok = 0;
    while (!ok)
      asm volatile("{\n\t.reg .pred p;\n\tmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0;\n\tselp.u32 %0, 1, 0, p;\n\t}"
                   : "=r"(ok) : "r"(sl_s32(&sl_rbar)) : "memory");
  } else {
    cluster.sync();
  }
  SL_T(6);

  // 5. merge: every partial of this CTA's rows was pushed here, so all reads are local and nobody
  //    reads this CTA's shared memory after the barrier (no second cluster barrier)
  for (int i = warp; i < RPC; i += NW) {
    const int r = rank + C * i;
    if (r >= RR) break;
    const int j = HSP ? r / 8 : r / 16, h = HSP ? hc * 8 + r % 8 : r % 16;
    // every lane reads the C maxima itself (broadcast loads): no shuffle rounds before the weights
    float den = 0.f, n0 = 0.f, n1 = 0.f;
    if (L == 1 && SL_DH16) {
      #pragma unroll
      for (int c = 0; c < C; ++c) {
        den += rcv_l[c * RPC + i];
        const float2 ov = *reinterpret_cast<const float2*>(rcv_o + (c * RPC + i) * SL_RSTR + 2 * lane);
        n0 += ov.x; n1 += ov.y;
      }
      const float id = __frcp_rn(den);   // absolute-frame sums can exceed f32 when squared: normalize first
      n0 *= id; n1 *= id; den = 1.f;
    } else {
    float mvs[C], M = -INFINITY;
    #pragma unroll
    for (int c = 0; c < C; ++c) { mvs[c] = rcv_m[c * RPC + i]; M = fmaxf(M, mvs[c]); }
    #pragma unroll
    for (int c = 0; c < C; ++c) {
      const float wc = mvs[c] == -INFINITY ? 0.f : sl_ex2(mvs[c] - M);
      den += rcv_l[c * RPC + i] * wc;
      const float2 ov = *reinterpret_cast<const float2*>(rcv_o + (c * RPC + i) * SL_RSTR + 2 * lane);
      n0 += ov.x * wc;
      n1 += ov.y * wc;
    }
    }
    // RMSNorm of n / den = RMSNorm statistic of n scaled by 1/den^2: the shuffle rounds overlap the reciprocal
    float ss = n0 * n0 + n1 * n1;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    const float inv = __frcp_rn(den);
    const float a0 = n0 * inv, a1 = n1 * inv;
    const float rn = rsqrtf(ss * inv * inv * (1.f / 64.f) + 1e-5f);
    const __nv_bfloat162 gt = (L == 1) ? pre_gate : HSP ? hs_gate : *reinterpret_cast<const __nv_bfloat162*>(
        qkv + (int64_t)(b * L + j) * SL_QKVW + (SL_HQ + 2 * SL_HKV) * 64 + h * 64 + 2 * lane);
    const float2 gf = __bfloat1622float2(gt);
    const float2 sg = (L == 1 && SL_DH16) ? sgv : make_float2(__frcp_rn(1.f + __expf(-gf.x)), __frcp_rn(1.f + __expf(-gf.y)));
    *reinterpret_cast<__nv_bfloat162*>(out + (int64_t)(b * L + j) * (SL_HQ * 64) + h * 64 + 2 * lane) =
        __floats2bfloat162_rn(a0 * rn * sg.x, a1 * rn * sg.y);
  }
  SL_T(7);
  SL_T(8);
}

template <int L, int C, int KMAX, int NW, int HS = 1, bool GMT = false>
static void sl_launch(torch::Tensor qkv, torch::Tensor positions, torch::Tensor cache_loc, torch::Tensor seq_lens,
                      torch::Tensor page_table, torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale,
                      torch::Tensor v_scale, torch::Tensor inv_freq, torch::Tensor out, int page_size, int window,
                      int rope, float scale_log2, long long* dbg) {
  const int rpc = (16 * L + C - 1) / C;
  const int kh = (L == 1) ? 0 : NW / 8;
  const int smem = L * 16 * SL_ROWB + KMAX * 4 + 2 * KMAX * SL_ROWB + C * rpc * (SL_RSTR + 2) * 4 +
                   kh * 16 * L * (SL_PSTR + 2) * 4 + L * 32 * 8;
  static bool configured = false;
  if (!configured) {
    cudaFuncSetAttribute(sl_kernel<L, C, KMAX, NW, HS, GMT>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    if (C > 8) cudaFuncSetAttribute(sl_kernel<L, C, KMAX, NW, HS, GMT>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    configured = true;
  }
  const int batch = seq_lens.size(0);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(batch * C * HS);
  cfg.blockDim = dim3(NW * 32);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[2];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = (GMT && SL_DH16 && L == 1) ? 1 : C;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  attr[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[1].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = (SL_PDLW >= 2 || (SL_PDLW && L == 1 && C == 8 && !GMT)) ? 2 : 1;
  cudaLaunchKernelEx(&cfg, sl_kernel<L, C, KMAX, NW, HS, GMT>,
      reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr()), (const int64_t*)positions.data_ptr<int64_t>(),
      (const int64_t*)cache_loc.data_ptr<int64_t>(), (const int*)seq_lens.data_ptr<int>(),
      (const int*)page_table.data_ptr<int>(), (int)page_table.stride(0), reinterpret_cast<uint8_t*>(k_cache.data_ptr()),
      reinterpret_cast<uint8_t*>(v_cache.data_ptr()), (const float*)k_scale.data_ptr<float>(),
      (const float*)v_scale.data_ptr<float>(), (const float*)inv_freq.data_ptr<float>(),
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), page_size, window, rope, scale_log2, dbg);
}

void sliding(torch::Tensor qkv, torch::Tensor positions, torch::Tensor cache_loc, torch::Tensor seq_lens,
             torch::Tensor page_table, torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale,
             torch::Tensor v_scale, torch::Tensor inv_freq, torch::Tensor out, int64_t q_len, int64_t page_size,
             int64_t window, int64_t rope, double scale_log2, torch::Tensor dbg, int64_t nw, int64_t gm) {
  long long* d = dbg.numel() ? reinterpret_cast<long long*>(dbg.data_ptr<int64_t>()) : nullptr;
  if (q_len == 1 && nw == 8 && seq_lens.size(0) <= 4)  // few requests: 16 CTAs x 128 keys each (b1 6.2 vs 6.6 us)
    sl_launch<1, 16, 128, 8>(qkv, positions, cache_loc, seq_lens, page_table, k_cache, v_cache, k_scale, v_scale,
                             inv_freq, out, (int)page_size, (int)window, (int)rope, (float)scale_log2, d);
  else if (q_len == 1 && nw == 16)
    sl_launch<1, 8, 256, 16>(qkv, positions, cache_loc, seq_lens, page_table, k_cache, v_cache, k_scale, v_scale,
                             inv_freq, out, (int)page_size, (int)window, (int)rope, (float)scale_log2, d);
  else if (q_len == 1 && gm)
    sl_launch<1, 8, 256, 8, 1, true>(qkv, positions, cache_loc, seq_lens, page_table, k_cache, v_cache, k_scale, v_scale,
                         inv_freq, out, (int)page_size, (int)window, (int)rope, (float)scale_log2, d);
  else if (q_len == 1)
    sl_launch<1, 8, 256, 8>(qkv, positions, cache_loc, seq_lens, page_table, k_cache, v_cache, k_scale, v_scale,
                         inv_freq, out, (int)page_size, (int)window, (int)rope, (float)scale_log2, d);
  else if (nw == 2)  // verify, one cluster per (request, KV head)
    sl_launch<8, 16, 192, 16, 2>(qkv, positions, cache_loc, seq_lens, page_table, k_cache, v_cache, k_scale, v_scale,
                         inv_freq, out, (int)page_size, (int)window, (int)rope, (float)scale_log2, d);
  else
    sl_launch<8, 16, 192, 16>(qkv, positions, cache_loc, seq_lens, page_table, k_cache, v_cache, k_scale, v_scale,
                         inv_freq, out, (int)page_size, (int)window, (int)rope, (float)scale_log2, d);
}
"""

_SL_DECL = ("void sliding(torch::Tensor qkv, torch::Tensor positions, torch::Tensor cache_loc, torch::Tensor seq_lens, "
            "torch::Tensor page_table, torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale, "
            "torch::Tensor v_scale, torch::Tensor inv_freq, torch::Tensor out, int64_t q_len, int64_t page_size, "
            "int64_t window, int64_t rope, double scale_log2, torch::Tensor dbg, int64_t nw, int64_t gm);")

_SL_EXT = {}
_SL_PDLW = int(__import__("os").environ.get("SL_PDLW", "0"))  # lib knob read at import (default off; the decode layer sets it)
_SL_NODBG = {}
_SL_INV = {}


def _sl_ext(dh16=True, st=False):
    """dh16: the decode merge's absolute frame (SL_DH16); False builds the max-based merge (score bound too loose).
    st: the lab stamp build (-DSL_STAMP=1, own module name); release builds have no stamp code."""
    key = (dh16, st)
    if key not in _SL_EXT:
        from torch.utils.cpp_extension import load_inline
        pdlw = _SL_PDLW
        _SL_EXT[key] = load_inline(name=("okc_attn_sliding_v34s" if dh16 else "okc_attn_sliding_v34ms") + ({1: "p", 2: "p2"}.get(pdlw, "")) + ("_st" if st else ""),
                                   cpp_sources=_SL_DECL, cuda_sources=("#define SL_STAMP 1\n" if st else "") + (f"#define SL_PDLW {pdlw}\n" if pdlw else "") +
                                   ("" if dh16 else "#define SL_DH16 0\n") + _SL_SRC,
                                   functions=["sliding"], verbose=False,
                                   extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a"])
    return _SL_EXT[key]


def _sl_inv_freq(theta, device):
    key = (theta, str(device))
    if key not in _SL_INV:
        _SL_INV[key] = (1.0 / (theta ** (torch.arange(0, 64, 2, device=device).float() / 64))).contiguous()
    return _SL_INV[key]


def sliding_attention_decode(qkv, positions, cache_loc, seq_lens, page_table, k_cache, v_cache, k_scale, v_scale,
                             q_len, num_q_heads, num_kv_heads, page_size, window, rope_theta, qk_scale_factor,
                             sm_scale, dbg=None, nw=8, gm=None):
    """Same contract as lib/attn_decode.gated_attention_decode; returns None when out of scope.
    dbg: optional int64 [16] tensor; CTA 0 records clock64() at its phase boundaries (lab only)."""
    if not (window and 0 < window <= 2048 and q_len in (1, 8) and num_q_heads == 16 and num_kv_heads == 2
            and k_cache.dtype == torch.float8_e4m3fn and k_cache.is_contiguous() and v_cache.is_contiguous()
            and qkv.is_contiguous() and qkv.shape[-1] == 2304):
        return None
    batch = seq_lens.shape[0]
    dev = qkv.device
    rope = bool(rope_theta)
    inv = _sl_inv_freq(rope_theta, dev) if rope else _sl_inv_freq(10000.0, dev)
    out = torch.empty((batch, q_len, 1024), dtype=torch.bfloat16, device=dev)
    scale_log2 = sm_scale * qk_scale_factor * 1.4426950408889634
    # Decode absolute frame (as lib/attn_fb2.py): q and the cached k are weightless-RMSNorm'ed in this kernel (eps 1e-5:
    # ||x|| <= 8) and E4M3 rounding grows |k| by <= 2^-4, so |score| <= B in log2 units; weights l 2^m stay finite fp32
    # while B + log2(window) + log2(448) < 127. Keep a wide margin; otherwise use the max-based merge.
    dh16 = 8.0 * 8.0 * 1.0625 * abs(scale_log2) < 80.0
    if gm is None:
        gm = sl_decode_gm(batch, q_len, dev)
    gm = bool(gm and dh16 and q_len == 1 and nw == 8 and batch <= 64)
    (_sl_ext(dh16, True) if dbg is not None else _sl_ext(dh16)).sliding(qkv, positions, cache_loc, seq_lens, page_table, k_cache, v_cache, k_scale, v_scale, inv, out,
                      q_len, page_size, window, int(rope), float(scale_log2),
                      dbg if dbg is not None else _sl_nodbg(dev), nw, int(gm))
    return out


_SL_SMS = {}


def sl_decode_gm(batch, q_len, dev):
    """Whether sliding decode at this batch takes the cluster-free GM merge (8 CTAs per request). Measured on our
    H200 (lab/sl32_ab.py, paired raw vs the scored path): GM wins where its grid fills whole waves evenly -- b16
    (128 CTAs, one per SM) 0.96, b28 / b32 (2 CTAs per SM, where 8-CTA clusters need a second wave) 0.90 / 0.91 --
    and loses on partial waves (b12 1.08, b20 1.04, b24 1.03, b40 1.05 vs Triton)."""
    if q_len != 1 or batch < 2:
        return False
    sms = _SL_SMS.get(dev)
    if sms is None:
        sms = _SL_SMS[dev] = torch.cuda.get_device_properties(dev).multi_processor_count
    n = 8 * batch
    return 0.95 * sms <= n <= sms or 1.5 * sms < n <= 2 * sms


def _sl_nodbg(dev):
    if dev not in _SL_NODBG:
        _SL_NODBG[dev] = torch.empty((0,), dtype=torch.int64, device=dev)
    return _SL_NODBG[dev]
# ---- end lib/attn_sliding.py ----
# ---- begin lib/attn_verify.py (bundled from okc/lib) ----
"""Full-layer 8-token verify (batch 9..32): CUDA whole-row kernel, attention-4 lane (Oct 23).

Same core as lib/attn_decode.py's av_verify (4 producer warps cp.async whole 128-byte K/V rows into a 4-stage ring;
two consumer warpgroups, one per KV head; FP8 QK wgmma; exp-phase token between the warpgroups), plus:
  - e4m3 P.V (FA3's FP8 kernel does the same): V transposed per block in smem by ldmatrix.trans + byte permutes,
    keys permuted inside each 32-key chunk so the S accumulator registers are the e4m3 A fragment; P scaled by 2^8;
  - P.V(i-1) runs during softmax(i) (wait_group 1 on QK(i); O rescaled after it drains); setmaxnreg 40 / 232;
  - length-balanced schedule: all requests' 128-key blocks concatenated, CTA c takes [cQ, cQ+Q), Q = total / #SMs,
    one partial per request segment; a grouped combine re-derives each request's slot range from seq_lens.
Same-session raw us vs av_verify: b16 126.4 vs 134.4, b32 231.8 vs 249.0. Lab history: muse_attention_decode/lab/a4_verify.py.
"""
import os as _avf_os

import torch
import triton
import triton.language as tl

_AVF_EPS = 1e-5
# virtual blocks between requests in the balanced schedule (kernel -DAVF_PEN and the combine must agree)
_AVF_PEN = 2


def _avf_wgmma_asm(name, n_out, shape, a_regs, tnsp=True):
    """asm for wgmma with n_out fp32 accumulators; a_regs: A from registers (4 regs) or a descriptor."""
    regs = ", ".join(f"%{i}" for i in range(n_out))
    outs = ", ".join(f'"+f"(d[{i}])' for i in range(n_out))
    n = n_out
    if a_regs:
        return (f'asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{n + 5}, 0;\\n'
                f'wgmma.mma_async.sync.aligned.{shape} {{{regs}}}, {{%{n}, %{n + 1}, %{n + 2}, %{n + 3}}}, %{n + 4}, p, 1, 1{", 1" if tnsp else ""};\\n}}\\n"'
                f' : {outs} : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(db), "r"(1));')
    return (f'asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{n + 2}, 0;\\n'
            f'wgmma.mma_async.sync.aligned.{shape} {{{regs}}}, %{n}, %{n + 1}, p, 1, 1;\\n}}\\n"'
            f' : {outs} : "l"(da), "l"(db), "r"(scale_d));')


_AVF_CUDA = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>
#include <stdint.h>

#define DEV __device__ __forceinline__
#ifndef AVF_PEN
#define AVF_PEN 0
#endif
#ifndef A4_REGS
#define A4_REGS 232
#endif
#define NEG_INF (-__int_as_float(0x7f800000))

DEV uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
DEV void mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count) : "memory");
}
DEV bool mbar_test(uint32_t bar, uint32_t parity) {
  uint32_t ok;
  asm volatile("{\n\t.reg .pred p;\n\tmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n\tselp.u32 %0, 1, 0, p;\n\t}"
               : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
  return ok != 0;
}
DEV void mbar_wait(uint32_t bar, uint32_t parity) { while (!mbar_test(bar, parity)) {} }
DEV void mbar_arrive(uint32_t bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory"); }
DEV void cp16(uint32_t dst, const void* src, uint32_t n) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(n) : "memory");
}
DEV void cp_arrive(uint32_t bar) { asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(bar) : "memory"); }
DEV void cp_wait_all() { asm volatile("cp.async.wait_all;" ::: "memory"); }
DEV void fence_async() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
DEV void named_sync(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
DEV void named_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;" :: "r"(id), "r"(n) : "memory"); }
DEV void gdc_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
DEV void gdc_launch() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
DEV void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DEV void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> DEV void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
DEV void reg_fence(float& x) { asm volatile("" : "+f"(x) :: "memory"); }
DEV void reg_fence(uint32_t& x) { asm volatile("" : "+r"(x) :: "memory"); }

DEV uint64_t gdesc(uint32_t addr, uint32_t lbo, uint32_t sbo) {
  uint64_t d = 0;
  d |= (uint64_t)((addr & 0x3FFFF) >> 4);
  d |= (uint64_t)((lbo >> 4) & 0x3FFF) << 16;
  d |= (uint64_t)((sbo >> 4) & 0x3FFF) << 32;
  d |= (uint64_t)1 << 62;
  return d;
}
DEV void wg_qk(float* d, uint64_t da, uint64_t db, int scale_d) { QK_ASM }
DEV void wg_pv64(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t db) { PV64_ASM }
DEV void wg_pv8_64(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t db) { PV8_64_ASM }
DEV void wg_pv8ss(float* d, uint64_t da, uint64_t db, int scale_d) { PV8SS_ASM }

DEV uint32_t pack_h2(float lo, float hi) { uint32_t r; asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo)); return r; }
DEV float ex2f_v(float x) { float r; asm volatile("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }
DEV float ex2f(float x) { float r; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }
DEV void lds128(uint32_t a, uint32_t& x, uint32_t& y, uint32_t& z, uint32_t& w) {
  asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(x), "=r"(y), "=r"(z), "=r"(w) : "r"(a) : "memory");
}
DEV void sts128(uint32_t a, uint32_t x, uint32_t y, uint32_t z, uint32_t w) {
  asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};" :: "r"(a), "r"(x), "r"(y), "r"(z), "r"(w) : "memory");
}
DEV void cvt4(uint32_t x, uint32_t& a, uint32_t& b) {
  asm("{\n\t.reg .b16 l, h;\n\tmov.b32 {l, h}, %2;\n\tcvt.rn.f16x2.e4m3x2 %0, l;\n\tcvt.rn.f16x2.e4m3x2 %1, h;\n\t}"
      : "=r"(a), "=r"(b) : "r"(x));
}
DEV uint32_t hadd2(uint32_t a, uint32_t b) { uint32_t r; asm("add.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b)); return r; }
DEV float h2sum(uint32_t a) { __half2 h = *reinterpret_cast<__half2*>(&a); float2 f = __half22float2(h); return f.x + f.y; }

constexpr int BN = 128;
constexpr int TILE = BN * 128;
constexpr int NCW = 8;
constexpr int PW = 4;

constexpr int VT = 72 * 128;         // F8: one V^T buffer, [64 dims + 8 rows of 1.0][128 keys] e4m3, K-major

template <int NST, bool F8>
struct Smem {
  static constexpr int STAGES = 0;
  static constexpr int V16 = NST * 2 * TILE;                // f16: 2 heads x 2 x [128 keys][64 fp16]; F8: 2 x 2 x VT
  static constexpr int Q = V16 + (F8 ? 6 * VT : 4 * TILE);   // F8: 2 heads x 3 V^T buffers (QKA needs 3)
  static constexpr int PS = Q + 64 * 128;                   // (SSP P tiles: killed, no space reserved)
  static constexpr int BAR = PS;
  static constexpr int TOTAL = BAR + 2 * NST * 8;
};

DEV void ldsm_x4_t(uint32_t a, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a) : "memory");
}
DEV void sts32(uint32_t a, uint32_t x) { asm volatile("st.shared.b32 [%0], %1;" :: "r"(a), "r"(x) : "memory"); }
DEV uint32_t prmt(uint32_t a, uint32_t b, uint32_t c) { uint32_t r; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c)); return r; }
DEV uint32_t e4m3x4(float x0, float x1, float x2, float x3) {
  uint32_t r;
  asm("{\n\t.reg .b16 lo, hi;\n\tcvt.rn.satfinite.e4m3x2.f32 lo, %2, %1;\n\tcvt.rn.satfinite.e4m3x2.f32 hi, %4, %3;\n\tmov.b32 %0, {lo, hi};\n\t}"
      : "=r"(r) : "f"(x0), "f"(x1), "f"(x2), "f"(x3));
  return r;
}
DEV unsigned long long gtimer() { unsigned long long t; asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t)); return t; }
// Per-CTA (start, end, blocks, SM) stamps. Kept on purpose: with them the kernel runs ~4.5% faster (same-process A/B,
// b16 126.8 vs 132.0 us raw, b32 232.8 vs 243.6) -- a code-generation effect; re-measure before removing.
__device__ unsigned long long avf_cta[1024][4];
DEV uint32_t smid() { uint32_t r; asm volatile("mov.u32 %0, %smid;" : "=r"(r)); return r; }

// Work schedule. Plain: CTA (s, b) takes split s of request b's key range. BAL (length-balanced): the blocks of all
// requests are concatenated and CTA c takes blocks [cQ, cQ+Q) of that list, Q = ceil(total / grid), so it may cover
// the tail of one request and the head of the next: one segment (and one partial, slot c - P_b / Q) per request.
struct Seg { int b, start, end, nblk, slot; };

template <bool WIN, bool BAL>
struct Sched {
  int lane, B, window, c, S;
  int nb, P, lo, hi, Q, g, gend, nreal;   // BAL: this lane's request (lane < B), the CTA's block range
  DEV void init(const int* __restrict__ seq_lens, int lane_, int B_, int window_, int S_) {
    lane = lane_; B = B_; window = window_; S = S_;
    if (BAL) {
      c = blockIdx.x;
      const int sl = lane < B ? seq_lens[lane] : 0;
      hi = sl + 8; lo = WIN ? max(0, sl + 1 - window) : 0;
      nb = lane < B ? (hi - lo + BN - 1) / BN : 0;
      int incl = nb;
#pragma unroll
      for (int d = 1; d < 32; d <<= 1) { const int v = __shfl_up_sync(0xffffffffu, incl, d); if (lane >= d) incl += v; }
      // AVF_PEN virtual blocks between requests: a CTA whose range crosses a request boundary (two segments, two
      // partials, ~1.6 us more at b32) gets that much less real work
      P = incl - nb + lane * AVF_PEN;
      const int total = __shfl_sync(0xffffffffu, incl, 31) + (B - 1) * AVF_PEN;
      Q = (total + gridDim.x - 1) / gridDim.x;
      g = c * Q; gend = min(g + Q, total);
      int ov = lane < B ? max(0, min(gend, P + nb) - max(g, P)) : 0;
#pragma unroll
      for (int d = 16; d > 0; d >>= 1) ov += __shfl_xor_sync(0xffffffffu, ov, d);
      nreal = ov;
    } else {
      g = 0; gend = 1;
    }
  }
  DEV int nall() const { return BAL ? nreal : -1; }
  DEV bool next(const int* __restrict__ seq_lens, Seg& sg) {
    if (g >= gend) return false;
    if (BAL) {
      const unsigned msk = __ballot_sync(0xffffffffu, lane < B && g < P + nb);  // first request ending after g
      if (!msk) { g = gend; return false; }
      const int b = __ffs(msk) - 1;
      const int Pb = __shfl_sync(0xffffffffu, P, b), nbb = __shfl_sync(0xffffffffu, nb, b);
      if (g < Pb) g = Pb;  // skip the virtual gap
      if (g >= gend) return false;
      const int lob = __shfl_sync(0xffffffffu, lo, b), hib = __shfl_sync(0xffffffffu, hi, b);
      const int l0 = g - Pb, l1 = min(gend, Pb + nbb) - Pb;
      sg.b = b; sg.start = lob + l0 * BN; sg.end = min(lob + l1 * BN, hib); sg.nblk = l1 - l0; sg.slot = blockIdx.x - Pb / Q;
      g = Pb + l1;
    } else {
      const int b = blockIdx.y, s = blockIdx.x;
      const int seq = seq_lens[b];
      const int hi_ = seq + 8, lo_ = WIN ? max(0, seq + 1 - window) : 0;
      const int chunk = ((hi_ - lo_ + S - 1) / S + BN - 1) / BN * BN;
      sg.b = b; sg.start = lo_ + s * chunk; sg.end = min(sg.start + chunk, hi_);
      sg.nblk = sg.end > sg.start ? (sg.end - sg.start + BN - 1) / BN : 0; sg.slot = s;
      g = 1;
    }
    return true;
  }
};

template <int NST, bool F8, bool PAGE1>
DEV void produce_seg(uint32_t base, const uint8_t* __restrict__ kc, const uint8_t* __restrict__ vc,
                     const int* __restrict__ ptr, int page, int64_t row_bytes, int pair_off,
                     int start, int end, int nblk, int pw, int lane, int& it, bool& first) {
  constexpr int RW = BN / PW;
  constexpr int NS = RW / 32;
  const uint32_t full = base + Smem<NST, F8>::BAR, empty = full + NST * 8;
  int cur[NS], nxt[NS];
  auto slots = [&](int blk, int* dst) {
    int n0 = start + blk * BN + pw * RW + lane;
#pragma unroll
    for (int k = 0; k < NS; k++) {
      int t = n0 + k * 32;
      int sl = -1;
      if (blk < nblk && t < end) sl = PAGE1 ? __ldg(ptr + t) : __ldg(ptr + t / page) * page + t % page;
      dst[k] = sl;
    }
  };
  slots(0, cur);
  if (first) { gdc_wait(); first = false; }
  const int c = lane & 7;
  for (int i = 0; i < nblk; i++, it++) {
    slots(i + 1, nxt);
    const int st = it % NST;
    mbar_wait(empty + st * 8, ((it / NST) & 1) ^ 1);
    const uint32_t kd = base + Smem<NST, F8>::STAGES + st * 2 * TILE, vd = kd + TILE;
#pragma unroll
    for (int jj = 0; jj < RW / 4; jj++) {
      const int rl = jj * 4 + (lane >> 3);
      const int sl = __shfl_sync(0xffffffffu, cur[(jj * 4) / 32], (jj * 4) % 32 + (lane >> 3));
      const int r = pw * RW + rl;
      const uint32_t off = r * 128 + ((c ^ (r & 7)) << 4);
      const int64_t go = sl >= 0 ? (int64_t)sl * row_bytes + pair_off + c * 16 : 0;
      const uint32_t n = sl >= 0 ? 16u : 0u;
      cp16(kd + off, kc + go, n);
      cp16(vd + off, vc + go, n);
    }
    cp_arrive(full + st * 8);
#pragma unroll
    for (int k = 0; k < NS; k++) cur[k] = nxt[k];
  }
}

// F8: P.V in e4m3 (as FA3's FP8 kernel does), P scaled by 2^8 so it spans e4m3's range (o and l carry the same
// factor; the combine divides it out). V^T is built per block in smem, K-major: warp w transposes keys
// [32w, 32w+32) with ldmatrix.trans (b16 pairs) + 2 byte permutes per word. Keys inside each 32-key chunk are
// permuted so the S accumulator registers ARE the e4m3 A fragment: logical k = 16J + 4q + i holds physical key
// 16J + 8(i>>1) + 2q + (i&1).
template <int NST, bool PAGE1, bool WIN, bool F8, bool BAL, int ABL = 0>
__global__ void __launch_bounds__((NCW + PW) * 32, 1)
a4_kernel(const uint8_t* __restrict__ q, const uint8_t* __restrict__ kc, const uint8_t* __restrict__ vc,
          const int* __restrict__ pt, const int* __restrict__ seq_lens, const float* __restrict__ ks_ptr,
          const float* __restrict__ vs_ptr, float* __restrict__ o_ptr, float* __restrict__ m_ptr,
          float* __restrict__ l_ptr, int pt_stride, int S, float scale_log2, int hkv, int page, int window, int B) {
  using SM = Smem<NST, F8>;
  constexpr bool SSP = F8 && (ABL & 128) != 0;
  constexpr bool OVL = (ABL & 64) != 0 || SSP;
  extern __shared__ uint8_t smem_raw[];
  uint8_t* sm = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~uintptr_t(1023));
  const int pair = blockIdx.z;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const unsigned long long t_start = gtimer();
  Sched<WIN, BAL> sch;
  sch.init(seq_lens, lane, B, window, S);
  const uint32_t base = smem_u32(sm);
  const uint32_t full = base + SM::BAR, empty = full + NST * 8;
  if (threadIdx.x == 0) {
    for (int i = 0; i < NST; i++) { mbar_init(full + i * 8, PW * 32); mbar_init(empty + i * 8, NCW); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();

  if (warp >= NCW) {
#if A4_REGS
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;" ::: "memory");
#endif
    int it = 0;
    bool first = true;
    Seg sg;
    while (sch.next(seq_lens, sg))
      produce_seg<NST, F8, PAGE1>(base, kc, vc, pt + (int64_t)sg.b * pt_stride, page, (int64_t)hkv * 64, pair * 128,
                                  sg.start, sg.end, sg.nblk, warp - NCW, lane, it, first);
    cp_wait_all();
    return;
  }
#if A4_REGS
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(A4_REGS) : "memory");
#endif
  // warpgroup index broadcast from lane 0 (CUTLASS canonical_warp_group_idx): the compiler then proves h uniform and
  // builds the wgmma descriptors in uniform registers (-150 SASS, no per-wgmma R2UR); b16/b32 -4.7%/-5.4% with the
  // pc8 fence drop, bit-identical (attn lane, muse_attention_decode/lab/fv16.py, prof/ab_uni.txt)
  const int h = __shfl_sync(0xffffffffu, warp >> 2, 0), w = __shfl_sync(0xffffffffu, warp & 3, 0), t = threadIdx.x & 127;
  const int hq = hkv * 8;
  constexpr int NP = F8 ? 16 : 32;
  const float pbias = F8 ? 8.f : 0.f;   // F8: P = 2^(s - m + 8) <= 256 (e4m3 max 448)
  const uint32_t qdesc_base = base + SM::Q + 64 * h;
  const int j0 = 2 * w;
  const uint32_t vb_base = base + SM::V16 + h * (F8 ? 3 * VT : 2 * TILE);
  const uint64_t dq0 = gdesc(qdesc_base, 16, 1024), dq1 = gdesc(qdesc_base + 32, 16, 1024);
  const uint64_t dk0 = gdesc(base + SM::STAGES + 64 * h, 16, 1024);
  const uint64_t dvb0 = gdesc(vb_base, 16, 1024);
  const uint64_t dvb1 = gdesc(vb_base + (F8 ? VT : TILE), 16, 1024);
  // SSP: P tile rows 16w + g (+8), 32-bit words at byte 32kk + 4q (+16) of the 128B-swizzled row
  const uint32_t ps_base = base + SM::PS + h * 2 * 8192;
  const uint64_t dpb0 = gdesc(ps_base, 16, 1024), dpb1 = gdesc(ps_base + 8192, 16, 1024);
  const int pr0 = 16 * w + (lane >> 2), pr1 = pr0 + 8;
  const uint32_t pso0 = pr0 * 128 + 4 * (lane & 3), pso1 = pr1 * 128 + 4 * (lane & 3);
  const uint32_t vsrc0 = base + SM::STAGES + TILE + t * 128;
  const uint32_t vdst0 = vb_base + t * 128;
  const int tk = 32 * w + lane;
  const uint32_t lsrc0 = base + SM::STAGES + TILE + tk * 128;
  const int qq = lane & 3, dp = lane >> 2;
  const int r0_ = 2 * dp, r1_ = 2 * dp + 1;
  const uint32_t so00 = r0_ * 128 + (((2 * w) ^ (r0_ & 7)) << 4) + 4 * qq;
  const uint32_t so01 = r0_ * 128 + (((2 * w + 1) ^ (r0_ & 7)) << 4) + 4 * qq;
  const uint32_t so10 = r1_ * 128 + (((2 * w) ^ (r1_ & 7)) << 4) + 4 * qq;
  const uint32_t so11 = r1_ * 128 + (((2 * w + 1) ^ (r1_ & 7)) << 4) + 4 * qq;
  const float vs = vs_ptr[0];
  const float qk_scale = scale_log2 * ks_ptr[0];
  int it = 0, st = 0;
  uint32_t ph = 0;
  bool firstseg = true;
  // the exp-phase token runs over the CTA's whole block sequence (all segments)
  const int nall = BAL ? sch.nall() : -1;
  Seg sg;
  bool have = sch.next(seq_lens, sg);
  const int ntot = BAL ? nall : (have ? sg.nblk : 0);
  if (!(ABL & 32) && h == 1 && ntot > 0) named_arrive(3, 256);
  while (have) {
    const int b = sg.b, start = sg.start, nblk = sg.nblk;
    const int seq = seq_lens[b];
    if (firstseg) { gdc_wait(); firstseg = false; }
    else named_sync(1 + h, 128);  // this warpgroup's last wgmma on the old Q is done (each warp waited)
    {
      const int r = t >> 1, half = t & 1;
      const int j = r >> 3, g = r & 7;
      const uint4* src = reinterpret_cast<const uint4*>(q + ((int64_t)(b * 8 + j) * hq + (pair * 2 + h) * 8 + g) * 64 + half * 32);
      uint4 a = src[0], c2 = src[1];
      uint8_t* qt = sm + SM::Q + r * 128;
      *reinterpret_cast<uint4*>(qt + (((4 * h + 2 * half) ^ (r & 7)) << 4)) = a;
      *reinterpret_cast<uint4*>(qt + (((4 * h + 2 * half + 1) ^ (r & 7)) << 4)) = c2;
      fence_async();
      named_sync(1 + h, 128);
    }
    float o[32];
#pragma unroll
    for (int i = 0; i < 32; i++) o[i] = 0.f;
    float m0 = NEG_INF, m1 = NEG_INF, l0 = 0.f, l1 = 0.f;
    float sc[64];
    uint32_t p[NP] = {};
    uint32_t pn[NP];   // OVL: this block's P while the previous block's P.V still reads p

    for (int i = 0; i < nblk; i++, it++) {
      const int n0 = start + i * BN;
      mbar_wait(full + st * 8, ph);
      fence_async();
#pragma unroll
      for (int r = 0; r < NP; r++) reg_fence(p[r]);
#pragma unroll
      for (int r = 0; r < 32; r++) reg_fence(o[r]);
      wg_fence();
      const uint64_t dk = dk0 + (uint64_t)((st * 2 * TILE) >> 4);
      if (!(ABL & 4)) {
        wg_qk(sc, dq0, dk, 0);
        wg_qk(sc, dq1, dk + 2, 1);
      }
      if (OVL) wg_commit();   // group 1: QK(i); group 2: PV(i-1), which runs on during softmax(i)
      if (i > 0 && !(ABL & 2)) {
        const uint64_t dv = ((it - 1) & 1) ? dvb1 : dvb0;
        if (SSP) {
          const uint64_t dp = ((it - 1) & 1) ? dpb1 : dpb0;
#pragma unroll
          for (int kk = 0; kk < 4; kk++) wg_pv8ss(o, dp + 2 * kk, dv + 2 * kk, 1);
        } else if (F8) {
#pragma unroll
          for (int kk = 0; kk < 4; kk++) wg_pv8_64(o, p[4 * kk], p[4 * kk + 1], p[4 * kk + 2], p[4 * kk + 3], dv + 2 * kk);
        } else {
#pragma unroll
          for (int kk = 0; kk < 8; kk++) wg_pv64(o, p[4 * kk], p[4 * kk + 1], p[4 * kk + 2], p[4 * kk + 3], dv + kk * 128);
        }
      }
      wg_commit();
      if (F8) {
        const uint32_t ls = lsrc0 + st * 2 * TILE;
        const uint32_t vt = vb_base + (it & 1) * VT;
#pragma unroll
        for (int D = 0; D < 4; D++) {
          uint32_t x0, x1, x2, x3;
          ldsm_x4_t(ls + (((4 * h + D) ^ (tk & 7)) << 4), x0, x1, x2, x3);
          const uint32_t ro = vt + D * 16 * 128;
          sts32(ro + so00, prmt(x0, x1, 0x6420));
          sts32(ro + so10, prmt(x0, x1, 0x7531));
          sts32(ro + so01, prmt(x2, x3, 0x6420));
          sts32(ro + so11, prmt(x2, x3, 0x7531));
        }
      } else if (!(ABL & 1)) {
        const uint32_t vs_ = vsrc0 + st * 2 * TILE, vd_ = vdst0 + (it & 1) * TILE;
#pragma unroll
        for (int c = 0; c < 4; c++) {
          uint32_t x0, x1, x2, x3, y0, y1, y2, y3, z0, z1, z2, z3;
          lds128(vs_ + (((4 * h + c) ^ (t & 7)) << 4), x0, x1, x2, x3);
          cvt4(x0, y0, y1); cvt4(x1, y2, y3); cvt4(x2, z0, z1); cvt4(x3, z2, z3);
          sts128(vd_ + (((2 * c) ^ (t & 7)) << 4), y0, y1, y2, y3);
          sts128(vd_ + (((2 * c + 1) ^ (t & 7)) << 4), z0, z1, z2, z3);
        }
      }
      if (OVL) {
        wg_wait<1>();
#pragma unroll
        for (int r = 0; r < 64; r++) reg_fence(sc[r]);
      } else {
        wg_wait<0>();
#pragma unroll
        for (int r = 0; r < 64; r++) reg_fence(sc[r]);
#pragma unroll
        for (int r = 0; r < 32; r++) reg_fence(o[r]);
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(empty + st * 8);
      if (++st == NST) { st = 0; ph ^= 1; }
      fence_async();

      if (n0 + BN > seq + 1 || (WIN && n0 < seq + 8 - window)) {
#pragma unroll
        for (int r = 0; r < 64; r++) {
          const int col = (r >> 2) * 8 + (lane & 3) * 2 + (r & 1);
          const int j = j0 + ((r >> 1) & 1);
          const int tt = n0 + col;
          if (tt > seq + j || (WIN && tt <= seq + j - window)) sc[r] = NEG_INF;
        }
      }
      float a0 = fmaxf(sc[0], sc[1]), a1 = fmaxf(sc[4], sc[5]), a2 = fmaxf(sc[8], sc[9]), a3 = fmaxf(sc[12], sc[13]);
      float b0 = fmaxf(sc[2], sc[3]), b1 = fmaxf(sc[6], sc[7]), b2 = fmaxf(sc[10], sc[11]), b3 = fmaxf(sc[14], sc[15]);
#pragma unroll
      for (int r = 16; r < 64; r += 16) {
        a0 = fmaxf(a0, fmaxf(sc[r], sc[r + 1]));      b0 = fmaxf(b0, fmaxf(sc[r + 2], sc[r + 3]));
        a1 = fmaxf(a1, fmaxf(sc[r + 4], sc[r + 5]));  b1 = fmaxf(b1, fmaxf(sc[r + 6], sc[r + 7]));
        a2 = fmaxf(a2, fmaxf(sc[r + 8], sc[r + 9]));  b2 = fmaxf(b2, fmaxf(sc[r + 10], sc[r + 11]));
        a3 = fmaxf(a3, fmaxf(sc[r + 12], sc[r + 13])); b3 = fmaxf(b3, fmaxf(sc[r + 14], sc[r + 15]));
      }
      float mx0 = fmaxf(fmaxf(a0, a1), fmaxf(a2, a3)), mx1 = fmaxf(fmaxf(b0, b1), fmaxf(b2, b3));
      mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
      mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
      mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
      mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
      if (ABL & 16) { mx0 = 0.f; mx1 = 0.f; }
      const float mn0 = fmaxf(m0, mx0 * qk_scale), mn1 = fmaxf(m1, mx1 * qk_scale);
      const float ms0 = mn0 == NEG_INF ? 0.f : mn0, ms1 = mn1 == NEG_INF ? 0.f : mn1;
      const float al0 = ex2f(m0 - ms0), al1 = ex2f(m1 - ms1);
      m0 = mn0; m1 = mn1;
#pragma unroll
      for (int r = 0; r < 64; r++) sc[r] = fmaf(sc[r], qk_scale, ((r >> 1) & 1) ? pbias - ms1 : pbias - ms0);
      if (!(ABL & 32)) named_sync(3 + h, 256);
      if (!(ABL & 8)) {
#pragma unroll
        for (int r = 0; r < 64; r++) sc[r] = ex2f_v(sc[r]);
      }
      if (!(ABL & 32)) { if (!(h == 1 && it == ntot - 1)) named_arrive(3 + (1 - h), 256); }
      if (F8) {
#pragma unroll
        for (int kk = 0; kk < 4; kk++) {
          const float* x = sc + 16 * kk;
          const uint32_t e0 = e4m3x4(x[0], x[1], x[4], x[5]), e1 = e4m3x4(x[2], x[3], x[6], x[7]);
          const uint32_t e2 = e4m3x4(x[8], x[9], x[12], x[13]), e3 = e4m3x4(x[10], x[11], x[14], x[15]);
          if (SSP) {
            const uint32_t pt_ = ps_base + (it & 1) * 8192;
            sts32(pt_ + pso0 + ((((2 * kk) ^ (pr0 & 7))) << 4), e0);
            sts32(pt_ + pso1 + ((((2 * kk) ^ (pr1 & 7))) << 4), e1);
            sts32(pt_ + pso0 + ((((2 * kk + 1) ^ (pr0 & 7))) << 4), e2);
            sts32(pt_ + pso1 + ((((2 * kk + 1) ^ (pr1 & 7))) << 4), e3);
          } else if (OVL) { pn[4 * kk] = e0; pn[4 * kk + 1] = e1; pn[4 * kk + 2] = e2; pn[4 * kk + 3] = e3; }
          else { p[4 * kk] = e0; p[4 * kk + 1] = e1; p[4 * kk + 2] = e2; p[4 * kk + 3] = e3; }
        }
        float u0 = 0.f, u1 = 0.f, u2 = 0.f, u3 = 0.f;
#pragma unroll
        for (int r = 0; r < 64; r += 4) { u0 += sc[r]; u1 += sc[r + 1]; u2 += sc[r + 2]; u3 += sc[r + 3]; }
        l0 = l0 * al0 + (u0 + u1);
        l1 = l1 * al1 + (u2 + u3);
      } else {
        uint32_t s0a = 0, s0b = 0, s1a = 0, s1b = 0;
#pragma unroll
        for (int kk = 0; kk < 16; kk++) {
          const uint32_t x = pack_h2(sc[4 * kk], sc[4 * kk + 1]);
          const uint32_t y = pack_h2(sc[4 * kk + 2], sc[4 * kk + 3]);
          if (OVL) { pn[2 * kk] = x; pn[2 * kk + 1] = y; } else { p[2 * kk] = x; p[2 * kk + 1] = y; }
          if (kk == 0) { s0a = x; s1a = y; }
          else if (kk == 1) { s0b = x; s1b = y; }
          else if (kk & 1) { s0b = hadd2(s0b, x); s1b = hadd2(s1b, y); }
          else { s0a = hadd2(s0a, x); s1a = hadd2(s1a, y); }
        }
        l0 = l0 * al0 + h2sum(hadd2(s0a, s0b));
        l1 = l1 * al1 + h2sum(hadd2(s1a, s1b));
      }
      if (OVL) {
        wg_wait<0>();   // PV(i-1) done: o and p are free
#pragma unroll
        for (int r = 0; r < 32; r++) reg_fence(o[r]);
        if (!SSP) {
#pragma unroll
          for (int r = 0; r < NP; r++) reg_fence(p[r]);
#pragma unroll
          for (int r = 0; r < NP; r++) p[r] = pn[r];
        } else {
          fence_async();   // this thread's P stores -> async proxy (PV(i) next iteration)
        }
      }
#pragma unroll
      for (int r = 0; r < 32; r++) o[r] *= ((r >> 1) & 1) ? al1 : al0;
      named_sync(1 + h, 128);
    }
    if (nblk > 0) {
#pragma unroll
      for (int r = 0; r < NP; r++) reg_fence(p[r]);
#pragma unroll
      for (int r = 0; r < 32; r++) reg_fence(o[r]);
      wg_fence();
      const uint64_t dv = ((it - 1) & 1) ? dvb1 : dvb0;
      if (SSP) {
        const uint64_t dp = ((it - 1) & 1) ? dpb1 : dpb0;
#pragma unroll
        for (int kk = 0; kk < 4; kk++) wg_pv8ss(o, dp + 2 * kk, dv + 2 * kk, 1);
      } else if (F8) {
#pragma unroll
        for (int kk = 0; kk < 4; kk++) wg_pv8_64(o, p[4 * kk], p[4 * kk + 1], p[4 * kk + 2], p[4 * kk + 3], dv + 2 * kk);
      } else {
#pragma unroll
        for (int kk = 0; kk < 8; kk++) wg_pv64(o, p[4 * kk], p[4 * kk + 1], p[4 * kk + 2], p[4 * kk + 3], dv + kk * 128);
      }
      wg_commit();
      wg_wait<0>();
    }
#pragma unroll
    for (int r = 0; r < 32; r++) reg_fence(o[r]);
    l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
    l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
    const int row0 = 16 * w + (lane >> 2);
    const int64_t part = ((int64_t)(b * hkv + pair * 2 + h) * S + sg.slot) * 64;
#pragma unroll
    for (int r = 0; r < 32; r += 2) {
      const int row = row0 + 8 * ((r >> 1) & 1);
      const int col = (r >> 2) * 8 + (lane & 3) * 2;
      *reinterpret_cast<float2*>(o_ptr + (part + row) * 64 + col) = make_float2(o[r] * vs, o[r + 1] * vs);
    }
    if ((lane & 3) == 0) {
      m_ptr[part + row0] = m0; l_ptr[part + row0] = l0;
      m_ptr[part + row0 + 8] = m1; l_ptr[part + row0 + 8] = l1;
    }
    have = sch.next(seq_lens, sg);
  }
  gdc_launch();
  if (threadIdx.x == 0) {
    const int ci = (blockIdx.y * gridDim.z + pair) * gridDim.x + blockIdx.x;
    if (ci < 1024) { avf_cta[ci][0] = t_start; avf_cta[ci][1] = gtimer(); avf_cta[ci][2] = it; avf_cta[ci][3] = smid(); }
  }
}

template <int NST, bool PAGE1, bool WIN, bool F8, bool BAL, int ABL = 0>
static void a4_launch_t(torch::Tensor q, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq,
                        torch::Tensor ks, torch::Tensor vs, torch::Tensor o, torch::Tensor m, torch::Tensor l,
                        int S, float scale, int hkv, int page, int window, int grid) {
  auto kern = a4_kernel<NST, PAGE1, WIN, F8, BAL, ABL>;
  const int smem = Smem<NST, F8>::TOTAL + 1024;
  static bool attr = false;
  if (!attr) {
    cudaError_t e = cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    TORCH_CHECK(e == cudaSuccess, "a4_verify: smem attribute: ", cudaGetErrorString(e));
    attr = true;
  }
  const int B = seq.size(0);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = BAL ? dim3(grid, 1, hkv / 2) : dim3(S, B, hkv / 2);
  cfg.blockDim = dim3((NCW + PW) * 32);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at;
  cfg.numAttrs = 1;
  cudaError_t le = cudaLaunchKernelEx(&cfg, kern, (const uint8_t*)q.data_ptr(), (const uint8_t*)kc.data_ptr(), (const uint8_t*)vc.data_ptr(),
                     (const int*)pt.data_ptr(), (const int*)seq.data_ptr(), (const float*)ks.data_ptr(),
                     (const float*)vs.data_ptr(), (float*)o.data_ptr(), (float*)m.data_ptr(), (float*)l.data_ptr(),
                     (int)pt.stride(0), S, scale, hkv, page, window, B);
  TORCH_CHECK(le == cudaSuccess, "a4_verify: launch: ", cudaGetErrorString(le));
}

// mode: 0 = f16 P.V (the shipped kernel's math), 1 = e4m3 P.V. grid > 0: length-balanced schedule over `grid`
// CTAs per KV pair, S = partial slots per (request, head); grid 0: S splits per request.
void a4_verify(torch::Tensor q, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq,
               torch::Tensor ks, torch::Tensor vs, torch::Tensor o, torch::Tensor m, torch::Tensor l,
               int64_t S, double scale, int64_t hkv, int64_t page, int64_t window, int64_t mode, int64_t grid) {
  TORCH_CHECK(grid > 0 && seq.size(0) <= 32 && window == 0, "a4_verify: full layers, batch <= 32, balanced schedule only");
#define A4_ARGS q, kc, vc, pt, seq, ks, vs, o, m, l, S, scale, hkv, page, window, grid
#define A4_M(P1, W) a4_launch_t<4, P1, W, true, true, 64>(A4_ARGS);
  if (page == 1) { A4_M(true, false) } else { A4_M(false, false) }
}
"""

_AVF_DECL = ("void a4_verify(torch::Tensor q, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq, "
            "torch::Tensor ks, torch::Tensor vs, torch::Tensor o, torch::Tensor m, torch::Tensor l, int64_t S, double scale, "
            "int64_t hkv, int64_t page, int64_t window, int64_t mode, int64_t grid);")
_AVF_MOD = None


_AVF_FAILED = False


def _avf_module():
    """Compiled once per process (~1 min with nvcc); None if it can't be built (lib's av_verify / Triton serve)."""
    global _AVF_MOD, _AVF_FAILED
    if _AVF_MOD is None and not _AVF_FAILED:
        try:
            from torch.utils.cpp_extension import load_inline
            _avf_os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
            src = (_AVF_CUDA.replace("QK_ASM", _avf_wgmma_asm("qk", 64, "m64n128k32.f32.e4m3.e4m3", False))
                   .replace("PV64_ASM", _avf_wgmma_asm("pv", 32, "m64n64k16.f32.f16.f16", True))
                   .replace("PV8_64_ASM", _avf_wgmma_asm("pv", 32, "m64n64k32.f32.e4m3.e4m3", True, False))
                   .replace("PV8SS_ASM", _avf_wgmma_asm("pv", 32, "m64n64k32.f32.e4m3.e4m3", False)))
            _AVF_MOD = load_inline(f"okc_attn_verify_full_v3u_p{_AVF_PEN}", cpp_sources=_AVF_DECL, cuda_sources=src,
                                  functions=["a4_verify"],
                                  extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-DA4_REGS=232", f"-DAVF_PEN={_AVF_PEN}"],
                                  verbose=False)
        except Exception as e:  # noqa: BLE001
            print(f"attn_verify: CUDA full-verify kernel unavailable ({type(e).__name__}); falling back", flush=True)
            _AVF_FAILED = True
    return _AVF_MOD



# ---- f16-P path with a per-row first-block reference (attn lane, Oct 24; IDEAL.md 'Score bound'). Source
# transforms of _AVF_CUDA (lab history: muse_attention_decode/lab/a5_src.py _a10*).
def _avf_r16_a(src, floor=-54.0):
    """attn_verify's 16-bit P.V path with f16 P and NO per-block max (attn lane, Oct 24). Reference R per row =
    the max of the segment's first block, raised only when a later block overflows: exps use R (fp32), the fp32 row
    sums are always computed, and a quad-voted fix rescales a row whose partial sum passes 2^14 (P could leave f16's
    range) or whose reference is unset (first block). R is floored at `floor` so 2^(s - R) stays finite in fp32
    (|s| <= B from QK-norm; the host only takes this path when B - floor < 127)."""
    reps = (
        ("""      const float mn0 = fmaxf(m0, mx0 * qk_scale), mn1 = fmaxf(m1, mx1 * qk_scale);
      const float ms0 = mn0 == NEG_INF ? 0.f : mn0, ms1 = mn1 == NEG_INF ? 0.f : mn1;
      const float al0 = ex2f(m0 - ms0), al1 = ex2f(m1 - ms1);
      m0 = mn0; m1 = mn1;
""", f"""      (void)mx0; (void)mx1;
      float ms0 = m0 == NEG_INF ? 0.f : fmaxf(m0, {floor}f), ms1 = m1 == NEG_INF ? 0.f : fmaxf(m1, {floor}f);
      float al0 = 1.f, al1 = 1.f;
      bool fixed_ = false;
"""),
        ("""        uint32_t s0a = 0, s0b = 0, s1a = 0, s1b = 0;
#pragma unroll
        for (int kk = 0; kk < 16; kk++) {""", """        float su0 = 0.f, su1 = 0.f;
        {
          float u0 = 0.f, u1 = 0.f, u2 = 0.f, u3 = 0.f;
#pragma unroll
          for (int r = 0; r < 64; r += 4) { u0 += sc[r]; u1 += sc[r + 1]; u2 += sc[r + 2]; u3 += sc[r + 3]; }
          su0 = u0 + u1; su1 = u2 + u3;
        }
        {
          int f0 = (m0 == NEG_INF) || !(su0 <= 16384.f), f1 = (m1 == NEG_INF) || !(su1 <= 16384.f);
          f0 |= __shfl_xor_sync(0xffffffffu, f0, 1); f0 |= __shfl_xor_sync(0xffffffffu, f0, 2);
          f1 |= __shfl_xor_sync(0xffffffffu, f1, 1); f1 |= __shfl_xor_sync(0xffffffffu, f1, 2);
          if (__any_sync(0xffffffffu, f0 || f1)) {   // rare: first block of a segment, or a row's scores jumped
            fixed_ = true;
            float p0 = 0.f, p1 = 0.f;
#pragma unroll
            for (int r = 0; r < 64; r++) { if ((r >> 1) & 1) p1 = fmaxf(p1, sc[r]); else p0 = fmaxf(p0, sc[r]); }
            p0 = fmaxf(p0, __shfl_xor_sync(0xffffffffu, p0, 1)); p0 = fmaxf(p0, __shfl_xor_sync(0xffffffffu, p0, 2));
            p1 = fmaxf(p1, __shfl_xor_sync(0xffffffffu, p1, 1)); p1 = fmaxf(p1, __shfl_xor_sync(0xffffffffu, p1, 2));
            if (f0 && p0 > 0.f) { al0 = 1.f / p0; ms0 += __log2f(p0); }
            if (f1 && p1 > 0.f) { al1 = 1.f / p1; ms1 += __log2f(p1); }
#pragma unroll
            for (int r = 0; r < 64; r++) sc[r] *= ((r >> 1) & 1) ? al1 : al0;
            su0 *= al0; su1 *= al1;
          }
        }
        m0 = ms0; m1 = ms1;
        uint32_t s0a = 0, s0b = 0, s1a = 0, s1b = 0;
#pragma unroll
        for (int kk = 0; kk < 16; kk++) {"""),
        ("""        l0 = l0 * al0 + h2sum(hadd2(s0a, s0b));
        l1 = l1 * al1 + h2sum(hadd2(s1a, s1b));""", """        (void)s0a; (void)s0b; (void)s1a; (void)s1b;
        l0 = l0 * al0 + su0;
        l1 = l1 * al1 + su1;"""),
        ("""      for (int r = 0; r < 32; r++) o[r] *= ((r >> 1) & 1) ? al1 : al0;
      named_sync(1 + h, 128);""", """      if (fixed_) {
#pragma unroll
        for (int r = 0; r < 32; r++) o[r] *= ((r >> 1) & 1) ? al1 : al0;
      }
      named_sync(1 + h, 128);"""),
        ("true, true, 64>(A4_ARGS)", "false, true, 64>(A4_ARGS)"),
    )
    for a, b in reps:
        assert src.count(a) == 1, a[:70]
        src = src.replace(a, b)
    return src


def _avf_r16_b(src):
    """_a10_ref16 with the check AFTER the f16 pack (the common path never waits on the sums / vote); the rare fix
    rescales the fp32 P and re-packs."""
    src = _avf_r16_a(src)
    a = src.index("        float su0 = 0.f, su1 = 0.f;\n")
    b = src.index("        uint32_t s0a = 0, s0b = 0, s1a = 0, s1b = 0;")
    check = src[a:b]
    src = src[:a] + src[b:]
    pack_end = """          else { s0a = hadd2(s0a, x); s1a = hadd2(s1a, y); }
        }
"""
    assert src.count(pack_end) == 1
    repack = """            for (int kk = 0; kk < 16; kk++) {
              const uint32_t x = pack_h2(sc[4 * kk], sc[4 * kk + 1]);
              const uint32_t y = pack_h2(sc[4 * kk + 2], sc[4 * kk + 3]);
              if (OVL) { pn[2 * kk] = x; pn[2 * kk + 1] = y; } else { p[2 * kk] = x; p[2 * kk + 1] = y; }
            }
"""
    check = check.replace("            su0 *= al0; su1 *= al1;\n", "            su0 *= al0; su1 *= al1;\n#pragma unroll\n" + repack)
    src = src.replace(pack_end, pack_end + check)
    return src


def _avf_r16_src(src):
    """_a10b with the row sums from the packed f16 P (HADD2, as the original 16-bit path) instead of 64 fp32 adds:
    a P above f16's range makes that sum inf, which fails the check; the rare fix recomputes fp32 sums."""
    src = _avf_r16_b(src)
    old = """        float su0 = 0.f, su1 = 0.f;
        {
          float u0 = 0.f, u1 = 0.f, u2 = 0.f, u3 = 0.f;
#pragma unroll
          for (int r = 0; r < 64; r += 4) { u0 += sc[r]; u1 += sc[r + 1]; u2 += sc[r + 2]; u3 += sc[r + 3]; }
          su0 = u0 + u1; su1 = u2 + u3;
        }
"""
    assert src.count(old) == 1
    src = src.replace(old, "        float su0 = h2sum(hadd2(s0a, s0b)), su1 = h2sum(hadd2(s1a, s1b));\n")
    old = "            su0 *= al0; su1 *= al1;\n"
    assert src.count(old) == 1
    src = src.replace(old, """            {
              float u0 = 0.f, u1 = 0.f, u2 = 0.f, u3 = 0.f;
#pragma unroll
              for (int r = 0; r < 64; r += 4) { u0 += sc[r]; u1 += sc[r + 1]; u2 += sc[r + 2]; u3 += sc[r + 3]; }
              su0 = u0 + u1; su1 = u2 + u3;
            }
""")
    src = src.replace("        (void)s0a; (void)s0b; (void)s1a; (void)s1b;\n", "")
    return src


# ---- producer-side V convert on 8 producer warps (coordinator, Oct 24; muse_attention_decode/lab/ab_verify.py,
# prof/ab_pconv8.txt). Profile (prof/ncu_fullverify16.txt, stalls_a4_verify16.txt, ablations_verify.txt): the
# consumers are issue-bound (2 warps per scheduler) and spend ~14 us/b16 converting V e4m3 -> f16 while the 4 producer
# warps idle at the empty barrier. 8 producer warps (one head each) convert block i-2 after issuing block i's loads;
# consumers drop to 216 registers to fit the pool. Bit-identical; paired b16 121.7 -> 118.8, b32 222.8 -> 217.0 us.
_AVF_PC8 = True
_AVF_PC8_FN = r"""
  const uint32_t vrd = full + 2 * NST * 8, vfr = vrd + 16;
  const int tq = pw * 32 + lane;
  auto conv = [&](int g) {   // V e4m3 -> f16 of block g (landed) into f16 buffer g & 1, this thread's key and head
    const int s2 = g % NST, x = g & 1;
    mbar_wait(full + s2 * 8, (g / NST) & 1);
    mbar_wait(vfr + x * 8, ((g >> 1) & 1) ^ 1);
    const uint32_t vs_ = base + Smem<NST, F8>::STAGES + s2 * 2 * TILE + TILE + (tq & 127) * 128;
    const int h = tq >> 7;
    const uint32_t vd_ = base + Smem<NST, F8>::V16 + h * 2 * TILE + x * TILE + (tq & 127) * 128;
#pragma unroll
    for (int c = 0; c < 4; c++) {
      uint32_t x0, x1, x2, x3, y0, y1, y2, y3, z0, z1, z2, z3;
      lds128(vs_ + (((4 * h + c) ^ (tq & 7)) << 4), x0, x1, x2, x3);
      cvt4(x0, y0, y1); cvt4(x1, y2, y3); cvt4(x2, z0, z1); cvt4(x3, z2, z3);
      sts128(vd_ + (((2 * c) ^ (tq & 7)) << 4), y0, y1, y2, y3);
      sts128(vd_ + (((2 * c + 1) ^ (tq & 7)) << 4), z0, z1, z2, z3);
    }
    fence_async();
    __syncwarp();
    if (lane == 0) { mbar_arrive(vrd + x * 8); mbar_arrive(empty + s2 * 8); }
  };
"""


def _avf_pc8_src(src):
    """Source transform of the r16 kernel: V conversion moved to 8 producer warps (see above)."""
    reps = (
        ("constexpr int PW = 4;", "constexpr int PW = 8;"),
        ("constexpr int NS = RW / 32;", "constexpr int NS = (RW + 31) / 32;"),
        ("if (blk < nblk && t < end) sl", "if (blk < nblk && t < end && lane + k * 32 < RW) sl"),
        ('"n"(A4_REGS)', '"n"(216)'),
        ("  static constexpr int TOTAL = BAR + 2 * NST * 8;", "  static constexpr int TOTAL = BAR + 2 * NST * 8 + 32;"),
        ("    for (int i = 0; i < NST; i++) { mbar_init(full + i * 8, PW * 32); mbar_init(empty + i * 8, NCW); }",
         "    for (int i = 0; i < NST; i++) { mbar_init(full + i * 8, PW * 32); mbar_init(empty + i * 8, NCW + PW); }\n"
         "    for (int i = 0; i < 2; i++) { mbar_init(full + 2 * NST * 8 + i * 8, PW); mbar_init(full + 2 * NST * 8 + 16 + i * 8, NCW); }"),
        ("  const uint32_t full = base + Smem<NST, F8>::BAR, empty = full + NST * 8;\n",
         "  const uint32_t full = base + Smem<NST, F8>::BAR, empty = full + NST * 8;\n" + _AVF_PC8_FN),
        ("    cp_arrive(full + st * 8);\n", "    cp_arrive(full + st * 8);\n    if (i >= 2) conv(it - 2);\n"),
        ("    for (int k = 0; k < NS; k++) cur[k] = nxt[k];\n  }\n}",
         "    for (int k = 0; k < NS; k++) cur[k] = nxt[k];\n  }\n  for (int j = max(0, nblk - 2); j < nblk; j++) conv(it - nblk + j);\n}"),
        ("  const uint32_t full = base + SM::BAR, empty = full + NST * 8;\n",
         "  const uint32_t full = base + SM::BAR, empty = full + NST * 8;\n  const uint32_t vrd = full + 2 * NST * 8, vfr = vrd + 16;\n"),
        ("      } else if (!(ABL & 1)) {", "      } else if (false) {"),
        ("      if (i > 0 && !(ABL & 2)) {\n        const uint64_t dv = ((it - 1) & 1) ? dvb1 : dvb0;",
         "      if (i > 0 && !(ABL & 2)) {\n        mbar_wait(vrd + ((it - 1) & 1) * 8, ((it - 1) >> 1) & 1);\n"
         "        const uint64_t dv = ((it - 1) & 1) ? dvb1 : dvb0;"),
        ("        wg_wait<0>();   // PV(i-1) done: o and p are free\n",
         "        wg_wait<0>();   // PV(i-1) done: o and p are free\n"
         "        if (i > 0) { __syncwarp(); if (lane == 0) mbar_arrive(vfr + ((it - 1) & 1) * 8); }\n"),
        ("      wg_fence();\n      const uint64_t dv = ((it - 1) & 1) ? dvb1 : dvb0;",
         "      mbar_wait(vrd + ((it - 1) & 1) * 8, ((it - 1) >> 1) & 1);\n"
         "      wg_fence();\n      const uint64_t dv = ((it - 1) & 1) ? dvb1 : dvb0;"),
        ("      wg_commit();\n      wg_wait<0>();\n    }\n",
         "      wg_commit();\n      wg_wait<0>();\n      __syncwarp();\n      if (lane == 0) mbar_arrive(vfr + ((it - 1) & 1) * 8);\n    }\n"),
        # the consumers write no shared memory inside the loop any more: the end-of-block proxy fence is dead
        ("      if (++st == NST) { st = 0; ph ^= 1; }\n      fence_async();\n", "      if (++st == NST) { st = 0; ph ^= 1; }\n"),
    )
    for a, b in reps:
        assert src.count(a) == 1, (src.count(a), a[:70])
        src = src.replace(a, b)
    return src


def _avf_c21_src(src):
    """Consumer-instruction cuts of the pc8 kernel (attn lane, Oct 24 night; muse_attention_decode/lab/fv16.py variants
    vote1, bshfl, dkc, noeb, mh, toka, unr2; bit-identical): common-path SASS per consumer warp per block 354 -> 312.
    - overflow vote on per-thread flags; the quad OR moves into the rare branch (any(OR) == any);
    - smem base broadcast from lane 0, so ptxas stops rematerializing it (2 S2UR + align) every block;
    - loop-carried K-stage / V-buffer wgmma descriptors;
    - no per-block warpgroup bar.sync (no cross-warp smem state in the loop; wgmma's arrive aligns the warps);
    - exp offsets c = -max(m, -54) loop-carried (they change only in the rare path), first block tested as i == 0;
    - the exp token's bar.arrive takes a data dependency on the row sums, so ptxas cannot hoist it above the MUFUs
      (without it the offset change let ptxas release the token before the exps: +4%)."""
    reps = (
        ("          f0 |= __shfl_xor_sync(0xffffffffu, f0, 1); f0 |= __shfl_xor_sync(0xffffffffu, f0, 2);\n"
         "          f1 |= __shfl_xor_sync(0xffffffffu, f1, 1); f1 |= __shfl_xor_sync(0xffffffffu, f1, 2);\n"
         "          if (__any_sync(0xffffffffu, f0 || f1)) {   // rare: first block of a segment, or a row's scores jumped\n",
         "          if (__any_sync(0xffffffffu, f0 || f1)) {   // rare: first block of a segment, or a row's scores jumped\n"
         "            f0 |= __shfl_xor_sync(0xffffffffu, f0, 1); f0 |= __shfl_xor_sync(0xffffffffu, f0, 2);\n"
         "            f1 |= __shfl_xor_sync(0xffffffffu, f1, 1); f1 |= __shfl_xor_sync(0xffffffffu, f1, 2);\n"),
        ("  const uint32_t base = smem_u32(sm);\n", "  const uint32_t base = __shfl_sync(0xffffffffu, smem_u32(sm), 0);\n"),
        ("  int it = 0, st = 0;\n", "  int it = 0, st = 0;\n  uint64_t dkc = dk0, dvp = dvb1;   // dvp: V buffer of block it-1\n"),
        ("      const uint64_t dk = dk0 + (uint64_t)((st * 2 * TILE) >> 4);\n", "      const uint64_t dk = dkc;\n"),
        ("      if (++st == NST) { st = 0; ph ^= 1; }\n",
         "      if (++st == NST) { st = 0; ph ^= 1; dkc = dk0; } else dkc += (uint64_t)((2 * TILE) >> 4);\n"),
        ("      if (i > 0 && !(ABL & 2)) {\n        mbar_wait(vrd + ((it - 1) & 1) * 8, ((it - 1) >> 1) & 1);\n"
         "        const uint64_t dv = ((it - 1) & 1) ? dvb1 : dvb0;",
         "      if (i > 0 && !(ABL & 2)) {\n        mbar_wait(vrd + ((it - 1) & 1) * 8, ((it - 1) >> 1) & 1);\n"
         "        const uint64_t dv = dvp;"),
        ("      named_sync(1 + h, 128);\n    }\n    if (nblk > 0) {", "      dvp = (it & 1) ? dvb1 : dvb0;\n    }\n    if (nblk > 0) {"),
        ("    float m0 = NEG_INF, m1 = NEG_INF, l0 = 0.f, l1 = 0.f;\n",
         "    float m0 = NEG_INF, m1 = NEG_INF, l0 = 0.f, l1 = 0.f;\n    float c0 = 0.f, c1 = 0.f;   // -(max(m, -54)), 0 before the first block\n"),
        ("      float ms0 = m0 == NEG_INF ? 0.f : fmaxf(m0, -54.0f), ms1 = m1 == NEG_INF ? 0.f : fmaxf(m1, -54.0f);\n",
         "      float ms0 = -c0, ms1 = -c1;\n"),
        ("((r >> 1) & 1) ? pbias - ms1 : pbias - ms0);", "((r >> 1) & 1) ? (F8 ? pbias - ms1 : c1) : (F8 ? pbias - ms0 : c0));"),
        ("          int f0 = (m0 == NEG_INF) || !(su0 <= 16384.f), f1 = (m1 == NEG_INF) || !(su1 <= 16384.f);\n",
         "          int f0 = (i == 0) || !(su0 <= 16384.f), f1 = (i == 0) || !(su1 <= 16384.f);\n"),
        ("            if (f0 && p0 > 0.f) { al0 = 1.f / p0; ms0 += __log2f(p0); }\n",
         "            if (f0 && p0 > 0.f) { al0 = 1.f / p0; ms0 += __log2f(p0); c0 = -fmaxf(ms0, -54.0f); }\n"),
        ("            if (f1 && p1 > 0.f) { al1 = 1.f / p1; ms1 += __log2f(p1); }\n",
         "            if (f1 && p1 > 0.f) { al1 = 1.f / p1; ms1 += __log2f(p1); c1 = -fmaxf(ms1, -54.0f); }\n"),
        ("      if (!(ABL & 32)) { if (!(h == 1 && it == ntot - 1)) named_arrive(3 + (1 - h), 256); }\n",
         "      if (F8 && !(ABL & 32)) { if (!(h == 1 && it == ntot - 1)) named_arrive(3 + (1 - h), 256); }\n"),
        ("        float su0 = h2sum(hadd2(s0a, s0b)), su1 = h2sum(hadd2(s1a, s1b));\n",
         "        float su0 = h2sum(hadd2(s0a, s0b)), su1 = h2sum(hadd2(s1a, s1b));\n"
         "        if (!(ABL & 32)) { if (!(h == 1 && it == ntot - 1) && __float_as_uint(su0) != 0xFFFFFFFFu) named_arrive(3 + (1 - h), 256); }\n"),
        # block loop unrolled by 2: b16/b32 -0.8% paired (fv16.py c21u2, prof/ab_unr2.txt)
        ("    for (int i = 0; i < nblk; i++, it++) {\n", "#pragma unroll 2\n    for (int i = 0; i < nblk; i++, it++) {\n"),
    )
    for a, b in reps:
        assert src.count(a) == 1, (src.count(a), a[:70])
        src = src.replace(a, b)
    return src


_AVF_R16_MOD = None
_AVF_R16_FAILED = False
_AVF_R16 = True        # lab switch; the path is also gated on the score bound below


def _avf_r16_module():
    global _AVF_R16_MOD, _AVF_R16_FAILED
    if _AVF_R16_MOD is None and not _AVF_R16_FAILED:
        try:
            from torch.utils.cpp_extension import load_inline
            _avf_os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
            src = (_AVF_CUDA.replace("QK_ASM", _avf_wgmma_asm("qk", 64, "m64n128k32.f32.e4m3.e4m3", False))
                   .replace("PV64_ASM", _avf_wgmma_asm("pv", 32, "m64n64k16.f32.f16.f16", True))
                   .replace("PV8_64_ASM", _avf_wgmma_asm("pv", 32, "m64n64k32.f32.e4m3.e4m3", True, False))
                   .replace("PV8SS_ASM", _avf_wgmma_asm("pv", 32, "m64n64k32.f32.e4m3.e4m3", False)))
            r16 = _avf_r16_src(src)
            _AVF_R16_MOD = load_inline(f"okc_attn_verify_r16_v{5 if _AVF_PC8 else 1}u_p{_AVF_PEN}", cpp_sources=_AVF_DECL,
                                       cuda_sources=_avf_c21_src(_avf_pc8_src(r16)) if _AVF_PC8 else r16, functions=["a4_verify"],
                                       extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a",
                                                          "-DA4_REGS=232", f"-DAVF_PEN={_AVF_PEN}"],
                                       verbose=False)
        except Exception as e:  # noqa: BLE001
            print(f"attn_verify: r16 kernel unavailable ({type(e).__name__}); using the e4m3 path", flush=True)
            _AVF_R16_FAILED = True
    return _AVF_R16_MOD


def _avf_r16_ok(scale_log2):
    """The f16-P path's exps 2^(s - R) stay finite in fp32 when B - R_floor < 127, B = max |score| in log2 units:
    ||q8|| <= 8 (1 + 2^-4) (RMS-normalized, e4m3-rounded), ||k|| <= 8 (1 + 2^-4) (same for the cache rows), so
    B = 64 * 1.0625^2 * scale_log2 (IDEAL.md 'Score bound'). R_floor = -54."""
    return _AVF_R16 and 64.0 * 1.0625 ** 2 * abs(scale_log2) + 54.0 < 126.0


@triton.jit
def _avf_combine(o_ptr, m_ptr, l_ptr, qkv_ptr, seq_ptr, out_ptr, B, GRID, SMAX, WINDOW,
                      L: tl.constexpr, G: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr, BP: tl.constexpr,
                      BS: tl.constexpr, EPS: tl.constexpr, PDL: tl.constexpr = False, PEN: tl.constexpr = 0):
    """_a4_combine_bal per (token, KV head): all G query heads of the KV head at once (G-row-wide loads)."""
    D: tl.constexpr = 64
    W: tl.constexpr = (2 * HQ + 2 * HKV) * D
    t = tl.program_id(0)
    h = tl.program_id(1)
    b = t // L
    j = t % L
    g = tl.arange(0, G)
    d = tl.arange(0, D)
    hd = h * G + g
    gate_off = t.to(tl.int64) * W + (HQ + 2 * HKV) * D
    if PDL:
        gate_early = tl.load(qkv_ptr + gate_off + (hd * D)[:, None] + d[None, :])
        tl.extra.cuda.gdc_wait()
    rb = tl.arange(0, BP)
    sl = tl.load(seq_ptr + rb, mask=rb < B, other=0)
    hi = sl + 8
    lo = tl.where(WINDOW > 0, tl.maximum(sl + 1 - WINDOW, 0), 0)
    nb = tl.where(rb < B, (hi - lo + 127) // 128, 0)
    total = tl.sum(nb, 0) + (B - 1) * PEN
    Q = (total + GRID - 1) // GRID
    pb = tl.sum(tl.where(rb < b, nb, 0), 0) + b * PEN
    nbb = tl.sum(tl.where(rb == b, nb, 0), 0)
    S = (pb + nbb - 1) // Q - pb // Q + 1
    base = (b * HKV + h) * SMAX
    r = j * G + g
    mx = tl.full((G,), float("-inf"), tl.float32)
    for s0 in range(0, S, BS):
        si = s0 + tl.arange(0, BS)
        mm = tl.load(m_ptr + ((base + si).to(tl.int64) * 64)[:, None] + r[None, :], mask=(si < S)[:, None],
                     other=float("-inf"))
        mx = tl.maximum(mx, tl.max(mm, 0))
    num = tl.zeros((G, D), tl.float32)
    den = tl.zeros((G,), tl.float32)
    for s0 in range(0, S, BS):
        si = s0 + tl.arange(0, BS)
        ok = (si < S)[:, None]
        idx = ((base + si).to(tl.int64) * 64)[:, None] + r[None, :]
        mm = tl.load(m_ptr + idx, mask=ok, other=float("-inf"))
        ll = tl.load(l_ptr + idx, mask=ok, other=0.0)
        w = tl.where(mm == float("-inf"), 0.0, tl.exp2(mm - mx[None, :]))
        oo = tl.load(o_ptr + idx[:, :, None] * D + d[None, None, :], mask=ok[:, :, None], other=0.0)
        num += tl.sum(oo * w[:, :, None], 0)
        den += tl.sum(ll * w, 0)
    a = num / den[:, None]
    a = a * tl.rsqrt(tl.sum(a * a, 1) / D + EPS)[:, None]
    if PDL:
        gate = gate_early.to(tl.float32)
    else:
        gate = tl.load(qkv_ptr + gate_off + (hd * D)[:, None] + d[None, :]).to(tl.float32)
    a = a / (1.0 + tl.exp(-gate))
    tl.store(out_ptr + t.to(tl.int64) * (HQ * D) + (hd * D)[:, None] + d[None, :], a.to(tl.bfloat16))


def attn_verify_full(qkv, q8, seq_lens, page_table, k_cache, v_cache, k_scale, v_scale, num_q_heads, num_kv_heads,
                     page_size, scale_log2):
    """Full-layer 8-token verify from the prologue's E4M3 queries q8 [B*8, Hq, 64]. Returns bf16 [B, 8, Hq*64] or
    None when out of scope (batch outside 9..32, not 8 q heads per KV head in pairs, not sm_90, no nvcc)."""
    batch, hq, hkv = seq_lens.shape[0], num_q_heads, num_kv_heads
    dev = qkv.device
    if not (9 <= batch <= 32 and hq == 8 * hkv and hkv % 2 == 0 and torch.cuda.get_device_capability(dev) == (9, 0)):
        return None
    mod = _avf_r16_module() if _avf_r16_ok(scale_log2) else None
    if mod is None:
        mod = _avf_module()
    if mod is None:
        return None
    grid = torch.cuda.get_device_properties(dev).multi_processor_count
    S = grid + 1   # partial slots per (request, head): a request spans at most grid + 1 CTA ranges
    n = batch * hkv * S * 64
    o = torch.empty((n, 64), dtype=torch.float32, device=dev)
    m = torch.empty((n,), dtype=torch.float32, device=dev)
    l = torch.empty_like(m)
    mod.a4_verify(q8, k_cache, v_cache, page_table, seq_lens, k_scale, v_scale, o, m, l, S, scale_log2, hkv,
                  page_size, 0, 75, grid)
    out = torch.empty((batch, 8, hq * 64), dtype=torch.bfloat16, device=dev)
    _avf_combine[(batch * 8, hkv)](o, m, l, qkv, seq_lens, out, batch, grid, S, 0, L=8, G=hq // hkv, HQ=hq,
                                        HKV=hkv, BP=32, BS=16, EPS=_AVF_EPS, PDL=True, PEN=_AVF_PEN, num_warps=4,
                                        launch_pdl=True)
    return out
# ---- end lib/attn_verify.py ----
# ---- begin lib/attn_slv.py (bundled from okc/lib) ----
"""One-kernel sliding-window 8-token verify (attn lane, Oct 24): lab/slv7.py promoted.

Used by: muse_attention_decode and muse_decode_layer via lib/attn_decode.py (sliding layers, q_len 8, batch <= 32;
nb=2 above 16).
Scope: 16 query heads, 2 KV heads, head_dim 64, q_len 8, window 2048, FP8 E4M3 paged cache (any page size), sm_90.
Anything else returns None (the caller falls back).

Grid = batch x 2 KV heads x 16 key slices of 129 keys; 128 threads (one warpgroup) per CTA; one 16-CTA cluster per
(request, KV head); ~40 KB smem, 96 registers, 5 CTAs / SM.
  1. seq_lens first; page-table slots of the CTA's 129 keys; meanwhile each CTA prepares 4 of the 64 query rows
     (QK-norm, interleaved RoPE, E4M3) and stores them into every peer's Q tile (DSMEM); then every 64-byte K / V
     half row in flight (cp.async, zero fill outside the window); the tail CTA writes the 8 new K / V rows to the
     cache and into its own tiles;
  2. S = Q K^T: m64n144k32 E4M3 wgmma with an f16 accumulator; P = 2^(s c - m) by ex2.f16x2 in place (= the P.V A
     fragments); V e4m3 -> f16 in smem; O += P V (m64n64k16, fp32);
  3. merge with no combine kernel: QK-norm bounds every score (|s c| <= ~67 for rmsnorm'ed q and cached k), so the
     weights l * 2^m are finite fp32 and the 16 partials need no rescale; rows of f16 o / l + the f32 weight are staged
     per owner and each warp pushes its own owners' rows with one bulk DSMEM copy per owner; the owner (4 rows) sums
     w (o / l), divides by sum w, RMSNorm(head) x sigmoid(gate), bf16 store.
Measured (judge-style paired raw us, vs v18's prologue + Triton verify + combine): b1 12.2 vs 12.7, b4 13.5 vs 16.3,
b8 14.9 vs 21.3, b16 17.5-17.7 vs 20.0-20.2; b32 loses (28.5 vs 24.8: 1024 CTAs = 2 waves; NB=2 25.2), so not dispatched.
Lab history and profiles: muse_attention_decode/lab/slv*.py, lab/prof/slv*.txt, BEAM.md family A9.
"""
import torch


def _slv_wgmma_asm_h(n_out, shape):
    regs = ", ".join(f"%{i}" for i in range(n_out))
    outs = ", ".join(f'"+r"(d[{i}])' for i in range(n_out))
    n = n_out
    return (f'asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{n + 2}, 0;\\n'
            f'wgmma.mma_async.sync.aligned.{shape} {{{regs}}}, %{n}, %{n + 1}, p, 1, 1;\\n}}\\n"'
            f' : {outs} : "l"(da), "l"(db), "r"(scale_d));')


def _slv_wgmma_asm_rs(n_out, shape):
    regs = ", ".join(f"%{i}" for i in range(n_out))
    outs = ", ".join(f'"+f"(d[{i}])' for i in range(n_out))
    n = n_out
    return (f'asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{n + 5}, 0;\\n'
            f'wgmma.mma_async.sync.aligned.{shape} {{{regs}}}, {{%{n}, %{n + 1}, %{n + 2}, %{n + 3}}}, %{n + 4}, p, 1, 1, 1;\\n}}\\n"'
            f' : {outs} : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(db), "r"(1));')


_SLV_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <stdint.h>
#include <cooperative_groups.h>
namespace cg = cooperative_groups;

#define DEV __device__ __forceinline__
#define QKVW 2304
#define NEG_INF (-__int_as_float(0x7f800000))
#define BK 129
#define TR 144
#ifndef SLV_QA
#define SLV_QA 0
#endif

DEV uint32_t s32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
DEV void cp16(uint32_t dst, const void* src, uint32_t n) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(n) : "memory");
}
DEV uint32_t mapa(uint32_t a, int r) {
  uint32_t o; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(o) : "r"(a), "r"(r)); return o;
}
DEV void sts128(uint32_t a, uint4 v) { asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};" :: "r"(a), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory"); }
DEV uint4 lds128(uint32_t a) { uint4 v; asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a) : "memory"); return v; }
DEV void sts64(uint32_t a, uint32_t x, uint32_t y) { asm volatile("st.shared.v2.b32 [%0], {%1, %2};" :: "r"(a), "r"(x), "r"(y) : "memory"); }
DEV void sts64f(uint32_t a, float x, float y) { asm volatile("st.shared.v2.f32 [%0], {%1, %2};" :: "r"(a), "f"(x), "f"(y) : "memory"); }
DEV void stsf(uint32_t a, float x) { asm volatile("st.shared.f32 [%0], %1;" :: "r"(a), "f"(x) : "memory"); }
DEV float2 lds64f(uint32_t a) { float2 v; asm volatile("ld.shared.v2.f32 {%0, %1}, [%2];" : "=f"(v.x), "=f"(v.y) : "r"(a) : "memory"); return v; }
DEV float ldsf(uint32_t a) { float v; asm volatile("ld.shared.f32 %0, [%1];" : "=f"(v) : "r"(a) : "memory"); return v; }
DEV void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> DEV void cp_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }
DEV void fence_async() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
DEV void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DEV void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> DEV void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
DEV void rf(float& x) { asm volatile("" : "+f"(x) :: "memory"); }
DEV void rf(uint32_t& x) { asm volatile("" : "+r"(x) :: "memory"); }
// smem matrix descriptors: SW128 (rows of 128 B, 8-row atoms of 1 KB) and SW64 (rows of 64 B, 8-row atoms of 512 B)
DEV uint64_t desc128(uint32_t addr) {
  return (uint64_t)((addr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
DEV uint64_t desc64(uint32_t addr) {
  return (uint64_t)((addr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
}
DEV void qk144h(uint32_t* d, uint64_t da, uint64_t db, int scale_d) { QK144H_ASM }
DEV void pv64(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t db) { PV_ASM }
DEV unsigned long long gtime() { unsigned long long t; asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t)); return t; }
#if SLV_OST   // attnx J: lab stamps compiled out of the nb-2 module (b32 win; b1 / b16 lose)
#define TS(k) do { } while (0)
#else
#define TS(k) do { if (dbg && threadIdx.x == 0) dbg[blockIdx.x * 16 + (k)] = gtime(); } while (0)
#endif
DEV float ex2f(float x) { float r; asm volatile("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }
DEV uint32_t hmax2(uint32_t a, uint32_t b) { uint32_t r; asm("max.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b)); return r; }
DEV uint32_t hadd2(uint32_t a, uint32_t b) { uint32_t r; asm("add.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b)); return r; }
DEV uint32_t hfma2(uint32_t a, uint32_t b, uint32_t c) { uint32_t r; asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c)); return r; }
DEV uint32_t ex2h2(uint32_t x) { uint32_t r; asm("ex2.approx.f16x2 %0, %1;" : "=r"(r) : "r"(x)); return r; }
DEV float h2max(uint32_t x) { __half2 h = *reinterpret_cast<__half2*>(&x); return fmaxf(__low2float(h), __high2float(h)); }
DEV float h2sum(uint32_t x) { __half2 h = *reinterpret_cast<__half2*>(&x); return __low2float(h) + __high2float(h); }
DEV uint32_t hh(float v) { __half2 h = __float2half2_rn(v); return *reinterpret_cast<uint32_t*>(&h); }
#if SLV_ICVT
// exact e4m3 -> f16 on the integer pipe: value * 2^-8 (folded into the V scale); subnormals exact
DEV void cvt4(uint32_t x, uint32_t& a, uint32_t& b) {
  const uint32_t ra = __byte_perm(x, 0, 0x1404), rb = __byte_perm(x, 0, 0x3424);
  a = ((ra >> 1) & 0x3F803F80u) | (ra & 0x80008000u);
  b = ((rb >> 1) & 0x3F803F80u) | (rb & 0x80008000u);
}
#define VCVT_SCALE 256.f
#else
DEV void cvt4(uint32_t x, uint32_t& a, uint32_t& b) {
  if (SLV_ABL & 2) { a = x; b = x ^ 0x1234u; return; }
  asm("{\n\t.reg .b16 l, h;\n\tmov.b32 {l, h}, %2;\n\tcvt.rn.f16x2.e4m3x2 %0, l;\n\tcvt.rn.f16x2.e4m3x2 %1, h;\n\t}"
      : "=r"(a), "=r"(b) : "r"(x));
}
#define VCVT_SCALE 1.f
#endif
DEV uint32_t f4_fp8(float a, float b, float c, float d) {
  uint32_t lo = __nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
  uint32_t hi = __nv_cvt_float2_to_fp8x2(make_float2(c, d), __NV_SATFINITE, __NV_E4M3);
  return (lo & 0xFFFFu) | (hi << 16);
}

// online-softmax step over 36 f16x2 score registers (even j: row lo, odd j: row hi); P in place
template <bool RESC = true>
DEV void softmax_h(uint32_t* s16, float* o, float& m0, float& m1, float& l0, float& l1, float qk_scale, float* alo = nullptr) {
  uint32_t a0 = s16[0], a1 = s16[1];
#pragma unroll
  for (int j = 2; j < 36; j += 2) { a0 = hmax2(a0, s16[j]); a1 = hmax2(a1, s16[j + 1]); }
  float mx0 = h2max(a0), mx1 = h2max(a1);
  mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
  mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
  mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
  mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
  const float mn0 = fmaxf(m0, __half2float(__float2half_rn(mx0 * qk_scale)));
  const float mn1 = fmaxf(m1, __half2float(__float2half_rn(mx1 * qk_scale)));
  const float ms0 = mn0 == NEG_INF ? 0.f : mn0, ms1 = mn1 == NEG_INF ? 0.f : mn1;
  const float al0 = ex2f(m0 - ms0), al1 = ex2f(m1 - ms1);
  m0 = mn0; m1 = mn1;
  const uint32_t sc2 = hh(qk_scale), n0 = hh(-ms0), n1 = hh(-ms1);
#pragma unroll
  for (int j = 0; j < 36; j++) s16[j] = (SLV_ABL & 1) ? hfma2(s16[j], sc2, (j & 1) ? n1 : n0) : ex2h2(hfma2(s16[j], sc2, (j & 1) ? n1 : n0));
  uint32_t u0 = s16[0], u1 = s16[1], v0 = s16[2], v1 = s16[3];
#pragma unroll
  for (int j = 4; j < 36; j += 4) { u0 = hadd2(u0, s16[j]); u1 = hadd2(u1, s16[j + 1]); v0 = hadd2(v0, s16[j + 2]); v1 = hadd2(v1, s16[j + 3]); }
  l0 = l0 * al0 + h2sum(u0) + h2sum(v0);
  l1 = l1 * al1 + h2sum(u1) + h2sum(v1);
  if constexpr (RESC) {
#pragma unroll
    for (int r = 0; r < 32; r++) o[r] *= ((r >> 1) & 1) ? al1 : al0;
  } else { alo[0] = al0; alo[1] = al1; }
}

template <int NB>
struct Smem {
  static constexpr bool IP = NB == 2;           // in place: block b = [K b | V8 b], its VH over both
  static constexpr int KT = TR * 64;            // 9 KB: [144 keys][64 B] e4m3, SW64
  static constexpr int Q = 0;                   // [64 rows][64 B] e4m3, SW64 (4 KB)
  static constexpr int K = 4096;                // NB x KT (IP: stride 2 KT)
  static constexpr int KS = IP ? 2 * KT : KT;   // K stride between blocks
  static constexpr int V8 = IP ? K + KT : K + NB * KT;   // e4m3 V (SW64 chunk order), same stride
  static constexpr int VH = IP ? K + KT : ((V8 + NB * KT + 1023) / 1024) * 1024;   // f16 V, SW128 (non-IP)
  static constexpr int BAR = IP ? K + NB * 2 * KT : VH + TR * 128;     // mbarrier
  static constexpr int TOTAL = BAR + 16;
  static constexpr int RS = 36;                 // merge row stride (words): 32 words of f16 o / l + the f32 weight + pad.
                                                // 36 = 4 mod 32: the staging half2 stores are bank-conflict free (f32 rows
                                                // at stride 66 were 4-way; v27's 72 won -3..4%)
  static constexpr int RPC = 64 / (16 / NB);    // rows owned per CTA
  static constexpr int PUSH = RPC * RS * 4;     // bytes one CTA sends one owner
  static constexpr int RCV = K;                 // [S src][RPC][RS] words over K + V8
  static constexpr int STG = IP ? K + KS : VH;  // [S owner][RPC][RS] words over VH (IP: block 1)
  static_assert((16 / NB) * PUSH <= 2 * KT, "rcv fits K + V8");
  static_assert((16 / NB) * PUSH <= TR * 128, "stg fits VH");
  static_assert(PUSH % 16 == 0, "bulk copy size");
};

// grid: (b * 2 + h) * S + rank, one cluster of S CTAs per (b, h)
template <int NB>
__global__ void __launch_bounds__(128, SLV_MINB)
slv_kernel(const __nv_bfloat16* __restrict__ qkv, const int64_t* __restrict__ positions,
           const int64_t* __restrict__ cache_loc, const int* __restrict__ seq_lens, const int* __restrict__ page_table,
           int pt_stride, uint8_t* __restrict__ k_cache, uint8_t* __restrict__ v_cache,
           const float* __restrict__ k_scale_p, const float* __restrict__ v_scale_p, const float* __restrict__ inv_freq,
           __nv_bfloat16* __restrict__ out, int page_size, int window, int rope, float scale_log2,
           float* __restrict__ acc, unsigned* __restrict__ ctr, int nbh
#if !SLV_OST
           , unsigned long long* __restrict__ dbg, int abl
#endif
           ) {
  constexpr int S = 16 / NB;
  using SM = Smem<NB>;
  extern __shared__ uint8_t raw_smem[];
  uint8_t* sm = raw_smem + ((1024u - (s32(raw_smem) & 1023u)) & 1023u);   // stays a shared-space pointer
  const uint32_t base = s32(sm);
  TS(0);
  const int bh = blockIdx.x / S, b = bh >> 1, h = bh & 1;
  const int seq = seq_lens[b];   // head of the seq -> slot -> row chain
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  const int rank = (int)cg::this_cluster().block_rank();
  const uint32_t rbar = base + SM::BAR;
  if (threadIdx.x == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(rbar) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(rbar), "r"(SLV_DIRECT ? S * SM::RPC * 260 : S * SM::PUSH) : "memory");
#if SLV_QA
    // QA: Q rows (64 x 64 B) arrive by st.async onto this mbarrier; the tail also receives the 16 new K / V rows (DT)
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(rbar + 8) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(rbar + 8), "r"(64 * 64 + (rank == S - 1 ? 16 * 64 : 0)) : "memory");
#endif
  }
#if SLV_LQ
  // local q (LQ): no q exchange, so the first cluster arrive is "K / V dead" (mbarrier init fenced above)
#elif SLV_RELAX
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");   // started (mbarrier init fenced above)
#else
  asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");   // started (and our mbarrier initialized)
#endif
  const bool last = rank == S - 1;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int gr = tid >> 3, l8 = tid & 7;
  // independent loads. q rows R = rank * RQ + tid / 8 (tid < 8 RQ; one token per CTA); tail: unit gr = token gr / 2, k|v
  constexpr int RQ = 64 / S;
  const int qR = rank * RQ + (tid >> 3), qj = qR >> 3, qg = qR & 7;
  const bool qth = !SLV_LQ && tid < 8 * RQ;
#if SLV_LQ
  // LQ: thread rows R = gr + 16 k (token (gr >> 3) + 2 k = (warp >> 1) + 2 k, head gr & 7), dims 8 l8 .. 8 l8 + 7
  uint4 qrl[4];
#pragma unroll
  for (int k = 0; k < 4; ++k)
    qrl[k] = *reinterpret_cast<const uint4*>(qkv + (int64_t)(b * 8 + (warp >> 1) + 2 * k) * QKVW + (h * 8 + (gr & 7)) * 64 + l8 * 8);
#endif
  uint4 qraw = make_uint4(0, 0, 0, 0), kvraw = make_uint4(0, 0, 0, 0);
  if (qth) qraw = *reinterpret_cast<const uint4*>(qkv + (int64_t)(b * 8 + qj) * QKVW + (h * 8 + qg) * 64 + l8 * 8);
  int64_t kv_loc = 0;
  // DT (with QA): the 16 new-row units (token, K | V) spread over the cluster, NU per CTA (threads < 8 NU), each
  // written to the cache and st.async'ed into the tail CTA's tiles (b32 the tail's prologue cost 3.3%: angle D notail)
  constexpr int NU = 16 / S;
  const bool dth = SLV_QA ? tid < 8 * NU : last;
  const int du = SLV_QA ? rank * NU + gr : gr;
  if (dth) {
    const int j = du >> 1, isv = du & 1;
    kvraw = *reinterpret_cast<const uint4*>(qkv + (int64_t)(b * 8 + j) * QKVW + (16 + 2 * isv + h) * 64 + l8 * 8);
    kv_loc = cache_loc[b * 8 + j];
  }
  // the gate rows this CTA owns in the merge, now (off the merge's critical path)
  __nv_bfloat162 gte[(SM::RPC + 3) / 4];
#pragma unroll
  for (int k = 0; k < (SM::RPC + 3) / 4; ++k) {
    const int i = warp + 4 * k, R = rank * SM::RPC + i, j = R >> 3, g = R & 7;
    gte[k] = i < SM::RPC ? *reinterpret_cast<const __nv_bfloat162*>(qkv + (int64_t)(b * 8 + j) * QKVW + 1280 + (h * 8 + g) * 64 + 2 * lane)
                         : __floats2bfloat162_rn(0.f, 0.f);
  }
#if !SLV_OST
  if (dbg && tid == 0) { unsigned sid; asm("mov.u32 %0, %smid;" : "=r"(sid)); dbg[blockIdx.x * 16 + 15] = sid + 1; }
#endif
  float qpos = 0.f, kpos = 0.f, ifr[4] = {0.f, 0.f, 0.f, 0.f};
  if (rope) {
    if (qth) qpos = (float)positions[b * 8 + qj];
#if SLV_LQ
    qpos = (float)positions[b * 8 + (warp >> 1) + 2 * (lane >> 3)];   // lane group k makes token k's angles
#endif
    if (dth) kpos = (float)positions[b * 8 + (du >> 1)];
#pragma unroll
    for (int i = 0; i < 4; ++i) ifr[i] = inv_freq[l8 * 4 + i];
  }
  const float ksc = *k_scale_p, vsc_in = *v_scale_p;
  const int lo = seq - (window - 1);
  const int s0 = lo + rank * NB * BK;
  auto tailkv = [&]() {
  {
    if (SLV_QA ? warp == 0 : last) {   // warp-uniform (full-mask shuffles); only dth threads store
      const int j = du >> 1, isv = du & 1;
      const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&kvraw);
      float y[8], s2 = 0.f;
#pragma unroll
      for (int i = 0; i < 4; ++i) { float2 f = __bfloat1622float2(h2[i]); y[2 * i] = f.x; y[2 * i + 1] = f.y; }
#pragma unroll
      for (int i = 0; i < 8; ++i) s2 = fmaf(y[i], y[i], s2);
      s2 += __shfl_xor_sync(0xffffffffu, s2, 1);
      s2 += __shfl_xor_sync(0xffffffffu, s2, 2);
      s2 += __shfl_xor_sync(0xffffffffu, s2, 4);
      if (!isv) {
        const float r = rsqrtf(s2 * (1.f / 64.f) + 1e-5f);
#pragma unroll
        for (int i = 0; i < 8; ++i) y[i] *= r;
        if (rope) {
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            float sn, cs;
            sincosf(kpos * ifr[i], &sn, &cs);
            const float e = y[2 * i], o = y[2 * i + 1];
            y[2 * i] = e * cs - o * sn;
            y[2 * i + 1] = e * sn + o * cs;
          }
        }
      }
      const float inv = 1.f / (isv ? vsc_in : ksc);
#pragma unroll
      for (int i = 0; i < 8; ++i) y[i] *= inv;
      const uint2 val = make_uint2(f4_fp8(y[0], y[1], y[2], y[3]), f4_fp8(y[4], y[5], y[6], y[7]));
      if (dth) {
        *reinterpret_cast<uint2*>((isv ? v_cache : k_cache) + kv_loc * 128 + h * 64 + l8 * 8) = val;
        const int kidx = (window - 1 + j) - (S - 1) * NB * BK;
        const int bi = kidx / BK, row = kidx % BK, ci = l8 >> 1;
        const uint32_t ta = base + (isv ? SM::V8 : SM::K) + bi * SM::KS + row * 64 + ((ci ^ ((row >> 1) & 3)) << 4) + (l8 & 1) * 8;
#if SLV_QA
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1, %2}, [%3];"
                     :: "r"(mapa(ta, S - 1)), "r"(val.x), "r"(val.y), "r"(mapa(rbar + 8, S - 1)) : "memory");
#else
        sts64(ta, val.x, val.y);
#endif
      }
    }
  }
  };
  TS(1);
  // slots: warp w owns tile rows [36 w, 36 w + 36) of every block: lane l looks up row 36 w + l (and 36 w + 32 + l,
  // l < 4); then each instruction moves 4 rows x (K, V) x 64 B: lane = 8 * row + 4 * isV + chunk
  const int* ptb = page_table + (int64_t)b * pt_stride;
  int sl[NB][2];
#pragma unroll
  for (int bi = 0; bi < NB; ++bi) {
#pragma unroll
    for (int rr = 0; rr < 2; ++rr) {
      const int c = 36 * warp + lane + 32 * rr, tt = s0 + bi * BK + c;
      int v = -1;
      if (rr == 1 && lane >= 4) v = -3;
      else if (c < BK && tt >= 0 && tt < seq) v = page_size == 1 ? __ldg(ptb + tt) : __ldg(ptb + tt / page_size) * page_size + tt % page_size;
      else if (c < BK && tt >= seq && tt < seq + 8) v = -2;   // new token: written by the tail's prologue
      sl[bi][rr] = v;
    }
  }
#if SLV_LF
#pragma unroll
  for (int bi = 0; bi < NB; ++bi) {
    const int isv = (lane >> 2) & 1, ch = lane & 3;
#pragma unroll
    for (int it = 0; it < 9; ++it) {
      const int rl = 4 * it + (lane >> 3);
      const int v0 = __shfl_sync(0xffffffffu, sl[bi][0], rl & 31), v1 = __shfl_sync(0xffffffffu, sl[bi][1], rl & 31);
      const int v = rl < 32 ? v0 : v1;
      if (v == -2) continue;
      const int c = 36 * warp + rl;
      const uint8_t* src = (isv ? v_cache : k_cache) + (v >= 0 ? (int64_t)v * 128 + h * 64 + ch * 16 : 0);
      const uint32_t dst = base + (isv ? SM::V8 : SM::K) + bi * SM::KS + c * 64 + ((ch ^ ((c >> 1) & 3)) << 4);
      cp16(dst, src, v >= 0 ? 16u : 0u);
    }
    cp_commit();
  }
#endif
#if SLV_LQ
  // every CTA builds all 64 q rows itself: no DSMEM exchange and no two cluster barriers on the way to the first QK
  // (b16 paired raw -4.5% vs the exchange, attn lane Oct 25, muse_attention_decode/lab/prof/slv10_lq_recap.txt)
  {
    TS(11);
    float cs4[4], sn4[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) { cs4[i] = 1.f; sn4[i] = 0.f; if (rope) sincosf(qpos * ifr[i], &sn4[i], &cs4[i]); }
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&qrl[k]);
      float x[8], ss = 0.f;
#pragma unroll
      for (int i = 0; i < 4; ++i) { float2 f = __bfloat1622float2(h2[i]); x[2 * i] = f.x; x[2 * i + 1] = f.y; }
#pragma unroll
      for (int i = 0; i < 8; ++i) ss = fmaf(x[i], x[i], ss);
      ss += __shfl_xor_sync(0xffffffffu, ss, 1);
      ss += __shfl_xor_sync(0xffffffffu, ss, 2);
      ss += __shfl_xor_sync(0xffffffffu, ss, 4);
      const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
      for (int i = 0; i < 8; ++i) x[i] *= r;
      if (rope) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float cs = __shfl_sync(0xffffffffu, cs4[i], 8 * k + l8), sn = __shfl_sync(0xffffffffu, sn4[i], 8 * k + l8);
          const float e = x[2 * i], o = x[2 * i + 1];
          x[2 * i] = e * cs - o * sn;
          x[2 * i + 1] = e * sn + o * cs;
        }
      }
      const int R = gr + 16 * k, ci = l8 >> 1;
      sts64(base + SM::Q + R * 64 + ((ci ^ ((R >> 1) & 3)) << 4) + (l8 & 1) * 8, f4_fp8(x[0], x[1], x[2], x[3]), f4_fp8(x[4], x[5], x[6], x[7]));
    }
    TS(12);
    TS(13);
  }
#else
  // q prologue: this CTA's RQ rows -> E4M3 -> every peer's Q tile (row R = token * 8 + head-in-group)
  {
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");   // every peer started: DSMEM is live
    TS(11);
    if (qth) {
      const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&qraw);
      float x[8], ss = 0.f;
#pragma unroll
      for (int i = 0; i < 4; ++i) { float2 f = __bfloat1622float2(h2[i]); x[2 * i] = f.x; x[2 * i + 1] = f.y; }
#pragma unroll
      for (int i = 0; i < 8; ++i) ss = fmaf(x[i], x[i], ss);
      ss += __shfl_xor_sync(0xffffffffu, ss, 1);
      ss += __shfl_xor_sync(0xffffffffu, ss, 2);
      ss += __shfl_xor_sync(0xffffffffu, ss, 4);
      const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
      for (int i = 0; i < 8; ++i) x[i] *= r;
      if (rope) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          float sn, cs;
          sincosf(qpos * ifr[i], &sn, &cs);
          const float e = x[2 * i], o = x[2 * i + 1];
          x[2 * i] = e * cs - o * sn;
          x[2 * i + 1] = e * sn + o * cs;
        }
      }
      const int ci = l8 >> 1;
      const uint32_t qa = base + SM::Q + qR * 64 + ((ci ^ ((qR >> 1) & 3)) << 4) + (l8 & 1) * 8;
      const uint32_t w0 = f4_fp8(x[0], x[1], x[2], x[3]), w1 = f4_fp8(x[4], x[5], x[6], x[7]);
#pragma unroll
      for (int pr = 0; pr < S; ++pr)
#if SLV_QA
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1, %2}, [%3];"
                     :: "r"(mapa(qa, pr)), "r"(w0), "r"(w1), "r"(mapa(rbar + 8, pr)) : "memory");
#else
        asm volatile("st.shared::cluster.v2.u32 [%0], {%1, %2};" :: "r"(mapa(qa, pr)), "r"(w0), "r"(w1) : "memory");
#endif
    }
    TS(12);
#if SLV_QA
    // QA: no release arrive (it stalled the writers ~1 us on the remote stores' acks before the K / V issue at b32)
    TS(13);
    tailkv();
#elif SLV_QF
    asm volatile("fence.proxy.async.shared::cluster;" ::: "memory");
    TS(13);
    asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");   // our Q rows are in every peer
#else
    // only the writer warps publish (release); readers order generic -> async proxy after their acquire
    if (tid < 8 * RQ) asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
    else asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    TS(13);
#endif
  }
#endif
#if !SLV_LF
#pragma unroll
  for (int bi = 0; bi < NB; ++bi) {
    const int isv = (lane >> 2) & 1, ch = lane & 3;
#pragma unroll
    for (int it = 0; it < 9; ++it) {
      const int rl = 4 * it + (lane >> 3);
      const int v0 = __shfl_sync(0xffffffffu, sl[bi][0], rl & 31), v1 = __shfl_sync(0xffffffffu, sl[bi][1], rl & 31);
      const int v = rl < 32 ? v0 : v1;
      if (v == -2) continue;
      const int c = 36 * warp + rl;
      const uint8_t* src = (isv ? v_cache : k_cache) + (v >= 0 ? (int64_t)v * 128 + h * 64 + ch * 16 : 0);
      const uint32_t dst = base + (isv ? SM::V8 : SM::K) + bi * SM::KS + c * 64 + ((ch ^ ((c >> 1) & 3)) << 4);
      cp16(dst, src, v >= 0 ? 16u : 0u);
    }
    cp_commit();
  }
#endif
  TS(2);
#if !SLV_QA
  tailkv();
#endif
  fence_async();
  TS(3);
  // attention: thread rows 16 w + lane / 4 (token 2 w, head lane / 4) and + 8 (token 2 w + 1)
  const int w = warp;
  const float qk_scale = scale_log2 * ksc;
  const float vsc = vsc_in * VCVT_SCALE;
  const uint64_t dq0 = desc64(base + SM::Q), dq1 = dq0 + 2;
  const uint64_t dvh = desc128(base + SM::VH);
  float o[32];
#pragma unroll
  for (int i = 0; i < 32; i++) o[i] = 0.f;
  float m0 = NEG_INF, m1 = NEG_INF, l0 = 0.f, l1 = 0.f;
  uint32_t s16[36];
#pragma unroll
  for (int bi = 0; bi < NB; ++bi) {
    if (bi + 1 < NB) cp_wait<1>(); else cp_wait<0>();
#if SLV_QA
    if (!SLV_LQ && bi == 0) {   // every peer's Q rows (and, in the tail, the new K / V rows) landed
      uint32_t ok = 0;
      while (!ok)
        asm volatile("{\n\t.reg .pred p;\n\tmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0;\n\tselp.u32 %0, 1, 0, p;\n\t}"
                     : "=r"(ok) : "r"(rbar + 8) : "memory");
    }
#else
    if (!SLV_LQ && bi == 0) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");   // every peer's Q rows landed
#endif
    fence_async();
    __syncthreads();
    if (bi == 0) TS(4);
    wg_fence();
    const uint64_t dk = desc64(base + SM::K + bi * SM::KS);
    qk144h(s16, dq0, dk, 0);
    qk144h(s16, dq1, dk + 2, 1);
    wg_commit();
    if constexpr (!SM::IP) {
    // V block bi -> f16 (thread t converts tile rows t and, t < 16, 128 + t)
#pragma unroll
    for (int rr = 0; rr < 2; ++rr) {
      const int row = tid + 128 * rr;
      if (rr == 1 && tid >= TR - 128) break;
      const int vs_ = SM::V8 + bi * SM::KS + row * 64, vd_ = SM::VH + row * 128;
#pragma unroll
      for (int c = 0; c < 4; c++) {
        const uint4 x = lds128(base + vs_ + ((c ^ ((row >> 1) & 3)) << 4));
        uint32_t y0, y1, y2, y3, z0, z1, z2, z3;
        cvt4(x.x, y0, y1); cvt4(x.y, y2, y3); cvt4(x.z, z0, z1); cvt4(x.w, z2, z3);
        sts128(base + vd_ + (((2 * c) ^ (row & 7)) << 4), make_uint4(y0, y1, y2, y3));
        sts128(base + vd_ + (((2 * c + 1) ^ (row & 7)) << 4), make_uint4(z0, z1, z2, z3));
      }
    }
    fence_async();
    __syncthreads();   // the whole V conversion is visible to P.V
    }
    wg_wait<0>();
#pragma unroll
    for (int r = 0; r < 36; r++) rf(s16[r]);
    if constexpr (SM::IP) {
      // K b is dead: VH rows 0..71 go over it; rows 72..143 over V8 rows 0..143, so those are read before a barrier
      const uint32_t blk = base + SM::K + bi * SM::KS;
      uint4 hold[3];
#pragma unroll
      for (int k = 0; k < 3; ++k) {
        const int task = tid + 128 * k, row = 72 + (task >> 2), c = task & 3;
        if (task < 288) hold[k] = lds128(blk + SM::KT + row * 64 + ((c ^ ((row >> 1) & 3)) << 4));
      }
#pragma unroll
      for (int k = 0; k < 3; ++k) {
        const int task = tid + 128 * k, row = task >> 2, c = task & 3;
        if (task < 288) {
          const uint4 x = lds128(blk + SM::KT + row * 64 + ((c ^ ((row >> 1) & 3)) << 4));
          uint32_t y0, y1, y2, y3, z0, z1, z2, z3;
          cvt4(x.x, y0, y1); cvt4(x.y, y2, y3); cvt4(x.z, z0, z1); cvt4(x.w, z2, z3);
          sts128(blk + row * 128 + (((2 * c) ^ (row & 7)) << 4), make_uint4(y0, y1, y2, y3));
          sts128(blk + row * 128 + (((2 * c + 1) ^ (row & 7)) << 4), make_uint4(z0, z1, z2, z3));
        }
      }
      __syncthreads();   // every V8 row is read
#pragma unroll
      for (int k = 0; k < 3; ++k) {
        const int task = tid + 128 * k, row = 72 + (task >> 2), c = task & 3;
        if (task < 288) {
          const uint4 x = hold[k];
          uint32_t y0, y1, y2, y3, z0, z1, z2, z3;
          cvt4(x.x, y0, y1); cvt4(x.y, y2, y3); cvt4(x.z, z0, z1); cvt4(x.w, z2, z3);
          sts128(blk + row * 128 + (((2 * c) ^ (row & 7)) << 4), make_uint4(y0, y1, y2, y3));
          sts128(blk + row * 128 + (((2 * c + 1) ^ (row & 7)) << 4), make_uint4(z0, z1, z2, z3));
        }
      }
      fence_async();
      __syncthreads();   // VH b visible to P.V
    }
    if (!SM::IP && bi == NB - 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");   // K / V8 dead: peers may push
    if (bi == 0) TS(5);
    const int bl = s0 + bi * BK;
    const bool interior = bl >= 0 && bl >= seq - window + 8 && bl + BK <= seq;
    if (interior) {
#pragma unroll
      for (int jj = 32; jj < 36; jj++) {
        const int col = (jj >> 1) * 8 + (lane & 3) * 2;
        uint32_t keep = 0xFFFFFFFFu;
        if (col >= BK) keep &= 0xFFFF0000u;
        if (col + 1 >= BK) keep &= 0x0000FFFFu;
        s16[jj] = (s16[jj] & keep) | (0xFC00FC00u & ~keep);
      }
    } else {
      // token j = 2 w + hl sees cols [lo, hi] of this block: one unsigned compare per element
      int cb[2], lo2[2], hi2[2]; unsigned span[2];
#pragma unroll
      for (int hl = 0; hl < 2; ++hl) {
        const int j = 2 * w + hl;
        int lo_ = max(max(seq + j - window + 1 - bl, -bl), 0), hi_ = min(BK - 1, seq + j - bl);
        if (hi_ < lo_) { lo_ = 1 << 20; hi_ = 1 << 20; }
        cb[hl] = 2 * (lane & 3) - lo_;
        span[hl] = (unsigned)(hi_ - lo_);
        lo2[hl] = lo_; hi2[hl] = hi_;
      }
      // long-context edges (rank 0's window start, the tail's new tokens): every masked column is < 8 or > 111, so
      // only groups 0 and 14..17 need the compare (10 of 36 registers). The edge CTAs set the cluster's merge time:
      // paired raw us b1 11.5 -> 11.25, b4 12.7 -> 12.5, b16 17.3 -> 16.8 (attn lane, Oct 25, lab/prof/slv9_e2_recap.txt)
      const int glo = max(lo2[0], lo2[1]), ghi = min(hi2[0], hi2[1]);   // warp-uniform
      if (glo <= 8 && ghi >= 111) {
#pragma unroll
        for (int jj = 0; jj < 36; jj++) {
          if (jj >= 2 && jj < 28) continue;
          const int d = cb[jj & 1] + (jj >> 1) * 8;
          const uint32_t keep = ((unsigned)d <= span[jj & 1] ? 0x0000FFFFu : 0u) | ((unsigned)(d + 1) <= span[jj & 1] ? 0xFFFF0000u : 0u);
          s16[jj] = (s16[jj] & keep) | (0xFC00FC00u & ~keep);
        }
      } else {
#pragma unroll
        for (int jj = 0; jj < 36; jj++) {
          const int d = cb[jj & 1] + (jj >> 1) * 8;
          const uint32_t keep = ((unsigned)d <= span[jj & 1] ? 0x0000FFFFu : 0u) | ((unsigned)(d + 1) <= span[jj & 1] ? 0xFFFF0000u : 0u);
          s16[jj] = (s16[jj] & keep) | (0xFC00FC00u & ~keep);
        }
      }
    }
#if SLV_OST
    // OST: block 1 runs with o parked in block 0's dead VH (16 KB f32): o is not live across QK 1 + softmax 1, so
    // block 1 has slv_kernel<1>'s register profile (at 96 regs o + s16 + m / l across QK 1 made ptxas serialize
    // every wgmma, C7511/C7512: lab/prof/ser/probe1.txt)
    if (SM::IP && bi == 1) {
      float al[2];
      softmax_h<false>(s16, o, m0, m1, l0, l1, qk_scale, al);
      const uint32_t ob = base + SM::K;
#pragma unroll
      for (int q = 0; q < 8; ++q) {
        const uint4 x = lds128(ob + (q * 128 + tid) * 16);
        o[4 * q] = __uint_as_float(x.x) * al[0]; o[4 * q + 1] = __uint_as_float(x.y) * al[0];
        o[4 * q + 2] = __uint_as_float(x.z) * al[1]; o[4 * q + 3] = __uint_as_float(x.w) * al[1];
      }
    } else
#endif
    softmax_h(s16, o, m0, m1, l0, l1, qk_scale);
#if !SLV_OST
    if (bi == 0) TS(6);   // OST: off (ptxas sank this store into P.V 0 and the 4 live registers re-serialized it)
#endif
#pragma unroll
    for (int r = 0; r < 32; r++) rf(o[r]);
    wg_fence();
#pragma unroll
    const uint64_t dvb = SM::IP ? desc128(base + SM::K + bi * SM::KS) : dvh;
#pragma unroll
    for (int kk = 0; kk < ((SLV_ABL & 4) ? 1 : 9); kk++) pv64(o, s16[4 * kk], s16[4 * kk + 1], s16[4 * kk + 2], s16[4 * kk + 3], dvb + kk * 128);
    wg_commit();
    wg_wait<0>();
#pragma unroll
    for (int r = 0; r < 32; r++) rf(o[r]);
    if (SM::IP && bi == 0) {
      __syncthreads();   // every warp's P.V 0 read block 0's VH: it becomes RCV (OST: o's parking slot first)
#if SLV_OST
      const uint32_t ob = base + SM::K;
#pragma unroll
      for (int q = 0; q < 8; ++q)
        sts128(ob + (q * 128 + tid) * 16, make_uint4(__float_as_uint(o[4 * q]), __float_as_uint(o[4 * q + 1]),
                                                     __float_as_uint(o[4 * q + 2]), __float_as_uint(o[4 * q + 3])));
#else
      asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
#endif
    }
    if (bi + 1 < NB) __syncthreads();   // every warp's P.V read VH before the next conversion
  }
#if SLV_OST
  if constexpr (SM::IP) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");   // o reloaded: block 0 dead
#endif
  TS(7);
  l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
  l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
  // max-free merge: rows of o * v_scale * 2^m and l * 2^m staged per owner (row R owned by rank R / RPC), pushed
  // with one bulk DSMEM copy per owner, summed by the owner (no rescale: partials add)
  constexpr int RPC = SM::RPC;
#if SLV_DIRECT
#error "SLV_DIRECT (st.async merge) was killed: +3..29% (lab/prof/slv13_direct.txt); the merge rows are f16 now"
#else
  const uint32_t stg = base + SM::STG;
  __syncthreads();   // every warp's P.V finished reading VH
  {
    const float f0 = ex2f(m0), f1 = ex2f(m1);   // m = -inf (row fully masked here): o = l = 0, factor 0
    const int g = lane >> 2, q4 = lane & 3;
#pragma unroll
    for (int hl = 0; hl < 2; ++hl) {
      const int R = 16 * w + g + 8 * hl;
      const float f = hl ? f1 : f0;
      const uint32_t row = stg + R * SM::RS * 4;
      // o / l (a weighted mean of f16 V: fits f16) and the f32 weight l 2^m; the owner divides by the summed weight
      const float ll = hl ? l1 : l0, il = ll > 0.f ? __frcp_rn(ll) : 0.f;
#pragma unroll
      for (int nb = 0; nb < 8; ++nb) {
        const __half2 hv = __floats2half2_rn(o[nb * 4 + 2 * hl] * il, o[nb * 4 + 2 * hl + 1] * il);
        asm volatile("st.shared.b32 [%0], %1;" :: "r"(row + (nb * 4 + q4) * 4), "r"(*reinterpret_cast<const uint32_t*>(&hv)) : "memory");
      }
      if (q4 == 0) stsf(row + 32 * 4, ll * f);
    }
  }
  fence_async();
  // warp w staged rows 16 w .. 16 w + 15 = owners 16 w / RPC ..: it pushes them itself, no CTA barrier (the copy issue
  // is ~45 ns per bulk copy per issuing warp: lab/prof/slv15_count_b.txt). With the f16 rows: paired raw x3 b1 -3.0%,
  // b16 -4.6%, b32 -1.1% (attn lane, Oct 25 night, lab/prof/slv15_pw_c.txt; f32 rows per warp alone ~0)
  __syncwarp();
  // sigmoid(gate) of the owned rows before the receive wait (off the tail; the divisions were IEEE slow paths)
  float2 sge[(RPC + 3) / 4];
#pragma unroll
  for (int k = 0; k < (RPC + 3) / 4; ++k) {
    const float2 gf = __bfloat1622float2(gte[k]);
    sge[k] = make_float2(__frcp_rn(1.f + __expf(-gf.x)), __frcp_rn(1.f + __expf(-gf.y)));
  }
  asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");   // every peer's K / V8 (our RCV there) is dead
  TS(8);
  if (lane < 16 / RPC) {
    const int ow = 16 * w / RPC + lane;
    const uint32_t src = stg + ow * RPC * SM::RS * 4;
    const uint32_t dst = mapa(base + SM::RCV + rank * SM::PUSH, ow);
    const uint32_t rb = mapa(rbar, ow);
    asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 :: "r"(dst), "r"(src), "r"(SM::PUSH), "r"(rb) : "memory");
  }
  {
    uint32_t ok = 0;
    while (!ok)
      asm volatile("{\n\t.reg .pred p;\n\tmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0;\n\tselp.u32 %0, 1, 0, p;\n\t}"
                   : "=r"(ok) : "r"(rbar) : "memory");
  }
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");   // our rows landed; waited at exit
#endif
  TS(9);
  // owned rows: RPC rows x 64 dims; warp w takes rows w, w + 4, ...; lane holds dims 2 lane, 2 lane + 1
  const uint32_t rcv = base + SM::RCV;
#pragma unroll
  for (int k = 0; k < (RPC + 3) / 4; ++k) {
    const int i = w + 4 * k;
    if (i < RPC) {
      const int R = rank * RPC + i, j = R >> 3, g = R & 7;
      const __nv_bfloat162 gt = gte[k];
      float n0 = 0.f, n1 = 0.f, den = 0.f;
#pragma unroll
      for (int c = 0; c < S; ++c) {
        const uint32_t row = rcv + (c * RPC + i) * SM::RS * 4;
        uint32_t hv; asm volatile("ld.shared.b32 %0, [%1];" : "=r"(hv) : "r"(row + 4 * lane) : "memory");
        const float wc = ldsf(row + 128);
        const float2 v2 = __half22float2(*reinterpret_cast<const __half2*>(&hv));
        n0 = fmaf(wc, v2.x, n0);
        n1 = fmaf(wc, v2.y, n1);
        den += wc;
      }
      const float inv = vsc * __frcp_rn(den);
      n0 *= inv; n1 *= inv;
      float ss = n0 * n0 + n1 * n1;
#pragma unroll
      for (int of = 16; of > 0; of >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, of);
      const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
      (void)gt;
      *reinterpret_cast<__nv_bfloat162*>(out + (int64_t)(b * 8 + j) * 1024 + (h * 8 + g) * 64 + 2 * lane) =
          __floats2bfloat162_rn(n0 * rn * sge[k].x, n1 * rn * sge[k].y);
    }
  }
  TS(10);
#if !SLV_DIRECT
  asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");   // peers finished reading our STG
#endif
}

void slv(torch::Tensor qkv, torch::Tensor positions, torch::Tensor cache_loc, torch::Tensor seq_lens,
         torch::Tensor page_table, torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale,
         torch::Tensor v_scale, torch::Tensor inv_freq, torch::Tensor out, int64_t page_size, int64_t window,
         int64_t rope, double scale_log2, torch::Tensor acc, torch::Tensor ctr, int64_t nb, torch::Tensor dbg,
         int64_t abl) {
  const int batch = seq_lens.size(0);
  const int nbh = batch * 2;
  auto launch = [&](auto kern, int S, int smem) {
    static bool configured[2] = {false, false};
    const int slot = S == 16 ? 0 : 1;
    if (!configured[slot]) {
      cudaError_t e1 = cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
      TORCH_CHECK(e1 == cudaSuccess, "slv: smem ", smem, ": ", cudaGetErrorString(e1));
      if (S > 8) {
        cudaError_t e2 = cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
        TORCH_CHECK(e2 == cudaSuccess, "slv: cluster attr: ", cudaGetErrorString(e2));
      }
      int ncl = 0;
      cudaLaunchConfig_t qc = {};
      qc.gridDim = dim3(nbh * S); qc.blockDim = dim3(128); qc.dynamicSmemBytes = smem;
      cudaLaunchAttribute qa[1];
      qa[0].id = cudaLaunchAttributeClusterDimension;
      qa[0].val.clusterDim.x = S; qa[0].val.clusterDim.y = 1; qa[0].val.clusterDim.z = 1;
      qc.attrs = qa; qc.numAttrs = 1;
      cudaOccupancyMaxActiveClusters(&ncl, kern, &qc);
      cudaFuncAttributes fa; cudaFuncGetAttributes(&fa, kern);
      if (getenv("SLV_VERBOSE")) printf("slv: S %d smem %d regs %d max active clusters %d (need %d)\n", S, smem, fa.numRegs, ncl, nbh);
      configured[slot] = true;
    }
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(nbh * S);
    cfg.blockDim = dim3(128);
    cfg.dynamicSmemBytes = smem;
    cfg.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = S;
    attr[0].val.clusterDim.y = 1;
    attr[0].val.clusterDim.z = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    cudaError_t el = cudaLaunchKernelEx(&cfg, kern,
        reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr()), (const int64_t*)positions.data_ptr<int64_t>(),
        (const int64_t*)cache_loc.data_ptr<int64_t>(), (const int*)seq_lens.data_ptr<int>(),
        (const int*)page_table.data_ptr<int>(), (int)page_table.stride(0), reinterpret_cast<uint8_t*>(k_cache.data_ptr()),
        reinterpret_cast<uint8_t*>(v_cache.data_ptr()), (const float*)k_scale.data_ptr<float>(),
        (const float*)v_scale.data_ptr<float>(), (const float*)inv_freq.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), (int)page_size, (int)window, (int)rope, (float)scale_log2,
        acc.data_ptr<float>(), reinterpret_cast<unsigned*>(ctr.data_ptr<int>()), nbh
#if !SLV_OST
        , dbg.numel() ? reinterpret_cast<unsigned long long*>(dbg.data_ptr<int64_t>()) : nullptr, (int)abl
#endif
        );
    TORCH_CHECK(el == cudaSuccess, "slv: launch: ", cudaGetErrorString(el));
    cudaError_t e = cudaGetLastError();
    TORCH_CHECK(e == cudaSuccess, "slv: launch: ", cudaGetErrorString(e));
  };
  if (nb == 1) launch(slv_kernel<1>, 16, Smem<1>::TOTAL + 1024);
  else launch(slv_kernel<2>, 8, Smem<2>::TOTAL + 1024);
}
"""


# ---- angle I (Oct 27): Q5 transform of _SLV_SRC for the lf module (batch < 16, nb 1) -------------------------------
# verify b1 sliding phases (lab/attnx/I): the q exchange's remote stores sat in warp 0, and the warpgroup's first
# wgmma.fence waited for their completion (~0.3-0.4 us after the K / V data had landed). A 5th warp now owns the q rows:
# it computes them as soon as qkv lands, stores them into every peer, releases, and only shadows the CTA / cluster
# barriers afterwards (the NB = 1 sequence: W2, 2 CTA barriers, K/V-dead arrive, CTA barrier, push wait, rows-landed
# arrive, exit wait). Paired raw vs v38 at verify b1 sliding: 0.944-0.952 (A/A 0.981), lab/attnx/I/r15.txt.
_Q5_COMP = r"""
    if (qth) {
      const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&qraw);
      float x[8], ss = 0.f;
#pragma unroll
      for (int i = 0; i < 4; ++i) { float2 f = __bfloat1622float2(h2[i]); x[2 * i] = f.x; x[2 * i + 1] = f.y; }
#pragma unroll
      for (int i = 0; i < 8; ++i) ss = fmaf(x[i], x[i], ss);
      ss += __shfl_xor_sync(0xffffffffu, ss, 1);
      ss += __shfl_xor_sync(0xffffffffu, ss, 2);
      ss += __shfl_xor_sync(0xffffffffu, ss, 4);
      const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
      for (int i = 0; i < 8; ++i) x[i] *= r;
      if (rope) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          float sn, cs;
          sincosf(qpos * ifr[i], &sn, &cs);
          const float e = x[2 * i], o = x[2 * i + 1];
          x[2 * i] = e * cs - o * sn;
          x[2 * i + 1] = e * sn + o * cs;
        }
      }
      const int ci = l8 >> 1;
      qa_ = base + SM::Q + qR * 64 + ((ci ^ ((qR >> 1) & 3)) << 4) + (l8 & 1) * 8;
      qw0 = f4_fp8(x[0], x[1], x[2], x[3]); qw1 = f4_fp8(x[4], x[5], x[6], x[7]);
    }
"""
_Q5_STORE = r"""
    if (qth) {
#pragma unroll
      for (int pr = 0; pr < S; ++pr)
        asm volatile("st.shared::cluster.v2.u32 [%0], {%1, %2};" :: "r"(mapa(qa_, pr)), "r"(qw0), "r"(qw1) : "memory");
    }
"""


def _slv_q5(s):
    cw = '    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");\n'
    ca = '    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");\n'
    cr = '    asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");   // our q rows are in every peer\n'
    st = "    __syncthreads();\n"
    reps = [("const bool qth = !SLV_LQ && tid < 8 * RQ;", "const bool qth = !SLV_LQ && (tid >> 5) == 4;"),
            ("const int qR = rank * RQ + (tid >> 3), qj = qR >> 3, qg = qR & 7;",
             "const int qR = rank * RQ + ((tid & 31) >> 3), qj = qR >> 3, qg = qR & 7;"),
            ("  const bool last = rank == S - 1;\n", "  const bool last = rank == S - 1 && threadIdx.x < 128;\n"),
            ("__global__ void __launch_bounds__(128, SLV_MINB)", "__global__ void __launch_bounds__(160, 4)"),
            ("qc.blockDim = dim3(128)", "qc.blockDim = dim3(160)"),
            # own name for the generic lambda's static: two bundles in one process share GNU_UNIQUE template statics
            ("static bool configured[2] = {false, false};", "static bool configured_q5[2] = {false, false};"),
            ("    if (!configured[slot]) {", "    if (!configured_q5[slot]) {"), ("      configured[slot] = true;", "      configured_q5[slot] = true;"), ("cfg.blockDim = dim3(128);", "cfg.blockDim = dim3(160);"),
            ("  TS(1);\n  // slots:", "  TS(1);\n  if (tid >= 128) {   // the q warp (Q5)\n    uint32_t qa_ = 0, qw0 = 0, qw1 = 0;\n" + _Q5_COMP + cw + "    TS(11);\n" + _Q5_STORE + cr + cw + st + st + ca + st
             + cw + ca + cw + "    return;\n  }\n  // slots:")]
    for o, n in reps:
        assert s.count(o) == 1, o
        s = s.replace(o, n)
    a = s.index("  // q prologue: this CTA's RQ rows")
    b = s.index("#if !SLV_LF\n", a)
    return s[:a] + "  {\n" + cw + "    TS(11);\n" + ca + "    TS(12);\n    TS(13);\n  }\n#endif\n" + s[b:]

_SLV_DECL = ("void slv(torch::Tensor qkv, torch::Tensor positions, torch::Tensor cache_loc, torch::Tensor seq_lens, "
         "torch::Tensor page_table, torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale, "
         "torch::Tensor v_scale, torch::Tensor inv_freq, torch::Tensor out, int64_t page_size, int64_t window, "
         "int64_t rope, double scale_log2, torch::Tensor acc, torch::Tensor ctr, int64_t nb, torch::Tensor dbg, "
         "int64_t abl);")
_SLV_EXTS = {}
_SLV_INV = {}
_SLV_WS = {}
_SLV_NODBG = {}


def _slv_ext(icvt=0, minb=5, relax=1, direct=0, qf=0, abl_=0, lf=0, lq=0, ost=0, qa=0):
    key = (icvt, minb, relax, direct, qf, abl_, lf, lq, ost, qa)
    if key not in _SLV_EXTS:
        from torch.utils.cpp_extension import load_inline
        q5 = bool(lf and not lq and not ost)   # attnx I: the batch < 16 module (nb 1 only): Q5 q warp
        src = ((_slv_q5(_SLV_SRC) if q5 else _SLV_SRC).replace("QK144H_ASM", _slv_wgmma_asm_h(36, "m64n144k32.f16.e4m3.e4m3"))
               .replace("PV_ASM", _slv_wgmma_asm_rs(32, "m64n64k16.f32.f16.f16")))
        src = f"#define SLV_QA {qa}\n#define SLV_OST {ost}\n#define SLV_LQ {lq}\n#define SLV_LF {lf}\n#define SLV_ICVT {icvt}\n#define SLV_MINB {minb}\n#define SLV_RELAX {relax}\n#define SLV_DIRECT {direct}\n#define SLV_QF {qf}\n#define SLV_ABL {abl_}\n" + src
        _SLV_EXTS[key] = load_inline(name=f"okc_attn_slv_v7o_q{lq}l{lf}_i{icvt}m{minb}r{relax}d{direct}q{qf}a{abl_}" + (f"o{ost}" if ost else "") + (f"qa{qa}" if qa else "") + ("_q5" if q5 else ""), cpp_sources=_SLV_DECL, cuda_sources=src, functions=["slv"],
                                  verbose=bool(__import__("os").environ.get("SLV_VERBOSE")), extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a", "-Xptxas=-v", "-Xcompiler", "-fno-gnu-unique"])
    return _SLV_EXTS[key]


def _slv_workspace(dev, batch):
    """Zeroed merge accumulators + tickets; every call leaves them zeroed again (the last arriver re-zeroes)."""
    ws = _SLV_WS.get(dev)
    if ws is None or ws[1].numel() < batch * 2:
        ws = (torch.zeros((batch * 2 * 64 * 65,), dtype=torch.float32, device=dev),
              torch.zeros((batch * 2,), dtype=torch.int32, device=dev))
        _SLV_WS[dev] = ws
    return ws


def sliding_verify_slv(qkv, positions, cache_loc, seq_lens, page_table, k_cache, v_cache, k_scale, v_scale,
                       q_len, num_q_heads, num_kv_heads, page_size, window, rope_theta, qk_scale_factor, sm_scale,
                       nb=1, icvt=0, dbg=None, abl=0, minb=5, relax=1, direct=0, qf=0, abl_=0, lf=None, lq=None, ost=None, qa=None):
    """Same contract as lib/attn_decode.gated_attention_decode for sliding 8-token verify; None when out of scope.
    lf (default: batch < 16): K/V cp.async issued before the cluster q exchange. Paired raw us vs lf=0 (attn lane,
    Oct 25, muse_attention_decode/lab/prof/slv8_small_lf.txt): b1 12.3 -> 11.4, b4 13.5 -> 12.6, b8 14.7 -> 14.2;
    b16 tie, b32 +0.5% (prof/slv8_lf.txt).
    lq (default: nb 1 and batch >= 16): every CTA builds all 64 q rows (no cluster q exchange). Paired raw x3 vs the
    exchange (prof/slv10_lq_recap.txt): b16 -4.5%; b32 nb2 +1.5% (loads, not q, gate it there).
    ost (default: nb 2): o parked in block 0's dead VH across block 1's QK + softmax, TS(6) off. At 96 regs ptxas had
    serialized all 22 wgmmas of slv_kernel<2> (C7511/C7512); OST compiles clean (ser 4/22, spill 48 -> 16 B). Paired
    b32 x2 sessions: 0.968 / 0.972 vs v37p (attn lane, Oct 26 s4, muse_attention_decode/lab/prof/ser/)."""
    batch = seq_lens.shape[0]
    if lf is None:
        lf = int(batch < 16)
    if lq is None:
        lq = int(nb == 1 and batch >= 16)
    if ost is None:
        ost = int(nb == 2)
    if qa is None:   # QA + DT at nb 2 (exchange path): paired vs v38 b20 0.958, b24 0.953, b32 0.9575 (angle D, run7/run9)
        qa = int(nb == 2 and not (lq if lq is not None else 0))
    if not (q_len == 8 and window == 2048 and num_q_heads == 16 and num_kv_heads == 2
            and k_cache.dtype == torch.float8_e4m3fn and k_cache.is_contiguous() and v_cache.is_contiguous()
            and qkv.is_contiguous() and qkv.shape[-1] == 2304 and positions.dtype == torch.int64
            and cache_loc.dtype == torch.int64 and seq_lens.dtype == torch.int32
            and torch.cuda.get_device_capability(qkv.device) == (9, 0)):
        return None
    try:
        ext = _slv_ext(icvt, minb, relax, direct, qf, abl_, lf, lq, int(ost and nb == 2), int(qa and not lq))
    except Exception as e:  # noqa: BLE001
        print(f"attn_slv: unavailable ({type(e).__name__}: {str(e)[-1500:]}); falling back", flush=True)
        _SLV_EXTS[(icvt, minb, relax, direct, qf, abl_, lf, lq, int(ost and nb == 2), int(qa and not lq))] = None
        return None
    if ext is None:
        return None
    dev = qkv.device
    key = (rope_theta, str(dev))
    if key not in _SLV_INV:
        th = rope_theta if rope_theta else 10000.0
        _SLV_INV[key] = (1.0 / (th ** (torch.arange(0, 64, 2, device=dev).float() / 64))).contiguous()
    if dev not in _SLV_NODBG:
        _SLV_NODBG[dev] = torch.empty((0,), dtype=torch.int64, device=dev)
    out = torch.empty((batch, 8, 1024), dtype=torch.bfloat16, device=dev)
    acc, ctr = _slv_workspace(dev, batch)
    ext.slv(qkv, positions, cache_loc, seq_lens, page_table, k_cache, v_cache, k_scale, v_scale, _SLV_INV[key], out,
            page_size, window, int(bool(rope_theta)), float(sm_scale * qk_scale_factor * 1.4426950408889634),
            acc, ctr, nb, dbg if dbg is not None else _SLV_NODBG[dev], abl)
    return out



def _slv_torch_ref(qkv, seq_lens, page_table, k_cache, v_cache, ks, vs, page, theta):
    """Plain torch sliding verify on the cache as written by the kernel (lib self-check only)."""
    import math
    B = seq_lens.shape[0]
    q, k, v, gate = qkv.float().split([1024, 128, 128, 1024], -1)
    q = q.view(B, 8, 16, 64)
    rms = lambda x: x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5)
    pos = seq_lens.long()[:, None] + torch.arange(8, device=qkv.device)
    inv = 1.0 / (theta ** (torch.arange(0, 64, 2, device=qkv.device).float() / 64))
    ang = pos.float()[..., None] * inv
    cs, sn = ang.cos()[:, :, None], ang.sin()[:, :, None]
    qn = rms(q) * 5.4730064863875
    e, o = qn[..., 0::2], qn[..., 1::2]
    qn = torch.stack([e * cs - o * sn, e * sn + o * cs], -1).flatten(-2)
    kf = k_cache.view(-1, 2, 64).float() * ks
    vf = v_cache.view(-1, 2, 64).float() * vs
    out = torch.empty(B, 8, 16, 64, device=qkv.device)
    for b in range(B):
        p_all = torch.arange(int(seq_lens[b]) + 8, device=qkv.device)
        rows = page_table[b].long()[p_all // page] * page + p_all % page
        for j in range(8):
            p = int(seq_lens[b]) + j
            lo = max(0, p - 2047)
            kk, vv = kf[rows[lo:p + 1]], vf[rows[lo:p + 1]]
            att = torch.einsum("hgd,thd->hgt", qn[b, j].view(2, 8, 64), kk) / math.sqrt(64)
            out[b, j] = torch.einsum("hgt,thd->hgd", att.softmax(-1), vv).reshape(16, 64)
    return (rms(out) * torch.sigmoid(gate.view(B, 8, 16, 64))).reshape(B, 8, 1024)


if __name__ == "__main__":   # self-check on a GPU: python lib/attn_slv.py
    torch.manual_seed(0)
    dev = "cuda"
    for B, ctx, page, scale in ((16, 80000, 1, 1.0), (5, 3000, 64, 1.0), (3, 1500, 1, 1 / 64), (2, 10, 1, 1.0)):
        maxp = (ctx + 2100) // page + 2
        pt = torch.randperm(B * maxp, device=dev).to(torch.int32).view(B, maxp)
        seq = torch.randint(max(1, ctx - 500), ctx + 1, (B,), device=dev).to(torch.int32)
        kc = (torch.randn(B * maxp, page, 2, 64, device=dev) / scale).to(torch.float8_e4m3fn)
        vc = (torch.randn(B * maxp, page, 2, 64, device=dev) / scale).to(torch.float8_e4m3fn)
        qkv = torch.randn(B, 8, 2304, device=dev).to(torch.bfloat16)
        pos = (seq.long()[:, None] + torch.arange(8, device=dev)).reshape(-1)
        loc = (pt.long().gather(1, pos.view(B, 8) // page) * page + pos.view(B, 8) % page).reshape(-1)
        sc = torch.tensor(scale, device=dev)
        o = sliding_verify_slv(qkv, pos, loc, seq, pt, kc, vc, sc, sc, 8, 16, 2, page, 2048, 500000.0,
                               5.4730064863875, 0.125)
        r = _slv_torch_ref(qkv, seq, pt, kc, vc, scale, scale, page, 500000.0)
        err = float((o.float() - r).norm() / r.norm())
        print(f"attn_slv self-check B {B} ctx {ctx} page {page} scale {scale}: rel L2 {err:.3e}", "PASS" if err < 0.12 else "FAIL")   # FP8 queries: the judge sees 6-9% too
# ---- end lib/attn_slv.py ----
# ---- begin lib/attn_fb2.py (bundled from okc/lib) ----
"""Full-layer DECODE at batch 1 in one kernel (attn lane, Oct 25): IDEAL.md #2 rebuilt from the fd b1 profile.

Used by: muse_attention_decode (full decode b1); decode_layer can take it the same way (one launch, no PDL partner).
Scope: batch 1, q_len 1, 16 query heads, 2 KV heads, head_dim 64, full attention (no window, no RoPE), FP8 E4M3 paged
cache (any page size), sm_90, and a QK-norm score bound small enough for the absolute frame below. Anything else
returns None (the caller falls back).

Why (muse_attention_decode/lab/prof/pm_fd_b1.txt, stalls_fd_b1.txt): lib fd at b1 = 128 programs x 4 warps; DRAM read
sits at 27-60% while the loads run and goes idle ~2 us before the kernel ends (math-only tail; 4 warps/SM issue-bound:
selected + wait 55% of stalls), then a 2 us PDL combine. lib/attn_fdc.py's warp-private 2-stage rings serialize DRAM
round trips at b1 (loads-only 11.7 us net, prof/fb1a.txt).

Design: one CTA per SM, NW warps; CTA c owns keys [c T / G, (c + 1) T / G). Warp w takes 16-key chunks w, w + NW, ...
of that range into a private R-chunk ring and issues ALL of its first R chunks (one cp.async group each) as soon as
its page-table slots land, so at ctx 80000 every K/V byte of the call is requested ~2 DRAM round trips after launch
and the math of chunk i runs while chunks > i arrive. Inner loop = lib/attn_fdc.py's (f16 mma.sync, block-diagonal
Q over both KV heads, K / V E4M3 -> f16 from ldmatrix registers).
Merge without a combine kernel: QK-norm bounds every score (|s| <= B ~ 67 in log2 units, BEAM A8), so each warp's
(o, l) scaled by 2^m are finite fp32 in one absolute frame and simply ADD: warps -> smem float atomics -> one
red.global.add.v4 per 4 floats per CTA into a zeroed workspace -> ticket; the last CTA does norm-gate. Two workspace
buffers alternate by generation (ticket[1]), so the tail never re-zeroes accumulators (each call zeroes the idle one).
Measured (judge-style paired raw us, full decode b1 ctx 80000, muse_attention_decode/lab/prof/fb2m.txt): 16.06 vs v28's
fd + combine 18.34 (-12%); loads-only build 14.88. Interleaved chunks (16-key chunk j -> CTA j % G, so the first
page-table loads need no seq_lens and go out beside it): -0.8..-1.7% paired over 4 captures (prof/fb2i3.txt). Phase stamps (fb2_phase.py): seq 0.77, slots + issue 2.3, last data
~7.9, merge/ticket/final to 10.75 us. Lab: muse_attention_decode/lab/fb2_ab1.py, BEAM.md family A11.
CTA 0 builds the step's new K / V (RMSNorm, E4M3), writes it to the cache at cache_loc (no CTA reads that row) and
adds its term.
"""
import math
import os

import torch

_FB2_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <stdint.h>

namespace fb2 {
constexpr unsigned FULLM = 0xffffffffu;
constexpr int TK = 16;                 // keys per chunk
constexpr int CHUNK = TK * 256;        // K rows then V rows, 128 B each, 16 B pieces XOR-swizzled by row
constexpr int NACC = 16 * 64 + 16;     // o [16 rows][64] + l [16]

__device__ __forceinline__ uint32_t sa(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ float ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ void cp16(uint32_t dst, const void* src, int bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(bytes) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }
__device__ __forceinline__ void ldsm4(uint32_t a, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
__device__ __forceinline__ void ldsm4t(uint32_t a, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
__device__ __forceinline__ void mma_f16(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void f8x4_h2(uint32_t x, uint32_t& a, uint32_t& b) {   // bytes 0-1 -> a, 2-3 -> b
  asm("{\n\t.reg .b16 l, h;\n\tmov.b32 {l, h}, %2;\n\tcvt.rn.f16x2.e4m3x2 %0, l;\n\tcvt.rn.f16x2.e4m3x2 %1, h;\n\t}"
      : "=r"(a), "=r"(b) : "r"(x));
}
__device__ __forceinline__ uint32_t h2pack(float lo, float hi) {
  __half2 h = __floats2half2_rn(lo, hi); return *reinterpret_cast<uint32_t*>(&h);
}

struct P {
  const __nv_bfloat16* qkv; uint8_t* kc; uint8_t* vc; const int* pt; const int* seq; const float* ks; const float* vs;
  const long long* loc; __nv_bfloat16* out; float* gacc; unsigned* ticket;
  int HKV, page, dbg, maxt; float qk_scale, eps;   // maxt: page_table width x page (keys it can address)
  unsigned long long* stamp;   // lab: FB2_STAMP builds record per-CTA phase times (globaltimer ns) here
};
#ifdef FB2_STAMP
#define FB2_ST(k) do { if (threadIdx.x == 0) { unsigned long long t_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_)); p.stamp[blockIdx.x * 8 + (k)] = t_; } } while (0)
#else
#define FB2_ST(k) do { } while (0)
#endif

template <int NW, int R, bool ILV>
__global__ void __launch_bounds__(NW * 32, 1) fb2_kernel(const P p) {
  extern __shared__ __align__(128) uint8_t smem[];
  float* acc_s = reinterpret_cast<float*>(smem);                     // NACC floats (+ flag)
  int* flag = reinterpret_cast<int*>(smem + NACC * 4);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  uint8_t* wbase = smem + 4352 + warp * (R * CHUNK);
  const uint32_t sbase = sa(wbase);
  const int G = gridDim.x, c = blockIdx.x;
  constexpr int PDBG = 80;   // attnx J: _FB2_CFG's dbg as a compile-time constant (lab ablation branches gone)
  const float lag = (PDBG & 16) ? 8.f : 0.f;   // rescale only when a row max grows by > lag (P <= 2^lag in f16)
  FB2_ST(0);
  unsigned gen;   // workspace generation (ticket[1]), used only at the merge; volatile keeps the load here
  asm volatile("ld.relaxed.gpu.u32 %0, [%1];" : "=r"(gen) : "l"(p.ticket + 1));
  if (c != 0) for (int i = tid; i < NACC; i += NW * 32) acc_s[i] = 0.f;   // CTA 0 stores the new token's term over all
  const int HQ = 8 * p.HKV;
  uint4 nq = make_uint4(0, 0, 0, 0), nk = nq, nv = nq, ngate = nq;   // thread t < 128: row t / 8, dims 8 (t % 8) ..
  if (tid < 128) {
    const int rho = tid >> 3, d8 = (tid & 7) * 8;
    ngate = *reinterpret_cast<const uint4*>(p.qkv + (HQ + 2 * p.HKV) * 64 + rho * 64 + d8);
    if (c == 0) {
      nq = *reinterpret_cast<const uint4*>(p.qkv + rho * 64 + d8);
      nk = *reinterpret_cast<const uint4*>(p.qkv + HQ * 64 + (rho >> 3) * 64 + d8);
      nv = *reinterpret_cast<const uint4*>(p.qkv + (HQ + p.HKV) * 64 + (rho >> 3) * 64 + d8);
    }
  }
  const float vsc = *p.vs, ksc = *p.ks;
  // q rows first: issued after the K / V flood they would queue behind ~25 MB of gathers (stalls_fb2_b1.txt: 34%)
  uint2 qraw[2][4];
  {
    const int g8_ = lane >> 2, t4_ = lane & 3;
#pragma unroll
    for (int hh = 0; hh < 2; hh++)
#pragma unroll
      for (int c4 = 0; c4 < 4; c4++)
        qraw[hh][c4] = *reinterpret_cast<const uint2*>(p.qkv + (8 * hh + g8_) * 64 + 16 * c4 + 4 * t4_);
  }
  const int T = *p.seq;                 // cached keys before this step's token
  // Key ranges. Contiguous: CTA c owns [c T / G, (c + 1) T / G), warp w its chunks w, w + NW, ... ILV (interleaved):
  // global 16-key chunk j belongs to CTA j % G, so CTA c's i-th chunk of warp w starts at key TK (c + G (w + NW i))
  // whatever T is: the first page-table loads go out together with the seq_lens load instead of after it.
  int clo = 0, chi = T;
  if (!ILV) {   // 32-bit division when it cannot overflow (64-bit division is a ~100-instruction call)
    if (T < (1 << 22)) { clo = (int)((unsigned)c * (unsigned)T / (unsigned)G); chi = (int)((unsigned)(c + 1) * (unsigned)T / (unsigned)G); }
    else { clo = (int)((long long)c * T / G); chi = (int)((long long)(c + 1) * T / G); }
  }
  auto kstart = [&](int i) { return ILV ? TK * (c + G * (warp + NW * i)) : clo + (warp + NW * i) * TK; };
  const long long rowb = (long long)p.HKV * 64;
  // page-table slots of my first R chunks: lane l < 16 holds key l of chunk i
  int sl[R];
  if (ILV) {
#pragma unroll
    for (int i = 0; i < R; i++) {
      const int t = kstart(i) + (lane & 15);
      sl[i] = 0;
      if (t < p.maxt) sl[i] = p.page == 1 ? __ldg(p.pt + t) : __ldg(p.pt + t / p.page) * p.page + t % p.page;
    }
  }
  int nmine;
  if (ILV) {
    const int nchg = (T + TK - 1) / TK, q0 = c + G * warp;
    nmine = q0 < nchg ? (nchg - q0 - 1) / (G * NW) + 1 : 0;
  } else {
    const int nch = (chi - clo + TK - 1) / TK;
    nmine = nch > warp ? (nch - warp + NW - 1) / NW : 0;
  }
  if (T < 0) FB2_ST(6);   // never: keeps the seq load ahead of stamp 1
  FB2_ST(1);
  if (!ILV) {
#pragma unroll
    for (int i = 0; i < R; i++) {
      const int t = clo + (warp + NW * i) * TK + (lane & 15);
      sl[i] = 0;
      if (i < nmine && t < chi) sl[i] = p.page == 1 ? __ldg(p.pt + t) : __ldg(p.pt + t / p.page) * p.page + t % p.page;
    }
  }
  auto issue = [&](int i, int slot_v, int ring) {   // chunk i of mine (keys k0 .. k0 + 15), slot of key (lane & 15)
    const int k0 = kstart(i);
    const int n = min(TK, chi - k0);
    const uint32_t dK = sbase + ring * CHUNK, dV = dK + TK * 128;
    const int cc = lane & 7;
#pragma unroll
    for (int j = 0; j < TK / 4; j++) {
      const int r = 4 * j + (lane >> 3);
      const int s = __shfl_sync(FULLM, slot_v, r);
      const bool live = r < n;
      const long long goff = live ? (long long)s * rowb : 0;
      const uint32_t so = r * 128 + ((cc ^ (r & 7)) << 4);
      cp16(dK + so, p.kc + goff + cc * 16, live ? 16 : 0);
      cp16(dV + so, p.vc + goff + cc * 16, live ? 16 : 0);
    }
  };
#pragma unroll
  for (int i = 0; i < R; i++) {
    if (i < nmine) issue(i, sl[i], i);
    cp_commit();
  }
  FB2_ST(2);
  // Q A-fragments straight from qkv (lib/attn_fdc.py): dims 16c + 4t .. +3 of query rows g (KV head 0), 8 + g (head 1)
  const int g8 = lane >> 2, t4 = lane & 3, r8 = lane & 7, mi = lane >> 3, co = mi & 1;
  const float qk = p.qk_scale * *p.ks;
  uint32_t qa[8][2];
#pragma unroll
  for (int hh = 0; hh < 2; hh++) {
    float x[16];
    float ss = 0.f;
#pragma unroll
    for (int c4 = 0; c4 < 4; c4++) {
      const uint2 u = qraw[hh][c4];
      const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
      const float2 bb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
      x[4 * c4] = a.x; x[4 * c4 + 1] = a.y; x[4 * c4 + 2] = bb.x; x[4 * c4 + 3] = bb.y;
      ss += a.x * a.x + a.y * a.y + bb.x * bb.x + bb.y * bb.y;
    }
    ss += __shfl_xor_sync(FULLM, ss, 1);
    ss += __shfl_xor_sync(FULLM, ss, 2);
    const float inv = rsqrtf(ss * (1.f / 64.f) + p.eps) * qk;   // scores come out in the log2 domain
#pragma unroll
    for (int c4 = 0; c4 < 4; c4++) {
      qa[4 * hh + c4][0] = h2pack(x[4 * c4] * inv, x[4 * c4 + 1] * inv);
      qa[4 * hh + c4][1] = h2pack(x[4 * c4 + 2] * inv, x[4 * c4 + 3] * inv);
    }
  }
  float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f}, acc[2][4][4];
#pragma unroll
  for (int h = 0; h < 2; h++)
#pragma unroll
    for (int mt = 0; mt < 4; mt++)
#pragma unroll
      for (int e = 0; e < 4; e++) acc[h][mt][e] = 0.f;

  for (int i = 0; i < nmine; i++) {
    const int ring = i % R;
    cp_wait<R - 1>();
    __syncwarp();
    if (!(PDBG & 1)) {
      const int n = min(TK, chi - kstart(i));
      const uint32_t st = sbase + ring * CHUNK;
      const int row = r8 + ((mi >> 1) << 3);
      const int swz = row & 7;
      float S[2][4];
      {
        const uint32_t aK = st + row * 128;
        float Sx[2][2][4];   // [KV head][key tile]
#pragma unroll
        for (int hh = 0; hh < 2; hh++)
#pragma unroll
          for (int j = 0; j < 2; j++)
#pragma unroll
            for (int e = 0; e < 4; e++) Sx[hh][j][e] = 0.f;
#pragma unroll
        for (int ks = 0; ks < 4; ks++) {
          uint32_t r[4];  // (keys 0-7, chunk 2ks), (0-7, 2ks+1), (8-15, 2ks), (8-15, 2ks+1)
          ldsm4(aK + (((2 * ks + co) ^ swz) << 4), r[0], r[1], r[2], r[3]);
#pragma unroll
          for (int q = 0; q < 4; q++) {
            const int cq = 2 * ks + (q & 1);
            const uint32_t A0 = cq < 4 ? qa[cq][0] : 0u, A1 = cq < 4 ? 0u : qa[cq][0];
            const uint32_t A2 = cq < 4 ? qa[cq][1] : 0u, A3 = cq < 4 ? 0u : qa[cq][1];
            uint32_t b0_, b1_;
            f8x4_h2(r[q], b0_, b1_);
            mma_f16(Sx[cq >> 2][q >> 1], A0, A1, A2, A3, b0_, b1_);
          }
        }
#pragma unroll
        for (int j = 0; j < 2; j++) {
          S[j][0] = Sx[0][j][0]; S[j][1] = Sx[0][j][1]; S[j][2] = Sx[1][j][2]; S[j][3] = Sx[1][j][3];
        }
      }
      if (n < TK) {
#pragma unroll
        for (int j = 0; j < 2; j++)
#pragma unroll
          for (int e = 0; e < 4; e++)
            if (8 * j + 2 * t4 + (e & 1) >= n) S[j][e] = -INFINITY;
      }
      float mx0 = fmaxf(fmaxf(S[0][0], S[0][1]), fmaxf(S[1][0], S[1][1]));
      float mx1 = fmaxf(fmaxf(S[0][2], S[0][3]), fmaxf(S[1][2], S[1][3]));
      mx0 = fmaxf(mx0, __shfl_xor_sync(FULLM, mx0, 1)); mx0 = fmaxf(mx0, __shfl_xor_sync(FULLM, mx0, 2));
      mx1 = fmaxf(mx1, __shfl_xor_sync(FULLM, mx1, 1)); mx1 = fmaxf(mx1, __shfl_xor_sync(FULLM, mx1, 2));
      const float mn0 = fmaxf(m[0], mx0), mn1 = fmaxf(m[1], mx1);
      if (__any_sync(FULLM, mn0 > m[0] + lag || mn1 > m[1] + lag)) {   // lag: P = 2^(s - m) <= 2^lag stays an exact-range f16
        const float al0 = ex2(m[0] - (mn0 == -INFINITY ? 0.f : mn0));
        const float al1 = ex2(m[1] - (mn1 == -INFINITY ? 0.f : mn1));
        l[0] *= al0; l[1] *= al1;
        const float a00 = __shfl_sync(FULLM, al0, 8 * t4), a01 = __shfl_sync(FULLM, al0, 8 * t4 + 4);
        const float a10 = __shfl_sync(FULLM, al1, 8 * t4), a11 = __shfl_sync(FULLM, al1, 8 * t4 + 4);
#pragma unroll
        for (int mt = 0; mt < 4; mt++) {
          acc[0][mt][0] *= a00; acc[0][mt][1] *= a01; acc[0][mt][2] *= a00; acc[0][mt][3] *= a01;
          acc[1][mt][0] *= a10; acc[1][mt][1] *= a11; acc[1][mt][2] *= a10; acc[1][mt][3] *= a11;
        }
        m[0] = mn0; m[1] = mn1;
      }
      const float mu0 = m[0] == -INFINITY ? 0.f : m[0], mu1 = m[1] == -INFINITY ? 0.f : m[1];
#pragma unroll
      for (int j = 0; j < 2; j++) {
        S[j][0] = ex2(S[j][0] - mu0); S[j][1] = ex2(S[j][1] - mu0);
        S[j][2] = ex2(S[j][2] - mu1); S[j][3] = ex2(S[j][3] - mu1);
        l[0] += S[j][0] + S[j][1]; l[1] += S[j][2] + S[j][3];
      }
      const uint32_t aV = st + TK * 128 + row * 128;
#pragma unroll
      for (int h = 0; h < 2; h++) {
        const uint32_t b0 = h2pack(S[0][2 * h], S[0][2 * h + 1]), b1 = h2pack(S[1][2 * h], S[1][2 * h + 1]);
#pragma unroll
        for (int cp = 0; cp < 2; cp++) {
          uint32_t v4[4];
          ldsm4t(aV + (((4 * h + 2 * cp + co) ^ swz) << 4), v4[0], v4[1], v4[2], v4[3]);
          const uint32_t x0 = __byte_perm(v4[0], 0, 0x3120), x1 = __byte_perm(v4[1], 0, 0x3120);
          const uint32_t x2 = __byte_perm(v4[2], 0, 0x3120), x3 = __byte_perm(v4[3], 0, 0x3120);
          uint32_t a0_, a1_, a2_, a3_, a4_, a5_, a6_, a7_;
          f8x4_h2(x0, a0_, a1_); f8x4_h2(x2, a2_, a3_); f8x4_h2(x1, a4_, a5_); f8x4_h2(x3, a6_, a7_);
          mma_f16(acc[h][2 * cp], a0_, a1_, a2_, a3_, b0, b1);
          mma_f16(acc[h][2 * cp + 1], a4_, a5_, a6_, a7_, b0, b1);
        }
      }
    }
    __syncwarp();   // every lane's ldmatrix of this ring slot is done before it is refilled
    if (i + R < nmine) {   // long contexts only: refill the slot (the page-table load waits here)
      const int t = kstart(i + R) + (lane & 15);
      int s = 0;
      if (t < chi) s = p.page == 1 ? __ldg(p.pt + t) : __ldg(p.pt + t / p.page) * p.page + t % p.page;
      issue(i + R, s, ring);
    }
    cp_commit();
  }
  cp_wait<0>();
  FB2_ST(3);

  // Workspace generations (no re-zeroing of the accumulators on the tail): call g adds into buffer g & 1 and its last
  // CTA reads it, then bumps ticket[1] and resets the arrival count ticket[0]; call g zeroes buffer (g + 1) & 1, which
  // call g - 1 finished reading (kernel boundary) and call g + 1 will use.
  {
    float* other = p.gacc + ((gen + 1) & 1) * NACC;
    for (int e = c * (NW * 32) + tid; e < NACC / 4; e += G * (NW * 32))
      __stcg(reinterpret_cast<float4*>(other + 4 * e), make_float4(0.f, 0.f, 0.f, 0.f));
  }
  float sg[8];   // sigmoid(gate) of row tid / 8, dims 8 (tid % 8) .. (threads < 128; used by the last CTA)
  {
    const __nv_bfloat16* gp = reinterpret_cast<const __nv_bfloat16*>(&ngate);
#pragma unroll
    for (int i = 0; i < 8; i++) sg[i] = 1.f / (1.f + ex2(-__bfloat162float(gp[i]) * 1.4426950408889634f));
  }
  // ---- merge: every warp's (o, l) x 2^m in one absolute frame (QK-norm score bound): each warp stores its scaled
  // partial into its own (now idle) ring; one pass sums the NW partials (+ the new token's term) per element.
  float* mypart = reinterpret_cast<float*>(wbase);
  {
#pragma unroll
    for (int h = 0; h < 2; h++) { l[h] += __shfl_xor_sync(FULLM, l[h], 1); l[h] += __shfl_xor_sync(FULLM, l[h], 2); }
#pragma unroll
    for (int h = 0; h < 2; h++)
#pragma unroll
      for (int qq = 0; qq < 2; qq++) {
        const int r = 8 * h + 2 * t4 + qq;   // acc elements (qq, qq + 2) of every m-tile belong to query row r
        const float mr = __shfl_sync(FULLM, m[h], 4 * (2 * t4 + qq));
        const float f = mr == -INFINITY ? 0.f : ex2(mr);
#pragma unroll
        for (int mt = 0; mt < 4; mt++)
          *reinterpret_cast<float2*>(mypart + r * 64 + 16 * mt + 2 * g8) = make_float2(acc[h][mt][qq] * f, acc[h][mt][qq + 2] * f);
      }
    if (t4 == 0) {
#pragma unroll
      for (int h = 0; h < 2; h++) mypart[1024 + 8 * h + g8] = m[h] == -INFINITY ? 0.f : l[h] * ex2(m[h]);
    }
  }
  if (c == 0 && tid < 128) {
    // the step's new token: RMSNorm k, E4M3 k / v into the cache at cache_loc, its term 2^s v (raw E4M3 units)
    const int rho = tid >> 3, d8 = (tid & 7) * 8, kvh = rho >> 3;
    float q[8], k[8], v[8];
    float sq = 0.f, sk = 0.f;
    {
      const __nv_bfloat162* q2 = reinterpret_cast<const __nv_bfloat162*>(&nq);
      const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&nk);
      const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&nv);
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const float2 a = __bfloat1622float2(q2[i]), b = __bfloat1622float2(k2[i]), cc = __bfloat1622float2(v2[i]);
        q[2 * i] = a.x; q[2 * i + 1] = a.y; k[2 * i] = b.x; k[2 * i + 1] = b.y; v[2 * i] = cc.x; v[2 * i + 1] = cc.y;
      }
    }
#pragma unroll
    for (int i = 0; i < 8; i++) { sq += q[i] * q[i]; sk += k[i] * k[i]; }
#pragma unroll
    for (int o = 1; o < 8; o <<= 1) { sq += __shfl_xor_sync(FULLM, sq, o); sk += __shfl_xor_sync(FULLM, sk, o); }
    const float iq = rsqrtf(sq * (1.f / 64.f) + p.eps), ik = rsqrtf(sk * (1.f / 64.f) + p.eps);
    float dot = 0.f;
    uint32_t k8w[2], v8w[2];
#pragma unroll
    for (int i = 0; i < 8; i += 2) {
      __nv_fp8x2_e4m3 kk(make_float2(k[i] * ik / ksc, k[i + 1] * ik / ksc));
      __nv_fp8x2_e4m3 vv(make_float2(v[i] / vsc, v[i + 1] / vsc));
      const float2 kf = static_cast<float2>(kk), vf = static_cast<float2>(vv);
      dot += q[i] * iq * kf.x * ksc + q[i + 1] * iq * kf.y * ksc;
      v[i] = vf.x; v[i + 1] = vf.y;
      reinterpret_cast<uint16_t*>(k8w)[i >> 1] = kk.__x;
      reinterpret_cast<uint16_t*>(v8w)[i >> 1] = vv.__x;
    }
#pragma unroll
    for (int o = 1; o < 8; o <<= 1) dot += __shfl_xor_sync(FULLM, dot, o);
    if ((rho & 7) == 0) {
      const long long go = (*p.loc * p.HKV + kvh) * 64 + d8;
      *reinterpret_cast<uint2*>(p.kc + go) = make_uint2(k8w[0], k8w[1]);
      *reinterpret_cast<uint2*>(p.vc + go) = make_uint2(v8w[0], v8w[1]);
    }
    const float w = ex2(dot * p.qk_scale);
#pragma unroll
    for (int i = 0; i < 8; i++) acc_s[rho * 64 + d8 + i] = w * v[i];
    if ((tid & 7) == 0) acc_s[1024 + rho] = w;
  }
  __syncthreads();
  FB2_ST(4);
  float* gbuf = p.gacc + (gen & 1) * NACC;
  if (!(PDBG & 2) || c == 0) {
    for (int e = tid; e < NACC / 4; e += NW * 32) {
      float4 x = *reinterpret_cast<const float4*>(acc_s + 4 * e);
#pragma unroll
      for (int w_ = 0; w_ < NW; w_++) {
        const float4 y = *reinterpret_cast<const float4*>(smem + 4352 + w_ * (R * CHUNK) + 16 * e);
        x.x += y.x; x.y += y.y; x.z += y.z; x.w += y.w;
      }
      atomicAdd(reinterpret_cast<float4*>(gbuf + 4 * e), x);
    }
  }
  __syncthreads();   // every thread's red precedes thread 0's release (bar.sync + the atom's cumulative release)
  FB2_ST(6);
  if (tid == 0) {
    unsigned old;
    if (PDBG & 8)   // lab ablation: no ordering at all (unsafe)
      asm volatile("atom.add.relaxed.gpu.u32 %0, [%1], 1;" : "=r"(old) : "l"(p.ticket) : "memory");
    else
      asm volatile("atom.add.acq_rel.gpu.u32 %0, [%1], 1;" : "=r"(old) : "l"(p.ticket) : "memory");
    *flag = old == (unsigned)(G - 1);
    if (old == (unsigned)(G - 1)) { p.ticket[0] = 0u; p.ticket[1] = gen + 1; }   // every CTA has arrived
  }
  __syncthreads();   // thread 0's acquire covers the CTA's reads below
  FB2_ST(5);
  if (*flag && tid < 128) {
    const int rho = tid >> 3, d8 = (tid & 7) * 8;
    const float L = __ldcg(gbuf + 1024 + rho);
    const float4 oa = __ldcg(reinterpret_cast<const float4*>(gbuf + rho * 64 + d8));
    const float4 ob = __ldcg(reinterpret_cast<const float4*>(gbuf + rho * 64 + d8 + 4));
    float o[8] = {oa.x, oa.y, oa.z, oa.w, ob.x, ob.y, ob.z, ob.w};
    const float sc = vsc / L;
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 8; i++) { o[i] *= sc; ss += o[i] * o[i]; }
#pragma unroll
    for (int o_ = 1; o_ < 8; o_ <<= 1) ss += __shfl_xor_sync(FULLM, ss, o_);
    const float inv = rsqrtf(ss * (1.f / 64.f) + p.eps);
    uint32_t ow[4];
#pragma unroll
    for (int i = 0; i < 8; i += 2) {
      const __nv_bfloat162 r2 = __floats2bfloat162_rn(o[i] * inv * sg[i], o[i + 1] * inv * sg[i + 1]);
      ow[i >> 1] = *reinterpret_cast<const uint32_t*>(&r2);
    }
    *reinterpret_cast<uint4*>(p.out + rho * 64 + d8) = make_uint4(ow[0], ow[1], ow[2], ow[3]);
    FB2_ST(7);
  }
}

template <int NW, int R, bool ILV>
void launch_t(const P& p, int grid) {
  auto kern = fb2_kernel<NW, R, ILV>;
  const int smem = 4352 + NW * R * CHUNK;
  static bool attr = false;
  if (!attr) { cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); attr = true; }
  kern<<<grid, NW * 32, smem, at::cuda::getCurrentCUDAStream()>>>(p);
}
}  // namespace fb2

void fb2_decode(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq,
                torch::Tensor ks, torch::Tensor vs, torch::Tensor loc, torch::Tensor out, torch::Tensor gacc,
                torch::Tensor ticket, int64_t hkv, int64_t page, double qk_scale, double eps, int64_t nw, int64_t r,
                int64_t grid, int64_t dbg, torch::Tensor stamp) {
  fb2::P p;
  p.qkv = (const __nv_bfloat16*)qkv.data_ptr(); p.kc = (uint8_t*)kc.data_ptr(); p.vc = (uint8_t*)vc.data_ptr();
  p.pt = (const int*)pt.data_ptr(); p.seq = (const int*)seq.data_ptr(); p.ks = (const float*)ks.data_ptr();
  p.vs = (const float*)vs.data_ptr(); p.loc = (const long long*)loc.data_ptr(); p.out = (__nv_bfloat16*)out.data_ptr();
  p.gacc = (float*)gacc.data_ptr(); p.ticket = (unsigned*)ticket.data_ptr();
  p.stamp = (unsigned long long*)stamp.data_ptr();
  p.HKV = (int)hkv; p.page = (int)page; p.dbg = (int)dbg; p.qk_scale = (float)qk_scale; p.eps = (float)eps;
  p.maxt = (int)std::min<int64_t>(pt.size(-1) * page, (int64_t)1 << 30);
  const bool ilv = dbg & 64;
#define FB2_L(W, N) if (nw == W && r == N) { if (ilv) fb2::launch_t<W, N, true>(p, (int)grid); else fb2::launch_t<W, N, false>(p, (int)grid); return; }
  FB2_L(12, 4) FB2_L(8, 6) FB2_L(16, 3)
#undef FB2_L
  TORCH_CHECK(false, "fb2_decode: unsupported (nw, r)");
}
"""

_FB2_DECL = ("void fb2_decode(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq, "
             "torch::Tensor ks, torch::Tensor vs, torch::Tensor loc, torch::Tensor out, torch::Tensor gacc, "
             "torch::Tensor ticket, int64_t hkv, int64_t page, double qk_scale, double eps, int64_t nw, int64_t r, "
             "int64_t grid, int64_t dbg, torch::Tensor stamp);")
_FB2_EXT = None
_FB2_WS = {}
_FB2_STAMP = bool(os.environ.get("FB2_STAMP"))   # lab: per-CTA phase stamps into _FB2_WS[dev][2] ([grid, 8] int64)
_FB2_CFG = (12, 4, 0, 80)   # (warps per CTA, ring chunks per warp, grid (0 = one CTA per SM), dbg: 1 loads only, 2 one CTA
# reduces, 8 relaxed ticket (lab ablations, wrong / unsafe); 16 lagged rescale, 64 interleaved chunks (default both)


def _fb2_ext():
    global _FB2_EXT
    if _FB2_EXT is None:
        from torch.utils.cpp_extension import load_inline
        _FB2_EXT = load_inline(name="okc_attn_fb2_v12j" + ("_st" if _FB2_STAMP else ""), cpp_sources=_FB2_DECL, cuda_sources=_FB2_SRC,
                               functions=["fb2_decode"], extra_cflags=["-Dfb2=fb2j", "-Dfb2_decode=fb2j_decode"],
                               extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-Xptxas", "-v", "-Xcompiler", "-fno-gnu-unique", "-Dfb2=fb2j", "-Dfb2_decode=fb2j_decode"]
                               + (["-DFB2_STAMP"] if _FB2_STAMP else []),
                               verbose=bool(os.environ.get("FB2_VERBOSE")))
    return _FB2_EXT


def full_decode_b1(qkv, cache_loc, seq_lens, page_table, k_cache, v_cache, k_scale, v_scale, num_q_heads, num_kv_heads,
                   page_size, sm_scale, qk_scale_factor, eps=1e-5, cfg=None):
    """Full-layer decode, batch 1, q_len 1, no RoPE. Returns bf16 [1, 1, Hq * 64], or None if out of scope."""
    if not (qkv.is_cuda and seq_lens.shape[0] == 1 and num_q_heads == 16 and num_kv_heads == 2
            and qkv.shape[-1] == (2 * num_q_heads + 2 * num_kv_heads) * 64 and qkv.numel() == qkv.shape[-1]):
        return None
    # Absolute-frame merge: every score |s| <= B (log2 units) because q and the cached k are RMSNorm'ed (weightless,
    # eps > 0: ||x|| <= sqrt(64)) and E4M3 rounding grows |k| by <= 2^-4. Partials 2^s * v stay finite fp32 while
    # B + log2(keys) + log2(448) < 127; keep a wide margin.
    scale_log2 = sm_scale * qk_scale_factor * math.log2(math.e)
    bound = 8.0 * 8.0 * 1.0625 * abs(scale_log2)
    if not (eps > 0 and bound < 80.0):
        return None
    nw, r, grid, dbg = cfg or _FB2_CFG
    dev = qkv.device
    if grid <= 0:
        grid = torch.cuda.get_device_properties(dev).multi_processor_count
    key = (dev, grid)   # the arrival count compares against the grid size
    ws = _FB2_WS.get(key)
    if ws is None:   # two accumulator buffers + [arrivals, generation] (see the kernel): self-maintaining
        ws = _FB2_WS[key] = (torch.zeros(2 * (16 * 64 + 16), dtype=torch.float32, device=dev),
                             torch.zeros(2, dtype=torch.int32, device=dev),
                             torch.zeros((1024, 8), dtype=torch.int64, device=dev))
    out = torch.empty((1, 1, num_q_heads * 64), dtype=torch.bfloat16, device=dev)
    _fb2_ext().fb2_decode(qkv.reshape(-1), k_cache.view(torch.uint8), v_cache.view(torch.uint8), page_table, seq_lens,
                          k_scale, v_scale, cache_loc, out, ws[0], ws[1], num_kv_heads, page_size, float(scale_log2),
                          float(eps), nw, r, grid, dbg, ws[2])
    return out
# ---- end lib/attn_fb2.py ----
# ---- begin lib/attn_fbb.py (bundled from okc/lib) ----
"""Full-layer DECODE at batch >= 2 in one kernel: lib/attn_fb2.py's skeleton over the concatenated requests (attn lane,
Oct 26; BEAM.md family A11 "batched fb2").

Used by: muse_attention_decode (full decode b16 / b32), and muse_decode_layer through lib/attn_decode.py.
Scope: 2 <= batch <= 64, q_len 1, 16 query heads, 2 KV heads, head_dim 64, full attention (no window, no RoPE), FP8
E4M3 paged cache (any page size), sm_90, QK-norm score bound small enough for the absolute frame. Else returns None.

Why (muse_attention_decode/lab/prof/fb2_scale.txt): fb2 at batch 1 on the byte volume of the agentic b16 / b32 inputs
runs 92.2 / 172.8 raw us vs the scored lib path (fd + combine / fdb) 100.1 / 178.9.

Design: request r has C_r = ceil(T_r / 16) 16-key chunks; the chunks of all requests are concatenated (prefix sums
from seq_lens, computed by every CTA). CTA c owns chunks [c C / G, (c + 1) C / G); warp w takes chunks w, w + NW, ...
of that range into its private R-chunk ring (fb2's loader and f16 mma.sync consumer). A warp that crosses a request
boundary flushes its (o, l) x 2^m for the old request straight into the request's fp32 accumulator (absolute frame:
partials simply add; red.global.add) and loads the new request's q fragments from a per-CTA smem table (filled before
the main loop; requests beyond QMAX fall back to global loads). At the end, the warps holding the CTA's last request
merge in smem (one red.add per element per CTA). Every CTA whose range meets request r takes r's ticket (target =
number of such CTAs, computed from the prefix sums); the last arriver adds the step's new token (RMSNorm k, E4M3
k / v written to the cache at cache_loc[r]), norm-gates, writes out[r] and re-zeroes r's accumulator and ticket.
"""
import math
import os

import torch

_FBB_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <stdint.h>

namespace fbb {
constexpr unsigned FULLM = 0xffffffffu;
constexpr int TK = 16;                 // keys per chunk
constexpr int CHUNK = TK * 256;        // K rows then V rows, 128 B each, 16 B pieces XOR-swizzled by row
constexpr int NACC = 16 * 64 + 16;     // o [16 rows][64] + l [16]
constexpr int BMAX = 64;
constexpr int QMAX = 4;                // q-fragment table entries (requests per CTA range served from smem)
constexpr int OFF_Q = 1024;            // smem: [0, 1024) prefix sums / lengths / targets / flags; q table; rings
constexpr int OFF_G = OFF_Q + QMAX * 2048;   // gate rows (bf16 [16][64]) of the q table's requests
constexpr int OFF_RING = OFF_G + QMAX * 2048;

__device__ __forceinline__ uint32_t sa(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ float ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ void cp16(uint32_t dst, const void* src, int bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(bytes) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }
__device__ __forceinline__ void ldsm4(uint32_t a, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
__device__ __forceinline__ void ldsm4t(uint32_t a, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
__device__ __forceinline__ void mma_f16(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void f8x4_h2(uint32_t x, uint32_t& a, uint32_t& b) {   // bytes 0-1 -> a, 2-3 -> b
  asm("{\n\t.reg .b16 l, h;\n\tmov.b32 {l, h}, %2;\n\tcvt.rn.f16x2.e4m3x2 %0, l;\n\tcvt.rn.f16x2.e4m3x2 %1, h;\n\t}"
      : "=r"(a), "=r"(b) : "r"(x));
}
__device__ __forceinline__ uint32_t h2pack(float lo, float hi) {
  __half2 h = __floats2half2_rn(lo, hi); return *reinterpret_cast<uint32_t*>(&h);
}

struct P {
  const __nv_bfloat16* qkv; uint8_t* kc; uint8_t* vc; const int* pt; const int* seq; const float* ks; const float* vs;
  const long long* loc; __nv_bfloat16* out; float* gacc; unsigned* tick;
  int B, HKV, page, pts, dbg; float qk_scale, eps;
  unsigned long long* stamp;   // lab: FBB_STAMP builds record per-CTA phase times (globaltimer ns) here
};
#ifdef FBB_STAMP
#define FBB_ST(k) do { if (threadIdx.x == 0) { unsigned long long t_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_)); p.stamp[blockIdx.x * 8 + (k)] = t_; } } while (0)
#else
#define FBB_ST(k) do { } while (0)
#endif

// q of request r as the m16n8k16 A fragments of this lane (rows g (KV head 0) / 8 + g (head 1), RMSNorm'ed, x qk)
__device__ __forceinline__ void q_raw(const __nv_bfloat16* row, int lane, uint2 (&qr)[2][4]) {
  const int g8 = lane >> 2, t4 = lane & 3;
#pragma unroll
  for (int hh = 0; hh < 2; hh++)
#pragma unroll
    for (int c4 = 0; c4 < 4; c4++)
      qr[hh][c4] = *reinterpret_cast<const uint2*>(row + (8 * hh + g8) * 64 + 16 * c4 + 4 * t4);
}
__device__ __forceinline__ void q_frag(const uint2 (&qr)[2][4], float qk, float eps, uint32_t (&qa)[8][2]) {
#pragma unroll
  for (int hh = 0; hh < 2; hh++) {
    float x[16];
    float ss = 0.f;
#pragma unroll
    for (int c4 = 0; c4 < 4; c4++) {
      const uint2 u = qr[hh][c4];
      const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
      const float2 bb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
      x[4 * c4] = a.x; x[4 * c4 + 1] = a.y; x[4 * c4 + 2] = bb.x; x[4 * c4 + 3] = bb.y;
      ss += a.x * a.x + a.y * a.y + bb.x * bb.x + bb.y * bb.y;
    }
    ss += __shfl_xor_sync(FULLM, ss, 1);
    ss += __shfl_xor_sync(FULLM, ss, 2);
    const float inv = rsqrtf(ss * (1.f / 64.f) + eps) * qk;   // scores come out in the log2 domain
#pragma unroll
    for (int c4 = 0; c4 < 4; c4++) {
      qa[4 * hh + c4][0] = h2pack(x[4 * c4] * inv, x[4 * c4 + 1] * inv);
      qa[4 * hh + c4][1] = h2pack(x[4 * c4 + 2] * inv, x[4 * c4 + 3] * inv);
    }
  }
}

template <int NW, int R>
__global__ void __launch_bounds__(NW * 32, 1) fbb_kernel(const P p) {
  extern __shared__ __align__(128) uint8_t smem[];
  int* Cs = reinterpret_cast<int*>(smem);          // [BMAX + 1] chunk prefix sums
  int* Ts = Cs + 80;                               // [BMAX] cached keys per request
  int* tgt = Cs + 144;                             // [BMAX] ticket targets
  unsigned* msk = reinterpret_cast<unsigned*>(Cs + 208);   // [0..1] participation, [2..3] won, [4..5] new-token owner
  int* wfl = Cs + 216;                             // [NW] warp holds a partial of the CTA's last request
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  uint8_t* wbase = smem + OFF_RING + warp * (R * CHUNK);
  const uint32_t sbase = sa(wbase);
  const int G = gridDim.x, c = blockIdx.x, B = p.B;
  const int HQ = 8 * p.HKV;
  const int W = (2 * HQ + 2 * p.HKV) * 64;   // qkv row: q | k | v | gate
  constexpr int PDBG = 16;   // attnx J: _FBB_CFG's dbg as a compile-time constant
  const float lag = (PDBG & 16) ? 8.f : 0.f;
  FBB_ST(0);
  if (warp == 0) {   // prefix sums of chunk counts (lane l: requests 2l, 2l + 1)
    const int r0 = 2 * lane, r1 = 2 * lane + 1;
    const int t0 = r0 < B ? p.seq[r0] : 0, t1 = r1 < B ? p.seq[r1] : 0;
    const int n0 = (t0 + TK - 1) / TK, n1 = (t1 + TK - 1) / TK;
    int s = n0 + n1;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) { const int y = __shfl_up_sync(FULLM, s, o); if (lane >= o) s += y; }
    if (r0 < B) { Cs[r0 + 1] = s - n1; Ts[r0] = t0; }
    if (r1 < B) { Cs[r1 + 1] = s; Ts[r1] = t1; }
    if (lane == 0) Cs[0] = 0;
    if (lane < 6) msk[lane] = 0u;
  }
  __syncthreads();
  FBB_ST(1);
  const int C = Cs[B];
  const int lo = (int)((unsigned long long)c * C / G), hi = (int)((unsigned long long)(c + 1) * C / G);
  auto cta_of = [&](int x) { return (int)(((unsigned long long)(x + 1) * G - 1) / (unsigned long long)C); };
  auto req_of = [&](int x) {   // largest r with Cs[r] <= x (x a valid chunk)
    int a = 0, b = B - 1;
    while (a < b) { const int m_ = (a + b + 1) >> 1; if (Cs[m_] <= x) a = m_; else b = m_ - 1; }
    return a;
  };
  if (tid < 64) {   // participation + ticket target per request; the CTA of its first chunk adds the new token
    const int r = tid;
    bool part = false, own = false;
    if (r < B) {
      const int a = Cs[r], b = Cs[r + 1];
      if (b > a) { const int f = cta_of(a), l = cta_of(b - 1); tgt[r] = l - f + 1; part = f <= c && c <= l; own = c == f; }
      else { const int o = C == 0 ? 0 : cta_of(min(a, C - 1)); tgt[r] = 1; part = own = c == o; }
    }
    const unsigned bp = __ballot_sync(FULLM, part), bo = __ballot_sync(FULLM, own);
    if (lane == 0) { msk[warp] = bp; msk[4 + warp] = bo; }
  }
  const int rfirst = hi > lo ? req_of(lo) : 0, rlast = hi > lo ? req_of(hi - 1) : -1;
  const int nqt = min(rlast - rfirst + 1, QMAX);
  const float qk = p.qk_scale * *p.ks;
  uint2 qr[2][4];
  if (warp < nqt) q_raw(p.qkv + (long long)(rfirst + warp) * W, lane, qr);   // before the gather flood
  // gate rows of the table's requests -> smem (joins cp.async group 0; read only after the main loop)
  for (int e = tid - 128; e >= 0 && e < nqt * 128; e += NW * 32 - 128) {
    const int qs = e >> 7, pc = e & 127;
    cp16(sa(smem + OFF_G + qs * 2048 + pc * 16), p.qkv + (long long)(rfirst + qs) * W + (HQ + 2 * p.HKV) * 64 + pc * 8, 16);
  }
  const int nch = hi - lo;
  const int nmine = nch > warp ? (nch - warp + NW - 1) / NW : 0;
  // issue cursor: request ri of the next chunk to issue, its first chunk ics, end ice, keys its, page-table row iprow
  int ri = nmine > 0 ? req_of(lo + warp) : 0;
  int ics = Cs[ri], ice = Cs[ri + 1], its = Ts[ri];
  const int* iprow = p.pt + (long long)ri * p.pts;
  auto advance = [&](int x) {
    if (x >= ice) {
      do { ri++; } while (Cs[ri + 1] <= x);
      ics = Cs[ri]; ice = Cs[ri + 1]; its = Ts[ri]; iprow = p.pt + (long long)ri * p.pts;
    }
  };
  auto slot_of = [&](int t) {
    return p.page == 1 ? __ldg(iprow + t) : __ldg(iprow + t / p.page) * p.page + t % p.page;
  };
  int sl[R], nn[R];
#pragma unroll
  for (int i = 0; i < R; i++) {
    sl[i] = 0; nn[i] = 0;
    if (i < nmine) {
      const int x = lo + warp + NW * i;
      advance(x);
      const int k0 = TK * (x - ics);
      nn[i] = min(TK, its - k0);
      if ((lane & 15) < nn[i]) sl[i] = slot_of(k0 + (lane & 15));
    }
  }
  const long long rowb = (long long)p.HKV * 64;
  auto issue = [&](int slot_v, int n, int ring) {
    const uint32_t dK = sbase + ring * CHUNK, dV = dK + TK * 128;
    const int cc = lane & 7;
#pragma unroll
    for (int j = 0; j < TK / 4; j++) {
      const int r = 4 * j + (lane >> 3);
      const int s = __shfl_sync(FULLM, slot_v, r);
      const bool live = r < n;
      const long long goff = live ? (long long)s * rowb : 0;
      const uint32_t so = r * 128 + ((cc ^ (r & 7)) << 4);
      cp16(dK + so, p.kc + goff + cc * 16, live ? 16 : 0);
      cp16(dV + so, p.vc + goff + cc * 16, live ? 16 : 0);
    }
  };
#pragma unroll
  for (int i = 0; i < R; i++) {
    if (i < nmine) issue(sl[i], nn[i], i);
    cp_commit();
  }
  // page-table lookahead: the slot of the next chunk to refill is loaded one refill early, so a refill never waits a
  // DRAM round trip for it (stalls_fbb16: 40% of samples on that wait)
  int psl = 0, pn = 0;
  auto prefetch = [&](int ii) {
    psl = 0; pn = 0;
    if (ii < nmine) {
      const int x = lo + warp + NW * ii;
      advance(x);
      const int k0 = TK * (x - ics);
      pn = min(TK, its - k0);
      if ((lane & 15) < pn) psl = slot_of(k0 + (lane & 15));
    }
  };
  prefetch(R);
  FBB_ST(2);
  if (warp < nqt) {
    uint32_t qa[8][2];
    q_frag(qr, qk, p.eps, qa);
    uint4* qt = reinterpret_cast<uint4*>(smem + OFF_Q + warp * 2048);
#pragma unroll
    for (int j = 0; j < 4; j++) qt[j * 32 + lane] = make_uint4(qa[2 * j][0], qa[2 * j][1], qa[2 * j + 1][0], qa[2 * j + 1][1]);
  }
  __syncthreads();   // q table + new-token owner mask
  if (tid < 128) {   // the step's new token for the requests whose first chunk is mine: cache write + its term
    unsigned long long ow = (unsigned long long)msk[4] | ((unsigned long long)msk[5] << 32);
    const int rho = tid >> 3, d8 = (tid & 7) * 8, kvh = rho >> 3;
    const float vsc = *p.vs, ksc = *p.ks;
    while (ow) {
      const int r = __ffsll((long long)ow) - 1;
      ow &= ow - 1;
      const __nv_bfloat16* row = p.qkv + (long long)r * W;
      const uint4 nq = *reinterpret_cast<const uint4*>(row + rho * 64 + d8);
      const uint4 nk = *reinterpret_cast<const uint4*>(row + HQ * 64 + kvh * 64 + d8);
      const uint4 nv = *reinterpret_cast<const uint4*>(row + (HQ + p.HKV) * 64 + kvh * 64 + d8);
      float q[8], k[8], v[8];
      float sq = 0.f, sk = 0.f;
      {
        const __nv_bfloat162* q2 = reinterpret_cast<const __nv_bfloat162*>(&nq);
        const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&nk);
        const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&nv);
#pragma unroll
        for (int i = 0; i < 4; i++) {
          const float2 a = __bfloat1622float2(q2[i]), b = __bfloat1622float2(k2[i]), cc = __bfloat1622float2(v2[i]);
          q[2 * i] = a.x; q[2 * i + 1] = a.y; k[2 * i] = b.x; k[2 * i + 1] = b.y; v[2 * i] = cc.x; v[2 * i + 1] = cc.y;
        }
      }
#pragma unroll
      for (int i = 0; i < 8; i++) { sq += q[i] * q[i]; sk += k[i] * k[i]; }
#pragma unroll
      for (int o_ = 1; o_ < 8; o_ <<= 1) { sq += __shfl_xor_sync(FULLM, sq, o_); sk += __shfl_xor_sync(FULLM, sk, o_); }
      const float iq = rsqrtf(sq * (1.f / 64.f) + p.eps), ik = rsqrtf(sk * (1.f / 64.f) + p.eps);
      float dot = 0.f;
      uint32_t k8w[2], v8w[2];
#pragma unroll
      for (int i = 0; i < 8; i += 2) {
        __nv_fp8x2_e4m3 kk(make_float2(k[i] * ik / ksc, k[i + 1] * ik / ksc));
        __nv_fp8x2_e4m3 vv(make_float2(v[i] / vsc, v[i + 1] / vsc));
        const float2 kf = static_cast<float2>(kk), vf = static_cast<float2>(vv);
        dot += q[i] * iq * kf.x * ksc + q[i + 1] * iq * kf.y * ksc;
        v[i] = vf.x; v[i + 1] = vf.y;
        reinterpret_cast<uint16_t*>(k8w)[i >> 1] = kk.__x;
        reinterpret_cast<uint16_t*>(v8w)[i >> 1] = vv.__x;
      }
#pragma unroll
      for (int o_ = 1; o_ < 8; o_ <<= 1) dot += __shfl_xor_sync(FULLM, dot, o_);
      if ((rho & 7) == 0) {
        const long long go = (p.loc[r] * p.HKV + kvh) * 64 + d8;
        *reinterpret_cast<uint2*>(p.kc + go) = make_uint2(k8w[0], k8w[1]);
        *reinterpret_cast<uint2*>(p.vc + go) = make_uint2(v8w[0], v8w[1]);
      }
      const float w = ex2(dot * p.qk_scale);
      float* gb = p.gacc + (long long)r * NACC;
      atomicAdd(reinterpret_cast<float4*>(gb + rho * 64 + d8), make_float4(w * v[0], w * v[1], w * v[2], w * v[3]));
      atomicAdd(reinterpret_cast<float4*>(gb + rho * 64 + d8 + 4), make_float4(w * v[4], w * v[5], w * v[6], w * v[7]));
      if ((tid & 7) == 0) atomicAdd(gb + 1024 + rho, w);
    }
  }

  const int g8 = lane >> 2, t4 = lane & 3, r8 = lane & 7, mi = lane >> 3, co = mi & 1;
  float m[2], l[2], acc[2][4][4];
  // (o, l) x 2^m of this warp into dst (row-major [16][64] + l[16]): red.add to global, or plain stores to smem
  auto emit = [&](float* dst, bool glob) {
    float lr[2] = {l[0], l[1]};
#pragma unroll
    for (int h = 0; h < 2; h++) { lr[h] += __shfl_xor_sync(FULLM, lr[h], 1); lr[h] += __shfl_xor_sync(FULLM, lr[h], 2); }
#pragma unroll
    for (int h = 0; h < 2; h++)
#pragma unroll
      for (int qq = 0; qq < 2; qq++) {
        const int r = 8 * h + 2 * t4 + qq;
        const float mr = __shfl_sync(FULLM, m[h], 4 * (2 * t4 + qq));
        const float f = mr == -INFINITY ? 0.f : ex2(mr);
#pragma unroll
        for (int mt = 0; mt < 4; mt++) {
          float2* a = reinterpret_cast<float2*>(dst + r * 64 + 16 * mt + 2 * g8);
          const float2 v = make_float2(acc[h][mt][qq] * f, acc[h][mt][qq + 2] * f);
          if (glob) atomicAdd(a, v); else *a = v;
        }
      }
    if (t4 == 0) {
#pragma unroll
      for (int h = 0; h < 2; h++) {
        const float v = m[h] == -INFINITY ? 0.f : lr[h] * ex2(m[h]);
        if (glob) atomicAdd(dst + 1024 + 8 * h + g8, v); else dst[1024 + 8 * h + g8] = v;
      }
    }
  };
  uint32_t koff[4], voff[4];   // lane-constant ldmatrix offsets inside a ring slot (K rows, then V rows)
  {
    const int row = r8 + ((mi >> 1) << 3), swz = row & 7;
#pragma unroll
    for (int ks = 0; ks < 4; ks++) koff[ks] = row * 128 + (((2 * ks + co) ^ swz) << 4);
#pragma unroll
    for (int j = 0; j < 4; j++) voff[j] = TK * 128 + row * 128 + (((2 * j + co) ^ swz) << 4);
  }
  // Segment loop: one request per segment, so q stays loop-invariant inside the chunk loop (fb2's inner loop).
  int i = 0, rc = nmine > 0 ? req_of(lo + warp) : -1;
  while (i < nmine) {
    {
      const int x0 = lo + warp + NW * i;
      while (Cs[rc + 1] <= x0) rc++;
    }
    const int ccs = Cs[rc], cts = Ts[rc];
    const int iend = min(nmine, (Cs[rc + 1] - lo - warp + NW - 1) / NW);
    uint32_t qa[8][2];
    {
      const int qs = rc - rfirst;
      if (qs < QMAX) {
        const uint4* qt = reinterpret_cast<const uint4*>(smem + OFF_Q + qs * 2048);
#pragma unroll
        for (int j = 0; j < 4; j++) {
          const uint4 u = qt[j * 32 + lane];
          qa[2 * j][0] = u.x; qa[2 * j][1] = u.y; qa[2 * j + 1][0] = u.z; qa[2 * j + 1][1] = u.w;
        }
      } else {
        uint2 q2[2][4];
        q_raw(p.qkv + (long long)rc * W, lane, q2);
        q_frag(q2, qk, p.eps, qa);
      }
    }
    uint32_t qA[8][4];   // block-diagonal A operands (head 0 rows 0-7 for dims < 32, head 1 rows 8-15), zeros explicit
#pragma unroll
    for (int cq = 0; cq < 8; cq++) {
      qA[cq][0] = cq < 4 ? qa[cq][0] : 0u; qA[cq][1] = cq < 4 ? 0u : qa[cq][0];
      qA[cq][2] = cq < 4 ? qa[cq][1] : 0u; qA[cq][3] = cq < 4 ? 0u : qa[cq][1];
    }
    m[0] = m[1] = -INFINITY; l[0] = l[1] = 0.f;
#pragma unroll
    for (int h = 0; h < 2; h++)
#pragma unroll
      for (int mt = 0; mt < 4; mt++)
#pragma unroll
        for (int e = 0; e < 4; e++) acc[h][mt][e] = 0.f;
    int ring = i % R;
    for (; i < iend; i++, ring = ring + 1 == R ? 0 : ring + 1) {
      cp_wait<R - 1>();
      __syncwarp();
      if (!(PDBG & 1)) {
        const int n = min(TK, cts - TK * (lo + warp + NW * i - ccs));
        const uint32_t st = sbase + ring * CHUNK;
        float S[2][4];
        {
          float Sx[2][2][4];   // [KV head][key tile]
#pragma unroll
          for (int hh = 0; hh < 2; hh++)
#pragma unroll
            for (int j = 0; j < 2; j++)
#pragma unroll
              for (int e = 0; e < 4; e++) Sx[hh][j][e] = 0.f;
#pragma unroll
          for (int ks = 0; ks < 4; ks++) {
            uint32_t r[4];
            ldsm4(st + koff[ks], r[0], r[1], r[2], r[3]);
#pragma unroll
            for (int q = 0; q < 4; q++) {
              const int cq = 2 * ks + (q & 1);
              uint32_t b0_, b1_;
              f8x4_h2(r[q], b0_, b1_);
              mma_f16(Sx[cq >> 2][q >> 1], qA[cq][0], qA[cq][1], qA[cq][2], qA[cq][3], b0_, b1_);
            }
          }
#pragma unroll
          for (int j = 0; j < 2; j++) {
            S[j][0] = Sx[0][j][0]; S[j][1] = Sx[0][j][1]; S[j][2] = Sx[1][j][2]; S[j][3] = Sx[1][j][3];
          }
        }
        if (n < TK) {
#pragma unroll
          for (int j = 0; j < 2; j++)
#pragma unroll
            for (int e = 0; e < 4; e++)
              if (8 * j + 2 * t4 + (e & 1) >= n) S[j][e] = -INFINITY;
        }
        float mx0 = fmaxf(fmaxf(S[0][0], S[0][1]), fmaxf(S[1][0], S[1][1]));
        float mx1 = fmaxf(fmaxf(S[0][2], S[0][3]), fmaxf(S[1][2], S[1][3]));
        mx0 = fmaxf(mx0, __shfl_xor_sync(FULLM, mx0, 1)); mx0 = fmaxf(mx0, __shfl_xor_sync(FULLM, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(FULLM, mx1, 1)); mx1 = fmaxf(mx1, __shfl_xor_sync(FULLM, mx1, 2));
        const float mn0 = fmaxf(m[0], mx0), mn1 = fmaxf(m[1], mx1);
        if (__any_sync(FULLM, mn0 > m[0] + lag || mn1 > m[1] + lag)) {
          const float al0 = ex2(m[0] - (mn0 == -INFINITY ? 0.f : mn0));
          const float al1 = ex2(m[1] - (mn1 == -INFINITY ? 0.f : mn1));
          l[0] *= al0; l[1] *= al1;
          const float a00 = __shfl_sync(FULLM, al0, 8 * t4), a01 = __shfl_sync(FULLM, al0, 8 * t4 + 4);
          const float a10 = __shfl_sync(FULLM, al1, 8 * t4), a11 = __shfl_sync(FULLM, al1, 8 * t4 + 4);
#pragma unroll
          for (int mt = 0; mt < 4; mt++) {
            acc[0][mt][0] *= a00; acc[0][mt][1] *= a01; acc[0][mt][2] *= a00; acc[0][mt][3] *= a01;
            acc[1][mt][0] *= a10; acc[1][mt][1] *= a11; acc[1][mt][2] *= a10; acc[1][mt][3] *= a11;
          }
          m[0] = mn0; m[1] = mn1;
        }
        const float mu0 = m[0] == -INFINITY ? 0.f : m[0], mu1 = m[1] == -INFINITY ? 0.f : m[1];
#pragma unroll
        for (int j = 0; j < 2; j++) {
          S[j][0] = ex2(S[j][0] - mu0); S[j][1] = ex2(S[j][1] - mu0);
          S[j][2] = ex2(S[j][2] - mu1); S[j][3] = ex2(S[j][3] - mu1);
          l[0] += S[j][0] + S[j][1]; l[1] += S[j][2] + S[j][3];
        }
#pragma unroll
        for (int h = 0; h < 2; h++) {
          const uint32_t b0 = h2pack(S[0][2 * h], S[0][2 * h + 1]), b1 = h2pack(S[1][2 * h], S[1][2 * h + 1]);
#pragma unroll
          for (int cp = 0; cp < 2; cp++) {
            uint32_t v4[4];
            ldsm4t(st + voff[2 * h + cp], v4[0], v4[1], v4[2], v4[3]);
            const uint32_t x0 = __byte_perm(v4[0], 0, 0x3120), x1 = __byte_perm(v4[1], 0, 0x3120);
            const uint32_t x2 = __byte_perm(v4[2], 0, 0x3120), x3 = __byte_perm(v4[3], 0, 0x3120);
            uint32_t a0_, a1_, a2_, a3_, a4_, a5_, a6_, a7_;
            f8x4_h2(x0, a0_, a1_); f8x4_h2(x2, a2_, a3_); f8x4_h2(x1, a4_, a5_); f8x4_h2(x3, a6_, a7_);
            mma_f16(acc[h][2 * cp], a0_, a1_, a2_, a3_, b0, b1);
            mma_f16(acc[h][2 * cp + 1], a4_, a5_, a6_, a7_, b0, b1);
          }
        }
      }
      __syncwarp();   // every lane's ldmatrix of this ring slot is done before it is refilled
      if (i + R < nmine) {
        issue(psl, pn, ring);
        prefetch(i + R + 1);
      }
      cp_commit();
    }
    if (i < nmine) emit(p.gacc + (long long)rc * NACC, true);   // a request switch follows: flush this one
  }
  cp_wait<0>();
  __syncwarp();
  FBB_ST(3);
  // the CTA's last request merges in smem (each warp's partial in its idle ring); any other final partial goes out
  const bool mine_last = nmine > 0 && rc == rlast;
  if (mine_last) emit(reinterpret_cast<float*>(wbase), false);
  else if (nmine > 0) emit(p.gacc + (long long)rc * NACC, true);
  if (lane == 0) wfl[warp] = mine_last;
  __syncthreads();
  if (rlast >= 0) {
    float* gb = p.gacc + (long long)rlast * NACC;
    for (int e = tid; e < NACC / 4; e += NW * 32) {
      float4 x = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
      for (int w_ = 0; w_ < NW; w_++) {
        if (!wfl[w_]) continue;
        const float4 y = *reinterpret_cast<const float4*>(smem + OFF_RING + w_ * (R * CHUNK) + 16 * e);
        x.x += y.x; x.y += y.y; x.z += y.z; x.w += y.w;
      }
      atomicAdd(reinterpret_cast<float4*>(gb + 4 * e), x);
    }
  }
  FBB_ST(4);
  __syncthreads();   // every thread's red precedes the ticket releases (bar.sync + the atom's cumulative release)
  FBB_ST(6);
  if (tid < 64 && tid < B && ((msk[tid >> 5] >> (tid & 31)) & 1u)) {
    unsigned old;
    asm volatile("atom.add.acq_rel.gpu.u32 %0, [%1], 1;" : "=r"(old) : "l"(p.tick + tid) : "memory");
    if (old == (unsigned)(tgt[tid] - 1)) { p.tick[tid] = 0u; atomicOr(msk + 2 + (tid >> 5), 1u << (tid & 31)); }
  }
  __syncthreads();   // the winners' acquires cover the CTA's reads below
  FBB_ST(5);
  // finalize the won requests, one per 128-thread group in parallel
  unsigned long long won = (unsigned long long)msk[2] | ((unsigned long long)msk[3] << 32);
  const int grp = tid >> 7, ngrp = NW / 4;
  for (int k = 0; won; k++) {
    const int r = __ffsll((long long)won) - 1;
    won &= won - 1;
    if (k % ngrp != grp) continue;
    const int t = tid & 127, rho = t >> 3, d8 = (t & 7) * 8;
    float* gb = p.gacc + (long long)r * NACC;
    const float L = __ldcg(gb + 1024 + rho);
    const float4 oa = __ldcg(reinterpret_cast<const float4*>(gb + rho * 64 + d8));
    const float4 ob = __ldcg(reinterpret_cast<const float4*>(gb + rho * 64 + d8 + 4));
    __stcg(reinterpret_cast<float4*>(gb + rho * 64 + d8), make_float4(0.f, 0.f, 0.f, 0.f));
    __stcg(reinterpret_cast<float4*>(gb + rho * 64 + d8 + 4), make_float4(0.f, 0.f, 0.f, 0.f));
    if ((t & 7) == 0) __stcg(gb + 1024 + rho, 0.f);
    const int qs = r - rfirst;
    const uint4 ng = (qs >= 0 && qs < nqt)
        ? *reinterpret_cast<const uint4*>(smem + OFF_G + qs * 2048 + (rho * 64 + d8) * 2)
        : *reinterpret_cast<const uint4*>(p.qkv + (long long)r * W + (HQ + 2 * p.HKV) * 64 + rho * 64 + d8);
    float o[8] = {oa.x, oa.y, oa.z, oa.w, ob.x, ob.y, ob.z, ob.w};
    const float sc = *p.vs / L;
    float ss = 0.f;
#pragma unroll
    for (int i_ = 0; i_ < 8; i_++) { o[i_] *= sc; ss += o[i_] * o[i_]; }
#pragma unroll
    for (int o_ = 1; o_ < 8; o_ <<= 1) ss += __shfl_xor_sync(FULLM, ss, o_);
    const float inv = rsqrtf(ss * (1.f / 64.f) + p.eps);
    const __nv_bfloat16* gp = reinterpret_cast<const __nv_bfloat16*>(&ng);
    uint32_t ow[4];
#pragma unroll
    for (int i_ = 0; i_ < 8; i_ += 2) {
      const float s0 = 1.f / (1.f + ex2(-__bfloat162float(gp[i_]) * 1.4426950408889634f));
      const float s1 = 1.f / (1.f + ex2(-__bfloat162float(gp[i_ + 1]) * 1.4426950408889634f));
      const __nv_bfloat162 r2 = __floats2bfloat162_rn(o[i_] * inv * s0, o[i_ + 1] * inv * s1);
      ow[i_ >> 1] = *reinterpret_cast<const uint32_t*>(&r2);
    }
    *reinterpret_cast<uint4*>(p.out + (long long)r * HQ * 64 + rho * 64 + d8) = make_uint4(ow[0], ow[1], ow[2], ow[3]);
    FBB_ST(7);
  }
}

template <int NW, int R>
void launch_t(const P& p, int grid) {
  auto kern = fbb_kernel<NW, R>;
  const int smem = OFF_RING + NW * R * CHUNK;
  static bool attr = false;
  if (!attr) { cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); attr = true; }
  kern<<<grid, NW * 32, smem, at::cuda::getCurrentCUDAStream()>>>(p);
}
}  // namespace fbb

void fbb_decode(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq,
                torch::Tensor ks, torch::Tensor vs, torch::Tensor loc, torch::Tensor out, torch::Tensor gacc,
                torch::Tensor tick, int64_t hkv, int64_t page, double qk_scale, double eps, int64_t nw, int64_t r,
                int64_t grid, int64_t dbg, torch::Tensor stamp) {
  fbb::P p;
  p.qkv = (const __nv_bfloat16*)qkv.data_ptr(); p.kc = (uint8_t*)kc.data_ptr(); p.vc = (uint8_t*)vc.data_ptr();
  p.pt = (const int*)pt.data_ptr(); p.seq = (const int*)seq.data_ptr(); p.ks = (const float*)ks.data_ptr();
  p.vs = (const float*)vs.data_ptr(); p.loc = (const long long*)loc.data_ptr(); p.out = (__nv_bfloat16*)out.data_ptr();
  p.gacc = (float*)gacc.data_ptr(); p.tick = (unsigned*)tick.data_ptr();
  p.stamp = (unsigned long long*)stamp.data_ptr();
  p.B = (int)seq.size(0); p.HKV = (int)hkv; p.page = (int)page; p.pts = (int)pt.stride(0); p.dbg = (int)dbg;
  p.qk_scale = (float)qk_scale; p.eps = (float)eps;
#define FBB_L(W, N) if (nw == W && r == N) { fbb::launch_t<W, N>(p, (int)grid); return; }
  FBB_L(12, 4) FBB_L(8, 6)
#undef FBB_L
  TORCH_CHECK(false, "fbb_decode: unsupported (nw, r)");
}
"""

_FBB_DECL = ("void fbb_decode(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq, "
             "torch::Tensor ks, torch::Tensor vs, torch::Tensor loc, torch::Tensor out, torch::Tensor gacc, "
             "torch::Tensor tick, int64_t hkv, int64_t page, double qk_scale, double eps, int64_t nw, int64_t r, "
             "int64_t grid, int64_t dbg, torch::Tensor stamp);")
_FBB_EXT = None
_FBB_WS = {}
_FBB_STAMP = bool(os.environ.get("FBB_STAMP"))   # lab: per-CTA phase stamps into _FBB_WS[dev][2] ([1024, 8] int64)
_FBB_CFG = (12, 4, 0, 16)   # (warps per CTA, ring chunks per warp, grid (0 = one CTA per SM), dbg: 1 loads only
# (wrong output, lab oracle), 16 lagged rescale (default))


def _fbb_ext():
    global _FBB_EXT
    if _FBB_EXT is None:
        from torch.utils.cpp_extension import load_inline
        # lab builds (stamps, FBB_TAG variants) get their own namespace and host symbol: two copies of this extension
        # in one process would otherwise interpose each other's kernel stubs (cudaErrorInvalidValue on launch)
        tag = ("_st" if _FBB_STAMP else "") + os.environ.get("FBB_TAG", "") + "j"
        defs = ([f"-Dfbb=fbb{tag}", f"-Dfbb_decode=fbb_decode{tag}"] if tag else []) + (["-DFBB_STAMP"] if _FBB_STAMP else [])
        _FBB_EXT = load_inline(name="okc_attn_fbb_v4" + tag, cpp_sources=_FBB_DECL, cuda_sources=_FBB_SRC,
                               functions=["fbb_decode"], extra_cflags=defs,
                               extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-Xptxas", "-v", "-Xcompiler", "-fno-gnu-unique"] + defs,
                               verbose=bool(os.environ.get("FBB_VERBOSE")))
    return _FBB_EXT


def full_decode_batched(qkv, cache_loc, seq_lens, page_table, k_cache, v_cache, k_scale, v_scale, num_q_heads,
                        num_kv_heads, page_size, sm_scale, qk_scale_factor, eps=1e-5, cfg=None):
    """Full-layer decode, 2 <= batch <= 64, q_len 1, no RoPE. Returns bf16 [B, 1, Hq * 64], or None if out of scope."""
    B = seq_lens.shape[0]
    if not (qkv.is_cuda and 2 <= B <= 64 and num_q_heads == 16 and num_kv_heads == 2
            and qkv.shape[-1] == (2 * num_q_heads + 2 * num_kv_heads) * 64 and qkv.numel() == B * qkv.shape[-1]
            and page_table.stride(-1) == 1):
        return None
    scale_log2 = sm_scale * qk_scale_factor * math.log2(math.e)
    bound = 8.0 * 8.0 * 1.0625 * abs(scale_log2)   # QK-norm score bound (see lib/attn_fb2.py)
    if not (eps > 0 and bound < 80.0):
        return None
    nw, r, grid, dbg = cfg or _FBB_CFG
    dev = qkv.device
    if grid <= 0:
        grid = torch.cuda.get_device_properties(dev).multi_processor_count
    ws = _FBB_WS.get(dev)
    if ws is None:   # per-request accumulators + tickets, re-zeroed by each request's finalizer (self-maintaining)
        ws = _FBB_WS[dev] = (torch.zeros(64 * (16 * 64 + 16), dtype=torch.float32, device=dev),
                             torch.zeros(64, dtype=torch.int32, device=dev),
                             torch.zeros((1024, 8), dtype=torch.int64, device=dev))
    out = torch.empty((B, 1, num_q_heads * 64), dtype=torch.bfloat16, device=dev)
    _fbb_ext().fbb_decode(qkv.reshape(-1), k_cache.view(torch.uint8), v_cache.view(torch.uint8), page_table, seq_lens,
                          k_scale, v_scale, cache_loc, out, ws[0], ws[1], num_kv_heads, page_size, float(scale_log2),
                          float(eps), nw, r, grid, dbg, ws[2])
    return out
# ---- end lib/attn_fbb.py ----
if "full_decode_batched" not in globals():
    try:
        from attn_fbb import full_decode_batched  # noqa: F401
    except ImportError:
        pass
if "full_decode_b1" not in globals():
    try:
        from attn_fb2 import full_decode_b1  # noqa: F401
    except ImportError:
        pass
if "sliding_verify_slv" not in globals():
    try:
        from attn_slv import sliding_verify_slv  # noqa: F401
    except ImportError:
        pass
if "sliding_attention_decode" not in globals():  # run from lib/ unbundled (self-check): import it
    try:
        from attn_sliding import sliding_attention_decode  # noqa: F401
    except ImportError:
        pass
if "attn_verify_full" not in globals():
    try:
        from attn_verify import attn_verify_full  # noqa: F401
    except ImportError:
        pass

_ATT_EPS = 1e-5
_ATT_LOG2E = 1.4426950408889634
_ATT_FP8 = torch.float8_e4m3fn
_INV_FREQ = {}


def _inv_freq(theta, device):
    """theta^(-2i/64) exactly as the reference computes it (fp32 torch), cached per theta."""
    key = (theta, str(device))
    if key not in _INV_FREQ:
        _INV_FREQ[key] = 1.0 / (theta ** (torch.arange(0, 64, 2, device=device).float() / 64))
    return _INV_FREQ[key]


@triton.jit
def _prologue_kernel(qkv_ptr, pos_ptr, loc_ptr, kc_ptr, vc_ptr, ks_ptr, vs_ptr, inv_ptr, q_out_ptr,
                     HQ: tl.constexpr, HKV: tl.constexpr, ROPE: tl.constexpr, Q_FP8: tl.constexpr,
                     EPS: tl.constexpr, PDL: tl.constexpr = False):
    """One program per new token: per-head RMSNorm of q and k (+ interleaved RoPE), q to q_out
    (bf16 or E4M3, without qk_scale_factor), k / k_scale and v / v_scale as E4M3 into the cache."""
    D: tl.constexpr = 64
    HALF: tl.constexpr = 32
    W: tl.constexpr = (2 * HQ + 2 * HKV) * D
    if PDL:
        tl.extra.cuda.gdc_launch_dependents()  # the attention kernel may launch now; it waits before reading
    t = tl.program_id(0)
    row = qkv_ptr + t.to(tl.int64) * W
    i = tl.arange(0, HALF)
    if ROPE:
        pos = tl.load(pos_ptr + t).to(tl.float32)
        ang = pos * tl.load(inv_ptr + i)
        c = libdevice.cos(ang)[None, :]
        s = libdevice.sin(ang)[None, :]

    hq = tl.arange(0, HQ)
    qe = tl.load(row + hq[:, None] * D + 2 * i[None, :]).to(tl.float32)
    qo = tl.load(row + hq[:, None] * D + 2 * i[None, :] + 1).to(tl.float32)
    r = tl.rsqrt((tl.sum(qe * qe, 1) + tl.sum(qo * qo, 1)) / D + EPS)[:, None]
    qe = qe * r
    qo = qo * r
    if ROPE:
        qe, qo = qe * c - qo * s, qe * s + qo * c
    q_row = q_out_ptr + t.to(tl.int64) * (HQ * D) + hq[:, None] * D + 2 * i[None, :]
    tl.store(q_row, qe.to(q_out_ptr.dtype.element_ty))
    tl.store(q_row + 1, qo.to(q_out_ptr.dtype.element_ty))

    hk = tl.arange(0, HKV)
    kb = row + HQ * D
    ke = tl.load(kb + hk[:, None] * D + 2 * i[None, :]).to(tl.float32)
    ko = tl.load(kb + hk[:, None] * D + 2 * i[None, :] + 1).to(tl.float32)
    r = tl.rsqrt((tl.sum(ke * ke, 1) + tl.sum(ko * ko, 1)) / D + EPS)[:, None]
    ke = ke * r
    ko = ko * r
    if ROPE:
        ke, ko = ke * c - ko * s, ke * s + ko * c
    ks = tl.load(ks_ptr)
    vs = tl.load(vs_ptr)
    loc = tl.load(loc_ptr + t).to(tl.int64)
    k_row = kc_ptr + loc * (HKV * D) + hk[:, None] * D + 2 * i[None, :]
    tl.store(k_row, (ke / ks).to(kc_ptr.dtype.element_ty))
    tl.store(k_row + 1, (ko / ks).to(kc_ptr.dtype.element_ty))

    d = tl.arange(0, D)
    v = tl.load(row + (HQ + HKV) * D + hk[:, None] * D + d[None, :]).to(tl.float32)
    tl.store(vc_ptr + loc * (HKV * D) + hk[:, None] * D + d[None, :], (v / vs).to(vc_ptr.dtype.element_ty))


@triton.jit
def _vblock(q, kc_ptr, vc_ptr, pt_row, n0, end, seq, p_row, h, d, m_i, l_i, acc, qk_scale,
            HKV: tl.constexpr, PAGE: tl.constexpr, WINDOW: tl.constexpr, BN: tl.constexpr,
            MASK: tl.constexpr, LAZY: tl.constexpr, MF: tl.constexpr = False):
    """One key block for the verify path (fp8 q.k, fp16 p.v). MASK=False: every key is visible to
    every row (no causal or window edge in the block). LAZY: keep the running max unless some row's
    grows by more than 2^8 (exact: the final division uses the matching sums)."""
    D: tl.constexpr = 64
    t = n0 + tl.arange(0, BN)
    if MASK:
        t_ok = t < end
    if PAGE == 1:
        if MASK:
            slot = tl.load(pt_row + t, mask=t_ok, other=0)
        else:
            slot = tl.load(pt_row + t)
    else:
        if MASK:
            slot = tl.load(pt_row + t // PAGE, mask=t_ok, other=0) * PAGE + t % PAGE
        else:
            slot = tl.load(pt_row + t // PAGE) * PAGE + t % PAGE
    base = (slot * HKV + h) * D
    if MASK:
        kT = tl.load(kc_ptr + base[None, :] + d[:, None], mask=t_ok[None, :], other=0.0)
        v = tl.load(vc_ptr + base[:, None] + d[None, :], mask=t_ok[:, None], other=0.0)
    else:
        kT = tl.load(kc_ptr + base[None, :] + d[:, None])
        v = tl.load(vc_ptr + base[:, None] + d[None, :])
    sc = tl.dot(q, kT) * qk_scale
    if MASK:
        vis = t_ok[None, :] & (t[None, :] <= p_row[:, None])
        if WINDOW > 0:
            vis = vis & (t[None, :] > p_row[:, None] - WINDOW)
        sc = tl.where(vis, sc, float("-inf"))
    if MF:  # max-free (QK-norm bounds |s|; caller-gated): P = 2^s in bf16, sums in fp32, m stays 0
        p = tl.exp2(sc)
        acc = acc + tl.dot(p.to(tl.bfloat16), v.to(tl.bfloat16))
        l_i = l_i + tl.sum(p, 1)
        return m_i, l_i, acc
    m_blk = tl.max(sc, 1)
    if LAZY:
        if tl.max(tl.where(m_blk > m_i, m_blk - m_i, 0.0), 0) > 8.0:  # -inf - -inf would be NaN
            m_new = tl.maximum(m_i, m_blk)
            m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
            alpha = tl.exp2(m_i - m_safe)
            acc = acc * alpha[:, None]
            l_i = l_i * alpha
            m_i = m_new
        m_safe = tl.where(m_i == float("-inf"), 0.0, m_i)
        p = tl.exp2(sc - m_safe[:, None])
        acc = acc + tl.dot(p.to(tl.float16), v.to(tl.float16))
        l_i = l_i + tl.sum(p, 1)
    else:
        m_new = tl.maximum(m_i, m_blk)
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        p = tl.exp2(sc - m_safe[:, None])
        alpha = tl.exp2(m_i - m_safe)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), v.to(tl.float16))
        l_i = l_i * alpha + tl.sum(p, 1)
        m_i = m_new
    return m_i, l_i, acc


@triton.jit
def _att_prefetch(ptrs, mask):
    """prefetch.global.L2 of each (64-byte) row at ptrs where mask (both 32-byte sectors)."""
    tl.inline_asm_elementwise(
        "{ .reg .pred p; setp.ne.b32 p, $2, 0; @p prefetch.global.L2 [$1]; @p prefetch.global.L2 [$1+32]; mov.u32 $0, 0; }",
        "=r,l,r", [ptrs, mask.to(tl.int32)], dtype=tl.int32, is_pure=False, pack=1)


@triton.jit
def _attn_verify_kernel(q_ptr, kc_ptr, vc_ptr, pt_ptr, seq_ptr, ks_ptr, vs_ptr, o_ptr, m_ptr, l_ptr,
                        pt_stride, S, scale_log2,
                        L: tl.constexpr, G: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr,
                        PAGE: tl.constexpr, WINDOW: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
                        LAZY: tl.constexpr, PDL: tl.constexpr = False, PREF: tl.constexpr = 0,
                        ONE: tl.constexpr = False, MF: tl.constexpr = False):
    """Split-KV for any q_len with the masks peeled: blocks wholly inside [every row's window start,
    seq] run unmasked; only the edges pay for masking. PREF (with PDL): before waiting on the prologue,
    prefetch into L2 the page-table slots and cached K/V rows (keys < seq) of the first PREF blocks."""
    D: tl.constexpr = 64
    b = tl.program_id(0)
    h = tl.program_id(1)
    s = tl.program_id(2)
    seq = tl.load(seq_ptr + b)
    hi = seq + L
    if WINDOW > 0:
        lo = tl.maximum(seq - WINDOW + 1, 0)
        clean_lo = tl.maximum(seq + L - WINDOW, 0)  # visible to every row from here on
    else:
        lo = seq * 0
        clean_lo = lo
    chunk = tl.cdiv(tl.cdiv(hi - lo, S), BN) * BN
    start = lo + s * chunk
    end = tl.minimum(start + chunk, hi)
    clean_hi = tl.minimum(end, seq + 1)  # keys <= seq are visible to every row
    u0 = tl.minimum(tl.maximum(start + tl.cdiv(tl.maximum(clean_lo - start, 0), BN) * BN, start), end)
    u1 = tl.maximum(u0 + tl.maximum(clean_hi - u0, 0) // BN * BN, u0)

    rows = tl.arange(0, BM)
    j = rows // G
    g = rows % G
    row_ok = rows < L * G
    d = tl.arange(0, D)
    if PDL:
        if PREF > 0:
            pt_row0 = pt_ptr + b.to(tl.int64) * pt_stride
            tp = start + tl.arange(0, PREF * BN)
            okp = tp < tl.minimum(end, seq)  # cached keys only: the new rows are written by the prologue
            if PAGE == 1:
                slp = tl.load(pt_row0 + tp, mask=okp, other=0)
            else:
                slp = tl.load(pt_row0 + tp // PAGE, mask=okp, other=0) * PAGE + tp % PAGE
            offp = (slp.to(tl.int64) * HKV + h) * D
            _att_prefetch(kc_ptr + offp, okp)
            _att_prefetch(vc_ptr + offp, okp)
        tl.extra.cuda.gdc_wait()  # q and this step's cache rows come from the prologue
    q = tl.load(q_ptr + ((b * L + j) * HQ + h * G + g).to(tl.int64)[:, None] * D + d[None, :],
                mask=row_ok[:, None], other=0.0)
    p_row = seq + j
    qk_scale = scale_log2 * tl.load(ks_ptr)
    m_i = tl.full((BM,), 0.0 if MF else float("-inf"), tl.float32)
    l_i = tl.zeros((BM,), tl.float32)
    acc = tl.zeros((BM, D), tl.float32)
    pt_row = pt_ptr + b.to(tl.int64) * pt_stride
    if ONE:  # one masked loop: Triton pipelines the page-table -> K/V chain across every block (short ranges)
        for n0 in range(start, end, BN):
            m_i, l_i, acc = _vblock(q, kc_ptr, vc_ptr, pt_row, n0, end, seq, p_row, h, d, m_i, l_i, acc, qk_scale,
                                    HKV, PAGE, WINDOW, BN, True, LAZY, MF)
    else:
        for n0 in range(start, u0, BN):
            m_i, l_i, acc = _vblock(q, kc_ptr, vc_ptr, pt_row, n0, end, seq, p_row, h, d, m_i, l_i, acc, qk_scale,
                                    HKV, PAGE, WINDOW, BN, True, LAZY, MF)
        for n0 in range(u0, u1, BN):
            m_i, l_i, acc = _vblock(q, kc_ptr, vc_ptr, pt_row, n0, end, seq, p_row, h, d, m_i, l_i, acc, qk_scale,
                                    HKV, PAGE, WINDOW, BN, False, LAZY, MF)
        for n0 in range(u1, end, BN):
            m_i, l_i, acc = _vblock(q, kc_ptr, vc_ptr, pt_row, n0, end, seq, p_row, h, d, m_i, l_i, acc, qk_scale,
                                    HKV, PAGE, WINDOW, BN, True, LAZY, MF)
    if PDL:
        tl.extra.cuda.gdc_launch_dependents()
    part = ((b * HKV + h) * S + s).to(tl.int64) * BM + rows
    tl.store(o_ptr + part[:, None] * D + d[None, :], acc * tl.load(vs_ptr))
    tl.store(m_ptr + part, m_i)
    tl.store(l_ptr + part, l_i)


@triton.jit
def _vq_block(q, kc_ptr, vc_ptr, pt_row, n0, end, p_row, h, d, m_i, l_i, acc, qk_scale,
              HKV: tl.constexpr, PAGE: tl.constexpr, BN: tl.constexpr, MASK: tl.constexpr):
    """One key block of _attn_vq_kernel. m_i is the row max in raw q.k units (qk_scale > 0), so the scale and the shift
    are one FMA per score; p = 2^x in f16 for the f16 P.V."""
    D: tl.constexpr = 64
    t = n0 + tl.arange(0, BN)
    t_ok = t < end
    if PAGE == 1:
        if MASK:
            slot = tl.load(pt_row + t, mask=t_ok, other=0)
        else:
            slot = tl.load(pt_row + t)
    else:
        if MASK:
            slot = tl.load(pt_row + t // PAGE, mask=t_ok, other=0) * PAGE + t % PAGE
        else:
            slot = tl.load(pt_row + t // PAGE) * PAGE + t % PAGE
    base = (slot * HKV + h) * D
    if MASK:
        kT = tl.load(kc_ptr + base[None, :] + d[:, None], mask=t_ok[None, :], other=0.0)
        v = tl.load(vc_ptr + base[:, None] + d[None, :], mask=t_ok[:, None], other=0.0)
    else:
        kT = tl.load(kc_ptr + base[None, :] + d[:, None])
        v = tl.load(vc_ptr + base[:, None] + d[None, :])
    sc = tl.dot(q, kT)
    if MASK:
        sc = tl.where(t_ok[None, :] & (t[None, :] <= p_row[:, None]), sc, float("-inf"))
    m_new = tl.maximum(m_i, tl.max(sc, 1))
    m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
    p = tl.exp2(sc * qk_scale - (m_safe * qk_scale)[:, None])
    alpha = tl.exp2((m_i - m_safe) * qk_scale)
    acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), v.to(tl.float16))
    l_i = l_i * alpha + tl.sum(p, 1)
    return m_new, l_i, acc


@triton.jit
def _attn_vq_kernel(qkv_ptr, loc_ptr, kc_ptr, vc_ptr, pt_ptr, seq_ptr, ks_ptr, vs_ptr, o_ptr, m_ptr, l_ptr,
                    pt_stride, S, scale_log2,
                    L: tl.constexpr, G: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr,
                    PAGE: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, EPS: tl.constexpr):
    """Full-layer verify with the prologue folded in (attnx lane A), program (request, KV head, split): the program
    builds its head's E4M3 queries from qkv (RMSNorm; qk_scale_factor stays in scale_log2, as the prologue did); each
    program whose range reaches the new rows first writes this head's new K/V (E4M3) into the cache (identical bytes
    when two programs do), then a CTA barrier, then reads them back like cached rows. Partials: f16 o / l (times
    v_scale), m in scaled log2 units, l; merged by _combine_h_kernel.
    (A variant that built q inside the loop under `if n0 == u0` to issue the K/V pipeline first was miscompiled by
    Triton 3.8 at >= ~40 blocks per program: NaN / wrong output at ctx 300K-1M. Do not reintroduce.)"""
    D: tl.constexpr = 64
    W: tl.constexpr = (2 * HQ + 2 * HKV) * D
    FP8: tl.constexpr = kc_ptr.dtype.element_ty
    b = tl.program_id(0)
    h = tl.program_id(1)
    s = tl.program_id(2)
    seq = tl.load(seq_ptr + b)
    hi = seq + L
    chunk = tl.cdiv(tl.cdiv(hi, S), BN) * BN
    start = s * chunk
    end = tl.minimum(start + chunk, hi)
    clean_hi = tl.minimum(end, seq + 1)  # keys <= seq are visible to every row
    u0 = start
    u1 = tl.maximum(u0 + tl.maximum(clean_hi - u0, 0) // BN * BN, u0)
    rows = tl.arange(0, BM)
    j = rows // G
    g = rows % G
    row_ok = rows < L * G
    d = tl.arange(0, D)
    pt_row = pt_ptr + b.to(tl.int64) * pt_stride
    qf = tl.load(qkv_ptr + (b * L + j).to(tl.int64)[:, None] * W + (h * G + g)[:, None] * D + d[None, :],
                 mask=row_ok[:, None], other=0.0).to(tl.float32)
    q = (qf * tl.rsqrt(tl.sum(qf * qf, 1) / D + EPS)[:, None]).to(FP8)
    if end > seq:
        jj = tl.arange(0, L)
        tok = qkv_ptr + (b * L + jj).to(tl.int64)[:, None] * W + h * D + d[None, :]
        kf = tl.load(tok + HQ * D).to(tl.float32)
        kf = kf * tl.rsqrt(tl.sum(kf * kf, 1) / D + EPS)[:, None]
        vf = tl.load(tok + (HQ + HKV) * D).to(tl.float32)
        loc = tl.load(loc_ptr + b * L + jj).to(tl.int64)
        dst = (loc * HKV + h)[:, None] * D + d[None, :]
        tl.store(kc_ptr + dst, (kf / tl.load(ks_ptr)).to(FP8))
        tl.store(vc_ptr + dst, (vf / tl.load(vs_ptr)).to(FP8))
        tl.debug_barrier()
    p_row = seq + j
    qk_scale = scale_log2 * tl.load(ks_ptr)
    m_i = tl.full((BM,), float("-inf"), tl.float32)
    l_i = tl.zeros((BM,), tl.float32)
    acc = tl.zeros((BM, D), tl.float32)
    for n0 in range(u0, u1, BN):
        m_i, l_i, acc = _vq_block(q, kc_ptr, vc_ptr, pt_row, n0, end, p_row, h, d, m_i, l_i, acc, qk_scale,
                                  HKV, PAGE, BN, False)
    for n0 in range(u1, end, BN):
        m_i, l_i, acc = _vq_block(q, kc_ptr, vc_ptr, pt_row, n0, end, p_row, h, d, m_i, l_i, acc, qk_scale,
                                  HKV, PAGE, BN, True)
    tl.extra.cuda.gdc_launch_dependents()
    part = ((b * HKV + h) * S + s).to(tl.int64) * BM + rows
    l_safe = tl.where(l_i == 0.0, 1.0, l_i)
    tl.store(o_ptr + part[:, None] * D + d[None, :], (acc * (tl.load(vs_ptr) / l_safe)[:, None]).to(tl.float16))
    tl.store(m_ptr + part, m_i * qk_scale)
    tl.store(l_ptr + part, l_i)


@triton.jit
def _combine_h_kernel(o_ptr, m_ptr, l_ptr, qkv_ptr, out_ptr, S,
                      L: tl.constexpr, G: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr,
                      BM: tl.constexpr, BS: tl.constexpr, EPS: tl.constexpr):
    """_combine_kernel ONEPASS + PDL over _attn_vq_kernel's f16 normalized partials: weights 2^(m - max) l."""
    D: tl.constexpr = 64
    W: tl.constexpr = (2 * HQ + 2 * HKV) * D
    t = tl.program_id(0)
    hd = tl.program_id(1)
    gate_early = tl.load(qkv_ptr + t.to(tl.int64) * W + (HQ + 2 * HKV) * D + hd * D + tl.arange(0, D))
    tl.extra.cuda.gdc_launch_dependents()
    tl.extra.cuda.gdc_wait()
    b = t // L
    j = t % L
    h = hd // G
    r = j * G + hd % G
    base = (b * HKV + h) * S
    d = tl.arange(0, D)
    si = tl.arange(0, BS)
    s_ok = si < S
    part = (base + si).to(tl.int64) * BM + r
    m = tl.load(m_ptr + part, mask=s_ok, other=float("-inf"))
    l = tl.load(l_ptr + part, mask=s_ok, other=0.0)
    o = tl.load(o_ptr + part[:, None] * D + d[None, :], mask=s_ok[:, None], other=0.0).to(tl.float32)
    mx = tl.max(m, 0)
    w = tl.where(m == float("-inf"), 0.0, tl.exp2(m - mx)) * l
    a = tl.sum(o * w[:, None], 0) / tl.sum(w, 0)
    a = a * tl.rsqrt(tl.sum(a * a, 0) / D + EPS)
    a = a / (1.0 + tl.exp(-gate_early.to(tl.float32)))
    tl.store(out_ptr + t.to(tl.int64) * (HQ * D) + hd * D + d, a.to(tl.bfloat16))


# full verify at batch <= _VQ_MAX_BATCH: _attn_vq_kernel (S splits per KV head, BN, warps, stages) + _combine_h_kernel.
# Paired vs prologue + Triton verify + combine (attnx lane A, Oct 27): verify b1 full ~0.86x net
# (muse_attention_decode/lab/attnx/A/*.txt)
_VQ_MAX_BATCH = 1
_VQ_CFG = (128, 128, 4, 5)


@triton.jit
def _attn_bd_kernel(q_ptr, kc_ptr, vc_ptr, pt_ptr, seq_ptr, ks_ptr, vs_ptr, o_ptr, m_ptr, l_ptr,
                    pt_stride, S, scale_log2,
                    G: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr, PAGE: tl.constexpr,
                    WINDOW: tl.constexpr, BN: tl.constexpr, BMP: tl.constexpr, PDL: tl.constexpr = False):
    """Decode (one query token), two KV heads per program, block-diagonal packing: the 2*G query rows
    (G per head) form one MMA tile whose columns are both heads' 64 dims, row r carrying its query in
    its own head's half and zeros in the other. Against the token's whole 128-byte K row this gives
    each row its own head's score, so no MMA row is padding, and each K and V row is one contiguous
    128-byte read. P.V uses the whole V row too; each row keeps its own head's half at the end."""
    D: tl.constexpr = 64
    R: tl.constexpr = 2 * G
    b = tl.program_id(0)
    hp = tl.program_id(1) * 2
    s = tl.program_id(2)
    seq = tl.load(seq_ptr + b)
    hi = seq + 1
    if WINDOW > 0:
        lo = tl.maximum(seq - WINDOW + 1, 0)
    else:
        lo = seq * 0
    chunk = tl.cdiv(tl.cdiv(hi - lo, S), BN) * BN
    start = lo + s * chunk
    end = tl.minimum(start + chunk, hi)

    r = tl.arange(0, R)
    c = tl.arange(0, 2 * D)
    rh = r // G
    own = (c[None, :] // D) == rh[:, None]  # [R, 2D]: this row's head's half
    pt_row = pt_ptr + b.to(tl.int64) * pt_stride
    tn = start + tl.arange(0, BN)
    if PAGE == 1:
        slot_next = tl.load(pt_row + tn, mask=tn < end, other=0)
    else:
        slot_next = tl.load(pt_row + tn // PAGE, mask=tn < end, other=0) * PAGE + tn % PAGE
    if PDL:
        tl.extra.cuda.gdc_wait()  # q and this step's cache rows come from the prologue
    q = tl.load(q_ptr + ((b * HQ + hp * G + r) * D)[:, None] + (c % D)[None, :], mask=own, other=0.0)
    qk_scale = scale_log2 * tl.load(ks_ptr)

    m_i = tl.full((R,), float("-inf"), tl.float32)
    l_i = tl.zeros((R,), tl.float32)
    acc = tl.zeros((R, 2 * D), tl.float32)
    for n0 in range(start, end, BN):
        t = n0 + tl.arange(0, BN)
        t_ok = t < end
        slot = slot_next
        tn = t + BN
        if PAGE == 1:
            slot_next = tl.load(pt_row + tn, mask=tn < end, other=0)
        else:
            slot_next = tl.load(pt_row + tn // PAGE, mask=tn < end, other=0) * PAGE + tn % PAGE
        base = (slot * HKV + hp) * D
        kT = tl.load(kc_ptr + base[None, :] + c[:, None], mask=t_ok[None, :], other=0.0)   # [2D, BN] fp8
        v = tl.load(vc_ptr + base[:, None] + c[None, :], mask=t_ok[:, None], other=0.0)    # [BN, 2D] fp8
        sc = tl.dot(q, kT) * qk_scale
        if WINDOW > 0:
            sc = tl.where(t_ok[None, :] & (t[None, :] > seq - WINDOW), sc, float("-inf"))
        else:
            sc = tl.where(t_ok[None, :], sc, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(sc, 1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        p = tl.exp2(sc - m_safe[:, None])
        alpha = tl.exp2(m_i - m_safe)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), v.to(tl.float16))
        l_i = l_i * alpha + tl.sum(p, 1)
        m_i = m_new
    if PDL:
        tl.extra.cuda.gdc_launch_dependents()
    o = tl.sum(tl.reshape(tl.where(own, acc, 0.0), (R, 2, D)), 1) * tl.load(vs_ptr)   # [R, D]
    d = tl.arange(0, D)
    part = ((b * HKV + hp + rh) * S + s).to(tl.int64) * BMP + r % G
    tl.store(o_ptr + part[:, None] * D + d[None, :], o)
    tl.store(m_ptr + part, m_i)
    tl.store(l_ptr + part, l_i)


@triton.jit
def _attn_fd_kernel(qkv_ptr, pos_ptr, loc_ptr, inv_ptr, kc_ptr, vc_ptr, pt_ptr, seq_ptr, ks_ptr, vs_ptr,
                    o_ptr, m_ptr, l_ptr, pt_stride, S, scale_log2,
                    G: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr, PAGE: tl.constexpr,
                    WINDOW: tl.constexpr, ROPE: tl.constexpr, BN: tl.constexpr, EPS: tl.constexpr,
                    NEWPROG: tl.constexpr = False):
    """Decode with the prologue fused in. Program (b, pair p, split s) normalizes (and rotates) its own
    2*G query rows straight from qkv, laid out block-diagonally over both KV heads' 64 dims. The splits
    cover the cached keys before this step's token; the last split also builds the new token's K/V
    (norm, RoPE, E4M3), writes them to the cache, and adds that one key from registers, so no program
    reads a cache row written in this launch. Partials as _attn_bd_kernel's.
    NEWPROG: launch S + 1 splits; the extra one (s == S, empty key range) does only the new token, so the
    last cached-key split is not lengthened by it (sliding decode, v7). Partials then have S + 1 splits."""
    D: tl.constexpr = 64
    R: tl.constexpr = 2 * G
    W: tl.constexpr = (2 * HQ + 2 * HKV) * D
    b = tl.program_id(0)
    hp = tl.program_id(1) * 2
    s = tl.program_id(2)
    seq = tl.load(seq_ptr + b)
    if WINDOW > 0:
        lo = tl.maximum(seq - WINDOW + 1, 0)
    else:
        lo = seq * 0
    chunk = tl.cdiv(tl.cdiv(seq - lo, S), BN) * BN
    start = lo + s * chunk
    end = tl.minimum(start + chunk, seq)

    r = tl.arange(0, R)
    c = tl.arange(0, 2 * D)
    cd = c % D
    rh = r // G
    own = (c[None, :] // D) == rh[:, None]
    pt_row = pt_ptr + b.to(tl.int64) * pt_stride
    tn = start + tl.arange(0, BN)
    if PAGE == 1:
        slot_next = tl.load(pt_row + tn, mask=tn < end, other=0)
    else:
        slot_next = tl.load(pt_row + tn // PAGE, mask=tn < end, other=0) * PAGE + tn % PAGE

    row = qkv_ptr + b.to(tl.int64) * W
    qa = row + ((hp * G + r) * D)[:, None] + cd[None, :]
    qf = tl.load(qa, mask=own, other=0.0).to(tl.float32)
    q_r = tl.rsqrt(tl.sum(qf * qf, 1) / D + EPS)[:, None]
    qf = qf * q_r
    odd = (cd % 2) == 1
    if ROPE:
        pos = tl.load(pos_ptr + b).to(tl.float32)
        ang = pos * tl.load(inv_ptr + cd // 2)
        cs = libdevice.cos(ang)
        sn = tl.where(odd, 1.0, -1.0) * libdevice.sin(ang)
        qsw = tl.load(qa + tl.where(odd, -1, 1)[None, :], mask=own, other=0.0).to(tl.float32) * q_r
        qf = qf * cs[None, :] + qsw * sn[None, :]
    q8 = qf.to(kc_ptr.dtype.element_ty)
    qk_scale = scale_log2 * tl.load(ks_ptr)

    m_i = tl.full((R,), float("-inf"), tl.float32)
    l_i = tl.zeros((R,), tl.float32)
    acc = tl.zeros((R, 2 * D), tl.float32)
    for n0 in range(start, end, BN):
        t = n0 + tl.arange(0, BN)
        t_ok = t < end
        slot = slot_next
        tn = t + BN
        if PAGE == 1:
            slot_next = tl.load(pt_row + tn, mask=tn < end, other=0)
        else:
            slot_next = tl.load(pt_row + tn // PAGE, mask=tn < end, other=0) * PAGE + tn % PAGE
        base = (slot * HKV + hp) * D
        kT = tl.load(kc_ptr + base[None, :] + c[:, None], mask=t_ok[None, :], other=0.0)
        v = tl.load(vc_ptr + base[:, None] + c[None, :], mask=t_ok[:, None], other=0.0)
        sc = tl.where(t_ok[None, :], tl.dot(q8, kT) * qk_scale, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(sc, 1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        p = tl.exp2(sc - m_safe[:, None])
        alpha = tl.exp2(m_i - m_safe)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), v.to(tl.float16))
        l_i = l_i * alpha + tl.sum(p, 1)
        m_i = m_new

    if s == (S if NEWPROG else S - 1):
        ka = row + HQ * D + hp * D + c
        kf = tl.load(ka).to(tl.float32)
        kr = tl.rsqrt(tl.sum(tl.reshape(kf * kf, (2, D)), 1) / D + EPS)          # one per head
        k_r = tl.reshape(tl.broadcast_to(kr[:, None], (2, D)), (2 * D,))
        kf = kf * k_r
        if ROPE:
            ksw = tl.load(ka + tl.where(odd, -1, 1)).to(tl.float32) * k_r
            kf = kf * cs + ksw * sn
        k8 = (kf / tl.load(ks_ptr)).to(kc_ptr.dtype.element_ty)
        v8 = (tl.load(row + (HQ + HKV) * D + hp * D + c).to(tl.float32) / tl.load(vs_ptr)).to(vc_ptr.dtype.element_ty)
        loc = tl.load(loc_ptr + b)
        tl.store(kc_ptr + (loc * HKV + hp) * D + c, k8)
        tl.store(vc_ptr + (loc * HKV + hp) * D + c, v8)
        s_new = tl.sum(q8.to(tl.float32) * k8.to(tl.float32)[None, :], 1) * qk_scale
        m_new = tl.maximum(m_i, s_new)
        alpha = tl.exp2(m_i - m_new)
        p_new = tl.exp2(s_new - m_new)
        acc = acc * alpha[:, None] + p_new[:, None] * v8.to(tl.float32)[None, :]
        l_i = l_i * alpha + p_new
        m_i = m_new
    tl.extra.cuda.gdc_launch_dependents()
    o = tl.sum(tl.reshape(tl.where(own, acc, 0.0), (R, 2, D)), 1) * tl.load(vs_ptr)
    d = tl.arange(0, D)
    part = ((b * HKV + hp + rh) * (S + NEWPROG) + s).to(tl.int64) * G + r % G
    tl.store(o_ptr + part[:, None] * D + d[None, :], o)
    tl.store(m_ptr + part, m_i)
    tl.store(l_ptr + part, l_i)


@triton.jit
def _combine_kernel(o_ptr, m_ptr, l_ptr, qkv_ptr, out_ptr, S,
                    L: tl.constexpr, G: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr,
                    BM: tl.constexpr, BS: tl.constexpr, EPS: tl.constexpr, PDL: tl.constexpr = False,
                    ONEPASS: tl.constexpr = False):
    """Program (token, q head): merge the splits, then RMSNorm(head) * sigmoid(gate).
    ONEPASS (S <= BS): m, l and o of every split are loaded at once (one L2 round trip, not four)."""
    D: tl.constexpr = 64
    W: tl.constexpr = (2 * HQ + 2 * HKV) * D
    t = tl.program_id(0)
    hd = tl.program_id(1)
    if PDL:
        gate_early = tl.load(qkv_ptr + t.to(tl.int64) * W + (HQ + 2 * HKV) * D + hd * D + tl.arange(0, D))
        tl.extra.cuda.gdc_launch_dependents()  # a PDL-launched consumer may preload now
        tl.extra.cuda.gdc_wait()
    b = t // L
    j = t % L
    h = hd // G
    r = j * G + hd % G
    base = (b * HKV + h) * S
    d = tl.arange(0, D)
    mx = float("-inf")
    num = tl.zeros((D,), tl.float32)
    den = 0.0
    if ONEPASS:
        si = tl.arange(0, BS)
        s_ok = si < S
        part = (base + si).to(tl.int64) * BM + r
        m = tl.load(m_ptr + part, mask=s_ok, other=float("-inf"))
        l = tl.load(l_ptr + part, mask=s_ok, other=0.0)
        o = tl.load(o_ptr + part[:, None] * D + d[None, :], mask=s_ok[:, None], other=0.0)
        mx = tl.max(m, 0)
        w = tl.where(m == float("-inf"), 0.0, tl.exp2(m - mx))
        num = tl.sum(o * w[:, None], 0)
        den = tl.sum(l * w, 0)
    for s0 in range(0, S if not ONEPASS else 0, BS):
        si = s0 + tl.arange(0, BS)
        m = tl.load(m_ptr + (base + si).to(tl.int64) * BM + r, mask=si < S, other=float("-inf"))
        mx = tl.maximum(mx, tl.max(m, 0))
    for s0 in range(0, S if not ONEPASS else 0, BS):
        si = s0 + tl.arange(0, BS)
        s_ok = si < S
        part = (base + si).to(tl.int64) * BM + r
        m = tl.load(m_ptr + part, mask=s_ok, other=float("-inf"))
        l = tl.load(l_ptr + part, mask=s_ok, other=0.0)
        w = tl.where(m == float("-inf"), 0.0, tl.exp2(m - mx))
        o = tl.load(o_ptr + part[:, None] * D + d[None, :], mask=s_ok[:, None], other=0.0)
        num += tl.sum(o * w[:, None], 0)
        den += tl.sum(l * w, 0)
    a = num / den
    a = a * tl.rsqrt(tl.sum(a * a, 0) / D + EPS)
    if PDL:
        gate = gate_early.to(tl.float32)
    else:
        gate = tl.load(qkv_ptr + t.to(tl.int64) * W + (HQ + 2 * HKV) * D + hd * D + d).to(tl.float32)
    a = a / (1.0 + tl.exp(-gate))
    tl.store(out_ptr + t.to(tl.int64) * (HQ * D) + hd * D + d, a.to(tl.bfloat16))


@triton.jit
def _combine_g_kernel(o_ptr, m_ptr, l_ptr, qkv_ptr, out_ptr, S,
                      L: tl.constexpr, G: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr,
                      BM: tl.constexpr, BS: tl.constexpr, EPS: tl.constexpr, PDL: tl.constexpr = False):
    """Program (token, KV head): merge the splits for all G query heads of this KV head at once, then
    RMSNorm(head) * sigmoid(gate). G x fewer programs than _combine_kernel, G-row-wide loads."""
    D: tl.constexpr = 64
    W: tl.constexpr = (2 * HQ + 2 * HKV) * D
    t = tl.program_id(0)
    h = tl.program_id(1)
    b = t // L
    j = t % L
    g = tl.arange(0, G)
    d = tl.arange(0, D)
    hd = h * G + g                                                            # [G] query heads
    gate_off = t.to(tl.int64) * W + (HQ + 2 * HKV) * D
    if PDL:
        gate_early = tl.load(qkv_ptr + gate_off + (hd * D)[:, None] + d[None, :])
        tl.extra.cuda.gdc_launch_dependents()  # a PDL-launched consumer may preload now
        tl.extra.cuda.gdc_wait()
    base = (b * HKV + h) * S
    r = j * G + g                                                             # [G] rows in the partials
    mx = tl.full((G,), float("-inf"), tl.float32)
    for s0 in range(0, S, BS):
        si = s0 + tl.arange(0, BS)
        mm = tl.load(m_ptr + ((base + si).to(tl.int64) * BM)[:, None] + r[None, :], mask=(si < S)[:, None],
                     other=float("-inf"))
        mx = tl.maximum(mx, tl.max(mm, 0))
    num = tl.zeros((G, D), tl.float32)
    den = tl.zeros((G,), tl.float32)
    for s0 in range(0, S, BS):
        si = s0 + tl.arange(0, BS)
        ok = (si < S)[:, None]
        idx = ((base + si).to(tl.int64) * BM)[:, None] + r[None, :]                # [BS, G]
        mm = tl.load(m_ptr + idx, mask=ok, other=float("-inf"))
        ll = tl.load(l_ptr + idx, mask=ok, other=0.0)
        w = tl.where(mm == float("-inf"), 0.0, tl.exp2(mm - mx[None, :]))
        oo = tl.load(o_ptr + idx[:, :, None] * D + d[None, None, :], mask=ok[:, :, None], other=0.0)
        num += tl.sum(oo * w[:, :, None], 0)
        den += tl.sum(ll * w, 0)
    a = num / den[:, None]
    a = a * tl.rsqrt(tl.sum(a * a, 1) / D + EPS)[:, None]
    if PDL:
        gate = gate_early.to(tl.float32)
    else:
        gate = tl.load(qkv_ptr + gate_off + (hd * D)[:, None] + d[None, :]).to(tl.float32)
    a = a / (1.0 + tl.exp(-gate))
    tl.store(out_ptr + t.to(tl.int64) * (HQ * D) + (hd * D)[:, None] + d[None, :], a.to(tl.bfloat16))


# ---------------------------------------------------------------------------------------------------------
# Full-layer verify (q_len 8, batch >= 16) in CUDA, sm_90a: whole 128-byte K/V rows, warp-specialized.
# One CTA per (split, request, KV-head pair): 4 producer warps gather each token's whole K and V rows (both
# heads) through the page table into a 4-stage 128B-swizzled ring with 16-byte cp.async, handing completion to
# the stage's mbarrier (cp.async.mbarrier.arrive.noinc: the producer never waits on its own copies). Two
# consumer warpgroups, one per KV head (64 rows = 8 tokens x 8 q heads = one m64 tile): S = Q K^T by FP8 wgmma
# straight from the swizzled tiles; V fp8 -> fp16 into a swizzled tile while it runs; online softmax (causal
# mask on the edge block only); O += P V by fp16 wgmma with P from registers. The two warpgroups pass a token
# so only one at a time runs its exp phase (MUFU is the shared bottleneck). Partials as _attn_verify_kernel's.
# Measured (lab bench, raw us incl graph): b16 135 / b32 248 vs Triton 145 / 269. muse_attention_decode/lab/a_verify.py
_AV_N_QK = 64   # S accumulator registers per thread (m64n128 fp32)
_AV_N_O = 32    # O accumulator registers per thread (m64n64 fp32)


def _av_qk_asm():
    regs = ", ".join(f"%{i}" for i in range(_AV_N_QK))
    outs = ", ".join(f'"+f"(d[{i}])' for i in range(_AV_N_QK))
    return (f'asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{_AV_N_QK + 2}, 0;\\n'
            f'wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {{{regs}}}, %{_AV_N_QK}, %{_AV_N_QK + 1}, p, 1, 1;\\n}}\\n"'
            f' : {outs} : "l"(da), "l"(db), "r"(scale_d));')


def _av_pv_asm():
    regs = ", ".join(f"%{i}" for i in range(_AV_N_O))
    outs = ", ".join(f'"+f"(d[{i}])' for i in range(_AV_N_O))
    n = _AV_N_O
    return (f'asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{n + 5}, 0;\\n'
            f'wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {{{regs}}}, {{%{n}, %{n + 1}, %{n + 2}, %{n + 3}}}, %{n + 4}, p, 1, 1, 1;\\n}}\\n"'
            f' : {outs} : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(db), "r"(1));')


_AV_CUDA = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>
#include <stdint.h>

#define DEV __device__ __forceinline__
#define NEG_INF (-__int_as_float(0x7f800000))

DEV uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
DEV void mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count) : "memory");
}
DEV bool mbar_test(uint32_t bar, uint32_t parity) {
  uint32_t ok;
  asm volatile("{\n\t.reg .pred p;\n\tmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n\tselp.u32 %0, 1, 0, p;\n\t}"
               : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
  return ok != 0;
}
DEV void mbar_wait(uint32_t bar, uint32_t parity) { while (!mbar_test(bar, parity)) {} }
DEV void mbar_arrive(uint32_t bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory"); }
DEV void cp16(uint32_t dst, const void* src, uint32_t n) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(n) : "memory");
}
DEV void cp_arrive(uint32_t bar) { asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(bar) : "memory"); }
DEV void cp_wait_all() { asm volatile("cp.async.wait_all;" ::: "memory"); }
DEV void fence_async() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
DEV void named_sync(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
DEV void named_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;" :: "r"(id), "r"(n) : "memory"); }
DEV void gdc_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
DEV void gdc_launch() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
DEV void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DEV void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> DEV void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
DEV void reg_fence(float& x) { asm volatile("" : "+f"(x) :: "memory"); }
DEV void reg_fence(uint32_t& x) { asm volatile("" : "+r"(x) :: "memory"); }

// sm_90 GMMA shared-memory descriptor, 128-byte swizzle. sbo: byte stride between 8-row groups.
DEV uint64_t gdesc(uint32_t addr, uint32_t lbo, uint32_t sbo) {
  uint64_t d = 0;
  d |= (uint64_t)((addr & 0x3FFFF) >> 4);
  d |= (uint64_t)((lbo >> 4) & 0x3FFF) << 16;
  d |= (uint64_t)((sbo >> 4) & 0x3FFF) << 32;
  d |= (uint64_t)1 << 62;
  return d;
}
DEV void wg_qk(float* d, uint64_t da, uint64_t db, int scale_d) { QK_ASM }
DEV void wg_pv(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t db) { PV_ASM }

DEV uint32_t pack_h2(float lo, float hi) { uint32_t r; asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo)); return r; }
DEV uint32_t ex2_h2(uint32_t x) { uint32_t r; asm("ex2.approx.f16x2 %0, %1;" : "=r"(r) : "r"(x)); return r; }
DEV float ex2f_v(float x) { float r; asm volatile("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }
DEV float ex2f(float x) { float r; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }
DEV uint32_t e4m3x2_h2(uint32_t x16) { uint32_t r; asm("{\n\t.reg .b16 t;\n\tcvt.u16.u32 t, %1;\n\tcvt.rn.f16x2.e4m3x2 %0, t;\n\t}" : "=r"(r) : "r"(x16)); return r; }
DEV void lds128(uint32_t a, uint32_t& x, uint32_t& y, uint32_t& z, uint32_t& w) {
  asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(x), "=r"(y), "=r"(z), "=r"(w) : "r"(a) : "memory");
}
DEV void sts128(uint32_t a, uint32_t x, uint32_t y, uint32_t z, uint32_t w) {
  asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};" :: "r"(a), "r"(x), "r"(y), "r"(z), "r"(w) : "memory");
}
DEV void cvt4(uint32_t x, uint32_t& a, uint32_t& b) {
  asm("{\n\t.reg .b16 l, h;\n\tmov.b32 {l, h}, %2;\n\tcvt.rn.f16x2.e4m3x2 %0, l;\n\tcvt.rn.f16x2.e4m3x2 %1, h;\n\t}"
      : "=r"(a), "=r"(b) : "r"(x));
}
DEV uint32_t hadd2(uint32_t a, uint32_t b) { uint32_t r; asm("add.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b)); return r; }
DEV float h2sum(uint32_t a) { __half2 h = *reinterpret_cast<__half2*>(&a); float2 f = __half22float2(h); return f.x + f.y; }

constexpr int BN = 128;              // tokens per stage
constexpr int TILE = BN * 128;       // one stage array (K or V): 128 tokens x 128 bytes
constexpr int NCW = 8;               // consumer warps (two warpgroups)

template <int NST>
struct Smem {
  static constexpr int STAGES = 0;                          // NST x (K tile, V tile)
  static constexpr int V16 = NST * 2 * TILE;                // 2 heads x 2 buffers x [128 keys][64 fp16]
  static constexpr int Q = V16 + 4 * TILE;                  // [64 rows][128 bytes]: head h's q in bytes 64h..64h+63
  static constexpr int BAR = Q + 64 * 128;
  static constexpr int TOTAL = BAR + 2 * NST * 8;
};

// Producer: warps NCW..NCW+PW-1. Warp pw owns rows [pw*RW, (pw+1)*RW) of every stage; each instruction
// covers 4 whole rows (8 lanes x 16 bytes per row), K and V.
template <int PW, int NST, bool PAGE1>
DEV void produce(uint8_t* sm, const uint8_t* __restrict__ kc, const uint8_t* __restrict__ vc,
                 const int* __restrict__ ptr, int page, int64_t row_bytes, int pair_off,
                 int start, int end, int nblk, int pw, int lane) {
  constexpr int RW = BN / PW;
  constexpr int NS = RW / 32;
  uint32_t base = smem_u32(sm);
  uint32_t full = base + Smem<NST>::BAR, empty = full + NST * 8;
  int cur[NS], nxt[NS];
  auto slots = [&](int blk, int* dst) {
    int n0 = start + blk * BN + pw * RW + lane;
#pragma unroll
    for (int k = 0; k < NS; k++) {
      int t = n0 + k * 32;
      int sl = -1;
      if (blk < nblk && t < end) sl = PAGE1 ? __ldg(ptr + t) : __ldg(ptr + t / page) * page + t % page;
      dst[k] = sl;
    }
  };
  slots(0, cur);
  gdc_wait();  // this step's new cache rows come from the prologue
  const int c = lane & 7;
  for (int i = 0; i < nblk; i++) {
    slots(i + 1, nxt);
    const int st = i % NST;
    mbar_wait(empty + st * 8, ((i / NST) & 1) ^ 1);
    const uint32_t kd = base + Smem<NST>::STAGES + st * 2 * TILE, vd = kd + TILE;
#pragma unroll
    for (int jj = 0; jj < RW / 4; jj++) {
      const int rl = jj * 4 + (lane >> 3);
      const int sl = __shfl_sync(0xffffffffu, cur[(jj * 4) / 32], (jj * 4) % 32 + (lane >> 3));
      const int r = pw * RW + rl;
      const uint32_t off = r * 128 + ((c ^ (r & 7)) << 4);
      const int64_t go = sl >= 0 ? (int64_t)sl * row_bytes + pair_off + c * 16 : 0;
      const uint32_t n = sl >= 0 ? 16u : 0u;
      cp16(kd + off, kc + go, n);
      cp16(vd + off, vc + go, n);
    }
    cp_arrive(full + st * 8);
#pragma unroll
    for (int k = 0; k < NS; k++) cur[k] = nxt[k];
  }
  cp_wait_all();
}

template <int PW, int NST, bool PAGE1, bool PROBE, bool PP>
__global__ void __launch_bounds__((NCW + PW) * 32, 1)
verify_kernel(const uint8_t* __restrict__ q, const uint8_t* __restrict__ kc, const uint8_t* __restrict__ vc,
              const int* __restrict__ pt, const int* __restrict__ seq_lens, const float* __restrict__ ks_ptr,
              const float* __restrict__ vs_ptr, float* __restrict__ o_ptr, float* __restrict__ m_ptr,
              float* __restrict__ l_ptr, int pt_stride, int S, float scale_log2, int hkv, int page) {
  extern __shared__ uint8_t smem_raw[];
  uint8_t* sm = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~uintptr_t(1023));
  const int s = blockIdx.x, b = blockIdx.y, pair = blockIdx.z;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int seq = seq_lens[b];
  const int hi = seq + 8;
  const int chunk = ((hi + S - 1) / S + BN - 1) / BN * BN;
  const int start = s * chunk;
  const int end = min(start + chunk, hi);
  const int nblk = end > start ? (end - start + BN - 1) / BN : 0;
  const uint32_t base = smem_u32(sm);
  const uint32_t full = base + Smem<NST>::BAR, empty = full + NST * 8;
  if (threadIdx.x == 0) {
    for (int i = 0; i < NST; i++) { mbar_init(full + i * 8, PW * 32); mbar_init(empty + i * 8, NCW); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();

  if (warp >= NCW) {
    produce<PW, NST, PAGE1>(sm, kc, vc, pt + (int64_t)b * pt_stride, page, (int64_t)hkv * 64, pair * 128,
                            start, end, nblk, warp - NCW, lane);
    return;
  }
  // ---------------- consumers: warpgroup h = KV head pair*2+h
  const int h = warp >> 2, w = warp & 3, t = threadIdx.x & 127;
  const int hq = hkv * 8;
  if (PROBE) {
    for (int i = 0; i < nblk; i++) {
      mbar_wait(full + (i % NST) * 8, (i / NST) & 1);
      __syncwarp();
      if (lane == 0) mbar_arrive(empty + (i % NST) * 8);
    }
    gdc_launch();
    if (t == 0) {
      const int64_t part = ((int64_t)(b * hkv + pair * 2 + h) * S + s) * 64;
      m_ptr[part] = (float)nblk;
    }
    return;
  }
  gdc_wait();  // q comes from the prologue
  {
    // Q rows r = j*8 + g (query token j, query head g of this KV head) -> bytes 64h.. of the Q tile
    const int r = t >> 1, half = t & 1;
    const int j = r >> 3, g = r & 7;
    const uint4* src = reinterpret_cast<const uint4*>(q + ((int64_t)(b * 8 + j) * hq + (pair * 2 + h) * 8 + g) * 64 + half * 32);
    uint4 a = src[0], c2 = src[1];
    uint8_t* qt = sm + Smem<NST>::Q + r * 128;
    *reinterpret_cast<uint4*>(qt + (((4 * h + 2 * half) ^ (r & 7)) << 4)) = a;
    *reinterpret_cast<uint4*>(qt + (((4 * h + 2 * half + 1) ^ (r & 7)) << 4)) = c2;
    fence_async();
    named_sync(1 + h, 128);
  }
  const float qk_scale = scale_log2 * ks_ptr[0];
  const uint32_t qdesc_base = base + Smem<NST>::Q + 64 * h;
  float o[32];
#pragma unroll
  for (int i = 0; i < 32; i++) o[i] = 0.f;
  float m0 = NEG_INF, m1 = NEG_INF, l0 = 0.f, l1 = 0.f;
  const int j0 = 2 * w;   // query token of this thread's row0 (row1 = j0 + 1)
  float sc[64];
  uint32_t p[32] = {};    // P of the previous block: A operand of its deferred P.V
  const uint32_t v16_base = base + Smem<NST>::V16 + h * 2 * TILE;
  // Every wgmma is issued and waited inside one iteration (no pipeline across the loop back-edge):
  // QK(i) and the deferred PV(i-1) go out together, then this thread converts V(i) while they run.
  // Descriptors: built once; per stage / k-step only the start-address field (low word) moves.
  const uint64_t dq0 = gdesc(qdesc_base, 16, 1024), dq1 = gdesc(qdesc_base + 32, 16, 1024);
  const uint64_t dk0 = gdesc(base + Smem<NST>::STAGES + 64 * h, 16, 1024);
  const uint64_t dv0 = gdesc(v16_base, 16, 1024);
  // this thread's V conversion addresses (key t): fp8 source chunks and fp16 destination chunks
  const uint32_t vsrc0 = base + Smem<NST>::STAGES + TILE + t * 128;
  const uint32_t vdst0 = v16_base + t * 128;
  int st = 0;
  uint32_t ph = 0;
  // PP: the two warpgroups take turns at the exp phase (MUFU-bound), passing a token through named
  // barriers 3/4, so one's exps overlap the other's GEMM issue, V conversion and row max. WG1 hands WG0
  // the first turn and keeps its last one.
  if (PP && h == 1 && nblk > 0) named_arrive(3, 256);
  for (int i = 0; i < nblk; i++) {
    const int n0 = start + i * BN;
    mbar_wait(full + st * 8, ph);
    fence_async();
#pragma unroll
    for (int r = 0; r < 32; r++) reg_fence(p[r]);
#pragma unroll
    for (int r = 0; r < 32; r++) reg_fence(o[r]);
    wg_fence();
    const uint64_t dk = dk0 + (uint64_t)((st * 2 * TILE) >> 4);
    wg_qk(sc, dq0, dk, 0);
    wg_qk(sc, dq1, dk + 2, 1);
    if (i > 0) {
      const uint64_t dv = dv0 + (uint64_t)((((i - 1) & 1) * TILE) >> 4);
#pragma unroll
      for (int kk = 0; kk < 8; kk++)   // keys 16kk..16kk+15: column groups 2kk, 2kk+1
        wg_pv(o, p[4 * kk], p[4 * kk + 1], p[4 * kk + 2], p[4 * kk + 3], dv + kk * 128);
    }
    wg_commit();
    {  // V_h fp8 -> fp16 [key t][64], 128B-swizzled. Thread t converts key t.
      const uint32_t vs_ = vsrc0 + st * 2 * TILE, vd_ = vdst0 + (i & 1) * TILE;
#pragma unroll
      for (int c = 0; c < 4; c++) {
        uint32_t x0, x1, x2, x3, y0, y1, y2, y3, z0, z1, z2, z3;
        lds128(vs_ + (((4 * h + c) ^ (t & 7)) << 4), x0, x1, x2, x3);
        cvt4(x0, y0, y1); cvt4(x1, y2, y3); cvt4(x2, z0, z1); cvt4(x3, z2, z3);
        sts128(vd_ + (((2 * c) ^ (t & 7)) << 4), y0, y1, y2, y3);
        sts128(vd_ + (((2 * c + 1) ^ (t & 7)) << 4), z0, z1, z2, z3);
      }
    }
    wg_wait<0>();
#pragma unroll
    for (int r = 0; r < 64; r++) reg_fence(sc[r]);
#pragma unroll
    for (int r = 0; r < 32; r++) reg_fence(o[r]);
    __syncwarp();
    if (lane == 0) mbar_arrive(empty + st * 8);   // K read by the wgmma, V converted: the stage is free
    if (++st == NST) { st = 0; ph ^= 1; }
    fence_async();                                 // this thread's fp16 V stores -> async proxy

    // ---- online softmax over this block's 128 keys
    if (n0 + BN > seq + 1) {  // edge block: key n0+col visible to row (token j) iff n0+col <= seq+j
#pragma unroll
      for (int r = 0; r < 64; r++) {
        const int col = (r >> 2) * 8 + (lane & 3) * 2 + (r & 1);
        const int j = j0 + ((r >> 1) & 1);
        if (n0 + col > seq + j) sc[r] = NEG_INF;
      }
    }
    float a0 = fmaxf(sc[0], sc[1]), a1 = fmaxf(sc[4], sc[5]), a2 = fmaxf(sc[8], sc[9]), a3 = fmaxf(sc[12], sc[13]);
    float b0 = fmaxf(sc[2], sc[3]), b1 = fmaxf(sc[6], sc[7]), b2 = fmaxf(sc[10], sc[11]), b3 = fmaxf(sc[14], sc[15]);
#pragma unroll
    for (int r = 16; r < 64; r += 16) {
      a0 = fmaxf(a0, fmaxf(sc[r], sc[r + 1]));      b0 = fmaxf(b0, fmaxf(sc[r + 2], sc[r + 3]));
      a1 = fmaxf(a1, fmaxf(sc[r + 4], sc[r + 5]));  b1 = fmaxf(b1, fmaxf(sc[r + 6], sc[r + 7]));
      a2 = fmaxf(a2, fmaxf(sc[r + 8], sc[r + 9]));  b2 = fmaxf(b2, fmaxf(sc[r + 10], sc[r + 11]));
      a3 = fmaxf(a3, fmaxf(sc[r + 12], sc[r + 13])); b3 = fmaxf(b3, fmaxf(sc[r + 14], sc[r + 15]));
    }
    float mx0 = fmaxf(fmaxf(a0, a1), fmaxf(a2, a3)), mx1 = fmaxf(fmaxf(b0, b1), fmaxf(b2, b3));
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
    const float mn0 = fmaxf(m0, mx0 * qk_scale), mn1 = fmaxf(m1, mx1 * qk_scale);
    const float ms0 = mn0 == NEG_INF ? 0.f : mn0, ms1 = mn1 == NEG_INF ? 0.f : mn1;
    const float al0 = ex2f(m0 - ms0), al1 = ex2f(m1 - ms1);
    m0 = mn0; m1 = mn1;
#pragma unroll
    for (int r = 0; r < 64; r++) sc[r] = fmaf(sc[r], qk_scale, ((r >> 1) & 1) ? -ms1 : -ms0);
    if (PP) named_sync(3 + h, 256);      // exp phase: MUFU only, one warpgroup at a time
#pragma unroll
    for (int r = 0; r < 64; r++) sc[r] = ex2f_v(sc[r]);
    if (PP && !(h == 1 && i == nblk - 1)) named_arrive(3 + (1 - h), 256);
    uint32_t s0a = 0, s0b = 0, s1a = 0, s1b = 0;
#pragma unroll
    for (int kk = 0; kk < 16; kk++) {   // 8-column group kk: sc[4kk..4kk+3] = row0 (2), row1 (2)
      const uint32_t x = pack_h2(sc[4 * kk], sc[4 * kk + 1]);
      const uint32_t y = pack_h2(sc[4 * kk + 2], sc[4 * kk + 3]);
      p[2 * kk] = x;
      p[2 * kk + 1] = y;
      if (kk == 0) { s0a = x; s1a = y; }
      else if (kk == 1) { s0b = x; s1b = y; }
      else if (kk & 1) { s0b = hadd2(s0b, x); s1b = hadd2(s1b, y); }
      else { s0a = hadd2(s0a, x); s1a = hadd2(s1a, y); }
    }
    l0 = l0 * al0 + h2sum(hadd2(s0a, s0b));
    l1 = l1 * al1 + h2sum(hadd2(s1a, s1b));
#pragma unroll
    for (int r = 0; r < 32; r++) o[r] *= ((r >> 1) & 1) ? al1 : al0;
    named_sync(1 + h, 128);   // every thread's fp16 V rows of this block are in place for its P.V
  }
  if (nblk > 0) {
#pragma unroll
    for (int r = 0; r < 32; r++) reg_fence(p[r]);
#pragma unroll
    for (int r = 0; r < 32; r++) reg_fence(o[r]);
    wg_fence();
    const uint64_t dv = dv0 + (uint64_t)((((nblk - 1) & 1) * TILE) >> 4);
#pragma unroll
    for (int kk = 0; kk < 8; kk++)
      wg_pv(o, p[4 * kk], p[4 * kk + 1], p[4 * kk + 2], p[4 * kk + 3], dv + kk * 128);
    wg_commit();
    wg_wait<0>();
  }
#pragma unroll
  for (int r = 0; r < 32; r++) reg_fence(o[r]);
  gdc_launch();
  l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
  l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
  const float vs = vs_ptr[0];
  const int row0 = 16 * w + (lane >> 2);
  const int64_t part = ((int64_t)(b * hkv + pair * 2 + h) * S + s) * 64;
#pragma unroll
  for (int r = 0; r < 32; r += 2) {
    const int row = row0 + 8 * ((r >> 1) & 1);
    const int col = (r >> 2) * 8 + (lane & 3) * 2;
    *reinterpret_cast<float2*>(o_ptr + (part + row) * 64 + col) = make_float2(o[r] * vs, o[r + 1] * vs);
  }
  if ((lane & 3) == 0) {
    m_ptr[part + row0] = m0; l_ptr[part + row0] = l0;
    m_ptr[part + row0 + 8] = m1; l_ptr[part + row0 + 8] = l1;
  }
}

template <int PW, int NST, bool PAGE1, bool PROBE, bool PP>
static void launch_t(torch::Tensor q, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq,
                     torch::Tensor ks, torch::Tensor vs, torch::Tensor o, torch::Tensor m, torch::Tensor l,
                     int S, float scale, int hkv, int page) {
  auto kern = verify_kernel<PW, NST, PAGE1, PROBE, PP>;
  const int smem = Smem<NST>::TOTAL + 1024;
  static bool attr = false;
  if (!attr) {
    cudaError_t e = cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    TORCH_CHECK(e == cudaSuccess, "av_verify: smem attribute: ", cudaGetErrorString(e));
    attr = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(S, seq.size(0), hkv / 2);
  cfg.blockDim = dim3((NCW + PW) * 32);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at;
  cfg.numAttrs = 1;
  cudaError_t le = cudaLaunchKernelEx(&cfg, kern, (const uint8_t*)q.data_ptr(), (const uint8_t*)kc.data_ptr(), (const uint8_t*)vc.data_ptr(),
                     (const int*)pt.data_ptr(), (const int*)seq.data_ptr(), (const float*)ks.data_ptr(),
                     (const float*)vs.data_ptr(), (float*)o.data_ptr(), (float*)m.data_ptr(), (float*)l.data_ptr(),
                     (int)pt.stride(0), S, scale, hkv, page);
  TORCH_CHECK(le == cudaSuccess, "av_verify: launch: ", cudaGetErrorString(le));
}

void av_verify(torch::Tensor q, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq,
               torch::Tensor ks, torch::Tensor vs, torch::Tensor o, torch::Tensor m, torch::Tensor l,
               int64_t S, double scale, int64_t hkv, int64_t page) {
  // 4 producer warps, 4 stages, exp-phase token between the two consumer warpgroups
  if (page == 1) launch_t<4, 4, true, false, true>(q, kc, vc, pt, seq, ks, vs, o, m, l, S, scale, hkv, page);
  else launch_t<4, 4, false, false, true>(q, kc, vc, pt, seq, ks, vs, o, m, l, S, scale, hkv, page);
}
"""

_AV_DECL = ("void av_verify(torch::Tensor q, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq, "
            "torch::Tensor ks, torch::Tensor vs, torch::Tensor o, torch::Tensor m, torch::Tensor l, int64_t S, double scale, "
            "int64_t hkv, int64_t page);")
_AV_MOD = None
_AV_FAILED = False


def _av_module():
    """The CUDA verify kernel, compiled once per process (~45 s with nvcc); None if it can't be built."""
    global _AV_MOD, _AV_FAILED
    if _AV_MOD is None and not _AV_FAILED:
        import os
        try:
            from torch.utils.cpp_extension import load_inline
            os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
            src = _AV_CUDA.replace("QK_ASM", _av_qk_asm()).replace("PV_ASM", _av_pv_asm())
            _AV_MOD = load_inline("okc_attn_verify_lib1", cpp_sources=_AV_DECL, cuda_sources=src, functions=["av_verify"],
                                  extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
        except Exception as e:  # noqa: BLE001 -- no nvcc / not sm_90: the Triton verify kernel serves
            print(f"attn_decode: CUDA verify kernel unavailable ({type(e).__name__}); using Triton", flush=True)
            _AV_FAILED = True
    return _AV_MOD


def _av_ok(window, length, batch, hq, hkv, dev):
    """Full-layer 8-token verify, batch >= 16, 8 query heads per KV head, KV heads in pairs, on sm_90."""
    return (window == 0 and length == 8 and batch >= 16 and hq == 8 * hkv and hkv % 2 == 0
            and torch.cuda.get_device_capability(dev) == (9, 0) and _av_module() is not None)



@triton.jit
def _attn_fdb_kernel(qkv_ptr, pos_ptr, loc_ptr, inv_ptr, kc_ptr, vc_ptr, pt_ptr, seq_ptr, ks_ptr, vs_ptr,
                   o_ptr, m_ptr, l_ptr, pt_stride, B, NPT, scale_log2,
                   G: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr, PAGE: tl.constexpr,
                   ROPE: tl.constexpr, BN: tl.constexpr, EPS: tl.constexpr, BP: tl.constexpr):
    """Length-balanced full-layer decode (attention-5): every program takes the same number of cached keys.
    chunk = cdiv(total cached keys / NPT, BN) * BN; request b gets max(1, cdiv(len_b, chunk)) programs; program p
    finds its request from the prefix sum over seq_lens (in-kernel; grid = the static bound NPT + B, extra programs
    exit). Partial slot = p. Same math as _attn_fd_kernel (block-diagonal pair, fused prologue, new token in the
    request's last program). b32 full decode 185.0 -> 180.4 us raw (same process); b16 no gain."""
    D: tl.constexpr = 64
    R: tl.constexpr = 2 * G
    W: tl.constexpr = (2 * HQ + 2 * HKV) * D
    p = tl.program_id(0)
    hp = tl.program_id(1) * 2
    rb = tl.arange(0, BP)
    sl = tl.load(seq_ptr + rb, mask=rb < B, other=0)
    total = tl.sum(sl, 0)
    chunk = tl.cdiv(tl.cdiv(total, NPT), BN) * BN
    nb = tl.where(rb < B, tl.maximum(tl.cdiv(sl, chunk), 1), 0)
    cum = tl.cumsum(nb, 0)
    b_raw = tl.sum((cum <= p).to(tl.int32), 0)
    valid = b_raw < B
    b = tl.minimum(b_raw, B - 1)
    pre = tl.sum(tl.where(rb < b, nb, 0), 0)
    nbb = tl.sum(tl.where(rb == b, nb, 0), 0)
    s = p - pre
    seq = tl.sum(tl.where(rb == b, sl, 0), 0)
    start = s * chunk
    end = tl.where(valid, tl.minimum(start + chunk, seq), start)

    r = tl.arange(0, R)
    c = tl.arange(0, 2 * D)
    cd = c % D
    rh = r // G
    own = (c[None, :] // D) == rh[:, None]
    pt_row = pt_ptr + b.to(tl.int64) * pt_stride
    tn = start + tl.arange(0, BN)
    if PAGE == 1:
        slot_next = tl.load(pt_row + tn, mask=tn < end, other=0)
    else:
        slot_next = tl.load(pt_row + tn // PAGE, mask=tn < end, other=0) * PAGE + tn % PAGE

    row = qkv_ptr + b.to(tl.int64) * W
    qa = row + ((hp * G + r) * D)[:, None] + cd[None, :]
    qf = tl.load(qa, mask=own, other=0.0).to(tl.float32)
    q_r = tl.rsqrt(tl.sum(qf * qf, 1) / D + EPS)[:, None]
    qf = qf * q_r
    odd = (cd % 2) == 1
    if ROPE:
        pos = tl.load(pos_ptr + b).to(tl.float32)
        ang = pos * tl.load(inv_ptr + cd // 2)
        cs = libdevice.cos(ang)
        sn = tl.where(odd, 1.0, -1.0) * libdevice.sin(ang)
        qsw = tl.load(qa + tl.where(odd, -1, 1)[None, :], mask=own, other=0.0).to(tl.float32) * q_r
        qf = qf * cs[None, :] + qsw * sn[None, :]
    q8 = qf.to(kc_ptr.dtype.element_ty)
    qk_scale = scale_log2 * tl.load(ks_ptr)

    m_i = tl.full((R,), float("-inf"), tl.float32)
    l_i = tl.zeros((R,), tl.float32)
    acc = tl.zeros((R, 2 * D), tl.float32)
    for n0 in range(start, end, BN):
        t = n0 + tl.arange(0, BN)
        t_ok = t < end
        slot = slot_next
        tn = t + BN
        if PAGE == 1:
            slot_next = tl.load(pt_row + tn, mask=tn < end, other=0)
        else:
            slot_next = tl.load(pt_row + tn // PAGE, mask=tn < end, other=0) * PAGE + tn % PAGE
        base = (slot * HKV + hp) * D
        kT = tl.load(kc_ptr + base[None, :] + c[:, None], mask=t_ok[None, :], other=0.0)
        v = tl.load(vc_ptr + base[:, None] + c[None, :], mask=t_ok[:, None], other=0.0)
        sc = tl.where(t_ok[None, :], tl.dot(q8, kT) * qk_scale, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(sc, 1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        pp = tl.exp2(sc - m_safe[:, None])
        alpha = tl.exp2(m_i - m_safe)
        acc = acc * alpha[:, None] + tl.dot(pp.to(tl.float16), v.to(tl.float16))
        l_i = l_i * alpha + tl.sum(pp, 1)
        m_i = m_new

    if valid & (s == nbb - 1):
        ka = row + HQ * D + hp * D + c
        kf = tl.load(ka).to(tl.float32)
        kr = tl.rsqrt(tl.sum(tl.reshape(kf * kf, (2, D)), 1) / D + EPS)
        k_r = tl.reshape(tl.broadcast_to(kr[:, None], (2, D)), (2 * D,))
        kf = kf * k_r
        if ROPE:
            ksw = tl.load(ka + tl.where(odd, -1, 1)).to(tl.float32) * k_r
            kf = kf * cs + ksw * sn
        k8 = (kf / tl.load(ks_ptr)).to(kc_ptr.dtype.element_ty)
        v8 = (tl.load(row + (HQ + HKV) * D + hp * D + c).to(tl.float32) / tl.load(vs_ptr)).to(vc_ptr.dtype.element_ty)
        loc = tl.load(loc_ptr + b)
        tl.store(kc_ptr + (loc * HKV + hp) * D + c, k8)
        tl.store(vc_ptr + (loc * HKV + hp) * D + c, v8)
        s_new = tl.sum(q8.to(tl.float32) * k8.to(tl.float32)[None, :], 1) * qk_scale
        m_new = tl.maximum(m_i, s_new)
        alpha = tl.exp2(m_i - m_new)
        p_new = tl.exp2(s_new - m_new)
        acc = acc * alpha[:, None] + p_new[:, None] * v8.to(tl.float32)[None, :]
        l_i = l_i * alpha + p_new
        m_i = m_new
    tl.extra.cuda.gdc_launch_dependents()
    o = tl.sum(tl.reshape(tl.where(own, acc, 0.0), (R, 2, D)), 1) * tl.load(vs_ptr)
    d = tl.arange(0, D)
    part = ((p * HKV + hp + rh) * G + r % G).to(tl.int64)
    tl.store(o_ptr + part[:, None] * D + d[None, :], o, mask=valid)
    tl.store(m_ptr + part, m_i, mask=valid)
    tl.store(l_ptr + part, l_i, mask=valid)


@triton.jit
def _combine_fdb_kernel(o_ptr, m_ptr, l_ptr, qkv_ptr, seq_ptr, out_ptr, B, NPT,
                    G: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr, BN: tl.constexpr, BP: tl.constexpr,
                    BS: tl.constexpr, EPS: tl.constexpr):
    """Program (request, KV head): merge that request's programs' partials for all G query heads, then
    RMSNorm(head) * sigmoid(gate)."""
    D: tl.constexpr = 64
    W: tl.constexpr = (2 * HQ + 2 * HKV) * D
    b = tl.program_id(0)
    h = tl.program_id(1)
    g = tl.arange(0, G)
    d = tl.arange(0, D)
    hd = h * G + g
    gate_off = b.to(tl.int64) * W + (HQ + 2 * HKV) * D
    gate_early = tl.load(qkv_ptr + gate_off + (hd * D)[:, None] + d[None, :])
    tl.extra.cuda.gdc_launch_dependents()
    tl.extra.cuda.gdc_wait()
    rb = tl.arange(0, BP)
    sl = tl.load(seq_ptr + rb, mask=rb < B, other=0)
    total = tl.sum(sl, 0)
    chunk = tl.cdiv(tl.cdiv(total, NPT), BN) * BN
    nb = tl.where(rb < B, tl.maximum(tl.cdiv(sl, chunk), 1), 0)
    pre = tl.sum(tl.where(rb < b, nb, 0), 0)
    S = tl.sum(tl.where(rb == b, nb, 0), 0)
    mx = tl.full((G,), float("-inf"), tl.float32)
    for s0 in range(0, S, BS):
        si = s0 + tl.arange(0, BS)
        idx = (((pre + si) * HKV + h) * G).to(tl.int64)[:, None] + g[None, :]
        mm = tl.load(m_ptr + idx, mask=(si < S)[:, None], other=float("-inf"))
        mx = tl.maximum(mx, tl.max(mm, 0))
    num = tl.zeros((G, D), tl.float32)
    den = tl.zeros((G,), tl.float32)
    for s0 in range(0, S, BS):
        si = s0 + tl.arange(0, BS)
        ok = (si < S)[:, None]
        idx = (((pre + si) * HKV + h) * G).to(tl.int64)[:, None] + g[None, :]
        mm = tl.load(m_ptr + idx, mask=ok, other=float("-inf"))
        ll = tl.load(l_ptr + idx, mask=ok, other=0.0)
        w = tl.where(mm == float("-inf"), 0.0, tl.exp2(mm - mx[None, :]))
        oo = tl.load(o_ptr + idx[:, :, None] * D + d[None, None, :], mask=ok[:, :, None], other=0.0)
        num += tl.sum(oo * w[:, :, None], 0)
        den += tl.sum(ll * w, 0)
    a = num / den[:, None]
    a = a * tl.rsqrt(tl.sum(a * a, 1) / D + EPS)[:, None]
    a = a / (1.0 + tl.exp(-gate_early.to(tl.float32)))
    tl.store(out_ptr + b.to(tl.int64) * (HQ * D) + (hd * D)[:, None] + d[None, :], a.to(tl.bfloat16))


# (layer, q_len, batch) -> (kind, BN, target programs, warps, stages); measured on our H200 (v7, Oct 23)
# fd: fused-prologue decode; fdnp: fd + a separate new-token split; fdb: fd, length-balanced (target = NPT); ver: Triton verify + per-head combine;
# vergc: Triton verify + grouped (per KV head) combine. Full q_len 8 batch >= 16 takes av_verify when it builds;
# sliding decode at batch <= _SL_MAX_BATCH takes lib/attn_sliding.py's one-launch kernel when it is bundled.
_ATT_PICK = {
    ("sliding", 1, 1): ("fdnp", 128, 256, 4, 3), ("sliding", 1, 16): ("fdnp", 128, 128, 4, 3),
    ("sliding", 1, 32): ("fdnp", 128, 128, 4, 3), ("full", 1, 1): ("fd", 128, 128, 4, 3),
    ("full", 1, 16): ("fd", 64, 512, 2, 3), ("full", 1, 32): ("fdb", 64, 512, 2, 3),
    ("sliding", 8, 1): ("ver", 64, 128, 4, 3), ("sliding", 8, 16): ("vergc", 128, 256, 4, 5),
    ("sliding", 8, 32): ("vergc", 128, 256, 4, 5), ("full", 8, 1): ("ver", 128, 256, 4, 5),
    ("full", 8, 16): ("vergc", 128, 256, 4, 5), ("full", 8, 32): ("vergc", 128, 256, 4, 5),
}
# batch <= this: the one-launch sliding kernel wins (b1 6.5 vs 7.1, b16 9.8 vs 10.5 us); at b32 the 8-CTA
# clusters need more than one wave and fdnp is faster
_SL_MAX_BATCH = 24
# sliding verify at batch <= this: lib/attn_sliding.py one-launch verify, one cluster per (request, KV head)
_SL_VER_MAX_BATCH = 0
# lib/attn_slv.py one-kernel sliding verify: b1 12.2 vs 12.7, b16 17.5 vs 20.0 raw us (v18); b32 with nb=1 loses (2 waves),
# with nb=2 (8-CTA clusters, 2 key slices per CTA) wins: paired raw -2.8..-3.1% x3 vs this file's Triton path (attn lane,
# Oct 25, muse_attention_decode/lab/prof/slv10_lq_recap.txt)
_SLV_MAX_BATCH = 32
_SLV_NB2_ABOVE = 16
# Triton verify: blocks of cached K/V prefetched into L2 while the prologue runs (attention-5). -1 = per shape:
# batch <= 4: 2 blocks (sliding; b1 14.3 -> 13.6 us raw) / 1 (full; 24.4 -> 24.1); batch 16/32 lose (+0.2..0.8): off
_ATT_PREF = -1
# Triton verify, one masked loop instead of the peeled three (lab A/B only): sliding b1 13.4 -> 13.1 us raw in-process
# but inconclusive in the local judge (13.3-13.7 vs 13.5-13.7); b16/b32/full b1 lose. Off.
_ATT_ONE = 0
# split combine: one load round for S <= 128 splits (attention-5)
# Triton verify max-free (QK-norm score bound, attn lane Oct 24): bf16 P, no running max (lab A/B)
_ATT_MF = False
_ATT_FB2 = not os.environ.get("OKC_AB_NO_FB2")  # lab A/B switch
_ATT_FBB = not os.environ.get("OKC_AB_NO_FBB")  # lab A/B switch: full decode 2 <= batch <= 64 on lib/attn_fbb.py
_ATT_ONEPASS = True  # full decode b1 19.9 -> 18.5, full verify b1 23.9 -> 22.2, sliding verify b1 13.4 -> 12.7 us raw


def _att_pick(window, q_len, batch, block_diag_ok):
    layer = "sliding" if window else "full"
    ql = 1 if q_len == 1 else 8
    near = min((abs(k[2] - batch), k) for k in _ATT_PICK if k[0] == layer and k[1] == ql)[1]
    kind, bn, t, w, st = _ATT_PICK[near]
    if kind == "fdb" and window:
        kind = "fd"
    if kind in ("fd", "fdnp", "fdb") and not block_diag_ok:
        kind, bn, t, w, st = "ver", 128, 256, 4, 5
    return kind, bn, t, w, st


def gated_attention_decode(qkv, positions, cache_loc, seq_lens, page_table, k_cache, v_cache, k_scale, v_scale,
                           q_len, num_q_heads, num_kv_heads, page_size, window, rope_theta, qk_scale_factor,
                           sm_scale):
    """qkv bf16 [B, L, (2*Hq+2*Hkv)*64] (q | k | v | gate per token); positions, cache_loc int64 [B*L];
    seq_lens int32 [B] (cached tokens before the block); page_table int32 [B, max_pages];
    k_cache, v_cache E4M3 [pages, page_size, Hkv, 64] (written in place); k_scale, v_scale fp32 [].
    window 0 = full attention; rope_theta 0 = no RoPE. Returns bf16 [B, L, Hq*64]:
    rmsnorm(softmax(q k^T * sm_scale * qk_scale_factor) v) * sigmoid(gate)."""
    batch = qkv.shape[0]
    # full decode at batch 1: lib/attn_fb2.py one-kernel (attention v29c official 2.322; -12% paired on this shape)
    if (_ATT_FB2 and not window and q_len == 1 and batch == 1 and not rope_theta
            and "full_decode_b1" in globals()):
        out = full_decode_b1(qkv, cache_loc, seq_lens, page_table, k_cache, v_cache, k_scale, v_scale,
                             num_q_heads, num_kv_heads, page_size, sm_scale, qk_scale_factor)
        if out is not None:
            return out
    # full decode at batch >= 2: lib/attn_fbb.py one-kernel (fb2 over the concatenated requests; b16 -5.3%, b32 -3%
    # paired vs fd + combine / fdb, muse_attention_decode/lab/prof/fbb4.txt)
    if (_ATT_FBB and not window and q_len == 1 and batch >= 2 and not rope_theta
            and "full_decode_batched" in globals()):
        out = full_decode_batched(qkv, cache_loc, seq_lens, page_table, k_cache, v_cache, k_scale, v_scale,
                                  num_q_heads, num_kv_heads, page_size, sm_scale, qk_scale_factor)
        if out is not None:
            return out
    if window and q_len == 8 and batch <= _SLV_MAX_BATCH and "sliding_verify_slv" in globals():
        out = sliding_verify_slv(qkv, positions, cache_loc, seq_lens, page_table, k_cache, v_cache, k_scale, v_scale,
                                 q_len, num_q_heads, num_kv_heads, page_size, window, rope_theta, qk_scale_factor,
                                 sm_scale, nb=2 if batch > _SLV_NB2_ABOVE else 1)
        if out is not None:
            return out
    if window and q_len == 8 and batch <= _SL_VER_MAX_BATCH and "sliding_attention_decode" in globals():
        out = sliding_attention_decode(qkv, positions, cache_loc, seq_lens, page_table, k_cache, v_cache, k_scale,
                                       v_scale, q_len, num_q_heads, num_kv_heads, page_size, window, rope_theta,
                                       qk_scale_factor, sm_scale, nw=2)
        if out is not None:
            return out
    # batch > _SL_MAX_BATCH: the one-launch kernel's cluster-free merge where its grid fills whole waves (b25..33 on
    # 132 SMs: b32 0.91x raw vs fdnp + combine, attn lane Oct 26 s2, lib/attn_sliding.py sl_decode_gm)
    if (window and q_len == 1 and "sliding_attention_decode" in globals()
            and (batch <= _SL_MAX_BATCH or ("sl_decode_gm" in globals() and sl_decode_gm(batch, q_len, qkv.device)))):
        out = sliding_attention_decode(qkv, positions, cache_loc, seq_lens, page_table, k_cache, v_cache, k_scale,
                                       v_scale, q_len, num_q_heads, num_kv_heads, page_size, window, rope_theta,
                                       qk_scale_factor, sm_scale)
        if out is not None:
            return out
    hq, hkv, length = num_q_heads, num_kv_heads, q_len
    g = hq // hkv
    tokens = batch * length
    dev = qkv.device
    rope = bool(rope_theta)
    bd_ok = length == 1 and hkv % 2 == 0 and 2 * g >= 16 and (2 * g) & (2 * g - 1) == 0
    kind, BN, target, warps, stages = _att_pick(window, length, batch, bd_ok)
    scale = sm_scale * qk_scale_factor * _ATT_LOG2E
    if kind == "fdb" and batch <= 64:
        NP = target + batch
        n = NP * hkv * g
        o = torch.empty((n, 64), dtype=torch.float32, device=dev)
        m = torch.empty((n,), dtype=torch.float32, device=dev)
        l = torch.empty_like(m)
        inv = _inv_freq(rope_theta, dev) if rope else k_scale
        BP = max(16, triton.next_power_of_2(batch))
        _attn_fdb_kernel[(NP, hkv // 2)](
            qkv, positions, cache_loc, inv, k_cache, v_cache, page_table, seq_lens, k_scale, v_scale, o, m, l,
            page_table.stride(0), batch, target, scale, G=g, HQ=hq, HKV=hkv, PAGE=page_size, ROPE=rope, BN=BN,
            EPS=_ATT_EPS, BP=BP, num_warps=warps, num_stages=stages)
        out = torch.empty((batch, 1, hq * 64), dtype=torch.bfloat16, device=dev)
        _combine_fdb_kernel[(batch, hkv)](o, m, l, qkv, seq_lens, out, batch, target, G=g, HQ=hq, HKV=hkv, BN=BN,
                                          BP=BP, BS=16, EPS=_ATT_EPS, num_warps=4, launch_pdl=True)
        return out
    if kind == "fdb":
        kind = "fd"
    if kind in ("fd", "fdnp"):
        # Decode: the prologue is fused into the attention kernel (2 launches).
        keys_max = page_table.shape[1] * page_size
        if window:
            keys_max = min(keys_max, window)
        S = max(1, min(round(target / (batch * hkv // 2)), 1024, triton.cdiv(keys_max, BN)))
        newprog = kind == "fdnp"
        SP = S + newprog
        n = batch * hkv * SP * g
        o = torch.empty((n, 64), dtype=torch.float32, device=dev)
        m = torch.empty((n,), dtype=torch.float32, device=dev)
        l = torch.empty_like(m)
        inv = _inv_freq(rope_theta, dev) if rope else k_scale
        _attn_fd_kernel[(batch, hkv // 2, SP)](
            qkv, positions, cache_loc, inv, k_cache, v_cache, page_table, seq_lens, k_scale, v_scale, o, m, l,
            page_table.stride(0), S, scale, G=g, HQ=hq, HKV=hkv, PAGE=page_size, WINDOW=window, ROPE=rope,
            BN=BN, EPS=_ATT_EPS, NEWPROG=newprog, num_warps=warps, num_stages=stages)
        out = torch.empty((batch, 1, hq * 64), dtype=torch.bfloat16, device=dev)
        one = _ATT_ONEPASS and SP <= 128
        _combine_kernel[(batch, hq)](o, m, l, qkv, out, SP, L=1, G=g, HQ=hq, HKV=hkv, BM=g,
                                     BS=triton.next_power_of_2(SP) if one else min(64, triton.next_power_of_2(SP)),
                                     EPS=_ATT_EPS, PDL=True, ONEPASS=one, num_warps=4, launch_pdl=True)
        return out
    if not window and length == 8 and batch <= _VQ_MAX_BATCH:
        S, BNq, wq, stq = _VQ_CFG
        S = int(max(1, min(S, triton.cdiv(page_table.shape[1] * page_size, BNq))))
        BM = max(16, triton.next_power_of_2(g * length))
        n = batch * hkv * S * BM
        o = torch.empty((n, 64), dtype=torch.float16, device=dev)
        m = torch.empty((n,), dtype=torch.float32, device=dev)
        l = torch.empty_like(m)
        _attn_vq_kernel[(batch, hkv, S)](
            qkv, cache_loc, k_cache, v_cache, page_table, seq_lens, k_scale, v_scale, o, m, l, page_table.stride(0), S,
            scale, L=length, G=g, HQ=hq, HKV=hkv, PAGE=page_size, BM=BM, BN=BNq, EPS=_ATT_EPS, num_warps=wq,
            num_stages=stq)
        out = torch.empty((batch, length, hq * 64), dtype=torch.bfloat16, device=dev)
        _combine_h_kernel[(tokens, hq)](o, m, l, qkv, out, S, L=length, G=g, HQ=hq, HKV=hkv, BM=BM,
                                        BS=triton.next_power_of_2(S), EPS=_ATT_EPS, num_warps=4, launch_pdl=True)
        return out
    q = torch.empty((tokens, hq, 64), dtype=_ATT_FP8, device=dev)
    inv = _inv_freq(rope_theta, dev) if rope else k_scale
    _prologue_kernel[(tokens,)](qkv, positions, cache_loc, k_cache, v_cache, k_scale, v_scale, inv, q,
                                HQ=hq, HKV=hkv, ROPE=rope, Q_FP8=True, EPS=_ATT_EPS, PDL=True, num_warps=4)
    if not window and length == 8 and "attn_verify_full" in globals():
        # full-layer verify, batch 9..32: lib/attn_verify.py (e4m3 P.V, overlapped, length-balanced; attention-4)
        out = attn_verify_full(qkv, q, seq_lens, page_table, k_cache, v_cache, k_scale, v_scale, hq, hkv, page_size,
                               scale)
        if out is not None:
            return out
    keys_max = page_table.shape[1] * page_size
    if window:
        keys_max = min(keys_max, window + length)
    if kind == "bd":
        S = max(1, min(round(target / (batch * hkv // 2)), 1024, triton.cdiv(keys_max, BN)))
        BM = g
        n = batch * hkv * S * BM
        o = torch.empty((n, 64), dtype=torch.float32, device=dev)
        m = torch.empty((n,), dtype=torch.float32, device=dev)
        l = torch.empty_like(m)
        _attn_bd_kernel[(batch, hkv // 2, S)](
            q, k_cache, v_cache, page_table, seq_lens, k_scale, v_scale, o, m, l, page_table.stride(0), S, scale,
            G=g, HQ=hq, HKV=hkv, PAGE=page_size, WINDOW=window, BN=BN, BMP=g, PDL=True,
            num_warps=warps, num_stages=stages, launch_pdl=True)
    else:
        BM = max(16, triton.next_power_of_2(g * length))
        if _av_ok(window, length, batch, hq, hkv, dev):
            # ~128 CTAs (one per SM, 205 KB of shared memory each): b16 -> 8 splits, b32 -> 4
            S = int(max(1, min(round(128 / (batch * hkv // 2)), triton.cdiv(keys_max, 128))))
            n = batch * hkv * S * BM
            o = torch.empty((n, 64), dtype=torch.float32, device=dev)
            m = torch.empty((n,), dtype=torch.float32, device=dev)
            l = torch.empty_like(m)
            _av_module().av_verify(q, k_cache, v_cache, page_table, seq_lens, k_scale, v_scale, o, m, l, S, scale,
                                   hkv, page_size)
            out = torch.empty((batch, length, hq * 64), dtype=torch.bfloat16, device=dev)
            _combine_kernel[(tokens, hq)](o, m, l, qkv, out, S, L=length, G=g, HQ=hq, HKV=hkv, BM=BM,
                                          BS=min(64, triton.next_power_of_2(S)), EPS=_ATT_EPS, PDL=True, num_warps=4,
                                          launch_pdl=True)
            return out
        S = int(max(1, min(max(1, round(target / (batch * hkv))), 1024, triton.cdiv(keys_max, BN))))
        n = batch * hkv * S * BM
        o = torch.empty((n, 64), dtype=torch.float32, device=dev)
        m = torch.empty((n,), dtype=torch.float32, device=dev)
        l = torch.empty_like(m)
        _attn_verify_kernel[(batch, hkv, S)](
            q, k_cache, v_cache, page_table, seq_lens, k_scale, v_scale, o, m, l, page_table.stride(0), S, scale,
            L=length, G=g, HQ=hq, HKV=hkv, PAGE=page_size, WINDOW=window, BM=BM, BN=BN, LAZY=False, PDL=True,
            PREF=_ATT_PREF if _ATT_PREF >= 0 else ((2 if window else 1) if batch <= 4 else 0),
            ONE=_ATT_ONE > 0, MF=_ATT_MF and 64.0 * 1.0625 ** 2 * abs(scale) + 1.0 < 120.0,
            num_warps=warps, num_stages=stages, launch_pdl=True)
    out = torch.empty((batch, length, hq * 64), dtype=torch.bfloat16, device=dev)
    if kind == "vergc":
        _combine_g_kernel[(tokens, hkv)](o, m, l, qkv, out, S, L=length, G=g, HQ=hq, HKV=hkv, BM=BM,
                                         BS=min(16, triton.next_power_of_2(S)), EPS=_ATT_EPS, PDL=True, num_warps=4,
                                         launch_pdl=True)
        return out
    one = _ATT_ONEPASS and S <= 128
    _combine_kernel[(tokens, hq)](o, m, l, qkv, out, S, L=length, G=g, HQ=hq, HKV=hkv, BM=BM,
                                  BS=triton.next_power_of_2(S) if one else min(64, triton.next_power_of_2(S)),
                                  EPS=_ATT_EPS, PDL=True, ONEPASS=one, num_warps=4, launch_pdl=True)
    return out


if __name__ == "__main__":
    # Self-check against plain torch on a small scattered cache: decode and verify, sliding and full.
    torch.manual_seed(0)
    dev = "cuda"
    for batch, length, window, theta in [(3, 1, 2048, 500000.0), (2, 1, 0, 0.0), (2, 8, 0, 0.0), (3, 8, 2048, 500000.0),
                                         (16, 8, 0, 0.0), (32, 8, 0, 0.0), (32, 1, 0, 0.0)]:  # b16/b32 q_len 8: attn_verify; b32 q_len 1: fdb
        hq, hkv, ctx = 16, 2, 5000
        seq = torch.randint(ctx // 2, ctx, (batch,), device=dev)
        maxp = ctx + length
        perm = torch.randperm(batch * maxp, device=dev).to(torch.int32)
        pt = perm.view(batch, maxp)
        kc = torch.randn((batch * maxp, 1, hkv, 64), device=dev).to(_ATT_FP8)
        vc = torch.randn((batch * maxp, 1, hkv, 64), device=dev).to(_ATT_FP8)
        qkv = torch.randn((batch, length, (2 * hq + 2 * hkv) * 64), device=dev).to(torch.bfloat16)
        pos = (seq[:, None] + torch.arange(length, device=dev)).reshape(-1)
        loc = torch.gather(pt.long(), 1, pos.view(batch, length)).reshape(-1)
        one = torch.tensor(1.0, device=dev)
        out = gated_attention_decode(qkv, pos, loc, seq.to(torch.int32), pt, kc, vc, one, one, length, hq, hkv, 1,
                                     window, theta, 5.4730064863875, 0.125)
        # reference
        qi, ki, vi, gate = qkv.split([hq * 64, hkv * 64, hkv * 64, hq * 64], -1)
        rms = lambda x: x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + _ATT_EPS)
        q = rms(qi.reshape(batch, length, hq, 64))
        def rope(x, p):
            ang = p.float()[..., None] * _inv_freq(theta, dev)
            c, s = ang.cos().unsqueeze(-2), ang.sin().unsqueeze(-2)
            e, o_ = x[..., 0::2], x[..., 1::2]
            return torch.stack([e * c - o_ * s, e * s + o_ * c], -1).flatten(-2)
        if theta:
            q = rope(q, pos.view(batch, length))
        ref = torch.empty((batch, length, hq, 64), device=dev)
        kf, vf = kc.view(-1, hkv, 64).float(), vc.view(-1, hkv, 64).float()
        for b in range(batch):
            n = int(seq[b]) + length
            rows = pt[b, :n].long()
            for j in range(length):
                p = int(seq[b]) + j
                t = torch.arange(n, device=dev)
                vis = t <= p
                if window:
                    vis &= t > p - window
                att = torch.einsum("kgd,tkd->kgt", q[b, j].view(hkv, hq // hkv, 64) * 5.4730064863875, kf[rows]) * 0.125
                att = att.masked_fill(~vis, float("-inf")).softmax(-1)
                ref[b, j] = torch.einsum("kgt,tkd->kgd", att, vf[rows]).reshape(hq, 64)
        ref = (rms(ref) * torch.sigmoid(gate.float()).view(batch, length, hq, 64)).reshape(batch, length, -1)
        err = float((out.float() - ref).norm() / ref.norm())
        print(f"batch {batch} q_len {length} window {window}: rel L2 {err:.3e}")
        assert err < 0.15, err  # the judge: 2.5x the reference's own FP8-query error, capped at 0.15
    print("ok")
# ---- end lib/attn_decode.py ----
# ---- begin lib/vj_attn.py (bundled from okc/lib) ----
# lib/vj_attn.py: vjeux's muse_attention_decode.py (https://github.com/vjeux/okc-2026/blob/3fa2f6b/muse_attention_decode.py, sha256 0cc4a0668acf7553).
# Copyright (c) 2026 vjeux (team vjeux), licensed under the Apache License, Version 2.0
# (http://www.apache.org/licenses/LICENSE-2.0). Regenerate: python3 lab/vjeux/mk_lib.py attention
# Modified by okc only by prefixing the 34 top-level names it defines with `_vja_` (lab/vjeux/mk_lib.py), so it bundles beside our kernels; the okc problem tag line is dropped.
"""Gated attention decode for Muse Spark Open: one fused CUDA kernel per call.

Each CTA takes one request, one pair of KV heads (its 16 query heads) and one contiguous range of
cached positions (split-KV). It normalizes the queries (and RoPE on sliding layers), builds the
block's new keys/values (normalized, RoPE, FP8) and writes them to the cache, streams its range of
the paged FP8 cache through shared memory (cp.async, 4 stages), computes QK^T with FP8 tensor-core
MMAs (queries rounded to E4M3, as FA3 does) and PV with FP16 MMAs (P in FP16, V exact in FP16), with
an online softmax. Splits are merged with FP32 atomics after rescaling to a fixed reference (QK-norm
bounds the logits); the last CTA of each (request, KV pair) normalizes, applies rmsnorm *
sigmoid(gate) and writes the output, then zeroes the workspace for the next call.
"""

import math
from typing import TypedDict

import torch


class _vja_Config(TypedDict):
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


class _vja_Inputs(TypedDict):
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
    config: _vja_Config


_vja_CUDA_SRC = r"""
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
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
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
#endif
}
// the same with scale-d = 0 and write-only accumulators: the previous tile's (masked) scores do not feed this
// wgmma, so ptxas sees no non-wgmma definition of its accumulators inside the pipeline (warning C7515, which
// serializes every wgmma of the function)
__device__ __forceinline__ void wgmma_m64n64k32_e4m3_ss_z(float* d, uint64_t da, uint64_t db) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
      "%32, %33, p, 1, 1;\n}\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]),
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
    const int t0 = start + i * TILE;
    const int lo = max(t0, seq), hi = min(t0 + TILE, end);
    if (lo < hi) {   // same for every consumer thread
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
  };
  auto ws_acquire = [&](int i, int st) {
    mbar_wait_full(&S.full[st], ((tb + i) / STAGES) & 1);
    const int t0 = start + i * TILE;
    const int lo = max(t0, seq), hi = min(t0 + TILE, end);
    if (lo < hi) {   // same for every consumer thread
      for (int e = tid; e < (hi - lo) * 8; e += NT) {
        const int pos = lo + (e >> 3), c = e & 7, r = pos - t0;
        const int sw = ((c ^ (r & 7)) << 4);
        *reinterpret_cast<uint4*>(S.k + st * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.kn + (pos - seq) * ROWB + c * 16);
        if constexpr (!PTR)   // (OKC_PTR: the producers patch the values before their transpose)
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
      uint32_t pa[4][4];
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        pa[ks][0] = ex2h2(fmaf(s[8 * ks], ssc, -dlo), fmaf(s[8 * ks + 1], ssc, -dlo));
        pa[ks][1] = ex2h2(fmaf(s[8 * ks + 2], ssc, -dhi), fmaf(s[8 * ks + 3], ssc, -dhi));
        pa[ks][2] = ex2h2(fmaf(s[8 * ks + 4], ssc, -dlo), fmaf(s[8 * ks + 5], ssc, -dlo));
        pa[ks][3] = ex2h2(fmaf(s[8 * ks + 6], ssc, -dhi), fmaf(s[8 * ks + 7], ssc, -dhi));
      }
#pragma unroll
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
      uint32_t pa[4][4];
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        pa[ks][0] = ex2h2(fmaf(s[8 * ks], ssc, -dlo), fmaf(s[8 * ks + 1], ssc, -dlo));
        pa[ks][1] = ex2h2(fmaf(s[8 * ks + 2], ssc, -dhi), fmaf(s[8 * ks + 3], ssc, -dhi));
        pa[ks][2] = ex2h2(fmaf(s[8 * ks + 4], ssc, -dlo), fmaf(s[8 * ks + 5], ssc, -dlo));
        pa[ks][3] = ex2h2(fmaf(s[8 * ks + 6], ssc, -dhi), fmaf(s[8 * ks + 7], ssc, -dhi));
      }
      float* od = &o[0][0][0];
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
        rank = (other > 0 && other - 1 < c) ? 1 : 0;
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
  if (w0g) {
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
        rank = (other > 0 && other - 1 < c) ? 1 : 0;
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
  if (SEGK > 0 && !fpart) {   // virtual -> real key positions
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
  static EncodeTiledFn encode = nullptr;
  if (!encode) {
    void* fn = nullptr;
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &fn, cudaEnableDefault, &q);
    TORCH_CHECK(fn != nullptr, "cuTensorMapEncodeTiled unavailable");
    encode = reinterpret_cast<EncodeTiledFn>(fn);
  }
  return encode;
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
  static EncodeTiledFn encode = nullptr;
  if (!encode) {
    void* fn = nullptr;
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &fn, cudaEnableDefault, &q);
    TORCH_CHECK(fn != nullptr, "cuTensorMapEncodeTiled unavailable");
    encode = reinterpret_cast<EncodeTiledFn>(fn);
  }
  CUtensorMap m;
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
"""

_vja_CPP_SRC = r"""
void run(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor k_cache,
         torch::Tensor v_cache, torch::Tensor page_table, torch::Tensor k_scale, torch::Tensor v_scale,
         torch::Tensor inv_freq, torch::Tensor out, torch::Tensor ws_acc, torch::Tensor ws_l,
         torch::Tensor ws_cnt, int64_t B, int64_t L, int64_t Hq, int64_t Hkv, int64_t P, int64_t window,
         int64_t rope, int64_t n_splits, int64_t flat, int64_t nc, double scale_log2,
         std::optional<torch::Tensor> dbg, int64_t cs, int64_t ncl, torch::Tensor scratch, torch::Tensor bar,
         int64_t tma);
"""

_vja__MOD = None
_vja__INV_FREQ = {}
_vja__WS = {}
_vja__NUM_SMS = {}
_vja_LOG2E = 1.4426950408889634


def _vja__build(tag="", flags=()):
    from torch.utils.cpp_extension import load_inline
    major, minor = torch.cuda.get_device_capability()
    arch = f"{major}{minor}" + ("a" if major >= 9 else "")
    return load_inline(
        name=f"okc_attn_v298{tag}_{arch}",
        cpp_sources=_vja_CPP_SRC,
        cuda_sources=_vja_CUDA_SRC,
        functions=["run"],
        extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}", f"-DOKC_SM90={1 if major >= 9 else 0}",
                           "--expt-relaxed-constexpr", *flags],
        verbose=False,
    )


def _vja__module():
    global _vja__MOD
    if _vja__MOD is None:
        _vja__MOD = _vja__build()
    return _vja__MOD


def _vja__inv_freq(theta, device):
    key = (float(theta), str(device))
    t = _vja__INV_FREQ.get(key)
    if t is None:
        if theta:
            t = 1.0 / (theta ** (torch.arange(0, 64, 2, device=device).float() / 64))
        else:
            t = torch.zeros(32, device=device)
        _vja__INV_FREQ[key] = t.float().contiguous()
    return t


def _vja__workspace(n_rows, device):
    """Persistent FP32 accumulators (zero between calls: the last CTA resets them)."""
    key = str(device)
    ws = _vja__WS.get(key)
    if ws is None or ws[0].numel() < n_rows * 64:
        n = max(n_rows, 1 << 15)
        ws = (torch.zeros(n * 64, dtype=torch.float32, device=device),
              torch.zeros(n, dtype=torch.float32, device=device),
              torch.zeros(n, dtype=torch.int32, device=device))
        _vja__WS[key] = ws
    return ws


def _vja__num_sms(device):
    key = str(device)
    if key not in _vja__NUM_SMS:
        _vja__NUM_SMS[key] = torch.cuda.get_device_properties(device).multi_processor_count
    return _vja__NUM_SMS[key]


# per-shape launch overrides measured on the judge's H200: (batch, q_len, sliding, kv pairs) -> plan fields
_vja__TUNED = {
    # (Oct 26 14:16-14:21, podbench_multi 15 rounds x2: b32 q8 sliding at 4 splits per request -- 128 CTAs, one per SM --
    # 16.10 -> 15.50 us; 3 splits +13%, 5 +10.6%, 6 +3.1%: since the faster per-request q8 loop (LATESYNCN, QKFIRST))
    (32, 8, True, 1): dict(n_splits=4, nc=1, coop=1),
    # (Oct 26 14:44-14:48: b1 q1 full with the cooperative finalize over 8 copies: GPU-1 plan sweep -1.6%, podbench_multi
    # 12 rounds 12.30 -> 12.00 us; coop with 1/2/4 copies +26/+16/+4%: same-address red serialization of 250 splits)
    (1, 1, False, 1): dict(nc=8, coop=1, n_splits=252),   # (experiment: 252 instead of 264 splits)
}


_vja_OKC_FLATCOOP = 1
_vja_OKC_PDL = 0      # launch with programmatic dependent launch (for a fused layer: overlaps the qkv GEMM's tail)
_vja_OKC_FLAT1B = 0   # q_len 1, one full-layer request: flat kernel (Oct 26 00:14: the per-request coop plan, 264 splits, 4 copies, is now faster: f1 13.2 -> 12.6 us)
_vja_OKC_PLAIN8 = 1   # q_len 8 sliding, >= 16 requests: plain split-KV, ~1 CTA per SM
_vja_OKC_F2 = 0   # must match the CUDA macro OKC_F2 (q_len 8 flat: 1 CTA per SM, two streams)
_vja_OKC_S2 = 0   # must match the CUDA macro OKC_S2 (q_len 8 per-request kernels: 2 streams, 1 CTA per SM)
_vja_OKC_W0_L1 = 1024   # flat: first CTA's share on each SM, /1024 (uneven shares measured slower: the faster CTA is not always the first)
_vja_OKC_W0_PR = 1024   # per-request coop grids, one request, more splits than SMs: first-wave tile weight /1024
_vja_OKC_W0_L8 = 1135   # q_len 8 flat: the lower-blockIdx CTA of each SM takes 1135/2048 (Oct 25 re-sweeps: bottom 1130-1140; 1180 overloads it)


def _vja__plan(B, pairs, L, window, max_pages, P, device):
    """Launch plan for a shape: n_splits CTAs per (request, KV pair) or, flat, per KV pair over all
    requests; clusters of cs CTAs reduce through DSMEM (ncl clusters per request); nc workspace copies."""
    sms = _vja__num_sms(device)
    target = 2 * sms
    if not window and 1 < B <= 512:
        # full layer, several requests: equal shares of all requests' keys, one CTA pass per SM pair;
        # several workspace copies spread the end-of-run atomics (H200: b32 L1 206 us with 8 vs 237 with 1)
        ft = sms if (L == 8 and _vja_OKC_F2 and torch.cuda.get_device_capability(device)[0] >= 9) else target
        # one workspace copy since the 16-byte merge atomics and the parity barriers (v101: q_len 1 b16 91.4 -> 90.0,
        # b32 167.7 -> 166.1 with 264 CTAs; q_len 8 b32 199.6 -> 198.0); single requests keep their copies (contention)
        return dict(n_splits=max(1, ft // pairs), flat=1, cs=0, ncl=1, nc=1)
    keys_max = min(window + L - 1, max_pages * P) if window else max_pages * P
    tiles = max(1, (keys_max + 63) // 64)
    reqs = B * pairs
    if L == 8 and _vja_OKC_S2 and torch.cuda.get_device_capability(device)[0] >= 9:
        target = sms   # two tile streams per CTA, one CTA per SM (the kernel's OKC_S2)
    if not window:
        if L == 1 and B == 1 and _vja_OKC_FLAT1B:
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
    if L == 8 and reqs < 16 and _vja_OKC_PLAIN8:
        # q_len 8, few requests: plain split-KV with one tile per CTA and the cooperative finalize (every CTA
        # normalizes a slice of the 128 rows) beats clusters since the inlined finalizes (H200 b1: 13.0 -> 10.2 us)
        n = max(1, min(tiles, target // reqs))
        return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=1, coop=1)   # (one copy since v101: b1 9.8 -> 9.6 us)
    if L == 8 and reqs >= 16 and _vja_OKC_PLAIN8:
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


_vja__CL = {}


def _vja__cluster_bufs(n_ctas, L, device):
    """sm_80 emulation buffers for the cluster path (unused on sm_90 beyond a pointer)."""
    key = str(device)
    need = n_ctas * (L * 16 * 64 + 1024)
    cur = _vja__CL.get(key)
    if cur is None or cur[0].numel() < need or cur[1].numel() < n_ctas:
        cur = (torch.zeros(max(need, 1 << 20), dtype=torch.float32, device=device),
               torch.zeros(max(n_ctas, 1 << 12), dtype=torch.int32, device=device))
        _vja__CL[key] = cur
    return cur


def _vja__launch(data, dbg=None, _mod=None, pdl=None, **override):
    cfg = data["config"]
    B, L = cfg["batch"], cfg["q_len"]
    hq, hkv, d, P = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"], cfg["page_size"]
    qkv = data["qkv"]
    device = qkv.device
    pairs = hkv // 2
    window = cfg["window"]
    page_table = data["page_table"]
    out = torch.empty((B, L, hq * d), dtype=torch.bfloat16, device=device)
    plan = _vja__plan(B, pairs, L, window, page_table.shape[1], P, device)
    tuned = _vja__TUNED.get((B, L, bool(window), pairs))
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
        coop = int(plan.get("coop", int(_vja_OKC_FLATCOOP and L == 8 and
                                        n_splits * pairs <= 2 * _vja__num_sms(device))))
    else:
        coop = int(plan.get("coop", 0 if (cs > 1 or n_splits < 64) else
                            int(n_splits * B * pairs <= 2 * _vja__num_sms(device))))
    w0 = int(plan.get("w0", (_vja_OKC_W0_L1 if L == 1 else _vja_OKC_W0_L8) if (flat and (coop or L == 1)) else
                      (_vja_OKC_W0_PR if (coop and not flat and B * pairs == 1) else 1024)))
    use_pdl = _vja_OKC_PDL if pdl is None else bool(pdl)
    tma = int(plan.get("tma", 0)) | (coop << 1) | (min(max(w0, 0), 4095) << 2) | (int(use_pdl) << 16)
    if flat or cs <= 1:
        cs, ncl = 0, 1
    ws_acc, ws_l, ws_cnt = _vja__workspace(B * pairs * nc * L * 16, device)
    n_ctas = n_splits * (1 if flat else B) * pairs
    scratch, bar = _vja__cluster_bufs(n_ctas if cs > 1 else 1, L, device)
    scale_log2 = cfg["sm_scale"] * cfg["qk_scale_factor"] * _vja_LOG2E
    (_mod or _vja__module()).run(qkv, data["seq_lens"], data["cache_loc"], data["k_cache"], data["v_cache"], page_table,
                  data["k_scale"], data["v_scale"], _vja__inv_freq(cfg["rope_theta"], device), out, ws_acc, ws_l,
                  ws_cnt, B, L, hq, hkv, P, window, 1 if cfg["rope_theta"] else 0, n_splits, flat, nc, scale_log2,
                  dbg, cs, ncl, scratch, bar, tma)
    return out


def _vja__supported(cfg):
    P = cfg["page_size"]
    return (cfg["head_dim"] == 64 and cfg["num_q_heads"] == 8 * cfg["num_kv_heads"] and cfg["num_kv_heads"] % 2 == 0
            and cfg["q_len"] in (1, 8) and cfg["batch"] <= 512 and P > 0 and (P & (P - 1)) == 0
            and cfg["batch"] * (cfg["num_kv_heads"] // 2) <= 4096)


def _vja__rms(x, eps=1e-5):
    x = x.float()
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)


def _vja__rope(x, pos, theta):
    d = x.shape[-1]
    inv_freq = 1.0 / (theta ** (torch.arange(0, d, 2, device=x.device).float() / d))
    ang = pos.float()[..., None] * inv_freq
    cos, sin = ang.cos().unsqueeze(-2), ang.sin().unsqueeze(-2)
    even, odd = x[..., 0::2], x[..., 1::2]
    return torch.stack([even * cos - odd * sin, even * sin + odd * cos], -1).flatten(-2)


def _vja__fallback(data):
    """Plain PyTorch path for shapes the CUDA kernel does not cover (other q_len / head layouts)."""
    cfg = data["config"]
    batch, length = cfg["batch"], cfg["q_len"]
    hq, hkv, d, page = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"], cfg["page_size"]
    q_in, k_in, v_in, gate = data["qkv"].split([hq * d, hkv * d, hkv * d, hq * d], -1)
    pos = data["positions"].view(batch, length)
    q = _vja__rms(q_in.reshape(batch, length, hq, d)) * cfg["qk_scale_factor"]
    k = _vja__rms(k_in.reshape(batch, length, hkv, d))
    if cfg["rope_theta"]:
        q, k = _vja__rope(q, pos, cfg["rope_theta"]), _vja__rope(k, pos, cfg["rope_theta"])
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
    out = _vja__rms(out) * torch.sigmoid(gate.float()).view(batch, length, hq, d)
    return out.reshape(batch, length, hq * d).to(torch.bfloat16)


def _vja__fits(data):
    """Sizes the CUDA path's 32-bit indexing covers (caches of any size are fine: 64-bit offsets past 4 GB)."""
    cfg = data["config"]
    out_elems = cfg["batch"] * cfg["q_len"] * cfg["num_q_heads"] * cfg["head_dim"]
    return (data["qkv"].numel() < (1 << 31) and data["page_table"].numel() < (1 << 31) and out_elems < (1 << 31))


def _vja_kernel_fn(data: _vja_Inputs) -> torch.Tensor:
    if not _vja__supported(data["config"]) or not _vja__fits(data):
        return _vja__fallback(data)
    return _vja__launch(data)
# ---- end lib/vj_attn.py ----


def _ours_kernel_fn(data):
    cfg = data["config"]
    return gated_attention_decode(
        data["qkv"], data["positions"], data["cache_loc"], data["seq_lens"], data["page_table"],
        data["k_cache"], data["v_cache"], data["k_scale"], data["v_scale"],
        cfg["q_len"], cfg["num_q_heads"], cfg["num_kv_heads"], cfg["page_size"], cfg["window"],
        cfg["rope_theta"], cfg["qk_scale_factor"], cfg["sm_scale"])

VJX_OURS_VERIFY_SLIDING_MAX_B = 16  # sliding 8-token verify at batch <= this runs our slv kernels


VJX2_TAG, VJX2_FLAGS = "qd0", ("-DOKC_QDIRECT=0",)
_VJX2_MOD = []


def _vjx2_module():
    if not _VJX2_MOD:
        _VJX2_MOD.append(_vja__build(VJX2_TAG, VJX2_FLAGS))
    return _VJX2_MOD[0]


def kernel_fn(data):
    cfg = data["config"]
    if cfg["q_len"] == 8 and cfg["window"] and cfg["batch"] <= VJX_OURS_VERIFY_SLIDING_MAX_B:
        return _ours_kernel_fn(data)
    if not _vja__supported(cfg) or not _vja__fits(data):
        return _vja__fallback(data)
    return _vja__launch(data, _mod=_vjx2_module())


if os.environ.get("OKC_AB_NO_AVF"):
    del attn_verify_full


def _prebuild():
    """Start every CUDA build the scored shapes use (prof/chk_v37.txt: 7 modules, ~45 s each serially).
    Each builder caches its module; the list only changes cold time, never which module runs."""
    calls = [(_vjx2_module, ()),  # vjeux's one fused kernel module (every other shape)
             (_slv_ext, (0, 5, 1, 0, 0, 0, 1, 0)), (_slv_ext, (0, 5, 1, 0, 0, 0, 0, 1)), (_slv_ext, (0, 5, 1, 0, 0, 0, 0, 0, 1, 1))]
    for fn, args in calls:
        try:
            fn(*args)
        except Exception:  # noqa: BLE001  (the real call raises it again)
            pass


# Started by the first kernel_fn call, not at import: a harness that forks after import would lose the pool's threads.
_PB_STARTED = [False]
_kernel_fn_v37 = kernel_fn


def kernel_fn(data):
    if not _PB_STARTED[0]:
        _PB_STARTED[0] = True
        _prebuild()
    return _kernel_fn_v37(data)
