# Copyright 2026 KarLex AI, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Gated GQA attention for the target-verify step (8 query tokens per sequence) over
SGLang's paged FP8 E4M3 KV cache, bit-equal to stock.

``fx_main`` (one CTA per KV head and work unit) applies the QK RMSNorm and RoPE to the
block's queries and keys, stores the block's K / V in FP8, and runs FA3's split-KV
attention with wgmma, using the split count FA3's heuristic would choose (``_plan``)
and FA3's rounding. ``fx_combine`` merges the splits and applies the output
RMSNorm and sigmoid gate. Variants: LOCAL (sliding-window layers), PD (KV tiles per
pipeline step) and QKN (rows per QK-norm work item).
"""

import ctypes
import math

import numpy as np
import torch
from cuda.bindings import driver as _cu

from sglang.srt.layers.muse_spark_hopper.kernels import nvrtc as _nv

SOURCE = r"""
// Shared-memory pipeline: XS K/V stages of 16 KB, XVB transposed-V buffers of 8 KB.
#define XS 8
#define XVB 3
// fx_combine: output rows per CTA (16 threads each).
#define XROWS 4
// Registers per thread after setmaxnreg: the KV-store warpgroup (XREGT), the K/V producer (XREGP),
// the single consumer of the 384-thread kernels (XREGC) and the fifth warpgroup of the 640-thread kernels (XREGC3);
// the two softmax warpgroups of the 640-thread kernels share the rest (XREGAB3).
#define XREGT 56
#define XREGP 88
#define XREGC 232
#define XREGC3 96
// cp.async groups the PD 4 producer keeps in flight before it signals a stage (PD 2 signals through the mbarrier).
#define XLAG 3
typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef unsigned long long uint64_t;
typedef int int32_t;
typedef long long int64_t;

#define NEG_INF __int_as_float(0xff800000)
#define XREGAB3 ((480 - XREGP - XREGT - XREGC3) / 2 / 8 * 8)

struct XParams {
  const uint16_t* qkv;        // [T, row_stride] bf16: q (Hq*64) | k (Hkv*64) | v (Hkv*64) | gate (Hq*64)
  const int64_t* positions;
  const int64_t* cache_loc;
  const int* cache_seqlens;
  const int* page_table;      // [B, pt_stride]
  uint8_t* k_cache;
  uint8_t* v_cache;
  const float* k_scale;
  const float* v_scale;
  const float* cos_sin;       // [positions][cos 32 | sin 32] float32 (sliding layers)
  uint16_t* out;
  float* opart;
  float* lpart;
  int B, L, Hq, Hkv;
  int page_shift, pt_stride, window_left, rope;   // window_left < 0: full layer (causal)
  int row_stride, S, nsm, g8;
  float sl2h;
};

__device__ __forceinline__ float bfr(float v) {
  unsigned short h;
  asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(h) : "f"(v));
  return __uint_as_float(((uint32_t)h) << 16);
}
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }
__device__ __forceinline__ void fence_proxy_async() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
__device__ __forceinline__ uint16_t f32x2_to_e4m3x2(float lo, float hi) {
  uint16_t r; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(r) : "f"(hi), "f"(lo)); return r;
}
__device__ __forceinline__ uint32_t e4m3x4(float a, float b, float c, float d) {
  return (uint32_t)f32x2_to_e4m3x2(a, b) | ((uint32_t)f32x2_to_e4m3x2(c, d) << 16);
}
__device__ __forceinline__ uint32_t pack_bf2(float lo, float hi) {
  uint32_t r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo)); return r;
}
__device__ __forceinline__ float bf_lo(uint32_t w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float bf_hi(uint32_t w) { return __uint_as_float(w & 0xffff0000u); }
__device__ __forceinline__ float ex2(float x) { float r; asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x)); return r; }
__device__ __forceinline__ float lg2a(float x) { float r; asm("lg2.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x)); return r; }
__device__ __forceinline__ float rcpa(float x) { float r; asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }
__device__ __forceinline__ float sigm(float x) { return rcpa(1.f + __expf(-x)); }
__device__ __forceinline__ float fx_div(float a, float b) {
  float r; asm("div.approx.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r;
}
__device__ __forceinline__ float ng_sumsq(float4 v, bool g8) {
  float s = fmaf(v.x, v.x, 0.f); s = fmaf(v.y, v.y, s); s = fmaf(v.z, v.z, s); s = fmaf(v.w, v.w, s);
  if (!g8) {
    s += __shfl_xor_sync(0xffffffffu, s, 8); s += __shfl_xor_sync(0xffffffffu, s, 4);
    s += __shfl_xor_sync(0xffffffffu, s, 2); s += __shfl_xor_sync(0xffffffffu, s, 1);
    return s;
  }
  const float e = __shfl_xor_sync(0xffffffffu, s, 1);
  float t = fmaf(v.x, v.x, e); t = fmaf(v.y, v.y, t); t = fmaf(v.z, v.z, t); t = fmaf(v.w, v.w, t);
  t += __shfl_xor_sync(0xffffffffu, t, 8); t += __shfl_xor_sync(0xffffffffu, t, 4); t += __shfl_xor_sync(0xffffffffu, t, 2);
  return __shfl_sync(0xffffffffu, t, (int)(threadIdx.x & 31u) | 1);
}
template <int QKN>
__device__ __forceinline__ float qkn_sumsq(float x0, float x1, float x2, float x3) {
  float a = __fmaf_rn(x0, x0, __fmul_rn(x1, x1)), b = __fmaf_rn(x2, x2, __fmul_rn(x3, x3));
  if (QKN == 4) {
#pragma unroll
    for (int o = 8; o >= 1; o >>= 1) {
      a = __fadd_rn(a, __shfl_xor_sync(0xffffffffu, a, o));
      b = __fadd_rn(b, __shfl_xor_sync(0xffffffffu, b, o));
    }
    return __fadd_rn(a, b);
  }
  float s = __fadd_rn(a, b);
  if (QKN == 16) {
    s = __fadd_rn(s, __shfl_xor_sync(0xffffffffu, s, 1));
#pragma unroll
    for (int o = 8; o >= 2; o >>= 1) s = __fadd_rn(s, __shfl_xor_sync(0xffffffffu, s, o));
    return s;
  }
#pragma unroll
  for (int o = 8; o >= 1; o >>= 1) s = __fadd_rn(s, __shfl_xor_sync(0xffffffffu, s, o));
  return s;
}
__device__ __forceinline__ float qkn_rstd(float s) { return rsqrtf(__fadd_rn(__fmul_rn(s, 0.015625f), 1e-5f)); }
__device__ __forceinline__ void qkn_rope(float& x0, float& x1, float c, float s) {
  const float y0 = __fmaf_rn(x0, c, -__fmul_rn(x1, s));
  const float y1 = __fmaf_rn(x1, c, __fmul_rn(x0, s));
  x0 = y0;
  x1 = y1;
}

__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_arrive_cta(uint32_t bar) {
  asm volatile("{\n.reg .b64 st;\nmbarrier.arrive.shared::cta.b64 st, [%0];\n}\n" :: "r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_wait_p(uint32_t bar, uint32_t parity) {
  asm volatile("{\n.reg .pred p;\nXW_%=:\n"
               "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
               "@!p bra XW_%=;\n}\n" :: "r"(bar), "r"(parity) : "memory");
}

__device__ __forceinline__ uint64_t desc_sw64(uint32_t saddr) {
  uint64_t d = (uint64_t)((saddr & 0x3FFFFu) >> 4);
  d |= (uint64_t)1 << 16;
  d |= (uint64_t)(512 >> 4) << 32;
  d |= (uint64_t)2 << 62;
  return d;
}
__device__ __forceinline__ uint64_t desc_sw128(uint32_t saddr) {
  uint64_t d = (uint64_t)((saddr & 0x3FFFFu) >> 4);
  d |= (uint64_t)1 << 16;
  d |= (uint64_t)(1024 >> 4) << 32;
  d |= (uint64_t)1 << 62;
  return d;
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory"); }
template <int N> __device__ __forceinline__ void fence_regs(float (&d)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(d[i]) :: "memory");
}
__device__ __forceinline__ void fence_u32x4(uint32_t* a) {
  asm volatile("" : "+r"(a[0]), "+r"(a[1]), "+r"(a[2]), "+r"(a[3]) :: "memory");
}
//WGMMA_QK//
__device__ __forceinline__ void wgmma_pv8(float (&d)[32], const uint32_t* a, uint64_t desc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,"
               "%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, p, 1, 1;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
                 "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
                 "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
                 "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1));
}

__device__ __forceinline__ void fx_vtranspose(uint32_t vs_a, uint32_t vt_a, int ck) {
  const int w = ck >> 5, ln = ck & 31, g0 = 2 * (w & 1), mb = 4 * (w >> 1);
  const int mj = ln >> 3, mr = ln & 7;
#pragma unroll
  for (int mm = 0; mm < 4; ++mm) {
    const int m = mb + mm;
    const int key = 16 * m + 8 * (mj & 1) + mr, ch = g0 + (mj >> 1);
    uint32_t r0, r1, r2, r3;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(vs_a + key * 64 + ((ch ^ ((key >> 1) & 3)) << 4)));
    const uint32_t e0 = __byte_perm(r0, r1, 0x6420), o0 = __byte_perm(r0, r1, 0x7531);
    const uint32_t e1 = __byte_perm(r2, r3, 0x6420), o1 = __byte_perm(r2, r3, 0x7531);
    const int d = 16 * (g0 + (mj >> 1)) + 2 * mr + (mj & 1);
    asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n"
                 :: "r"(vt_a + d * 128 + ((m ^ (d & 7)) << 4)), "r"(e0), "r"(o0), "r"(e1), "r"(o1) : "memory");
  }
}


template <bool LOCAL>
__device__ __forceinline__ void fx_plan(const XParams& p, int tot, int sk, int& per, int& nblk, int& noff) {
  const int G = 8, L = 8;
  const int bps = (int)ceilf(fx_div(__fmul_rn(__fmul_rn((float)tot, 1.1f), (float)p.Hkv), (float)p.nsm));
  const int nbf = (sk + 127) >> 7;
  const int ns = (p.S == 1) ? 1 : max(min((nbf + bps - 1) / bps, p.S), 1);
  noff = LOCAL ? max(0, sk - L - p.window_left) : 0;
  const int skp = sk - noff;
  nblk = (skp + 127) >> 7;
  const int nr = 63 / G + 1 + skp - L;
  nblk = min(nblk, (nr + 127) >> 7);
  per = nblk <= 0 ? 0 : (nblk + ns - 1) / ns;
}
__device__ __forceinline__ int fx_total_blocks(const XParams& p, int sk_l) {
  int tot = (sk_l + 127) >> 7;
#pragma unroll 1
  for (int i = (int)(threadIdx.x & 31u) + 32; i < p.B; i += 32) tot += (__ldg(p.cache_seqlens + i) + 127) >> 7;
#pragma unroll
  for (int o = 16; o >= 1; o >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, o);
  return tot;
}
__device__ __forceinline__ int fx_sk_lane(const XParams& p) {
  const int lane = (int)(threadIdx.x & 31u);
  return lane < p.B ? __ldg(p.cache_seqlens + lane) : 0;
}

template <bool LOCAL>
__device__ __forceinline__ void fx_unit(const XParams& p, int tot, int unit, int sk_l, int& b, int& split, int& skb,
                                        int& perb, int& nblkb, int& noffb) {
  const int lane = (int)(threadIdx.x & 31u);
  int base = 0;
  b = -1;
  split = 0;
  skb = perb = nblkb = noffb = 0;
#pragma unroll 1
  for (int b0 = 0; b0 < p.B; b0 += 32) {
    const int bb = b0 + lane;
    int ne = 0, sk = 0, per = 0, nblk = 0, noff = 0;
    if (bb < p.B) {
      sk = b0 == 0 ? sk_l : __ldg(p.cache_seqlens + bb);
      fx_plan<LOCAL>(p, tot, sk, per, nblk, noff);
      ne = per > 0 ? (nblk + per - 1) / per : 0;
    }
    int inc = ne;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int y = __shfl_up_sync(0xffffffffu, inc, o);
      if (lane >= o) inc += y;
    }
    const int chunk = __shfl_sync(0xffffffffu, inc, 31);
    if (b < 0 && unit < base + chunk) {
      const unsigned m = __ballot_sync(0xffffffffu, unit >= base + inc - ne && unit < base + inc);
      const int src = __ffs((int)m) - 1;
      b = b0 + src;
      split = unit - base - __shfl_sync(0xffffffffu, inc - ne, src);
      skb = __shfl_sync(0xffffffffu, sk, src);
      perb = __shfl_sync(0xffffffffu, per, src);
      nblkb = __shfl_sync(0xffffffffu, nblk, src);
      noffb = __shfl_sync(0xffffffffu, noff, src);
    }
    base += chunk;
  }
}

// FA3's masks on a 128-key tile at key kb (this thread: rows r0 / r1 at query positions pos0 / pos1, columns
template <bool LOCAL>
__device__ __forceinline__ void fx_mask(float (&s)[64], int kb, int sk, int s_new, int pos0, int pos1, int wl, int t4,
                                        int lmask_end) {
  if (kb + 127 > s_new || (LOCAL && kb < lmask_end)) {
#pragma unroll
    for (int v = 0; v < 16; ++v)
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int col = kb + 8 * v + 2 * t4 + (e & 1);
        const int pos = (e < 2) ? pos0 : pos1;
        bool ok = col < sk && col <= pos;
        if (LOCAL) ok = ok && col >= pos - wl;
        if (!ok) s[4 * v + e] = NEG_INF;
      }
  }
}
template <int I>
__device__ __forceinline__ float fx_rowmax(const float (&s)[64]) {
#define FXM(v) fmaxf(s[4 * (v) + 2 * I], s[4 * (v) + 2 * I + 1])
  const float a0 = FXM(0), a1 = FXM(1), a2 = FXM(2), a3 = FXM(3), a4 = FXM(4), a5 = FXM(5), a6 = FXM(6), a7 = FXM(7);
  const float a8 = FXM(8), a9 = FXM(9), a10 = FXM(10), a11 = FXM(11), a12 = FXM(12), a13 = FXM(13), a14 = FXM(14), a15 = FXM(15);
#undef FXM
  const float b0 = fmaxf(a0, a8), b1 = fmaxf(a1, a9), b2 = fmaxf(a2, a10), b3 = fmaxf(a3, a11);
  const float b4 = fmaxf(a4, a12), b5 = fmaxf(a5, a13), b6 = fmaxf(a6, a14), b7 = fmaxf(a7, a15);
  const float c0 = fmaxf(b0, b4), c1 = fmaxf(b1, b5), c2 = fmaxf(b2, b6), c3 = fmaxf(b3, b7);
  return fmaxf(fmaxf(c0, c2), fmaxf(c1, c3));
}
template <bool FIRST>
__device__ __forceinline__ void fx_softmax(float (&s)[64], float (&rmax)[2], float (&rsum)[2], float (&scl)[2], float sl2) {
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const float tmx = i == 0 ? fx_rowmax<0>(s) : fx_rowmax<1>(s);
    float mx = FIRST ? tmx : fmaxf(rmax[i], tmx);
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
    if (FIRST) {
      scl[i] = 1.f;
    } else {
      const float cur = mx == NEG_INF ? 0.f : mx;
      scl[i] = ex2(__fmul_rn(__fsub_rn(rmax[i], cur), sl2));
    }
    rmax[i] = mx;
    const float ms = mx == NEG_INF ? 0.f : __fmaf_rn(mx, sl2, -8.f);
    float sum = rsum[i];
#pragma unroll
    for (int v = 0; v < 16; ++v)
#pragma unroll
      for (int c2 = 0; c2 < 2; ++c2) {
        const float pv = ex2(__fmaf_rn(s[4 * v + 2 * i + c2], sl2, -ms));
        s[4 * v + 2 * i + c2] = pv;
        sum = (v == 0 && c2 == 0) ? (FIRST ? pv : __fmaf_rn(sum, scl[i], pv)) : __fadd_rn(sum, pv);
      }
    rsum[i] = sum;
  }
}
__device__ __forceinline__ void fx_tmax(const float (&s)[64], float (&tm)[2]) {
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    float mx = i == 0 ? fx_rowmax<0>(s) : fx_rowmax<1>(s);
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
    tm[i] = mx;
  }
}
__device__ __forceinline__ void fx_exps(float (&s)[64], const float (&m)[2], float sl2) {
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const float ms = m[i] == NEG_INF ? 0.f : __fmaf_rn(m[i], sl2, -8.f);
#pragma unroll
    for (int v = 0; v < 16; ++v)
#pragma unroll
      for (int c2 = 0; c2 < 2; ++c2) s[4 * v + 2 * i + c2] = ex2(__fmaf_rn(s[4 * v + 2 * i + c2], sl2, -ms));
  }
}
template <bool FIRST>
__device__ __forceinline__ void fx_rowsum(const float (&s)[64], float (&rsum)[2], const float (&scl)[2]) {
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    float sum = rsum[i];
#pragma unroll
    for (int v = 0; v < 16; ++v)
#pragma unroll
      for (int c2 = 0; c2 < 2; ++c2) {
        const float pv = s[4 * v + 2 * i + c2];
        sum = (v == 0 && c2 == 0) ? (FIRST ? pv : __fmaf_rn(sum, scl[i], pv)) : __fadd_rn(sum, pv);
      }
    rsum[i] = sum;
  }
}
__device__ __forceinline__ void fx_newmax(const float (&mp)[2], const float (&tm)[2], float (&m)[2], float (&scl)[2],
                                          float sl2) {
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    m[i] = fmaxf(mp[i], tm[i]);
    const float cur = m[i] == NEG_INF ? 0.f : m[i];
    scl[i] = ex2(__fmul_rn(__fsub_rn(mp[i], cur), sl2));
  }
}
__device__ __forceinline__ void fx_after_pack(float (&m)[2], const uint32_t (&pf)[4][4]) {
  uint32_t a = 0u;
#pragma unroll
  for (int c = 0; c < 4; ++c) a |= (pf[c][0] | pf[c][1]) | (pf[c][2] | pf[c][3]);
  const float y = __uint_as_float(a | 0xFFC00000u);
  m[0] = fmaxf(m[0], y);
  m[1] = fmaxf(m[1], y);
}
__device__ __forceinline__ void fx_after_exps(float (&m)[2], const float (&s)[64]) {
  uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
#pragma unroll
  for (int k = 0; k < 64; k += 4) {
    a0 |= __float_as_uint(s[k]); a1 |= __float_as_uint(s[k + 1]); a2 |= __float_as_uint(s[k + 2]); a3 |= __float_as_uint(s[k + 3]);
  }
  const float y = __uint_as_float(((a0 | a1) | (a2 | a3)) | 0xFFC00000u);
  m[0] = fmaxf(m[0], y);
  m[1] = fmaxf(m[1], y);
}
__device__ __forceinline__ void fx_after_rsum(float (&m)[2], const float (&rs)[2]) {
  const float y = __uint_as_float((__float_as_uint(rs[0]) | __float_as_uint(rs[1])) | 0xFFC00000u);
  m[0] = fmaxf(m[0], y);
  m[1] = fmaxf(m[1], y);
}
__device__ __forceinline__ void fx_pack(const float (&s)[64], uint32_t (&pf)[4][4]) {
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    pf[c][0] = e4m3x4(s[16 * c + 0], s[16 * c + 1], s[16 * c + 4], s[16 * c + 5]);
    pf[c][1] = e4m3x4(s[16 * c + 2], s[16 * c + 3], s[16 * c + 6], s[16 * c + 7]);
    pf[c][2] = e4m3x4(s[16 * c + 8], s[16 * c + 9], s[16 * c + 12], s[16 * c + 13]);
    pf[c][3] = e4m3x4(s[16 * c + 10], s[16 * c + 11], s[16 * c + 14], s[16 * c + 15]);
  }
}



// WIDE (full-attention layers, PD 4): 640 threads, two softmax warpgroups and one PV warpgroup; else 384 threads.
template <bool LOCAL, int PD, int QKN>
__global__ void __launch_bounds__((!LOCAL && PD == 4) ? 640 : 384, 1) fx_main(const XParams p) {
  const int sk_l = fx_sk_lane(p);
  extern __shared__ uint8_t smem_raw[];
  const uint32_t raw_base = smem_u32(smem_raw);
  uint8_t* smem = smem_raw + (((raw_base + 1023u) & ~1023u) - raw_base);
  uint8_t* stage = smem;
  uint8_t* vt = stage + XS * 16384;
  uint8_t* q_s = vt + XVB * 8192;
  uint8_t* nk_s = q_s + 4096;
  uint8_t* nv_s = nk_s + 512;
  float2* cs_s = (float2*)(nv_s + 512);
  const uint32_t mb_a = smem_u32(cs_s + 256);
#define X_FULL(s_) (mb_a + 8u * (uint32_t)(s_))
#define X_EMPTY(s_) (mb_a + 8u * (uint32_t)(XS + (s_)))
#define X_VFULL(v_) (mb_a + 8u * (uint32_t)(2 * XS + (v_)))
#define X_VEMPTY(v_) (mb_a + 8u * (uint32_t)(2 * XS + XVB + (v_)))
#define X_KVR (mb_a + 8u * (uint32_t)(2 * XS + 2 * XVB))
#define X_HM(s_) (mb_a + 8u * (uint32_t)(2 * XS + 2 * XVB + 1 + (s_)))
#define X_HR(s_) (mb_a + 8u * (uint32_t)(2 * XS + 2 * XVB + 3 + (s_)))
#define X_HP(s_) (mb_a + 8u * (uint32_t)(2 * XS + 2 * XVB + 5 + (s_)))
#define X_HPE(s_) (mb_a + 8u * (uint32_t)(2 * XS + 2 * XVB + 9 + (s_)))
  float* hx_m = (float*)((uint8_t*)(cs_s + 256) + ((8 * (2 * XS + 2 * XVB + 17) + 15) & ~15));
  float* hx_s = hx_m + 512;
  float* hx_r = hx_s + 256;
  uint32_t* hx_p = (uint32_t*)(hx_r + 512);
  constexpr bool WIDE = !LOCAL && PD == 4;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int g = lane >> 2, t4 = lane & 3;
  const int hk = blockIdx.x, unit = blockIdx.y;
  const int L = 8, G = 8;
  const int wgi = __shfl_sync(0xffffffffu, tid >> 7, 0);
  const float ksc = __ldg(p.k_scale), vsc = __ldg(p.v_scale);

  const int tot = fx_total_blocks(p, sk_l);
  int b, split, sk, per, nblk, noff;
  fx_unit<LOCAL>(p, tot, unit, sk_l, b, split, sk, per, nblk, noff);
  if (b < 0) return;
  const int T0 = b * L;
  const int nb0 = split * per, nb1 = min(nb0 + per, nblk);
  const int nt = nb1 - nb0;
  const bool newest = (nb1 == nblk);
  const int s_new = sk - L;

  const int qh = (tid >> 4) & 7, qd = (tid & 15) * 4;
  uint2 qraw[8];
#pragma unroll
  for (int j = 0; j < 8; ++j)
    qraw[j] = (wgi == 0) ? __ldg((const uint2*)(p.qkv + (int64_t)(T0 + j) * p.row_stride + (hk * G + qh) * 64 + qd)) : make_uint2(0, 0);
  const bool tab_act = p.rope && tid < 256;
  float tab_c = 0.f, tab_s = 0.f;
  if (tab_act) {
    const float* csr = p.cos_sin + __ldg(p.positions + T0 + (tid >> 5)) * 64 + (tid & 31);
    tab_c = __ldg(csr);
    tab_s = __ldg(csr + 32);
  }
  const int kj = qh;
  const bool kv_act = (noff + nb1 * 128 > s_new) && wgi == 2;
  uint2 kraw = make_uint2(0, 0), vraw = make_uint2(0, 0);
  if (kv_act) {
    const uint16_t* rowp = p.qkv + (int64_t)(T0 + kj) * p.row_stride + p.Hq * 64 + hk * 64 + qd;
    kraw = __ldg((const uint2*)rowp);
    vraw = __ldg((const uint2*)(rowp + p.Hkv * 64));
  }
  const int sti = tid - 256;
  int64_t cl = 0;
  if (newest && wgi == 2 && sti < 32) cl = __ldg(p.cache_loc + T0 + (sti >> 2));
  const int* ptb = p.page_table + (int64_t)b * p.pt_stride;
  const int pmask = (1 << p.page_shift) - 1;
  const int pr = tid - 128, lch = pr & 3, kr = (pr >> 2) & 31;
  int ptw[PD][4];
#pragma unroll
  for (int tt = 0; tt < PD; ++tt)
#pragma unroll
    for (int r = 0; r < 4; ++r) ptw[tt][r] = 0;
  if (wgi == 1) {
#pragma unroll
    for (int tt = 0; tt < PD; ++tt)
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        const int pos = noff + (nb1 - 1 - tt) * 128 + kr + 32 * r;
        if (tt < nt && pos < s_new) ptw[tt][r] = __ldg(ptb + (pos >> p.page_shift));
      }
  }
  if (tid == 0) {
    for (int s2 = 0; s2 < XS; ++s2) { mbar_init(X_FULL(s2), PD == 2 ? 128u : 4u); mbar_init(X_EMPTY(s2), 8u); }
    for (int s2 = 0; s2 < XVB; ++s2) { mbar_init(X_VFULL(s2), 4u); mbar_init(X_VEMPTY(s2), 4u); }
    mbar_init(X_KVR, 4u);
    if (WIDE)
      for (int s2 = 0; s2 < 12; ++s2) mbar_init(X_HM(0) + 8u * (uint32_t)s2, 4u);
  }
  if (tab_act) cs_s[tid] = make_float2(tab_c, tab_s);
  __syncthreads();

  // Each role's prologue work, run inside the role's own code region.
  auto early_loads = [&]() {
    const uint8_t* kgb = p.k_cache + hk * 64 + lch * 16;
    const uint8_t* vgb = p.v_cache + hk * 64 + lch * 16;
    const uint32_t rbytes = (uint32_t)(p.Hkv * 64);
    const uint32_t stage_a = smem_u32(stage);
#pragma unroll
    for (int d = 0; d < PD; ++d) {
      if (d < nt) {
        const uint32_t sa = stage_a + d * 16384;
        const int kb = noff + (nb1 - 1 - d) * 128;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
          const int kt = kr + 32 * r, pos = kb + kt;
          if (pos < s_new) {
            const uint32_t doff = kt * 64 + ((lch ^ ((kt >> 1) & 3)) << 4);
            const uint32_t row = (uint32_t)((ptw[d][r] << p.page_shift) | (pos & pmask));
            cp_async16(sa + doff, kgb + (uint64_t)row * rbytes);
            cp_async16(sa + doff + 8192, vgb + (uint64_t)row * rbytes);
          }
        }
      }
      cp_async_commit();
    }
  };
  auto q_norm = [&]() {
    float qv[8][4], qs[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      qv[j][0] = bf_lo(qraw[j].x); qv[j][1] = bf_hi(qraw[j].x); qv[j][2] = bf_lo(qraw[j].y); qv[j][3] = bf_hi(qraw[j].y);
      qs[j] = qkn_sumsq<QKN>(qv[j][0], qv[j][1], qv[j][2], qv[j][3]);
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float rs = qkn_rstd(qs[j]);
      float x0 = __fmul_rn(qv[j][0], rs), x1 = __fmul_rn(qv[j][1], rs);
      float x2 = __fmul_rn(qv[j][2], rs), x3 = __fmul_rn(qv[j][3], rs);
      if (p.rope) {
        x0 = bfr(x0); x1 = bfr(x1); x2 = bfr(x2); x3 = bfr(x3);
        const float2 c0 = cs_s[j * 32 + (qd >> 1)], c1 = cs_s[j * 32 + (qd >> 1) + 1];
        qkn_rope(x0, x1, c0.x, c0.y);
        qkn_rope(x2, x3, c1.x, c1.y);
      }
      x0 = bfr(x0); x1 = bfr(x1); x2 = bfr(x2); x3 = bfr(x3);
      const int qrow = j * 8 + qh;
      const uint32_t q4 = (uint32_t)f32x2_to_e4m3x2(x0, x1) | ((uint32_t)f32x2_to_e4m3x2(x2, x3) << 16);
      *(uint32_t*)(q_s + qrow * 64 + ((((qd >> 4) ^ ((qrow >> 1) & 3))) << 4) + (qd & 15)) = q4;
    }
  };
  auto kv_norm = [&]() {
    float x0 = bf_lo(kraw.x), x1 = bf_hi(kraw.x), x2 = bf_lo(kraw.y), x3 = bf_hi(kraw.y);
    const float rs = qkn_rstd(qkn_sumsq<QKN>(x0, x1, x2, x3));
    x0 = __fmul_rn(x0, rs); x1 = __fmul_rn(x1, rs); x2 = __fmul_rn(x2, rs); x3 = __fmul_rn(x3, rs);
    if (p.rope) {
      x0 = bfr(x0); x1 = bfr(x1); x2 = bfr(x2); x3 = bfr(x3);
      const float2 c0 = cs_s[kj * 32 + (qd >> 1)], c1 = cs_s[kj * 32 + (qd >> 1) + 1];
      qkn_rope(x0, x1, c0.x, c0.y);
      qkn_rope(x2, x3, c1.x, c1.y);
    }
    x0 = bfr(x0); x1 = bfr(x1); x2 = bfr(x2); x3 = bfr(x3);
    float v0 = bf_lo(vraw.x), v1 = bf_hi(vraw.x), v2 = bf_lo(vraw.y), v3 = bf_hi(vraw.y);
    if (((__float_as_uint(ksc) | __float_as_uint(vsc)) & 0x007FFFFFu) == 0u) {
      const float rk = __int_as_float(0x7F000000 - __float_as_int(ksc)), rv = __int_as_float(0x7F000000 - __float_as_int(vsc));
      x0 *= rk; x1 *= rk; x2 *= rk; x3 *= rk; v0 *= rv; v1 *= rv; v2 *= rv; v3 *= rv;
    }
    else {
#pragma unroll 1
      for (int i = 0; i < 4; ++i) {
        const float kq = bfr(__fdiv_rn(x0, ksc)), vq = bfr(__fdiv_rn(v0, vsc));
        x0 = x1; x1 = x2; x2 = x3; x3 = kq;
        v0 = v1; v1 = v2; v2 = v3; v3 = vq;
      }
    }
    *(uint32_t*)(nk_s + kj * 64 + qd) = (uint32_t)f32x2_to_e4m3x2(x0, x1) | ((uint32_t)f32x2_to_e4m3x2(x2, x3) << 16);
    *(uint32_t*)(nv_s + kj * 64 + qd) = (uint32_t)f32x2_to_e4m3x2(v0, v1) | ((uint32_t)f32x2_to_e4m3x2(v2, v3) << 16);
  };
  auto kv_store = [&]() {
    if (newest && wgi == 2 && sti < 32) {
      const int j = sti >> 2, ch = sti & 3;
      const int64_t off = cl * (int64_t)(p.Hkv * 64) + hk * 64 + ch * 16;
      *(uint4*)(p.k_cache + off) = *(const uint4*)(nk_s + j * 64 + ch * 16);
      *(uint4*)(p.v_cache + off) = *(const uint4*)(nv_s + j * 64 + ch * 16);
    }
  };
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");

  if (wgi == 1) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(XREGP) : "memory");
    early_loads();
    if (noff + nb1 * 128 > s_new) mbar_wait_p(X_KVR, 0);
    const uint8_t* kgb = p.k_cache + hk * 64 + lch * 16;
    const uint8_t* vgb = p.v_cache + hk * 64 + lch * 16;
    const uint32_t rbytes = (uint32_t)(p.Hkv * 64);
    const uint32_t stage_a = smem_u32(stage);
    constexpr bool MB = PD == 2;
    constexpr int LAG = MB ? 0 : XLAG;
    for (int tb = 0; tb < nt + LAG; tb += PD) {
#pragma unroll
      for (int d = 0; d < PD; ++d) {
        const int t = tb + d;
        if (t < nt + LAG) {
          if (t < nt) {
            const int st = t % XS;
            if (t >= XS) mbar_wait_p(X_EMPTY(st), ((t / XS) - 1) & 1);
            uint8_t* skp_ = stage + st * 16384;
            uint8_t* svp_ = skp_ + 8192;
            const uint32_t sa = stage_a + st * 16384;
            const int kb = noff + (nb1 - 1 - t) * 128;
            if (kb + 127 < s_new) {
              if (t >= PD) {
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                  const int kt = kr + 32 * r;
                  const uint32_t doff = kt * 64 + ((lch ^ ((kt >> 1) & 3)) << 4);
                  const uint32_t row = (uint32_t)ptw[d][r];
                  cp_async16(sa + doff, kgb + (uint64_t)row * rbytes);
                  cp_async16(sa + doff + 8192, vgb + (uint64_t)row * rbytes);
                }
              }
            } else {
#pragma unroll
            for (int r = 0; r < 4; ++r) {
              const int kt = kr + 32 * r, pos = kb + kt;
              const uint32_t doff = kt * 64 + ((lch ^ ((kt >> 1) & 3)) << 4);
              if (pos < s_new) {
                if (t >= PD) {
                  const uint32_t row = (uint32_t)((ptw[d][r] << p.page_shift) | (pos & pmask));
                  cp_async16(sa + doff, kgb + (uint64_t)row * rbytes);
                  cp_async16(sa + doff + 8192, vgb + (uint64_t)row * rbytes);
                }
              } else if (pos < sk) {
                const int j = pos - s_new;
                *(uint4*)(skp_ + doff) = *(const uint4*)(nk_s + j * 64 + lch * 16);
                *(uint4*)(svp_ + doff) = *(const uint4*)(nv_s + j * 64 + lch * 16);
              } else {
                *(uint4*)(skp_ + doff) = make_uint4(0u, 0u, 0u, 0u);
                *(uint4*)(svp_ + doff) = make_uint4(0u, 0u, 0u, 0u);
              }
            }
            }
            const int tn = t + PD;
            const int kbn = noff + (nb1 - 1 - tn) * 128;
            if (tn < nt && kbn + 127 < s_new) {
#pragma unroll
              for (int r = 0; r < 4; ++r) ptw[d][r] = __ldg(ptb + kbn + kr + 32 * r);
            } else {
#pragma unroll
            for (int r = 0; r < 4; ++r) {
              const int posn = kbn + kr + 32 * r;
              ptw[d][r] = (tn < nt && posn < s_new) ? __ldg(ptb + (posn >> p.page_shift)) : 0;
            }
            }
            if (MB) {
              fence_proxy_async();
              asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" :: "r"(X_FULL(st)) : "memory");
            }
          }
          if (!MB) {
          if (t >= PD) cp_async_commit();
          const int tc = t - LAG;
          if (tc >= 0) {
            cp_async_wait<LAG>();
            fence_proxy_async();
            __syncwarp();
            if (lane == 0) mbar_arrive_cta(X_FULL(tc % XS));
          }
          }
        }
      }
    }
    return;
  }

  if (wgi == 2) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(XREGT) : "memory");
    if (kv_act) {
      kv_norm();
      __syncwarp();
      if (lane == 0) mbar_arrive_cta(X_KVR);
    }
    if (newest) {
      asm volatile("bar.sync 2, 128;\n" ::: "memory");
      kv_store();
    }
    const int ck = tid - 256;
    const uint32_t stage_a = smem_u32(stage), vt_a = smem_u32(vt);
    for (int t = 0; t < nt; ++t) {
      const int st = t % XS, vs = t % XVB;
      mbar_wait_p(X_FULL(st), (t / XS) & 1);
      if (t >= XVB) mbar_wait_p(X_VEMPTY(vs), ((t / XVB) - 1) & 1);
      fx_vtranspose(stage_a + st * 16384 + 8192, vt_a + vs * 8192, ck);
      fence_proxy_async();
      __syncwarp();
      if (lane == 0) { mbar_arrive_cta(X_VFULL(vs)); mbar_arrive_cta(X_EMPTY(st)); }
    }
    return;
  }

  auto sm_loop = [&](const int W) {
    const int c = tid & 127, wq = c >> 5;
    const uint32_t q_a = smem_u32(q_s), stage_a = smem_u32(stage);
    const float sl2 = __fmul_rn(p.sl2h, ksc);
    const int wl = p.window_left;
    const int r0 = 16 * wq + g, r1 = r0 + 8;
    const int pos0 = s_new + r0 / G, pos1 = s_new + r1 / G;
    const uint64_t dq0 = desc_sw64(q_a), dq1 = desc_sw64(q_a + 32);
    float sacc[64];
    uint32_t pq[4][4];
    auto tile = [&](const bool first, int t) {
      {
        const uint32_t sK = stage_a + (t % XS) * 16384;
        const uint64_t dk0 = desc_sw64(sK), dk1 = desc_sw64(sK + 32);
        mbar_wait_p(X_FULL(t % XS), (t / XS) & 1);
        wg_fence();
        wgmma_qk_0(sacc, dq0, dk0);
        wgmma_qk_1(sacc, dq1, dk1);
        wg_commit();
        wg_wait<0>();
        fence_regs(sacc);
        __syncwarp();
        if (lane == 0) mbar_arrive_cta(X_EMPTY(t % XS));
      }
      fx_mask<LOCAL>(sacc, noff + (nb1 - 1 - t) * 128, sk, s_new, pos0, pos1, wl, t4, noff + L - 1);
      float tm[2], m[2], scl[2], rs[2];
      fx_tmax(sacc, tm);
      if (first) {
        m[0] = tm[0]; m[1] = tm[1];
        scl[0] = scl[1] = 1.f;
        fx_exps(sacc, m, sl2);
        fx_rowsum<true>(sacc, rs, scl);
      } else {
        mbar_wait_p(X_HM(1 - W), ((t - 1) >> 1) & 1);
        const float mp[2] = {hx_m[(1 - W) * 256 + c], hx_m[(1 - W) * 256 + 128 + c]};
        fx_newmax(mp, tm, m, scl, sl2);
        fx_exps(sacc, m, sl2);
        mbar_wait_p(X_HR(1 - W), ((t - 1) >> 1) & 1);
        rs[0] = hx_r[(1 - W) * 256 + c]; rs[1] = hx_r[(1 - W) * 256 + 128 + c];
        fx_rowsum<false>(sacc, rs, scl);
      }
      hx_r[W * 256 + c] = rs[0]; hx_r[W * 256 + 128 + c] = rs[1];
      __syncwarp();
      if (lane == 0) mbar_arrive_cta(X_HR(W));
      {
        float mq[2] = {m[0], m[1]};
        fx_after_rsum(mq, rs);
        hx_m[W * 256 + c] = mq[0]; hx_m[W * 256 + 128 + c] = mq[1];
        __syncwarp();
        if (lane == 0) mbar_arrive_cta(X_HM(W));
      }
      fx_pack(sacc, pq);
      const int ps = t & 3;
      if (t >= 4) mbar_wait_p(X_HPE(ps), ((t >> 2) - 1) & 1);
      uint32_t* hp = hx_p + ps * 2304 + c;
      {
        uint32_t* hq = hx_p + ps * 2304;
#pragma unroll
        for (int q = 0; q < 4; ++q) *(uint4*)(hq + (q * 128 + c) * 4) = make_uint4(pq[q][0], pq[q][1], pq[q][2], pq[q][3]);
        *(uint2*)(hq + 2048 + c * 2) = make_uint2(__float_as_uint(scl[0]), __float_as_uint(scl[1]));
      }
      __syncwarp();
      if (lane == 0) mbar_arrive_cta(X_HP(ps));
    };
    if (W == 0) {
      tile(true, 0);
      for (int t = 2; t < nt; t += 2) tile(false, t);
    } else {
      for (int t = 1; t < nt; t += 2) tile(false, t);
    }
  };
  if constexpr (WIDE) {
    if (wgi == 3) {
      asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(XREGAB3) : "memory");
      asm volatile("bar.sync 3, 256;\n" ::: "memory");
      sm_loop(1);
      return;
    }
  }

  if (!WIDE || wgi != 4) {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(WIDE ? XREGAB3 : XREGC) : "memory");
    q_norm();
    fence_proxy_async();
    if (WIDE) asm volatile("bar.sync 3, 256;\n" ::: "memory");
    else asm volatile("bar.sync 1, 128;\n" ::: "memory");
  }
  const uint32_t q_a = smem_u32(q_s), stage_a = smem_u32(stage), vt_a = smem_u32(vt);
  const float sl2 = __fmul_rn(p.sl2h, ksc);
  const int wl = p.window_left;
  const int r0 = 16 * (WIDE ? (warp & 3) : warp) + g, r1 = r0 + 8;
  const int pos0 = s_new + r0 / G, pos1 = s_new + r1 / G;
  float o[32];
#pragma unroll
  for (int i = 0; i < 32; ++i) o[i] = 0.f;
  float rmax[2] = {0.f, 0.f}, rsum[2] = {0.f, 0.f};
  uint32_t pf[4][4];
#pragma unroll
  for (int c = 0; c < 4; ++c) pf[c][0] = pf[c][1] = pf[c][2] = pf[c][3] = 0u;
  if constexpr (WIDE) {
  if (wgi == 0) {
    sm_loop(0);
    return;
  }
  {
    const int c = tid - 512;
    float s2[2];
    auto get_p = [&](int tp) {
      const int ps = tp & 3;
      mbar_wait_p(X_HP(ps), (tp >> 2) & 1);
      const uint32_t* hq = hx_p + ps * 2304;
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const uint4 w = *(const uint4*)(hq + (q * 128 + c) * 4);
        pf[q][0] = w.x; pf[q][1] = w.y; pf[q][2] = w.z; pf[q][3] = w.w;
      }
      const uint2 w2 = *(const uint2*)(hq + 2048 + c * 2);
      s2[0] = __uint_as_float(w2.x);
      s2[1] = __uint_as_float(w2.y);
      __syncwarp();
      if (lane == 0) mbar_arrive_cta(X_HPE(ps));
    };
    for (int t = 0; t < nt; ++t) {
      get_p(t);
      if (t > 0 && !__all_sync(0xffffffffu, s2[0] == 1.f && s2[1] == 1.f)) {
#pragma unroll
        for (int k = 0; k < 32; ++k) o[k] = __fmul_rn(o[k], s2[(k & 3) >> 1]);
      }
      const uint32_t vb = vt_a + (t % XVB) * 8192;
      const uint64_t d0 = desc_sw128(vb), d1 = desc_sw128(vb + 32), d2 = desc_sw128(vb + 64), d3 = desc_sw128(vb + 96);
      mbar_wait_p(X_VFULL(t % XVB), (t / XVB) & 1);
      wg_fence();
      wgmma_pv8(o, pf[0], d0);
      wgmma_pv8(o, pf[1], d1);
      wgmma_pv8(o, pf[2], d2);
      wgmma_pv8(o, pf[3], d3);
      wg_commit();
      wg_wait<0>();
      fence_regs(o);
#pragma unroll
      for (int q = 0; q < 4; ++q) fence_u32x4(pf[q]);
      __syncwarp();
      if (lane == 0) mbar_arrive_cta(X_VEMPTY(t % XVB));
    }
    const int tl = nt - 1, ow = tl & 1;
    mbar_wait_p(X_HM(ow), (tl >> 1) & 1);
    rsum[0] = hx_r[ow * 256 + c]; rsum[1] = hx_r[ow * 256 + 128 + c];
    rmax[0] = hx_m[ow * 256 + c]; rmax[1] = hx_m[ow * 256 + 128 + c];
  }
  } else {
  float sacc[64];
  const uint64_t dq0 = desc_sw64(q_a), dq1 = desc_sw64(q_a + 32);
  {
    const uint64_t dk0 = desc_sw64(stage_a), dk1 = desc_sw64(stage_a + 32);
    mbar_wait_p(X_FULL(0), 0);
    if (PD == 2) fence_proxy_async();
    wg_fence();
    wgmma_qk_0(sacc, dq0, dk0);
    wgmma_qk_1(sacc, dq1, dk1);
    wg_commit();
    wg_wait<0>();
    fence_regs(sacc);
    __syncwarp();
    if (lane == 0) mbar_arrive_cta(X_EMPTY(0));
    fx_mask<LOCAL>(sacc, noff + (nb1 - 1) * 128, sk, s_new, pos0, pos1, wl, t4, noff + L - 1);
    float scl[2];
    fx_softmax<true>(sacc, rmax, rsum, scl, sl2);
    fx_pack(sacc, pf);
  }
  for (int t = 1; t < nt; ++t) {
    const int st = t % XS, tp = t - 1;
    const uint32_t sK = stage_a + st * 16384, vb = vt_a + (tp % XVB) * 8192;
    const uint64_t dk0 = desc_sw64(sK), dk1 = desc_sw64(sK + 32);
    const uint64_t dv0 = desc_sw128(vb), dv1 = desc_sw128(vb + 32), dv2 = desc_sw128(vb + 64), dv3 = desc_sw128(vb + 96);
    mbar_wait_p(X_FULL(st), (t / XS) & 1);
    if (PD == 2) fence_proxy_async();
    wg_fence();
    wgmma_qk_0(sacc, dq0, dk0);
    wgmma_qk_1(sacc, dq1, dk1);
    wg_commit();
    mbar_wait_p(X_VFULL(tp % XVB), (tp / XVB) & 1);
    wg_fence();
    wgmma_pv8(o, pf[0], dv0);
    wgmma_pv8(o, pf[1], dv1);
    wgmma_pv8(o, pf[2], dv2);
    wgmma_pv8(o, pf[3], dv3);
    wg_commit();
    wg_wait<1>();
    fence_regs(sacc);
    __syncwarp();
    if (lane == 0) mbar_arrive_cta(X_EMPTY(st));
    fx_mask<LOCAL>(sacc, noff + (nb1 - 1 - t) * 128, sk, s_new, pos0, pos1, wl, t4, noff + L - 1);
    float scl[2];
    fx_softmax<false>(sacc, rmax, rsum, scl, sl2);
    wg_wait<0>();
    fence_regs(o);
#pragma unroll
    for (int c = 0; c < 4; ++c) fence_u32x4(pf[c]);
    __syncwarp();
    if (lane == 0) mbar_arrive_cta(X_VEMPTY(tp % XVB));
    {
#pragma unroll
      for (int k = 0; k < 32; ++k) o[k] = __fmul_rn(o[k], scl[(k & 3) >> 1]);
    }
    fx_pack(sacc, pf);
  }
  {
    const int tp = nt - 1;
    const uint32_t vb = vt_a + (tp % XVB) * 8192;
    const uint64_t dv0 = desc_sw128(vb), dv1 = desc_sw128(vb + 32), dv2 = desc_sw128(vb + 64), dv3 = desc_sw128(vb + 96);
    mbar_wait_p(X_VFULL(tp % XVB), (tp / XVB) & 1);
    wg_fence();
    wgmma_pv8(o, pf[0], dv0);
    wgmma_pv8(o, pf[1], dv1);
    wgmma_pv8(o, pf[2], dv2);
    wgmma_pv8(o, pf[3], dv3);
    wg_commit();
    wg_wait<0>();
    fence_regs(o);
  }
  }
  float fs[2], la[2];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    float sum = rsum[i];
    sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffffu, sum, 2));
    sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffffu, sum, 1));
    const float inv = (sum == 0.f || sum != sum) ? 0.f : rcpa(sum);
    fs[i] = __fmul_rn(inv, vsc);
    const float s2 = __fmul_rn(sum, 0.00390625f);
    const float c = __fmul_rn(sl2, 0.693147182f);
    const float m = rmax[i] == NEG_INF ? 0.f : rmax[i];
    la[i] = (s2 == 0.f || s2 != s2) ? NEG_INF : __fmaf_rn(m, c, __fmul_rn(lg2a(s2), 0.693147182f));
  }
#pragma unroll
  for (int k = 0; k < 32; ++k) o[k] = __fmul_rn(o[k], fs[(k & 3) >> 1]);
  const int64_t ub = (int64_t)(b * p.Hkv + hk);
  float* ob = p.opart + ((ub * p.S + split) << 12);
#pragma unroll
  for (int v = 0; v < 8; ++v) {
    *(float2*)(ob + r0 * 64 + 8 * v + 2 * t4) = make_float2(o[4 * v], o[4 * v + 1]);
    *(float2*)(ob + r1 * 64 + 8 * v + 2 * t4) = make_float2(o[4 * v + 2], o[4 * v + 3]);
  }
  if (t4 == 0) {
    float* lb = p.lpart + ub * 64 * p.S + split;
    lb[(int64_t)r0 * p.S] = la[0];
    lb[(int64_t)r1 * p.S] = la[1];
  }
#undef X_FULL
#undef X_EMPTY
#undef X_VFULL
#undef X_VEMPTY
#undef X_KVR
}

__global__ void __launch_bounds__(16 * XROWS) fx_combine(const XParams p) {
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
  const int sk_l = fx_sk_lane(p);
  const int tid = threadIdx.x, lane = tid & 31, l16 = lane & 15;
  const int Lq = 8;
  const int R = p.B * Lq * p.Hq;
  const int rowg = blockIdx.x * XROWS + (tid >> 4);
  const bool live = rowg < R;
  const int rr = live ? rowg : R - 1;
  const int tokg = rr / p.Hq, head = rr - tokg * p.Hq;
  const int b = tokg / Lq, tok = tokg - b * Lq;
  const int G = 8, hk = head / G, r64 = tok * G + (head - hk * G);
  const uint16_t* gp = p.qkv + (int64_t)tokg * p.row_stride + (p.Hq + 2 * p.Hkv) * 64 + head * 64 + 4 * l16;
  const uint2 gr = __ldg((const uint2*)gp);
  const int tot = fx_total_blocks(p, sk_l);
  const int skw = __shfl_sync(0xffffffffu, sk_l, b & 31);
  const int sk = p.B <= 32 ? skw : __ldg(p.cache_seqlens + b);
  int per, nblk, noff;
  if (p.window_left >= 0) fx_plan<true>(p, tot, sk, per, nblk, noff);
  else fx_plan<false>(p, tot, sk, per, nblk, noff);
  const int nne = per > 0 ? (nblk + per - 1) / per : 0;
  const int nmx = max(nne, __shfl_xor_sync(0xffffffffu, nne, 16));
  const int nj = (nmx + 15) >> 4;
  const int64_t ub = (int64_t)(b * p.Hkv + hk);
  const float* lr = p.lpart + (ub * 64 + r64) * p.S;
  const float* ob = p.opart + ((ub * p.S) << 12) + r64 * 64 + 4 * l16;
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
  float lv[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int s = l16 + 16 * j;
    lv[j] = (j < nj && s < nne) ? __ldcg(lr + s) : NEG_INF;
  }
  float4 x0[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) x0[i] = (i < nne) ? __ldcg((const float4*)(ob + ((int64_t)i << 12))) : make_float4(0.f, 0.f, 0.f, 0.f);
  float mx = lv[0];
#pragma unroll
  for (int j = 1; j < 8; ++j) if (j < nj) mx = fmaxf(mx, lv[j]);
  mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 8));
  mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
  mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
  mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
  const float cur = mx == NEG_INF ? 0.f : mx;
  float sum = 0.f;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    if (j < nj) {
      const float sc = ex2(__fmul_rn(__fsub_rn(lv[j], cur), 1.44269502f));
      sum = __fadd_rn(sum, sc);
      lv[j] = sc;
    }
  }
  sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffffu, sum, 8));
  sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffffu, sum, 4));
  sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffffu, sum, 2));
  sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffffu, sum, 1));
  const float inv = (sum == 0.f || sum != sum) ? 0.f : rcpa(sum);
#pragma unroll
  for (int j = 0; j < 8; ++j) lv[j] = __fmul_rn(lv[j], inv);
  float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const float w = __shfl_sync(0xffffffffu, lv[0], (lane & 16) | i);
    if (i < nne && w > 0.f) {
      a0 = __fmaf_rn(w, x0[i].x, a0); a1 = __fmaf_rn(w, x0[i].y, a1); a2 = __fmaf_rn(w, x0[i].z, a2); a3 = __fmaf_rn(w, x0[i].w, a3);
    }
  }
  auto epilogue = [&]() {
    const float4 ov = make_float4(bfr(a0), bfr(a1), bfr(a2), bfr(a3));
    const float ss = ng_sumsq(ov, p.g8 != 0);
    const float rs = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
    if (live) {
      const float g0 = sigm(bf_lo(gr.x)), g1 = sigm(bf_hi(gr.x));
      const float g2 = sigm(bf_lo(gr.y)), g3 = sigm(bf_hi(gr.y));
      *(uint2*)(p.out + (int64_t)tokg * (p.Hq * 64) + head * 64 + 4 * l16) =
          make_uint2(pack_bf2(ov.x * rs * g0, ov.y * rs * g1), pack_bf2(ov.z * rs * g2, ov.w * rs * g3));
    }
  };
  if (nj <= 1) {
    epilogue();
    return;
  }
#pragma unroll 1
  for (int j = 1; j < nj; ++j) {
    float lvj = lv[1];
#pragma unroll
    for (int jj = 2; jj < 8; ++jj) if (j == jj) lvj = lv[jj];
    float4 x[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const int s = 16 * j + i;
      x[i] = (s < nne) ? __ldcg((const float4*)(ob + ((int64_t)s << 12))) : make_float4(0.f, 0.f, 0.f, 0.f);
    }
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const float w = __shfl_sync(0xffffffffu, lvj, (lane & 16) | i);
      if (16 * j + i < nne && w > 0.f) {
        a0 = __fmaf_rn(w, x[i].x, a0); a1 = __fmaf_rn(w, x[i].y, a1); a2 = __fmaf_rn(w, x[i].z, a2); a3 = __fmaf_rn(w, x[i].w, a3);
      }
    }
  }
  epilogue();
}

"""


def _wgmma_qk(zero):
    """wgmma m64n128k32 e4m3 (SS): D = A * B (zero) or D += A * B."""
    regs = ",".join("%" + str(i) for i in range(64))
    cons = ", ".join(('"=f"' if zero else '"+f"') + "(d[" + str(i) + "])" for i in range(64))
    return ("__device__ __forceinline__ void wgmma_qk_" + ("0" if zero else "1")
            + "(float (&d)[64], uint64_t da, uint64_t db) {\n"
            '  asm volatile("{\\n.reg .pred p;\\nsetp.ne.b32 p, %66, 0;\\n"\n'
            '               "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {' + regs + '}, %64, %65, p, 1, 1;\\n}\\n"\n'
            "               : " + cons + ' : "l"(da), "l"(db), "r"(' + ("0" if zero else "1") + "));\n}\n")


SOURCE = SOURCE.replace("//WGMMA_QK//", _wgmma_qk(True) + _wgmma_qk(False))
NVRTC_OPTS = ("-arch=sm_90a", "-std=c++17")
_COMBOS = ((True, 2, 4), (True, 2, 8), (True, 2, 16), (False, 2, 4), (False, 2, 8), (False, 2, 16), (False, 4, 4),
           (False, 4, 8), (False, 4, 16))
K_MAIN = {(lo, pd, q): f"fx_main<{'true' if lo else 'false'}, {pd}, {q}>" for lo, pd, q in _COMBOS}
K_COMBINE = "fx_combine"
KERNEL_NAMES = tuple(K_MAIN.values()) + (K_COMBINE,)
# Kernel form per call: full-attention layers take the deeper-pipelined PD 4 form
# (four KV tiles per step, more warpgroups per CTA) from this many sequences per
# verify batch and the PD 2 form below it. With the split plan the SMs are full
# from about 4 sequences at long contexts (measured on H100: 44.5 vs 45.4 us at
# 4 sequences, 75-84K keys; no gain at 1). Both forms compute the same bits.
PD4_MIN_B = 4
XS, XVB, XROWS = 8, 3, 4
SMEM_MAIN = 1024 + XS * 16384 + XVB * 8192 + 4096 + 1024 + 2048 + (2 * XS + 2 * XVB + 1) * 8
SMEM_WIDE = 1024 + XS * 16384 + XVB * 8192 + 4096 + 1024 + 2048 + ((2 * XS + 2 * XVB + 17) * 8 + 15) // 16 * 16 + 41984
KBLOCK_M, KBLOCK_N = 64, 128


class XParams(ctypes.Structure):
    """The kernels' XParams struct (passed by value)."""

    _fields_ = [(n, ctypes.c_void_p) for n in (
        "qkv", "positions", "cache_loc", "cache_seqlens", "page_table", "k_cache", "v_cache", "k_scale", "v_scale",
        "cos_sin", "out", "opart", "lpart")] + [(n, ctypes.c_int) for n in (
            "B", "L", "Hq", "Hkv", "page_shift", "pt_stride", "window_left", "rope", "row_stride", "S", "nsm", "g8")] + \
        [("sl2h", ctypes.c_float)]


def _wide(expr):
    """Whether kernel `expr` runs three consumer warpgroups (640 threads): the full-layer PD 4 kernels."""
    return expr.startswith("fx_main<false, 4,")


_FNS = None


def build():
    """Compile (or load from the cubin cache) the kernels; set their shared-memory attribute."""
    global _FNS
    if _FNS is None:
        cubin, names = _nv.compile_program(SOURCE, "muse_attn_x", NVRTC_OPTS, KERNEL_NAMES)
        module = _nv.load_module(cubin)
        fns = {}
        for expr in KERNEL_NAMES:
            f = _nv.check(_cu.cuModuleGetFunction(module, names[expr].encode()))
            _nv.check(_cu.cuFuncSetAttribute(
                f, _cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, SMEM_WIDE if _wide(expr) else SMEM_MAIN))
            fns[expr] = f
        _FNS = fns
    return _FNS


def _heuristic(total_mblocks, num_sms, num_n_blocks, num_m_blocks, size_one_kv_head, causal_or_local, max_splits):
    """FA3's num_splits_heuristic (float32 waves as the C++ computes them)."""
    if total_mblocks >= 0.8 * num_sms:
        size_l2 = 50 * 1024 * 1024
        if size_one_kv_head > size_l2 and num_m_blocks >= num_sms * 2 and not causal_or_local:
            return min((size_one_kv_head + size_l2 - 1) // size_l2, max_splits)
        return 1
    if num_n_blocks <= 4:
        return 1
    max_splits = min(max_splits, num_sms, num_n_blocks)
    eff = []
    for ns in range(1, max_splits + 1):
        n_waves = np.float32(total_mblocks * ns) / np.float32(num_sms)
        eff.append(np.float32(n_waves / np.float32(math.ceil(n_waves))))
    mx = max(eff)
    for ns in range(1, max_splits + 1):
        if float(eff[ns - 1]) >= 0.85 * float(mx):
            return ns
    return 1


_PLAN = {}


def _plan(seqlen_k, window, Hq, Hkv, L, nsm, B):
    """(static split count, window_left) as FA3's mha_fwd + get_num_splits choose them (shapes only: graph safe)."""
    key = (seqlen_k, window, Hq, Hkv, L, nsm, B)
    if key not in _PLAN:
        wl = window - 1 if window else -1
        if wl >= seqlen_k - 1:
            wl = -1
        nmb = (L * (Hq // Hkv) + KBLOCK_M - 1) // KBLOCK_M
        loaded = max(0, min(seqlen_k, wl + 1 + KBLOCK_M)) if wl >= 0 else seqlen_k
        nnb = (loaded + KBLOCK_N - 1) // KBLOCK_N
        S = _heuristic(B * Hkv * nmb, nsm, nnb, nmb, seqlen_k * 128, True, 128)
        _PLAN[key] = (S, wl)
    return _PLAN[key]


_NSM = {}


def _num_sms(dev):
    d = dev.index if dev.index is not None else torch.cuda.current_device()
    if d not in _NSM:
        _NSM[d] = torch.cuda.get_device_properties(d).multi_processor_count
    return _NSM[d]


MAX_SPLITS = 128  # the split cap _plan passes to FA3's heuristic
_BUFS = {}


def _bufs(dev, n_o, n_l):
    """FP32 split partials (outputs, LSEs), shared by the layers (they run in order on one stream)."""
    key = (dev.type, dev.index)
    o, lse, keep = _BUFS.get(key, (None, None, []))
    if o is None or o.numel() < n_o:
        o = torch.empty(max(n_o, 1 << 20), dtype=torch.float32, device=dev)
        keep.append(o)
    if lse is None or lse.numel() < n_l:
        lse = torch.empty(max(n_l, 1 << 16), dtype=torch.float32, device=dev)
        keep.append(lse)
    if not torch.cuda.is_current_stream_capturing():
        # Memory allocated during capture belongs to that graph's pool: use it, but never cache it for others.
        _BUFS[key] = (o, lse, keep)
    return o, lse


def reserve(dev, max_batch, num_kv_heads):
    """Size the split partial buffers for verify batches of up to max_batch sequences."""
    _bufs(dev, max_batch * num_kv_heads * MAX_SPLITS * 4096, max_batch * num_kv_heads * 64 * MAX_SPLITS)


_ONES = {}


def _one(dev):
    key = (dev.type, dev.index)
    if key not in _ONES:
        _ONES[key] = torch.ones(1, dtype=torch.float32, device=dev)
    return _ONES[key]


def _launch(f, grid, block, smem, stream, p, pdl=False):
    _nv.launch(f, grid[:2], block, stream, (p,), smem=smem, pdl=pdl)


def supports(q_len, num_q_heads, num_kv_heads, k_cache=None):
    """Whether run() takes this call: verify blocks of 8 tokens, 8 query heads per KV head, page size 1."""
    return q_len == 8 and num_q_heads == 8 * num_kv_heads and (k_cache is None or k_cache.shape[1] == 1)


def run(qkv, positions, page_table, cache_seqlens, k_cache, v_cache, cache_loc, k_scale, v_scale, window, cos_sin,
        sm_scale, q_len, num_q_heads, num_kv_heads, qk_norm_rows=None):
    """[T, Hq * 64] BF16 = rms_norm_gate(FA3(q, K, V), gate) as stock computes it, after storing the block's K/V."""
    T = qkv.shape[0]
    L = q_len
    B = T // L
    Hq, Hkv = num_q_heads, num_kv_heads
    if L != 8 or Hq != 8 * Hkv or k_cache.shape[1] != 1:
        raise ValueError("attn_verify_x: verify blocks with q_len 8, 8 query heads per KV head and page size 1 only")
    nq_rows = T * (Hq + Hkv) if qk_norm_rows is None else qk_norm_rows
    dev = qkv.device
    nsm = _num_sms(dev)
    S, wl = _plan(page_table.shape[1], window, Hq, Hkv, L, nsm, B)
    opart, lpart = _bufs(dev, B * Hkv * S * 4096, B * Hkv * 64 * S)
    U = min(S * B, 64 + B)
    stream = torch.cuda.current_stream(dev).cuda_stream
    out = torch.empty((T, Hq * 64), dtype=torch.bfloat16, device=dev)
    one = _one(dev)
    sl2h = float(np.float32(np.float64(np.float32(sm_scale)) * np.float64(math.log2(math.e))))
    p = XParams(
        qkv.data_ptr(), positions.data_ptr(), cache_loc.data_ptr(), cache_seqlens.data_ptr(), page_table.data_ptr(),
        k_cache.data_ptr(), v_cache.data_ptr(), (k_scale if k_scale is not None else one).data_ptr(),
        (v_scale if v_scale is not None else one).data_ptr(), cos_sin.data_ptr() if cos_sin is not None else 0,
        out.data_ptr(), opart.data_ptr(), lpart.data_ptr(),
        B, L, Hq, Hkv, 0, page_table.stride(0), wl, 1 if cos_sin is not None else 0,
        qkv.stride(0), S, nsm, 1 if T * Hq * 16 > nsm * 256 else 0, sl2h)
    fns = build()
    qkn = 4 if nq_rows < 1024 else (8 if nq_rows < 8192 else 16)
    pd = 4 if wl < 0 and B >= PD4_MIN_B else 2
    kmain = K_MAIN[(wl >= 0, pd, qkn)]
    wide = _wide(kmain)
    _launch(fns[kmain], (Hkv, U, 1), 640 if wide else 384, SMEM_WIDE if wide else SMEM_MAIN, stream, p)
    _launch(fns[K_COMBINE], ((T * Hq + XROWS - 1) // XROWS, 1, 1), 16 * XROWS, 0, stream, p, pdl=True)
    return out
