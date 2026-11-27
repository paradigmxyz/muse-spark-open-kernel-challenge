"""Muse Spark full-attention decode/verify on Hopper: a wgmma kernel over the FP8 paged KV cache
plus a merge that applies the output norm-gate, for batches where the split-KV Triton kernel in
``muse_spark_decode_attention`` loses to FA3 (many requests on a full-attention layer).

Inputs are what the FA3 path already has after ``FusedQKNorm`` wrote the step's K/V rows to the
cache: the E4M3 normalized query, the cache, the page table and ``cache_seqlens`` (the step's own
tokens included, FA3's convention). Per KV-head pair, ``N`` CTAs split the concatenated 64-key
blocks of all requests evenly (a CTA may cross request boundaries), compute Q.K with
``wgmma ... e4m3.e4m3`` and P.V with ``wgmma ... f16.f16`` (P kept in FP16, finer than FA3's
E4M3 P), and write per-request partials (max, sum, unnormalized output) to a workspace.
``attn_merge2`` combines a request's partials, divides, and writes
``rmsnorm(o) * sigmoid(gate)`` in BF16, i.e. what ``FusedRMSNormGate`` does after FA3.

The CUDA source is compiled at first use with NVRTC (the CUDA runtime's compiler library that
ships with PyTorch's CUDA wheels) and launched through the driver API on the current stream, so
it captures into CUDA graphs. Any failure to load or compile disables the path and callers keep
FA3. Work splits depend on shapes only and per-CTA ranges are computed on the device from
``cache_seqlens``, so one graph serves any lengths. The workspace (~17 MB) is allocated once.
"""

from __future__ import annotations

import ctypes
import glob
import logging
import os
from typing import Dict, Optional, Tuple

import torch

logger = logging.getLogger(__name__)

_SOURCE = r"""
typedef unsigned int u32;
typedef unsigned long long u64;
#define HQ (HKV * 8)
#define RL (L * 8)
#define BN 64
#define PD (2 * NST - 1)       // page-table prefetch distance (blocks)
#define IDXR (PD + NST + 1)
#define STG 16384
#define NEG_INF __int_as_float(0xff800000)

#ifndef STAMP
#define STAMP 0
#endif
__device__ unsigned long long g_stamp[2048 * 4];
__device__ __forceinline__ unsigned long long gtime() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
#define STAMPT(k) do { if (STAMP && threadIdx.x == 0 && blockIdx.y == 0 && blockIdx.x < 2048) g_stamp[blockIdx.x * 4 + (k)] = gtime(); } while (0)

__device__ __forceinline__ u32 smem_addr(const void* p) { return (u32)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void cp_async16(u32 dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_async4(u32 dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }
__device__ __forceinline__ void bar_sync(int id) { asm volatile("bar.sync %0, 128;\n" :: "r"(id) : "memory"); }
__device__ __forceinline__ void bar_all() { asm volatile("bar.sync 1, 256;\n" ::: "memory"); }
__device__ __forceinline__ void fence_async() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory"); }
__device__ __forceinline__ void reg_fence(float (&d)[32]) {
#pragma unroll
  for (int i = 0; i < 32; ++i) asm volatile("" : "+f"(d[i]) :: "memory");
}
__device__ __forceinline__ uint4 lds128(u32 a) {
  uint4 v; asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
  return v;
}
__device__ __forceinline__ void sts128(u32 a, u32 x, u32 y, u32 z, u32 w) {
  asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};\n" :: "r"(a), "r"(x), "r"(y), "r"(z), "r"(w) : "memory");
}
__device__ __forceinline__ void e4m3x4_to_f16(u32 x, u32& lo, u32& hi) {
  asm("{\n.reg .b16 a, b;\nmov.b32 {a, b}, %2;\ncvt.rn.f16x2.e4m3x2 %0, a;\ncvt.rn.f16x2.e4m3x2 %1, b;\n}\n"
      : "=r"(lo), "=r"(hi) : "r"(x));
}
__device__ __forceinline__ u32 pack_f16(float lo, float hi) {
  u32 r; asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo)); return r;
}
__device__ __forceinline__ u32 pack_bf16(float lo, float hi) {
  u32 r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo)); return r;
}
// exp2 on the FMA pipe (FA4-style MUFU offload): round-to-int via the 1.5*2^23 trick, degree-4 poly of 2^f on
// [-0.5, 0.5] (rel err ~4e-5, below f16 P precision), exponent inserted with one IMAD.
__device__ __forceinline__ float ex2_poly(float x) {
  x = fmaxf(x, -127.f);
  const float t = x + 12582912.f;
  const float f = x - (t - 12582912.f);
  float p = fmaf(0.0096181291f, f, 0.0555041087f);
  p = fmaf(p, f, 0.2402265070f);
  p = fmaf(p, f, 0.6931471806f);
  p = fmaf(p, f, 1.0f);
  return __int_as_float(__float_as_int(p) + (__float_as_int(t) << 23));
}
template <bool V> struct BoolC { static constexpr bool value = V; };
__device__ __forceinline__ u32 ex2_h2(u32 x) { u32 y; asm("ex2.approx.f16x2 %0, %1;\n" : "=r"(y) : "r"(x)); return y; }
__device__ __forceinline__ u32 hadd2(u32 a, u32 b) { u32 y; asm("add.rn.f16x2 %0, %1, %2;\n" : "=r"(y) : "r"(a), "r"(b)); return y; }
__device__ __forceinline__ float2 h2_to_f2(u32 x) {
  float2 r;
  asm("{\n.reg .b16 lo, hi;\nmov.b32 {lo, hi}, %2;\ncvt.f32.f16 %0, lo;\ncvt.f32.f16 %1, hi;\n}\n" : "=f"(r.x), "=f"(r.y) : "r"(x));
  return r;
}
__device__ __forceinline__ float ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x)); return y; }

// K-major, 128B swizzle: rows of 128 B (both heads), 8-row groups 1024 B apart.
__device__ __forceinline__ u64 desc_k(u32 a) {
  return (u64)((a & 0x3FFFF) >> 4) | ((u64)1 << 16) | ((u64)(1024 >> 4) << 32) | ((u64)1 << 62);
}
// MN-major (transposed B), 128B swizzle: rows (keys) of 128 B = 64 f16 dims, 8-key groups 1024 B apart.
__device__ __forceinline__ u64 desc_v(u32 a) {
  return (u64)((a & 0x3FFFF) >> 4) | ((u64)1 << 16) | ((u64)(1024 >> 4) << 32) | ((u64)1 << 62);
}


// rows of one (b, hp) pair: item = (row rr in 0..2*RL, dim quad dq); 16 consecutive lanes per row.
__device__ __forceinline__ void finish_row(float4 a, float Ls, int b, int hp, int rr, int dq, float vsc, unsigned mask,
                                           const unsigned short* QKV, unsigned short* OUT, int stride_qkv) {
  const int hh = rr / RL, r = rr % RL;
  const float inv = vsc / Ls;
  a.x *= inv; a.y *= inv; a.z *= inv; a.w *= inv;
  float ss = a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w;
#pragma unroll
  for (int d = 8; d > 0; d >>= 1) ss += __shfl_xor_sync(mask, ss, d);
  const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
  const int j = r >> 3, head = (2 * hp + hh) * 8 + (r & 7);
  const uint2 gb = *(const uint2*)(QKV + (size_t)(b * L + j) * stride_qkv + (HQ + 2 * HKV) * 64 + head * 64 + 4 * dq);
  const float g0 = __uint_as_float(gb.x << 16), g1 = __uint_as_float(gb.x & 0xffff0000u);
  const float g2 = __uint_as_float(gb.y << 16), g3 = __uint_as_float(gb.y & 0xffff0000u);
  uint2 o;
  o.x = pack_bf16(a.x * rn / (1.f + __expf(-g0)), a.y * rn / (1.f + __expf(-g1)));
  o.y = pack_bf16(a.z * rn / (1.f + __expf(-g2)), a.w * rn / (1.f + __expf(-g3)));
  *(uint2*)(OUT + ((size_t)(b * L + j) * HQ + head) * 64 + 4 * dq) = o;
}

template <int SD>
__device__ __forceinline__ void wgmma_qk(float (&d)[32], const u32 (&a)[4], u64 desc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
               "{" ACC_LIST "}, {%32,%33,%34,%35}, %36, p, 1, 1;\n}\n"
               : ACC_OUT
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "n"(SD));
}
__device__ __forceinline__ void wgmma_pv(float (&d)[32], const u32 (&a)[4], u64 desc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
               "{" ACC_LIST "}, {%32,%33,%34,%35}, %36, p, 1, 1, 1;\n}\n"
               : ACC_OUT
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "n"(1));
}

// Balanced schedule: per-request block counts nb_b = ceil((seq_b + L) / 64) are concatenated; CTA c of N
// (per KV-head pair) takes blocks [c*NB/N, (c+1)*NB/N), crossing request boundaries. Its partial for request b
// has id c + b (unique; the ids of one request are contiguous: cta_of(first block) + b .. cta_of(last) + b).
#define MAXB 256
__device__ __forceinline__ int blk_start(int c, int NB, int N) { return (int)(((long long)c * NB) / N); }
__device__ __forceinline__ int cta_of(int x, int NB, int N) {
  int c = (int)(((long long)x * N) / NB);
  while (c + 1 < N && blk_start(c + 1, NB, N) <= x) ++c;
  while (c > 0 && blk_start(c, NB, N) > x) --c;
  return c;
}
#define PSTRIDE_O ((size_t)HKV * RL * 64)    // floats between partial ids (HP pairs x 2 heads x RL x 64)
#define PSTRIDE_M ((size_t)HKV * RL * 2)

__device__ __forceinline__ void merge_req(int b, int hp, int id0, int cnt, int tid, int nthr,
                                          const float* WSO, const float* WSM, const unsigned short* QKV,
                                          unsigned short* OUT, float vsc, int stride_qkv) {
  for (int item = tid; item < 2 * RL * 16; item += nthr) {
    const int rr = item >> 4, dq = item & 15;
    const int hh = rr / RL, r = rr % RL;
    const float* wm = WSM + (size_t)id0 * PSTRIDE_M + ((size_t)hp * 2 + hh) * RL * 2 + r * 2;
    const float* wo = WSO + (size_t)id0 * PSTRIDE_O + ((size_t)hp * 2 + hh) * RL * 64 + r * 64 + 4 * dq;
    float M = -1e30f;
    for (int k = 0; k < cnt; ++k) M = fmaxf(M, __ldcg(wm + k * PSTRIDE_M));
    float Ls = 0.f;
    float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll 4
    for (int k = 0; k < cnt; ++k) {
      const float2 ml = __ldcg((const float2*)(wm + k * PSTRIDE_M));
      const float4 v = __ldcg((const float4*)(wo + k * PSTRIDE_O));
      const float wgt = ex2(ml.x - M);
      Ls += wgt * ml.y;
      a.x += wgt * v.x; a.y += wgt * v.y; a.z += wgt * v.z; a.w += wgt * v.w;
    }
    finish_row(a, Ls, b, hp, rr, dq, vsc, 0xffffffffu, QKV, OUT, stride_qkv);
  }
}

#ifndef INPREP
#define INPREP 0
#endif
#ifndef PDLW
#define PDLW 0
#endif
#ifndef WIN
#define WIN 0
#endif
// first key a request attends (sliding: the oldest key of row j=0's window; full: 0)  (proof seq 494)
// SGLang's cache_seqlens include the step's own L tokens (FA3's convention); the kernel counts past keys.
__device__ __forceinline__ int past_len(int cache_seqlen) { return max(cache_seqlen - L, 0); }
__device__ __forceinline__ int win_start(int seq) { return WIN ? max(0, seq - (WIN - 1)) : 0; }
#ifndef QS
#define QS 2
#endif
#define QROW (L * 16 * 64)          // bytes of one request's e4m3 queries for one head pair
#define FB_TH 90.f
#ifndef NORED
#define NORED 0      // timing experiments: 1 no combine writes, 2 plain st.cg instead of red
#endif
#ifndef NOFIN
#define NOFIN 0
#endif
#ifndef NOTICK
#define NOTICK 0
#endif
#ifndef NOPREP
#define NOPREP 0
#endif
#ifndef PREP_LATE
#define PREP_LATE 1   // q prep after the first stages are issued (new k/v rows are always written before)
#endif

__device__ __forceinline__ u32 f4_to_e4m3(float a, float b, float c, float d) {
  u32 r;
  asm("{\n.reg .b16 lo, hi;\ncvt.rn.satfinite.e4m3x2.f32 lo, %2, %1;\ncvt.rn.satfinite.e4m3x2.f32 hi, %4, %3;\n"
      "mov.b32 %0, {lo, hi};\n}\n" : "=r"(r) : "f"(a), "f"(b), "f"(c), "f"(d));
  return r;
}
__device__ __forceinline__ float4 e4m3x4_to_f4(u32 x) {
  u32 lo, hi;
  e4m3x4_to_f16(x, lo, hi);
  const float2 a = h2_to_f2(lo), b = h2_to_f2(hi);
  return make_float4(a.x, a.y, b.x, b.y);
}
__device__ __forceinline__ float4 bf16x4(uint2 v) {
  return make_float4(__uint_as_float(v.x << 16), __uint_as_float(v.x & 0xffff0000u),
                     __uint_as_float(v.y << 16), __uint_as_float(v.y & 0xffff0000u));
}
__device__ __forceinline__ float red16(float s) {
#pragma unroll
  for (int d = 8; d > 0; d >>= 1) s += __shfl_xor_sync(0xffffffffu, s, d);
  return s;
}

// Prep of request b for head pair hp, all 256 threads (16 lanes per 64-wide row, 4 elements per lane).
//  phase 1: the L new keys/values of kv heads 2hp, 2hp+1: rmsnorm(k)/ks, v/vs -> e4m3; k kept in s_k;
//           written to the cache rows LOC[b*L+j] when WR (identical bytes from every writer CTA).
//  phase 2 (DOQ): q rows (j, 16 heads) rmsnorm -> e4m3 into sq; anchor c = (q.k_self) * qk_scale + 32 into sc.
__device__ __forceinline__ void prep_req(int b, int hp, bool WR, bool DOQ, unsigned char* sq, float* sc,
                                         unsigned char* s_k, const unsigned short* QKV, unsigned char* KC,
                                         unsigned char* VC, const long long* LOC, float ks, float vs,
                                         float qk_scale, int stride_qkv, int tid) {
  const int sub = tid & 15, grp = tid >> 4;
  constexpr int N1 = (4 * L + 15) / 16, N2 = L;      // rows per 16-lane group in phase 1 / phase 2
  // every global load first (one latency for the whole prep), then the math
  uint2 x1[N1], x2[N2];
#pragma unroll
  for (int u = 0; u < N1; ++u) {
    const int item = grp + 16 * u;
    x1[u] = make_uint2(0u, 0u);
    if (item < 4 * L) {
      const bool isv = item >= 2 * L;
      const int idx = isv ? item - 2 * L : item;
      const int j = idx >> 1, kvh = 2 * hp + (idx & 1);
      x1[u] = __ldg((const uint2*)(QKV + (size_t)(b * L + j) * stride_qkv + (HQ + (isv ? HKV : 0) + kvh) * 64 + 4 * sub));
    }
  }
#pragma unroll
  for (int u = 0; u < N2; ++u) {
    const int item = grp + 16 * u, j = item >> 4, hl = item & 15;
    x2[u] = DOQ ? __ldg((const uint2*)(QKV + (size_t)(b * L + j) * stride_qkv + (16 * hp + hl) * 64 + 4 * sub))
                : make_uint2(0u, 0u);
  }
  long long rows[N1];
#pragma unroll
  for (int u = 0; u < N1; ++u) {
    const int item = grp + 16 * u;
    const int idx = item >= 2 * L ? item - 2 * L : item;
    rows[u] = (WR && item < 4 * L) ? __ldg(LOC + b * L + (idx >> 1)) : 0;
  }
#pragma unroll
  for (int u = 0; u < N1; ++u) {
    const int item = grp + 16 * u;
    if (item < 4 * L) {           // uniform per 16-lane group; 4L is a multiple of 2 groups -> whole warps
      const bool isv = item >= 2 * L;
      const int idx = isv ? item - 2 * L : item;
      const int j = idx >> 1, hh = idx & 1, kvh = 2 * hp + hh;
      const float4 x = bf16x4(x1[u]);
      float s;
      if (!isv) s = rsqrtf(red16(x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w) * (1.f / 64.f) + 1e-5f) / ks;
      else s = 1.f / vs;
      const u32 e = f4_to_e4m3(x.x * s, x.y * s, x.z * s, x.w * s);
      if (!isv) *(u32*)(s_k + (j * 2 + hh) * 64 + 4 * sub) = e;
      if (WR) *(u32*)((isv ? VC : KC) + (size_t)(rows[u] * HKV + kvh) * 64 + 4 * sub) = e;
    }
  }
  if (!DOQ) return;
  __syncthreads();
#pragma unroll
  for (int u = 0; u < N2; ++u) {
    const int item = grp + 16 * u, j = item >> 4, hl = item & 15, hh = hl >> 3;
    const float4 x = bf16x4(x2[u]);
    const float s = rsqrtf(red16(x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w) * (1.f / 64.f) + 1e-5f);
    const u32 e = f4_to_e4m3(x.x * s, x.y * s, x.z * s, x.w * s);
    *(u32*)(sq + (j * 16 + hl) * 64 + 4 * sub) = e;
    const float4 qf = e4m3x4_to_f4(e);
    const float4 kf = e4m3x4_to_f4(*(const u32*)(s_k + (j * 2 + hh) * 64 + 4 * sub));
    const float d = red16(qf.x * kf.x + qf.y * kf.y + qf.z * kf.z + qf.w * kf.w);
    if (sub == 0) sc[hh * RL + j * 8 + (hl & 7)] = d * qk_scale + 32.f;
  }
}

#ifndef MINB
#define MINB 2
#endif
#ifndef NOCOMPUTE
#define NOCOMPUTE 0
#endif
#ifndef LAZY
#define LAZY 0
#endif
#ifndef LAZY_TH
#define LAZY_TH 8.0f
#endif
#ifndef DEFER_PV
#define DEFER_PV 0
#endif
#ifndef POLY_Q
#define POLY_Q 0
#endif
#ifndef EXP16
#define EXP16 0
#endif
#ifndef CONV_AFTER
#define CONV_AFTER 0
#endif
extern "C" __global__ void __launch_bounds__(256, MINB)
attn_full(const unsigned char* __restrict__ Q, const unsigned char* __restrict__ KC,
          const unsigned char* __restrict__ VC, const int* __restrict__ PT, const int* __restrict__ SEQ,
          const unsigned short* __restrict__ QKV, unsigned short* __restrict__ OUT,
          float* __restrict__ WSO, float* __restrict__ WSM, int* __restrict__ CNT,
          const float* __restrict__ KSC, const float* __restrict__ VSC,
          int stride_pt, int stride_qkv, int B, int N, float qk_base) {
  extern __shared__ unsigned char smem_raw[];
  __shared__ int s_pref[MAXB + 1];
  __shared__ int s_merge[8];
  __shared__ int s_nmerge;
  __shared__ int s_idx[IDXR][BN];             // page-table ring (PAGE == 1): block y's rows in slot y % IDXR
#if INPREP
  __shared__ __align__(16) unsigned char s_q[QS][QROW];
  __shared__ float s_c[QS][2 * RL];
  __shared__ __align__(16) unsigned char s_k[L * 2 * 64];
#endif
  const int tid = threadIdx.x;
  STAMPT(0);
  const int h = tid >> 7, wt = tid & 127, w = wt >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int c = blockIdx.x, hp = blockIdx.y;
  const int HP = HKV / 2;
  const int kvh = 2 * hp + h;
#ifdef PADSMEM
  __shared__ unsigned char s_pad[PADSMEM];
  s_pad[tid] = (unsigned char)tid;
  if (c > 1000000) OUT[tid] = s_pad[(tid * 7) % PADSMEM];
#endif

  for (int i = tid; i < B; i += 256) s_pref[i + 1] = (past_len(SEQ[i]) + L - win_start(past_len(SEQ[i])) + BN - 1) / BN;
  __syncthreads();
  if (tid == 0) {
    s_pref[0] = 0;
    for (int i = 0; i < B; ++i) s_pref[i + 1] += s_pref[i];
    s_nmerge = 0;
  }
  __syncthreads();
  const int NB = s_pref[B];
  N = min(N, NB);                                  // every CTA below N gets >= 1 block
  if (c >= N) return;
  const int xs = blk_start(c, NB, N), xe = blk_start(c + 1, NB, N);

  const u32 base = (smem_addr(smem_raw) + 1023u) & ~1023u;
  // this WG's f16 V tile(s), 64 keys x 128 B (two when PV is deferred one iteration)
  const u32 vs_base = base + h * 8192 * (1 + DEFER_PV);
  const u32 stg0 = base + 16384 * (1 + DEFER_PV);  // NST stages of (K 8 KB, V 8 KB), full 128 B rows
  const float qk_scale = qk_base * KSC[0];
  const int r0 = 16 * w + g, r1 = r0 + 8;

  // ---- loader (whole CTA): thread -> key rows lr, lr+32 of the block, 16 B chunk lc of the 128 B row
  const int lr = tid >> 3, lc = tid & 7;
  const unsigned char* kg = KC + hp * 128 + lc * 16;
  const unsigned char* vg = VC + hp * 128 + lc * 16;
  int lb = 0;                                   // loader's request (rows)
  while (s_pref[lb + 1] <= xs) ++lb;
  int pb_ = lb;                                 // page-table prefetcher's request
  int cb = lb;                                  // compute's request
  // page-table prefetch of block y (PAGE == 1): 64 threads, one 4 B cp.async each, D blocks ahead of use
  auto pt_fetch = [&](int y) {
    if (tid < BN) {
      const u32 dst = smem_addr(&s_idx[y % IDXR][tid]);
      if (y < xe) {
        while (s_pref[pb_ + 1] <= y) ++pb_;
        const int sq = past_len(SEQ[pb_]);
        const int tk = win_start(sq) + (y - s_pref[pb_]) * BN + tid;
        if (tk < sq + L) cp_async4(dst, PT + (size_t)pb_ * stride_pt + tk);
        else *(volatile int*)&s_idx[y % IDXR][tid] = 0;
      }
    }
  };
  auto rowidx = [&](int x, int rr) -> long long {
    if (x >= xe) return 0;
    if (PAGE == 1) return (long long)s_idx[x % IDXR][rr];
    while (s_pref[lb + 1] <= x) ++lb;
    const int sq = past_len(SEQ[lb]);
    const int tk = win_start(sq) + (x - s_pref[lb]) * BN + rr;
    const int tot = sq + L;
    if (tk >= tot) return 0;
    const int* ptb = PT + (size_t)lb * stride_pt;
    return (long long)__ldg(ptb + tk / PAGE) * PAGE + tk % PAGE;
  };
  auto issue = [&](int x, long long ra, long long rb) {
    if (x < xe) {
      const u32 kd = stg0 + ((x - xs) % NST) * STG;
      const u32 vd = kd + 8192;
      cp_async16(kd + lr * 128 + ((lc ^ (lr & 7)) << 4), kg + ra * (HKV * 64));
      cp_async16(kd + (lr + 32) * 128 + ((lc ^ (lr & 7)) << 4), kg + rb * (HKV * 64));
      cp_async16(vd + lr * 128 + lc * 16, vg + ra * (HKV * 64));
      cp_async16(vd + (lr + 32) * 128 + lc * 16, vg + rb * (HKV * 64));
    }
  };
#if INPREP
  // in-CTA prep (E1a): new k/v rows of every request whose new-token blocks meet [xs, xe) are written before any
  // load is issued; e4m3 queries of the first QS requests into smem (later ones lazily at their segment start)
  const long long* LOC = (const long long*)Q;
  const float ks_ = KSC[0], vs_ = VSC[0];
  int b0 = 0;
  while (s_pref[b0 + 1] <= xs) ++b0;
  int be = b0;
  while (s_pref[be + 1] < xe) ++be;
  if (PAGE == 1) {
    for (int y = xs; y < xs + PD; ++y) pt_fetch(y);
    cp_commit();
  }
  for (int b = b0; b <= be; ++b) {
    const bool wr = (s_pref[b] + (past_len(SEQ[b]) - win_start(past_len(SEQ[b]))) / BN < xe) && (s_pref[b + 1] > xs);
    const bool dq = (b - b0) < QS;
    if (wr || dq) {
      prep_req(b, hp, wr, dq, s_q[(b - b0) % QS], s_c[(b - b0) % QS], s_k, QKV, (unsigned char*)KC,
               (unsigned char*)VC, LOC, ks_, vs_, qk_base * ks_, stride_qkv, tid);
      __syncthreads();
    }
  }
  __threadfence();
  if (PAGE == 1) cp_wait<0>();
  __syncthreads();
#else
  if (PAGE == 1) {
    // indices for the first PD blocks, waited for here (the only exposed page-table latency)
    for (int y = xs; y < xs + PD; ++y) pt_fetch(y);
    cp_commit();
    cp_wait<0>();
    __syncthreads();
  }
#endif
#if PDLW
  // launched as a programmatic dependent of prep_b: everything above (seq, page table) is independent of it.
  // Wait here only if a block holding new-token rows is among the first NST-1 issued blocks; else before load_q.
  bool early = false;
  for (int b = lb; b < B && s_pref[b] < min(xe, xs + NST - 1); ++b)
    if (s_pref[b] + (past_len(SEQ[b]) - win_start(past_len(SEQ[b]))) / BN < min(xe, xs + NST - 1)) early = true;
  if (early) asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
#pragma unroll
  for (int i = 0; i < NST - 1; ++i) {
    const long long ra = rowidx(xs + i, lr), rb = rowidx(xs + i, lr + 32);
    issue(xs + i, ra, rb);
    if (PAGE == 1) pt_fetch(xs + PD + i);
    cp_commit();
  }
#if PDLW
  if (!early) asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif

  float o[32];
  float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;
  u32 qa[2][4];
#pragma unroll
  for (int i = 0; i < 32; ++i) o[i] = 0.f;
  auto load_q = [&](int bq) {
#pragma unroll
    for (int kk = 0; kk < 2; ++kk)
#pragma unroll
      for (int y = 0; y < 2; ++y) {
        const int r = y ? r1 : r0;
        const int j = r >> 3;
        u32 v0 = 0, v1 = 0;
        if (j < L) {
#if INPREP
          const unsigned char* p = s_q[(bq - b0) % QS] + (j * 16 + h * 8 + (r & 7)) * 64 + 32 * kk + 4 * t;
#else
          const unsigned char* p = Q + ((size_t)(bq * L + j) * HQ + kvh * 8 + (r & 7)) * 64 + 32 * kk + 4 * t;
#endif
          v0 = *(const u32*)p;
          v1 = *(const u32*)(p + 16);
        }
        qa[kk][y] = v0;
        qa[kk][2 + y] = v1;
      }
  };
  load_q(cb);
  STAMPT(1);
  int seq = past_len(SEQ[cb]);
  int wst = win_start(seq);
  const bool active = (L == 8) || (w == 0);
  const int j0 = (L == 8) ? (r0 >> 3) : 0;
  const int j1 = (L == 8) ? (r1 >> 3) : 0;

  for (int x = xs; x < xe; ++x) {
    if (x == s_pref[cb + 1]) {                // segment start: next request
      ++cb;
      seq = past_len(SEQ[cb]);
      wst = win_start(seq);
#pragma unroll
      for (int i = 0; i < 32; ++i) o[i] = 0.f;
      m0 = m1 = -1e30f; l0 = l1 = 0.f;
#if INPREP
      if (cb - b0 >= QS) {
        __syncthreads();
        prep_req(cb, hp, false, true, s_q[(cb - b0) % QS], s_c[(cb - b0) % QS], s_k, QKV, (unsigned char*)KC,
                 (unsigned char*)VC, LOC, ks_, vs_, qk_base * ks_, stride_qkv, tid);
        __syncthreads();
      }
#endif
      load_q(cb);
    }
    cp_wait<NST - 2>();
    fence_async();
    bar_all();
    {
      const long long ra = rowidx(x + NST - 1, lr), rb = rowidx(x + NST - 1, lr + 32);
      issue(x + NST - 1, ra, rb);
      if (PAGE == 1) pt_fetch(x + NST - 1 + PD);
      cp_commit();
    }
    if (NOCOMPUTE) {   // gather ceiling: touch one word of the stage so the loads are consumed
      const int st = (x - xs) % NST;
      o[0] += __int_as_float(lds128(stg0 + st * STG + tid * 16).x & 0x3f000000);
      continue;
    }
    const u32 vs_addr = vs_base + (DEFER_PV ? ((x - xs) & 1) * 8192 : 0);
    const int st = (x - xs) % NST;
    const u32 kaddr = stg0 + st * STG + 64 * h;   // this head's 64 B of each 128 B row
    const u32 vaddr = stg0 + st * STG + 8192 + 64 * h;

    float sc[32];
    wg_fence();
    wgmma_qk<0>(sc, qa[0], desc_k(kaddr));
    wgmma_qk<1>(sc, qa[1], desc_k(kaddr + 32));
    wg_commit();

    if (!CONV_AFTER) {
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int task = wt + 128 * it;
      const int r = task >> 2, cc = task & 3;
      const uint4 v = lds128(vaddr + r * 128 + cc * 16);
      u32 y0, y1, y2, y3, y4, y5, y6, y7;
      e4m3x4_to_f16(v.x, y0, y1);
      e4m3x4_to_f16(v.y, y2, y3);
      e4m3x4_to_f16(v.z, y4, y5);
      e4m3x4_to_f16(v.w, y6, y7);
      sts128(vs_addr + r * 128 + (((2 * cc) ^ (r & 7)) << 4), y0, y1, y2, y3);
      sts128(vs_addr + r * 128 + (((2 * cc + 1) ^ (r & 7)) << 4), y4, y5, y6, y7);
    }
    fence_async();

    }
    wg_wait<0>();          // QK(x) and, when deferred, PV(x-1)
    reg_fence(sc);
    if (DEFER_PV) reg_fence(o);
    if (CONV_AFTER) {
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int task = wt + 128 * it;
      const int r = task >> 2, cc = task & 3;
      const uint4 v = lds128(vaddr + r * 128 + cc * 16);
      u32 y0, y1, y2, y3, y4, y5, y6, y7;
      e4m3x4_to_f16(v.x, y0, y1);
      e4m3x4_to_f16(v.y, y2, y3);
      e4m3x4_to_f16(v.z, y4, y5);
      e4m3x4_to_f16(v.w, y6, y7);
      sts128(vs_addr + r * 128 + (((2 * cc) ^ (r & 7)) << 4), y0, y1, y2, y3);
      sts128(vs_addr + r * 128 + (((2 * cc + 1) ^ (r & 7)) << 4), y4, y5, y6, y7);
    }
    fence_async();

    }

    u32 pa[4][4];
    auto softmax = [&](auto mask_tag) {
      constexpr bool MASKED = decltype(mask_tag)::value;
      const int t0 = wst + (x - s_pref[cb]) * BN;
      if (MASKED) {
#pragma unroll
        for (int q = 0; q < 8; ++q)
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const int key = t0 + 8 * q + 2 * t + (e & 1);
            const int jj = (e < 2) ? j0 : j1;
            if (key > seq + jj || (WIN && key < seq + jj - (WIN - 1))) sc[4 * q + e] = NEG_INF;
          }
      }
      float x0 = NEG_INF, x1 = NEG_INF;
#pragma unroll
      for (int q = 0; q < 8; ++q) {
        x0 = fmaxf(x0, fmaxf(sc[4 * q], sc[4 * q + 1]));
        x1 = fmaxf(x1, fmaxf(sc[4 * q + 2], sc[4 * q + 3]));
      }
      x0 = fmaxf(x0, __shfl_xor_sync(0xffffffff, x0, 1));
      x0 = fmaxf(x0, __shfl_xor_sync(0xffffffff, x0, 2));
      x1 = fmaxf(x1, __shfl_xor_sync(0xffffffff, x1, 1));
      x1 = fmaxf(x1, __shfl_xor_sync(0xffffffff, x1, 2));
#if LAZY
      // FA4-style lazy rescale: keep the running max unless a row's max grows by > LAZY_TH (log2 units);
      // p then stays <= 2^LAZY_TH, fine for f16 P. Skip the O rescale when no row in the warp moved.
      const float s0 = x0 * qk_scale, s1 = x1 * qk_scale;
      const bool u0 = s0 > m0 + LAZY_TH, u1 = s1 > m1 + LAZY_TH;
      float a0 = 1.f, a1 = 1.f;
      if (u0) { const float n = fmaxf(m0, s0); a0 = ex2(m0 - n); m0 = n; }
      if (u1) { const float n = fmaxf(m1, s1); a1 = ex2(m1 - n); m1 = n; }
      const float n0 = m0, n1 = m1;
      const bool resc = __any_sync(0xffffffff, u0 || u1);
#else
      const float n0 = fmaxf(m0, x0 * qk_scale), n1 = fmaxf(m1, x1 * qk_scale);
      const float a0 = ex2(m0 - n0), a1 = ex2(m1 - n1);
      m0 = n0; m1 = n1;
      const bool resc = true;
#endif
#if EXP16
      // exp2 on f16x2: one MUFU per two scores, result is already the f16x2 A fragment of P.
      u32 ph[8][2];
#pragma unroll
      for (int q = 0; q < 8; ++q) {
        ph[q][0] = ex2_h2(pack_f16(fmaf(sc[4 * q], qk_scale, -n0), fmaf(sc[4 * q + 1], qk_scale, -n0)));
        ph[q][1] = ex2_h2(pack_f16(fmaf(sc[4 * q + 2], qk_scale, -n1), fmaf(sc[4 * q + 3], qk_scale, -n1)));
      }
      u32 hs0 = hadd2(hadd2(hadd2(ph[0][0], ph[1][0]), hadd2(ph[2][0], ph[3][0])),
                      hadd2(hadd2(ph[4][0], ph[5][0]), hadd2(ph[6][0], ph[7][0])));
      u32 hs1 = hadd2(hadd2(hadd2(ph[0][1], ph[1][1]), hadd2(ph[2][1], ph[3][1])),
                      hadd2(hadd2(ph[4][1], ph[5][1]), hadd2(ph[6][1], ph[7][1])));
      float2 f0 = h2_to_f2(hs0), f1 = h2_to_f2(hs1);
      l0 = l0 * a0 + (f0.x + f0.y);
      l1 = l1 * a1 + (f1.x + f1.y);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        pa[k][0] = ph[2 * k][0];
        pa[k][1] = ph[2 * k][1];
        pa[k][2] = ph[2 * k + 1][0];
        pa[k][3] = ph[2 * k + 1][1];
      }
#else
      float ps0 = 0.f, ps1 = 0.f;
#pragma unroll
      for (int q = 0; q < 8; ++q) {
        if (q < POLY_Q) {
          sc[4 * q] = ex2_poly(fmaf(sc[4 * q], qk_scale, -n0));
          sc[4 * q + 1] = ex2_poly(fmaf(sc[4 * q + 1], qk_scale, -n0));
          sc[4 * q + 2] = ex2_poly(fmaf(sc[4 * q + 2], qk_scale, -n1));
          sc[4 * q + 3] = ex2_poly(fmaf(sc[4 * q + 3], qk_scale, -n1));
        } else {
          sc[4 * q] = ex2(fmaf(sc[4 * q], qk_scale, -n0));
          sc[4 * q + 1] = ex2(fmaf(sc[4 * q + 1], qk_scale, -n0));
          sc[4 * q + 2] = ex2(fmaf(sc[4 * q + 2], qk_scale, -n1));
          sc[4 * q + 3] = ex2(fmaf(sc[4 * q + 3], qk_scale, -n1));
        }
        ps0 += sc[4 * q] + sc[4 * q + 1];
        ps1 += sc[4 * q + 2] + sc[4 * q + 3];
      }
      l0 = l0 * a0 + ps0;
      l1 = l1 * a1 + ps1;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int c0 = 2 * k, c1 = 2 * k + 1;
        pa[k][0] = pack_f16(sc[4 * c0], sc[4 * c0 + 1]);
        pa[k][1] = pack_f16(sc[4 * c0 + 2], sc[4 * c0 + 3]);
        pa[k][2] = pack_f16(sc[4 * c1], sc[4 * c1 + 1]);
        pa[k][3] = pack_f16(sc[4 * c1 + 2], sc[4 * c1 + 3]);
      }
#endif
      if (resc) {
#pragma unroll
        for (int q = 0; q < 8; ++q) {
          o[4 * q] *= a0; o[4 * q + 1] *= a0;
          o[4 * q + 2] *= a1; o[4 * q + 3] *= a1;
        }
      }
    };
    if (active) {
      if (wst + (x - s_pref[cb]) * BN + BN > seq + 1 || (WIN && x == s_pref[cb])) softmax(BoolC<true>());
      else softmax(BoolC<false>());
    } else {
#pragma unroll
      for (int k = 0; k < 4; ++k) pa[k][0] = pa[k][1] = pa[k][2] = pa[k][3] = 0u;
    }

    bar_sync(2 + h);   // V tile complete (all threads' stores + proxy fences)
    wg_fence();
#pragma unroll
    for (int k = 0; k < 4; ++k) wgmma_pv(o, pa[k], desc_v(vs_addr + k * 2048));
    wg_commit();
    const bool seg_end = (x + 1 == xe || x + 1 == s_pref[cb + 1]);
    if (!DEFER_PV || seg_end) {
      wg_wait<0>();
      reg_fence(o);
    }

    if (seg_end) {   // segment end: partial id c + cb
      float la = l0 + __shfl_xor_sync(0xffffffff, l0, 1);
      la += __shfl_xor_sync(0xffffffff, la, 2);
      float lb2 = l1 + __shfl_xor_sync(0xffffffff, l1, 1);
      lb2 += __shfl_xor_sync(0xffffffff, lb2, 2);
      const size_t id = (size_t)c + cb;
      float* wo = WSO + id * PSTRIDE_O + ((size_t)hp * 2 + h) * RL * 64;
      float* wm = WSM + id * PSTRIDE_M + ((size_t)hp * 2 + h) * RL * 2;
      if (r0 < RL) {
#pragma unroll
        for (int q = 0; q < 8; ++q) __stcg((float2*)(wo + r0 * 64 + 8 * q + 2 * t), make_float2(o[4 * q], o[4 * q + 1]));
        if (t == 0) __stcg((float2*)(wm + r0 * 2), make_float2(m0, la));
      }
      if (r1 < RL) {
#pragma unroll
        for (int q = 0; q < 8; ++q) __stcg((float2*)(wo + r1 * 64 + 8 * q + 2 * t), make_float2(o[4 * q + 2], o[4 * q + 3]));
        if (t == 0) __stcg((float2*)(wm + r1 * 2), make_float2(m1, lb2));
      }
      if (INKERNEL) {
        __threadfence();
        __syncthreads();
        if (tid == 0) {
          const int cf = cta_of(s_pref[cb], NB, N), cl = cta_of(s_pref[cb + 1] - 1, NB, N);
          if (atomicAdd(CNT + cb * HP + hp, 1) == cl - cf) s_merge[s_nmerge++] = cb;
        }
      }
    }
  }
  cp_wait<0>();
  STAMPT(2); STAMPT(3);
#if PDLW
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");   // the merge may launch (it waits for us)
#endif
  if (!INKERNEL) return;
  __syncthreads();
  const int nm = s_nmerge;
  if (nm == 0) return;
  __threadfence();
  for (int k = 0; k < nm; ++k) {
    const int bb = s_merge[k];
    const int cf = cta_of(s_pref[bb], NB, N), cl = cta_of(s_pref[bb + 1] - 1, NB, N);
    merge_req(bb, hp, cf + bb, cl - cf + 1, tid, 256, WSO, WSM, QKV, OUT, VSC[0], stride_qkv);
    if (tid == 0) CNT[bb * HP + hp] = 0;
  }
}


// prep_b (CUDA): one CTA per new token, 128 threads, 16 lanes per 64-wide row: q rows -> e4m3 rmsnorm(q) into Q,
// k rows -> e4m3 rmsnorm(k)/ks and v rows -> e4m3 v/vs into the cache row LOC[tok]. Triggers its programmatic
// dependents (attn_full) at entry so their prologue overlaps this kernel; they griddepcontrol.wait before using Q.
extern "C" __global__ void __launch_bounds__(128)
prep_b(const unsigned short* __restrict__ QKV, const long long* __restrict__ LOC, unsigned char* __restrict__ QO,
       unsigned char* __restrict__ KC, unsigned char* __restrict__ VC, const float* __restrict__ KSC,
       const float* __restrict__ VSC, int stride_qkv) {
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
  const int tok = blockIdx.x, tid = threadIdx.x, sub = tid & 15, grp = tid >> 4;
  const float ks = KSC[0], vs = VSC[0];
  const long long row = LOC[tok];
  constexpr int NR = HQ + 2 * HKV;
  constexpr int NI = (NR + 7) / 8;
  uint2 x[NI];
#pragma unroll
  for (int u = 0; u < NI; ++u) {
    const int r = grp + 8 * u;
    x[u] = r < NR ? __ldg((const uint2*)(QKV + (size_t)tok * stride_qkv + r * 64 + 4 * sub)) : make_uint2(0u, 0u);
  }
#pragma unroll
  for (int u = 0; u < NI; ++u) {
    const int r = grp + 8 * u;
    if (r < NR) {                           // uniform per 16-lane group; NR*16 is a multiple of 32
      const float4 f = bf16x4(x[u]);
      const float ss = red16(f.x * f.x + f.y * f.y + f.z * f.z + f.w * f.w);
      float sc;
      if (r < HQ + HKV) sc = rsqrtf(ss * (1.f / 64.f) + 1e-5f) / (r < HQ ? 1.f : ks);
      else sc = 1.f / vs;
      const u32 e = f4_to_e4m3(f.x * sc, f.y * sc, f.z * sc, f.w * sc);
      if (r < HQ) *(u32*)(QO + ((size_t)tok * HQ + r) * 64 + 4 * sub) = e;
      else if (r < HQ + HKV) *(u32*)(KC + (size_t)(row * HKV + (r - HQ)) * 64 + 4 * sub) = e;
      else *(u32*)(VC + (size_t)(row * HKV + (r - HQ - HKV)) * 64 + 4 * sub) = e;
    }
  }
}

// ILP merge (M2): grid (B, HP, RL * M2KS / 8); 256 threads = M2KS groups of 256/M2KS (row, dim quad) items; group g
// merges partials k = g, g + M2KS, ... with an online max (M2U loads in flight per thread), then group 0 combines the
// M2KS (M, l, a) through smem, normalizes and applies rmsnorm * sigmoid(gate) (gate prefetched).
#ifndef M2KS
#define M2KS 1
#endif
#ifndef M2U
#define M2U 8
#endif
extern "C" __global__ void __launch_bounds__(256)
attn_merge2(const float* __restrict__ WSO, const float* __restrict__ WSM, const unsigned short* __restrict__ QKV,
            unsigned short* __restrict__ OUT, const float* __restrict__ VSC, const int* __restrict__ SEQ,
            int stride_qkv, int B, int N) {
  constexpr int GI = 256 / M2KS;          // items per group (multiple of 32)
  __shared__ int s_red[2][8];
  __shared__ float4 s_a[M2KS > 1 ? M2KS - 1 : 1][GI];
  __shared__ float2 s_ml[M2KS > 1 ? M2KS - 1 : 1][GI];
  const int tid = threadIdx.x, b = blockIdx.x, hp = blockIdx.y, z = blockIdx.z;
  const int grp = tid / GI, it = tid % GI;
  const int rr = z * (GI / 16) + (it >> 4), dq = it & 15;
  const int hh = rr / RL, r = rr % RL;
  const int j = r >> 3, head = (2 * hp + hh) * 8 + (r & 7);
  uint2 gb = make_uint2(0u, 0u);
  if (grp == 0) gb = *(const uint2*)(QKV + (size_t)(b * L + j) * stride_qkv + (HQ + 2 * HKV) * 64 + head * 64 + 4 * dq);
  int lt = 0, tot = 0;
  for (int i = tid; i < B; i += 256) {
    const int nb = (past_len(SEQ[i]) + L - win_start(past_len(SEQ[i])) + BN - 1) / BN;
    tot += nb;
    if (i < b) lt += nb;
  }
#pragma unroll
  for (int d = 16; d > 0; d >>= 1) { lt += __shfl_xor_sync(0xffffffffu, lt, d); tot += __shfl_xor_sync(0xffffffffu, tot, d); }
  if ((tid & 31) == 0) { s_red[0][tid >> 5] = lt; s_red[1][tid >> 5] = tot; }
  __syncthreads();
  int pre = 0, NB = 0;
#pragma unroll
  for (int i = 0; i < 8; ++i) { pre += s_red[0][i]; NB += s_red[1][i]; }
  const int nbb = (past_len(SEQ[b]) + L - win_start(past_len(SEQ[b])) + BN - 1) / BN;
  N = min(N, NB);
  const int cf = cta_of(pre, NB, N), cl = cta_of(pre + nbb - 1, NB, N);
  const int id0 = cf + b, cnt = cl - cf + 1;
#if PDLW
  asm volatile("griddepcontrol.wait;\n" ::: "memory");     // partials of attn_full (programmatic dependent)
#endif
  const float* wm = WSM + (size_t)id0 * PSTRIDE_M + ((size_t)hp * 2 + hh) * RL * 2 + r * 2;
  const float* wo = WSO + (size_t)id0 * PSTRIDE_O + ((size_t)hp * 2 + hh) * RL * 64 + r * 64 + 4 * dq;
  float M = -1e30f, Ls = 0.f;
  float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll M2U
  for (int k = grp; k < cnt; k += M2KS) {
    const float2 ml = __ldcg((const float2*)(wm + k * PSTRIDE_M));
    const float4 v = __ldcg((const float4*)(wo + k * PSTRIDE_O));
    const float nM = fmaxf(M, ml.x);
    const float so = ex2(M - nM), sn = ex2(ml.x - nM);
    a.x = a.x * so + v.x * sn; a.y = a.y * so + v.y * sn; a.z = a.z * so + v.z * sn; a.w = a.w * so + v.w * sn;
    Ls = Ls * so + ml.y * sn;
    M = nM;
  }
  if (M2KS > 1) {
    if (grp > 0) { s_a[grp - 1][it] = a; s_ml[grp - 1][it] = make_float2(M, Ls); }
    __syncthreads();
    if (grp > 0) return;
#pragma unroll
    for (int g = 0; g < M2KS - 1; ++g) {
      const float2 ml = s_ml[g][it];
      const float4 v = s_a[g][it];
      const float nM = fmaxf(M, ml.x);
      const float so = ex2(M - nM), sn = ex2(ml.x - nM);
      a.x = a.x * so + v.x * sn; a.y = a.y * so + v.y * sn; a.z = a.z * so + v.z * sn; a.w = a.w * so + v.w * sn;
      Ls = Ls * so + ml.y * sn;
      M = nM;
    }
  }
  const float inv = VSC[0] / Ls;
  a.x *= inv; a.y *= inv; a.z *= inv; a.w *= inv;
  float ss = a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w;
#pragma unroll
  for (int d = 8; d > 0; d >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, d);
  const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
  const float g0 = __uint_as_float(gb.x << 16), g1 = __uint_as_float(gb.x & 0xffff0000u);
  const float g2 = __uint_as_float(gb.y << 16), g3 = __uint_as_float(gb.y & 0xffff0000u);
  uint2 o;
  o.x = pack_bf16(a.x * rn / (1.f + __expf(-g0)), a.y * rn / (1.f + __expf(-g1)));
  o.y = pack_bf16(a.z * rn / (1.f + __expf(-g2)), a.w * rn / (1.f + __expf(-g3)));
  *(uint2*)(OUT + ((size_t)(b * L + j) * HQ + head) * 64 + 4 * dq) = o;
}

// Separate merge (many partials per request): one CTA per output row (rr, hp, b); 16 partial slots x 16 dim quads.
extern "C" __global__ void __launch_bounds__(256)
attn_merge(const float* __restrict__ WSO, const float* __restrict__ WSM, const unsigned short* __restrict__ QKV,
           unsigned short* __restrict__ OUT, const float* __restrict__ VSC, const int* __restrict__ SEQ,
           int stride_qkv, int B, int N) {
  __shared__ float sM[8];
  __shared__ float4 sA[16][16];
  __shared__ float sL[16][16];
  __shared__ int s_pref[MAXB + 1];
  const int tid = threadIdx.x, q = tid >> 4, dq = tid & 15;
  const int rr = blockIdx.x, hp = blockIdx.y, b = blockIdx.z;
  const int hh = rr / RL, r = rr % RL;
  for (int i = tid; i < B; i += 256) s_pref[i + 1] = (past_len(SEQ[i]) + L - win_start(past_len(SEQ[i])) + BN - 1) / BN;
  __syncthreads();
  if (tid == 0) {
    s_pref[0] = 0;
    for (int i = 0; i < B; ++i) s_pref[i + 1] += s_pref[i];
  }
  __syncthreads();
  const int NB = s_pref[B];
  N = min(N, NB);
  const int cf = cta_of(s_pref[b], NB, N), cl = cta_of(s_pref[b + 1] - 1, NB, N);
  const int id0 = cf + b, cnt = cl - cf + 1;
  const float* wm = WSM + (size_t)id0 * PSTRIDE_M + ((size_t)hp * 2 + hh) * RL * 2 + r * 2;
  const float* wo = WSO + (size_t)id0 * PSTRIDE_O + ((size_t)hp * 2 + hh) * RL * 64 + r * 64 + 4 * dq;
  float M = -1e30f;
  for (int k = tid; k < cnt; k += 256) M = fmaxf(M, __ldcg(wm + k * PSTRIDE_M));
#pragma unroll
  for (int d = 16; d > 0; d >>= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffff, M, d));
  if ((tid & 31) == 0) sM[tid >> 5] = M;
  __syncthreads();
  M = sM[0];
#pragma unroll
  for (int i = 1; i < 8; ++i) M = fmaxf(M, sM[i]);
  float Ls = 0.f;
  float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll 4
  for (int k = q; k < cnt; k += 16) {
    const float2 ml = __ldcg((const float2*)(wm + k * PSTRIDE_M));
    const float4 v = __ldcg((const float4*)(wo + k * PSTRIDE_O));
    const float wgt = ex2(ml.x - M);
    Ls += wgt * ml.y;
    a.x += wgt * v.x; a.y += wgt * v.y; a.z += wgt * v.z; a.w += wgt * v.w;
  }
  sA[q][dq] = a;
  sL[q][dq] = Ls;
  __syncthreads();
  if (tid < 16) {
    float4 t4 = sA[0][tid];
    float lt = sL[0][tid];
#pragma unroll
    for (int i = 1; i < 16; ++i) {
      const float4 u = sA[i][tid];
      t4.x += u.x; t4.y += u.y; t4.z += u.z; t4.w += u.w;
      lt += sL[i][tid];
    }
    finish_row(t4, lt, b, hp, rr, tid, VSC[0], 0x0000ffffu, QKV, OUT, stride_qkv);
  }
}"""

_HEAD_DIM = 64
_GROUP = 8  # query heads per KV head
_TARGET_CTAS = 264  # per KV-head pair: two waves on 132 SMs (tuned on H100)
_MAX_BATCH = 256  # the kernel's shared-memory prefix of per-request block counts
# FA3 is as fast below 4 requests (H100, 2 kv heads: 0.90x at 2 requests, 1.20-1.48x at 4).
_MIN_KV_PAIRS = 8
_SUPPORTED_Q_LENS = (1, 8)  # decode and 8-token verify blocks: the shapes it was tuned and tested on
_EPS = 1e-5  # the merge's RMS-norm epsilon is compiled in
_LOG2E = 1.4426950408889634

_LIBS: Dict[str, ctypes.CDLL] = {}
_KERNELS: Dict[tuple, "_Kernel"] = {}
_WORKSPACE: Dict[int, Tuple[torch.Tensor, ...]] = {}
_DISABLED: Dict[int, bool] = {}


def _load_nvrtc() -> ctypes.CDLL:
    major = torch.version.cuda.split(".")[0]
    names = [f"libnvrtc.so.{major}", "libnvrtc.so"]
    # PyTorch's pip wheels ship NVRTC under site-packages/nvidia/.../lib, off the loader path.
    for root in {os.path.dirname(os.path.dirname(torch.__file__))}:
        for pattern in ("nvidia/cu*/lib/libnvrtc.so*", "nvidia/cuda_nvrtc/lib/libnvrtc.so*"):
            names += sorted(glob.glob(os.path.join(root, pattern)))
    for name in names:
        try:
            return ctypes.CDLL(name)
        except OSError:
            continue
    raise OSError("libnvrtc not found")


def _libs() -> Tuple[ctypes.CDLL, ctypes.CDLL]:
    if not _LIBS:
        nvrtc = _load_nvrtc()
        major, minor = ctypes.c_int(), ctypes.c_int()
        nvrtc.nvrtcVersion(ctypes.byref(major), ctypes.byref(minor))
        logger.info("Muse Spark wgmma full attention: NVRTC %d.%d", major.value, minor.value)
        cuda = ctypes.CDLL("libcuda.so.1")
        cuda.cuLaunchKernel.argtypes = (
            [ctypes.c_void_p] + [ctypes.c_uint] * 7 + [ctypes.c_void_p] * 3
        )
        _LIBS["nvrtc"], _LIBS["cuda"] = nvrtc, cuda
    return _LIBS["nvrtc"], _LIBS["cuda"]


def _check(result: int, what: str) -> None:
    if result != 0:
        raise RuntimeError(f"{what} failed with error {result}")


class _LaunchAttribute(ctypes.Structure):
    _fields_ = [("id", ctypes.c_int), ("pad", ctypes.c_int), ("value", ctypes.c_int * 16)]


class _LaunchConfig(ctypes.Structure):
    _fields_ = [
        ("gridDimX", ctypes.c_uint),
        ("gridDimY", ctypes.c_uint),
        ("gridDimZ", ctypes.c_uint),
        ("blockDimX", ctypes.c_uint),
        ("blockDimY", ctypes.c_uint),
        ("blockDimZ", ctypes.c_uint),
        ("sharedMemBytes", ctypes.c_uint),
        ("hStream", ctypes.c_void_p),
        ("attrs", ctypes.POINTER(_LaunchAttribute)),
        ("numAttrs", ctypes.c_uint),
    ]


# CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION: the merge may start while attn_full
# finishes; it executes griddepcontrol.wait before reading the partials.
_PROGRAMMATIC_SERIALIZATION = 6
_SMEM_ATTRIBUTE = 8  # CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES


class _Kernel:
    def __init__(self, defines: Dict[str, int], name: str, smem: int = 0):
        nvrtc, cuda = _libs()
        src = "".join(f"#define {k} {v}\n" for k, v in defines.items())
        src += '#define ACC_LIST "' + ",".join(f"%{i}" for i in range(32)) + '"\n'
        src += "#define ACC_OUT " + ", ".join(f'"+f"(d[{i}])' for i in range(32)) + "\n"
        src += _SOURCE
        prog = ctypes.c_void_p()
        _check(
            nvrtc.nvrtcCreateProgram(
                ctypes.byref(prog), src.encode(), f"{name}.cu".encode(), 0, None, None
            ),
            "nvrtcCreateProgram",
        )
        major, minor = torch.cuda.get_device_capability()
        opts = [
            f"--gpu-architecture=sm_{major}{minor}a".encode(),
            b"-std=c++17",
            b"--use_fast_math",
            b"-default-device",
        ]
        arr = (ctypes.c_char_p * len(opts))(*opts)
        compiled = nvrtc.nvrtcCompileProgram(prog, len(opts), arr) == 0
        size = ctypes.c_size_t()
        nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(size))
        log_buf = ctypes.create_string_buffer(size.value)
        nvrtc.nvrtcGetProgramLog(prog, log_buf)
        log = log_buf.value.decode(errors="replace")
        if not compiled:
            nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
            raise RuntimeError(f"NVRTC compile of {name} failed:\n{log}")
        # ptxas reports wgmma it had to serialize (C7510-C7515) only in the log of a successful build.
        if "C75" in log:
            logger.warning("NVRTC build of %s serialized wgmma (slower kernel):\n%s", name, log)
        size = ctypes.c_size_t()
        _check(nvrtc.nvrtcGetCUBINSize(prog, ctypes.byref(size)), "nvrtcGetCUBINSize")
        self._cubin = ctypes.create_string_buffer(size.value)
        _check(nvrtc.nvrtcGetCUBIN(prog, self._cubin), "nvrtcGetCUBIN")
        nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
        self._module = ctypes.c_void_p()
        _check(
            cuda.cuModuleLoadData(ctypes.byref(self._module), self._cubin),
            "cuModuleLoadData",
        )
        self._func = ctypes.c_void_p()
        _check(
            cuda.cuModuleGetFunction(
                ctypes.byref(self._func), self._module, name.encode()
            ),
            "cuModuleGetFunction",
        )
        self.smem = smem
        if smem:
            _check(
                cuda.cuFuncSetAttribute(self._func, _SMEM_ATTRIBUTE, int(smem)),
                "cuFuncSetAttribute",
            )

    @staticmethod
    def _args(args):
        held = []
        for a in args:
            if isinstance(a, torch.Tensor):
                held.append(ctypes.c_void_p(a.data_ptr()))
            elif isinstance(a, float):
                held.append(ctypes.c_float(a))
            else:
                held.append(ctypes.c_int(a))
        return held, (ctypes.c_void_p * len(held))(*[ctypes.addressof(h) for h in held])

    def launch(self, grid, args, dependent: bool = False) -> None:
        held, ptrs = self._args(args)
        stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
        cuda = _libs()[1]
        if not dependent:
            _check(
                cuda.cuLaunchKernel(
                    self._func, *grid, 256, 1, 1, self.smem, stream, ptrs, None
                ),
                "cuLaunchKernel",
            )
            return
        attr = _LaunchAttribute()
        attr.id = _PROGRAMMATIC_SERIALIZATION
        attr.value[0] = 1
        config = _LaunchConfig(
            *grid, 256, 1, 1, self.smem, stream, ctypes.pointer(attr), 1
        )
        _check(
            cuda.cuLaunchKernelEx(ctypes.byref(config), self._func, ptrs, None),
            "cuLaunchKernelEx",
        )


def _stages(batch: int) -> int:
    return 3 if batch <= 32 else 4  # tuned on H100 for 16 and 32 requests


def _merge_groups(q_len: int) -> int:
    return 4 if q_len == 1 else 1


def _kernels(q_len: int, num_kv_heads: int, stages: int) -> Tuple[_Kernel, _Kernel]:
    key = (torch.cuda.current_device(), q_len, num_kv_heads, stages)
    if key not in _KERNELS:
        base = dict(L=q_len, PAGE=1, HKV=num_kv_heads, NST=stages, INKERNEL=0, WIN=0)
        smem = 1024 + 2 * 8192 + stages * 16384
        full = _Kernel(base, "attn_full", smem)
        merge = _Kernel(
            dict(base, M2KS=_merge_groups(q_len), PDLW=1), "attn_merge2"
        )
        _KERNELS[key] = (full, merge)
    return _KERNELS[key]


def _workspace(device: torch.device, num_kv_heads: int) -> Tuple[torch.Tensor, ...]:
    """Sized for the largest supported launch, so it is never reallocated under a graph."""
    idx = device.index if device.index is not None else torch.cuda.current_device()
    held = _WORKSPACE.get(idx)
    if held is None or held[0].numel() < _workspace_floats(num_kv_heads):
        rows = max(_SUPPORTED_Q_LENS) * _GROUP
        parts = _TARGET_CTAS + _MAX_BATCH
        held = (
            torch.empty(parts * num_kv_heads * rows * _HEAD_DIM, dtype=torch.float32, device=device),
            torch.empty(parts * num_kv_heads * rows * 2, dtype=torch.float32, device=device),
            torch.zeros(max(_MAX_BATCH * num_kv_heads, 4096), dtype=torch.int32, device=device),
            torch.ones(1, dtype=torch.float32, device=device),  # unit K/V scales
        )
        _WORKSPACE[idx] = held
    return held


def _workspace_floats(num_kv_heads: int) -> int:
    return (_TARGET_CTAS + _MAX_BATCH) * num_kv_heads * max(_SUPPORTED_Q_LENS) * _GROUP * _HEAD_DIM


def supported(
    batch: int, q_len: int, num_q_heads: int, num_kv_heads: int, head_dim: int, eps: float
) -> bool:
    """Shapes where this kernel runs and beats FA3: 8 query heads per KV head, an even number
    of KV heads, head dim 64, page size 1 (checked by the caller), 8 to 256 (request, KV head)
    pairs, Hopper."""
    if (
        head_dim != _HEAD_DIM
        or num_q_heads != _GROUP * num_kv_heads
        or num_kv_heads % 2
        or q_len not in _SUPPORTED_Q_LENS
        or not 1 <= batch <= _MAX_BATCH
        or batch * num_kv_heads < _MIN_KV_PAIRS
        or eps != _EPS
    ):
        return False
    idx = torch.cuda.current_device()
    if _DISABLED.get(idx):
        return False
    return torch.cuda.get_device_capability(idx)[0] == 9


def prepare(q_len: int, num_kv_heads: int, batch: int, device: torch.device) -> bool:
    """Compile (once) and allocate outside of graph capture; False disables the path."""
    idx = device.index if device.index is not None else torch.cuda.current_device()
    try:
        _kernels(q_len, num_kv_heads, _stages(batch))
        _workspace(device, num_kv_heads)
        return True
    except Exception as e:  # noqa: BLE001 -- any load/compile failure keeps FA3
        logger.warning("Muse Spark wgmma full attention disabled: %s", e)
        _DISABLED[idx] = True
        return False


def muse_spark_full_attention(
    q: torch.Tensor,
    qkv: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    page_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    *,
    q_len: int,
    num_kv_heads: int,
    softmax_scale: float,
) -> Optional[torch.Tensor]:
    """``rmsnorm(attention(q, cache)) * sigmoid(gate)`` for a full-attention layer, BF16
    ``[tokens, num_q_heads * 64]``; None when the kernels are unavailable (caller uses FA3).

    q: E4M3 ``[tokens, num_q_heads, 64]`` contiguous (normalized, unscaled). qkv: the BF16
    projection output (the gate is read from it). k_cache, v_cache: E4M3
    ``[slots, num_kv_heads * 64]``, the step's rows already written. page_table: int32
    ``[batch, *]``. cache_seqlens: int32 ``[batch]``, the step's tokens included.
    """
    tokens = q.shape[0]
    batch = tokens // q_len
    device = q.device
    idx = device.index if device.index is not None else torch.cuda.current_device()
    stages = _stages(batch)
    key = (idx, q_len, num_kv_heads, stages)
    if key not in _KERNELS or idx not in _WORKSPACE:
        # Never compile or allocate inside a graph capture.
        if torch.cuda.is_current_stream_capturing():
            return None
        if not prepare(q_len, num_kv_heads, batch, device):
            return None
    assert q.dtype == torch.float8_e4m3fn and q.is_contiguous()
    assert k_cache.dtype == v_cache.dtype == torch.float8_e4m3fn
    assert k_cache.is_contiguous() and v_cache.is_contiguous()
    assert page_table.dtype == torch.int32 and page_table.stride(-1) == 1
    assert cache_seqlens.dtype == torch.int32 and cache_seqlens.is_contiguous()
    assert qkv.dtype == torch.bfloat16 and qkv.stride(-1) == 1
    full, merge = _kernels(q_len, num_kv_heads, stages)
    ws_o, ws_m, tickets, unit = _workspace(device, num_kv_heads)
    pairs = num_kv_heads // 2
    ctas = max(1, _TARGET_CTAS // pairs)
    out = torch.empty((tokens, num_kv_heads * _GROUP * _HEAD_DIM), dtype=torch.bfloat16, device=device)
    full.launch(
        (ctas, pairs, 1),
        [q, k_cache, v_cache, page_table, cache_seqlens, qkv, out, ws_o, ws_m, tickets,
         unit, unit, page_table.stride(0), qkv.stride(0), batch, ctas,
         float(softmax_scale * _LOG2E)],
    )
    groups = _merge_groups(q_len)
    merge.launch(
        (batch, pairs, q_len * groups),
        [ws_o, ws_m, qkv, out, unit, cache_seqlens, qkv.stride(0), batch, ctas],
        dependent=True,
    )
    return out
