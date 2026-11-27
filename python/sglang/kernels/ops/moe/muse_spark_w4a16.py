"""NVFP4-weight, BF16-activation routed experts for Muse Spark on Hopper (SM90).

Replaces the Marlin W4A16 path of ``MuseSpark1xFp4Experts`` for the layer shape
it is built for: hidden and intermediate size 4096, top-8 routing and 32 local
experts (EP8 of 256). One call computes, for every local route (token t, slot s
to expert e, weight g):

    h = x[t] @ W13[e]^T;  y = (silu(h_gate) * h_up) @ W2[e]^T
    out[t] += g * rms_norm(y)            (with the post-expert norm weight)

Two kernels per call:
  moe_wg     one persistent kernel for both GEMMs. Every CTA derives the routing
             (local routes grouped by expert into items of <= MAXN tokens) from
             topk_ids, gathers its share of the token rows, then takes units
             (gate/up or down, item, 128-row weight tile) from an atomic queue.
             A producer warpgroup streams the unit's weights (1-D TMA, L2
             evict-first) and activations into a shared-memory ring; each of
             the two consumer warpgroups turns its 64 rows x 64 k of FP4 into
             BF16 registers once per stage and issues wgmma m64nNk16 over all
             the item's tokens (N = token bucket). A down unit starts once its
             item's gate/up tiles are written (per-item counters).
  moe_final  per token: the norm and the weighted sum over its local slots;
             re-zeroes the queue counters for the next call.

Weights are repacked once at load (same number of bytes as the checkpoint):
each FP4 code is placed so that a shift and a mask give a BF16 with the code's
value times 2^-126, and one bf16x2 multiply applies the FP8 block scale (the
2^7 is folded into the FP32 global scale). Batches larger than the routing
tables of one call run as several calls of at most ``max_chunk_tokens()``
tokens. No host synchronization anywhere, so every size is CUDA-graph safe.

The kernels are raw CUDA compiled in-process with NVRTC and launched with
cuLaunchKernel on the current stream. The module only needs torch.
"""

from __future__ import annotations

import ctypes
import logging
import os
from typing import Optional

import torch

logger = logging.getLogger(__name__)

H = 4096
I = 4096
TOPK = 8
NLOC = 32
WP = 4  # warps per packed 64-row weight tile (16 rows per warp)
C = 2  # consumer warpgroups per CTA = packed tiles per stage
KSS = 4  # k-steps (16 K each) per stage
NSTG = H // (16 * KSS)  # stages per K sweep (K = 4096 for both GEMMs)
MAXI = 256  # items (expert, <= MAXN tokens) one call can hold
CTAS_PER_SM = 2

COMMON = r"""
typedef unsigned int u32;
typedef unsigned short u16;

__device__ __forceinline__ u32 smem_u32(const void* p) { return (u32)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(u32 a, u32 c) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(a), "r"(c)); }
__device__ __forceinline__ void mbar_expect_tx(u32 a, u32 b) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(a), "r"(b) : "memory"); }
__device__ __forceinline__ void mbar_arrive(u32 a) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(a) : "memory"); }
__device__ __forceinline__ void mbar_wait(u32 a, u32 parity) {
  asm volatile("{\n .reg .pred p;\n WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra WAIT_%=;\n}\n" :: "r"(a), "r"(parity) : "memory");
}
__device__ __forceinline__ void bulk_g2s(u32 dst, const void* src, u32 bytes, u32 mbar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(mbar) : "memory");
}
__device__ __forceinline__ u32 prmt(u32 a, u32 b, u32 s) { u32 d; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s)); return d; }
// The repacked FP4 code's 3 magnitude bits and sign land, after a shift and a mask, at bf16 bits
// 6-8 and 15 (and +16): two bf16 equal to e2m1 * 2^-126 (subnormal for the 0.5 code).
#define FP4M 0x81C081C0u
__device__ __forceinline__ void unp4(u32 q, u32& a0, u32& a1, u32& a2, u32& a3) {
  a0 = q & FP4M;
  a1 = (q << 3) & FP4M;
  a2 = (q << 6) & FP4M;
  a3 = ((q >> 4) & 0x00C000C0u) | ((q >> 5) & 0x01000100u) | ((q << 1) & 0x80008000u);
}
__device__ __forceinline__ float bf2f(u16 v) { return __uint_as_float(((u32)v) << 16); }
__device__ __forceinline__ u16 f2bf(float f) {  // round to nearest even
  u32 u = __float_as_uint(f); u += 0x7FFFu + ((u >> 16) & 1u); return (u16)(u >> 16);
}
"""

# WF: weight-first post-expert norm, rms_norm(w * y); otherwise rms_norm(y) * w.
FINAL_SRC = COMMON + r"""
extern "C" __global__ void moe_final(const u16* __restrict__ yw, const float* __restrict__ ss,
    const int* __restrict__ pos_of, const float* __restrict__ tw, const u16* __restrict__ normw,
    u16* __restrict__ out, int* __restrict__ ctr, int nctr) {
  const int t = blockIdx.x, c = threadIdx.x * 8;
  if (t == 0) for (int i = threadIdx.x; i < nctr; i += blockDim.x) ctr[i] = 0;  // for the next call
  float acc[8];
  #pragma unroll
  for (int j = 0; j < 8; ++j) acc[j] = 0.f;
  #pragma unroll
  for (int s = 0; s < 8; ++s) {
    const int p = pos_of[t * 8 + s];
    if (p >= 0) {
      const float r = rsqrtf(ss[p] * (1.0f / 4096.0f) + EPS) * tw[t * 8 + s];
      const uint4 v = *(const uint4*)(yw + (size_t)p * 4096 + c);
      const u32 w4[4] = {v.x, v.y, v.z, v.w};
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        acc[2 * j] += r * __uint_as_float(w4[j] << 16);
        acc[2 * j + 1] += r * __uint_as_float(w4[j] & 0xFFFF0000u);
      }
    }
  }
#if !WF
  #pragma unroll
  for (int j = 0; j < 8; ++j) acc[j] *= bf2f(normw[c + j]);
#endif
  uint4 o;
  o.x = f2bf(acc[0]) | ((u32)f2bf(acc[1]) << 16);
  o.y = f2bf(acc[2]) | ((u32)f2bf(acc[3]) << 16);
  o.z = f2bf(acc[4]) | ((u32)f2bf(acc[5]) << 16);
  o.w = f2bf(acc[6]) | ((u32)f2bf(acc[7]) << 16);
  *(uint4*)(out + (size_t)t * 4096 + c) = o;
}
"""

WG_BODY = r"""
#define WB (4 * KSS * 128)                 // one packed tile's FP4 words per stage
#define SB (4 * 16 * KSS)                  // one packed tile's FP8 block scales per stage
#define CH (C * (WB + SB))                 // weight bytes per stage
#define ACT_BYTES (MAXN * 128)             // activation tile: <= MAXN tokens x 64 K, 128B-swizzled
#define STG ((ACT_BYTES + CH + 1023) & ~1023)
#define TPE1 (128 / C)                     // gate/up units per item (8192 rows / 64 / C)
#define TPE2 (64 / C)                      // down units per item
#define GIDX (MAXI + 1)                    // ctr[0] queue, ctr[1 + item] gate/up tiles done, ctr[GIDX] gathers done
#define REG_P 40
#define REG_C 96
#define STR2(x) #x
#define STR(x) STR2(x)

/*WGMMA_FNS*/

#define BDESC_HI ((1ull << 16) | (64ull << 32) | (1ull << 62))
__device__ __forceinline__ unsigned long long bdesc(u32 addr) {  // 128B swizzle, K-major
  return (unsigned long long)(addr >> 4) | BDESC_HI;
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_wait0() { asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory"); }
__device__ __forceinline__ void fence_r(u32& r) { asm volatile("" : "+r"(r) :: "memory"); }
__device__ __forceinline__ void fence_f(float& r) { asm volatile("" : "+f"(r) :: "memory"); }
__device__ __forceinline__ void bulk_g2s_ef(u32 dst, const void* src, u32 bytes, u32 mbar, unsigned long long pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(mbar), "l"(pol) : "memory");
}
__device__ __forceinline__ unsigned long long evict_first_policy() {
  unsigned long long p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p;
}
__device__ __forceinline__ int ld_acq(const int* p) {
  int v; asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v;
}
__device__ __forceinline__ void nbar(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }

// unit u -> (mode, item, tile): all gate/up units (mode 1) first, then all down units (mode 2)
__device__ __forceinline__ void decode_unit(int u, int nI, int& mode, int& item, int& tile) {
  const int total1 = nI * TPE1;
  mode = u < total1 ? 1 : 2;
  const int uu = mode == 1 ? u : u - total1;
  const int tpe = mode == 1 ? TPE1 : TPE2;
  item = uu / tpe; tile = uu % tpe;
}

struct UnitArgs {
  const unsigned char* sgen;
  u32 sbase, bars;
  int* st; int* ph;
  int j, w, lane, mode, e, ps, n, tile, item;
  const float* gsc; u16* out; const u16* normw; float* ss; int* ctr;
};

// x * (low or high bf16 of s, broadcast)
__device__ __forceinline__ u32 bmul2_lo(u32 x, u32 s) {
  u32 d; asm("{.reg .b16 l, h; .reg .b32 t; mov.b32 {l, h}, %2; mov.b32 t, {l, l}; mul.rn.bf16x2 %0, %1, t;}" : "=r"(d) : "r"(x), "r"(s)); return d;
}
__device__ __forceinline__ u32 bmul2_hi(u32 x, u32 s) {
  u32 d; asm("{.reg .b16 l, h; .reg .b32 t; mov.b32 {l, h}, %2; mov.b32 t, {h, h}; mul.rn.bf16x2 %0, %1, t;}" : "=r"(d) : "r"(x), "r"(s)); return d;
}
// 16 rows x 64 k of FP4 (one uint4 per lane) -> 4 k-steps of the wgmma register-A fragment.
// sg / sg8: the FP8 block scales of rows g and g + 8; scale bits << 4 + 0x7780 = bf16 scale * 2^119.
__device__ __forceinline__ void dq4(uint4 q, u32 sg, u32 sg8, u32* a) {
  const u32 qq[4] = {q.x, q.y, q.z, q.w};
  const u32 A01 = prmt(sg, 0, 0x4140u) * 16u + 0x77807780u, A23 = prmt(sg, 0, 0x4342u) * 16u + 0x77807780u;
  const u32 B01 = prmt(sg8, 0, 0x4140u) * 16u + 0x77807780u, B23 = prmt(sg8, 0, 0x4342u) * 16u + 0x77807780u;
  #pragma unroll
  for (int kk = 0; kk < 4; ++kk) {
    u32 a0, a1, a2, a3;
    unp4(qq[kk], a0, a1, a2, a3);
    const u32 sca = kk < 2 ? A01 : A23, scb = kk < 2 ? B01 : B23;
    if (kk & 1) {
      a[4 * kk + 0] = bmul2_hi(a0, sca); a[4 * kk + 1] = bmul2_hi(a1, scb);
      a[4 * kk + 2] = bmul2_hi(a2, sca); a[4 * kk + 3] = bmul2_hi(a3, scb);
    } else {
      a[4 * kk + 0] = bmul2_lo(a0, sca); a[4 * kk + 1] = bmul2_lo(a1, scb);
      a[4 * kk + 2] = bmul2_lo(a2, sca); a[4 * kk + 3] = bmul2_lo(a3, scb);
    }
  }
}

template <int N> __device__ __forceinline__ void wg_mma(float* d, const u32* a, unsigned long long desc);
/*MMA_SPECS*/

// One unit on one consumer warpgroup: its 64 weight rows x all K, against the item's n <= N tokens.
template <int N>
__device__ __forceinline__ void wg_unit(const UnitArgs& U) {
  float acc[N / 2];
  #pragma unroll
  for (int i = 0; i < N / 2; ++i) acc[i] = 0.f;
  const int g = U.lane >> 2, t = U.lane & 3;
  const u32 a_off = ACT_BYTES + U.j * WB + U.w * 512 + U.lane * 16;
  const u32 s_off = ACT_BYTES + C * WB + U.j * SB + U.w * 64;
  int st = *U.st, ph = *U.ph, prev = -1;
  u32 a[16];
  #pragma unroll 1
  for (int k = 0; k < NSTG; k += 2) {
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
      mbar_wait(U.bars + 8 * st, ph);
      const int cur = st;
      if (++st == NST) { st = 0; ph ^= 1; }
      const unsigned char* sp = U.sgen + cur * STG;
      const uint4 q = *(const uint4*)(sp + a_off);
      const u32 sg = *(const u32*)(sp + s_off + g * 4), sg8 = *(const u32*)(sp + s_off + (g + 8) * 4);
      dq4(q, sg, sg8, a);
      wg_fence();
      const unsigned long long d0 = bdesc(U.sbase + cur * STG);
      #pragma unroll
      for (int kk = 0; kk < 4; ++kk) wg_mma<N>(acc, a + 4 * kk, d0 + 2 * kk);
      wg_commit();
      wg_wait0();
      #pragma unroll
      for (int i = 0; i < 16; ++i) fence_r(a[i]);
      if (prev >= 0 && U.lane == 0) mbar_arrive(U.bars + 8 * (NST + prev));  // release the previous stage
      prev = cur;
    }
  }
  #pragma unroll
  for (int i = 0; i < N / 2; ++i) fence_f(acc[i]);
  if (U.lane == 0) mbar_arrive(U.bars + 8 * (NST + prev));
  *U.st = st; *U.ph = ph;

  const int wt = (U.tile * C + U.j) * 4 + U.w;  // warp tile: 16 packed rows
  const int ps = U.ps, n = U.n;
  if (U.mode == 1) {  // rows g: gate column 8 * wt + g; rows g + 8: the matching up column
    const float gsg = U.gsc[2 * U.e], gsu = U.gsc[2 * U.e + 1];
    const int col = 8 * wt + g;
    #pragma unroll
    for (int jb = 0; jb < N / 8; ++jb) {
      #pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int tok = 8 * jb + 2 * t + h;
        if (tok < n) {
          const float gt = acc[4 * jb + h] * gsg, up = acc[4 * jb + 2 + h] * gsu;
          // the down GEMM's B layout, per item: [k = col / 64][row tok][128 B, 16 B chunk c at (c ^ (tok & 7))]
          *(u16*)((unsigned char*)U.out + (size_t)ps * 8192 + (size_t)(col >> 6) * n * 128 + tok * 128 +
                  ((((col >> 3) & 7) ^ (tok & 7)) << 4) + (col & 7) * 2) = f2bf(gt / (1.f + __expf(-gt)) * up);
        }
      }
    }
    asm volatile("fence.proxy.async.global;" ::: "memory");
    nbar(2 + U.j, 128);
    if (U.w == 0 && U.lane == 0) { __threadfence(); atomicAdd(&U.ctr[1 + U.item], 1); }
  } else {  // rows g and g + 8 of the output; y (x the norm weight if weight-first) and its sum of squares
    const float gs = U.gsc[U.e];
    const int r0 = 16 * wt + g;
#if WF
    const float w0 = bf2f(U.normw[r0]), w1 = bf2f(U.normw[r0 + 8]);
#else
    const float w0 = 1.f, w1 = 1.f;
#endif
    #pragma unroll
    for (int jb = 0; jb < N / 8; ++jb) {
      #pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int tok = 8 * jb + 2 * t + h;
        const u16 y0 = f2bf(acc[4 * jb + h] * gs * w0), y1 = f2bf(acc[4 * jb + 2 + h] * gs * w1);
        float sq = bf2f(y0) * bf2f(y0) + bf2f(y1) * bf2f(y1);
        sq += __shfl_xor_sync(0xffffffffu, sq, 4);
        sq += __shfl_xor_sync(0xffffffffu, sq, 8);
        sq += __shfl_xor_sync(0xffffffffu, sq, 16);
        if (tok < n) {
          U.out[(size_t)(ps + tok) * 4096 + r0] = y0;
          U.out[(size_t)(ps + tok) * 4096 + r0 + 8] = y1;
          if (g == 0) atomicAdd(&U.ss[ps + tok], sq);
        }
      }
    }
  }
}

extern "C" __global__ void __launch_bounds__(128 * C + 128, CTAS) moe_wg(
    const unsigned char* __restrict__ w1c, const float* __restrict__ g1,
    const unsigned char* __restrict__ w2c, const float* __restrict__ g2,
    const u16* __restrict__ x, u16* __restrict__ xs, u16* __restrict__ inter, u16* __restrict__ yw,
    const int* __restrict__ ids, int P, int lstart, int* __restrict__ pos_of,
    const u16* __restrict__ normw, float* __restrict__ ss, int* __restrict__ ctr) {
  extern __shared__ unsigned char smem_raw[];
  __shared__ __align__(8) unsigned long long bars[2 * NST];   // full[NST], empty[NST]
  __shared__ int hdr[NST][8];        // per unit-first stage: u (or -1), mode, item, tile, e, ps, n
  __shared__ int itm[3 * MAXI];      // items: expert, first sorted position, tokens
  __shared__ int wcnt[(128 * C + 128) / 32][32];
  __shared__ int cnt[32], off[32], ioff[32], csz[32], order[32];
  __shared__ int s_nI, s_nR;
  const u32 raw = smem_u32(smem_raw);
  const u32 sbase = (raw + 1023u) & ~1023u;
  unsigned char* sgen = smem_raw + (sbase - raw);
  const u32 fb0 = smem_u32(&bars[0]);
  const int tid = threadIdx.x, lane_ = tid & 31, wid = tid >> 5, nw = blockDim.x >> 5;
  if (tid == 0) {
    for (int s = 0; s < NST; ++s) { mbar_init(fb0 + 8 * s, 1); mbar_init(fb0 + 8 * (NST + s), 4 * C); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  // ---- routing, computed identically by every CTA (deterministic ranks); scratch = the stage ring's tail
  const int nscr = (8 * P + STG - 1) / STG;
  int* lp = (int*)(sgen + (NST - nscr) * STG);   // [P] rank of route i within its expert, in its warp's chunk
  int* inv = lp + P;                             // [nR] sorted position -> route index
  for (int i = tid; i < nw * 32; i += blockDim.x) (&wcnt[0][0])[i] = 0;
  __syncthreads();
  const int L32 = (((P + nw - 1) / nw) + 31) & ~31;
  {
    const int lo = wid * L32, hi = min(P, lo + L32);
    for (int b = lo; b < hi; b += 32) {
      const int i = b + lane_;
      int e = -1;
      if (i < hi) { e = ids[i] - lstart; if (e < 0 || e >= 32) e = -1; }
      const unsigned m = __match_any_sync(0xffffffffu, e);
      const int leader = __ffs(m) - 1;
      int base = 0;
      if (lane_ == leader && e >= 0) { base = wcnt[wid][e]; wcnt[wid][e] = base + __popc(m); }
      base = __shfl_sync(0xffffffffu, base, leader);
      if (i < hi) lp[i] = base + __popc(m & ((1u << lane_) - 1u));
      __syncwarp();
    }
  }
  __syncthreads();
  if (tid < 32) {
    int sum = 0;
    for (int w = 0; w < nw; ++w) { const int c = wcnt[w][tid]; wcnt[w][tid] = sum; sum += c; }
    cnt[tid] = sum;
  }
  __syncthreads();
  if (tid < 32) {  // heaviest expert first; balanced chunks of <= MAXN tokens
    const int c = cnt[tid];
    int r = 0;
    for (int f = 0; f < 32; ++f) { const int d = cnt[f]; r += (d > c) || (d == c && f < tid); }
    order[r] = tid;
    const int nc = (c + MAXN - 1) / MAXN;
    csz[tid] = nc > 0 ? (c + nc - 1) / nc : 1;
  }
  __syncthreads();
  if (tid == 0) {
    int sum = 0;
    for (int e = 0; e < 32; ++e) { off[e] = sum; sum += cnt[e]; }
    int si = 0;
    for (int r = 0; r < 32; ++r) { const int e = order[r]; ioff[e] = si; si += (cnt[e] + MAXN - 1) / MAXN; }
    s_nI = si; s_nR = sum;
  }
  __syncthreads();
  if (tid < 32) {
    const int c = cnt[tid], cs = csz[tid];
    for (int b = 0; b * cs < c; ++b) {
      const int it = ioff[tid] + b;
      itm[3 * it] = tid; itm[3 * it + 1] = off[tid] + b * cs; itm[3 * it + 2] = min(cs, c - b * cs);
    }
  }
  for (int i = tid; i < P; i += blockDim.x) {
    const int e = ids[i] - lstart;
    int p = -1;
    if (e >= 0 && e < 32) { p = off[e] + wcnt[i / L32][e] + lp[i]; inv[p] = i; }
    if (blockIdx.x == 0) { pos_of[i] = p; ss[i] = 0.f; }
  }
  __syncthreads();
  const int nI = s_nI, nR = s_nR;
  const int total = nI * (TPE1 + TPE2);
  int u0 = 0;
  if (tid == 128 * C) u0 = atomicAdd(&ctr[0], 1);
  // ---- gather x rows into the per-item swizzled layout xs (the smem image of each stage's B tile)
  for (int q = blockIdx.x * blockDim.x + tid; q < nR * 512; q += gridDim.x * blockDim.x) {
    const int p = q >> 9, k = (q >> 3) & 63, c = q & 7;
    const int i = inv[p], e = ids[i] - lstart;
    const int item = ioff[e] + (p - off[e]) / csz[e];
    const int ps = itm[3 * item + 1], n = itm[3 * item + 2], r = p - ps;
    const uint4 v = *(const uint4*)(x + (size_t)(i >> 3) * 4096 + k * 64 + c * 8);
    *(uint4*)((unsigned char*)xs + (size_t)ps * 8192 + (size_t)k * n * 128 + r * 128 + ((c ^ (r & 7)) << 4)) = v;
  }
  asm volatile("fence.proxy.async.global;" ::: "memory");
  __threadfence();
  __syncthreads();
  if (tid == 0) atomicAdd(&ctr[GIDX], 1);
  const int wg = threadIdx.x >> 7;

  if (wg == C) {  // producer warpgroup: one lane issues everything (2 bulk copies per stage)
    asm volatile("setmaxnreg.dec.sync.aligned.u32 " STR(REG_P) ";");
    if (threadIdx.x != 128 * C) return;
    int st = 0, ph = 0, it = 0, gready = 0;
    int u = u0;
    const unsigned long long pol = evict_first_policy();  // weights stream once; activations stay in L2
    int mode = 0, item = 0, tile = 0, e = 0, ps = 0, n = 0;
    if (u < total) {
      decode_unit(u, nI, mode, item, tile);
      e = itm[3 * item]; ps = itm[3 * item + 1]; n = itm[3 * item + 2];
    }
    for (;;) {
      if (u >= total) {
        if (it >= NST) mbar_wait(fb0 + 8 * (NST + st), ph ^ 1);
        hdr[st][0] = -1;
        mbar_arrive(fb0 + 8 * st);
        break;
      }
      if (mode == 1 && !gready) {  // every CTA's gather must be done (all CTAs are resident)
        while (ld_acq(&ctr[GIDX]) < (int)gridDim.x) __nanosleep(32);
        gready = 1;
        asm volatile("fence.proxy.async.global;" ::: "memory");
      }
      const unsigned char* asrc = (const unsigned char*)(mode == 1 ? xs : inter) + (size_t)ps * 8192;
      const int TPE = mode == 1 ? TPE1 : TPE2;
      const unsigned char* wb0 = (mode == 1 ? w1c : w2c) + (size_t)(e * TPE + tile) * NSTG * CH;
      const u32 abytes = n * 128;
      int npre = 0;
      if (mode == 2) {
        if (ld_acq(&ctr[1 + item]) < TPE1 * C) {
          // the down weights do not depend on gate/up: stream a ring's worth while the item finishes
          const int st0 = st, ph0 = ph, it0 = it;
          npre = NST;
          for (int k = 0; k < npre; ++k) {
            if (it >= NST) mbar_wait(fb0 + 8 * (NST + st), ph ^ 1);
            if (k == 0) {
              hdr[st][0] = u; hdr[st][1] = mode; hdr[st][2] = item; hdr[st][3] = tile;
              hdr[st][4] = e; hdr[st][5] = ps; hdr[st][6] = n;
            }
            const u32 fb = fb0 + 8 * st;
            mbar_expect_tx(fb, CH + abytes);
            bulk_g2s_ef(sbase + st * STG + ACT_BYTES, wb0 + (size_t)k * CH, CH, fb, pol);
            ++it;
            if (++st == NST) { st = 0; ph ^= 1; }
          }
          st = st0; ph = ph0; it = it0;
          while (ld_acq(&ctr[1 + item]) < TPE1 * C) __nanosleep(32);
        }
        asm volatile("fence.proxy.async.global;" ::: "memory");
      }
      int nxt = total, mode2 = 0, item2 = 0, tile2 = 0, e2 = 0, ps2 = 0, n2 = 0;
      for (int k = 0; k < NSTG; ++k) {
        if (k == 0) nxt = atomicAdd(&ctr[0], 1);   // next unit, fetched early
        if (k == 24 && nxt < total) {
          decode_unit(nxt, nI, mode2, item2, tile2);
          e2 = itm[3 * item2]; ps2 = itm[3 * item2 + 1]; n2 = itm[3 * item2 + 2];
        }
        const u32 sp = sbase + st * STG;
        const u32 fb = fb0 + 8 * st;
        if (k >= npre) {
          if (it >= NST) mbar_wait(fb0 + 8 * (NST + st), ph ^ 1);
          if (k == 0) {
            hdr[st][0] = u; hdr[st][1] = mode; hdr[st][2] = item; hdr[st][3] = tile;
            hdr[st][4] = e; hdr[st][5] = ps; hdr[st][6] = n;
          }
          mbar_expect_tx(fb, CH + abytes);
          bulk_g2s_ef(sp + ACT_BYTES, wb0 + (size_t)k * CH, CH, fb, pol);
        }
        bulk_g2s(sp, asrc + (size_t)k * abytes, abytes, fb);
        ++it;
        if (++st == NST) { st = 0; ph ^= 1; }
      }
      u = nxt; mode = mode2; item = item2; tile = tile2; e = e2; ps = ps2; n = n2;
    }
    return;
  }

  // consumer warpgroups
  asm volatile("setmaxnreg.inc.sync.aligned.u32 " STR(REG_C) ";");
  int st = 0, ph = 0;
  UnitArgs U;
  U.sgen = sgen; U.sbase = sbase; U.bars = fb0; U.st = &st; U.ph = &ph;
  U.j = wg; U.w = (threadIdx.x >> 5) & 3; U.lane = threadIdx.x & 31;
  U.normw = normw; U.ss = ss; U.ctr = ctr;
  for (;;) {
    mbar_wait(fb0 + 8 * st, ph);
    if (hdr[st][0] < 0) break;
    const int mode = hdr[st][1];
    U.mode = mode; U.item = hdr[st][2]; U.tile = hdr[st][3]; U.e = hdr[st][4]; U.ps = hdr[st][5];
    const int n = hdr[st][6];
    U.n = n;
    U.gsc = mode == 1 ? g1 : g2;
    U.out = mode == 1 ? inter : yw;
/*DISPATCH*/
  }
}
"""


def _token_buckets(maxn: int):
    """wgmma N instances (tokens per item, rounded up). More instances push ptxas into
    serializing wgmma; these sets compile clean."""
    return tuple(b for b in (8, 16, 24, 32, 48, 64) if b <= maxn)


def _wg_src(maxn: int) -> str:
    fns, specs, disp = [], [], []
    for i, n in enumerate(_token_buckets(maxn)):
        na = n // 2
        acc = ",".join(f"%{j}" for j in range(na))
        outs = ", ".join(f'"+f"(d[{j}])' for j in range(na))
        fns.append(
            f"__device__ __forceinline__ void wgmma_n{n}(float* d, u32 a0, u32 a1, u32 a2, u32 a3, unsigned long long desc) {{\n"
            f'  asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{na + 5}, 0;\\n"\n'
            f'    "wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{acc}}}, {{%{na},%{na + 1},%{na + 2},%{na + 3}}}, %{na + 4}, p, 1, 1, 0;\\n}}\\n"\n'
            f"    : {outs}\n"
            f'    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc), "r"(1));\n}}\n'
        )
        specs.append(
            f"template <> __device__ __forceinline__ void wg_mma<{n}>(float* d, const u32* a, unsigned long long desc) "
            f"{{ wgmma_n{n}(d, a[0], a[1], a[2], a[3], desc); }}\n"
        )
        disp.append(f"    {'if' if i == 0 else 'else if'} (n <= {n}) wg_unit<{n}>(U);")
    return (
        COMMON
        + f"#define MAXN {maxn}\n"
        + WG_BODY.replace("/*WGMMA_FNS*/", "".join(fns))
        .replace("/*MMA_SPECS*/", "".join(specs))
        .replace("/*DISPATCH*/", "\n".join(disp))
    )


# ---------------------------------------------------------------- NVRTC + driver

_LIB = {}


def _load_nvrtc(major: int):
    names = [f"libnvrtc.so.{major}", "libnvrtc.so"]
    try:  # the pip wheel that ships with torch
        import nvidia.cuda_nvrtc as pkg

        for base in list(getattr(pkg, "__path__", [])):
            names.append(os.path.join(base, "lib", f"libnvrtc.so.{major}"))
    except ImportError:
        pass
    for name in names:
        try:
            return ctypes.CDLL(name)
        except OSError:
            continue
    raise OSError("libnvrtc not found")


def _libs():
    if not _LIB:
        _LIB["nvrtc"] = _load_nvrtc(int(torch.version.cuda.split(".")[0]))
        major, minor = ctypes.c_int(), ctypes.c_int()
        _LIB["nvrtc"].nvrtcVersion(ctypes.byref(major), ctypes.byref(minor))
        logger.info("Muse Spark W4A16 MoE kernels: NVRTC %d.%d", major.value, minor.value)
        cuda = ctypes.CDLL("libcuda.so.1")
        cuda.cuLaunchKernel.argtypes = [ctypes.c_void_p] + [ctypes.c_uint] * 7 + [ctypes.c_void_p] * 3
        _LIB["cuda"] = cuda
    return _LIB["nvrtc"], _LIB["cuda"]


def _ck(r, what):
    if r != 0:
        raise RuntimeError(f"{what} failed with error {r}")


def _program_log(nvrtc, prog) -> str:
    n = ctypes.c_size_t()
    nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(n))
    log = ctypes.create_string_buffer(n.value)
    nvrtc.nvrtcGetProgramLog(prog, log)
    return log.value.decode(errors="replace")


def _check_serialized_wgmma(name: str, log: str) -> None:
    # ptxas reports wgmma it had to serialize (C7510-C7515) only in the log of a successful build.
    if "C75" in log:
        logger.warning("NVRTC build of %s serialized wgmma (slower kernel):\n%s", name, log)


class _Kernel:
    def __init__(self, src: str, name: str):
        nvrtc, cuda = _libs()
        torch.cuda.init()
        torch.zeros(1, device="cuda")  # make torch's primary context current
        prog = ctypes.c_void_p()
        _ck(
            nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src.encode(), f"{name}.cu".encode(), 0, None, None),
            "nvrtcCreateProgram",
        )
        cc = torch.cuda.get_device_capability()
        arch = f"--gpu-architecture=sm_{cc[0]}{cc[1]}{'a' if cc[0] == 9 else ''}"
        opts = [arch.encode(), b"-std=c++17", b"--use_fast_math", b"-default-device"]
        arr = (ctypes.c_char_p * len(opts))(*opts)
        compiled = nvrtc.nvrtcCompileProgram(prog, len(opts), arr) == 0
        log = _program_log(nvrtc, prog)
        if not compiled:
            raise RuntimeError(f"NVRTC compile of {name} failed:\n{log}")
        _check_serialized_wgmma(name, log)
        n = ctypes.c_size_t()
        _ck(nvrtc.nvrtcGetCUBINSize(prog, ctypes.byref(n)), "nvrtcGetCUBINSize")
        self.cubin = ctypes.create_string_buffer(n.value)
        _ck(nvrtc.nvrtcGetCUBIN(prog, self.cubin), "nvrtcGetCUBIN")
        nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
        self.mod = ctypes.c_void_p()
        _ck(cuda.cuModuleLoadData(ctypes.byref(self.mod), self.cubin), "cuModuleLoadData")
        self.func = ctypes.c_void_p()
        _ck(cuda.cuModuleGetFunction(ctypes.byref(self.func), self.mod, name.encode()), "cuModuleGetFunction")
        self.smem = 0

    def set_smem(self, nbytes: int) -> None:
        if nbytes > self.smem:
            # CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES = 8
            _ck(_libs()[1].cuFuncSetAttribute(self.func, 8, int(nbytes)), "cuFuncSetAttribute")
            self.smem = nbytes

    def occupancy(self, threads: int, smem: int) -> int:
        n = ctypes.c_int()
        _ck(
            _libs()[1].cuOccupancyMaxActiveBlocksPerMultiprocessor(
                ctypes.byref(n), self.func, int(threads), ctypes.c_size_t(int(smem))
            ),
            "cuOccupancyMaxActiveBlocksPerMultiprocessor",
        )
        return n.value

    def __call__(self, grid, block, args, shared_mem: int = 0) -> None:
        keep = []
        for a in args:
            if isinstance(a, torch.Tensor):
                keep.append(ctypes.c_void_p(a.data_ptr()))
            elif isinstance(a, float):
                keep.append(ctypes.c_float(a))
            else:
                keep.append(ctypes.c_int(a))
        ptrs = (ctypes.c_void_p * len(keep))(*[ctypes.addressof(k) for k in keep])
        stream = torch.cuda.current_stream().cuda_stream
        _ck(
            _libs()[1].cuLaunchKernel(
                self.func, grid[0], grid[1], grid[2], block[0], block[1], block[2], shared_mem, stream, ptrs, None
            ),
            "cuLaunchKernel",
        )


_K = {}


def _compile(src_fn, name: str, defines: dict) -> _Kernel:
    head = "".join(f"#define {k} {v}\n" for k, v in defines.items())
    key = (torch.cuda.current_device(), name, head)
    if key not in _K:
        _K[key] = _Kernel(head + src_fn(), name)
    return _K[key]


# ---------------------------------------------------------------- configuration

THREADS = 128 * C + 128


def _stage_bytes(maxn: int) -> int:
    return (maxn * 128 + C * (4 * KSS * 128 + 4 * 16 * KSS) + 1023) // 1024 * 1024


def _config(m: int):
    """Largest item size (wgmma N) and pipeline stages for an m-token call: small items keep
    more stages in flight while few tokens share each weight tile."""
    return (32, 11) if m <= 64 else (64, 8)


def _fits(m: int) -> bool:
    """One call holds the routing scratch (8 bytes per route) in its stage ring and at most
    MAXI items (each expert's routes split into <= maxn-token items)."""
    maxn, nst = _config(m)
    p = m * TOPK
    return NLOC + p // maxn + 1 <= MAXI and 8 * p <= nst * _stage_bytes(maxn)


_MAX_CHUNK = []


def max_chunk_tokens() -> int:
    if not _MAX_CHUNK:
        m = 16
        while _fits(m + 16):
            m += 16
        _MAX_CHUNK.append(m)
    return _MAX_CHUNK[0]


def _wg_kernel(maxn: int, nst: int, weight_first: bool) -> _Kernel:
    k = _compile(
        lambda: _wg_src(maxn),
        "moe_wg",
        dict(C=C, NST=nst, KSS=KSS, NSTG=NSTG, MAXI=MAXI, CTAS=CTAS_PER_SM, WF=int(weight_first)),
    )
    k.set_smem(1024 + nst * _stage_bytes(maxn))
    if not hasattr(k, "ctas"):
        k.ctas = min(CTAS_PER_SM, k.occupancy(THREADS, k.smem))
        if k.ctas < 1:
            raise RuntimeError("moe_wg does not fit on this GPU")
        regs = ctypes.c_int()
        _ck(_libs()[1].cuFuncGetAttribute(ctypes.byref(regs), 4, k.func), "cuFuncGetAttribute")  # NUM_REGS
        # setmaxnreg.inc blocks until the CTA's own register pool covers it: the producer
        # warpgroup's release (to REG_P = 40) must cover the consumers' raise (to REG_C = 96).
        if 128 * (regs.value - 40) < 128 * C * (96 - regs.value):
            raise RuntimeError(f"moe_wg: {regs.value} registers per thread cannot cover setmaxnreg")
    return k


def _final(eps: float, weight_first: bool) -> _Kernel:
    return _compile(lambda: FINAL_SRC, "moe_final", dict(EPS=f"((float){float(eps)!r})", WF=int(weight_first)))


# ---------------------------------------------------------------- weight packing


def _rows_maps(dev):
    """Logical rows of each 16-row warp tile: gate/up GEMM = 8 gate rows + the matching 8 up
    rows (so SiLU(gate) * up stays in one thread); down GEMM = 16 consecutive rows."""
    wt = torch.arange(I // 8, device=dev)
    r = torch.arange(8, device=dev)
    rows1 = torch.cat((8 * wt[:, None] + r[None, :], I + 8 * wt[:, None] + r[None, :]), 1)
    rows2 = 16 * torch.arange(H // 16, device=dev)[:, None] + torch.arange(16, device=dev)[None, :]
    return rows1, rows2


def _pack_expert(w: torch.Tensor, sf: torch.Tensor, rows_map: torch.Tensor) -> torch.Tensor:
    """One expert's NVFP4 weight [R, K/2] uint8 + e4m3 block scales [R, K/16] -> the stream
    layout uint8 [R / (64 C), NSTG, C * (2048 + 256)]: per (tile pair, stage) the C tiles'
    words (one u32 = one lane's 8 FP4 values of the mma A fragment) then their scales."""
    R, Kh = w.shape
    K = Kh * 2
    NS = K // 16
    NWT = rows_map.shape[0]
    CT = NWT // WP
    dev = w.device
    g = torch.arange(8, device=dev)
    t = torch.arange(4, device=dev)
    codes = torch.stack((w & 15, w >> 4), -1).reshape(R, K)
    A = codes[rows_map].view(NWT, 16, NS, 16).to(torch.int64)  # [warp tile, row, k-step, k]
    del codes
    word = torch.zeros((NWT, NS, 8, 4), dtype=torch.int64, device=dev)
    for j in range(4):  # the four 32-bit A-fragment registers of m16n8k16 / wgmma m64nNk16
        r = (g + 8 * (j % 2))[:, None]
        kk = (2 * t + 8 * (j // 2))[None, :]
        lo = A[:, r, :, kk].permute(2, 3, 0, 1)
        hi = A[:, r, :, kk + 1].permute(2, 3, 0, 1)
        for h, c in ((0, lo), (1, hi)):
            mag, sg = c & 7, c >> 3
            if j < 3:
                word |= (mag << (6 - 3 * j + 16 * h)) | (sg << (15 - 3 * j + 16 * h))
            else:
                word |= ((mag & 3) << (10 + 16 * h)) | ((mag >> 2) << (13 + 16 * h)) | (sg << (14 + 16 * h))
    del A
    word = torch.where(word >= 2**31, word - 2**32, word).to(torch.int32)
    # [NWT, NS, g, t] -> [CT, NSTG, WP, KSS / 4 = 1, lane = (g, t), 4 k-steps] -> per stage 2048 B per tile
    word = word.view(CT, WP, NSTG, KSS, 32).permute(0, 2, 1, 4, 3).contiguous().view(torch.uint8)
    word = word.view(CT // C, C, NSTG, 2048).permute(0, 2, 1, 3).reshape(CT // C, NSTG, C * 2048)
    s = (sf[rows_map].view(torch.uint8) & 0x7F).view(CT, WP, 16, NSTG, KSS)
    s = s.permute(0, 3, 1, 2, 4).reshape(CT // C, C, NSTG, 256).permute(0, 2, 1, 3).reshape(CT // C, NSTG, C * 256)
    return torch.cat((word, s), -1).contiguous()


def scales_supported(sf: torch.Tensor) -> bool:
    """The in-register scale trick needs positive, normal, finite FP8 block scales."""
    b = sf.view(torch.uint8)
    e = (b >> 3) & 0xF
    return bool(((b & 0x80) == 0).all() and (e != 0).all() and ((b & 0x7F) != 0x7F).all())


def bad_scale_counts(sf: torch.Tensor) -> dict:
    """Bytes of an FP8 block-scale tensor that ``scales_supported`` rejects, by kind."""
    b = sf.view(torch.uint8)
    e = (b >> 3) & 0xF
    return {
        "negative": int(((b & 0x80) != 0).sum()),
        "zero_or_subnormal": int(((b & 0x80) == 0).logical_and(e == 0).sum()),
        "nan": int(((b & 0x7F) == 0x7F).sum()),
    }


def shapes_supported(hidden: int, inter: int, num_local: int, top_k: int) -> bool:
    return (hidden, inter, num_local, top_k) == (H, I, NLOC, TOPK)


_COUNTERS = {}


class W4A16Experts:
    """One layer's experts, repacked once at load from the checkpoint tensors."""

    def __init__(self, w13, w13_sf, w13_gs, w2, w2_sf, w2_gs):
        """w13 uint8 [32, 2I, H/2] (gate rows, then up rows); w13_sf e4m3 [32, 2I, H/16];
        w13_gs float32 [32, 2] (gate, up); w2 uint8 [32, H, I/2]; w2_sf e4m3 [32, H, I/16];
        w2_gs float32 [32]."""
        dev = w13.device
        rows1, rows2 = _rows_maps(dev)
        # Filled one expert at a time: no list of packed experts plus a stacked copy at load.
        self.w1 = self.w2 = None
        for name, w, sf, rows in (("w1", w13, w13_sf, rows1), ("w2", w2, w2_sf, rows2)):
            for e in range(NLOC):
                packed = _pack_expert(w[e], sf[e], rows)
                if e == 0:
                    setattr(self, name, torch.empty((NLOC,) + packed.shape, dtype=packed.dtype, device=dev))
                getattr(self, name)[e].copy_(packed)
                del packed
        # The unpacked codes carry 2^-7 of the true value; fold it into the global scales.
        self.g1 = (w13_gs.float().reshape(NLOC, 2) * 128.0).contiguous()
        self.g2 = (w2_gs.float().reshape(NLOC) * 128.0).contiguous()
        if dev not in _COUNTERS:  # queue + per-item counters, zero between calls; shared by all layers
            _COUNTERS[dev] = torch.zeros(MAXI + 2, dtype=torch.int32, device=dev)
        self.ctr = _COUNTERS[dev]
        self.num_sms = torch.cuda.get_device_properties(dev).multi_processor_count

    @staticmethod
    def precompile(eps: float, weight_first: bool) -> None:
        """Compile every kernel a server can hit, outside CUDA graph capture."""
        for m in (1, max_chunk_tokens()):
            _wg_kernel(*_config(m), weight_first)
        _final(eps, weight_first)
        from sglang.kernels.ops.moe import muse_spark_w4a16_prefill as prefill

        if prefill.enabled():
            try:
                prefill.precompile(weight_first)
            except Exception as e:  # keep the decode/verify path; large batches use it too
                prefill.disable(f"compile failed: {e}")

    def forward(
        self,
        x: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        norm_weight: torch.Tensor,
        eps: float,
        weight_first: bool,
        local_start: int,
    ) -> torch.Tensor:
        """x bf16 [M, H]; topk_ids [M, 8] global expert ids (other ranks' or negative ids
        are skipped); topk_weights [M, 8]; norm_weight bf16 [H], the effective post-expert
        norm weight. Returns this rank's partial sum, bf16 [M, H]."""
        m = x.shape[0]
        out = torch.empty((m, H), dtype=torch.bfloat16, device=x.device)
        if m == 0:
            return out
        x = x.contiguous()
        ids = topk_ids.to(torch.int32).contiguous()
        tw = topk_weights.to(torch.float32).contiguous()
        norm_weight = norm_weight.to(torch.bfloat16).contiguous()
        from sglang.kernels.ops.moe import muse_spark_w4a16_prefill as prefill

        if m >= prefill.MIN_TOKENS and prefill.enabled():
            return prefill.forward(self, x, ids, tw, norm_weight, eps, weight_first, local_start, out)
        n_chunks = -(-m // max_chunk_tokens())
        mc = -(-m // n_chunks)  # balanced chunks
        maxn, nst = _config(mc)
        wg = _wg_kernel(maxn, nst, weight_first)
        fin = _final(eps, weight_first)
        p = mc * TOPK
        dev = x.device
        pos_of = torch.empty(p, dtype=torch.int32, device=dev)
        ss = torch.empty(p, dtype=torch.float32, device=dev)
        xs = torch.empty((p, H), dtype=torch.bfloat16, device=dev)
        inter = torch.empty((p, I), dtype=torch.bfloat16, device=dev)
        yw = torch.empty((p, H), dtype=torch.bfloat16, device=dev)
        grid = (self.num_sms * wg.ctas, 1, 1)
        for c0 in range(0, m, mc):
            c1 = min(m, c0 + mc)
            # Every CTA must be resident: the gather prologue ends in a grid-wide count.
            wg(
                grid, (THREADS, 1, 1),
                (self.w1, self.g1, self.w2, self.g2, x[c0:c1], xs, inter, yw, ids[c0:c1],
                 (c1 - c0) * TOPK, int(local_start), pos_of, norm_weight, ss, self.ctr),
                shared_mem=wg.smem,
            )
            fin(
                (c1 - c0, 1, 1), (512, 1, 1),
                (yw, ss, pos_of, tw[c0:c1], norm_weight, out[c0:c1], self.ctr, MAXI + 2),
            )
        return out


# ---------------------------------------------------------------- reference and self-test

_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def dequant_reference(w: torch.Tensor, sf: torch.Tensor, gs) -> torch.Tensor:
    """NVFP4 tensor [R, K/2] uint8 + e4m3 scales [R, K/16] -> float32 [R, K]."""
    lut = torch.tensor(_E2M1, device=w.device)
    codes = torch.stack((w & 15, w >> 4), -1).reshape(w.shape[0], -1).long()
    vals = lut[codes & 7] * torch.where(codes >= 8, -1.0, 1.0)
    return vals * sf.float().repeat_interleave(16, dim=1) * gs


def reference_forward(w13, w13_sf, w13_gs, w2, w2_sf, w2_gs, x, ids, tw, norm_weight, eps,
                      weight_first, local_start, experts=None):
    """FP32 reference over local experts (``experts`` limits which, for speed)."""
    out = torch.zeros(x.shape, dtype=torch.float32, device=x.device)
    xf = x.float()
    w_eff = norm_weight.float()
    gs13 = w13_gs.float().reshape(NLOC, 2)
    for e in experts if experts is not None else range(NLOC):
        hit = ids.long() == local_start + e
        if not bool(hit.any()):
            continue
        g = (tw.float() * hit).sum(-1)
        wg = dequant_reference(w13[e, :I], w13_sf[e, :I], gs13[e, 0])
        wu = dequant_reference(w13[e, I:], w13_sf[e, I:], gs13[e, 1])
        inter = torch.nn.functional.silu(xf @ wg.t()) * (xf @ wu.t())
        y = inter @ dequant_reference(w2[e], w2_sf[e], w2_gs.float().reshape(NLOC)[e]).t()
        if weight_first:
            y = y * w_eff
        y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + eps)
        if not weight_first:
            y = y * w_eff
        out += g[:, None] * y
    return out


def self_test(experts: W4A16Experts, w13, w13_sf, w13_gs, w2, w2_sf, w2_gs, local_start: int,
              eps: float, weight_first: bool, tol: float = 0.03) -> bool:
    """Check against the FP32 reference on random tokens routed to a few of this rank's
    experts, at one token, a decode/verify size and two chunks of the largest size."""
    dev = w13.device
    gen = torch.Generator(device=dev).manual_seed(7)
    test_experts = [0, 1, NLOC - 1]
    norm_weight = (1 + 0.1 * torch.randn(H, device=dev, generator=gen)).to(torch.bfloat16)
    try:
        for m in (1, 8, 256, max_chunk_tokens() + 16):
            x = torch.randn(m, H, device=dev, generator=gen).to(torch.bfloat16)
            pick = torch.randint(0, len(test_experts), (m, TOPK), device=dev, generator=gen)
            ids = torch.tensor(test_experts, device=dev)[pick] + local_start
            ids[:, ::2] = -1  # half the slots routed elsewhere
            tw = torch.rand(m, TOPK, device=dev, generator=gen)
            got = experts.forward(x, ids, tw, norm_weight, eps, weight_first, local_start).float()
            ref = reference_forward(w13, w13_sf, w13_gs, w2, w2_sf, w2_gs, x, ids, tw, norm_weight,
                                    eps, weight_first, local_start, test_experts)
            err = ((got - ref).norm() / ref.norm().clamp_min(1e-6)).item()
            if not (err < tol and bool(torch.isfinite(got).all())):
                logger.warning("W4A16 MoE self-test failed: tokens=%d relative error %.4f", m, err)
                return False
        from sglang.kernels.ops.moe import muse_spark_w4a16_prefill as prefill

        if prefill.enabled():  # the large-batch path: on failure keep the decode/verify kernel for all sizes
            m = min(prefill.CHUNK_TOKENS, 4096) + 40  # load-time temporaries of a ~4K-token chunk
            x = torch.randn(m, H, device=dev, generator=gen).to(torch.bfloat16)
            pick = torch.randint(0, len(test_experts), (m, TOPK), device=dev, generator=gen)
            ids = torch.tensor(test_experts, device=dev)[pick] + local_start
            ids[:, ::2] = -1
            tw = torch.rand(m, TOPK, device=dev, generator=gen)
            try:
                got = experts.forward(x, ids, tw, norm_weight, eps, weight_first, local_start).float()
                ref = reference_forward(w13, w13_sf, w13_gs, w2, w2_sf, w2_gs, x, ids, tw, norm_weight,
                                        eps, weight_first, local_start, test_experts)
                err = ((got - ref).norm() / ref.norm().clamp_min(1e-6)).item()
                if not (err < tol and bool(torch.isfinite(got).all())):
                    prefill.disable(f"self-test relative error {err:.4f} at {m} tokens")
            except Exception as e:
                prefill.disable(f"self-test raised {e!r}")
    except Exception:
        logger.exception("W4A16 MoE self-test raised")
        return False
    finally:
        torch.cuda.empty_cache()  # return the test's temporaries before KV sizing
    return True
