"""Muse Spark NVFP4 routed experts on Hopper without Marlin: a W4A16 CUDA kernel for decode and verify.

The experts' FP4 codes and FP8 block scales are re-laid in place at load time (a lossless bit permutation
and tiling, the same bytes per expert), so the model holds one copy of the weights. Below
``DECODE_MAX_TOKENS`` the split-K kernels run routing, gate/up (SiLU * up), down and the post-expert norm with
the weighted sum; larger batches (prefill) use the XS kernels, which read each expert's weights once per
64 routes, and from ``TRITON_MIN_TOKENS`` the Triton GEMMs in ``muse_spark_okc_prefill_moe``. A
checkpoint whose post-expert norm is not weight-first expands one expert at a time to BF16 and uses cuBLAS.

Like stock Marlin, the gate/up GEMM uses the gate's global scale (rounded to BF16) for both halves; the
post-expert RMSNorm cancels the constant gain that leaves on the up half.
"""

from __future__ import annotations

import functools
import inspect
import logging
import os
from typing import Optional

import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)

# Rows per cuBLAS call on the dequantize path; bounds its FP32 temporaries to about 0.3 GB. Arbitrary.
_DEQUANT_ROUTE_CHUNK = 4096
DECODE_MAX_TOKENS = 512  # below this the split-K kernels; at and above it the XS (64-route item) kernels
# At and above this the Triton (warpgroup MMA) GEMMs; on an H200 they beat XS at 3K and 16K tokens, not at 753.
TRITON_MIN_TOKENS = 2048
_KERNEL_H = 4096  # the kernels' tiling assumes H = I = 4096 (64 row tiles per expert)
_KERNEL_I = 4096
_LOCAL_EXPERTS = 32

MOE_CUDA_SRC = r"""

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <utility>
#include <cstdint>

#define MAX_LOCAL 32
#define TILES 64           // CTAs' row tiles per expert, both GEMMs
#ifndef SPLIT_WARPS
#define SPLIT_WARPS 2560  // split K until about this many warps of work (1280 tuned on a 3090; 5120: no better)
#endif
#define SPLIT_ROUTES 512   // split K only up to this many routes (h_ws rows)

__device__ __forceinline__ void mma16816(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                         uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// a * s on BF16x2, keeping subnormal inputs (the E2M1 codes arrive as BF16 subnormals).
__device__ __forceinline__ uint32_t bmul2(uint32_t a, uint32_t s) {
  uint32_t d;
  asm("{\n .reg .b32 z;\n mov.b32 z, 0x80008000;\n fma.rn.bf16x2 %0, %1, %2, z;\n}\n" : "=r"(d) : "r"(a), "r"(s));
  return d;
}

// E4M3 block scale -> BF16x2 {s, s} of scale * 2^118 (exact).
__device__ __forceinline__ uint32_t scale2(uint32_t b) {
  float f = __uint_as_float((b & 0x7Fu) << 20);  // scale * 2^-120 (FP32 subnormal for E4M3 subnormals)
  f = f * 0x1p119f;
  f = f * 0x1p119f;
  uint32_t u = (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(f));
  return u | (u << 16);
}

#define MAG 0x01C001C0u
#define SGN 0x80008000u
// One repacked word -> four BF16x2 of E2M1 values * 2^-126 (see repack_codes in Python).
__device__ __forceinline__ void decode4(uint32_t w, uint32_t s, uint32_t* r) {
  r[0] = bmul2(w & (MAG | SGN), s);
  r[1] = bmul2(((w << 3) & MAG) | ((w << 1) & SGN), s);
  r[2] = bmul2(((w << 6) & MAG) | ((w << 2) & SGN), s);
  r[3] = bmul2(((w >> 3) & MAG) | ((w << 3) & SGN), s);
}

#ifndef STAGES
#define STAGES 4
#endif

__device__ __forceinline__ void cp_async16(void* smem, const void* gmem) {
  const uint32_t a = (uint32_t)__cvta_generic_to_shared(smem);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(a), "l"(gmem));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
// Programmatic dependent launch (sm90): a kernel launched with the PDL attribute may start while its predecessor
// runs; pdl_wait() blocks until the predecessor has finished and its writes are visible (a no-op without PDL).
// pdl_trigger() lets this kernel's dependents launch once every CTA here has issued it (or exited).
__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}
__device__ __forceinline__ void pdl_trigger() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;" :::);
#endif
}
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

__device__ __forceinline__ int choose_split(int na, int routes, int warps) {
  if (routes > SPLIT_ROUTES) return 1;
  int ctas = na * TILES;
  int target = SPLIT_WARPS / warps;
  int s = 1;
  while (s < 8 && ctas * s < target) s *= 2;
  return s;
}

// ---------------------------------------------------------------------------------------------
// Routing: meta = {na, routes}; active[a] = local expert; estart[a] = first route of active slot a;
// rtoken[r], rweight[r]: token and weight of route r; pair_route[t*8+s] = route or -1.
__global__ void route_kernel(const int* __restrict__ ids, const float* __restrict__ wts, int pairs, int top_k,
                             const int* __restrict__ local_start_ptr, int local_start_const, int n_experts,
                             int chunk, int* __restrict__ meta, int* __restrict__ active, int* __restrict__ estart,
                             int* __restrict__ item_slot, int* __restrict__ item_c0,
                             int* __restrict__ rtoken, float* __restrict__ rweight, int* __restrict__ pair_route) {
  __shared__ int cnt[MAX_LOCAL], off[MAX_LOCAL], fill[MAX_LOCAL];
  int tid = threadIdx.x;
  int ls = local_start_ptr ? local_start_ptr[0] : local_start_const;
  if (tid < MAX_LOCAL) { cnt[tid] = 0; fill[tid] = 0; }
  __syncthreads();
  for (int p = tid; p < pairs; p += blockDim.x) {
    int e = ids[p] - ls;
    if (e < 0) e += n_experts;
    if (e < MAX_LOCAL) atomicAdd(&cnt[e], 1);
  }
  __syncthreads();
  if (tid < 32) {
    int c = cnt[tid];
    int incl = c, act = c > 0;
    for (int o = 1; o < 32; o <<= 1) {
      int v = __shfl_up_sync(0xffffffffu, incl, o);
      int a = __shfl_up_sync(0xffffffffu, act, o);
      if (tid >= o) { incl += v; act += a; }
    }
    off[tid] = incl - c;
    int slot = act - (c > 0);
    if (c > 0) { active[slot] = tid; estart[slot] = incl - c; }
    // Work items: each active expert's routes in chunks of `chunk`.
    int n = (c + chunk - 1) / chunk, items = n;
    for (int o = 1; o < 32; o <<= 1) {
      int v = __shfl_up_sync(0xffffffffu, items, o);
      if (tid >= o) items += v;
    }
    for (int j = 0; j < n; ++j) { item_slot[items - n + j] = slot; item_c0[items - n + j] = j * chunk; }
    if (tid == 31) { meta[0] = act; meta[1] = incl; meta[2] = items; estart[act] = incl; }
  }
  __syncthreads();
  for (int p = tid; p < pairs; p += blockDim.x) {
    int e = ids[p] - ls;
    if (e < 0) e += n_experts;
    if (e < MAX_LOCAL) {
      int r = off[e] + atomicAdd(&fill[e], 1);
      rtoken[r] = p / top_k;
      rweight[r] = wts[p];
      pair_route[p] = r;
    } else {
      pair_route[p] = -1;
    }
  }
}

// ---------------------------------------------------------------------------------------------
// GATED (gemm1): warp w of a CTA covers 16 features f; its two m16 tiles are gate rows f and up
// rows I + f. Otherwise (gemm2): warp covers 32 rows as two m16 tiles. NG token groups of 8 are
// held in registers at a time.
template <int NWARPS, int NG, bool GATED>
__global__ void __launch_bounds__(NWARPS * 32) gemm_kernel(
    const uint4* __restrict__ wq, const uint4* __restrict__ wsf, const float* __restrict__ gscale,
    const __nv_bfloat16* __restrict__ X, const int* __restrict__ meta, const int* __restrict__ active,
    const int* __restrict__ estart, const int* __restrict__ item_slot, const int* __restrict__ item_c0,
    const int* __restrict__ rtoken, int rows_out, int K, int expert_base,
    __nv_bfloat16* __restrict__ inter, float* __restrict__ ws, float* __restrict__ acc_ws, int* __restrict__ counters) {
  pdl_trigger();
  const int routes = meta[1], nitems = meta[2];
  const int S = choose_split(nitems, routes, NWARPS);
  const int u = blockIdx.x;
  if (u >= nitems * TILES * S) return;
  // CTAs of one tile are adjacent across items, so an expert's chunks share its weights in L2.
  const int split = u % S, rest = u / S, item = rest % nitems, tile = rest / nitems;
  const int slot = item_slot[item];
  const int e = expert_base + active[slot];
  const int r0 = estart[slot] + item_c0[item];
  const int cnt = min(NG * 8, estart[slot + 1] - r0);

  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, q = lane & 3;
  const int total_rows = GATED ? 2 * rows_out : rows_out;
  int row_a, row_b;  // the warp's two m16 tiles
  if (GATED) { row_a = (tile * NWARPS + warp) * 16; row_b = rows_out + row_a; }
  else { row_a = (tile * NWARPS + warp) * 32; row_b = row_a + 16; }

  // Weights are tiled (see tile_codes / tile_scales): per (16-row tile, 128-wide k step) 64 uint4,
  // the warp's lanes reading rows g then rows g+8 as two contiguous 512-byte runs, and 32 words of
  // scales (lane: rows g and g+8, blocks 2q and 2q+1). Each warp streams its two tiles through
  // its own STAGES-deep cp.async ring in shared memory.
  const int nsteps = K / 128;
  const int ksteps = nsteps / S;
  const int kstep0 = split * ksteps, kend = kstep0 + ksteps;
  const size_t ntiles = (size_t)total_rows / 16;
  const uint4* ta = wq + ((size_t)e * ntiles + row_a / 16) * nsteps * 64 + lane;
  const uint4* tb = wq + ((size_t)e * ntiles + row_b / 16) * nsteps * 64 + lane;
  const uint4* fsrc = wsf + ((size_t)e * ntiles + ((lane & 8) ? row_b : row_a) / 16) * nsteps * 8 + (lane & 7);
  const float post = gscale[e] * 256.0f;

  __shared__ __align__(16) uint4 ring[NWARPS][STAGES][4][32];
  __shared__ __align__(16) uint32_t sring[NWARPS][STAGES][2][32];
  auto issue = [&](int kk, int st) {
    if (kk < kend) {
      cp_async16(&ring[warp][st][0][lane], ta + kk * 64);
      cp_async16(&ring[warp][st][1][lane], ta + kk * 64 + 32);
      cp_async16(&ring[warp][st][2][lane], tb + kk * 64);
      cp_async16(&ring[warp][st][3][lane], tb + kk * 64 + 32);
      if (lane < 16) cp_async16(&sring[warp][st][lane >> 3][(lane & 7) * 4], fsrc + kk * 8);
    }
    cp_commit();
  };

  {
    const int c0 = 0;
    const int ng = min(NG, (cnt + 7) / 8);
    // This thread's B rows: token (gemm1) or route (gemm2) of column g in each group.
    const __nv_bfloat16* xrow[NG];
#pragma unroll
    for (int G = 0; G < NG; ++G) {
      int r = c0 + G * 8 + g;
      xrow[G] = nullptr;
      if (G < ng && r < cnt) {
        int src = GATED ? rtoken[r0 + r] : r0 + r;
        xrow[G] = X + (size_t)src * K + q * 32;
      }
    }
    float acc[NG][2][4];
#pragma unroll
    for (int G = 0; G < NG; ++G)
#pragma unroll
      for (int t = 0; t < 2; ++t)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[G][t][i] = 0.f;

#pragma unroll
    for (int st = 0; st < STAGES - 1; ++st) issue(kstep0 + st, st);
    // Under PDL (gemm2) the routing tables (written by route_kernel, which finished before gemm1 started) and
    // the first weight stages above overlap gemm1's tail; the activations below are gemm1's output.
    pdl_wait();
    for (int kk = kstep0; kk < kend; ++kk) {
      const int st = (kk - kstep0) % STAGES;
      uint4 xv[NG][4];
#pragma unroll
      for (int G = 0; G < NG; ++G) {
        if (G < ng && xrow[G]) {
          const uint4* xp = reinterpret_cast<const uint4*>(xrow[G] + kk * 128);
#pragma unroll
          for (int i = 0; i < 4; ++i) xv[G][i] = __ldg(xp + i);
        } else {
#pragma unroll
          for (int i = 0; i < 4; ++i) xv[G][i] = make_uint4(0, 0, 0, 0);
        }
      }
      cp_wait<STAGES - 2>();
      __syncwarp();
      const uint4 wa0 = ring[warp][st][0][lane], wa1 = ring[warp][st][1][lane];
      const uint4 wb0 = ring[warp][st][2][lane], wb1 = ring[warp][st][3][lane];
      const uint32_t sfa = sring[warp][st][0][lane], sfb = sring[warp][st][1][lane];
      __syncwarp();
      issue(kk + STAGES - 1, (kk - kstep0 + STAGES - 1) % STAGES);
      const uint32_t sa0lo = scale2(sfa & 0xFF), sa0hi = scale2((sfa >> 8) & 0xFF);
      const uint32_t sa1lo = scale2((sfa >> 16) & 0xFF), sa1hi = scale2(sfa >> 24);
      const uint32_t sb0lo = scale2(sfb & 0xFF), sb0hi = scale2((sfb >> 8) & 0xFF);
      const uint32_t sb1lo = scale2((sfb >> 16) & 0xFF), sb1hi = scale2(sfb >> 24);
      const uint32_t* A0 = reinterpret_cast<const uint32_t*>(&wa0);
      const uint32_t* A1 = reinterpret_cast<const uint32_t*>(&wa1);
      const uint32_t* B0 = reinterpret_cast<const uint32_t*>(&wb0);
      const uint32_t* B1 = reinterpret_cast<const uint32_t*>(&wb1);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        uint32_t ra0[4], ra1[4], rb0[4], rb1[4];
        decode4(A0[i], i < 2 ? sa0lo : sa0hi, ra0);
        decode4(A1[i], i < 2 ? sa1lo : sa1hi, ra1);
        decode4(B0[i], i < 2 ? sb0lo : sb0hi, rb0);
        decode4(B1[i], i < 2 ? sb1lo : sb1hi, rb1);
#pragma unroll
        for (int G = 0; G < NG; ++G) {
          if (G < ng) {
            const uint32_t* xb = reinterpret_cast<const uint32_t*>(&xv[G][i]);
            mma16816(acc[G][0], ra0[0], ra1[0], ra0[1], ra1[1], xb[0], xb[1]);
            mma16816(acc[G][0], ra0[2], ra1[2], ra0[3], ra1[3], xb[2], xb[3]);
            mma16816(acc[G][1], rb0[0], rb1[0], rb0[1], rb1[1], xb[0], xb[1]);
            mma16816(acc[G][1], rb0[2], rb1[2], rb0[3], rb1[3], xb[2], xb[3]);
          }
        }
      }
    }
    cp_wait<0>();

    // Epilogue. acc[G][t] = {(row g, col 2q), (g, 2q+1), (g+8, 2q), (g+8, 2q+1)} of tile t,
    // columns being routes c0 + G*8 + col.
#pragma unroll
    for (int G = 0; G < NG; ++G) {
      if (G >= ng) continue;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int col = 2 * q + (j & 1);
        const int rr = c0 + G * 8 + col;
        if (rr >= cnt) continue;
        const int route = r0 + rr;
        const int rowoff = g + (j >> 1) * 8;
        const float va = acc[G][0][j] * post, vb = acc[G][1][j] * post;
        if (GATED) {
          const int f = row_a + rowoff;
          if (S == 1) {
            const float silu = va / (1.f + __expf(-va));
            inter[(size_t)route * rows_out + f] = __float2bfloat16_rn(silu * vb);
          } else {
            atomicAdd(ws + (size_t)route * 2 * rows_out + f, va);
            atomicAdd(ws + (size_t)route * 2 * rows_out + rows_out + f, vb);
          }
        } else if (S == 1) {
          float* y = ws + (size_t)route * rows_out;
          y[row_a + rowoff] = va;
          y[row_b + rowoff] = vb;
        } else {
          float* y = acc_ws + (size_t)route * rows_out;
          atomicAdd(y + row_a + rowoff, va);
          atomicAdd(y + row_b + rowoff, vb);
        }
      }
    }
  }

  if (GATED && S > 1) {
    // The last of the S CTAs on this (expert, tile) applies SiLU * up and clears the sums.
    __shared__ int last;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
      int* ctr = counters + item * TILES + tile;
      int old = atomicAdd(ctr, 1);
      last = (old == S - 1);
      if (last) *ctr = 0;
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    const int f0 = tile * NWARPS * 16, nf = NWARPS * 16;
    for (int idx = threadIdx.x; idx < cnt * nf; idx += NWARPS * 32) {
      const int route = r0 + idx / nf, f = f0 + idx % nf;
      float* h = ws + (size_t)route * 2 * rows_out;
      const float va = __ldcg(h + f), vb = __ldcg(h + rows_out + f);
      h[f] = 0.f;
      h[rows_out + f] = 0.f;
      const float silu = va / (1.f + __expf(-va));
      inter[(size_t)route * rows_out + f] = __float2bfloat16_rn(silu * vb);
    }
  }
}

// ---------------------------------------------------------------------------------------------
// out[t] = sum over t's local routes r of weight_r * rmsnorm(y_r * (1 + w)). One CTA per token,
// 8 features per thread (H = 4096, 512 threads). Clears y rows that gemm2 accumulated atomically.
__global__ void __launch_bounds__(512) finalize_kernel(
    const float* __restrict__ y_store, float* __restrict__ y_acc, const int* __restrict__ pair_route, const float* __restrict__ rweight,
    const __nv_bfloat16* __restrict__ norm_w, const int* __restrict__ meta, int top_k, int H, float eps,
    __nv_bfloat16* __restrict__ out, bool xs) {
  const int t = blockIdx.x, tid = threadIdx.x;
  const int routes = meta[1], nitems = meta[2];
  const bool clear = !xs && choose_split(nitems, routes, 2) > 1;  // gemm2 accumulated into y_acc (never XS)
  float* y = clear ? y_acc : const_cast<float*>(y_store);
  const int f = tid * 8;
  float w1[8];
  {
    const uint4 raw = *reinterpret_cast<const uint4*>(norm_w + f);
    const __nv_bfloat16* wb = reinterpret_cast<const __nv_bfloat16*>(&raw);
#pragma unroll
    for (int i = 0; i < 8; ++i) w1[i] = __bfloat162float(wb[i]);  // the effective weight (gain center added)
  }
  __shared__ float red[16][8];
  float z[8][8];
  float ss[8];
  int rs[8];
  float rw[8];
  // Routing (route_kernel's, finished before the GEMMs started) before the wait for gemm2's outputs under PDL.
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    rs[s] = s < top_k ? pair_route[t * top_k + s] : -1;
    rw[s] = rs[s] >= 0 ? rweight[rs[s]] : 0.f;  // with the rows, not after the reduction
  }
  pdl_wait();
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    ss[s] = 0.f;
    if (rs[s] >= 0) {
      float* yr = y + (size_t)rs[s] * H + f;
      const float4 v0 = __ldcg(reinterpret_cast<const float4*>(yr));
      const float4 v1 = __ldcg(reinterpret_cast<const float4*>(yr + 4));
      const float yv[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
#pragma unroll
      for (int i = 0; i < 8; ++i) { z[s][i] = yv[i] * w1[i]; ss[s] += z[s][i] * z[s][i]; }
      if (clear) {
        *reinterpret_cast<float4*>(yr) = make_float4(0.f, 0.f, 0.f, 0.f);
        *reinterpret_cast<float4*>(yr + 4) = make_float4(0.f, 0.f, 0.f, 0.f);
      }
    }
  }
#pragma unroll
  for (int s = 0; s < 8; ++s)
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss[s] += __shfl_xor_sync(0xffffffffu, ss[s], o);
  if ((tid & 31) == 0)
#pragma unroll
    for (int s = 0; s < 8; ++s) red[tid >> 5][s] = ss[s];
  __syncthreads();
  float o8[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    if (rs[s] < 0) continue;
    float tot = 0.f;
    for (int wi = 0; wi < (int)(blockDim.x >> 5); ++wi) tot += red[wi][s];
    const float scale = rw[s] * rsqrtf(tot / H + eps);
#pragma unroll
    for (int i = 0; i < 8; ++i) o8[i] += z[s][i] * scale;
  }
  uint4 packed;
  __nv_bfloat16* pb = reinterpret_cast<__nv_bfloat16*>(&packed);
#pragma unroll
  for (int i = 0; i < 8; ++i) pb[i] = __float2bfloat16_rn(o8[i]);
  *reinterpret_cast<uint4*>(out + (size_t)t * H + f) = packed;
}

// ---------------------------------------------------------------------------------------------
static int max_grid(int max_items, int warps) {
  int best = 0;
  for (int n = 1; n <= max_items; ++n) {
    int ctas = n * TILES, target = SPLIT_WARPS / warps, s = 1;
    while (s < 8 && ctas * s < target) s *= 2;
    best = ctas * s > best ? ctas * s : best;
  }
  return best;
}

// Launch with programmatic stream serialization (PDL) on sm90+, plainly elsewhere.
static bool pdl_ok() {
  static int ok = -1;  // once, on the first (eager) call
  if (ok < 0) {
    int dev = 0, major = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
    ok = major >= 9;
  }
  return ok;
}
template <typename... Exp, typename... Act>
static void launch_pdl(void (*k)(Exp...), dim3 grid, dim3 block, size_t smem, cudaStream_t st, Act&&... args) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid;
  cfg.blockDim = block;
  cfg.dynamicSmemBytes = smem;
  cfg.stream = st;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = pdl_ok() ? 1 : 0;
  cudaLaunchKernelEx(&cfg, k, std::forward<Act>(args)...);
}

struct MoeArgs {
  const void *x, *ids, *wts, *local_start_ptr;
  int local_start, expert_base, M, H, I, top_k, n_experts;
  const void *w13q, *w13s, *w13g, *w2q, *w2s, *w2g, *norm_w;
  void *meta, *active, *estart, *item_slot, *item_c0, *rtoken, *rweight, *pair_route, *inter, *hws, *yws, *yacc, *counters, *out;
  float eps;
};

template <int NG>
static void launch_gemms(const MoeArgs& a, int pairs, cudaStream_t stream) {
  const int max_items = (pairs < MAX_LOCAL ? pairs : MAX_LOCAL) + pairs / (NG * 8);
  gemm_kernel<4, NG, true><<<max_grid(max_items, 4), 128, 0, stream>>>(
      (const uint4*)a.w13q, (const uint4*)a.w13s, (const float*)a.w13g, (const __nv_bfloat16*)a.x,
      (const int*)a.meta, (const int*)a.active, (const int*)a.estart, (const int*)a.item_slot,
      (const int*)a.item_c0, (const int*)a.rtoken, a.I, a.H,
      a.expert_base, (__nv_bfloat16*)a.inter, (float*)a.hws, nullptr, (int*)a.counters);
  // PDL: gemm2's routing reads and first weight stages overlap gemm1's tail.
  launch_pdl(gemm_kernel<2, NG, false>, dim3(max_grid(max_items, 2)), dim3(64), 0, stream,
      (const uint4*)a.w2q, (const uint4*)a.w2s, (const float*)a.w2g, (const __nv_bfloat16*)a.inter,
      (const int*)a.meta, (const int*)a.active, (const int*)a.estart, (const int*)a.item_slot,
      (const int*)a.item_c0, (const int*)a.rtoken, a.H, a.I,
      a.expert_base, (__nv_bfloat16*)nullptr, (float*)a.yws, (float*)a.yacc, (int*)nullptr);
}


// ---------------------------------------------------------------------------------------------
// Prefill-size GEMMs (XS): one work item = up to 64 routes of one expert, so each expert's weights are read
// once even at ~40-60 routes per expert. A CTA's 8 warps cover 128 gate + 128 up rows (or 256 down rows);
// the item's activations for a K step are staged once in shared memory (cp.async, in the same pipeline
// group as the warps' weight rings) and every warp reads its B fragments from there, so 64 routes cost
// 64 accumulator registers rather than 128 of activations. No split K (enough items at these sizes).
#ifndef XS_STAGES
#define XS_STAGES 5
#endif
#define XS_WARPS 8
#define XS_NG 8
#define XS_ROUTES (XS_NG * 8)
#define XS_TILES(ROWS) ((ROWS) / (XS_WARPS * 16))
#define XS_SMEM (XS_STAGES * (XS_WARPS * (4 * 32 * 16 + 2 * 32 * 4) + XS_ROUTES * 256))

// 16-byte chunk c (0-15) of activation row r within a 128-wide K step: swizzled so that a phase of 8 lanes
// (g in {2j, 2j+1}, q = 0..3, chunk 4q + i) touches 8 distinct bank groups.
__device__ __forceinline__ int xs_swz(int r, int c) { return c ^ (((c >> 3) & 1) << 1) ^ (r & 1); }

template <bool GATED>
__global__ void __launch_bounds__(XS_WARPS * 32) gemm_xs_kernel(
    const uint4* __restrict__ wq, const uint4* __restrict__ wsf, const float* __restrict__ gscale,
    const __nv_bfloat16* __restrict__ X, const int* __restrict__ meta, const int* __restrict__ active,
    const int* __restrict__ estart, const int* __restrict__ item_slot, const int* __restrict__ item_c0,
    const int* __restrict__ rtoken, int rows_out, int K, int expert_base, __nv_bfloat16* __restrict__ inter,
    float* __restrict__ ws) {
  constexpr int NWARPS = XS_WARPS, NG = XS_NG;
  const int ntile = GATED ? XS_TILES(rows_out) : XS_TILES(rows_out) / 2;
  const int nitems = meta[2];
  const int u = blockIdx.x;
  if (u >= nitems * ntile) return;
  const int item = u / ntile, tile = u % ntile;  // an item's CTAs adjacent: they share its activations in L2
  const int slot = item_slot[item];
  const int e = expert_base + active[slot];
  const int r0 = estart[slot] + item_c0[item];
  const int cnt = min(XS_ROUTES, estart[slot + 1] - r0);
  const int ng = (cnt + 7) / 8;

  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, q = lane & 3;
  const int total_rows = GATED ? 2 * rows_out : rows_out;
  int row_a, row_b;
  if (GATED) { row_a = (tile * NWARPS + warp) * 16; row_b = rows_out + row_a; }
  else { row_a = (tile * NWARPS + warp) * 32; row_b = row_a + 16; }

  const int nsteps = K / 128;
  const size_t ntiles = (size_t)total_rows / 16;
  const uint4* ta = wq + ((size_t)e * ntiles + row_a / 16) * nsteps * 64 + lane;
  const uint4* tb = wq + ((size_t)e * ntiles + row_b / 16) * nsteps * 64 + lane;
  const uint4* fsrc = wsf + ((size_t)e * ntiles + ((lane & 8) ? row_b : row_a) / 16) * nsteps * 8 + (lane & 7);
  const float post = gscale[e] * 256.0f;

  extern __shared__ __align__(16) uint4 xs_smem[];
  uint4 (*ring)[XS_STAGES][4][32] = reinterpret_cast<uint4 (*)[XS_STAGES][4][32]>(xs_smem);
  uint32_t (*sring)[XS_STAGES][2][32] =
      reinterpret_cast<uint32_t (*)[XS_STAGES][2][32]>(xs_smem + NWARPS * XS_STAGES * 4 * 32);
  uint4 (*xsh)[XS_ROUTES][16] = reinterpret_cast<uint4 (*)[XS_ROUTES][16]>(
      xs_smem + NWARPS * XS_STAGES * 4 * 32 + NWARPS * XS_STAGES * 2 * 32 / 4);

  // This thread's share of the activation rows: chunks j = threadIdx.x + 256 p of the 64 x 16 per step.
  const __nv_bfloat16* xsrc[4];
#pragma unroll
  for (int p = 0; p < 4; ++p) {
    const int j = threadIdx.x + p * NWARPS * 32, r = j >> 4;
    xsrc[p] = nullptr;
    if (r < cnt) xsrc[p] = X + (size_t)(GATED ? rtoken[r0 + r] : r0 + r) * K + (j & 15) * 8;
  }
  auto issue = [&](int kk, int st) {
    if (kk < nsteps) {
      cp_async16(&ring[warp][st][0][lane], ta + kk * 64);
      cp_async16(&ring[warp][st][1][lane], ta + kk * 64 + 32);
      cp_async16(&ring[warp][st][2][lane], tb + kk * 64);
      cp_async16(&ring[warp][st][3][lane], tb + kk * 64 + 32);
      if (lane < 16) cp_async16(&sring[warp][st][lane >> 3][(lane & 7) * 4], fsrc + kk * 8);
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        if (xsrc[p]) {
          const int j = threadIdx.x + p * NWARPS * 32, r = j >> 4;
          cp_async16(&xsh[st][r][xs_swz(r, j & 15)], xsrc[p] + kk * 128);
        }
      }
    }
    cp_commit();
  };

  float acc[NG][2][4];
#pragma unroll
  for (int G = 0; G < NG; ++G)
#pragma unroll
    for (int t = 0; t < 2; ++t)
#pragma unroll
      for (int i = 0; i < 4; ++i) acc[G][t][i] = 0.f;

#pragma unroll
  for (int st = 0; st < XS_STAGES - 1; ++st) issue(st, st);
  for (int kk = 0; kk < nsteps; ++kk) {
    const int st = kk % XS_STAGES;
    cp_wait<XS_STAGES - 2>();
    __syncthreads();  // this step's activation rows (copied by all threads) are in; the slot reused below is free
    const uint4 wa0 = ring[warp][st][0][lane], wa1 = ring[warp][st][1][lane];
    const uint4 wb0 = ring[warp][st][2][lane], wb1 = ring[warp][st][3][lane];
    const uint32_t sfa = sring[warp][st][0][lane], sfb = sring[warp][st][1][lane];
    issue(kk + XS_STAGES - 1, (kk + XS_STAGES - 1) % XS_STAGES);
    const uint32_t sa0lo = scale2(sfa & 0xFF), sa0hi = scale2((sfa >> 8) & 0xFF);
    const uint32_t sa1lo = scale2((sfa >> 16) & 0xFF), sa1hi = scale2(sfa >> 24);
    const uint32_t sb0lo = scale2(sfb & 0xFF), sb0hi = scale2((sfb >> 8) & 0xFF);
    const uint32_t sb1lo = scale2((sfb >> 16) & 0xFF), sb1hi = scale2(sfb >> 24);
    const uint32_t* A0 = reinterpret_cast<const uint32_t*>(&wa0);
    const uint32_t* A1 = reinterpret_cast<const uint32_t*>(&wa1);
    const uint32_t* B0 = reinterpret_cast<const uint32_t*>(&wb0);
    const uint32_t* B1 = reinterpret_cast<const uint32_t*>(&wb1);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      uint32_t ra0[4], ra1[4], rb0[4], rb1[4];
      decode4(A0[i], i < 2 ? sa0lo : sa0hi, ra0);
      decode4(A1[i], i < 2 ? sa1lo : sa1hi, ra1);
      decode4(B0[i], i < 2 ? sb0lo : sb0hi, rb0);
      decode4(B1[i], i < 2 ? sb1lo : sb1hi, rb1);
#pragma unroll
      for (int G = 0; G < NG; ++G) {
        if (G < ng) {
          const int r = G * 8 + g;
          const uint4 xv = xsh[st][r][xs_swz(r, q * 4 + i)];
          const uint32_t* xb = reinterpret_cast<const uint32_t*>(&xv);
          mma16816(acc[G][0], ra0[0], ra1[0], ra0[1], ra1[1], xb[0], xb[1]);
          mma16816(acc[G][0], ra0[2], ra1[2], ra0[3], ra1[3], xb[2], xb[3]);
          mma16816(acc[G][1], rb0[0], rb1[0], rb0[1], rb1[1], xb[0], xb[1]);
          mma16816(acc[G][1], rb0[2], rb1[2], rb0[3], rb1[3], xb[2], xb[3]);
        }
      }
    }
  }
  cp_wait<0>();

  // acc[G][t] = {(row g, col 2q), (g, 2q+1), (g+8, 2q), (g+8, 2q+1)} of tile t, columns routes G*8 + col.
#pragma unroll
  for (int G = 0; G < NG; ++G) {
    if (G >= ng) continue;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int rr = G * 8 + 2 * q + (j & 1);
      if (rr >= cnt) continue;
      const int route = r0 + rr;
      const int rowoff = g + (j >> 1) * 8;
      const float va = acc[G][0][j] * post, vb = acc[G][1][j] * post;
      if (GATED) {
        const float silu = va / (1.f + __expf(-va));
        inter[(size_t)route * rows_out + row_a + rowoff] = __float2bfloat16_rn(silu * vb);
      } else {
        float* y = ws + (size_t)route * rows_out;
        y[row_a + rowoff] = va;
        y[row_b + rowoff] = vb;
      }
    }
  }
}

static void launch_xs(const MoeArgs& a, int pairs, cudaStream_t stream) {
  static bool smem_set = false;  // once, on the first (eager) call
  if (!smem_set) {
    cudaFuncSetAttribute(gemm_xs_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, XS_SMEM);
    cudaFuncSetAttribute(gemm_xs_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, XS_SMEM);
    smem_set = true;
  }
  const int max_items = (pairs < MAX_LOCAL ? pairs : MAX_LOCAL) + pairs / XS_ROUTES;
  gemm_xs_kernel<true><<<max_items * XS_TILES(a.I), XS_WARPS * 32, XS_SMEM, stream>>>(
      (const uint4*)a.w13q, (const uint4*)a.w13s, (const float*)a.w13g, (const __nv_bfloat16*)a.x,
      (const int*)a.meta, (const int*)a.active, (const int*)a.estart, (const int*)a.item_slot,
      (const int*)a.item_c0, (const int*)a.rtoken, a.I, a.H, a.expert_base, (__nv_bfloat16*)a.inter, nullptr);
  gemm_xs_kernel<false><<<max_items * (XS_TILES(a.H) / 2), XS_WARPS * 32, XS_SMEM, stream>>>(
      (const uint4*)a.w2q, (const uint4*)a.w2s, (const float*)a.w2g, (const __nv_bfloat16*)a.inter,
      (const int*)a.meta, (const int*)a.active, (const int*)a.estart, (const int*)a.item_slot,
      (const int*)a.item_c0, (const int*)a.rtoken, a.H, a.I, a.expert_base, nullptr, (float*)a.yws);
}

#define NG_FOR(M) ((M) <= NG1_MAX_TOKENS ? 1 : 2)
#ifndef XS_MIN_TOKENS
#define XS_MIN_TOKENS 512  // prefill sizes only: at 128-256 tokens (verify) the 64-route items were 1.5-1.8x slower than
                           // 16-route items with split K (more CTAs beat reading each expert once)
#endif
#ifndef NG1_MAX_TOKENS
#define NG1_MAX_TOKENS 64
#endif

// phase 0: everything; 1: routing only; 2: the GEMMs and finalize (routing already done on this stream order).
void moe_launch(const MoeArgs& a, cudaStream_t stream, int phase) {
  const int pairs = a.M * a.top_k;
  const bool xs = a.M >= XS_MIN_TOKENS;  // prefill sizes: 64-route items, activations in shared memory
  if (phase != 2) route_kernel<<<1, 1024, 0, stream>>>(
      (const int*)a.ids, (const float*)a.wts, pairs, a.top_k, (const int*)a.local_start_ptr, a.local_start,
      a.n_experts, xs ? XS_ROUTES : NG_FOR(a.M) * 8, (int*)a.meta, (int*)a.active, (int*)a.estart,
      (int*)a.item_slot, (int*)a.item_c0, (int*)a.rtoken, (float*)a.rweight, (int*)a.pair_route);
  if (phase == 1) return;
  // Token groups of 8 per work item, held in registers.
  if (xs) launch_xs(a, pairs, stream);
  else if (NG_FOR(a.M) == 1) launch_gemms<1>(a, pairs, stream);
  else launch_gemms<2>(a, pairs, stream);
  launch_pdl(finalize_kernel, dim3(a.M), dim3(a.H / 8), 0, stream,
      (const float*)a.yws, (float*)a.yacc, (const int*)a.pair_route, (const float*)a.rweight, (const __nv_bfloat16*)a.norm_w,
      (const int*)a.meta, a.top_k, a.H, a.eps, (__nv_bfloat16*)a.out, xs);
}

// ---------------------------------------------------------------------------------------------
// One expert's tiled weights back to dense BF16 [rows, K] (row-major), value = e2m1 * block scale * gscale,
// for the prefill path's cuBLAS GEMMs. One thread per 32-bit word (8 codes).
__global__ void dequant_kernel(const uint32_t* __restrict__ wq, const uint8_t* __restrict__ wsf, float gscale,
                               int e, int rows, int K, __nv_bfloat16* __restrict__ out) {
  const int kwn = K / 8;
  const long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= (long)rows * kwn) return;
  const int r = (int)(idx / kwn), kw = (int)(idx % kwn);
  const int tile = r >> 4, half = (r >> 3) & 1, g = r & 7, step = kw >> 4, q = (kw >> 2) & 3, wd = kw & 3;
  const size_t nsteps = K / 128, ntiles = rows / 16;
  const size_t ts = ((size_t)e * ntiles + tile) * nsteps + step;  // (expert, tile, k step)
  const uint32_t w = wq[(((ts * 2 + half) * 8 + g) * 4 + q) * 4 + wd];  // tile_codes: [.., 2, 8, 4, 4]
  const int kb = kw >> 1, sq = (kb >> 1) & 3, b = kb & 1;
  const uint32_t sb = wsf[((ts * 8 + g) * 4 + sq) * 2 * 2 + half * 2 + b];  // tile_scales: [.., 8, 4, 2, 2]
  uint32_t v[4];
  decode4(w, scale2(sb), v);  // exact values * 2^-8
  const float post = gscale * 256.0f;
  uint4 o;
  uint32_t* op = reinterpret_cast<uint32_t*>(&o);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const __nv_bfloat162 p = *reinterpret_cast<const __nv_bfloat162*>(&v[j]);
    const __nv_bfloat162 s = __floats2bfloat162_rn(__low2float(p) * post, __high2float(p) * post);
    op[j] = *reinterpret_cast<const uint32_t*>(&s);
  }
  *reinterpret_cast<uint4*>(out + (size_t)r * K + (size_t)kw * 8) = o;
}

void dequant_launch(const void* wq, const void* wsf, float gscale, int e, int rows, int K, void* out, cudaStream_t st) {
  const long n = (long)rows * (K / 8);
  dequant_kernel<<<(unsigned)((n + 255) / 256), 256, 0, st>>>((const uint32_t*)wq, (const uint8_t*)wsf, gscale, e, rows,
                                                              K, (__nv_bfloat16*)out);
}
"""

MOE_CPP_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

struct MoeArgs {
  const void *x, *ids, *wts, *local_start_ptr;
  int local_start, expert_base, M, H, I, top_k, n_experts;
  const void *w13q, *w13s, *w13g, *w2q, *w2s, *w2g, *norm_w;
  void *meta, *active, *estart, *item_slot, *item_c0, *rtoken, *rweight, *pair_route, *inter, *hws, *yws, *yacc, *counters, *out;
  float eps;
};
void moe_launch(const MoeArgs& a, cudaStream_t stream, int phase);

void moe_forward(torch::Tensor x, torch::Tensor ids, torch::Tensor wts, c10::optional<torch::Tensor> local_start_t,
                 int64_t local_start, int64_t expert_base, std::vector<torch::Tensor> w, std::vector<torch::Tensor> ws,
                 torch::Tensor out, int64_t n_experts, int64_t d_expert, double eps, int64_t phase) {
  MoeArgs a;
  a.x = x.data_ptr(); a.ids = ids.data_ptr(); a.wts = wts.data_ptr();
  a.local_start_ptr = local_start_t.has_value() ? local_start_t->data_ptr() : nullptr;
  a.local_start = local_start; a.expert_base = expert_base;
  a.M = x.size(0); a.H = x.size(1); a.I = d_expert; a.top_k = ids.size(1); a.n_experts = n_experts;
  a.w13q = w[0].data_ptr(); a.w13s = w[1].data_ptr(); a.w13g = w[2].data_ptr();
  a.w2q = w[3].data_ptr(); a.w2s = w[4].data_ptr(); a.w2g = w[5].data_ptr(); a.norm_w = w[6].data_ptr();
  a.meta = ws[0].data_ptr(); a.active = ws[1].data_ptr(); a.estart = ws[2].data_ptr(); a.rtoken = ws[3].data_ptr();
  a.item_slot = ws[12].data_ptr(); a.item_c0 = ws[13].data_ptr();
  a.rweight = ws[4].data_ptr(); a.pair_route = ws[5].data_ptr(); a.inter = ws[6].data_ptr();
  a.hws = ws[7].data_ptr(); a.yws = ws[8].data_ptr(); a.yacc = ws[9].data_ptr(); a.counters = ws[10].data_ptr();
  a.out = out.data_ptr();
  a.eps = (float)eps;
  moe_launch(a, at::cuda::getCurrentCUDAStream(), (int)phase);
}

void dequant_launch(const void* wq, const void* wsf, float gscale, int e, int rows, int K, void* out, cudaStream_t st);

void dequant_expert(torch::Tensor wq, torch::Tensor wsf, double gscale, int64_t e, int64_t rows, int64_t K,
                    torch::Tensor out) {
  dequant_launch(wq.data_ptr(), wsf.data_ptr(), (float)gscale, (int)e, (int)rows, (int)K, out.data_ptr(),
                 at::cuda::getCurrentCUDAStream());
}
"""


_EXT = None


def _ext():
    global _EXT
    if _EXT is None:
        from torch.utils.cpp_extension import load_inline

        kw = {}
        if "no_implicit_headers" in inspect.signature(load_inline).parameters:
            kw["no_implicit_headers"] = True
        _EXT = load_inline(
            "muse_spark_okc_moe_ext",
            MOE_CPP_SRC,
            cuda_sources=MOE_CUDA_SRC,
            functions=["moe_forward", "dequant_expert"],
            extra_cuda_cflags=["-O3"],
            verbose=False,
            **kw,
        )
    return _EXT


def _triton_moe():
    from sglang.srt.layers.muse_spark import muse_spark_okc_prefill_moe

    return muse_spark_okc_prefill_moe


def enabled() -> bool:
    return os.environ.get("SGLANG_MUSE_OKC_MOE", "1") != "0"


def supports(*, hidden_size: int, intermediate_size: int, num_local_experts: int) -> bool:
    if not (enabled() and torch.cuda.is_available()):
        return False
    major, _ = torch.cuda.get_device_capability()
    return (
        major == 9
        and hidden_size == _KERNEL_H
        and intermediate_size == _KERNEL_I
        and num_local_experts == _LOCAL_EXPERTS
    )


# ---------------------------------------------------------------------------------------------
# Weight layout (see decode4 / tile_codes in the CUDA source).


def _repack_codes(packed: torch.Tensor) -> torch.Tensor:
    """uint8 [..., K/2] E2M1 (element 2i low nibble) -> int32 [..., K/8], each word's pair j of codes
    (c_2j, c_2j+1) placed so that one shift and mask give it as a BF16x2 (decode4). Lossless."""
    w = packed.contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    c = [(w >> (4 * i)) & 0xF for i in range(8)]
    mag_shift = [(6, 22), (3, 19), (0, 16), (9, 25)]
    sign_shift = [(15, 31), (14, 30), (13, 29), (12, 28)]
    out = torch.zeros_like(w)
    for j in range(4):
        lo, hi = c[2 * j], c[2 * j + 1]
        out |= (lo & 7) << mag_shift[j][0]
        out |= (hi & 7) << mag_shift[j][1]
        out |= (lo >> 3) << sign_shift[j][0]
        out |= (hi >> 3) << sign_shift[j][1]
    return torch.where(out >= 2**31, out - 2**32, out).to(torch.int32)


def _tile_codes(words: torch.Tensor) -> torch.Tensor:
    """int32 [rows, K/8] -> [rows/16, K/128, 2, 8, 4, 4]: per 16-row tile and 128-wide k step, rows g
    (then g + 8) of lane (g, q) holding that row's words [16 * step + 4q, +4)."""
    rows, kw = words.shape
    w = words.view(rows // 16, 2, 8, kw // 16, 4, 4)  # tile, half, g, step, q, word
    return w.permute(0, 3, 1, 2, 4, 5).contiguous()


def _tile_scales(sf: torch.Tensor) -> torch.Tensor:
    """uint8 [rows, K/16] -> [rows/16, K/128, 8, 4, 2, 2]: per 16-row tile and k step, lane (g, q) holds
    rows g and g + 8, blocks 2q and 2q + 1 of the step."""
    rows, kb = sf.shape
    v = sf.view(rows // 16, 2, 8, kb // 8, 4, 2)  # tile, half, g, step, q, b
    return v.permute(0, 3, 2, 4, 1, 5).contiguous()


@torch.no_grad()
def relayout_experts_(codes: torch.Tensor, scales: torch.Tensor) -> None:
    """In place, one expert at a time: codes uint8 [E, rows, K/2] and FP8 scales [E, rows, K/16] to the
    kernels' tiled layout (same storage, same bytes)."""
    sf8 = scales.view(torch.uint8)
    for e in range(codes.shape[0]):
        tiled = _tile_codes(_repack_codes(codes[e]))
        codes[e].view(-1).copy_(tiled.view(torch.uint8).view(-1))
        sf8[e].view(-1).copy_(_tile_scales(sf8[e]).view(-1))


# ---------------------------------------------------------------------------------------------
# Workspaces, shared by every MoE layer on a device (the layers run one after another on one stream).

_WORKSPACES: dict = {}
_TRITON_WARM: set = set()


def _post_expert_norm(y: torch.Tensor, *, weight: Optional[torch.Tensor], eps: float, weight_first: bool) -> torch.Tensor:
    """FP32 rows, the same math as the stock post-expert finalize kernel."""
    if weight is not None and weight_first:
        y = y * weight
        return y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + eps)
    y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + eps)
    return y if weight is None else y * weight


def _workspace(device: torch.device, I: int, H: int) -> dict:
    key = (device.index, I, H)
    ws = _WORKSPACES.get(key)
    if ws is None:
        routes = DECODE_MAX_TOKENS * 8
        split_routes = 512
        z = lambda *shape, dtype=torch.int32: torch.zeros(shape, dtype=dtype, device=device)
        ws = {
            "meta": z(4),
            "active": z(33),
            "estart": z(34),
            "rtoken": z(routes),
            "rweight": z(routes, dtype=torch.float32),
            "pair_route": z(routes),
            "inter": z(routes, I, dtype=torch.bfloat16),
            "hws": z(min(routes, split_routes), 2 * I, dtype=torch.float32),
            "yws": z(routes, H, dtype=torch.float32),
            "yacc": z(min(routes, split_routes), H, dtype=torch.float32),
            "counters": z((32 + routes // 8) * 64),
            "item_slot": z(32 + routes // 8),
            "item_c0": z(32 + routes // 8),
        }
        ws["list"] = [ws[k] for k in ("meta", "active", "estart", "rtoken", "rweight", "pair_route", "inter",
                                      "hws", "yws", "yacc", "counters", "meta", "item_slot", "item_c0")]
        _WORKSPACES[key] = ws
    return ws


def _prefill_workspace(ws: dict, routes: int, I: int, H: int) -> list:
    """Per-call route buffers for a whole prefill batch (the XS path), allocated where stock Marlin
    allocates its intermediate caches and of the same size, routes * (2 I + 4 H) bytes: BF16 [routes, I]
    activations and FP32 [routes, H] outputs, against Marlin's BF16 [routes, max(2 I, H)] and
    [routes, I]. One launch over the batch lets an expert's work items run back to back, so its weights
    come from HBM about once."""
    dev = ws["meta"].device
    e = lambda *shape, dtype=torch.int32: torch.empty(shape, dtype=dtype, device=dev)
    items = 32 + routes // 8
    return [ws["meta"], ws["active"], ws["estart"], e(routes), e(routes, dtype=torch.float32), e(routes),
            e(routes, I, dtype=torch.bfloat16), ws["hws"], e(routes, H, dtype=torch.float32), ws["yacc"],
            ws["counters"], ws["meta"], e(items), e(items)]


class OkcExperts:
    """One layer's experts in the kernels' layout, holding views of the layer's (re-laid) parameters."""

    def __init__(self, *, w13: torch.Tensor, w13_sf: torch.Tensor, w13_gs: torch.Tensor, w2: torch.Tensor,
                 w2_sf: torch.Tensor, w2_gs: torch.Tensor, local_start: int, num_experts: int) -> None:
        self.w13, self.w13_sf, self.w2, self.w2_sf = w13, w13_sf, w2, w2_sf
        self.w13_gs = w13_gs.float().contiguous()
        self.w2_gs = w2_gs.float().contiguous()
        self.w13_gs_host = self.w13_gs.tolist()
        self.w2_gs_host = self.w2_gs.tolist()
        self.local_start = local_start
        self.num_experts = num_experts
        self.E, rows13, half_h = w13.shape
        self.H = half_h * 2
        self.I = rows13 // 2
        _ext()
        _workspace(w13.device, self.I, self.H)
        self.use_triton = _triton_moe().supports(
            hidden_size=self.H, intermediate_size=self.I, num_local_experts=self.E
        )
        if self.use_triton and w13.device not in _TRITON_WARM:
            self._warm_triton()

    @classmethod
    @torch.no_grad()
    def from_layer(cls, layer, *, local_start: int, num_experts: int) -> "OkcExperts":
        """Re-lays the layer's checkpoint-layout parameters in place (gate_up_proj, down_proj and scales)."""
        w13, w2 = layer.gate_up_proj.data, layer.down_proj.data
        w13_sf, w2_sf = layer.gate_up_proj_weight_scale.data, layer.down_proj_weight_scale.data
        s13 = layer.gate_up_proj_weight_scale_2.data
        gate_gs = s13 if s13.dim() == 1 else s13[:, 0]
        # Stock Marlin's single gate/up global scale, held as BF16.
        w13_gs = gate_gs.to(torch.bfloat16).float()
        w2_gs = layer.down_proj_weight_scale_2.data.to(torch.bfloat16).float()
        relayout_experts_(w13, w13_sf)
        relayout_experts_(w2, w2_sf)
        torch.cuda.synchronize(w13.device)
        return cls(w13=w13, w13_sf=w13_sf, w13_gs=w13_gs, w2=w2, w2_sf=w2_sf, w2_gs=w2_gs,
                   local_start=local_start, num_experts=num_experts)

    def forward(self, x: torch.Tensor, topk_scores: torch.Tensor, topk_ids: torch.Tensor, *,
                norm_weight: Optional[torch.Tensor], eps: float, weight_first: bool) -> torch.Tensor:
        """x BF16 [M, H] (after the pre-expert norm), global topk_ids [M, k], topk_scores [M, k] ->
        sum over this GPU's experts of score * rmsnorm(expert(x) * norm_weight), BF16 [M, H]."""
        x = x.contiguous()
        ids = topk_ids.to(torch.int32).contiguous()
        wts = topk_scores.to(torch.float32).contiguous()
        # The CUDA finalize implements only the weight-first norm (the released checkpoint's form).
        if weight_first and norm_weight is not None:
            return self._forward_kernels(x, ids, wts, norm_weight=norm_weight.contiguous(), eps=eps)
        # Allocated inside the captured segment, so a breakable prefill graph keeps it in its pool.
        out = torch.empty(x.shape, dtype=torch.bfloat16, device=x.device)
        _forward_dequant_eager()(self, x, ids, wts, norm_weight, eps, weight_first, out)
        return out

    @torch.no_grad()
    def _warm_triton(self) -> None:
        """Compiles the Triton kernels now, so it never happens inside a CUDA graph capture."""
        dev = self.w13.device
        x = torch.zeros((TRITON_MIN_TOKENS, self.H), dtype=torch.bfloat16, device=dev)
        ids = torch.arange(TRITON_MIN_TOKENS * 8, dtype=torch.int32, device=dev).view(-1, 8) % self.num_experts
        wts = torch.ones(ids.shape, dtype=torch.float32, device=dev)
        norm = torch.ones((self.H,), dtype=torch.bfloat16, device=dev)
        _triton_moe().forward(self, x, ids, wts, norm, 1e-6, torch.empty_like(x))
        torch.cuda.synchronize(dev)
        _TRITON_WARM.add(dev)

    def _forward_dequant_into(self, x, ids, wts, norm_weight, eps, weight_first, out) -> None:
        self._forward_dequant(x, ids, wts, norm_weight=norm_weight, eps=eps, weight_first=weight_first, out=out)

    def _forward_kernels(self, x, ids, wts, *, norm_weight, eps):
        out = torch.empty(x.shape, dtype=torch.bfloat16, device=x.device)
        if self.use_triton and x.shape[0] >= TRITON_MIN_TOKENS:
            _triton_moe().forward(self, x, ids, wts, norm_weight, float(eps), out)
            return out
        ws = _workspace(x.device, self.I, self.H)
        wlist = [self.w13, self.w13_sf, self.w13_gs, self.w2, self.w2_sf, self.w2_gs, norm_weight]
        if x.shape[0] < DECODE_MAX_TOKENS:
            wsl = ws["list"]
        else:
            wsl = _prefill_workspace(ws, ids.numel(), self.I, self.H)
        # Device-side routing only (no host sync), so prefill CUDA graphs capture it.
        _ext().moe_forward(x, ids, wts, None, self.local_start, 0, wlist, wsl, out, self.num_experts, self.I,
                           float(eps), 0)
        return out

    def _dequant(self, *, gated: bool, e: int, buf: torch.Tensor) -> torch.Tensor:
        q, sf = (self.w13, self.w13_sf) if gated else (self.w2, self.w2_sf)
        rows, K = (2 * self.I, self.H) if gated else (self.H, self.I)
        gs = (self.w13_gs_host if gated else self.w2_gs_host)[e]
        out = buf[: rows * K].view(rows, K)
        _ext().dequant_expert(q, sf, gs, e, rows, K, out)
        return out

    def _forward_dequant(self, x, ids, wts, *, norm_weight, eps, weight_first, out) -> None:
        """Per-expert dequantize + cuBLAS; each route's output is normalized as the stock post-expert
        finalize does and accumulated in FP32 per expert, so no [M * top_k, H] buffer is needed."""
        M, k = ids.shape
        local = (ids.long() - self.local_start) % self.num_experts
        flat = torch.where(local < self.E, local, torch.full_like(local, self.E)).view(-1)
        order = torch.argsort(flat, stable=True)
        counts = torch.bincount(flat, minlength=self.E + 1)[: self.E].tolist()
        scores = wts.view(-1)
        weight = None if norm_weight is None else norm_weight.float()
        acc = torch.zeros((M, self.H), dtype=torch.float32, device=x.device)
        buf13 = torch.empty((2 * self.I * self.H,), dtype=torch.bfloat16, device=x.device)
        buf2 = torch.empty((self.H * self.I,), dtype=torch.bfloat16, device=x.device)
        start = 0
        for e, n in enumerate(counts):
            if n == 0:
                continue
            w13 = self._dequant(gated=True, e=e, buf=buf13)
            w2 = self._dequant(gated=False, e=e, buf=buf2)
            for c in range(start, start + n, _DEQUANT_ROUTE_CHUNK):
                pairs = order[c : min(c + _DEQUANT_ROUTE_CHUNK, start + n)]
                # A token routes to an expert at most once, so index_add_ sees no duplicate rows.
                tokens = pairs // k
                h = x.index_select(0, tokens) @ w13.t()
                act = (F.silu(h[:, : self.I].float()) * h[:, self.I :].float()).to(torch.bfloat16)
                y = _post_expert_norm((act @ w2.t()).float(), weight=weight, eps=eps, weight_first=weight_first)
                acc.index_add_(0, tokens, y * scores.index_select(0, pairs).unsqueeze(1))
            start += n
        out.copy_(acc)


@functools.cache
def _forward_dequant_eager():
    """The dequantize path syncs on the host (per-expert counts), so a breakable prefill CUDA graph
    runs it eagerly between captured segments; outside a capture the wrapper calls it directly."""
    from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import eager_on_graph

    @eager_on_graph
    def run(experts, x, ids, wts, norm_weight, eps, weight_first, out) -> None:
        experts._forward_dequant_into(x, ids, wts, norm_weight, eps, weight_first, out)

    return run
