// SPDX-License-Identifier: Apache-2.0 AND MIT
// SPDX-FileCopyrightText: Copyright 2026 alygg77; portions Copyright vjeux; Copyright (c) 2026 Nathen Fernandes
// Muse Spark Open MoE router GEMM for Hopper: logits[M, 256] (FP32) = x[M, 8192] (BF16) @ (hi + lo)^T, where
// hi + lo is the FP32 router weight split into two BF16 halves (FP32 accumulation).
//   rr_small: M <= 32, one cluster of 16 CTAs per 16 weight rows, split-K reduced through distributed shared memory.
//   rk:       M <= 256, TMA + wgmma split-K, partial tiles added into the cleared output.
//
// Derived from https://github.com/alygg77/okc-muse-spark-kernels (commit 6cae49a), muse_bf16_proj (SMALL_ROUTER_SRC,
// RK_SRC). Modified: rk's grid counter is 64-bit (the 32-bit one breaks after ~2e7 launches of one grid size);
// rr_small also takes 17..32 tokens; rk's stage count is a build option.
// Licensed under the Apache License, Version 2.0: http://www.apache.org/licenses/LICENSE-2.0
// rr_small (between the SPDX-SnippetBegin and SPDX-SnippetEnd lines below) is under the MIT License.
// Attribution notices from alygg77's NOTICE file (Apache License 2.0, section 4(d)), quoted:
//   Muse Spark Open Kernel Challenge (OKC) kernels - team alygg77
//   Copyright 2026 alygg77
//   1. vjeux/okc-2026 - https://github.com/vjeux/okc-2026 (commit f35a41e)
//      Copyright vjeux. Licensed under the Apache License, Version 2.0.
//   2. NathenFernandes/muse-bf16-proj - https://github.com/NathenFernandes/muse-bf16-proj
//      Copyright (c) 2026 Nathen Fernandes. Licensed under the MIT License.
#include <ATen/core/Tensor.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>

#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
// SPDX-SnippetBegin
// SPDX-SnippetCopyrightText: Copyright (c) 2026 Nathen Fernandes <https://github.com/NathenFernandes/muse-bf16-proj>
// SPDX-License-Identifier: MIT
// Adapted from NathenFernandes/muse-bf16-proj, through alygg77/okc-muse-spark-kernels (commit 6cae49a),
// kernels/muse_bf16_proj.py SMALL_ROUTER_SRC: the rr_* helpers, rr_small_kernel, rr_small_t and rr_small.
// Changes: rr_small also dispatches 17..24 and 25..32 tokens (MT = 3, 4); comments added.
//
// MIT License
//
// Copyright (c) 2026 Nathen Fernandes
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
#define RD __device__ __forceinline__
RD uint32_t rr_smem(const void* p) {
  return (uint32_t)__cvta_generic_to_shared(p);
}
RD void rr_init(uint32_t b, int n) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(b), "r"(n) : "memory");
}
RD void rr_expect(uint32_t b, int n) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(b), "r"(n) : "memory");
}
RD void rr_wait(uint32_t b, int ph) {
  asm volatile(
      "{ .reg .pred p; wait: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1; @!p bra wait; }" ::
          "r"(b),
      "r"(ph)
      : "memory");
}
RD uint32_t rr_map(uint32_t a, int r) {
  uint32_t b;
  asm("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(b) : "r"(a), "r"(r));
  return b;
}
RD void rr_push(uint32_t d, float4 v, uint32_t b) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1,%2,%3,%4}, [%5];" ::"r"(d),
               "f"(v.x),
               "f"(v.y),
               "f"(v.z),
               "f"(v.w),
               "r"(b)
               : "memory");
}
RD void rr_add(float4& a, float4 b) {
  a.x += b.x;
  a.y += b.y;
  a.z += b.z;
  a.w += b.w;
}

// ============================================================================ rr_small: router GEMM, m <= 32
// out[m, 256] (FP32) = x[m, 8192] (BF16) @ (hi + lo)^T, with the weight pre-packed host-side (wp) as per-lane mma.sync
// A fragments: for each 64-k unit and 16-row group, 8 int4 per lane (4 k16 steps x hi, lo).
// Grid 16 * S CTAs in clusters of S: cluster c owns weight rows 16 c .. 16 c + 15, CTA rank r of the cluster and warp
// w (WK warps) the 64-k unit r * WK + w (S * WK = 128 units = K). MT 8-token groups (m <= 8 MT; rows past m clamp to
// row m - 1 on load and are never stored). Each warp runs mma.sync
// m16n8k16 for hi and lo, the CTA sums its warps in shared memory (warp order), ranks 1..S-1 push their sums into rank
// 0's shared memory with st.async (one cluster mbarrier, expect_tx), and rank 0 adds the S partials in rank order and
// writes out: a fixed summation order, so the result is deterministic.
template <int MT, int S, int WK>
__global__ __launch_bounds__(WK * 32) void rr_small_kernel(const int4* wp, const __nv_bfloat16* x, float* out, int m) {
  constexpr int KU = 128 / S / WK, NI = MT * 32;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, rank = blockIdx.x % S, row = blockIdx.x / S * 16;
  const int gw = (rank * 16 + row / 16) * WK + warp;
  extern __shared__ __align__(16) unsigned char sm[];
  float4* recv = (float4*)sm;
  float4* part = recv + S * NI;
  const uint32_t rb = rr_smem(sm + (S + WK) * NI * 16);
  int4 w[KU][8];
  uint4 xx[KU][MT][2];
#pragma unroll
  for (int k = 0; k < KU; k++) {
#pragma unroll
    for (int j = 0; j < 8; j++) {
      const int4* p = wp + ((k * (16 * S * WK) + gw) * 8 + j) * 32 + lane;
      asm volatile("ld.global.nc.L1::no_allocate.v4.s32 {%0,%1,%2,%3}, [%4];"
                   : "=r"(w[k][j].x), "=r"(w[k][j].y), "=r"(w[k][j].z), "=r"(w[k][j].w)
                   : "l"(p));
    }
#pragma unroll
    for (int n = 0; n < MT; n++) {
      const __nv_bfloat16* p =
          x + min(n * 8 + (lane >> 2), m - 1) * 8192 + ((rank * WK + warp) * KU + k) * 64 + (lane & 3) * 16;
#pragma unroll
      for (int h = 0; h < 2; h++)
        asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(xx[k][n][h].x), "=r"(xx[k][n][h].y), "=r"(xx[k][n][h].z), "=r"(xx[k][n][h].w)
                     : "l"(p + h * 8));
    }
  }
  if (rank == 0 && tid == 0) {
    rr_init(rb, 1);
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  }
  if (rank == 0 && warp == 0) __syncwarp();
  if (rank == 0 && tid == 0) {
    rr_expect(rb, (S - 1) * NI * 16);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  float c[2][MT][4] = {};
#pragma unroll
  for (int k = 0; k < KU; k++) {
#pragma unroll
    for (int n = 0; n < MT; n++) {
      uint32_t b[8] = {
          xx[k][n][0].x,
          xx[k][n][0].y,
          xx[k][n][0].z,
          xx[k][n][0].w,
          xx[k][n][1].x,
          xx[k][n][1].y,
          xx[k][n][1].z,
          xx[k][n][1].w};
#pragma unroll
      for (int q = 0; q < 4; q++) {
#pragma unroll
        for (int h = 0; h < 2; h++) {
          const int4 a = w[k][q + h * 4];
          asm volatile(
              "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
              "{%0,%1,%2,%3};"
              : "+f"(c[h][n][0]), "+f"(c[h][n][1]), "+f"(c[h][n][2]), "+f"(c[h][n][3])
              : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b[2 * q]), "r"(b[2 * q + 1]));
        }
      }
    }
  }
#pragma unroll
  for (int n = 0; n < MT; n++)
    part[warp * NI + n * 32 + lane] =
        make_float4(c[0][n][0] + c[1][n][0], c[0][n][1] + c[1][n][1], c[0][n][2] + c[1][n][2], c[0][n][3] + c[1][n][3]);
  __syncthreads();
  asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
  for (int v = tid; v < NI; v += WK * 32) {
    float4 sum = make_float4(0, 0, 0, 0);
#pragma unroll
    for (int k = 0; k < WK; k++)
      rr_add(sum, part[k * NI + v]);
    if (rank == 0)
      recv[v] = sum;
    else
      rr_push(rr_map(rr_smem(recv + rank * NI + v), 0), sum, rr_map(rb, 0));
  }
  if (rank == 0) {
    __syncthreads();
    rr_wait(rb, 0);
    for (int v = tid; v < NI; v += WK * 32) {
      float4 sum = make_float4(0, 0, 0, 0);
#pragma unroll
      for (int s = 0; s < S; s++)
        rr_add(sum, recv[s * NI + v]);
      const int ln = v % 32, tok = (v / 32) * 8 + (ln & 3) * 2, wr = row + (ln >> 2);
      if (tok < m) {
        out[tok * 256 + wr] = sum.x;
        out[tok * 256 + wr + 8] = sum.z;
      }
      if (tok + 1 < m) {
        out[(tok + 1) * 256 + wr] = sum.y;
        out[(tok + 1) * 256 + wr + 8] = sum.w;
      }
    }
  }
}

template <int MT, int S, int WK>
int rr_small_t(int64_t w, int64_t x, int64_t out, int m, int64_t stream) {
  auto fn = rr_small_kernel<MT, S, WK>;
  constexpr int bytes = (S + WK) * MT * 512 + 16;
  static bool configured = false;
  if (!configured) {
    cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    cudaFuncSetAttribute(fn, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    configured = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(16 * S);
  cfg.blockDim = dim3(WK * 32);
  cfg.dynamicSmemBytes = bytes;
  cfg.stream = (cudaStream_t)stream;
  cudaLaunchAttribute at;
  at.id = cudaLaunchAttributeClusterDimension;
  at.val.clusterDim = {S, 1, 1};
  cfg.attrs = &at;
  cfg.numAttrs = 1;
  return (int)cudaLaunchKernelEx(&cfg, fn, (const int4*)w, (const __nv_bfloat16*)x, (float*)out, m);
}
// MT = 1..4 tiles of 8 tokens (mma n = 8): up to 32 tokens; longer batches run rk
int rr_small(int64_t w, int64_t x, int64_t out, int m, int64_t stream) {
  if (m <= 8) return rr_small_t<1, 16, 8>(w, x, out, m, stream);
  if (m <= 16) return rr_small_t<2, 16, 8>(w, x, out, m, stream);
  if (m <= 24) return rr_small_t<3, 16, 8>(w, x, out, m, stream);
  if (m <= 32) return rr_small_t<4, 16, 8>(w, x, out, m, stream);
  return -99;
}
// SPDX-SnippetEnd
// ============================================================================ rk: router GEMM, m 33..256 (sm_90)
// out[M, 256] (FP32) = x[M, 8192] (BF16) @ (hi + lo)[256, 8192]^T on router_cat = [hi | lo] [256, 16384] (BF16).
// CTA (192 threads) = 1 consumer warpgroup (SS-wgmma m64n64k16 on the hi tile, then the lo tile, of each 64-k block)
// + 1 producer warp (TMA, RK_QS-stage ring of 24 KB: hi 8 KB | lo 8 KB | x 8 KB, 128B swizzle) + 1 helper warp.
// Tile = 64 W rows x 64 tokens; split-K over S CTAs per tile (grid 4 x ntt x S <= 128: one CTA per SM, all resident).
// The host's split table covers ntt = 1..4 token tiles, so rk takes up to 256 tokens.
// Each CTA ADDS its partial tile into the FP32 output (smem-transposed, 16 B red.add.v4.f32): the reduction is
// ORDER-DEPENDENT (run-to-run differences at FP32 rounding level, inside the router tolerance). The output is
// cleared inside the kernel: every CTA's helper warp reads the grid counter of this grid size (generation =
// value / grid: earlier launches' counts are complete and this CTA has not counted yet), clears its slice of out,
// counts it (release), waits (acquire, 2 s limit -> trap) until every CTA has counted, and releases the consumers'
// adds through a CTA mbarrier. Monotonic counters (one per token-tile count = per grid size): no host reset.
#ifndef RK_QS
#define RK_QS 6
#endif
__device__ __forceinline__ uint64_t rk_desc(uint32_t addr) {  // K-major tile, 128 B rows, 128B swizzle, SBO 1024
  return (uint64_t)((addr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)64 << 32) | (1ull << 62);
}
__device__ __forceinline__ void rk_mbar_init(uint32_t bar, uint32_t cnt) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(cnt));
}
__device__ __forceinline__ void rk_mbar_expect(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void rk_mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void rk_mbar_wait(uint32_t bar, uint32_t ph) {
  asm volatile(
      "{\n.reg .pred P1;\nRKW_%=:\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n@!P1 bra RKW_%=;\n}\n" ::"r"(
          bar),
      "r"(ph)
      : "memory");
}
__device__ __forceinline__ void rk_tma2d(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];" ::
          "r"(dst),
      "l"(map),
      "r"(bar),
      "r"(c0),
      "r"(c1)
      : "memory");
}
// the accumulator operands of row j of the 4 x 8 accumulator array d
#define RK_ACC(j) \
  "+f"(d[j][0]), "+f"(d[j][1]), "+f"(d[j][2]), "+f"(d[j][3]), "+f"(d[j][4]), "+f"(d[j][5]), "+f"(d[j][6]), "+f"(d[j][7])
__device__ __forceinline__ void rk_wgmma(float d[4][8], uint64_t da, uint64_t db) {
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, "
      "%13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, %33, 1, 1, "
      "1, 0, 0;\n"
      : RK_ACC(0), RK_ACC(1), RK_ACC(2), RK_ACC(3)
      : "l"(da), "l"(db));
}

__global__ void __launch_bounds__(192, 1) rk_kernel(
    const __grid_constant__ CUtensorMap mapW,
    const __grid_constant__ CUtensorMap mapX,
    float* __restrict__ out,
    int M,
    int S,
    int ntt,
    unsigned long long* __restrict__ zcnt) {
  constexpr int BM = 64, BN = 64, NJ = 4, QS = RK_QS;
  constexpr int W_BYTES = 2 * BM * 128, ST = W_BYTES + BN * 128;
  extern __shared__ __align__(1024) unsigned char rk_smem[];
  const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(rk_smem);
  const uint32_t sbase = (sraw + 1023u) & ~1023u;
  const uint32_t fullb = sbase + QS * ST, emptyb = fullb + 8 * QS, zbar = emptyb + 8 * QS;
  const int rt = blockIdx.x & 3, tt = (blockIdx.x >> 2) % ntt, sp = (blockIdx.x >> 2) / ntt;
  const int kb0 = (sp * 128) / S, nk = ((sp + 1) * 128) / S - kb0;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];" ::"l"(&mapW) : "memory");
    asm volatile("prefetch.tensormap [%0];" ::"l"(&mapX) : "memory");
    for (int i = 0; i < QS; ++i) {
      rk_mbar_init(fullb + 8 * i, 1);
      rk_mbar_init(emptyb + 8 * i, 1);
    }
    rk_mbar_init(zbar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (warp == 5) {  // helper: clear this CTA's slice of out, count it, wait for every slice, release the adds
    unsigned long long target = 0;
    if (lane == 0) {
      unsigned long long v;
      asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(zcnt) : "memory");
      target = (v / gridDim.x + 1) * gridDim.x;
    }
    const int n4 = M * 64;  // float4s in out
    const int per = (n4 + (int)gridDim.x - 1) / (int)gridDim.x;
    const int z0 = blockIdx.x * per, z1 = min(n4, z0 + per);
    for (int i = z0 + lane; i < z1; i += 32)
      reinterpret_cast<float4*>(out)[i] = make_float4(0.f, 0.f, 0.f, 0.f);
    __syncwarp();
    if (lane == 0) {
      asm volatile("red.release.gpu.global.add.u64 [%0], 1;" ::"l"(zcnt) : "memory");
      unsigned long long t0, t1;
      asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
      for (;;) {
        unsigned long long v;
        asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(zcnt) : "memory");
        if (v >= target) break;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1));
        if (t1 - t0 > 2000000000ull) __trap();  // 2 s: a clear that never lands is a bug, never a slow node
        __nanosleep(128);
      }
      rk_mbar_arrive(zbar);
    }
    return;
  }
  if (warp == 4) {  // producer
    if (lane == 0) {
      for (int i = 0; i < nk; ++i) {
        const int s = i % QS;
        if (i >= QS) rk_mbar_wait(emptyb + 8 * s, ((i / QS) - 1) & 1);
        const uint32_t fb = fullb + 8 * s, st = sbase + s * ST;
        rk_mbar_expect(fb, ST);
        const int kb = kb0 + i;
        rk_tma2d(st, &mapW, fb, kb * 64, rt * BM);
        rk_tma2d(st + BM * 128, &mapW, fb, 8192 + kb * 64, rt * BM);
        rk_tma2d(st + W_BYTES, &mapX, fb, kb * 64, tt * BN);
      }
    }
    return;
  }
  // consumer warpgroup
  float d[NJ][8];
#pragma unroll
  for (int j = 0; j < NJ; ++j)
#pragma unroll
    for (int e = 0; e < 8; ++e)
      d[j][e] = 0.f;
  for (int i = 0; i < nk; ++i) {
    const int s = i % QS;
    rk_mbar_wait(fullb + 8 * s, (i / QS) & 1);
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
    const uint32_t a = sbase + s * ST, b = a + W_BYTES;
#pragma unroll
    for (int k16 = 0; k16 < 4; ++k16) {
      rk_wgmma(d, rk_desc(a + 32 * k16), rk_desc(b + 32 * k16));
      rk_wgmma(d, rk_desc(a + BM * 128 + 32 * k16), rk_desc(b + 32 * k16));
    }
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
    if (i > 0 && tid == 0) rk_mbar_arrive(emptyb + 8 * ((i - 1) % QS));  // stage i-1's wgmmas are done
  }
  asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
#pragma unroll
  for (int j = 0; j < NJ; ++j)
#pragma unroll
    for (int e = 0; e < 8; ++e)
      asm volatile("" : "+f"(d[j][e])::"memory");
  // partial tile -> shared memory [token][row] (the ring is idle: every stage was waited for), then 16 B adds
  constexpr int TP = 68;
  float* T = reinterpret_cast<float*>(rk_smem + (sbase - sraw));
  const int rl = (tid >> 5) * 16 + ((tid & 31) >> 2);
#pragma unroll
  for (int j = 0; j < NJ; ++j)
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int cl = j * 16 + h * 8 + (tid & 3) * 2;
      T[cl * TP + rl] = d[j][4 * h];
      T[cl * TP + rl + 8] = d[j][4 * h + 2];
      T[(cl + 1) * TP + rl] = d[j][4 * h + 1];
      T[(cl + 1) * TP + rl + 8] = d[j][4 * h + 3];
    }
  asm volatile("bar.sync 1, 128;" ::: "memory");
  rk_mbar_wait(zbar, 0);  // every CTA's slice of out is clear (acquired by the helper warp)
  for (int idx = tid; idx < BN * 16; idx += 128) {
    const int tk = idx >> 4, qd = idx & 15;
    const int c = tt * BN + tk;
    if (c < M) {
      const float4 v = *reinterpret_cast<const float4*>(T + tk * TP + qd * 4);
      asm volatile(
          "red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};" ::"l"(out + (size_t)c * 256 + rt * BM + qd * 4),
          "f"(v.x),
          "f"(v.y),
          "f"(v.z),
          "f"(v.w)
          : "memory");
    }
  }
}
static PFN_cuTensorMapEncodeTiled_v12000 rk_encode() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult qr;
    void* p = nullptr;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &p, cudaEnableDefault, &qr);
    TORCH_CHECK(p != nullptr, "rk: cuTensorMapEncodeTiled not found");
    fn = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(p);
  }
  return fn;
}
static CUtensorMap rk_map(const void* ptr, uint64_t rows, uint64_t cols) {
  CUtensorMap m;
  cuuint64_t dims[2] = {cols, rows};
  cuuint64_t strides[1] = {cols * 2};
  cuuint32_t box[2] = {64, 64};
  cuuint32_t estr[2] = {1, 1};
  CUresult r = rk_encode()(
      &m,
      CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
      2,
      const_cast<void*>(ptr),
      dims,
      strides,
      box,
      estr,
      CU_TENSOR_MAP_INTERLEAVE_NONE,
      CU_TENSOR_MAP_SWIZZLE_128B,
      CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "rk: cuTensorMapEncodeTiled failed: ", (int)r);
  return m;
}
void rk(at::Tensor Wc, at::Tensor x, at::Tensor out, int64_t S, at::Tensor zc) {
  const int M = x.size(0);
  TORCH_CHECK(Wc.size(0) == 256 && Wc.size(1) == 16384 && x.size(1) == 8192 && M >= 1 && M <= 256, "rk: shape");
  const int ntt = (M + 63) / 64;
  const int grid = 4 * ntt * (int)S;
  static int nsm = 0;
  if (!nsm) {
    int dev = 0;
    C10_CUDA_CHECK(cudaGetDevice(&dev));
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev));
  }
  TORCH_CHECK(
      grid <= nsm, "rk: grid ", grid, " exceeds the SM count ", nsm, " (every CTA must be resident: one per SM)");
  const CUtensorMap mw = rk_map(Wc.data_ptr(), 256, 16384), mx = rk_map(x.data_ptr(), M, 8192);
  const int smem = 1024 + RK_QS * 24576 + 8 * (2 * RK_QS + 1) + 64;
  static bool attr = false;
  if (!attr) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(rk_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    attr = true;
  }
  rk_kernel<<<grid, 192, smem, at::cuda::getCurrentCUDAStream()>>>(
      mw,
      mx,
      out.data_ptr<float>(),
      M,
      (int)S,
      ntt,
      reinterpret_cast<unsigned long long*>(zc.data_ptr<int64_t>()) + ntt);
  C10_CUDA_CHECK(cudaGetLastError());
}
