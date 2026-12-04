# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""NVFP4 (W4A16) routed experts for Muse Spark on Hopper.

The Marlin fallback runs Muse Spark's NVFP4 experts on SM90, where there are no
FP4 tensor cores. This module replaces it with two paths that share one
weight layout, packed once after loading:

* decode / verify (few tokens): a warp-streaming kernel that dequantizes the
  E2M1 weights in registers and feeds BF16 ``mma.sync``. Each warp owns one
  16x2-row tile pair and one slice of K, so all SMs stream weights even when
  only a handful of experts are active.
* prefill (many tokens): a fused grouped GEMM on ``wgmma``. Routed tokens
  are sorted by expert; each CTA dequantizes a 128-row weight tile straight
  into wgmma register fragments (BF16 weights never reach memory) while the
  gathered tokens stream through shared memory. The gate/up GEMM applies
  silu(gate) * up in its epilogue, so no gate/up intermediate is stored.

Numerics follow the Marlin path: BF16 activations, FP32 accumulation, one
global scale per expert for gate and up (the gate column; the post-expert
RMSNorm cancels the per-expert up/gate ratio exactly, as for Marlin), BF16
intermediate, and the post-expert norm + weighted top-k sum in FP32.
"""

from __future__ import annotations

import logging
import os
from typing import Optional

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

TOP_K = 8
K_DIM = 4096  # the kernel is specialized for H = I = 4096 (Muse Spark's expert shape)
MAX_LOCAL_EXPERTS = 32
# At or below: the warp-streaming kernel (it re-reads each expert's weights once per 8-32 routed tokens). Above:
# the fused wgmma grouped GEMM (128-token tiles). H200 crossover.
DECODE_MAX_TOKENS = 896

_CUDA_SRC = r"""
#include <cuda.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <type_traits>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

#define DEV __device__ __forceinline__
constexpr int K = 4096;
constexpr int CH = K / 64;          // 64-k chunks
__device__ __nv_bfloat16 g_zero_row[K];   // zero-initialized: the operand of empty token slots

DEV uint32_t bmul(uint32_t a, uint32_t b) {   // bf16x2 a * b (+ -0 keeps the product exact)
  uint32_t d;
  asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(0x80008000u));
  return d;
}

// 4 fp8 e4m3 block scales -> bf16x2 (s, s) * 2^100, exact.
DEV void scales4(uint32_t S, uint32_t d[4]) {
  uint32_t h01 = __byte_perm(S, 0, 0x1404), h23 = __byte_perm(S, 0, 0x3424);
  uint32_t r01 = ((h01 >> 4) & 0x07F007F0u) | (h01 & 0x80008000u);
  uint32_t r23 = ((h23 >> 4) & 0x07F007F0u) | (h23 & 0x80008000u);
  const uint32_t P110 = 0x76807680u;
  r01 = bmul(bmul(r01, P110), P110);
  r23 = bmul(bmul(r23, P110), P110);
  d[0] = __byte_perm(r01, 0, 0x1010); d[1] = __byte_perm(r01, 0, 0x3232);
  d[2] = __byte_perm(r23, 0, 0x1010); d[3] = __byte_perm(r23, 0, 0x3232);
}

// One packed word -> 4 bf16x2 registers (e2m1 * 2^-126). Bit layout per 16-bit half (m, e0, e1, sign):
// v0 at (6, 7, 8, 15), v1 at (3, 4, 5, 12), v2 at (9, 10, 11, 13), v3 at (0, 1, 2, 14).
DEV void deq4(uint32_t q, uint32_t v[4], uint32_t r3) {
  v[0] = q & 0x81C081C0u;
  v[1] = (q << 3) & 0x81C081C0u;
  v[2] = (__umulhi(q, r3) & 0x01C001C0u) | ((q << 2) & 0x80008000u);
  v[3] = ((q << 6) & 0x01C001C0u) | ((q << 1) & 0x80008000u);
}

DEV void mma(float c[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

DEV uint4 ldg_stream(const uint4* p) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
DEV uint32_t ldg_stream1(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}
DEV uint4 ld_cg4(const void* p) {
  uint4 v;
  asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}

DEV void cp16(uint32_t dst, const void* src, bool valid) {   // zero-fills when !valid
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(valid ? 16 : 0) : "memory");
}
DEV void cp4(uint32_t dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"(dst), "l"(src) : "memory");
}
DEV void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> DEV void cp_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }
// MODE 0: gate/up (tile pair = gate rows 16t.. and up rows I+16t..) -> inter [P, K] bf16 = silu(g) * u.
// MODE 1: down (tile pair = rows 32t.. and 32t+16..) -> y [P, K] bf16 (FP32 accumulate, one rounding).
// Weights and global scales are indexed by LOCAL expert; e0 only maps routed ids to local slots (in align).
template <int MODE, int NT8, int S, int D>
__global__ void __launch_bounds__(256, NT8 <= 3 ? 2 : 1)   // 2 CTAs/SM: memory parallelism beats register room
moe_ws(const uint4* __restrict__ W, const uint32_t* __restrict__ Sc, const float* __restrict__ gs,
       const int* __restrict__ cnt, const int* __restrict__ plist, int P,
       const __nv_bfloat16* __restrict__ X, __nv_bfloat16* __restrict__ out,
       float* __restrict__ part, int* __restrict__ ctr, uint32_t r3) {
  constexpr int TILES = MODE == 0 ? 256 : 128;
  constexpr int CPS = CH / S;
  constexpr int NTOK = 8 * NT8;
  constexpr int NC = NT8 == 1 ? 2 : 1;   // a second accumulator set only where registers are plentiful
  static_assert(CPS % D == 0, "steps per task must be a multiple of the prefetch depth");
  __shared__ int s_le[32], s_cnt[32], s_uu[33], s_ub[33], s_na;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int g = lane >> 2, q = lane & 3;
  if (warp == 0) {
    const int c = cnt[lane];
    const unsigned m = __ballot_sync(0xffffffffu, c > 0);
    const int r = __popc(m & ((1u << lane) - 1));
    const int np = (c + NTOK - 1) / NTOK;
    int u = c > 0 ? np * TILES : 0;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) { const int v = __shfl_up_sync(0xffffffffu, u, o); if (lane >= o) u += v; }
    if (c > 0) { s_le[r] = lane; s_cnt[r] = c; s_uu[r + 1] = u; s_ub[r + 1] = u * S; }
    if (lane == 0) { s_ub[0] = 0; s_uu[0] = 0; s_na = __popc(m); }
  }
  __syncthreads();
  const int total = s_ub[s_na];
  const int nwt = gridDim.x * 8;
  for (int task = blockIdx.x * 8 + warp; task < total; task += nwt) {
    int slot = 0;
    while (s_ub[slot + 1] <= task) ++slot;
    int rem = task - s_ub[slot];
    const int tile = rem % TILES; rem /= TILES;
    const int ks = rem % S;
    const int pass = rem / S;
    const int le = s_le[slot], c = s_cnt[slot];
    const long e = le;
    const float gsc = gs[e] * 67108864.0f;   // * 2^26 undoes the exponent offsets of deq4 / scales4
    const __nv_bfloat16* xr[NT8];
#pragma unroll
    for (int n = 0; n < NT8; ++n) {
      const int r = pass * NTOK + n * 8 + g;
      const int pr = r < c ? plist[le * P + r] : -1;
      // empty token slots read a static zero row: the loads stay unconditional (no per-chunk predication / zeroing)
      xr[n] = (pr >= 0 ? X + (long)(MODE == 0 ? (pr >> 3) : pr) * K : g_zero_row) + ks * CPS * 64 + 16 * q;
    }
    const long wb0 = ((e * TILES + tile) * CH + ks * CPS);
    const uint4* wp = W + wb0 * 64 + lane;
    const uint32_t* sp = Sc + wb0 * 32 + lane;
    float acc[2][NC][NT8][4];
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
      for (int h = 0; h < NC; ++h)
#pragma unroll
        for (int n = 0; n < NT8; ++n)
#pragma unroll
          for (int r = 0; r < 4; ++r) acc[a][h][n][r] = 0.f;
    uint4 wa[D], wb[D], xa[NT8], xb[NT8];
    uint32_t sc[D];
    auto loadw = [&](int u, int i) {
      wa[u] = ldg_stream(wp + i * 64);
      wb[u] = ldg_stream(wp + i * 64 + 32);
      sc[u] = ldg_stream1(sp + i * 32);
    };
    // NG = token groups that hold tokens in this pass (compile-time): a pass with <= 8 tokens runs a copy of the
    // loop without the empty group's token loads and MMAs
    auto stream = [&](auto ng_tag) {
    constexpr int NG = decltype(ng_tag)::value;
    auto loadx = [&](int i) {
#pragma unroll
      for (int n = 0; n < NG; ++n) {
        xa[n] = __ldg(reinterpret_cast<const uint4*>(xr[n] + i * 64));
        xb[n] = __ldg(reinterpret_cast<const uint4*>(xr[n] + i * 64 + 8));
      }
    };
#pragma unroll
    for (int u = 0; u < D; ++u) loadw(u, u);
    loadx(0);
    for (int i0 = 0; i0 < CPS; i0 += D) {
#pragma unroll
      for (int u = 0; u < D; ++u) {
        uint32_t d[4];
        scales4(sc[u], d);
        const uint32_t qa[4] = {wa[u].x, wa[u].y, wa[u].z, wa[u].w};
        const uint32_t qb[4] = {wb[u].x, wb[u].y, wb[u].z, wb[u].w};
        uint4 xav[NT8], xbv[NT8];
#pragma unroll
        for (int n = 0; n < NG; ++n) { xav[n] = xa[n]; xbv[n] = xb[n]; }
        if (i0 + u + D < CPS) loadw(u, i0 + u + D);
        if (i0 + u + 1 < CPS) loadx(i0 + u + 1);
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          uint32_t v[4], A[4], B[4];
          deq4(qa[s], v, r3);
          A[0] = bmul(v[0], d[0]); A[1] = bmul(v[1], d[1]); A[2] = bmul(v[2], d[0]); A[3] = bmul(v[3], d[1]);
          deq4(qb[s], v, r3);
          B[0] = bmul(v[0], d[2]); B[1] = bmul(v[1], d[3]); B[2] = bmul(v[2], d[2]); B[3] = bmul(v[3], d[3]);
#pragma unroll
          for (int n = 0; n < NG; ++n) {
            uint32_t b0, b1;
            if (s == 0) { b0 = xav[n].x; b1 = xav[n].y; }
            else if (s == 1) { b0 = xav[n].z; b1 = xav[n].w; }
            else if (s == 2) { b0 = xbv[n].x; b1 = xbv[n].y; }
            else { b0 = xbv[n].z; b1 = xbv[n].w; }
            mma(acc[0][s % NC][n], A, b0, b1);
            mma(acc[1][s % NC][n], B, b0, b1);
          }
        }
      }
    }
    };
    const int ngr = (min(NTOK, c - pass * NTOK) + 7) / 8;   // token groups with tokens in this pass
    if constexpr (NT8 == 1) {
      stream(std::integral_constant<int, 1>{});
    } else {
      if (ngr <= 1) stream(std::integral_constant<int, 1>{});
      else if (ngr == 2 || NT8 == 2) stream(std::integral_constant<int, 2>{});
      else if (ngr == 3 || NT8 == 3) stream(std::integral_constant<int, (NT8 < 3 ? 2 : 3)>{});
      else stream(std::integral_constant<int, NT8>{});
    }    float f[2][NT8][4];
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
      for (int n = 0; n < NT8; ++n)
#pragma unroll
        for (int r = 0; r < 4; ++r) {
          float v = acc[a][0][n][r];
#pragma unroll
          for (int h = 1; h < NC; ++h) v += acc[a][h][n][r];
          f[a][n][r] = v;
        }
    if (S > 1) {   // split K: partials to global; the last arriving warp sums all S in a fixed order (deterministic)
      const int unit = s_uu[slot] + pass * TILES + tile;
      float4* pp = reinterpret_cast<float4*>(part) + ((long)unit * S + ks) * (2 * NT8 * 32) + lane;
#pragma unroll
      for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int n = 0; n < NT8; ++n) pp[(a * NT8 + n) * 32] = make_float4(f[a][n][0], f[a][n][1], f[a][n][2], f[a][n][3]);
      __threadfence();
      __syncwarp();
      int old = 0;
      if (lane == 0) old = atomicAdd(ctr + unit, 1);
      old = __shfl_sync(0xffffffffu, old, 0);
      if (old != S - 1) continue;
      __threadfence();
      const float4* p0 = reinterpret_cast<const float4*>(part) + (long)unit * S * (2 * NT8 * 32) + lane;
#pragma unroll
      for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int n = 0; n < NT8; ++n) {
          float4 t = make_float4(0.f, 0.f, 0.f, 0.f);
          for (int k2 = 0; k2 < S; ++k2) {
            const uint4 u4 = ld_cg4(p0 + (long)k2 * (2 * NT8 * 32) + (a * NT8 + n) * 32);
            t.x += __uint_as_float(u4.x); t.y += __uint_as_float(u4.y); t.z += __uint_as_float(u4.z); t.w += __uint_as_float(u4.w);
          }
          f[a][n][0] = t.x; f[a][n][1] = t.y; f[a][n][2] = t.z; f[a][n][3] = t.w;
        }
      if (lane == 0) ctr[unit] = 0;        // ready for the next call
    }
    // epilogue: f[a][n][0,1] = (row g, tokens 2q, 2q+1), f[a][n][2,3] = (row g+8, ...)
#pragma unroll
    for (int n = 0; n < NT8; ++n) {
      int pairs[2];
#pragma unroll
      for (int jj = 0; jj < 2; ++jj) {
        const int r = pass * NTOK + n * 8 + 2 * q + jj;
        pairs[jj] = r < c ? plist[le * P + r] : -1;
      }
#pragma unroll
      for (int jj = 0; jj < 2; ++jj)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int ri = 2 * h + jj;
          if (pairs[jj] < 0) continue;
          if (MODE == 0) {
            const int col = 16 * tile + g + 8 * h;
            // Round gate/up to BF16 first, as the grouped-GEMM path (and Marlin) do before silu_and_mul.
            const float gt = __bfloat162float(__float2bfloat16(f[0][n][ri] * gsc));
            const float up = __bfloat162float(__float2bfloat16(f[1][n][ri] * gsc));
            out[(long)pairs[jj] * K + col] = __float2bfloat16(gt / (1.f + __expf(-gt)) * up);
          } else {
#pragma unroll
            for (int a = 0; a < 2; ++a) {
              const int col = 32 * tile + 16 * a + g + 8 * h;
              out[(long)pairs[jj] * K + col] = __float2bfloat16(f[a][n][ri] * gsc);
            }
          }
        }
    }
  }
}

// ------------------------------------------------------------------------------------------------------------------
// Fused grouped GEMM for prefill (Hopper wgmma, weights as the register A operand). A CTA computes out^T for a tile of
// 128 weight rows x NT routed tokens of one expert: FP4 weights are dequantized straight into wgmma A fragments (they
// never touch shared memory) while TMA streams the expert-sorted token rows through a 5-stage ring as the B operand
// (full / empty mbarriers per stage, no CTA-wide barrier in the main loop).
// Inside every 64-k chunk the token operand follows the packed weights' k order (kperm), so the tokens are gathered
// k-permuted and the gate/up epilogue writes act already permuted for the down GEMM: a reordering of the reduction.
// MODE 0: B = xs (sorted, permuted tokens), epilogue act = silu(bf16 gate) * bf16 up -> act [P, 4096] (k-permuted).
// MODE 1: B = act, epilogue y = bf16(acc * global scale) -> y [pair, 4096].
DEV void mbar_init(uint32_t a, int n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(a), "r"(n) : "memory"); }
DEV void mbar_expect(uint32_t a, int bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(a), "r"(bytes) : "memory");
}
DEV void mbar_arrive(uint32_t a) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(a) : "memory"); }
DEV void mbar_wait(uint32_t a, int parity) {
  uint32_t done = 0;
  while (!done)
    asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(done) : "r"(a), "r"(parity) : "memory");
}
DEV void tma_rows(uint32_t dst, const CUtensorMap* map, int col, int row, uint32_t mbar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
               :: "r"(dst), "l"(map), "r"(col), "r"(row), "r"(mbar) : "memory");
}
DEV void fence_async() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
DEV void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DEV void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
DEV void wg_wait0() { asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory"); }
DEV void wg_wait1() { asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory"); }
// K-major operand with 128 B swizzle: row n is 128 B (64 bf16), its 16 B chunk c sits at chunk c ^ (n & 7)
DEV uint64_t sdesc(uint32_t saddr) {                 // SWIZZLE_128B descriptor: SBO = 1 KB (8-row atom), LBO unused
  return (uint64_t)((saddr & 0x3FFFF) >> 4) | (1ull << 16) | ((uint64_t)(1024 >> 4) << 32) | (1ull << 62);
}
@WGMMA_RS@
// chunk position P (0..63) holds actual k 16 ((l & 7) >> 1) + 4 (P >> 4) + 2 (l >> 3) + (l & 1), l = P & 15: wgmma
// step s = P >> 4 then lines up with packed word s, whose lane q holds k 16 q + 4 s .. 16 q + 4 s + 3
DEV int kperm(int P) { const int l = P & 15; return 16 * ((l & 7) >> 1) + 4 * (P >> 4) + 2 * (l >> 3) + (l & 1); }

// ring depth (token tiles + raw weights)
template <int NT> constexpr int fr_stages() { return 5; }
constexpr int FR_RAW = 4096 + 1024;                   // per stage: one uint4 + one scale word per thread
constexpr int FR_SROW = 136;                          // epilogue staging row (bf16), padded against bank conflicts
template <int NT> constexpr int fr_smem() { return fr_stages<NT>() * (NT * 128 + FR_RAW + 16) + 1024; }

template <int MODE, int NT>
__global__ void __launch_bounds__(256, 2)   // two CTAs/SM hide each other's prologue/epilogue
fr_gemm(const uint4* __restrict__ W, const uint32_t* __restrict__ Sc, const float* __restrict__ gs,
        const __grid_constant__ CUtensorMap tmap, const long* __restrict__ order, const int* __restrict__ start,
        const int* __restrict__ cnt, const int* __restrict__ pstart, int nloc, __nv_bfloat16* __restrict__ out,
        uint32_t r3) {
  constexpr int TILES = MODE == 0 ? 256 : 128, NACC = NT / 2, TOK = NT * 128;
  constexpr int FR_STAGES = fr_stages<NT>(), PD = FR_STAGES - 2;   // prefetch distance
  extern __shared__ uint8_t smem[];
  const int bn = blockIdx.x, mb = blockIdx.y;
  const int tid = threadIdx.x, lane = tid & 31, wg = tid >> 7, w = (tid >> 5) & 3;
  const int g = lane >> 2, q = lane & 3;
  // token block -> expert (pstart: per-expert start of its NT-padded blocks; pstart[nloc] = total)
  const int row0 = mb * NT;
  if (row0 >= pstart[nloc]) return;
  int e = 0;
  for (int i = 1; i < nloc; ++i) e = row0 >= pstart[i] ? i : e;
  const int t_lo = row0 - pstart[e];
  const int ntok = min(NT, cnt[e] - t_lo);
  if (ntok <= 0) return;
  const int cbase = start[e] + t_lo;                 // compact (expert-sorted) index of this block's token 0
  const uint32_t s_raw = (uint32_t)__cvta_generic_to_shared(smem);
  const uint32_t sbase = (s_raw + 1023) & ~1023u;    // swizzle atoms: 1 KB aligned
  const uint32_t sT0 = sbase, sR0 = sbase + FR_STAGES * TOK;
  const uint32_t full0 = sR0 + FR_STAGES * FR_RAW, empty0 = full0 + FR_STAGES * 8;   // mbarriers, one pair per stage
  if (tid == 0) {
    for (int i = 0; i < FR_STAGES; ++i) { mbar_init(full0 + 8 * i, 1); mbar_init(empty0 + 8 * i, 2); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();

  // weights: warp w of warpgroup wg -> tile p = 2 wg + w / 2, half ab = w % 2 = A rows 16 w .. 16 w + 15
  const int p = 2 * wg + (w >> 1), ab = w & 1;
  const long wtile = (long)e * TILES + bn * 4 + p;
  const uint4* wsrc = W + wtile * CH * 64 + 32 * ab + lane;
  const uint32_t* ssrc = Sc + wtile * CH * 32 + lane;
  auto load = [&](int ch) {
    const int st = ch % FR_STAGES;
    if (tid == 0) {   // token tile: rows cbase .. cbase + NT - 1 (past ntok: ignored / zero-filled), k chunk ch
      if (ch >= FR_STAGES) mbar_wait(empty0 + 8 * st, (ch / FR_STAGES - 1) & 1);   // both warpgroups released it
      mbar_expect(full0 + 8 * st, TOK);
      tma_rows(sT0 + st * TOK, &tmap, ch * 64, cbase, full0 + 8 * st);
    }
    const uint32_t r = sR0 + st * FR_RAW;            // raw slots are private to this thread
    cp16(r + tid * 16, wsrc + ch * 64, true);
    cp4(r + 4096 + tid * 4, ssrc + ch * 32);
  };
  auto frag = [&](int ch, uint32_t (&a)[4][4]) {     // FP4 -> wgmma A fragments (rows g, g + 8; k step s = word s)
    const uint32_t r = sR0 + (ch % FR_STAGES) * FR_RAW;
    uint32_t qv[4], sv;
    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(qv[0]), "=r"(qv[1]), "=r"(qv[2]), "=r"(qv[3]) : "r"(r + tid * 16));
    asm volatile("ld.shared.u32 %0, [%1];" : "=r"(sv) : "r"(r + 4096 + tid * 4));
    uint32_t d[4];
    scales4(sv, d);
    const uint32_t dlo = d[2 * ab], dhi = d[2 * ab + 1];
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      uint32_t v[4];
      deq4(qv[s], v, r3);
      a[s][0] = bmul(v[0], dlo); a[s][1] = bmul(v[1], dhi); a[s][2] = bmul(v[2], dlo); a[s][3] = bmul(v[3], dhi);
    }
  };

  float acc[NACC];
#pragma unroll
  for (int i = 0; i < NACC; ++i) acc[i] = 0.f;
  uint32_t fa[4][4], fb[4][4];                       // A fragments, double-buffered (one wgmma group stays in flight)
#pragma unroll
  for (int ch = 0; ch < PD; ++ch) { load(ch); cp_commit(); }
  // Chunk ch + PD goes into ring slot (ch - 2) % FR_STAGES once both warpgroups released chunk ch - 2 (each arrives on the
  // stage's empty barrier after wait_group 1 retires that chunk's wgmma).
  auto step = [&](int ch, uint32_t (&a)[4][4]) {
    const int st = ch % FR_STAGES;
    cp_wait<PD - 1>();                               // this thread's raw weights for chunk ch have landed
    frag(ch, a);
    mbar_wait(full0 + 8 * st, (ch / FR_STAGES) & 1); // token tile ch has landed
    wg_fence();
    const uint32_t tb = sT0 + st * TOK;
#pragma unroll
    for (int s = 0; s < 4; ++s) wg_rs<NT>(acc, a[s], sdesc(tb + s * 32));
    wg_commit();
    if (ch + PD < CH) load(ch + PD);
    cp_commit();
    wg_wait1();
    if (ch >= 1 && (tid & 127) == 0) mbar_arrive(empty0 + 8 * ((ch - 1) % FR_STAGES));
  };
  for (int ch = 0; ch < CH; ch += 2) {
    step(ch, fa);
    step(ch + 1, fb);
  }
  wg_wait0();
  __syncthreads();                                   // the ring is reused as the epilogue staging tile

  // stage bf16(acc * global scale) as S[token][weight row]; acc[4 j + i] = (row 16 w + g + 8 (i / 2), token 8 j + 2 q + i % 2)
  __nv_bfloat16* S = reinterpret_cast<__nv_bfloat16*>(smem + (sbase - s_raw));
  const float gsc = gs[e] * 67108864.0f;
#pragma unroll
  for (int j = 0; j < NT / 8; ++j)
#pragma unroll
    for (int i = 0; i < 4; ++i)
      S[(8 * j + 2 * q + (i & 1)) * FR_SROW + 64 * wg + 16 * w + g + 8 * (i >> 1)] = __float2bfloat16(acc[4 * j + i] * gsc);
  __syncthreads();
  constexpr int TPR = 256 / NT;                      // threads per token row
  const int t = tid / TPR, part = tid % TPR;
  if (t >= ntok) return;
  const __nv_bfloat16* srow = S + t * FR_SROW;
  if (MODE == 0) {
    // feature f (0..63) of this CTA: gate = row 32 (f / 16) + f % 16, up = that + 16; act position P holds kperm(P)
    constexpr int NP = 64 / TPR;
    uint32_t o[NP / 2];
#pragma unroll
    for (int u = 0; u < NP; u += 2) {
      float r2[2];
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        const int f = kperm(part * NP + u + c);
        const float gt = __bfloat162float(srow[32 * (f >> 4) + (f & 15)]);
        const float up = __bfloat162float(srow[32 * (f >> 4) + 16 + (f & 15)]);
        r2[c] = gt / (1.f + __expf(-gt)) * up;
      }
      __nv_bfloat162 h = __floats2bfloat162_rn(r2[0], r2[1]);
      o[u / 2] = *reinterpret_cast<uint32_t*>(&h);
    }
    uint4* dst = reinterpret_cast<uint4*>(out + (long)(cbase + t) * K + 64 * bn + part * NP);
#pragma unroll
    for (int v = 0; v < NP / 8; ++v) dst[v] = make_uint4(o[4 * v], o[4 * v + 1], o[4 * v + 2], o[4 * v + 3]);
  } else {
    constexpr int NC = 128 / TPR;
    const uint4* src = reinterpret_cast<const uint4*>(srow + part * NC);
    // y goes straight to the routed pair's own row (pair = token * 8 + slot), so the combine needs no inverse map
    uint4* dst = reinterpret_cast<uint4*>(out + order[cbase + t] * K + 128 * bn + part * NC);
#pragma unroll
    for (int v = 0; v < NC / 8; ++v) dst[v] = src[v];
  }
}

typedef CUresult (*TmapEncodeFn)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*,
                                 const cuuint64_t*, const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave,
                                 CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);

// TMA descriptor for a [rows, 4096] BF16 token matrix: boxes of NT rows x 64 k, 128 B swizzle (the wgmma B layout)
CUtensorMap token_map(const torch::Tensor& B, int nt) {
  static TmapEncodeFn encode = nullptr;
  if (!encode) {
    cudaDriverEntryPointQueryResult q;
    TORCH_CHECK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", reinterpret_cast<void**>(&encode), 12000,
                                                 cudaEnableDefault, &q) == cudaSuccess && encode,
                "cuTensorMapEncodeTiled unavailable");
  }
  TORCH_CHECK(B.is_contiguous() && B.size(1) == K && B.scalar_type() == at::kBFloat16, "token matrix must be [rows, 4096] bf16");
  CUtensorMap m;
  const cuuint64_t dims[2] = {(cuuint64_t)K, (cuuint64_t)B.size(0)};
  const cuuint64_t strides[1] = {(cuuint64_t)K * 2};
  const cuuint32_t box[2] = {64, (cuuint32_t)nt}, elem[2] = {1, 1};
  TORCH_CHECK(encode(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, B.data_ptr(), dims, strides, box, elem,
                     CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                     CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS, "token tensor map encode failed");
  return m;
}

template <int MODE, int NT>
void fr_launch(const torch::Tensor& W, const torch::Tensor& Sc, const torch::Tensor& gs, const torch::Tensor& B,
               const torch::Tensor& order, const torch::Tensor& start, const torch::Tensor& cnt,
               const torch::Tensor& pstart, int64_t nloc, int64_t mblocks, torch::Tensor& out) {
  auto kern = fr_gemm<MODE, NT>;
  static bool attr = false;
  if (!attr) { cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, fr_smem<NT>()); attr = true; }
  kern<<<dim3((MODE == 0 ? 256 : 128) / 4, mblocks), 256, fr_smem<NT>(), at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const uint4*>(W.data_ptr()), reinterpret_cast<const uint32_t*>(Sc.data_ptr()),
      gs.data_ptr<float>(), token_map(B, NT), order.data_ptr<int64_t>(),
      start.data_ptr<int>(), cnt.data_ptr<int>(), pstart.data_ptr<int>(), (int)nloc,
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), 1u << 29);
  const cudaError_t err = cudaGetLastError();
  TORCH_CHECK(err == cudaSuccess, "fr_gemm launch failed: ", cudaGetErrorString(err));
}

void fr_gemm_launch(int64_t mode, int64_t nt, torch::Tensor W, torch::Tensor Sc, torch::Tensor gs, torch::Tensor B,
                    torch::Tensor order, torch::Tensor start, torch::Tensor cnt, torch::Tensor pstart, int64_t nloc,
                    int64_t mblocks, torch::Tensor out) {
  if (mode == 0 && nt == 128) fr_launch<0, 128>(W, Sc, gs, B, order, start, cnt, pstart, nloc, mblocks, out);
  else if (mode == 0 && nt == 64) fr_launch<0, 64>(W, Sc, gs, B, order, start, cnt, pstart, nloc, mblocks, out);
  else if (mode == 0 && nt == 32) fr_launch<0, 32>(W, Sc, gs, B, order, start, cnt, pstart, nloc, mblocks, out);
  else if (mode == 1 && nt == 128) fr_launch<1, 128>(W, Sc, gs, B, order, start, cnt, pstart, nloc, mblocks, out);
  else if (mode == 1 && nt == 64) fr_launch<1, 64>(W, Sc, gs, B, order, start, cnt, pstart, nloc, mblocks, out);
  else if (mode == 1 && nt == 32) fr_launch<1, 32>(W, Sc, gs, B, order, start, cnt, pstart, nloc, mblocks, out);
  else TORCH_CHECK(false, "fr_gemm: unsupported tile");
}

template <int MODE, int NT8, int S, int D>
void launch(torch::Tensor W, torch::Tensor Sc, torch::Tensor gs, torch::Tensor cnt, torch::Tensor plist, int64_t P,
            torch::Tensor X, torch::Tensor out, torch::Tensor part, torch::Tensor ctr, int64_t nsm) {
  auto kern = moe_ws<MODE, NT8, S, D>;
  static int occ = -1;
  if (occ < 0) { cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, kern, 256, 0); if (occ < 1) occ = 1; }
  kern<<<nsm * occ, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const uint4*>(W.data_ptr()), reinterpret_cast<const uint32_t*>(Sc.data_ptr()),
      gs.data_ptr<float>(), cnt.data_ptr<int>(), plist.data_ptr<int>(), (int)P,
      reinterpret_cast<const __nv_bfloat16*>(X.data_ptr()), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
      part.data_ptr<float>(), ctr.data_ptr<int>(), 1u << 29);
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "moe_ws launch failed");
}

#define CFGS1(X, M) X(M, 1, 1, 4) X(M, 1, 2, 4) X(M, 1, 4, 2) X(M, 2, 1, 4) X(M, 2, 2, 4) X(M, 3, 1, 4) X(M, 3, 2, 4) X(M, 4, 1, 4)
#define CFGS(X) CFGS1(X, 0) CFGS1(X, 1)

void moe_ws_launch(int64_t mode, int64_t nt8, int64_t s, int64_t d, torch::Tensor W, torch::Tensor Sc, torch::Tensor gs,
                   torch::Tensor cnt, torch::Tensor plist, int64_t P, torch::Tensor X, torch::Tensor out,
                   torch::Tensor part, torch::Tensor ctr, int64_t nsm) {
#define DISPATCH(M_, NT_, S_, D_) \
  if (mode == M_ && nt8 == NT_ && s == S_ && d == D_) { launch<M_, NT_, S_, D_>(W, Sc, gs, cnt, plist, P, X, out, part, ctr, nsm); return; }
  CFGS(DISPATCH)
  TORCH_CHECK(false, "moe_ws: unsupported config");
}

"""

_CPP_SRC = (
    "void moe_ws_launch(int64_t mode, int64_t nt8, int64_t s, int64_t d, torch::Tensor W, torch::Tensor Sc, "
    "torch::Tensor gs, torch::Tensor cnt, torch::Tensor plist, int64_t P, torch::Tensor X, torch::Tensor out, "
    "torch::Tensor part, torch::Tensor ctr, int64_t nsm);\n"
    "void fr_gemm_launch(int64_t mode, int64_t nt, torch::Tensor W, torch::Tensor Sc, torch::Tensor gs, "
    "torch::Tensor B, torch::Tensor order, torch::Tensor start, torch::Tensor cnt, torch::Tensor pstart, "
    "int64_t nloc, int64_t mblocks, torch::Tensor out);"
)

def _wgmma_rs_src() -> str:
    """wg_rs<N>: D[64 x N] += A[64 x 16] (bf16 registers) * B[N x 16]^T (K-major smem descriptor), for N = 32, 64, 128."""
    src = ["template <int N> DEV void wg_rs(float* d, const uint32_t a[4], uint64_t db);\n"]
    for n in (32, 64, 128):
        na = n // 2
        regs = ",".join(f"%{i}" for i in range(na))
        outs = ", ".join(f'"+f"(d[{i}])' for i in range(na))
        src.append(
            f"template <> DEV void wg_rs<{n}>(float* d, const uint32_t a[4], uint64_t db) {{\n"
            f'  asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, 1, 0;\\n"\n'
            f'    "wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, '
            f'{{%{na},%{na + 1},%{na + 2},%{na + 3}}}, %{na + 4}, p, 1, 1, 0;\\n}}\\n"\n'
            f"    : {outs}\n"
            f'    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db));\n}}\n'
        )
    return "".join(src)


_EXT = None


def _ext():
    global _EXT
    if _EXT is None:
        from torch.utils.cpp_extension import load_inline

        _EXT = load_inline(
            name="sglang_muse_spark_fp4_hopper_moe",
            cpp_sources=_CPP_SRC,
            cuda_sources=_CUDA_SRC.replace("@WGMMA_RS@", _wgmma_rs_src()),
            functions=["moe_ws_launch", "fr_gemm_launch"],
            extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"],
            verbose=False,
        )
    return _EXT


def hopper_fp4_moe_supported(
    hidden_size: int, intermediate_size: int, num_local_experts: int, top_k: int
) -> bool:
    """Whether this path can serve the layer; the caller falls back to Marlin otherwise."""
    if os.environ.get("SGLANG_MUSE_SPARK_HOPPER_FP4_MOE", "1") == "0":
        return False
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        return False
    return (
        hidden_size == K_DIM
        and intermediate_size == K_DIM
        and 0 < num_local_experts <= MAX_LOCAL_EXPERTS
        and top_k == TOP_K
    )


# ----------------------------------------------------------------------------- weight packing


def _pack(w: torch.Tensor, sf: torch.Tensor, rows: torch.Tensor):
    """w uint8 [E, N, K/2] (low nibble = even k), sf fp8 [E, N, K/16], rows long [T, 2, 16] (the two 16-row
    tiles each warp task owns) -> W int32 [E, T, CH, 2, 32, 4], S uint8 [E, T, CH, 32, 4].
    Lane (g, q), chunk ch, step s, mma k-slot -> k = 64 ch + 16 q + 4 s + idx; nibble bit positions as in deq4."""
    E, N, KB = w.shape
    K = KB * 2
    T = rows.shape[0]
    CH = K // 64
    w_out = torch.empty((E, T, CH, 2, 32, 4), dtype=torch.int32, device=w.device)
    s_out = torch.empty((E, T, CH, 32, 4), dtype=torch.uint8, device=w.device)
    rflat = rows.reshape(-1)
    sfu = sf.view(torch.uint8)
    for e in range(E):
        b = w[e][rflat].to(torch.int32)
        nib = torch.stack((b & 15, b >> 4), dim=-1).reshape(T, 2, 2, 8, CH, 4, 4, 4)  # t, ab, h, g, ch, q, s, idx
        word = torch.zeros((T, 2, 8, CH, 4, 4), dtype=torch.int32, device=w.device)
        for h, il, ih, pos in (
            (0, 0, 1, (6, 7, 8, 15)),
            (1, 0, 1, (3, 4, 5, 12)),
            (0, 2, 3, (9, 10, 11, 13)),
            (1, 2, 3, (0, 1, 2, 14)),
        ):
            for idx, off in ((il, 0), (ih, 16)):
                v = nib[:, :, h, :, :, :, :, idx]
                for bit in range(4):
                    word |= ((v >> bit) & 1) << (pos[bit] + off)
        w_out[e] = word.permute(0, 3, 1, 2, 4, 5).reshape(T, CH, 2, 32, 4)
        s8 = sfu[e][rflat].reshape(T, 2, 2, 8, CH, 4)  # t, ab, h, g, ch, q
        s_out[e] = s8.permute(0, 4, 3, 5, 1, 2).reshape(T, CH, 32, 4)
        del b, nib, word, s8
    return w_out, s_out


def pack_hopper_fp4_experts(
    w13: torch.Tensor,
    w13_sf: torch.Tensor,
    w13_gs: torch.Tensor,
    w2: torch.Tensor,
    w2_sf: torch.Tensor,
    w2_gs: torch.Tensor,
) -> dict:
    """Repack one layer's local NVFP4 experts (checkpoint layout, gate rows then up rows) losslessly.

    ``w13_gs`` may be [E] or [E, 2] (gate, up); like the Marlin path, the gate column scales both halves.
    """
    dev = w13.device
    E, n2, kb = w13.shape
    inter = n2 // 2
    hidden = w2.shape[1]
    assert kb * 2 == K_DIM and inter == K_DIM and hidden == K_DIM, (w13.shape, w2.shape)
    t = torch.arange(inter // 16, device=dev)
    r16 = torch.arange(16, device=dev)
    rows13 = torch.stack((16 * t[:, None] + r16, inter + 16 * t[:, None] + r16), dim=1)
    t2 = torch.arange(hidden // 32, device=dev)
    rows2 = torch.stack((32 * t2[:, None] + r16, 32 * t2[:, None] + 16 + r16), dim=1)
    W13, S13 = _pack(w13, w13_sf, rows13)
    W2, S2 = _pack(w2, w2_sf, rows2)
    gs13 = w13_gs.float()
    if gs13.dim() == 2:
        gs13 = gs13[:, 0]
    return {
        "W13": W13,
        "S13": S13,
        "gs13": gs13.contiguous(),
        "W2": W2,
        "S2": S2,
        "gs2": w2_gs.float().reshape(E).contiguous(),
        "kperm": _kperm_index(dev),  # built here, outside any CUDA-graph capture
        "num_local_experts": E,
    }


# ----------------------------------------------------------------------------- small Triton helpers


@triton.jit
def _align_kernel(ids_ptr, cnt_ptr, list_ptr, P, e0, NLOC, PP: tl.constexpr):
    """Program le: the (token * 8 + slot) pairs routed to local expert le, in order, and their count."""
    le = tl.program_id(0)
    offs = tl.arange(0, PP)
    valid = offs < P
    ids = tl.load(ids_ptr + offs, mask=valid, other=-1)
    m = (ids == e0 + le) & valid & (le < NLOC)
    pos = tl.cumsum(m.to(tl.int32), 0) - 1
    tl.store(list_ptr + le * P + pos, offs, mask=m)
    tl.store(cnt_ptr + le, tl.sum(m.to(tl.int32), 0))


@triton.jit
def _norm_weighted_sum_kernel(
    ids_ptr, tw_ptr, y_ptr, nw_ptr, out_ptr, e0, NLOC, EPS,
    H: tl.constexpr, WEIGHT_FIRST: tl.constexpr,
):
    """out[t] = sum over local slots s of tw[t, s] * rms_norm(y[t * 8 + s]) with the post-expert norm weight.
    All 8 expert rows of the token are loaded at once (one memory round trip); non-local slots contribute 0."""
    t = tl.program_id(0)
    offs = tl.arange(0, H)
    pair = t * 8 + tl.arange(0, 8)
    ide = tl.load(ids_ptr + pair)
    local = (ide >= e0) & (ide < e0 + NLOC)
    v = tl.load(y_ptr + pair.to(tl.int64)[:, None] * H + offs[None, :], mask=local[:, None], other=0.0).to(tl.float32)
    w = tl.load(nw_ptr + offs).to(tl.float32)[None, :]
    if WEIGHT_FIRST:
        v = v * w
        v = v * tl.rsqrt(tl.sum(v * v, 1) / H + EPS)[:, None]
    else:
        v = v * tl.rsqrt(tl.sum(v * v, 1) / H + EPS)[:, None] * w
    tw = tl.load(tw_ptr + pair, mask=local, other=0.0)
    tl.store(out_ptr + t.to(tl.int64) * H + offs, tl.sum(v * tw[:, None], 0).to(tl.bfloat16))


@triton.jit
def _norm_weighted_sum_loop_kernel(
    ids_ptr, tw_ptr, y_ptr, nw_ptr, out_ptr, e0, NLOC, EPS,
    H: tl.constexpr, WEIGHT_FIRST: tl.constexpr,
):
    """Same as _norm_weighted_sum_kernel, one expert row at a time (fewer registers: better for many tokens)."""
    t = tl.program_id(0)
    offs = tl.arange(0, H)
    w = tl.load(nw_ptr + offs).to(tl.float32)
    acc = tl.zeros((H,), tl.float32)
    for s in tl.static_range(8):
        pair = t * 8 + s
        ide = tl.load(ids_ptr + pair)
        if (ide >= e0) & (ide < e0 + NLOC):
            v = tl.load(y_ptr + pair.to(tl.int64) * H + offs).to(tl.float32)
            if WEIGHT_FIRST:
                v = v * w
                v = v * tl.rsqrt(tl.sum(v * v, 0) / H + EPS)
            else:
                v = v * tl.rsqrt(tl.sum(v * v, 0) / H + EPS) * w
            acc += tl.load(tw_ptr + pair) * v
    tl.store(out_ptr + t.to(tl.int64) * H + offs, acc.to(tl.bfloat16))


def _combine(ids, tw, y, norm_w, e0, nloc, eps, weight_first):
    """Post-expert RMSNorm + weighted top-k sum over the local experts; y is indexed by (token, slot) pair."""
    num_tokens, hidden = ids.shape[0], y.shape[1]
    out = torch.empty((num_tokens, hidden), dtype=torch.bfloat16, device=y.device)
    if num_tokens <= 256:  # all 8 rows of a token in one round trip
        _norm_weighted_sum_kernel[(num_tokens,)](
            ids, tw, y, norm_w, out, e0, nloc, eps, H=hidden, WEIGHT_FIRST=weight_first, num_warps=16
        )
    else:
        _norm_weighted_sum_loop_kernel[(num_tokens,)](
            ids, tw, y, norm_w, out, e0, nloc, eps, H=hidden, WEIGHT_FIRST=weight_first, num_warps=8
        )
    return out

# ----------------------------------------------------------------------------- forward


_CTR = {}


def _counters(device) -> torch.Tensor:
    """Split-K arrival counters; every kernel resets the ones it used, so one buffer serves all layers."""
    buf = _CTR.get(device)
    if buf is None:
        buf = torch.zeros(1 << 19, dtype=torch.int32, device=device)
        _CTR[device] = buf
    return buf


def _decode_cfg(num_tokens: int):
    """(tokens per pass / 8, K splits, prefetch depth) for gate/up and down; tuned on H200."""
    if num_tokens <= 1:
        return (1, 2, 4), (1, 4, 2)
    if num_tokens <= 8:
        return (1, 1, 4), (1, 2, 4)
    if num_tokens <= 32:
        return (2, 1, 4), (2, 2, 4)
    if num_tokens <= 64:
        return (1, 1, 4), (1, 2, 4)
    if num_tokens <= 160:
        return (2, 1, 4), (4, 1, 4)
    if num_tokens <= 384:
        return (3, 1, 4), (3, 1, 4)
    return (3, 1, 4), (3, 2, 4)


def _forward_decode(packed, x, ids, tw, e0, nloc, norm_w, eps, weight_first):
    ext = _ext()
    num_tokens, hidden = x.shape
    P = num_tokens * TOP_K
    dev = x.device
    nsm = torch.cuda.get_device_properties(dev).multi_processor_count
    ctr = _counters(dev)
    cnt = torch.empty(MAX_LOCAL_EXPERTS, dtype=torch.int32, device=dev)
    plist = torch.empty((MAX_LOCAL_EXPERTS, P), dtype=torch.int32, device=dev)
    _align_kernel[(MAX_LOCAL_EXPERTS,)](
        ids, cnt, plist, P, e0, nloc, PP=triton.next_power_of_2(P), num_warps=4
    )
    inter = torch.empty((P, K_DIM), dtype=torch.bfloat16, device=dev)
    y = torch.empty((P, hidden), dtype=torch.bfloat16, device=dev)
    cfg1, cfg2 = _decode_cfg(num_tokens)
    for mode, (nt, s, d), W, S, gs, src, dst, ctr_off, tiles in (
        (0, cfg1, packed["W13"], packed["S13"], packed["gs13"], x, inter, 0, 256),
        (1, cfg2, packed["W2"], packed["S2"], packed["gs2"], inter, y, 1 << 18, 128),
    ):
        units = (P // (8 * nt) + MAX_LOCAL_EXPERTS) * tiles
        part = torch.empty(
            (units * s * 2 * nt * 32 * 4 if s > 1 else 4,), dtype=torch.float32, device=dev
        )
        ext.moe_ws_launch(mode, nt, s, d, W, S, gs, cnt, plist, P, src, dst, part, ctr[ctr_off:], nsm)
    return _combine(ids, tw, y, norm_w, e0, nloc, eps, weight_first)



_KPERM = {}


def _kperm_index(device) -> torch.Tensor:
    """Source column (in 2 x bf16 units) of each k-permuted activation pair (kperm in the CUDA source): within every
    64-wide chunk, position P holds k = 16 ((l % 8) // 2) + 4 (P // 16) + 2 (l // 8) + l % 2, l = P % 16."""
    if device not in _KPERM:
        pos = torch.arange(0, K_DIM, 2, device=device)
        l = pos % 16
        k = pos // 64 * 64 + 16 * ((l % 8) // 2) + 4 * ((pos % 64) // 16) + 2 * (l // 8)
        _KPERM[device] = (k // 2).to(torch.int32)
    return _KPERM[device]


@triton.jit
def _gather_kperm_kernel(x_ptr, order_ptr, total_ptr, perm_ptr, out_ptr, N: tl.constexpr):
    """out[c] = x[order[c] // 8][perm] for the first total (device scalar) rows, over int32 views (pairs of bf16):
    the routed tokens in expert order and in the prefill GEMM's k order, contiguous for TMA."""
    c = tl.program_id(0)
    if c < tl.load(total_ptr):
        src = tl.load(order_ptr + c) // 8
        offs = tl.arange(0, N)
        tl.store(out_ptr + c.to(tl.int64) * N + offs, tl.load(x_ptr + src * N + tl.load(perm_ptr + offs)))


def _forward_prefill(packed, x, ids, tw, e0, nloc, norm_w, eps, weight_first, nt=None):
    """Prefill via the fused FP4-dequant wgmma grouped GEMM: gate/up (+ silu*up) then down, tokens sorted by expert."""
    ext = _ext()
    num_tokens, hidden = x.shape
    P = num_tokens * TOP_K
    dev = x.device
    if nt is None:  # 64-token tiles waste less padding on mid-size batches
        nt = 64 if num_tokens <= 1536 else 128
    flat = ids.reshape(-1)
    local = flat - e0
    key = torch.where((local >= 0) & (local < nloc), local, torch.full_like(local, nloc))
    skey, order = torch.sort(key, stable=True)  # int64 order: pairs grouped by local expert, non-local last
    bounds = torch.searchsorted(skey, torch.arange(nloc + 1, dtype=skey.dtype, device=dev)).to(torch.int32)
    start, cnt = bounds[:nloc], bounds[1:] - bounds[:nloc]
    pstart = torch.zeros(nloc + 1, dtype=torch.int32, device=dev)
    pstart[1:] = torch.cumsum((cnt + nt - 1) // nt * nt, 0, dtype=torch.int32)
    mblocks = triton.cdiv(P, nt) + nloc
    xs = torch.empty((P, K_DIM), dtype=torch.bfloat16, device=dev)  # rows past the local count are never used
    _gather_kperm_kernel[(P,)](x.view(torch.int32), order, bounds[nloc:], packed["kperm"], xs.view(torch.int32),
                               N=K_DIM // 2, num_warps=4)
    act = torch.empty((P, K_DIM), dtype=torch.bfloat16, device=dev)
    ext.fr_gemm_launch(0, nt, packed["W13"], packed["S13"], packed["gs13"], xs, order, start, cnt, pstart, nloc,
                       mblocks, act)
    del xs
    y = torch.empty((P, hidden), dtype=torch.bfloat16, device=dev)
    ext.fr_gemm_launch(1, nt, packed["W2"], packed["S2"], packed["gs2"], act, order, start, cnt, pstart, nloc,
                       mblocks, y)
    del act
    return _combine(ids, tw, y, norm_w, e0, nloc, eps, weight_first)



def hopper_fp4_moe_forward(
    packed: dict,
    hidden_states: torch.Tensor,
    topk_scores: torch.Tensor,
    topk_ids: torch.Tensor,
    local_expert_offset: int,
    norm_weight: torch.Tensor,
    eps: float,
    weight_first: bool,
) -> torch.Tensor:
    """Routed experts + post-expert RMSNorm + weighted top-k sum for this rank's local experts -> [M, H] BF16."""
    x = hidden_states.contiguous()
    ids = topk_ids.to(torch.int32).contiguous()
    tw = topk_scores.to(torch.float32).contiguous()
    nloc = packed["num_local_experts"]
    nw = norm_weight.contiguous()
    if x.shape[0] == 0:
        return torch.empty_like(x)
    if x.shape[0] <= DECODE_MAX_TOKENS:
        return _forward_decode(packed, x, ids, tw, local_expert_offset, nloc, nw, eps, weight_first)
    return _forward_prefill(packed, x, ids, tw, local_expert_offset, nloc, nw, eps, weight_first)
