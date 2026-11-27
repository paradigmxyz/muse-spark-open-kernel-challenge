# okc: problem=muse_bf16_proj
"""Dense projections out[m, n] = x[m, k] @ W[:n, k]^T, written from scratch in CUDA C++ / inline PTX.

One kernel per call, by token count:
- m <= 8 (bf16g1): 128 CTAs, each R = n / 128 whole weight rows over the whole k (no cross-CTA reduction), weights
  repacked into mma A-fragment order and streamed by bulk copies in one address front, x chunks copied with each
  item, mma.sync with the tokens as the n8 side.
- 8 < m <= 32, bf16 layers (bf16wg7): 64-row weight tiles x 16/32 tokens, 16-stage TMA ring, x shared by row-tile
  pairs (multicast), or split-K over clusters of <= 3 with a DSMEM reduce where 64-row tiles leave SMs idle.
- 8 < m <= 64 otherwise (bf16proj::sm): 64-row tiles, x per stage, cluster / stream-K splits.
- m > 64, o / unpooler (and pooler above 128 tokens, qkv_gate up to 128 tokens with a 3-way split-K reduced
  through distributed shared memory) (bf16wg7): one output tile per CTA, an elected producer thread
  issuing x then W per stage into a TMA ring, two consumer warpgroups running wgmma (one stage in flight), the
  token-tile pair of a weight tile in a cluster sharing every W stage by multicast.
- m > 64, other layers (bf16proj::wg): wgmma, TMA x tiles, cluster split-K reduced through distributed shared memory.
- 1 <= m <= 32 (b12, agent dense r5): lossless BF12 weights (12 bits per weight, exact escapes) streamed by a TMA ring into mma.sync A fragments, whole rows per CTA (no cross-CTA step), for: o:8, pooler:16, pooler:32, pooler:8, qkv_gate:16, router:32, unpooler:16, unpooler:32, unpooler_slice:8.
- m <= 8 router (rk, agent dense2): BF12 hi | lo along k, 16 row groups x 4 k quarters (clusters of 4, DSMEM
  reduce-scatter, fixed order), escapes corrected exactly in the epilogue.
- 17 <= m <= 32 router (b12): [hi; lo] 16-row tile pairs in BF12, 8-way k-split over 128 CTAs, partials red.added into an fp32 workspace, the last arrival per row group writes the output.
The router's FP32 weights run as a BF16 hi + lo pair with FP32 accumulation and output, as the rules allow.

Precompiled-library calls (logged, agent bf16-F): cuBLAS through PyTorch (torch.nn.functional.linear) for qkv_gate
and o from 33 tokens up, pooler at 33-96 and from 129 up, unpooler at 33-104 and from 129 up (CUBLAS_RANGES), and the
router from 257 tokens up (SGLang's own hi / lo torch.mm with FP32 output, ROUTER_CUBLAS_MIN); measured: there the own
kernels had cliffs (m 33-64: 43-48 us vs 13-21; m 129: 2-2.8x) or lose. Everything else runs the kernels in this file.
"""

import hashlib
import re
import struct
from typing import TypedDict

import numpy as np
import torch
from torch.utils.cpp_extension import load_inline

CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#define WG_WAIT1 1
#define WG_NEWPLAN 0
#define WG_BN256 0
// proj_sm v2 (2026-11-03), drop-in for proj_sm_v1.cuh (same namespace and API). Two fixes of v1:
// 1. Cluster mode, S > 1: v1 read the staged partials (sO) for the DSMEM push right after stage_acc without a CTA
//    barrier (the barrier.cluster.wait there returns at once), so group 1 could push values before group 0 had added
//    its half: intermittently wrong outputs (measured: qkv T = 24). A bar.sync now precedes the push.
// 2. Odd stage count (the 7-stage cluster ring at 17-32 tokens): items alternated between the two consumer groups by
//    i & 1, so a stage alternated between groups and a group could wait on a stage whose previous fill (other
//    group) had not landed: the parity wait then passed on the older phase (stale data, then drifting empty/full
//    counts). A stage now always belongs to group (i % TS) & 1 (identical to v1 for even TS).
//
// bf16proj small-m path: y[m, n] = x[m, k] @ W[n, k]^T for m <= 64 (decode shapes), sm_90a.
//
// Adapted from the decode-layer agent's gemm_bf16_tma (muse_decode_layer/dl_gemm.cuh): weights stored as 64-row x
// 64-column blocks, tile-major (block (r, kb) = 8 KB contiguous at (r * kw / 64 + kb) * 4096 elements), 16 B chunk c of
// row i stored at c ^ (i & 7), so one cp.async.bulk loads a stage and ldmatrix stays conflict-free. 288 threads: eight
// consumer warps (two groups taking alternate stages, 16 weight rows each, mma.sync m16n8k16 with the weights as A and the tokens as the n8 side) and one
// producer warp (lane 0 issues the weight bulk copy, the lanes copy the token rows with cp.async) feeding an 8-stage
// mbarrier ring. Stream-K over (row tile, k-block) units: a CTA flushes its partial sums of a row tile with
// red.global.add into an FP32 workspace; the CTA whose flush completes a tile's k range (per-tile unit counter) writes
// the tile's output (bf16 or fp32) and zeroes its workspace and counter again, so the call needs no memset, no second
// kernel, and leaves the workspace ready for the next call.
#pragma once
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <algorithm>

namespace bf16proj {

constexpr int SM_BK = 64, SM_TS = 8, SM_PAD = 72;  // k per stage, ring stages, bf16 per padded token row
// 8 consumer warps in two groups of 4 (16 weight rows per warp); group g consumes the stages i with i % 2 == g, so two
// k-blocks are in the MMA chain at once; the producer is warp 8.
constexpr int SM_NCW = 8, SM_NCT = 32 * SM_NCW;

__device__ __forceinline__ void sm_mbar_wait(uint32_t a, uint32_t parity) {
  asm volatile("{\n .reg .pred p;\n W_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W_%=;\n}\n"
               :: "r"(a), "r"(parity) : "memory");
}
__device__ __forceinline__ void sm_ldsm_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void sm_mma(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                       uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// W bf16 [n][kw] (n % 64 == 0, kw % 64 == 0) -> 64-row swizzled tile-major (n * kw * 2 bytes)
__global__ void sm_repack_kernel(const __nv_bfloat16* __restrict__ W, int n, int kw, uint4* __restrict__ out) {
  const long t = blockIdx.x * (long)blockDim.x + threadIdx.x;  // one 16 B chunk
  if (t >= (long)n * kw / 8) return;
  const int nkb = kw / 64, c = t & 7, i = (t >> 3) & 63;
  const long blk = t >> 9;  // r * nkb + kb
  const int r = (int)(blk / nkb), kb = (int)(blk % nkb);
  out[t] = *(const uint4*)(W + (size_t)(r * 64 + i) * kw + kb * 64 + (c ^ (i & 7)) * 8);
}
inline void sm_repack(const __nv_bfloat16* W, int n, int kw, void* out, cudaStream_t st) {
  long total = (long)n * kw / 8;
  sm_repack_kernel<<<(unsigned)((total + 255) / 256), 256, 0, st>>>(W, n, kw, (uint4*)out);
}

struct SmParams {
  const __nv_bfloat16* w;  // sm_repack layout
  const __nv_bfloat16* x;  // [T][kx]
  void* out;               // [T][n] bf16 or fp32
  float* acc;              // [T][n] fp32 workspace, zero between calls
  unsigned* cnt;           // [n / 64] unit counters, zero between calls
  int n, kw, kx, T, upc;   // upc: stream-K units per CTA
  int S;                   // > 0: cluster mode, CTA (tile, s) = (blockIdx / S, blockIdx % S) owns k-slice s of the tile
};

template <int NT, int TS = SM_TS, bool CL = false>
constexpr size_t sm_smem() {
  // ring + barriers + flush staging [TN][68] + flags/push barrier (32 B) + push slots (cluster mode: <= TN * 16 float4)
  return (size_t)TS * (64 * SM_BK * 2 + 8 * NT * SM_PAD * 2) + 2 * TS * 8 + (size_t)8 * NT * 68 * 4 + 32 +
         (CL ? ((size_t)8 * NT * 16 + 8) * 16 : 0);
}

template <int NT, bool F32OUT, bool CL, int TS>
__global__ void __launch_bounds__(SM_NCT + 32) sm_kernel(const SmParams p) {
  constexpr int TN = 8 * NT, WB = 64 * SM_BK * 2, XR = SM_PAD * 2;  // 8 KB weight stage, 144 B token row
  extern __shared__ __align__(1024) uint8_t sm_raw[];
  uint8_t* sW = sm_raw;
  uint8_t* sX = sm_raw + TS * WB;
  float* sO = (float*)(sX + TS * TN * XR + 2 * TS * 8);  // [TN][68] flush staging
  volatile int* sflag = (volatile int*)(sO + TN * 68);
  const uint32_t pbar = (uint32_t)__cvta_generic_to_shared(sO + TN * 68) + 8;  // cluster push barrier (8 B aligned)
  float4* slots = (float4*)(sO + TN * 68 + 8);  // [S - 1 peers][my share] pushed partials (cluster mode)
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int kblocks = p.kw / SM_BK, total = kblocks * (p.n / 64);
  int u0, u1;
  if (CL) {  // one tile, k-slice s of S (the S slices of a tile are one cluster)
    const int tl = blockIdx.x / p.S, sl = blockIdx.x % p.S;
    u0 = tl * kblocks + (int)((long)sl * kblocks / p.S);
    u1 = tl * kblocks + (int)((long)(sl + 1) * kblocks / p.S);
  } else {
    u0 = blockIdx.x * p.upc;
    u1 = min(total, u0 + p.upc);
  }
  const int nu = max(0, u1 - u0);
  const uint32_t sW0 = (uint32_t)__cvta_generic_to_shared(sW), sX0 = (uint32_t)__cvta_generic_to_shared(sX);
  const uint32_t full0 = (uint32_t)__cvta_generic_to_shared(sX + TS * TN * XR), empty0 = full0 + TS * 8;
  for (int i = tid; i < TS * TN * XR / 16; i += blockDim.x) ((uint4*)sX)[i] = make_uint4(0, 0, 0, 0);
  if (tid == 0) {
    for (int s = 0; s < TS; ++s) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(full0 + s * 8), "r"(1 + 32));
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(empty0 + s * 8), "r"(4));
    }
    if (CL && p.S > 1) {  // my share of the tile's items arrives from the S - 1 peers by st.async
      const int items = p.T * 16, share = (items + p.S - 1) / p.S, sl = blockIdx.x % p.S;
      const int mine = max(0, min(items, (sl + 1) * share) - sl * share);
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(pbar));
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(pbar), "r"((unsigned)(mine * 16 * (p.S - 1))) : "memory");
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");  // the zeroed token rows, for the async proxy
  __syncthreads();
  if (CL && p.S > 1) asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");  // my push barrier is ready
  asm volatile("griddepcontrol.launch_dependents;");

  if (warp == SM_NCW) {  // producer: lane 0 the weight block, lane r the token rows (rows >= T stay zero)
    if (nu > 0) {
      const uint8_t* wbase = (const uint8_t*)p.w + (size_t)u0 * WB;  // units are consecutive weight blocks
      int kb_x = u0 % kblocks;                                         // k-block of the next token-row copy
      auto xcopy = [&](int st) {
        const int kc = (kb_x * SM_BK) % p.kx;
        for (int c = lane; c < TN * 8; c += 32) {
          const int row = c >> 3, seg = c & 7;
          const bool v = row < p.T;
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                       :: "r"(sX0 + (st * TN + row) * XR + seg * 16),
                          "l"(p.x + (size_t)(v ? row : 0) * p.kx + kc + seg * 8), "r"(v ? 16 : 0));
        }
        asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(full0 + st * 8) : "memory");
        if (++kb_x == kblocks) kb_x = 0;
      };
      auto wcopy = [&](int i, int st) {
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(full0 + st * 8), "r"(WB) : "memory");
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                     :: "r"(sW0 + st * WB), "l"(wbase + (size_t)i * WB), "r"(WB), "r"(full0 + st * 8) : "memory");
      };
      const int pro = min(nu, TS);
      if (lane == 0)
        for (int i = 0; i < pro; ++i) wcopy(i, i);  // weights never depend on the previous kernel
      __syncwarp();
      asm volatile("griddepcontrol.wait;" ::: "memory");
      for (int i = 0; i < pro; ++i) xcopy(i);
      for (int i = TS; i < nu; ++i) {
        const int st = i % TS;
        sm_mbar_wait(empty0 + st * 8, ((i / TS) - 1) & 1);
        if (lane == 0) wcopy(i, st);
        __syncwarp();
        xcopy(st);
      }
    } else {
      asm volatile("griddepcontrol.wait;" ::: "memory");
    }
    if (!CL) return;
  }

  asm volatile("griddepcontrol.wait;" ::: "memory");  // consumers write only after the predecessor
  if (CL && warp == SM_NCW) {  // the producer warp completes the cluster barrier it arrived on
    if (p.S > 1) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    return;
  }
  const int g = lane >> 2, t4 = lane & 3, grp = warp >> 2;
  // the two groups' partial sums of a tile -> sO [token][row] (group 1 stores, group 0 adds: fixed order); zeroes acc
  auto stage_acc = [&](float (&a)[NT][4]) {
    const int rl = (warp & 3) * 16 + g;
    for (int pass = 1; pass >= 0; --pass) {
      if (grp == pass) {
#pragma unroll
        for (int j = 0; j < NT; ++j) {
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const int tl = j * 8 + 2 * t4 + h;
            if (pass) { sO[tl * 68 + rl] = a[j][h]; sO[tl * 68 + rl + 8] = a[j][2 + h]; }
            else { sO[tl * 68 + rl] += a[j][h]; sO[tl * 68 + rl + 8] += a[j][2 + h]; }
          }
          a[j][0] = a[j][1] = a[j][2] = a[j][3] = 0.f;
        }
      }
      if (pass) asm volatile("bar.sync 1, %0;" :: "n"(SM_NCT) : "memory");
    }
  };
  float acc[NT][4];
#pragma unroll
  for (int j = 0; j < NT; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
  const int arow = (warp & 3) * 16 + (lane & 15);
  int kb = u0 % kblocks, tile = u0 / kblocks, seg_units = 0;
  for (int i = 0; i < nu; ++i) {
    const int st = i % TS;
    if (((i % TS) & 1) == grp) {  // my group's stage: a stage always belongs to one group (TS may be odd)
    sm_mbar_wait(full0 + st * 8, (i / TS) & 1);
    const uint32_t wst = sW0 + st * WB + arow * 128;
#pragma unroll
    for (int kp = 0; kp < 2; ++kp) {
      uint32_t a[2][4];
      const int c0 = kp * 4 + (lane >> 4);
      sm_ldsm_x4(wst + ((c0 ^ (arow & 7)) << 4), a[0][0], a[0][1], a[0][2], a[0][3]);
      sm_ldsm_x4(wst + (((c0 + 2) ^ (arow & 7)) << 4), a[1][0], a[1][1], a[1][2], a[1][3]);
#pragma unroll
      for (int j = 0; j < NT; ++j) {
        uint32_t b0, b1, b2, b3;
        sm_ldsm_x4(sX0 + (st * TN + j * 8 + (lane & 7)) * XR + (kp * 32 + (lane >> 3) * 8) * 2, b0, b1, b2, b3);
        sm_mma(acc[j], a[0][0], a[0][1], a[0][2], a[0][3], b0, b1);
        sm_mma(acc[j], a[1][0], a[1][1], a[1][2], a[1][3], b2, b3);
      }
    }
    __syncwarp();
    if (lane == 0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(empty0 + st * 8) : "memory");
    }
    ++seg_units;
    const bool tile_end = (++kb == kblocks);
    if (CL) continue;
    if (tile_end || i + 1 == nu) {  // flush this CTA's partial sums of the tile
      const int n0 = tile * 64;
      stage_acc(acc);
      asm volatile("bar.sync 1, %0;" :: "n"(SM_NCT) : "memory");
      for (int idx = tid; idx < p.T * 16; idx += SM_NCT) {
        const int tl = idx >> 4, r4 = idx & 15;
        const float4 v = *(const float4*)(sO + tl * 68 + r4 * 4);
        asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};"
                     :: "l"(p.acc + (size_t)tl * p.n + n0 + r4 * 4), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
      }
      asm volatile("bar.sync 1, %0;" :: "n"(SM_NCT) : "memory");  // all this CTA's adds of the tile are issued
      if (tid == 0) {
        __threadfence();
        const unsigned old = atomicAdd(p.cnt + tile, (unsigned)seg_units);
        const int last = old + seg_units == (unsigned)kblocks;
        if (last) __threadfence();
        *sflag = last;
      }
      asm volatile("bar.sync 1, %0;" :: "n"(SM_NCT) : "memory");
      if (*sflag) {  // every k-block of the tile is in: write the output, zero the workspace and the counter
        for (int idx = tid; idx < p.T * 16; idx += SM_NCT) {
          const int tl = idx >> 4, r4 = idx & 15;
          float* a = p.acc + (size_t)tl * p.n + n0 + r4 * 4;
          const float4 v = __ldcg((const float4*)a);
          __stcg((float4*)a, make_float4(0.f, 0.f, 0.f, 0.f));
          const size_t o = (size_t)tl * p.n + n0 + r4 * 4;
          if (F32OUT) *(float4*)((float*)p.out + o) = v;
          else {
            __nv_bfloat162 hh[2] = {__floats2bfloat162_rn(v.x, v.y), __floats2bfloat162_rn(v.z, v.w)};
            *(uint2*)((__nv_bfloat16*)p.out + o) = *(uint2*)hh;
          }
        }
        if (tid == 0) p.cnt[tile] = 0u;
      }
      seg_units = 0;
      if (tile_end) { kb = 0; ++tile; }
    }
  }
  if (CL) {  // partial tile -> sO; cluster barrier; each slice sums its 1/S of the tile over the S partials (DSMEM)
    stage_acc(acc);
    asm volatile("bar.sync 1, %0;" :: "n"(SM_NCT) : "memory");  // group 0's additions to sO are complete
    const int sl = blockIdx.x % p.S, n0 = (blockIdx.x / p.S) * 64;
    auto store4 = [&](int idx, float4 v) {
      const int tl = idx >> 4, r4 = idx & 15;
      const size_t o = (size_t)tl * p.n + n0 + r4 * 4;
      if (F32OUT) *(float4*)((float*)p.out + o) = v;
      else {
        __nv_bfloat162 hh[2] = {__floats2bfloat162_rn(v.x, v.y), __floats2bfloat162_rn(v.z, v.w)};
        *(uint2*)((__nv_bfloat16*)p.out + o) = *(uint2*)hh;
      }
    };
    const int items = p.T * 16;  // float4 items of the tile's T x 64 outputs
    if (p.S == 1) {  // the whole k range is here: no cluster
      for (int idx = tid; idx < items; idx += SM_NCT) store4(idx, *(const float4*)(sO + (idx >> 4) * 68 + (idx & 15) * 4));
      return;
    }
    // push every peer its share of my partial tile (st.async + complete_tx on its barrier), then sum mine in rank order
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");  // every peer's push barrier is initialised
    const int share = (items + p.S - 1) / p.S;
    for (int e = tid; e < items; e += SM_NCT) {
      const int q = e / share;  // owner rank of item e
      if (q == sl) continue;
      const int slot = (sl < q ? sl : sl - 1) * share + (e - q * share);
      const float4 v = *(const float4*)(sO + (e >> 4) * 68 + (e & 15) * 4);
      uint32_t ra, rb;
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"((uint32_t)__cvta_generic_to_shared(slots + slot)), "r"(q));
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rb) : "r"(pbar), "r"(q));
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                   :: "r"(ra), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(rb) : "memory");
    }
    sm_mbar_wait(pbar, 0);
    const int ea = sl * share, eb = min(items, ea + share);
    for (int e = ea + tid; e < eb; e += SM_NCT) {
      float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
      for (int q = 0; q < p.S; ++q) {  // rank order: deterministic
        const float4 y = q == sl ? *(const float4*)(sO + (e >> 4) * 68 + (e & 15) * 4)
                                 : slots[(q < sl ? q : q - 1) * share + (e - ea)];
        v.x += y.x; v.y += y.y; v.z += y.z; v.w += y.w;
      }
      store4(e, v);
    }
  }
}

// y[m][n] = x[m][kx] @ W^T, W packed by sm_repack (kw = kx, or 2 kx for the router's hi | lo pair: column c reads x
// column c mod kx). n % 64 == 0, kw % 64 == 0, kx % 64 == 0. out bf16 or fp32 (f32out) [m][n]. acc: fp32 [>= 64][n]
// workspace and cnt: n / 64 unsigned, both zeroed once at allocation and left zeroed by every call (private to this
// call site while it runs). Tokens in chunks of 64. pdl: launch with programmatic stream serialization.
inline bool sm_gemm(const void* w, const __nv_bfloat16* x, void* out, bool f32out, float* acc, unsigned* cnt, int m, int n,
                    int kx, int kw, int nsm, cudaStream_t st, bool pdl = false, int force_ctas = 0, int force_S = -1) {
  if (n % 64 || kw % 64 || kx % 64) return false;
  for (int m0 = 0; m0 < m; m0 += 64) {
    const int T = std::min(64, m - m0), NT = T <= 8 ? 1 : T <= 16 ? 2 : T <= 32 ? 4 : 8;
    const size_t smem0 = NT == 1 ? sm_smem<1>() : NT == 2 ? sm_smem<2>() : NT == 4 ? sm_smem<4>() : sm_smem<8>();
    const int total = (kw / SM_BK) * (n / 64);
    int per_sm = std::max(1, std::min(4, (int)((227 * 1024) / (smem0 + 1024))));
    int ctas = force_ctas > 0 ? force_ctas : nsm * per_sm;
    int upc = std::max(2, (total + ctas - 1) / ctas);
    ctas = (total + upc - 1) / upc;
    SmParams p;
    p.w = (const __nv_bfloat16*)w;
    p.x = x + (size_t)m0 * kx;
    p.out = f32out ? (void*)((float*)out + (size_t)m0 * n) : (void*)((__nv_bfloat16*)out + (size_t)m0 * n);
    p.acc = acc; p.cnt = cnt;
    p.n = n; p.kw = kw; p.kx = kx; p.T = T; p.upc = upc;
    // cluster split (S slices of a tile reduced through DSMEM) where it measured faster than stream-K + atomics:
    // many tiles (S = 1 for short k, else 2), a few dozen tiles (S = 5..6); otherwise stream-K (measured, GPU 0).
    const int tiles = n / 64, kb = kw / SM_BK;
    p.S = tiles >= 96 ? (kb <= 16 ? 1 : 2) : (tiles >= 24 && tiles < 48) ? (T <= 16 ? 5 : 6) : 0;
    if (force_S >= 0 && (force_ctas || force_S)) p.S = force_S;  // tuning override (force_S = 0: stream-K)
    if (p.S > 0) ctas = tiles * p.S;
    // cluster mode at 32 tokens: 7 stages keep two CTAs per SM with the push slots
    const bool ts7 = p.S > 0 && NT == 4;
    const size_t smem = ts7 ? sm_smem<4, 7, true>()
                        : p.S <= 0 ? smem0
                        : NT == 1 ? sm_smem<1, SM_TS, true>() : NT == 2 ? sm_smem<2, SM_TS, true>() : sm_smem<8, SM_TS, true>();
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(ctas);
    cfg.blockDim = dim3(SM_NCT + 32);
    cfg.dynamicSmemBytes = smem;
    cfg.stream = st;
    cudaLaunchAttribute at[2];
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = p.S > 0 ? p.S : 1;
    at[0].val.clusterDim.y = 1;
    at[0].val.clusterDim.z = 1;
    at[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[1].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = at;
    cfg.numAttrs = pdl ? 2 : 1;
#define BF16PROJ_SM_CASE(NTV)                                                                                  \
  case NTV: {                                                                                                  \
    auto k = p.S > 0 ? (f32out ? sm_kernel<NTV, true, true, SM_TS> : sm_kernel<NTV, false, true, SM_TS>)      \
                     : (f32out ? sm_kernel<NTV, true, false, SM_TS> : sm_kernel<NTV, false, false, SM_TS>);   \
    if (NTV == 4 && ts7) k = f32out ? sm_kernel<4, true, true, 7> : sm_kernel<4, false, true, 7>;           \
    if (p.S > 8) cudaFuncSetAttribute(k, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);                  \
    cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);                          \
    cudaLaunchKernelEx(&cfg, k, p);                                                                            \
    break;                                                                                                     \
  }
    switch (NT) { BF16PROJ_SM_CASE(1) BF16PROJ_SM_CASE(2) BF16PROJ_SM_CASE(4) BF16PROJ_SM_CASE(8) }
#undef BF16PROJ_SM_CASE
  }
  return true;
}

}  // namespace bf16proj

// bf16proj wgmma path v4: y[m, n] = x[m, k] @ W[n, k]^T for m > 64 (verify shapes), sm_90a.
// v4 (2026-11-03): the consumers keep one stage of wgmma in flight (wait_group 1, the previous stage released), one
// 256-token tile at m > 128 (weights read once), and a split that fills ~128 SMs with the global-workspace reduce where
// clusters do not fit (the router included: no memset, no atomics into the output).
//
// CTA tile: 128 weight rows (the wgmma A operand, two consumer warpgroups of m64) x 128 tokens (B operand, n128),
// K-major 64-column tiles loaded by TMA with the 128 B swizzle into a 6-stage ring (full / empty mbarriers, one
// producer thread); token tiles of 128 in grid z. Split-K S (grid y): S <= 8 slices of a tile form one cluster and
// reduce through DSMEM; more slices (router) reduce through an FP32 workspace with an arrive counter + generation flag.
// Programmatic dependent launch: dependents are released at the start; the weight tiles of the first stages are
// requested before griddepcontrol.wait, x (and every global write) only after it.
#pragma once
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <algorithm>

#ifndef WG_WAIT1
#define WG_WAIT1 1  // keep one stage of wgmma in flight
#endif
#ifndef WG_BN256
#define WG_BN256 0  // one 256-token tile at m > 128 (measured slower: off)
#endif
#ifndef WG_NEWPLAN
#define WG_NEWPLAN 0  // ~128 CTAs with the workspace reduce where clusters do not fit (measured slower: off)
#endif
namespace bf16proj {

__device__ __forceinline__ uint32_t wg_smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void wg_mbar_wait(uint32_t mb, uint32_t par) {
#ifndef MBAR_SUSPEND_NS
#define MBAR_SUSPEND_NS 1000000  // try_wait suspend-time hint: the waiting thread sleeps instead of spinning
#endif
  asm volatile("{ .reg .pred p; W: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1, %2; @!p bra W; }"
               :: "r"(mb), "r"(par), "n"(MBAR_SUSPEND_NS) : "memory");
}
// K-major tile, 128 B swizzle, rows of 128 B, 8-row atoms 1024 B apart
__device__ __forceinline__ uint64_t wg_desc(uint32_t saddr) {
  return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
__device__ __forceinline__ void wgmma_n128(float* d, uint64_t da, uint64_t db, int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "l"(da), "l"(db), "r"(scale_d));
}

__device__ __forceinline__ void wgmma_n256(float* d, uint64_t da, uint64_t db, int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %130, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111, %112, %113, %114, %115, %116, %117, %118, %119, %120, %121, %122, %123, %124, %125, %126, %127}, %128, %129, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]), "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]), "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]), "+f"(d[124]), "+f"(d[125]), "+f"(d[126]), "+f"(d[127])
      : "l"(da), "l"(db), "r"(scale_d));
}
template <int BN> __device__ __forceinline__ void wgmma_bn(float* d, uint64_t da, uint64_t db, int sc) {
  if constexpr (BN == 128) wgmma_n128(d, da, db, sc);
  else wgmma_n256(d, da, db, sc);
}

template <bool F32OUT>
__device__ __forceinline__ void wg_store(void* out, size_t i, float v) {
  if (F32OUT) ((float*)out)[i] = v;
  else ((__nv_bfloat16*)out)[i] = __float2bfloat16_rn(v);
}
template <bool F32OUT>
__device__ __forceinline__ void wg_store8(void* out, size_t i, float4 a, float4 b) {
  if (F32OUT) {
    ((float4*)((float*)out + i))[0] = a;
    ((float4*)((float*)out + i))[1] = b;
  } else {
    __nv_bfloat162 h[4] = {__floats2bfloat162_rn(a.x, a.y), __floats2bfloat162_rn(a.z, a.w),
                           __floats2bfloat162_rn(b.x, b.y), __floats2bfloat162_rn(b.z, b.w)};
    *(uint4*)((__nv_bfloat16*)out + i) = *(uint4*)h;
  }
}
__device__ __forceinline__ void wg_cluster_sync() {
  asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
}

// Weights pre-tiled for the wgmma path: tile (r, kb) = rows [128 r, 128 r + 128) x columns [64 kb, 64 kb + 64) is
// 16 KB contiguous at ((r * kw / 64) + kb) * 8192 elements, already in the 128 B-swizzled shared-memory image TMA would
// produce (16 B chunk j of row i stored at chunk j ^ (i % 8)), so one contiguous cp.async.bulk loads a stage.
__global__ void wg_repack_kernel(const __nv_bfloat16* __restrict__ W, int n, int kw, uint4* __restrict__ out) {
  const long t = blockIdx.x * (long)blockDim.x + threadIdx.x;  // one 16 B chunk
  const int nkb = kw / 64;
  const long total = (long)n * kw / 8;
  if (t >= total) return;
  const int j = t & 7, i = (t >> 3) & 127;
  const long tk = t >> 10;  // tile index r * nkb + kb
  const int r = (int)(tk / nkb), kb = (int)(tk % nkb);
  const int src_chunk = j ^ (i & 7);
  out[t] = *(const uint4*)(W + (size_t)(r * 128 + i) * kw + kb * 64 + src_chunk * 8);
}
// W bf16 [n][kw] (n % 128 == 0, kw % 64 == 0) -> out (n * kw * 2 bytes)
inline void wg_repack(const __nv_bfloat16* W, int n, int kw, void* out, cudaStream_t st) {
  long total = (long)n * kw / 8;
  wg_repack_kernel<<<(unsigned)((total + 255) / 256), 256, 0, st>>>(W, n, kw, (uint4*)out);
}

struct WgParams {
  const __nv_bfloat16* wt;  // weights pre-tiled by wg_repack
  void* out;          // [m][n] bf16 or fp32
  float* ws;          // [S][m][n] fp32 partials (workspace reduce only)
  unsigned* arrive;   // [groups] arrive counters (wrap to 0 every launch)
  unsigned* gen;      // [groups] generation flags
  int m, n, kx, kw, S;
  unsigned long long* stamps;  // debug (WG_STAMPS): per CTA 8 globaltimer stamps
  int cluster;        // 1: the S slices of a tile are one cluster (DSMEM reduce); 0: workspace reduce;
                      // 2: FP32 output only, zeroed before the launch: every slice adds its partial (red.global.add)
};

// BN tokens per CTA: 128 (6 stages of 32 KB) or 256 (4 stages of 48 KB; fewer bytes per FLOP for m > 128)
constexpr int WG_BM = 128, WG_BK = 64, WG_PS = WG_BM + 4;
constexpr uint32_t WG_ABYTES = WG_BM * WG_BK * 2;
#ifndef WG_ST128
#define WG_ST128 6
#endif
template <int BN> __host__ __device__ constexpr int wg_st() { return BN == 256 ? 4 : WG_ST128; }
template <int BN> __host__ __device__ constexpr uint32_t wg_bbytes() { return BN * WG_BK * 2; }
template <int BN> __host__ __device__ constexpr size_t wg_smem() {
  return (size_t)wg_st<BN>() * (WG_ABYTES + wg_bbytes<BN>()) + 1024 + 2 * 8 * wg_st<BN>();  // 197,728 / 197,696 B
}

__device__ __forceinline__ unsigned long long wg_gtimer() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
  return t;
}
#ifdef WG_STAMPS
#define WG_STAMP(i, who) do { if (p.stamps && threadIdx.x == (who)) p.stamps[((blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x) * 8 + (i)] = wg_gtimer(); } while (0)
#else
#define WG_STAMP(i, who) do { } while (0)
#endif
template <int BN, bool F32OUT>
__global__ void __launch_bounds__(384, 1) wg_kernel(const __grid_constant__ CUtensorMap tmX, const WgParams p) {
  constexpr int ST = wg_st<BN>();
  constexpr uint32_t WG_BBYTES = wg_bbytes<BN>();
  extern __shared__ __align__(1024) unsigned char wg_smem_raw[];
  unsigned char* sm = (unsigned char*)(((uintptr_t)wg_smem_raw + 1023) & ~(uintptr_t)1023);
  const uint32_t sA = wg_smem_u32(sm), sB = sA + ST * WG_ABYTES;
  const uint32_t full = sB + ST * WG_BBYTES, empty = full + ST * 8;
  const int tile = blockIdx.x, s = blockIdx.y;
  const int nkb = p.kw / WG_BK;
  const int kb0 = (int)((long)s * nkb / p.S), kb1 = (int)((long)(s + 1) * nkb / p.S), nk = kb1 - kb0;
  const int wg = threadIdx.x >> 7;
  const bool gsplit = p.S > 1 && p.cluster == 0;
  const int t0 = blockIdx.z * BN, mm = min(BN, p.m - t0);  // this CTA's token tile
  const size_t obase = (size_t)t0 * p.n;
  const int gid = blockIdx.z * gridDim.x + tile;           // split-K group (workspace reduce)
  float* part = (float*)sm;  // [BN][WG_PS] fp32 tile result, reuses the ring after the main loop

  WG_STAMP(0, 0);
#ifndef WG_TMPF
#define WG_TMPF 1
#endif
  if (WG_TMPF && threadIdx.x == 32)  // the x tensor map is a cold kernel parameter: fetch it now, not at the first copy
    asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&tmX) : "memory");
  asm volatile("griddepcontrol.launch_dependents;");
  if (threadIdx.x == 0) {
    for (int i = 0; i < ST; i++) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 2;" :: "r"(full + i * 8));   // two producers
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 2;" :: "r"(empty + i * 8));  // two consumer warpgroups
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (p.cluster == 1) wg_cluster_sync();

  if (wg == 0) {  // producers: lane 0 of warp 0 streams the weights, lane 0 of warp 1 the x tiles (one TMA each
                  // per stage: the issue cost of a copy is a few hundred cycles, so one thread for both caps the rate)
    if (threadIdx.x == 0) {
      for (int i = 0; i < nk; i++) {  // weights never depend on the previous kernel: no griddepcontrol.wait
        const int st = i % ST;
        if (i >= ST) wg_mbar_wait(empty + st * 8, ((i / ST) - 1) & 1);
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(full + st * 8), "r"(WG_ABYTES) : "memory");
        const __nv_bfloat16* src = p.wt + ((size_t)tile * nkb + kb0 + i) * (WG_BM * WG_BK);
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                     :: "r"(sA + st * WG_ABYTES), "l"(src), "r"(WG_ABYTES), "r"(full + st * 8) : "memory");
      }
    } else if (threadIdx.x == 32) {
      asm volatile("griddepcontrol.wait;" ::: "memory");
      for (int i = 0; i < nk; i++) {
        const int st = i % ST;
        if (i >= ST) wg_mbar_wait(empty + st * 8, ((i / ST) - 1) & 1);
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(full + st * 8), "r"(WG_BBYTES) : "memory");
        asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                     :: "r"(sB + st * WG_BBYTES), "l"(&tmX), "r"(((kb0 + i) * WG_BK) % p.kx), "r"(t0), "r"(full + st * 8) : "memory");
      }
    }
  } else {  // consumers: warpgroup c = wg - 1 owns weight rows [c * 64, c * 64 + 64) of the tile
    const int c = wg - 1;
    float acc[BN / 2];
#pragma unroll
    for (int i = 0; i < BN / 2; i++) acc[i] = 0.f;
    for (int i = 0; i < nk; i++) {
      const int st = i % ST;
      wg_mbar_wait(full + st * 8, (i / ST) & 1);
      if (i == 0) WG_STAMP(1, 128);
      if (i == nk / 2) WG_STAMP(2, 128);
      if (i == nk - 1) WG_STAMP(3, 128);
      asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
      uint64_t da = wg_desc(sA + st * WG_ABYTES + c * 64 * 128), db = wg_desc(sB + st * WG_BBYTES);
#pragma unroll
      for (int kk = 0; kk < WG_BK / 16; kk++) wgmma_bn<BN>(acc, da + 2 * kk, db + 2 * kk, 1);
      asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
#if WG_WAIT1
      asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");  // the previous stage's MMAs are complete
      if (i > 0 && (threadIdx.x & 127) == 0)  // release the previous stage; this one's MMAs stay in flight
        asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(empty + ((i - 1) % ST) * 8) : "memory");
#else
      asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
      if ((threadIdx.x & 127) == 0)
        asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(empty + st * 8) : "memory");
#endif
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
    WG_STAMP(4, 128);
#pragma unroll
    for (int r = 0; r < BN / 2; r++) asm volatile("" : "+f"(acc[r])::"memory");
    // thread (warp w4 of its warpgroup, lane) holds rows w4*16 + lane/4 (+8), tokens j*8 + (lane%4)*2 (+1)
    const int w4 = (threadIdx.x >> 5) & 3, lane = threadIdx.x & 31;
    const int rl = c * 64 + w4 * 16 + (lane >> 2);
    if (gsplit) {
      asm volatile("griddepcontrol.wait;" ::: "memory");
      float* dst = p.ws + (size_t)s * p.m * p.n + obase + tile * WG_BM;
#pragma unroll
      for (int j = 0; j < BN / 8; j++)
#pragma unroll
        for (int e = 0; e < 4; e++) {
          int tok = j * 8 + (lane & 3) * 2 + (e & 1);
          if (tok < mm) __stcg(dst + (size_t)tok * p.n + rl + (e >> 1) * 8, acc[j * 4 + e]);
        }
    } else {
      asm volatile("bar.sync 1, 256;" ::: "memory");  // both consumer warpgroups are done with the ring
#pragma unroll
      for (int j = 0; j < BN / 8; j++)
#pragma unroll
        for (int e = 0; e < 4; e++) {
          int tok = j * 8 + (lane & 3) * 2 + (e & 1);
          part[tok * WG_PS + rl + (e >> 1) * 8] = acc[j * 4 + e];
        }
    }
  }
  asm volatile("griddepcontrol.wait;" ::: "memory");  // every global write below follows the previous kernel
  if (!gsplit) {
    __syncthreads();
    if (F32OUT && p.cluster == 2) {  // add this slice's partial into the zeroed FP32 output, 4 rows per red
      for (int e = threadIdx.x; e < mm * (WG_BM / 4); e += blockDim.x) {
        int tok = e / (WG_BM / 4), r = (e - tok * (WG_BM / 4)) * 4;
        const float4 v = *(const float4*)(part + tok * WG_PS + r);
        float* o = (float*)p.out + obase + (size_t)tok * p.n + tile * WG_BM + r;
        asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(o), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
                     : "memory");
      }
      return;
    }
    if (p.S == 1) {
      WG_STAMP(5, 0);
      for (int e = threadIdx.x; e < mm * (WG_BM / 8); e += blockDim.x) {  // 8 consecutive rows per item
        int tok = e / (WG_BM / 8), r = (e - tok * (WG_BM / 8)) * 8;
        const float4* src = (const float4*)(part + tok * WG_PS + r);
        wg_store8<F32OUT>(p.out, obase + (size_t)tok * p.n + tile * WG_BM + r, src[0], src[1]);
      }
      WG_STAMP(7, 0);
      return;
    }
    // cluster split-K: every CTA sums its 1/S of the tile over the S partials (rank order), from DSMEM
    WG_STAMP(5, 0);
    wg_cluster_sync();
    WG_STAMP(6, 0);
    const int tot = WG_BM / 4 * mm, share = (tot + p.S - 1) / p.S;  // items of 4 consecutive rows
    const int ea = s * share, eb = min(tot, ea + share);
    for (int e = ea + threadIdx.x; e < eb; e += blockDim.x) {
      int tok = e / (WG_BM / 4), r = (e - tok * (WG_BM / 4)) * 4;
      uint32_t la = wg_smem_u32(part + tok * WG_PS + r);
      float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
      for (int j = 0; j < p.S; j++) {
        uint32_t ra;
        float4 x;
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"(la), "r"(j));
        asm volatile("ld.shared::cluster.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(x.x), "=f"(x.y), "=f"(x.z), "=f"(x.w) : "r"(ra) : "memory");
        v.x += x.x; v.y += x.y; v.z += x.z; v.w += x.w;
      }
      const size_t o = obase + (size_t)tok * p.n + tile * WG_BM + r;
      if (F32OUT) *(float4*)((float*)p.out + o) = v;
      else {
        __nv_bfloat162 h[2] = {__floats2bfloat162_rn(v.x, v.y), __floats2bfloat162_rn(v.z, v.w)};
        *(uint2*)((__nv_bfloat16*)p.out + o) = *(uint2*)h;
      }
    }
    WG_STAMP(7, 0);
    wg_cluster_sync();  // peers may still read my partials
    return;
  }
  __syncthreads();
  if (threadIdx.x == 0) {  // release this CTA's partials, wait for the group (acquire)
    unsigned g0, old;
    asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(g0) : "l"(p.gen + gid) : "memory");
    asm volatile("atom.acq_rel.gpu.global.inc.u32 %0, [%1], %2;" : "=r"(old) : "l"(p.arrive + gid), "r"((unsigned)(p.S - 1)) : "memory");
    if (old == (unsigned)(p.S - 1)) {
      asm volatile("red.release.gpu.global.add.u32 [%0], 1;" :: "l"(p.gen + gid) : "memory");
    } else {
      unsigned gv;
      do {
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(gv) : "l"(p.gen + gid) : "memory");
      } while (gv == g0);
    }
  }
  __syncthreads();
  const int tot = WG_BM / 4 * mm, share = (tot + p.S - 1) / p.S;  // items of 4 consecutive rows
  const int ea = s * share, eb = min(tot, ea + share);
  const size_t sstride = (size_t)p.m * p.n;
  for (int e = ea + threadIdx.x; e < eb; e += blockDim.x) {
    int tok = e / (WG_BM / 4), r = tile * WG_BM + (e - tok * (WG_BM / 4)) * 4;
    const float* src = p.ws + (size_t)(t0 + tok) * p.n + r;
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
    int j = 0;
    for (; j + 8 <= p.S; j += 8) {  // 8 independent L2 loads in flight, summed in slice order
      float4 x[8];
#pragma unroll
      for (int u = 0; u < 8; u++) x[u] = __ldcg((const float4*)(src + (size_t)(j + u) * sstride));
#pragma unroll
      for (int u = 0; u < 8; u++) { v.x += x[u].x; v.y += x[u].y; v.z += x[u].z; v.w += x[u].w; }
    }
    for (; j < p.S; j++) {
      float4 x = __ldcg((const float4*)(src + (size_t)j * sstride));
      v.x += x.x; v.y += x.y; v.z += x.z; v.w += x.w;
    }
    const size_t o = obase + (size_t)tok * p.n + r;
    if (F32OUT) *(float4*)((float*)p.out + o) = v;
    else {
      __nv_bfloat162 h[2] = {__floats2bfloat162_rn(v.x, v.y), __floats2bfloat162_rn(v.z, v.w)};
      *(uint2*)((__nv_bfloat16*)p.out + o) = *(uint2*)h;
    }
  }
}

typedef CUresult (*TmEncodeFn)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                               const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                               CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
inline TmEncodeFn tm_encode_fn() {
  static TmEncodeFn fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", (void**)&fn, 12000, cudaEnableDefault, &q);
  }
  return fn;
}
// 2D bf16 [rows][cols] row-major, box {64 cols, box_rows}, 128 B swizzle, zero fill out of bounds
inline bool tm_2d(CUtensorMap* tm, const void* base, int rows, int cols, int box_rows) {
  cuuint64_t dims[2] = {(cuuint64_t)cols, (cuuint64_t)rows}, strides[1] = {(cuuint64_t)cols * 2};
  cuuint32_t box[2] = {64, (cuuint32_t)box_rows}, es[2] = {1, 1};
  return tm_encode_fn()(tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, (void*)base, dims, strides, box, es,
                        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE,
                        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

// Clusters of cs CTAs (this kernel, 1 CTA/SM) that can be resident at once, cached.
inline int wg_max_clusters(int cs) {
  static int cache[9] = {0};
  if (cs < 1 || cs > 8) return 0;
  if (!cache[cs]) {
    auto k = wg_kernel<128, false>;
    cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)wg_smem<128>());
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(cs * 16);  // the query accepts any cluster size along x; the kernel's clusters are along y
    cfg.blockDim = dim3(384);
    cfg.dynamicSmemBytes = wg_smem<128>();
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = cs;
    at[0].val.clusterDim.y = 1;
    at[0].val.clusterDim.z = 1;
    cfg.attrs = at;
    cfg.numAttrs = 1;
    int n = 0;
    if (cudaOccupancyMaxActiveClusters(&n, k, &cfg) != cudaSuccess) n = -1;
    cache[cs] = n;
  }
  return cache[cs];
}

// Split-K S and reduce mode for one chunk of mc <= 256 tokens: as many CTAs as fit in one wave with >= 16 k-blocks
// per slice for a cluster split (<= 8 slices, every cluster resident at once), >= 4 k-blocks per slice for the
// workspace split (needs every CTA resident).
inline void wg_plan(int mc, int n, int kw, int nsm, size_t ws_floats, int BN, int& S, int& cluster, bool f32out) {
  const int tiles = n / WG_BM * ((mc + BN - 1) / BN), nkb = kw / WG_BK;
  if (WG_NEWPLAN && !f32out && mc <= 128) {
    // as many slices as fill ~128 SMs (>= 4 k-blocks each); a cluster (DSMEM reduce) only where every cluster fits at
    // once (pairs: 66 on H200), else the global-workspace reduce (needs every CTA resident)
    S = std::max(1, std::min(nkb / 4, std::min(nsm, 128) / tiles));
    while (S > 1 && (size_t)S * mc * n > ws_floats) S--;
    cluster = S > 1 && S <= 2 && wg_max_clusters(S) >= tiles ? 1 : 0;
    return;
  }
  cluster = 0;  // v3 plan
  S = std::max(1, std::min(nkb / 16, nsm / tiles));
  if (S > 8) {
    S = std::max(1, std::min(nkb / 4, nsm / tiles));
    while (S > 1 && (size_t)S * mc * n > ws_floats) S--;
    return;
  }
  for (; S > 1; S--)
    if (wg_max_clusters(S) >= tiles) break;
  cluster = S > 1;
}

template <int BN, bool F32>
inline void wg_launch(const CUtensorMap& tx, const WgParams& p, int tiles, int tt, bool pdl,
                      cudaStream_t st) {
  static bool attr = false;
  auto k = wg_kernel<BN, F32>;
  if (!attr) {
    cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)wg_smem<BN>());
    attr = true;
  }
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(tiles, p.S, tt);
  cfg.blockDim = dim3(384);
  cfg.dynamicSmemBytes = wg_smem<BN>();
  cfg.stream = st;
  cudaLaunchAttribute at[2];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = 1;
  at[0].val.clusterDim.y = p.cluster == 1 ? p.S : 1;
  at[0].val.clusterDim.z = 1;
  at[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[1].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at;
  cfg.numAttrs = pdl ? 2 : 1;
  cudaLaunchKernelEx(&cfg, k, tx, p);
}

// y[m][n] = x[m][kx] @ W^T. Wt = W (bf16 [n][kw]; kw = kx, or 2 kx for the router's hi | lo pair, column c reading x
// column c mod kx) pre-tiled by wg_repack; n % 128 == 0, kw % 64 == 0, kx % 64 == 0. out bf16 or fp32 (f32out) [m][n].
// ws: fp32 workspace of ws_floats (used only by a many-slice split with bf16 output; contents never matter); a
// many-slice split with fp32 output (the router) zeroes out with cudaMemsetAsync and adds partials with red.global;
// sync: 2 * nsm unsigned, zeroed once at allocation, self-resetting, private to this call site while it runs.
// Tokens in chunks of 256 (each chunk one launch). pdl: launch with programmatic stream serialization.
// Shared memory 197,728 B per CTA (1 CTA/SM, ~34 KB left for a co-resident kernel), 384 threads, 168 registers.
inline bool wg_gemm(const __nv_bfloat16* Wt, const __nv_bfloat16* x, void* out, bool f32out, float* ws, size_t ws_floats,
                    unsigned* sync, int m, int n, int kx, int kw, int nsm, cudaStream_t st, bool pdl = false,
                    const int* forced = nullptr, unsigned long long* stamps = nullptr) {
  if (n % WG_BM || kw % WG_BK || kx % WG_BK) return false;
  for (int m0 = 0; m0 < m; m0 += 256) {
    const int mc = std::min(256, m - m0), tiles = n / WG_BM;
    int BN = WG_BN256 && mc > 128 ? 256 : 128;
    if (forced) BN = forced[2];
    const int tt = (mc + BN - 1) / BN;
    int S, cluster;
    wg_plan(mc, n, kw, nsm, ws_floats, BN, S, cluster, f32out);
    if (f32out && !cluster && S > 1) cluster = 2;  // FP32 output (router): atomic split into the zeroed output

    if (forced) { S = forced[0]; cluster = forced[1]; }
    if (cluster == 2 && !f32out) return false;
    if (S > 1 && cluster == 0 && tiles * tt * S > nsm) return false;  // the workspace reduce needs every CTA resident
    if (cluster == 2) cudaMemsetAsync((float*)out + (size_t)m0 * n, 0, (size_t)mc * n * sizeof(float), st);
    CUtensorMap tx;
    if (!tm_2d(&tx, x + (size_t)m0 * kx, mc, kx, BN)) return false;
    WgParams p;
    p.out = f32out ? (void*)((float*)out + (size_t)m0 * n) : (void*)((__nv_bfloat16*)out + (size_t)m0 * n);
    p.wt = Wt; p.ws = ws; p.arrive = sync; p.gen = sync + nsm;
    p.m = mc; p.n = n; p.kx = kx; p.kw = kw; p.S = S; p.cluster = cluster; p.stamps = stamps;
    if (BN == 128) { if (f32out) wg_launch<128, true>(tx, p, tiles, tt, pdl, st); else wg_launch<128, false>(tx, p, tiles, tt, pdl, st); }
    else { if (f32out) wg_launch<256, true>(tx, p, tiles, tt, pdl, st); else wg_launch<256, false>(tx, p, tiles, tt, pdl, st); }
  }
  return true;
}

}  // namespace bf16proj

// bf16wg7 (proj_wg_v11: v8 + 16/32-token tiles for decode m 9-32, 16-stage rings): y[m, n] = x[m, k] @ W[n, k]^T for verify-size m (64 < m <= 256), sm_90a, bf16 out.
// Split-K (P7::S > 1, grid y): the S k-slices of a tile form one cluster (1, S, 1); each CTA leaves its fp32 partial in
// shared memory and the W7SplitStore epilogue sums 1/S of the tile over the S partials from DSMEM (rank order).
// Warp-specialized TMA + wgmma pipeline: one elected producer thread issues every stage (x tile, then W tile) on one
// full barrier (1 arrival + the stage's bytes); two consumer warpgroups each run m64 x NW x k16 wgmma per 16 columns,
// keep one stage in flight (wait_group 1) and release the previous stage. Stage/phase are incremental counters, the
// descriptors are built once and advanced in their low 32-bit word (no 64-bit math, no modulo in the loop).
// Tile BM (weight rows, the wgmma A operand) x BN (tokens, B operand): BM 128 = the two warpgroups split the rows;
// BM 64 = they split the tokens. Clusters of 2 (MC): 1 = token-tile pair sharing W (each CTA issues half of every W
// stage, multicast into both), 2 = row-tile pair sharing x (each issues half of every x stage, multicast). With a
// cluster every consumer warpgroup releases a stage in both CTAs (4 arrivals) and each producer, before it leaves,
// waits until both CTAs released its last stages (no CTA exits while its peer may still write into it).
// Epilogue W7Plain: accumulators -> bf16 -> stmatrix.trans into the (drained) ring as [token][row] -> 16 B coalesced
// stores. Any other Epi: the tile lands in the ring as fp32 part[token][BM + 4] (bf16proj::wg's layout) and
// Epi::run(W7Tile, Epi::Params) runs on all 384 threads after a CTA barrier (fused epilogues, e.g. boundary norms).
// PDL: launch_dependents at entry; with p.wfirst the W copies of the first stages go out before griddepcontrol.wait.
// Weights: the pre-tiled layout of bf16proj::wg_repack (16 KB tiles of 128 rows x 64 columns, 128 B swizzle image).
#pragma once
#define W7_SPLITK 1  // this header has P7::S, W7Cfg, w7_plan(m, n) -> W7Cfg, w7_gemm(..., W7Cfg*, stamps, tws, tcnt)
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <algorithm>
#include <type_traits>

#ifndef W7_RING_KB
#define W7_RING_KB 200  // ring budget: stages = min(W7_STMAX, W7_RING_KB KB / stage bytes)
#endif
#ifndef W7_STMAX
#define W7_STMAX 16
#endif
#ifndef W7_EXP
#define W7_EXP 0  // experiments: 1 = consumers skip the MMAs (memory pace), 2 = producer copies nothing (MMA pace)
#endif
#ifndef W7_MUTANT
#define W7_MUTANT 0  // stress controls (must fail): 1 = peer releases ignored (empty counts local only), 2 = release the
                     // current stage right after commit (its MMAs may still read it)
#endif
#ifndef W7_ROT
#define W7_ROT 0  // k-order rotation: CTA (row tile key) starts at k-block key * W7_ROT mod nk (0 = off); spreads the
                  // CTAs reading the same x chunk at the same time
#endif
#ifndef W7_FENCE_EACH
#define W7_FENCE_EACH 1  // wgmma.fence before every stage (else once before the loop)
#endif
namespace bf16wg7 {

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_wait(uint32_t mb, uint32_t par) {
  asm volatile("{ .reg .pred p; W: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1; @!p bra W; }"
               :: "r"(mb), "r"(par) : "memory");
}
#ifndef W7_RARRIVE
#define W7_RARRIVE 0  // remote release arrive: 0 default (.release.cta, as CUTLASS), 1 .relaxed.cluster, 2 .release.cluster
#endif
// .release.cluster here ran the ring at ~0.75 us per stage (2-6x slower): keep the default
__device__ __forceinline__ void w7_rarrive(uint32_t remote) {
  if (W7_RARRIVE == 2) asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];" :: "r"(remote) : "memory");
  else if (W7_RARRIVE == 1) asm volatile("mbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [%0];" :: "r"(remote) : "memory");
  else asm volatile("mbarrier.arrive.shared::cluster.b64 _, [%0];" :: "r"(remote) : "memory");
}
__device__ __forceinline__ unsigned long long gtimer() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
  return t;
}
__device__ __forceinline__ void wgmma_n8(float* d, uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
  asm volatile(
      "{\n.reg .b64 da, db;\n.reg .pred p;\nsetp.eq.u32 p, 1, 1;\nmov.b64 da, {%4, %5};\nmov.b64 db, {%6, %7};\n"
      "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0, %1, %2, %3}, da, db, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi));
}
__device__ __forceinline__ void wgmma_n16(float* d, uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
  asm volatile(
      "{\n.reg .b64 da, db;\n.reg .pred p;\nsetp.eq.u32 p, 1, 1;\nmov.b64 da, {%8, %9};\nmov.b64 db, {%10, %11};\n"
      "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, da, db, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi));
}
__device__ __forceinline__ void wgmma_n32(float* d, uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
  asm volatile(
      "{\n.reg .b64 da, db;\n.reg .pred p;\nsetp.eq.u32 p, 1, 1;\nmov.b64 da, {%16, %17};\nmov.b64 db, {%18, %19};\n"
      "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, da, db, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi));
}
__device__ __forceinline__ void wgmma_n64(float* d, uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
  asm volatile(
      "{\n.reg .b64 da, db;\n.reg .pred p;\nsetp.eq.u32 p, 1, 1;\nmov.b64 da, {%32, %33};\nmov.b64 db, {%34, %35};\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, da, db, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi));
}
__device__ __forceinline__ void wgmma_n128(float* d, uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
  asm volatile(
      "{\n.reg .b64 da, db;\n.reg .pred p;\nsetp.eq.u32 p, 1, 1;\nmov.b64 da, {%64, %65};\nmov.b64 db, {%66, %67};\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, da, db, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi));
}
template <int N> __device__ __forceinline__ void wgmma_n(float* d, uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
  if constexpr (N == 8) wgmma_n8(d, alo, ahi, blo, bhi);
  else if constexpr (N == 16) wgmma_n16(d, alo, ahi, blo, bhi);
  else if constexpr (N == 32) wgmma_n32(d, alo, ahi, blo, bhi);
  else if constexpr (N == 64) wgmma_n64(d, alo, ahi, blo, bhi);
  else wgmma_n128(d, alo, ahi, blo, bhi);
}

struct P7 {  // defaults are safe for hooks: P7 p{} = no split, no tail, all rows bf16
  const __nv_bfloat16* wt = nullptr;  // weights pre-tiled (bf16proj::wg_repack layout; n % 128 == 0, k % 64 == 0)
  __nv_bfloat16* out = nullptr;       // W7Plain: y [m][n] bf16 (hooks write their own outputs)
  int m = 0, n = 0, k = 0;
  int S = 1;                // k slices (grid y; > 1: cluster (1, S, 1), MC 0, epilogue W7SplitStore); <= 0 means 1
  int wfirst = 0;           // stages whose W copy is issued before griddepcontrol.wait (PDL: W never depends on the
                            // previous kernel; x and every global write do). 0 = x and W in stage order from the start
  unsigned long long* stamps = nullptr;  // W7_STAMPS: 8 globaltimer stamps per CTA
  // fp32 rows (W7Plain incl. tail mode, W7SplitStore): rows [0, nf32) go to out32 [m][nf32] as fp32 (nf32 % 64 == 0),
  // rows [nf32, n) to out [m][n] as bf16 (same column index as in y)
  float* out32 = nullptr;
  int nf32 = 0;
  // tail mode (W7Plain, tsl > 0): the grid covers row tiles [0, nmain); row tiles [nmain, n / BM) are split into tsl
  // k-slices, one (tail row tile, slice) per CTA, done first; partials go to tws, the 8-row share of every tail tile
  // is summed by the tsl CTAs that made it (at their end). Needs (n / BM - nmain) * tsl == nmain, BM / tsl == 8.
  int nmain = 0, tsl = 0;
  float* tws = nullptr;      // [tail tiles][tsl][BM][BN] fp32 partials (contents never matter)
  unsigned* tcnt = nullptr;  // [2][tail tiles] counters, zeroed once, self-resetting
};

// What an epilogue hook sees (Epi::run(const W7Tile&, const Epi::Params&), called by all 384 threads after a CTA
// barrier; the ring is drained and free). y tile in shared memory, fp32, token-major like bf16proj::wg's `part`.
struct W7Tile {
  const float* part;      // part[tok * ps + r] = y[t0 + tok][row0 + r], tok < mm, r < bm
  int ps, bm, bn;         // ps = bm + 4 (floats)
  int row0, t0, mm;       // first output column (weight row), first token, valid tokens (<= bn)
  int tile, z;            // blockIdx.x (row tile of bm rows), blockIdx.z (token tile of bn tokens)
  unsigned rank;          // cluster rank (0 without a cluster)
  unsigned char* scratch; // ring bytes after the tile (16 B aligned), free for the hook
  unsigned scratch_bytes;
};
struct W7Plain { struct Params {}; };  // the bf16 store epilogue (stmatrix.trans staging, no fp32 tile, no hook)
struct W7StoreBf16 {  // reference hook (tests the hook path): y tile -> bf16 [m][n]
  struct Params { __nv_bfloat16* out; int n; };
  __device__ static void run(const W7Tile& t, const Params& q) {
    asm volatile("griddepcontrol.wait;" ::: "memory");  // global writes follow the previous kernel
    for (int e = threadIdx.x; e < t.mm * (t.bm / 8); e += blockDim.x) {
      const int tok = e / (t.bm / 8), r = (e - tok * (t.bm / 8)) * 8;
      const float4 a = *(const float4*)(t.part + tok * t.ps + r), b = *(const float4*)(t.part + tok * t.ps + r + 4);
      __nv_bfloat162 h[4] = {__floats2bfloat162_rn(a.x, a.y), __floats2bfloat162_rn(a.z, a.w),
                             __floats2bfloat162_rn(b.x, b.y), __floats2bfloat162_rn(b.z, b.w)};
      *(uint4*)(q.out + (size_t)(t.t0 + tok) * q.n + t.row0 + r) = *(uint4*)h;
    }
  }
};


#ifndef W7GS_MUTANT
#define W7GS_MUTANT 0  // gate mutants (must fail): 1 do not wait for the other slices' publications
#endif
#ifndef W7GS_DELAY_US
#define W7GS_DELAY_US 0  // order probe: slices y > 0 delay their publication by this many us
#endif
// Split-K over grid y WITHOUT a cluster on y (the cluster is the MC 1 token pair): every slice publishes the shares of
// the tile that the other slices finish (fp32, global), arrives on the tile's counter (release; monotonic: S per call,
// the call epoch from a per-CTA counter), waits for all S, then sums its own share over the S partials in slice
// order (its own from shared memory) and stores bf16. No memset, no float atomics, deterministic.
struct W7GSplit {
  struct Params { __nv_bfloat16* out; int n; float* ws; unsigned* cnt; unsigned* ctr; };
  __device__ static void run(const W7Tile& t, const Params& q) {
    const int S = gridDim.y, sl = blockIdx.y;
    const int tid_ = blockIdx.z * gridDim.x + blockIdx.x;
    const int cta = (blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x;
    const int per = t.bm / 8, items = t.mm * per, share = (items + S - 1) / S;
    unsigned* sc = (unsigned*)t.scratch;
    if (threadIdx.x == 0) {
      const unsigned ep = q.ctr[cta] + 1;
      q.ctr[cta] = ep;  // read by the next call (kernel boundary orders it)
      sc[0] = ep;
    }
    asm volatile("griddepcontrol.wait;" ::: "memory");  // global writes follow the previous kernel
    float* mine = q.ws + ((size_t)tid_ * S + sl) * t.bn * t.bm;
    if (W7GS_DELAY_US > 0 && sl > 0) {
      unsigned long long d0, d1;
      asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(d0));
      do { asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(d1)); } while (d1 - d0 < (unsigned long long)W7GS_DELAY_US * 1000ull);
    }
    for (int e = threadIdx.x; e < items; e += blockDim.x) {
      if (e / share == sl) continue;
      const int tok = e / per, r = (e - tok * per) * 8;
      const float4 u = *(const float4*)(t.part + tok * t.ps + r), v = *(const float4*)(t.part + tok * t.ps + r + 4);
      *(float4*)(mine + tok * t.bm + r) = u;
      *(float4*)(mine + tok * t.bm + r + 4) = v;
    }
    __syncthreads();
    const unsigned ep = sc[0];
    if (threadIdx.x == 0) {
      asm volatile("fence.acq_rel.gpu;" ::: "memory");
      asm volatile("red.relaxed.gpu.global.add.u32 [%0], 1;" :: "l"(q.cnt + tid_) : "memory");
      unsigned v;
      do { asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(q.cnt + tid_) : "memory"); }
      while (!(W7GS_MUTANT & 1) && v < (unsigned)S * ep);
    }
    __syncthreads();
    const int ea = sl * share, eb = min(items, ea + share);
    for (int e = ea + (int)threadIdx.x; e < eb; e += blockDim.x) {
      const int tok = e / per, r = (e - tok * per) * 8;
      float4 u = make_float4(0.f, 0.f, 0.f, 0.f), v = u;
      for (int j = 0; j < S; j++) {
        float4 a_, b_;
        if (j == sl) {
          a_ = *(const float4*)(t.part + tok * t.ps + r);
          b_ = *(const float4*)(t.part + tok * t.ps + r + 4);
        } else {
          const float* src = q.ws + ((size_t)tid_ * S + j) * t.bn * t.bm + tok * t.bm + r;
          asm volatile("ld.relaxed.gpu.global.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(a_.x), "=f"(a_.y), "=f"(a_.z), "=f"(a_.w) : "l"(src) : "memory");
          asm volatile("ld.relaxed.gpu.global.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(b_.x), "=f"(b_.y), "=f"(b_.z), "=f"(b_.w) : "l"(src + 4) : "memory");
        }
        if (j == 0) { u = a_; v = b_; }
        else { u.x += a_.x; u.y += a_.y; u.z += a_.z; u.w += a_.w; v.x += b_.x; v.y += b_.y; v.z += b_.z; v.w += b_.w; }
      }
      __nv_bfloat162 h[4] = {__floats2bfloat162_rn(u.x, u.y), __floats2bfloat162_rn(u.z, u.w),
                             __floats2bfloat162_rn(v.x, v.y), __floats2bfloat162_rn(v.z, v.w)};
      *(uint4*)(q.out + (size_t)(t.t0 + tok) * q.n + t.row0 + r) = *(uint4*)h;
    }
  }
};
struct W7SplitStore {  // split-K: sum 1/S of the tile over the cluster's S fp32 partials (DSMEM, rank order) -> bf16
  struct Params { __nv_bfloat16* out; int n; float* out32 = nullptr; int nf32 = 0; };
  __device__ static void run(const W7Tile& t, const Params& q) {
    constexpr int SMAX = 8;
    asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
    const int S = gridDim.y, sl = blockIdx.y;  // cluster (1, S, 1): rank = blockIdx.y
    const int per = t.bm / 8, items = t.mm * per, share = (items + S - 1) / S;
    const int ea = sl * share, eb = min(items, ea + share);
    const uint32_t la = smem_u32(t.part);
    uint32_t rb[SMAX];  // every rank's tile base in the cluster window
#pragma unroll
    for (int j = 0; j < SMAX; j++)
      if (j < S) asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rb[j]) : "r"(la), "r"(j));
    asm volatile("griddepcontrol.wait;" ::: "memory");  // global writes follow the previous kernel
    for (int e = ea + (int)threadIdx.x; e < eb; e += blockDim.x) {
      const int tok = e / per, r = (e - tok * per) * 8;
      const uint32_t off = (uint32_t)(tok * t.ps + r) * 4;
      float4 a[SMAX], b[SMAX];
#pragma unroll
      for (int j = 0; j < SMAX; j++)  // all S remote loads in flight before any add
        if (j < S) {
          asm volatile("ld.shared::cluster.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(a[j].x), "=f"(a[j].y), "=f"(a[j].z), "=f"(a[j].w) : "r"(rb[j] + off) : "memory");
          asm volatile("ld.shared::cluster.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(b[j].x), "=f"(b[j].y), "=f"(b[j].z), "=f"(b[j].w) : "r"(rb[j] + off + 16) : "memory");
        }
      float4 u = a[0], v = b[0];
#pragma unroll
      for (int j = 1; j < SMAX; j++)
        if (j < S) {
          u.x += a[j].x; u.y += a[j].y; u.z += a[j].z; u.w += a[j].w;
          v.x += b[j].x; v.y += b[j].y; v.z += b[j].z; v.w += b[j].w;
        }
      if (t.row0 + r < q.nf32) {
        float* o = q.out32 + (size_t)(t.t0 + tok) * q.nf32 + t.row0 + r;
        *(float4*)o = u;
        *(float4*)(o + 4) = v;
      } else {
        __nv_bfloat162 h[4] = {__floats2bfloat162_rn(u.x, u.y), __floats2bfloat162_rn(u.z, u.w),
                               __floats2bfloat162_rn(v.x, v.y), __floats2bfloat162_rn(v.z, v.w)};
        *(uint4*)(q.out + (size_t)(t.t0 + tok) * q.n + t.row0 + r) = *(uint4*)h;
      }
    }
    asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");  // peers done reading
  }
};

template <int BM, int BN> __host__ __device__ constexpr uint32_t w7_sbytes() { return (uint32_t)(BM + BN) * 64 * 2; }
template <int BM, int BN> __host__ __device__ constexpr int w7_st() {
  return (int)((W7_RING_KB * 1024u) / w7_sbytes<BM, BN>()) < W7_STMAX ? (int)((W7_RING_KB * 1024u) / w7_sbytes<BM, BN>()) : W7_STMAX;
}
template <int BM, int BN> __host__ __device__ constexpr size_t w7_smem() {
  return (size_t)w7_st<BM, BN>() * w7_sbytes<BM, BN>() + 1024 + 16 * w7_st<BM, BN>();
}

#ifdef W7_STAMPS
#define W7_STAMP(i, who) do { if (p.stamps && threadIdx.x == (who)) p.stamps[((blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x) * 8 + (i)] = gtimer(); } while (0)
#else
#define W7_STAMP(i, who) do { } while (0)
#endif

// grid (n / BM, S, ceil(m / BN)); cluster (2, 1, 1) for MC 2, (1, 1, 2) for MC 1, (1, S, 1) for S > 1; 384 threads
template <int BM, int BN, int MC, class Epi>
__global__ void __launch_bounds__(384, 1) w7_kernel(const __grid_constant__ CUtensorMap tmX, const P7 p,
                                                     const typename Epi::Params q) {
  constexpr bool PLAIN = std::is_same<Epi, W7Plain>::value;
  constexpr int ST = w7_st<BM, BN>();
  constexpr int NW = BM == 128 ? BN : BN / 2;  // wgmma N of one consumer warpgroup
  constexpr uint32_t AB = BM * 64 * 2, BB = BN * 64 * 2, SB = AB + BB;
  constexpr int RS = 144;      // bf16 staging row stride (bytes): 64 rows + 16 B pad (conflict-free stmatrix rows)
  constexpr int PS = BM + 4;   // fp32 tile row stride (floats): conflict-free accumulator stores
  static_assert(ST >= 2, "ring");
  static_assert(2 * NW * 272 + BN * 32 <= ST * SB && BN * PS * 4 <= ST * SB, "the epilogue tile fits the ring");
  extern __shared__ __align__(1024) unsigned char w7_raw[];
  unsigned char* sm = (unsigned char*)(((uintptr_t)w7_raw + 1023) & ~(uintptr_t)1023);
  const uint32_t sA = smem_u32(sm), sB = sA + ST * AB;
  const uint32_t full = sB + ST * BB, empty = full + ST * 8;
  const int wg = __shfl_sync(0xffffffffu, (int)(threadIdx.x >> 7), 0);  // warp-uniform for the compiler
  const int rt = blockIdx.x, t0 = blockIdx.z * BN;  // row tile (BM rows), first token
  const int pS = p.S > 0 ? p.S : 1;
  const int nkt = p.k >> 6, kb0 = (int)((long)blockIdx.y * nkt / pS), nk = (int)((long)(blockIdx.y + 1) * nkt / pS) - kb0;
  // tail unit of this CTA (tail mode): tail row tile trt, slice tq, k-blocks [kq0, kq0 + ntl); tail tile index tT
  const int tsl = PLAIN ? p.tsl : 0;
  const int trt = tsl ? p.nmain + rt / tsl : 0, tq = tsl ? rt % tsl : 0, tT = tsl ? (rt / tsl) * gridDim.z + blockIdx.z : 0;
  const int kq0 = tsl ? tq * nkt / tsl : 0, ntl = tsl ? (tq + 1) * nkt / tsl - kq0 : 0;
  const int NT = ntl + nk;  // stages: the tail unit's, then the main tile's
  uint32_t rank = 0;
  if (MC) asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));

  W7_STAMP(0, 0);
  asm volatile("griddepcontrol.launch_dependents;");
  if (threadIdx.x == 0) {
    asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&tmX) : "memory");
    for (int i = 0; i < ST; i++) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(full + i * 8));
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(empty + i * 8), "r"(MC && W7_MUTANT != 1 ? 4 : 2));
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (MC) asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
#ifdef W7_SMID
  if (p.stamps && threadIdx.x == 0) {
    unsigned sid;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(sid));
    p.stamps[((blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x) * 8 + 1] = sid;
  }
#else
  W7_STAMP(1, 0);
#endif

  if (wg == 0) {
    if (threadIdx.x == 0) {  // the producer
      // W tile (rt, kb): BM 128 = the whole 16 KB tile rt; BM 64 = half (rt & 1) of tile rt / 2
      const char* wsrc = (const char*)p.wt + ((size_t)(BM == 128 ? rt : rt >> 1) * nkt + kb0) * 16384 + (BM == 128 ? 0 : (rt & 1) * 8192);
      const int rot = W7_ROT ? (int)(((unsigned)(MC == 2 ? rt >> 1 : rt) * (unsigned)W7_ROT) % (unsigned)nk) : 0;
      auto rk = [&](int i) { const int v = i + rot; return v >= nk ? v - nk : v; };  // the pair (MC) shares rot
      const char* wtail = (const char*)p.wt + ((size_t)(BM == 128 ? trt : trt >> 1) * nkt + kq0) * 16384 + (BM == 128 ? 0 : (trt & 1) * 8192);
      auto issue_w = [&](int i, int s) {
        const char* src = i < ntl ? wtail + (size_t)i * 16384 : wsrc + (size_t)rk(i - ntl) * 16384;
        if (MC == 1)  // my half of the rows, into both CTAs
          asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1], %2, [%3], %4;"
                       :: "r"(sA + s * AB + rank * (AB / 2)), "l"(src + rank * (AB / 2)), "r"(AB / 2), "r"(full + s * 8),
                          "h"((unsigned short)3) : "memory");
        else
          asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                       :: "r"(sA + s * AB), "l"(src), "r"(AB), "r"(full + s * 8) : "memory");
      };
      auto xcol = [&](int i) { return (i < ntl ? kq0 + i : kb0 + rk(i - ntl)) << 6; };
      auto issue_x = [&](int i, int s) {
        if (MC == 2)  // my half of the tokens, into both CTAs
          asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;"
                       :: "r"(sB + s * BB + rank * (BB / 2)), "l"(&tmX), "r"(xcol(i)), "r"(t0 + (int)rank * (BN / 2)),
                          "r"(full + s * 8), "h"((unsigned short)3) : "memory");
        else
          asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                       :: "r"(sB + s * BB), "l"(&tmX), "r"(xcol(i)), "r"(t0), "r"(full + s * 8) : "memory");
      };
      const int pre = W7_EXP == 2 ? 0 : min(p.wfirst, min(ST, NT));
      for (int i = 0; i < pre; i++) {
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(full + i * 8), "r"(SB) : "memory");
        issue_w(i, i);
      }
      asm volatile("griddepcontrol.wait;" ::: "memory");
      int s = 0;
      uint32_t ph = 0;
      for (int i = 0; i < NT; i++) {
        if (i < pre) {
          issue_x(i, s);
        } else {
          if (i >= ST) mbar_wait(empty + s * 8, ph ^ 1);
          if (W7_EXP == 2) {
            asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(full + s * 8) : "memory");
          } else {
            asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(full + s * 8), "r"(SB) : "memory");
            issue_x(i, s);
            issue_w(i, s);
          }
        }
        if (++s == ST) { s = 0; ph ^= 1; }
      }
      if (MC)  // both CTAs' consumers released my last stages: the peer received everything I multicast into it
        for (int j = NT > ST ? NT - ST : 0; j < NT; j++) mbar_wait(empty + (j % ST) * 8, (j / ST) & 1);
    }
    __syncwarp();
    if (PLAIN && tsl && (threadIdx.x >> 5) == 1) {  // tail mode: publish this CTA's tail partial (release, gpu scope)
      asm volatile("bar.sync 4, 288;" ::: "memory");  // the consumers' partial stores are issued (bar.arrive)
      if (threadIdx.x == 32) asm volatile("red.release.gpu.global.add.u32 [%0], 1;" :: "l"(p.tcnt + tT) : "memory");
    }
    if (PLAIN) return;
  } else {
    // consumers: warpgroup c owns rows [64 c, 64 c + 64) (BM 128) or tokens [c BN / 2, (c + 1) BN / 2) (BM 64)
    const int c = wg - 1;
    const uint32_t aoff = BM == 128 ? c * 64 * 128 : 0, boff = BM == 128 ? 0 : c * (BN / 2) * 128;
    // K-major, 128 B swizzle, 8-row atoms 1024 B apart: lo = start >> 4 | LBO 1 << 16; hi = SBO 64 | 128 B swizzle << 30
    const uint32_t alo0 = ((sA + aoff) & 0x3FFFF) >> 4 | (1u << 16), blo0 = ((sB + boff) & 0x3FFFF) >> 4 | (1u << 16);
    const uint32_t dhi = (1024u >> 4) | (1u << 30);
    uint32_t peer_empty = 0;
    if (MC) asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(peer_empty) : "r"(empty), "r"(rank ^ 1u));
    const bool rel = (threadIdx.x & 127) == 0;
    float acc[NW / 2];
#pragma unroll
    for (int i = 0; i < NW / 2; i++) acc[i] = 0.f;
    if (!W7_FENCE_EACH) asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
    int s = 0, sp = 0;
    bool pend = false;  // stage sp still to be released
    uint32_t ph = 0;
    for (int i = 0; i < NT; i++) {
      mbar_wait(full + s * 8, ph);
      if (i == 0) W7_STAMP(2, 128);
      if (i == NT / 2) W7_STAMP(3, 128);
      if (i == NT - 1) W7_STAMP(4, 128);
      if (W7_FENCE_EACH) asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
      const uint32_t alo = alo0 + s * (AB >> 4), blo = blo0 + s * (BB >> 4);
#pragma unroll
      for (int kk = 0; kk < 4; kk++)
        if (W7_EXP != 1) wgmma_n<NW>(acc, alo + 2 * kk, dhi, blo + 2 * kk, dhi);
      asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
      if (W7_MUTANT == 2 && rel) {
        asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(empty + s * 8) : "memory");
        if (MC) w7_rarrive(peer_empty + s * 8);
      }
      asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");  // the previous stage's MMAs are complete
      if (W7_MUTANT != 2 && pend && rel) {
        asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(empty + sp * 8) : "memory");
        if (MC && W7_MUTANT != 1) w7_rarrive(peer_empty + sp * 8);
      }
      sp = s;
      pend = true;
      if (PLAIN && i == ntl - 1) {  // tail unit done: its partial to tws, then the main tile from zero
        asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
        if (rel) {
          asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(empty + s * 8) : "memory");
          if (MC) w7_rarrive(peer_empty + s * 8);
        }
        pend = false;
#pragma unroll
        for (int r = 0; r < NW / 2; r++) asm volatile("" : "+f"(acc[r])::"memory");
        const int w4t = (threadIdx.x >> 5) & 3, lnt = threadIdx.x & 31;
        const int rb = (BM == 128 ? c * 64 : 0) + w4t * 16 + (lnt >> 2), tb = (BM == 128 ? 0 : c * (BN / 2)) + (lnt & 3) * 2;
        float* dst = p.tws + (size_t)(tT * tsl + tq) * (BM * BN);
#pragma unroll
        for (int j = 0; j < NW / 8; j++) {
          *(float2*)(dst + (size_t)rb * BN + tb + j * 8) = make_float2(acc[4 * j], acc[4 * j + 1]);
          *(float2*)(dst + (size_t)(rb + 8) * BN + tb + j * 8) = make_float2(acc[4 * j + 2], acc[4 * j + 3]);
        }
#pragma unroll
        for (int r = 0; r < NW / 2; r++) acc[r] = 0.f;
        asm volatile("bar.arrive 4, 288;" ::: "memory");  // the release warp publishes the partial
        if (W7_FENCE_EACH == 0) asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
      }
      if (++s == ST) { s = 0; ph ^= 1; }
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
    if (W7_MUTANT != 2 && pend && rel) {
      asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(empty + sp * 8) : "memory");
      if (MC && W7_MUTANT != 1) w7_rarrive(peer_empty + sp * 8);
    }
    W7_STAMP(5, 128);
#pragma unroll
    for (int r = 0; r < NW / 2; r++) asm volatile("" : "+f"(acc[r])::"memory");
    asm volatile("bar.sync 1, 256;" ::: "memory");  // both warpgroups' MMAs have read the ring for the last time
    // warp w4 of the warpgroup holds rows 16 w4 + lane / 4 (+ 8), tokens 8 j + 2 (lane % 4) (+ 1) of its 64 x NW part
    const int w4 = (threadIdx.x >> 5) & 3, lane = threadIdx.x & 31;
    if constexpr (PLAIN) {  // bf16 [token][64 rows] per warpgroup via stmatrix.trans, then 16 B coalesced stores
      const uint32_t stg = sA + c * NW * 272;  // per-warpgroup staging (room for the fp32 form)
      const int r0 = rt * BM + (BM == 128 ? c * 64 : 0), tw = t0 + (BM == 128 ? 0 : c * (BN / 2));
      const int tl = threadIdx.x & 127;
      if (r0 < p.nf32) {  // fp32 rows: [token][64 rows] fp32 (68-float rows: conflict-free), 16 B stores to out32
        const int rb = w4 * 16 + (lane >> 2), tb = (lane & 3) * 2;
#pragma unroll
        for (int j = 0; j < NW / 8; j++)
#pragma unroll
          for (int e = 0; e < 4; e++)
            asm volatile("st.shared.f32 [%0], %1;" :: "r"(stg + ((tb + j * 8 + (e & 1)) * 68 + rb + (e >> 1) * 8) * 4), "f"(acc[j * 4 + e]) : "memory");
        asm volatile("bar.sync %0, 128;" :: "r"(2 + c) : "memory");
        asm volatile("griddepcontrol.wait;" ::: "memory");
        for (int q = tl; q < NW * 16; q += 128) {
          const int tok = q >> 4, ch = q & 15;
          if (tw + tok < p.m) {
            float4 v;
            asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(stg + tok * 272 + ch * 16));
            *(float4*)(p.out32 + (size_t)(tw + tok) * p.nf32 + r0 + ch * 4) = v;
          }
        }
      } else {
        const int qm = lane >> 3, rr = lane & 7;
        const uint32_t a0 = stg + (8 * (qm >> 1) + rr) * RS + (16 * w4 + 8 * (qm & 1)) * 2;
#pragma unroll
        for (int j2 = 0; j2 < NW / 16; j2++) {
          uint32_t r[4];
#pragma unroll
          for (int u = 0; u < 4; u++) {
            __nv_bfloat162 h = __floats2bfloat162_rn(acc[8 * j2 + 2 * u], acc[8 * j2 + 2 * u + 1]);
            r[u] = *(uint32_t*)&h;
          }
          asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"
                       :: "r"(a0 + j2 * 16 * RS), "r"(r[0]), "r"(r[1]), "r"(r[2]), "r"(r[3]) : "memory");
        }
        if constexpr ((NW / 8) % 2) {  // the odd last 8-token block (NW 8): matrices (rows lo, rows hi)
          constexpr int j = NW / 8 - 1;
          uint32_t r[2];
#pragma unroll
          for (int u = 0; u < 2; u++) {
            __nv_bfloat162 h = __floats2bfloat162_rn(acc[4 * j + 2 * u], acc[4 * j + 2 * u + 1]);
            r[u] = *(uint32_t*)&h;
          }
          asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0], {%1, %2};"
                       :: "r"(stg + (8 * j + rr) * RS + (16 * w4 + 8 * (qm & 1)) * 2), "r"(r[0]), "r"(r[1]) : "memory");
        }
      asm volatile("bar.sync %0, 128;" :: "r"(2 + c) : "memory");
      W7_STAMP(6, 128);
      asm volatile("griddepcontrol.wait;" ::: "memory");  // global writes follow the previous kernel
      for (int qq = tl; qq < NW * 8; qq += 128) {
        const int tok = qq >> 3, ch = qq & 7;
        if (tw + tok < p.m) {
          uint4 v;
          asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(stg + tok * RS + ch * 16));
          *(uint4*)(p.out + (size_t)(tw + tok) * p.n + r0 + ch * 8) = v;
        }
      }
      }
      W7_STAMP(7, 128);
      if (PLAIN && tsl) {  // tail mode: my 8-row share of tail tile tT, summed over its tsl partials in slice order
        const int ct = threadIdx.x - 128;  // 0..255
        const int ntt = (p.n / BM - p.nmain) * gridDim.z;  // tail tiles
        if (ct == 0) {
          unsigned v;
          do { asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p.tcnt + tT) : "memory"); } while (v < (unsigned)tsl);
        }
        asm volatile("bar.sync 1, 256;" ::: "memory");
        const int R = BM / tsl, rr0 = tq * R;  // R = 8
        const uint32_t stg2 = sA + 2 * NW * 272;  // [BN tokens][8 rows] staging after the main tile's (bf16 or fp32)
        const bool f32 = trt * BM + rr0 < p.nf32;
        for (int e = ct; e < R * (BN / 4); e += 256) {
          const int row = rr0 + e / (BN / 4), tok = (e % (BN / 4)) * 4;
          float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
          for (int j = 0; j < tsl; j++) {
            const float4 v = __ldcg((const float4*)(p.tws + ((size_t)(tT * tsl + j) * BM + row) * BN + tok));
            a.x += v.x; a.y += v.y; a.z += v.z; a.w += v.w;
          }
          const float f[4] = {a.x, a.y, a.z, a.w};
#pragma unroll
          for (int u = 0; u < 4; u++) {
            if (f32) {
              asm volatile("st.shared.f32 [%0], %1;" :: "r"(stg2 + (tok + u) * 32 + (row - rr0) * 4), "f"(f[u]));
            } else {
              const __nv_bfloat16 h = __float2bfloat16_rn(f[u]);
              asm volatile("st.shared.b16 [%0], %1;" :: "r"(stg2 + (tok + u) * 16 + (row - rr0) * 2), "h"(*(const unsigned short*)&h));
            }
          }
        }
        asm volatile("bar.sync 1, 256;" ::: "memory");
        if (f32) {
          if (t0 + (ct >> 1) < p.m) {
            uint4 v;
            asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(stg2 + ct * 16));
            *(uint4*)(p.out32 + (size_t)(t0 + (ct >> 1)) * p.nf32 + (size_t)trt * BM + rr0 + (ct & 1) * 4) = v;
          }
        } else if (ct < BN && t0 + ct < p.m) {
          uint4 v;
          asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(stg2 + ct * 16));
          *(uint4*)(p.out + (size_t)(t0 + ct) * p.n + (size_t)trt * BM + rr0) = v;
        }
        if (ct == 0) {  // the last of the tsl readers resets both counters for the next call
          unsigned old;
          asm volatile("atom.relaxed.gpu.global.add.u32 %0, [%1], 1;" : "=r"(old) : "l"(p.tcnt + ntt + tT) : "memory");
          if (old == (unsigned)tsl - 1) {
            p.tcnt[tT] = 0;
            p.tcnt[ntt + tT] = 0;
          }
        }
      }
      return;
    } else {  // fp32 tile part[tok * PS + row] (whole CTA tile) for the hook
      float* part = (float*)sm;
      const int rb = (BM == 128 ? c * 64 : 0) + w4 * 16 + (lane >> 2), tb = (BM == 128 ? 0 : c * (BN / 2)) + (lane & 3) * 2;
#pragma unroll
      for (int j = 0; j < NW / 8; j++)
#pragma unroll
        for (int e = 0; e < 4; e++) part[(tb + j * 8 + (e & 1)) * PS + rb + (e >> 1) * 8] = acc[j * 4 + e];
    }
  }
  if constexpr (!PLAIN) {
    __syncthreads();
    W7_STAMP(6, 128);
    W7Tile t;
    t.part = (const float*)sm; t.ps = PS; t.bm = BM; t.bn = BN;
    t.row0 = rt * BM; t.t0 = t0; t.mm = min(BN, p.m - t0);
    t.tile = rt; t.z = blockIdx.z; t.rank = rank;
    t.scratch = sm + ((BN * PS * 4 + 15) & ~15);
    t.scratch_bytes = ST * SB - ((BN * PS * 4 + 15) & ~15);
    Epi::run(t, q);
    W7_STAMP(7, 128);
  }
}

typedef CUresult (*TmEncodeFn)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                               const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                               CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
inline TmEncodeFn tm_encode_fn() {
  static TmEncodeFn fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", (void**)&fn, 12000, cudaEnableDefault, &q);
  }
  return fn;
}
// The x tensor map of a config: bf16 [m][k] row-major, box {64 columns, BN (MC 2: BN / 2) tokens}, 128 B swizzle,
// zero fill out of bounds (partial token tiles)
inline bool w7_tmap(CUtensorMap* tm, const void* x, int m, int k, int BN, int MC) {
  cuuint64_t dims[2] = {(cuuint64_t)k, (cuuint64_t)m}, strides[1] = {(cuuint64_t)k * 2};
  cuuint32_t box[2] = {64, (cuuint32_t)(MC == 2 ? BN / 2 : BN)}, es[2] = {1, 1};
  return tm_encode_fn()(tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, (void*)x, dims, strides, box, es,
                        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE,
                        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

// One config, any epilogue. MC 1 needs an even number of token tiles, MC 2 an even number of row tiles (n / BM).
template <int BM, int BN, int MC, class Epi>
inline cudaError_t w7_launch(const CUtensorMap& tx, const P7& p, const typename Epi::Params& q, bool pdl, cudaStream_t st) {
  static bool attr = false;
  auto k = w7_kernel<BM, BN, MC, Epi>;
  if (!attr) {
    cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)w7_smem<BM, BN>());
    attr = true;
  }
  const int tt = (p.m + BN - 1) / BN;
  if ((MC == 1 && (tt & 1)) || (MC == 2 && ((p.n / BM) & 1)) || (p.S > 1 && MC) || (p.nf32 % 64) || p.nf32 > p.n)
    return cudaErrorInvalidConfiguration;
  cudaLaunchConfig_t cfg{};
  const int pS = p.S > 0 ? p.S : 1;
  cfg.gridDim = dim3(p.tsl ? p.nmain : p.n / BM, pS, tt);
  cfg.blockDim = dim3(384);
  cfg.dynamicSmemBytes = w7_smem<BM, BN>();
  cfg.stream = st;
  cudaLaunchAttribute at[2];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = MC == 2 ? 2 : 1;
  at[0].val.clusterDim.y = pS;
  at[0].val.clusterDim.z = MC == 1 ? 2 : 1;
  at[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[1].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at;
  cfg.numAttrs = pdl ? 2 : 1;
  return cudaLaunchKernelEx(&cfg, k, tx, p, q);
}


// MC 1 token pairs (cluster (1, 1, 2)) x S k slices on grid y without a cluster, global split epilogue
template <int BM, int BN>
inline cudaError_t w7gs_launch(const CUtensorMap& tx, const P7& p, const W7GSplit::Params& q, cudaStream_t st) {
  auto k = w7_kernel<BM, BN, 1, W7GSplit>;
  cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)w7_smem<BM, BN>());
  const int tt = (p.m + BN - 1) / BN;
  if ((tt & 1) || p.S < 2) return cudaErrorInvalidConfiguration;
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(p.n / BM, p.S, tt);
  cfg.blockDim = dim3(384);
  cfg.dynamicSmemBytes = w7_smem<BM, BN>();
  cfg.stream = st;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = 1;
  at[0].val.clusterDim.y = 1;
  at[0].val.clusterDim.z = 2;
  cfg.attrs = at;
  cfg.numAttrs = 1;
  return cudaLaunchKernelEx(&cfg, k, tx, p, q);
}
inline cudaError_t w7gs_gemm(const __nv_bfloat16* Wt, const __nv_bfloat16* x, __nv_bfloat16* out, int m, int n, int k,
                             int BM, int BN, int S, float* ws, unsigned* cnt, unsigned* ctr, cudaStream_t st) {
  if (n % BM || k % 64 || m < 1) return cudaErrorInvalidValue;
  CUtensorMap tx;
  if (!w7_tmap(&tx, x, m, k, BN, 1)) return cudaErrorInvalidValue;
  P7 p{};
  p.wt = Wt; p.out = out; p.m = m; p.n = n; p.k = k; p.S = S; p.wfirst = 0;
  p.nmain = n / BM;
  W7GSplit::Params q{out, n, ws, cnt, ctr};
  if (BM == 128 && BN == 64) return w7gs_launch<128, 64>(tx, p, q, st);
  if (BM == 128 && BN == 128) return w7gs_launch<128, 128>(tx, p, q, st);
  return cudaErrorInvalidValue;
}
// Clusters of cs CTAs of this kernel family (1 CTA/SM) resident at once, cached.
inline int w7_max_clusters(int cs) {
  static int cache[9] = {0};
  if (cs < 1 || cs > 8) return 0;
  if (!cache[cs]) {
    auto k = w7_kernel<128, 128, 0, W7SplitStore>;
    cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)w7_smem<128, 128>());
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(cs * 16);
    cfg.blockDim = dim3(384);
    cfg.dynamicSmemBytes = w7_smem<128, 128>();
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = cs;
    at[0].val.clusterDim.y = 1;
    at[0].val.clusterDim.z = 1;
    cfg.attrs = at;
    cfg.numAttrs = 1;
    int n = 0;
    if (cudaOccupancyMaxActiveClusters(&n, k, &cfg) != cudaSuccess) n = -1;
    cache[cs] = n;
  }
  return cache[cs];
}

struct W7Cfg { int BM, BN, MC, S, nmain, tsl; };  // nmain/tsl: tail mode (0 = off)

// Config for (m, n), measured (wg7bench, judge-like local, 2026-11-03), never more than nsm CTAs (1 CTA/SM: a second
// wave doubles the time).
// - 64-token tiles up to 128 tokens, 128 above; the token-tile pair shares W (MC 1: W crosses HBM -> L2 -> SM once).
// - 128-row tiles while they give >= 96 CTAs, else 64-row tiles if those still fit one wave.
// - 64-row tiles one wave too many (n 4608 at m 256: 144 tiles): tail mode when the row tiles split 8:1 (64 main row
//   tiles x 2 token tiles = 128 CTAs, each also does one k-slice of the 8 tail row tiles) and tail buffers are
//   given; else 128-row tiles.
// - Too few CTAs (or 64-row tiles needed) and one token tile of 128 (m <= 128): split K over clusters of S <= 3
//   (fp32 partials reduced from DSMEM), 64-row tiles first (half the partial): qkv m 128 (64x128, S 3: 15.6 us vs
//   v4 17.1), pooler m 128 (64x128, S 2: 22.9), n 4608 m 128 (128x128, S 3: 26.8). No split at 2 token tiles (W
//   would cross HBM twice).
inline W7Cfg w7_plan(int m, int n, int nsm = 132, bool tail_ok = false, int k = 0) {
  if (m <= 32) {  // decode (wg7bench 2026-11-03): 64-row tiles x 16/32 tokens; x shared by row-tile pairs only for long
                  // k (unpooler m 16: 17.8 vs 18.5 us; o: the pair's cluster barrier costs more than it saves);
                  // too few 64-row tiles: split K (pooler: 64-row S 2 19.3 / 20.0 us; qkv: 128-row x 32 S 3 12.4 / 12.9)
    const int tiles = n / 64;
    W7Cfg d{64, m <= 16 ? 16 : 32, k >= 2048 ? 2 : 0, 1, 0, 0};
    if (tiles >= 96 && tiles <= nsm) return d;
    if (tiles < 48 && w7_max_clusters(3) >= n / 128) { d.BM = 128; d.BN = 32; d.MC = 0; d.S = 3; return d; }
    const int s = std::min(3, nsm / tiles);
    if (s >= 2 && w7_max_clusters(s) >= tiles) { d.MC = 0; d.S = s; }
    return d;
  }
  W7Cfg c{128, m <= 128 ? 64 : 128, 0, 1, 0, 0};
  const int tt = (m + c.BN - 1) / c.BN;
  c.MC = (tt & 1) ? 0 : 1;
  c.BM = n / 128 * tt >= 96 ? 128 : 64;
  if (n / c.BM * tt > nsm) {
    const int nt = n / 64;
    if (tail_ok && c.BM == 64 && nt % 9 == 0 && nt / 9 * 8 * tt <= nsm) { c.nmain = nt / 9 * 8; c.tsl = 8; return c; }
    c.BM = 128;
  }
  if ((c.BM == 64 || n / c.BM * tt < 96) && m <= 128) {
    for (int bm = 64; bm <= 128; bm += 64) {
      const int tiles = n / bm, s = std::min(3, nsm / tiles);
      if (s >= 2 && w7_max_clusters(s) >= tiles) { c.BM = bm; c.BN = 128; c.MC = 0; c.S = s; return c; }
    }
  }
  return c;
}

// y[m][n] = x[m][k] @ W^T, bf16 out. Wt pre-tiled (bf16proj::wg_repack); n % 128 == 0, k % 64 == 0, m <= 256 (one
// wave). cfg: forced W7Cfg. pdl: programmatic stream serialization (W of the first stages before the wait).
// tws / tcnt: tail-mode buffers (fp32 >= w7_tail_floats(m, n), unsigned 2 * 64 zeroed once); null = no tail mode.
// out32 / nf32: rows [0, nf32) of y as fp32 into out32 [m][nf32] (nf32 % 64 == 0), the rest bf16 into out.
inline size_t w7_tail_floats(int m, int n) { return (size_t)(n / 64) * 128 * 8 * ((m + 127) / 128) * 64 / 9 + 64 * 128 * 8; }
inline cudaError_t w7_gemm(const __nv_bfloat16* Wt, const __nv_bfloat16* x, __nv_bfloat16* out, int m, int n, int k,
                           cudaStream_t st, bool pdl = false, const W7Cfg* cfg = nullptr,
                           unsigned long long* stamps = nullptr, float* tws = nullptr, unsigned* tcnt = nullptr,
                           float* out32 = nullptr, int nf32 = 0) {
  if (n % 128 || k % 64 || m < 1) return cudaErrorInvalidValue;
  W7Cfg c = cfg ? *cfg : w7_plan(m, n, 132, tws && tcnt, k);
  int BM = c.BM, BN = c.BN, MC = c.MC, S = c.S;
  const int tt = (m + BN - 1) / BN;
  if (MC == 1 && (tt & 1)) MC = 0;
  if (MC == 2 && ((n / BM) & 1)) MC = 0;
  if (S > 1) MC = 0;
  if (S > 1 && (S > 8 || w7_max_clusters(S) < n / BM * tt)) return cudaErrorInvalidConfiguration;  // all resident
  if (c.tsl && (!tws || !tcnt || S > 1 || BM / c.tsl != 8 || (n / BM - c.nmain) * c.tsl != c.nmain)) return cudaErrorInvalidConfiguration;
  CUtensorMap tx;
  if (!w7_tmap(&tx, x, m, k, BN, MC)) return cudaErrorInvalidValue;
  P7 p{};
  p.wt = Wt; p.out = out; p.m = m; p.n = n; p.k = k; p.S = S; p.wfirst = pdl ? W7_STMAX : 0; p.stamps = stamps;
  p.nmain = c.tsl ? c.nmain : n / BM; p.tsl = c.tsl; p.tws = tws; p.tcnt = tcnt;
  p.out32 = out32; p.nf32 = out32 ? nf32 : 0;
  W7Plain::Params q;
  W7SplitStore::Params qs{out, n, out32, out32 ? nf32 : 0};
#define W7_L(bm, bn)                                                                    \
  if (BM == bm && BN == bn) {                                                           \
    if (S > 1) return w7_launch<bm, bn, 0, W7SplitStore>(tx, p, qs, pdl, st);           \
    if (MC == 0) return w7_launch<bm, bn, 0, W7Plain>(tx, p, q, pdl, st);               \
    if (MC == 1) return w7_launch<bm, bn, 1, W7Plain>(tx, p, q, pdl, st);               \
    return w7_launch<bm, bn, 2, W7Plain>(tx, p, q, pdl, st);                            \
  }
  W7_L(128, 64) W7_L(128, 128) W7_L(64, 64) W7_L(64, 128) W7_L(64, 16) W7_L(64, 32) W7_L(128, 32)
#undef W7_L
  return cudaErrorInvalidValue;
}

}  // namespace bf16wg7

// bf16g1: streamed GEMV / skinny GEMM y[m, n] = x[m, k] @ W[n, k]^T for 1 <= m <= 8 tokens, sm_90a, mma.sync m16n8k16.
//
// One kernel per call, 128 CTAs (1 per SM, 4 SMs idle), each CTA owns R = n / 128 consecutive weight rows over the
// whole k range: no cross-CTA reduction at all. R is not a multiple of 16 for every shape (qkv 18, router 2, the
// unpooler's slice 8): the rows are stored as full 16-row tiles plus one compact partial tile (only the A-fragment
// words of its real rows are stored; the consumer fills the rest with zeros).
// - Weights repacked so that CTA b's j-th item (R rows x KC columns, ~16-32 KB) sits at global item j * 128 + b: every
//   step of every CTA reads one contiguous front. Step j of CTA b covers k chunk (j + b) mod nitems (CTAs at the same
//   step read different x columns: no hot L2 lines).
// - x: the CTA's whole x stays in shared memory, but each item's x chunk (m rows x KC columns) is ONE 3D tensor copy
//   (dims {min(KC, 256), k / that, m}) issued right before the item's weights, on the same mbarrier: x arrives with
//   the weights, not in front of them, and an item costs two bulk-engine operations (per-row x copies, 9 per item at
//   m = 8, measured slower for 16+ rows per CTA). The chunk lands dense ([m][KC]). For few rows per CTA (router,
//   the unpooler slice) or m < 4, one bulk copy per x row into padded rows measured faster (gemm's x3d = auto).
// - One producer warp (lanes issue the first ring fills at entry, lane 0 refills); 8 consumer warps, each all row tiles
//   of a fixed subset of every item's k16 steps; the 8 partial sums meet in shared memory at the end.
// - Router: FP32 weights split at repack into a BF16 hi + lo pair (two tiles per k16 step, one x fragment), FP32 out.
#pragma once
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <algorithm>

namespace bf16g1 {

constexpr int G1_G = 128;            // CTAs per call
constexpr int G1_RG = 64;            // CTAs per call for the router
constexpr int G1_SMEM = 227 * 1024;  // dynamic shared memory per CTA
constexpr int G1_NCW = 8;            // consumer warps
#ifndef G1_SMAX
#define G1_SMAX 4                    // ring stages cap (64-128 KB in flight)
#endif

struct Plan {
  int n, kx;        // output rows, x columns
  int R, TF, rp;    // rows per CTA = 16 TF + rp (rp <= 8)
  int hilo;         // router: hi + lo tiles per k16 step
  int KC;           // x columns per item
  int kpw;          // k16 steps per consumer warp per item (1, 2 or 4)
  int nitems, item_bytes;
  int k16_bytes;    // bytes of one k16 step of an item (full tiles then the partial tile, x2 for hilo)
  int G;            // CTAs per call
  __host__ __device__ size_t bytes() const { return (size_t)G * nitems * item_bytes; }
};

inline bool make_plan(int n, int kx, bool hilo, Plan& p) {
  p = Plan{};
  p.n = n; p.kx = kx; p.hilo = hilo;
  p.G = hilo ? G1_RG : G1_G;  // the router: fewer CTAs, more rows each (every CTA re-reads all of x)
  if (n % p.G) return false;
  p.R = n / p.G; p.TF = p.R / 16; p.rp = p.R % 16;
  if (p.rp > 8) return false;
  p.k16_bytes = (p.TF * 512 + p.rp * 32) * (hilo ? 2 : 1);
  // ~16-20 KB items: the largest power-of-two k16 step count >= 8 (one per consumer warp) dividing k
  int steps = 8;
  while (steps * 2 * p.k16_bytes <= 20480 && steps * 2 * 16 <= kx && kx % (steps * 2 * 16) == 0) steps *= 2;
  if (kx % (steps * 16)) return false;
  p.KC = steps * 16;
  p.kpw = steps / G1_NCW;
  if (p.kpw != 1 && p.kpw != 2 && p.kpw != 4 && p.kpw != 8 && p.kpw != 16) return false;
  p.nitems = kx / p.KC;
  p.item_bytes = steps * p.k16_bytes;
  return true;
}

// ---- repack. Item (b, j) at global item j * G + b covers rows [b R, b R + R) and x columns [kc KC, kc KC + KC) with
// kc = (j + b) % nitems. Inside an item: k16 step s at s * k16_bytes; in a step, full tile t (hl) at
// (hl * (TF * 512 + rp * 32)) + t * 512 holds lane l's A fragment at l * 16; the partial tile follows the full ones:
// lane l < 4 rp holds (a0, a2) at TF * 512 + l * 8.
__global__ void repack_kernel(const void* __restrict__ Wsrc, bool src_f32, Plan p, uint32_t* __restrict__ out) {
  const long t = blockIdx.x * (long)blockDim.x + threadIdx.x;  // one 4-byte word of the packed weights
  const long total = (long)p.bytes() / 4;
  if (t >= total) return;
  const long byte = t * 4;
  const long item_g = byte / p.item_bytes;
  const int ib = (int)(byte % p.item_bytes);
  const int b = (int)(item_g % p.G), j = (int)(item_g / p.G);
  const int kc = (j + b) % p.nitems;
  const int s = ib / p.k16_bytes;
  int r = ib % p.k16_bytes;
  const int half = p.TF * 512 + p.rp * 32;
  const int hl = r / half;
  r %= half;
  int row0, lane, word, nwords;  // fragment word (0..3: a0 a1 a2 a3) of a lane
  if (r < p.TF * 512) { row0 = (r / 512) * 16; lane = (r % 512) / 16; word = (r % 16) / 4; nwords = 4; }
  else { r -= p.TF * 512; row0 = p.TF * 16; lane = r / 8; word = ((r % 8) / 4) * 2; nwords = 2; }  // a0 or a2
  (void)nwords;
  const int g = lane >> 2, c = lane & 3;
  const int rr = g + ((word & 1) ? 8 : 0), cc = 2 * c + ((word & 2) ? 8 : 0);
  const int row = b * p.R + row0 + rr;
  const int col = kc * p.KC + s * 16 + cc;
  __nv_bfloat16 v[2];
  for (int e = 0; e < 2; e++) {
    const size_t idx = (size_t)row * p.kx + col + e;
    if (src_f32) {
      const float w = ((const float*)Wsrc)[idx];
      const __nv_bfloat16 h = __float2bfloat16_rn(w);
      v[e] = hl ? __float2bfloat16_rn(w - __bfloat162float(h)) : h;
    } else {
      v[e] = ((const __nv_bfloat16*)Wsrc)[idx];
    }
  }
  out[t] = (uint32_t)__bfloat16_as_ushort(v[0]) | ((uint32_t)__bfloat16_as_ushort(v[1]) << 16);
}
inline void repack(const void* W, bool src_f32, const Plan& p, void* out, cudaStream_t st) {
  const long total = (long)p.bytes() / 4;
  repack_kernel<<<(unsigned)((total + 255) / 256), 256, 0, st>>>(W, src_f32, p, (uint32_t*)out);
}

// ---- device helpers
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_wait(uint32_t a, uint32_t parity) {
  asm volatile("{\n .reg .pred p;\n W_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W_%=;\n}\n"
               :: "r"(a), "r"(parity) : "memory");
}
__device__ __forceinline__ void ldsm_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void ldsm_x2(uint32_t addr, uint32_t& r0, uint32_t& r1) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];" : "=r"(r0), "=r"(r1) : "r"(addr));
}
__device__ __forceinline__ uint4 lds128(uint32_t addr) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(addr));
  return v;
}
__device__ __forceinline__ uint2 lds64(uint32_t addr) {
  uint2 v;
  asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(addr));
  return v;
}
__device__ __forceinline__ void mma16816(float (&d)[4], const uint4& a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}

struct Args {
  const uint8_t* w;
  const __nv_bfloat16* x;  // [m][kx]
  void* out;               // [m][n] bf16 or fp32
  int m;
  int x3d;                 // x chunks by one 3D tensor copy (dense [m][KC]) or by one bulk copy per row (padded rows)
  Plan p;
};

// TFT full tiles, PART: a partial tile, HL: hi + lo, KPW: k16 steps per warp per item (one x fragment per step).
template <int TFT, bool PART, bool HL, int KPW, bool F32OUT>
__global__ void __launch_bounds__(288, 1) g1_kernel(const __grid_constant__ CUtensorMap tmX, const Args a) {
  extern __shared__ __align__(1024) uint8_t smem[];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int m = a.m, b = blockIdx.x;
  const int KC = a.p.KC, nitems = a.p.nitems, item_bytes = a.p.item_bytes, kx = a.p.kx;
  const uint32_t x_s = smem_u32(smem);
  // x3d: chunk kc at x_s + kc * m * KC * 2, [m][KC] dense; else row r at x_s + r * (kx * 2 + 16) (padded rows)
  const bool x3d = a.x3d;
  const int xrs = x3d ? KC * 2 : kx * 2 + 16, xcs = x3d ? m * KC * 2 : KC * 2;  // row stride, chunk stride (bytes)
  const uint32_t ring = x_s + ((8 * (kx * 2 + 16) + 1023) & ~1023);
  const int D0 = KC < 256 ? KC : 256;
  const int S = min(min(nitems, G1_SMAX), (int)((G1_SMEM - (ring - x_s) - 64 * 8) / item_bytes));
  const uint32_t full0 = ring + S * item_bytes, empty0 = full0 + 8 * S;
  const uint8_t* wsrc = a.w + (size_t)b * item_bytes;
  const size_t wstep = (size_t)a.p.G * item_bytes;
  const uint32_t xbytes = m * KC * 2;

  auto fill = [&](int j, int s, bool rows) {  // item j into stage s (lane 0): the x chunk, then the weights
    const int kc = (j + b) % nitems;
    if (x3d) {
      if (lane == 0 && rows)
        asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];"
                     :: "r"(x_s + kc * xcs), "l"(&tmX), "r"(0), "r"(kc * (KC / D0)), "r"(0), "r"(full0 + 8 * s) : "memory");
    } else if (rows && lane < m) {
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                   :: "r"(x_s + lane * xrs + kc * xcs), "l"(a.x + (size_t)lane * kx + kc * KC), "r"(KC * 2),
                      "r"(full0 + 8 * s) : "memory");
    }
    __syncwarp();
    if (lane == 0)
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                   :: "r"(ring + s * item_bytes), "l"(wsrc + j * wstep), "r"(item_bytes), "r"(full0 + 8 * s) : "memory");
    __syncwarp();
  };
  if (warp == G1_NCW) {  // producer
    if (lane < S) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(full0 + 8 * lane));
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(empty0 + 8 * lane), "r"(G1_NCW));
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    __syncwarp();
    if (lane < S)
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(full0 + 8 * lane), "r"(item_bytes + xbytes) : "memory");
    __syncwarp();
    asm volatile("griddepcontrol.wait;" ::: "memory");  // x is the predecessor's output
    for (int j = 0; j < S; j++) fill(j, j, true);
  }
  __syncthreads();  // barriers initialised

  constexpr int NTILE = (TFT + (PART ? 1 : 0)) * (HL ? 2 : 1);
  float acc[2][NTILE][4];  // two chains (k16 parity)
#pragma unroll
  for (int h = 0; h < 2; h++)
#pragma unroll
    for (int t = 0; t < NTILE; t++) acc[h][t][0] = acc[h][t][1] = acc[h][t][2] = acc[h][t][3] = 0.f;
  const int k16b = a.p.k16_bytes, halfb = TFT * 512 + a.p.rp * 32;
  if (warp == G1_NCW) {  // refill each stage once every consumer warp released it: arm it, x rows, then weights
    for (int j = S; j < nitems; j++) {
      const int s = j % S;
      mbar_wait(empty0 + 8 * s, ((j / S) - 1) & 1);
      if (lane == 0)
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(full0 + 8 * s), "r"(item_bytes + xbytes) : "memory");
      fill(j, s, true);
    }
  } else {
    const int kk0 = warp * KPW;  // this warp's first k16 step of every item
    const uint32_t xrow = x_s + min(lane & 7, m - 1) * xrs + (lane >> 3) * 16 + kk0 * 32;
    for (int j = 0; j < nitems; j++) {
      const int s = j % S;
      mbar_wait(full0 + 8 * s, (j / S) & 1);
      const uint32_t xk = ((j + b) % nitems) * xcs;
      const uint32_t st = ring + s * item_bytes + kk0 * k16b;
#pragma unroll
      for (int kp = 0; kp < KPW; kp += 2) {
        uint32_t bf[4];
        if (KPW >= 2) ldsm_x4(xrow + xk + kp * 32, bf[0], bf[1], bf[2], bf[3]);
        else ldsm_x2(xrow + xk, bf[0], bf[1]);
#pragma unroll
        for (int h = 0; h < (KPW >= 2 ? 2 : 1); h++) {
          const uint32_t sb = st + (kp + h) * k16b;
#pragma unroll
          for (int hl = 0; hl < (HL ? 2 : 1); hl++) {
#pragma unroll
            for (int t = 0; t < TFT; t++)
              mma16816(acc[h][hl * (TFT + PART) + t], lds128(sb + hl * halfb + t * 512 + lane * 16), bf[2 * h], bf[2 * h + 1]);
            if (PART) {
              uint4 av = make_uint4(0u, 0u, 0u, 0u);
              if (lane < 4 * a.p.rp) { const uint2 v = lds64(sb + hl * halfb + TFT * 512 + lane * 8); av.x = v.x; av.z = v.y; }
              mma16816(acc[h][hl * (TFT + PART) + TFT], av, bf[2 * h], bf[2 * h + 1]);
            }
          }
        }
      }
      __syncwarp();
      if (lane == 0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(empty0 + 8 * s) : "memory");
    }
  }
  __syncthreads();  // every item consumed: the ring is free for the staging buffer
  // ---- staging: stg[warp][tok][R] FP32 (hi + lo summed), then the 8 warps' partial sums in warp order
  float* stg = (float*)(smem + (ring - x_s));
  const int R = a.p.R;
  if (warp < G1_NCW) {
    const int g = lane >> 2, c4 = lane & 3;
#pragma unroll
    for (int t = 0; t < TFT + (PART ? 1 : 0); t++)
#pragma unroll
      for (int e = 0; e < 4; e++) {
        const int row = t * 16 + g + (e >> 1) * 8, tok = 2 * c4 + (e & 1);
        float v = acc[0][t][e] + acc[1][t][e];
        if (HL) v += acc[0][TFT + PART + t][e] + acc[1][TFT + PART + t][e];
        if (tok < m && row < R) stg[(warp * m + tok) * R + row] = v;
      }
  }
  __syncthreads();
  asm volatile("griddepcontrol.wait;" ::: "memory");  // output writes follow the predecessor
  for (int e = tid; e < m * R; e += blockDim.x) {
    float v = 0.f;
#pragma unroll
    for (int w = 0; w < G1_NCW; w++) v += stg[w * m * R + e];
    const int tok = e / R, row = e - tok * R;
    const size_t o = (size_t)tok * a.p.n + b * R + row;
    if (F32OUT) ((float*)a.out)[o] = v;
    else ((__nv_bfloat16*)a.out)[o] = __float2bfloat16_rn(v);
  }
}

typedef CUresult (*G1TmEncodeFn)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                                 const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                                 CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
inline G1TmEncodeFn g1_tm_encode() {
  static G1TmEncodeFn fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", (void**)&fn, 12000, cudaEnableDefault, &q);
  }
  return fn;
}
// x [m][kx] bf16 as 3D {D0, kx / D0, m}: one box {D0, KC / D0, m} = the m x KC chunk, dense
inline bool g1_tm_x(CUtensorMap* tm, const void* x, int m, int kx, int KC) {
  const int D0 = KC < 256 ? KC : 256;
  cuuint64_t dims[3] = {(cuuint64_t)D0, (cuuint64_t)(kx / D0), (cuuint64_t)m};
  cuuint64_t strides[2] = {(cuuint64_t)D0 * 2, (cuuint64_t)kx * 2};
  cuuint32_t box[3] = {(cuuint32_t)D0, (cuuint32_t)(KC / D0), (cuuint32_t)m}, es[3] = {1, 1, 1};
  return g1_tm_encode()(tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, (void*)x, dims, strides, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
                        CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

template <int TFT, bool PART, bool HL, int KPW, bool F32OUT>
inline cudaError_t launch_t(const CUtensorMap& tmX, const Args& a, cudaStream_t st, bool pdl) {
  auto k = g1_kernel<TFT, PART, HL, KPW, F32OUT>;
  cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, G1_SMEM);
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(a.p.G);
  cfg.blockDim = dim3((G1_NCW + 1) * 32);
  cfg.dynamicSmemBytes = G1_SMEM;
  cfg.stream = st;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at;
  cfg.numAttrs = pdl ? 1 : 0;
  return cudaLaunchKernelEx(&cfg, k, tmX, a);
}

// y[m][n] = x[m][kx] @ W^T for 1 <= m <= 8 (x rows contiguous, kx * 2 * 8 + ring <= shared memory); w = repack(W, plan).
// Shapes (plan TF / rp / hilo): qkv 1/2/-, o 4/0/-, pooler 2/0/-, unpooler 4/0/- (n 8192) or 0/8/- (n 1024), router 0/2/hilo.
// x3d < 0: automatic (3D chunks where the weights dominate the CTA's bytes: m >= 4 and >= 16 rows per CTA).
inline cudaError_t gemm(const void* w, const Plan& p, const __nv_bfloat16* x, void* out, bool f32out, int m, cudaStream_t st,
                        bool pdl = false, int x3d = -1) {
  if (m < 1 || m > 8) return cudaErrorInvalidValue;
  if (x3d < 0) x3d = (m >= 4 && p.R >= 16) ? 1 : 0;
  Args a{(const uint8_t*)w, x, out, m, x3d, p};
  CUtensorMap tmX;
  if (!g1_tm_x(&tmX, x, m, p.kx, p.KC)) return cudaErrorInvalidValue;
#define G1_CASE(TF_, PART_, HL_, KPW_)                                                                            \
  if (p.TF == TF_ && (p.rp > 0) == PART_ && (bool)p.hilo == HL_ && p.kpw == KPW_)                                 \
    return f32out ? launch_t<TF_, PART_, HL_, KPW_, true>(tmX, a, st, pdl) : launch_t<TF_, PART_, HL_, KPW_, false>(tmX, a, st, pdl);
  G1_CASE(1, true, false, 4)   // qkv: 18 rows, 32-step items
  G1_CASE(4, false, false, 1)  // o, unpooler (n 8192): 64 rows, 8-step items
  G1_CASE(2, false, false, 2)  // pooler: 32 rows, 16-step items
  G1_CASE(0, true, false, 8)   // unpooler slice (n 1024): 8 rows, 64-step items
  G1_CASE(0, true, true, 16)   // router: 2 rows x hi + lo, 128-step items
  G1_CASE(0, true, true, 8)    // router at 64 CTAs: 4 rows x hi + lo, 64-step items
#undef G1_CASE
  return cudaErrorInvalidValue;
}

}  // namespace bf16g1


torch::Tensor wg_repack(torch::Tensor w) {
  TORCH_CHECK(w.is_cuda() && w.is_contiguous() && w.dim() == 2 && w.scalar_type() == torch::kBFloat16);
  auto out = torch::empty_like(w);
  bf16proj::wg_repack((const __nv_bfloat16*)w.data_ptr(), w.size(0), w.size(1), out.data_ptr(), at::cuda::getCurrentCUDAStream());
  return out;
}

torch::Tensor sm_repack(torch::Tensor w) {
  TORCH_CHECK(w.is_cuda() && w.is_contiguous() && w.dim() == 2 && w.scalar_type() == torch::kBFloat16);
  auto out = torch::empty_like(w);
  bf16proj::sm_repack((const __nv_bfloat16*)w.data_ptr(), w.size(0), w.size(1), out.data_ptr(), at::cuda::getCurrentCUDAStream());
  return out;
}

void proj_sm(torch::Tensor x, torch::Tensor w, torch::Tensor out, torch::Tensor acc, torch::Tensor cnt, int64_t n,
             int64_t nsm, int64_t force_ctas, int64_t force_S) {
  int m = x.size(0), kx = x.size(1), kw = w.size(1);
  bool ok = bf16proj::sm_gemm(w.data_ptr(), (const __nv_bfloat16*)x.data_ptr(), out.data_ptr(),
                              out.scalar_type() == torch::kFloat32, acc.data_ptr<float>(), (unsigned*)cnt.data_ptr(),
                              m, n, kx, kw, nsm, at::cuda::getCurrentCUDAStream(), false, force_ctas, force_S);
  TORCH_CHECK(ok, "bf16proj: small-m path refused the shape");
}

void proj_wg(torch::Tensor x, torch::Tensor w, torch::Tensor out, torch::Tensor ws, torch::Tensor sync, int64_t n,
             int64_t nsm) {
  int m = x.size(0), kx = x.size(1), kw = w.size(1);
  bool ok = bf16proj::wg_gemm((const __nv_bfloat16*)w.data_ptr(), (const __nv_bfloat16*)x.data_ptr(), out.data_ptr(),
                              out.scalar_type() == torch::kFloat32, ws.data_ptr<float>(), ws.numel(),
                              (unsigned*)sync.data_ptr(), m, n, kx, kw, nsm, at::cuda::getCurrentCUDAStream());
  TORCH_CHECK(ok, "bf16proj: wgmma path refused the shape");
}

void proj_w7(torch::Tensor x, torch::Tensor w, torch::Tensor out, int64_t n, std::vector<int64_t> cfg) {
  bf16wg7::W7Cfg c{0, 0, 0, 1, 0, 0};  // {BM, BN, MC, S}; empty: the plan
  if (!cfg.empty()) { c.BM = (int)cfg[0]; c.BN = (int)cfg[1]; c.MC = (int)cfg[2]; c.S = cfg.size() > 3 ? (int)cfg[3] : 1; }
  cudaError_t e = bf16wg7::w7_gemm((const __nv_bfloat16*)w.data_ptr(), (const __nv_bfloat16*)x.data_ptr(),
                                   (__nv_bfloat16*)out.data_ptr(), x.size(0), n, x.size(1), at::cuda::getCurrentCUDAStream(),
                                   false, cfg.empty() ? nullptr : &c);
  TORCH_CHECK(e == cudaSuccess, "bf16wg7: ", cudaGetErrorString(e));
}

static bf16g1::Plan g1_plan_of(int64_t n, int64_t kx, bool hilo) {
  bf16g1::Plan p;
  TORCH_CHECK(bf16g1::make_plan((int)n, (int)kx, hilo, p), "bf16g1: no plan");
  return p;
}

torch::Tensor g1_repack(torch::Tensor w, int64_t n) {  // bf16 [>= n][k], or the router's fp32 [n][k] (hi + lo inside)
  TORCH_CHECK(w.is_cuda() && w.is_contiguous() && w.dim() == 2);
  const bool f32 = w.scalar_type() == torch::kFloat32;
  bf16g1::Plan p = g1_plan_of(n, w.size(1), f32);
  auto out = torch::empty({(int64_t)p.bytes()}, w.options().dtype(torch::kUInt8));
  bf16g1::repack(w.data_ptr(), f32, p, out.data_ptr(), at::cuda::getCurrentCUDAStream());
  return out;
}

void g1_gemm(torch::Tensor x, torch::Tensor w, torch::Tensor out, int64_t n) {
  const bool f32 = out.scalar_type() == torch::kFloat32;
  bf16g1::Plan p = g1_plan_of(n, x.size(1), f32);
  cudaError_t e = bf16g1::gemm(w.data_ptr(), p, (const __nv_bfloat16*)x.data_ptr(), out.data_ptr(), f32, (int)x.size(0),
                               at::cuda::getCurrentCUDAStream());
  TORCH_CHECK(e == cudaSuccess, "bf16g1 launch: ", cudaGetErrorString(e));
}

std::vector<int64_t> wg_info(int64_t m, int64_t n, int64_t kw, int64_t nsm, int64_t ws_floats) {
  int S, cl;
  bf16proj::wg_plan(std::min<int64_t>(m, 256), n, kw, nsm, ws_floats, 128, S, cl, false);
  std::vector<int64_t> r{S, cl};
  for (int cs = 1; cs <= 8; cs++) r.push_back(bf16proj::wg_max_clusters(cs));
  return r;
}

void wg_forced(torch::Tensor x, torch::Tensor w, torch::Tensor out, torch::Tensor ws, torch::Tensor sync, int64_t n,
               int64_t nsm, std::vector<int64_t> f) {
  int m = x.size(0), kx = x.size(1), kw = w.size(1);
  int ff[3] = {(int)f[0], (int)f[1], (int)f[2]};
  bf16proj::wg_gemm((const __nv_bfloat16*)w.data_ptr(), (const __nv_bfloat16*)x.data_ptr(), out.data_ptr(),
                    out.scalar_type() == torch::kFloat32, ws.data_ptr<float>(), ws.numel(),
                    (unsigned*)sync.data_ptr(), m, n, kx, kw, nsm, at::cuda::getCurrentCUDAStream(), false, ff);
}


// ======== b12 (agent dense, r5) ========
// b12: BF12 weight-stream GEMV / skinny GEMM y[m, n] = x[m, K] @ W[n, K]^T for 1 <= m <= 32, sm_90a (agent dense, r5).
//
// Partition (prepare-time plan): C = G x S CTAs (<= 132, 1 per SM). CTA b = (g, s) = (b / S, b % S) owns rows
// [g R, g R + R) (R = 16 F: F BF12 fragment units of 16 rows) over k-blocks [s kbs, (s + 1) kbs) (kbs = KB / S).
// S == 1: no cross-CTA step at all. S > 1: k-split; at the end the S CTAs of a row group reduce-scatter through
// tagged 8-byte words {fp32 value, call epoch} (no fence), each CTA summing its R / S rows in fixed k-split order.
// - Tape: item j of CTA b = KCB k-blocks x F FUs (24-28 KB), at global item j * C + b (every step one contiguous
//   front). Item j covers k chunk kc = (j + b) mod nitems (CTAs at the same step read different x columns).
// - Slot = [item weights IB][x chunk: KCB k-blocks x m tokens x 128 B, 128 B swizzle, one 3D TMA] on one barrier.
// - Warps: NCW consumers (warp w: FU group fg = w % NFG (FPW FUs), k group kg = w / NFG (KPW k-blocks of each
//   item)), 1 producer (lane 0 issues), 1 helper (row scales, escapes of each resident slot, call epoch).
// - BF12 (pinned bf16c_format_v1): decode in registers to mma.sync m16n8k16 A fragments (weights scaled by
//   2^(112 - e0[row])); the fp32 result is scaled back by 2^(e0 - 112). Escapes (code 0 placeholder, value v0 =
//   2^(e0 - 127)) are corrected exactly: corr[row][t] += x[t][k] (w - v0), added to the scaled partial (exact on
//   one-hot input rows).
#include <cstdint>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>

namespace b12 {

constexpr int FUB = 1536;
constexpr uint32_t KB12 = 0x38003800u, DM12 = 0x87FF87FFu;

#ifndef B12_MUTANT
#define B12_MUTANT 0  // gate mutants (must fail): 1 accept any tag, 2 skip escape corrections, 4 publish before sum
#endif
#ifndef B12_NO2PASS
#define B12_NO2PASS 0
#endif
#ifndef B12_DELAY_US
#define B12_DELAY_US 0  // order probe: CTAs with b % 3 == 1 delay their publication by this many us
#endif

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint32_t a, uint32_t n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(a), "r"(n)); }
__device__ __forceinline__ void mbar_wait(uint32_t a, uint32_t parity) {
  asm volatile("{\n .reg .pred p;\n W_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W_%=;\n}\n"
               :: "r"(a), "r"(parity) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t a) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(a) : "memory"); }
__device__ __forceinline__ void mbar_expect(uint32_t a, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(a), "r"(bytes) : "memory");
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
__device__ __forceinline__ void tma3d_g2s(uint32_t dst, const CUtensorMap* tm, int c0, int c1, int c2, uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];"
               :: "r"(dst), "l"(tm), "r"(c0), "r"(c1), "r"(c2), "r"(bar) : "memory");
}
__device__ __forceinline__ void ldsm_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void mma16816(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t lds32(uint32_t a) { uint32_t v; asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a)); return v; }
__device__ __forceinline__ float lds_f32(uint32_t a) { float v; asm volatile("ld.shared.f32 %0, [%1];" : "=f"(v) : "r"(a)); return v; }
__device__ __forceinline__ void sts_f32(uint32_t a, float v) { asm volatile("st.shared.f32 [%0], %1;" :: "r"(a), "f"(v) : "memory"); }
__device__ __forceinline__ void sts_u32(uint32_t a, uint32_t v) { asm volatile("st.shared.u32 [%0], %1;" :: "r"(a), "r"(v) : "memory"); }
__device__ __forceinline__ uint32_t rotr(uint32_t x, uint32_t n) { uint32_t d; asm("shf.r.wrap.b32 %0, %1, %1, %2;" : "=r"(d) : "r"(x), "r"(n)); return d; }
__device__ __forceinline__ uint32_t lop_and_or(uint32_t a, uint32_t k) {
  uint32_t d; asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(d) : "r"(a), "n"(DM12), "r"(k)); return d;
}
__device__ __forceinline__ uint32_t xor3(uint32_t a, uint32_t b, uint32_t c) {
  uint32_t d; asm("lop3.b32 %0, %1, %2, %3, 0x96;" : "=r"(d) : "r"(a), "r"(b), "r"(c)); return d;
}
__device__ __forceinline__ void decode_frag(uint32_t A, uint32_t B, uint32_t C, uint32_t kreg, uint32_t (&r)[4]) {
  r[0] = lop_and_or(A, kreg);
  r[1] = lop_and_or(B, kreg);
  r[2] = lop_and_or(C, kreg);
  r[3] = lop_and_or(xor3(rotr(A, 12), rotr(B, 8), rotr(C, 4)), kreg);
}
// one FU (16 rows x 64 k) of this lane from shared memory -> r[k16 step][4]
__device__ __forceinline__ void lds_decode_fu(uint32_t fu, int lane, uint32_t kreg, uint32_t (&r)[4][4]) {
  uint32_t w[12];
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(w[0]), "=r"(w[1]), "=r"(w[2]), "=r"(w[3]) : "r"(fu + lane * 16));
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(w[4]), "=r"(w[5]), "=r"(w[6]), "=r"(w[7]) : "r"(fu + 512 + lane * 16));
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(w[8]), "=r"(w[9]), "=r"(w[10]), "=r"(w[11]) : "r"(fu + 1024 + lane * 16));
#pragma unroll
  for (int sp = 0; sp < 4; sp++) decode_frag(w[3 * sp], w[3 * sp + 1], w[3 * sp + 2], kreg, r[sp]);
}
__device__ __forceinline__ void st_tagged(unsigned long long* p, float v, uint32_t tag) {
  const unsigned long long w = ((unsigned long long)tag << 32) | __float_as_uint(v);
  asm volatile("st.relaxed.gpu.global.b64 [%0], %1;" :: "l"(p), "l"(w) : "memory");
}
__device__ __forceinline__ unsigned long long ld_tagged(const unsigned long long* p) {
  unsigned long long w;
  asm volatile("ld.relaxed.gpu.global.b64 %0, [%1];" : "=l"(w) : "l"(p) : "memory");
  return w;
}

struct Args {
  const uint8_t* w;           // items [nitems][C][IB]
  const uint8_t* esc;         // [C][eslot] blobs: scale[R], v0[R] (fp32), off[nitems + 1] (u32, 16 B padded), entries
  __nv_bfloat16* out;         // [m][n]
  unsigned long long* part;   // [G][S][m][R] tagged partials (S > 1)
  unsigned* ctr;              // [C] call counters of this plan (S > 1)
  unsigned long long* st;     // [C][8] %globaltimer stamps (B12_STAMPS only)
  int m, n, C, S, F, KCB, nitems, kbs, IB, SLOT, NS, eslot, NCW;
  int out_f32;                // 1: fp32 output (the layer's rp phase), 0: bf16
  int ilv;                    // 1: FU f of row group g is 16-row tile g + f G (spreads row-clustered escapes)
  int twopass;                // 1 (S == 1): run E1 once while the first slots are in flight (warms its code)
  int redm;                   // 1 (S > 1, router): rows = [hi tile g; lo tile g]; every CTA red.adds hi + lo of its
                              // k slice into part (fp32 [m][n], zero between calls); the last of the S arrivals
                              // (ctr[g], monotonic) writes the fp32 output and re-zeroes part
  int pdl;                    // bit 0: griddepcontrol.wait before the first x read (weights are issued before it);
                              // bit 1: griddepcontrol.launch_dependents after the last slot is consumed
};

// Escape entries: uint2 {row | kk << 16 (kk = k-block-in-item * 64 + k), w bf16 bits << 16 (fp32 bits)}, sorted by
// (kc, row, k); off[kc] .. off[kc + 1] are k chunk kc's.
#ifdef B12_STAMPS
__device__ __forceinline__ unsigned long long g_gt() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
#define B12_ST(i) a.st[(size_t)blockIdx.x * 8 + (i)] = g_gt()
#else
#define B12_ST(i) ((void)0)
#endif
__device__ __forceinline__ float2 lds_f2(uint32_t a) { float2 v; asm volatile("ld.shared.v2.f32 {%0,%1}, [%2];" : "=f"(v.x), "=f"(v.y) : "r"(a)); return v; }
__device__ __forceinline__ void sts_f2(uint32_t a, float2 v) { asm volatile("st.shared.v2.f32 [%0], {%1,%2};" :: "r"(a), "f"(v.x), "f"(v.y) : "memory"); }
// two tagged words {v.x, tag}, {v.y, tag} (16 B, each 8 B word single-copy atomic)
__device__ __forceinline__ void st_tagged2(unsigned long long* p, float2 v, uint32_t tag) {
  asm volatile("st.relaxed.gpu.global.v4.u32 [%0], {%1, %2, %3, %2};" :: "l"(p), "r"(__float_as_uint(v.x)), "r"(tag), "r"(__float_as_uint(v.y)) : "memory");
}
__device__ __forceinline__ uint4 ld_tagged2(const unsigned long long* p) {
  uint4 w;
  asm volatile("ld.relaxed.gpu.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(w.x), "=r"(w.y), "=r"(w.z), "=r"(w.w) : "l"(p) : "memory");
  return w;
}
__device__ __forceinline__ void st_bf16x2(__nv_bfloat16* p, float2 v) {
  const __nv_bfloat162 h = __floats2bfloat162_rn(v.x, v.y);
  *reinterpret_cast<__nv_bfloat162*>(p) = h;
}

template <int NT, int FPW, int KPW>
__global__ void __launch_bounds__(512, 1) b12_kernel(const __grid_constant__ CUtensorMap tmX, const __grid_constant__ Args a) {
  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~uintptr_t(1023));
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int b = blockIdx.x, S = a.S, g = b / S, s = b - g * S;
  const int m = a.m, F = a.F, R = 16 * F, KCB = a.KCB, nitems = a.nitems, NS = a.NS, NCW = a.NCW;
  const int NFG = F / FPW;
#ifdef B12_NOCORR
  const int RC = 0;  // timing probe only: escape corrections dropped (inexact)
#else
  const int RC = R + 2;
#endif
  const uint32_t SLOT = a.SLOT, IB = a.IB;
  const uint32_t ring = smem_u32(smem);
  const uint32_t blob = ring + NS * SLOT;                    // blob (16 B aligned): scale[R], v0[R], off, entries
  const uint32_t scs = blob, v0s = blob + 4 * R, offs = blob + 8 * R;
  const uint32_t ent0 = offs + ((4 * (nitems + 1) + 15) & ~15);
  const uint32_t corr = blob + a.eslot;                      // [m][RC] fp32
  const uint32_t epw = corr + ((m * RC * 4 + 15) & ~15);     // call epoch
  const uint32_t bars = epw + 16;                            // full[NS], empty[NS], ebar
  const uint32_t full0 = bars, empty0 = bars + 8 * NS, ebar = bars + 16 * NS;
  const int kb0 = s * a.kbs;
  const uint32_t xbytes = (uint32_t)(KCB * m * 128);

  auto fill = [&](int j, int sl) {
    const int kc = (j + b) % nitems;
    const uint32_t sb = ring + sl * SLOT;
    mbar_expect(full0 + 8 * sl, IB + xbytes);
    tma3d_g2s(sb + IB, &tmX, 0, 0, kb0 + kc * KCB, full0 + 8 * sl);
    bulk_g2s(sb, a.w + ((size_t)j * a.C + b) * IB, IB, full0 + 8 * sl);
  };
  if (warp == NCW && lane == 0) {  // producer: barriers, the blob (small, first in the copy queue), first fills
    B12_ST(0);
    for (int i = 0; i < NS; i++) {
      mbar_init(full0 + 8 * i, 1);
      mbar_init(empty0 + 8 * i, NCW + 1);
    }
    mbar_init(ebar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    mbar_expect(ebar, (uint32_t)a.eslot);
    bulk_g2s(blob, a.esc + (size_t)b * a.eslot, (uint32_t)a.eslot, ebar);
    const int first = nitems < NS ? nitems : NS;
    if (a.pdl & 1) {  // weights (prepare-time data) before the wait, x (the predecessor's output) after it
      for (int j = 0; j < first; j++) {
        mbar_expect(full0 + 8 * j, IB + xbytes);
        bulk_g2s(ring + j * SLOT, a.w + ((size_t)j * a.C + b) * IB, IB, full0 + 8 * j);
      }
      asm volatile("griddepcontrol.wait;" ::: "memory");
      for (int j = 0; j < first; j++) tma3d_g2s(ring + j * SLOT + IB, &tmX, 0, 0, kb0 + ((j + b) % nitems) * KCB, full0 + 8 * j);
    } else {
      for (int j = 0; j < first; j++) fill(j, j);
    }
  }
  __syncthreads();

  // S == 1: pass 0 runs E1 once (t = 0) while the first slots are in flight, so its code is in the SM's instruction
  // cache at the end; pass 1 is the real work. S > 1: pass 1 only.
  const int NKG = KCB / KPW, RP = R + 4, nthr = (NCW + 2) * 32;
  const int R2 = R >> 1, TS = nthr / R2, t0 = tid / R2, r2 = tid - t0 * R2;
  const uint32_t vb = ring + 4 * (NKG * m * RP);
  const int RS = R / S, myslice = (2 * r2) / RS;
  unsigned long long* mine = a.part + (size_t)(g * S + s) * m * R;
  for (int pass = (S == 1 && a.twopass && !B12_NO2PASS) ? 0 : 1; pass < 2; pass++) {
  if (pass == 1) {
  const int gq = lane >> 2, q = lane & 3;
  if (warp == NCW) {  // producer: refill each slot when its consumers (and the helper) released it
    if (lane == 0) {
      for (int j = NS; j < nitems; j++) {
        const int sl = j % NS;
        mbar_wait(empty0 + 8 * sl, ((j / NS) - 1) & 1);
        fill(j, sl);
      }
    }
  } else if (warp == NCW + 1) {  // helper: epoch, corr = 0, then the escapes of each resident slot
    unsigned c0 = 0;  // the call counter: loaded now, used after the stream (no stall before then)
    if (S > 1 && !a.redm && lane == 0) asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(c0) : "l"(a.ctr + b));
    for (int i = lane; i < m * RC; i += 32) sts_f32(corr + 4 * i, 0.f);
    mbar_wait(ebar, 0);
    for (int j = 0; j < nitems; j++) {
      const int sl = j % NS;
      mbar_wait(full0 + 8 * sl, (j / NS) & 1);
      const int kc = (j + b) % nitems;
      const int e_beg = (int)lds32(offs + 4 * kc), e_end = (int)lds32(offs + 4 * kc + 4);
      const uint32_t xb = ring + sl * SLOT + IB;
#ifdef B12_NOCORR
      if (false) {}
#else
#ifndef B12_SEGESC
      if (!(B12_MUTANT & 2) && lane < m) {
        for (int e = e_beg; e < e_end; e++) {
          const uint32_t ex = lds32(ent0 + 8 * e), ey = lds32(ent0 + 8 * e + 4);
          const int row = (int)(ex & 0xFFFFu), kk = (int)(ex >> 16);
          const int kbl = kk >> 6, k6 = kk & 63;
          const uint32_t r = (uint32_t)(kbl * m + lane);
          uint16_t xv;
          asm volatile("ld.shared.u16 %0, [%1];" : "=h"(xv) : "r"(xb + r * 128 + ((((uint32_t)k6 >> 3) ^ (r & 7u)) << 4) + (k6 & 7) * 2));
          const float d = __uint_as_float(ey) - lds_f32(v0s + 4 * row);
          const uint32_t ca = corr + 4 * (lane * RC + row);
          sts_f32(ca, __fmaf_rn(__uint_as_float((uint32_t)xv << 16), d, lds_f32(ca)));
        }
      }
#else
      if (!(B12_MUTANT & 2)) {
        // lanes = (escape slot, token); entries are sorted by row, so a segmented scan over the slots of one row gives
        // one deterministic write per (row, token) per batch
        const int TP = m <= 1 ? 1 : (m <= 2 ? 2 : (m <= 4 ? 4 : (m <= 8 ? 8 : (m <= 16 ? 16 : 32))));
        const int NSL = 32 / TP, slot = lane / TP, tt = lane - slot * TP;
        for (int eb = e_beg; eb < e_end; eb += NSL) {
          const int e = eb + slot;
          int row = -1 - slot;
          float c = 0.f;
          if (e < e_end) {
            const uint32_t ex = lds32(ent0 + 8 * e), ey = lds32(ent0 + 8 * e + 4);
            row = (int)(ex & 0xFFFFu);
            if (tt < m) {
              const int kk = (int)(ex >> 16), kbl = kk >> 6, k6 = kk & 63;
              const uint32_t r = (uint32_t)(kbl * m + tt);
              uint16_t xv;
              asm volatile("ld.shared.u16 %0, [%1];" : "=h"(xv) : "r"(xb + r * 128 + ((((uint32_t)k6 >> 3) ^ (r & 7u)) << 4) + (k6 & 7) * 2));
              c = __uint_as_float((uint32_t)xv << 16) * (__uint_as_float(ey) - lds_f32(v0s + 4 * row));
            }
          }
          for (int d = 1; d < NSL; d <<= 1) {
            const float cu = __shfl_up_sync(0xFFFFFFFFu, c, d * TP);
            const int ru = __shfl_up_sync(0xFFFFFFFFu, row, d * TP);
            if (slot >= d && ru == row) c += cu;
          }
          const int rn = __shfl_down_sync(0xFFFFFFFFu, row, TP);
          if (e < e_end && tt < m && (slot == NSL - 1 || rn != row)) {
            const uint32_t ca = corr + 4 * (tt * RC + row);
            sts_f32(ca, lds_f32(ca) + c);
          }
        }
      }
#endif
#endif
      __syncwarp();
      if (lane == 0) mbar_arrive(empty0 + 8 * sl);
    }
    if (S > 1 && !a.redm && lane == 0) {  // only this CTA touches its counter
      a.ctr[b] = c0 + 1;
      sts_u32(epw, c0 + 1);
    }
    asm volatile("bar.sync 1, %0;" :: "r"((NCW + 1) * 32) : "memory");  // the ring is free after this
  } else {  // consumers
    const int fg = warp % NFG, kg = warp / NFG;
    float acc[FPW][NT][4];
#pragma unroll
    for (int f = 0; f < FPW; f++)
#pragma unroll
      for (int jn = 0; jn < NT; jn++) acc[f][jn][0] = acc[f][jn][1] = acc[f][jn][2] = acc[f][jn][3] = 0.f;
    const uint32_t kreg = KB12;
    const int mi = lane >> 3;
    int trow[NT];
#pragma unroll
    for (int jn = 0; jn < NT; jn++) {
      const int t = 8 * jn + (lane & 7);
      trow[jn] = t < m ? t : m - 1;
    }
    for (int j = 0; j < nitems; j++) {
      const int sl = j % NS;
      mbar_wait(full0 + 8 * sl, (j / NS) & 1);
      if (tid == 0 && j == 0) B12_ST(1);
      const uint32_t sb = ring + sl * SLOT;
#pragma unroll
      for (int kk = 0; kk < KPW; kk++) {
        const int kbl = kg * KPW + kk;
        uint32_t bx[4][NT][2];
#pragma unroll
        for (int jn = 0; jn < NT; jn++) {
          const uint32_t r = (uint32_t)(kbl * m + trow[jn]);
          const uint32_t xa = sb + IB + r * 128;
          ldsm_x4(xa + ((((uint32_t)mi) ^ (r & 7u)) << 4), bx[0][jn][0], bx[0][jn][1], bx[1][jn][0], bx[1][jn][1]);
          ldsm_x4(xa + ((((uint32_t)(4 + mi)) ^ (r & 7u)) << 4), bx[2][jn][0], bx[2][jn][1], bx[3][jn][0], bx[3][jn][1]);
        }
#pragma unroll
        for (int ff = 0; ff < FPW; ff++) {
          uint32_t ra[4][4];
          lds_decode_fu(sb + (uint32_t)((kbl * F + fg * FPW + ff) * FUB), lane, kreg, ra);
#pragma unroll
          for (int sp = 0; sp < 4; sp++)
#pragma unroll
            for (int jn = 0; jn < NT; jn++) mma16816(acc[ff][jn], ra[sp], bx[sp][jn][0], bx[sp][jn][1]);
        }
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(empty0 + 8 * sl);
    }
    if (tid == 0) B12_ST(2);
    if ((a.pdl & 2) && tid == 0) asm volatile("griddepcontrol.launch_dependents;");
    // all consumers and the helper must be done with the ring before it is reused as the reduction buffer
    asm volatile("bar.sync 1, %0;" :: "r"((NCW + 1) * 32) : "memory");
    // (stamp 6 = E1 cycles)
    const int RP = R + 4;
#pragma unroll
    for (int ff = 0; ff < FPW; ff++)
#pragma unroll
      for (int jn = 0; jn < NT; jn++)
#pragma unroll
        for (int h = 0; h < 4; h++) {
          const int row = 16 * (fg * FPW + ff) + gq + 8 * (h >> 1), t = 8 * jn + 2 * q + (h & 1);
          if (t < m) sts_f32(ring + 4 * ((kg * m + t) * RP + row), acc[ff][jn][h]);
        }
  }
  __syncthreads();
  if (tid == 0) B12_ST(7);
  }
#ifdef B12_STAMPS
  const long long e1c0 = clock64();
#endif
  // ---- E1: v[t][row pair] = (sum of the k groups in order) * scale + corr; S == 1: the output; else vb[t][R] and the
  // tagged words of the other slices' rows. Thread = (t0 = tid / R2, row pair r2), t = t0, t0 + TS, ...
  const uint32_t ep = S > 1 ? lds32(epw) : 0u;
  if (B12_DELAY_US > 0 && S > 1 && b % 3 == 1) {
    unsigned long long d0, d1;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(d0));
    do { asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(d1)); } while (d1 - d0 < (unsigned long long)B12_DELAY_US * 1000ull);
  }
  {
  const int mE = pass ? m : 1;
  if (t0 < TS) {
    const float2 sc = lds_f2(scs + 8 * r2);
    for (int t = t0; t < mE; t += TS) {
      float2 u[8];  // all k groups' loads in flight, then the sum in order
#pragma unroll
      for (int k = 0; k < 8; k++)
        if (k < NKG) u[k] = lds_f2(ring + 4 * ((k * m + t) * RP + 2 * r2));
#ifdef B12_NOCORR
      const float2 c = make_float2(0.f, 0.f);
#else
      const float2 c = lds_f2(corr + 4 * (t * RC + 2 * r2));
#endif
      float2 v = u[0];
#pragma unroll
      for (int k = 1; k < 8; k++)
        if (k < NKG) { v.x += u[k].x; v.y += u[k].y; }
      v.x = __fmaf_rn(v.x, sc.x, c.x);
      v.y = __fmaf_rn(v.y, sc.y, c.y);
      if (S == 1) {  // pass 0 (S == 1 only): t = t0 < 1 with smem garbage; pass 1 rewrites the same element
        const int orow = a.ilv ? ((g + (r2 >> 3) * (a.n / R)) << 4) + ((2 * r2) & 15) : g * R + 2 * r2;
        if (a.out_f32) *reinterpret_cast<float2*>(reinterpret_cast<float*>(a.out) + (size_t)t * a.n + orow) = v;
        else st_bf16x2(a.out + (size_t)t * a.n + orow, v);
      } else if (a.redm) {
        float* ws = reinterpret_cast<float*>(a.part) + (size_t)t * a.n + 16 * g + 2 * (r2 & 7);
        atomicAdd(ws, v.x);
        atomicAdd(ws + 1, v.y);
      } else if (myslice == s) {
        sts_f2(vb + 4 * (t * R + 2 * r2), v);
      } else {
        st_tagged2(mine + (size_t)t * R + 2 * r2, v, ep);
      }
    }
  }
  }
#ifdef B12_STAMPS
  if (tid == 0) a.st[(size_t)blockIdx.x * 8 + 6] = (unsigned long long)(clock64() - e1c0);
#endif
  }  // pass
  const uint32_t ep = S > 1 ? lds32(epw) : 0u;

  if (S == 1) { if (tid == 0) B12_ST(3); return; }
  if (a.redm) {  // the last of the S arrivals of row group g writes rows [16 g, 16 g + 16) and re-zeroes them
    __threadfence();
    __syncthreads();
    if (tid == 0) {
      const unsigned old = atomicAdd(a.ctr + g, 1u);
      sts_u32(epw, (old % (unsigned)S) == (unsigned)(S - 1) ? 1u : 0u);
    }
    __syncthreads();
    if (lds32(epw)) {
      __threadfence();
      float* ws = reinterpret_cast<float*>(a.part);
      float* o = reinterpret_cast<float*>(a.out);
      for (int e = tid; e < 16 * m; e += nthr) {
        const int t = e >> 4, r = e & 15;
        const size_t ix = (size_t)t * a.n + 16 * g + r;
        float v;
        asm volatile("ld.relaxed.gpu.global.f32 %0, [%1];" : "=f"(v) : "l"(ws + ix) : "memory");
        o[ix] = v;
        ws[ix] = 0.f;
      }
    }
    if (tid == 0) B12_ST(3);
    return;
  }
  if (tid == 0) B12_ST(3);
  // ---- E2: pull the S - 1 peers' pairs of my slice (rows s RS + 2 rr): q = (peer index, t), all loads in flight
  const int RS2 = RS >> 1, QS = nthr / RS2, q0 = tid / RS2, rr = tid - q0 * RS2;
  const int NQ = (S - 1) * m;
  const uint32_t pv = vb + 4 * (m * R);  // [S - 1][m][RS]
  if (q0 < QS) {
    for (int qb = q0; qb < NQ; qb += 8 * QS) {
      uint4 w[8];
      const unsigned long long* ptr[8];
      int dst[8];
#pragma unroll
      for (int i = 0; i < 8; i++) {
        ptr[i] = nullptr;
        const int qq = qb + i * QS;
        if (qq < NQ) {
          const int sp = qq / m, t = qq - sp * m;
          const int s2 = sp < s ? sp : sp + 1;
          ptr[i] = a.part + ((size_t)(g * S + s2) * m + t) * R + s * RS + 2 * rr;
          dst[i] = qq * RS + 2 * rr;
          w[i] = ld_tagged2(ptr[i]);
        }
      }
#pragma unroll
      for (int i = 0; i < 8; i++) {
        if (ptr[i]) {
          while (!(B12_MUTANT & 1) && (w[i].y != ep || w[i].w != ep)) w[i] = ld_tagged2(ptr[i]);
          sts_f2(pv + 4 * dst[i], make_float2(__uint_as_float(w[i].x), __uint_as_float(w[i].z)));
        }
      }
    }
  }
  __syncthreads();
  if (tid == 0) B12_ST(4);
  // ---- E3: own slice, fixed k-slice order
  const int T3 = nthr / RS2;
  if (q0 < T3) {
    for (int t = q0; t < m; t += T3) {
      float2 u[16];
#pragma unroll
      for (int s2 = 0; s2 < 16; s2++)
        if (s2 < S) u[s2] = s2 == s ? lds_f2(vb + 4 * (t * R + s * RS + 2 * rr))
                                    : lds_f2(pv + 4 * (((s2 < s ? s2 : s2 - 1) * m + t) * RS + 2 * rr));
      float2 sum = u[0];
#pragma unroll
      for (int s2 = 1; s2 < 16; s2++)
        if (s2 < S) { sum.x += u[s2].x; sum.y += u[s2].y; }
      st_bf16x2(a.out + (size_t)t * a.n + g * R + s * RS + 2 * rr, sum);
    }
  }
  if (tid == 0) B12_ST(5);
}

// ---- host side
typedef CUresult (*TmEncodeFn)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                               const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                               CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
inline TmEncodeFn tm_encode() {
  static TmEncodeFn fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult qr;
    cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", (void**)&fn, 12000, cudaEnableDefault, &qr);
  }
  return fn;
}
// x [m][K] bf16 as [K/64 k-blocks][m tokens][64 k]; box {64, m, KCB}, 128 B swizzle
inline bool x_tmap(CUtensorMap* tm, const void* x, int m, int K, int KCB) {
  cuuint64_t dims[3] = {64, (cuuint64_t)m, (cuuint64_t)(K / 64)};
  cuuint64_t strides[2] = {(cuuint64_t)K * 2, 128};
  cuuint32_t box[3] = {64, (cuuint32_t)m, (cuuint32_t)KCB}, es[3] = {1, 1, 1};
  TmEncodeFn fn = tm_encode();
  return fn && fn(tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, const_cast<void*>(x), dims, strides, box, es,
                  CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE,
                  CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}
inline size_t smem_bytes(const Args& a) {
  const int R = 16 * a.F;
#ifdef B12_NOCORR
  return 1024 + (size_t)a.NS * a.SLOT + a.eslot + 16 + 16 * a.NS + 8;
#else
  return 1024 + (size_t)a.NS * a.SLOT + a.eslot + (((size_t)a.m * (R + 2) * 4 + 15) & ~15) + 16 + 16 * a.NS + 8;
#endif
}
template <int NT, int FPW, int KPW>
inline cudaError_t launch_t(const CUtensorMap& tm, const Args& a, size_t smem, cudaStream_t st) {
  auto k = b12_kernel<NT, FPW, KPW>;
  static bool init = false;
  if (!init) {
    cudaError_t e = cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, 227 * 1024);
    if (e != cudaSuccess) return e;
    cudaFuncSetAttribute(k, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    init = true;
  }
  k<<<a.C, (a.NCW + 2) * 32, smem, st>>>(tm, a);
  return cudaGetLastError();
}
inline cudaError_t launch(const Args& a, const void* x, int K, int fpw, int kpw, cudaStream_t st) {
  CUtensorMap tm;
  if (!x_tmap(&tm, x, a.m, K, a.KCB)) return cudaErrorInvalidValue;
  const size_t smem = smem_bytes(a);
  if (smem > 227 * 1024) return cudaErrorInvalidValue;
  const int NT = (a.m + 7) / 8;
#define B12_CASE(NT_, FPW_, KPW_) \
  if (NT == NT_ && fpw == FPW_ && kpw == KPW_) return launch_t<NT_, FPW_, KPW_>(tm, a, smem, st);
  B12_CASE(1,2,1) B12_CASE(2,2,1) B12_CASE(3,2,1) B12_CASE(4,2,1) B12_CASE(1,1,2)
#undef B12_CASE
  return cudaErrorInvalidValue;
}

}  // namespace b12

void b12_gemm(torch::Tensor x, torch::Tensor w, torch::Tensor esc, torch::Tensor out,
              torch::Tensor part, torch::Tensor ctr, std::vector<int64_t> cfg) {
  b12::Args a{};
  a.w = (const uint8_t*)w.data_ptr();
  a.esc = (const uint8_t*)esc.data_ptr();
  a.out = (__nv_bfloat16*)out.data_ptr();
  a.part = (unsigned long long*)part.data_ptr();
  a.ctr = (unsigned*)ctr.data_ptr();
  a.st = nullptr;
  a.m = (int)x.size(0);
  a.C = (int)cfg[0]; a.S = (int)cfg[1]; a.F = (int)cfg[2]; a.KCB = (int)cfg[3]; a.nitems = (int)cfg[4];
  a.kbs = (int)cfg[5]; a.IB = (int)cfg[6]; a.SLOT = (int)cfg[7]; a.NS = (int)cfg[8]; a.eslot = (int)cfg[9];
  a.NCW = (int)cfg[10];
  a.n = (int)cfg[13];
  a.out_f32 = out.scalar_type() == torch::kFloat32;
  a.pdl = (int)cfg[15]; a.ilv = (int)cfg[16]; a.redm = (int)cfg[17]; a.twopass = (int)cfg[18];
  cudaError_t e = b12::launch(a, x.data_ptr(), (int)cfg[14], (int)cfg[11], (int)cfg[12], at::cuda::getCurrentCUDAStream());
  TORCH_CHECK(e == cudaSuccess, "b12 launch: ", cudaGetErrorString(e));
}

// rk: the router y[m, 256] (fp32) = x[m, 8192] @ (hi + lo)^T for 1 <= m <= 8, sm_90a (agent dense2, r5).
// W = the rules' BF16 hi + lo split of the FP32 router, both halves BF12 (own exponent windows), concatenated along k:
// W' [256][16384], x' = [x | x]. CTA = (row group g of 16 rows, k quarter q of 4096): cluster of 4 along k (rank q;
// q 0-1 = hi, 2-3 = lo); 64 CTAs. Stage = KCB k-blocks of the group's FU (KCB x 1536 B) + the x chunk (3D TMA box
// {64, m, KCB}, 128 B swizzle); warp w (of 8) owns k-blocks w, w + 8 of every stage (mma.sync, A = decoded BF12).
// BF12 escapes (the MMA sees the placeholder 2^-15 in the scaled domain): the producer warp copies x at each stage's
// escape columns (all lanes, before the slot is reused); the epilogue adds x (w' - 2^-15) per row (exact on one-hot
// rows). End: the 8 warps' partials meet in smem in fixed order, x 2^(e0 - 112) of this CTA's half, then a DSMEM
// reduce-scatter: rank q sums rows [4 q, 4 q + 4) over ranks 0..3 in order and stores fp32.
#include <cstdint>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>

namespace rk {

constexpr int FUB = 1536;
constexpr uint32_t KB12 = 0x38003800u, DM12 = 0x87FF87FFu;

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint32_t a, uint32_t n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(a), "r"(n)); }
__device__ __forceinline__ void mbar_wait(uint32_t a, uint32_t parity) {
  asm volatile("{\n .reg .pred p;\n W_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W_%=;\n}\n"
               :: "r"(a), "r"(parity) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t a) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(a) : "memory"); }
__device__ __forceinline__ void mbar_expect(uint32_t a, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(a), "r"(bytes) : "memory");
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
__device__ __forceinline__ void tma3d_g2s(uint32_t dst, const CUtensorMap* tm, int c0, int c1, int c2, uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];"
               :: "r"(dst), "l"(tm), "r"(c0), "r"(c1), "r"(c2), "r"(bar) : "memory");
}
__device__ __forceinline__ void ldsm_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void mma16816(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t lds32(uint32_t a) { uint32_t v; asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a)); return v; }
__device__ __forceinline__ float lds_f32(uint32_t a) { float v; asm volatile("ld.shared.f32 %0, [%1];" : "=f"(v) : "r"(a)); return v; }
__device__ __forceinline__ void sts_f32(uint32_t a, float v) { asm volatile("st.shared.f32 [%0], %1;" :: "r"(a), "f"(v) : "memory"); }
__device__ __forceinline__ uint32_t rotr(uint32_t x, uint32_t n) { uint32_t d; asm("shf.r.wrap.b32 %0, %1, %1, %2;" : "=r"(d) : "r"(x), "r"(n)); return d; }
__device__ __forceinline__ uint32_t lop_and_or(uint32_t a, uint32_t k) {
  uint32_t d; asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(d) : "r"(a), "n"(DM12), "r"(k)); return d;
}
__device__ __forceinline__ uint32_t xor3(uint32_t a, uint32_t b, uint32_t c) {
  uint32_t d; asm("lop3.b32 %0, %1, %2, %3, 0x96;" : "=r"(d) : "r"(a), "r"(b), "r"(c)); return d;
}
__device__ __forceinline__ void lds_decode_fu(uint32_t fu, int lane, uint32_t (&r)[4][4]) {
  uint32_t w[12];
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(w[0]), "=r"(w[1]), "=r"(w[2]), "=r"(w[3]) : "r"(fu + lane * 16));
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(w[4]), "=r"(w[5]), "=r"(w[6]), "=r"(w[7]) : "r"(fu + 512 + lane * 16));
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(w[8]), "=r"(w[9]), "=r"(w[10]), "=r"(w[11]) : "r"(fu + 1024 + lane * 16));
#pragma unroll
  for (int sp = 0; sp < 4; sp++) {
    r[sp][0] = lop_and_or(w[3 * sp], KB12);
    r[sp][1] = lop_and_or(w[3 * sp + 1], KB12);
    r[sp][2] = lop_and_or(w[3 * sp + 2], KB12);
    r[sp][3] = lop_and_or(xor3(rotr(w[3 * sp], 12), rotr(w[3 * sp + 1], 8), rotr(w[3 * sp + 2], 4)), KB12);
  }
}
struct Args {
  const uint8_t* w;            // tape [16 g][4 q][64 kb][1536]
  const uint8_t* blob;         // [64][bslot]: scale[16] f32 | woff[9] u32 (pad 16 words) | entries uint2 {w0, stage}
  float* out;                  // [m][256]
  unsigned long long* st;      // stamps (RK_STAMPS)
  int m, KCB, NS, SLOT, bslot, emw;  // emw: escape slots (>= max E per CTA, multiple of 4)
};
#ifdef RK_STAMPS
__device__ __forceinline__ unsigned long long g_gt() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
#define R_ST(i) a.st[(size_t)blockIdx.x * 8 + (i)] = g_gt()
#else
#define R_ST(i) ((void)0)
#endif

template <int NT>
__global__ void __launch_bounds__(288, 1) rk_kernel(const __grid_constant__ CUtensorMap tmX, const __grid_constant__ Args a) {
  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~uintptr_t(1023));
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int b = blockIdx.x, q = b & 3, g = b >> 2;
  const int m = a.m, KCB = a.KCB, NS = a.NS, nst = 64 / KCB;
  const uint32_t SLOT = a.SLOT, IB = KCB * FUB, XB = KCB * m * 128;
  const uint32_t ring = smem_u32(smem);
  const uint32_t blob = ring + NS * SLOT;
  // blob: scale[16] f32 | soff[nst + 1 <= 9] u32 (word 16) | rowoff[17] u32 (word 32) | delta[E] f32 (word 64) |
  // stage entries u32 {e | kk << 16 | kbl << 24} by stage (word 64 + emw); escapes indexed e = 0..E-1 in row order
  const uint32_t scs = blob, soff = blob + 64, roff = blob + 128, dlt = blob + 256, sent = blob + 256 + 4 * a.emw;
  const uint32_t red = blob + a.bslot;                  // [8 warps][m][16] fp32 partials
  const uint32_t xesc = red + ((8 * m * 16 * 4 + 15) & ~15);  // [E][32] fp32: x[t][k] at each escape
  const uint32_t bars = xesc + 128 * a.emw;
  const uint32_t full0 = bars, empty0 = bars + 8 * NS, ebar = bars + 16 * NS;
  const uint8_t* wbase = a.w + (size_t)b * 64 * FUB;
  const int xkb0 = (q & 1) * 64;                         // x k-block of this quarter (hi and lo read the same x)

  auto fill = [&](int j, int sl) {
    const uint32_t sb = ring + sl * SLOT;
    mbar_expect(full0 + 8 * sl, IB + XB);
    bulk_g2s(sb, wbase + (size_t)j * IB, IB, full0 + 8 * sl);
    tma3d_g2s(sb + IB, &tmX, 0, 0, xkb0 + j * KCB, full0 + 8 * sl);
  };
  if (tid == 256) {
    R_ST(0);
    for (int i = 0; i < NS; i++) mbar_init(full0 + 8 * i, 1);
    mbar_init(ebar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    mbar_expect(ebar, (uint32_t)a.bslot);
    bulk_g2s(blob, a.blob + (size_t)b * a.bslot, (uint32_t)a.bslot, ebar);
    const int first = nst < NS ? nst : NS;
    for (int j = 0; j < first; j++) fill(j, j);
    for (int i = 0; i < NS; i++) mbar_init(empty0 + 8 * i, 8);
  }
  __syncthreads();
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  if (warp == 8) {  // producer: refills; all 32 lanes capture x at each stage's escapes before its slot is reused
    mbar_wait(ebar, 0);
    for (int j = 0; j < nst; j++) {
      const int sl = j % NS;
      const uint32_t sb = ring + sl * SLOT;
      const uint32_t e0 = lds32(soff + 4 * j), e1 = lds32(soff + 4 * j + 4);
      // wait on every stage in order (never more than one phase ahead of a slot's barrier: a parity wait on a barrier
      // two phases behind would return at once)
      mbar_wait(full0 + 8 * sl, (j / NS) & 1);
      if (e0 < e1) {
        const uint32_t np = (e1 - e0) * (uint32_t)m;
        for (uint32_t pi = lane; pi < np; pi += 32) {
          const uint32_t ei = e0 + pi / (uint32_t)m, t = pi % (uint32_t)m;
          const uint32_t en = lds32(sent + 4 * ei);
          const uint32_t k6 = (en >> 16) & 63, kbl = en >> 24;
          const uint32_t r = kbl * (uint32_t)m + t;
          uint16_t xv;
          asm volatile("ld.shared.u16 %0, [%1];" : "=h"(xv) : "r"(sb + IB + r * 128 + (((k6 >> 3) ^ (r & 7u)) << 4) + (k6 & 7) * 2));
          sts_f32(xesc + 4 * ((en & 0xFFFFu) * 32 + t), __uint_as_float((uint32_t)xv << 16));
        }
        __syncwarp();
      }
      if (lane == 0 && j + NS < nst) {
        mbar_wait(empty0 + 8 * sl, (j / NS) & 1);
        fill(j + NS, sl);
      }
    }
  } else {
    float acc[NT][4];
#pragma unroll
    for (int jn = 0; jn < NT; jn++) acc[jn][0] = acc[jn][1] = acc[jn][2] = acc[jn][3] = 0.f;
    const int mi = lane >> 3;
    int trow[NT];
#pragma unroll
    for (int jn = 0; jn < NT; jn++) {
      const int t = 8 * jn + (lane & 7);
      trow[jn] = t < m ? t : m - 1;
    }
    mbar_wait(ebar, 0);
    for (int j = 0; j < nst; j++) {
      const int sl = j % NS;
      mbar_wait(full0 + 8 * sl, (j / NS) & 1);
      if (tid == 0 && j == 0) R_ST(1);
      const uint32_t sb = ring + sl * SLOT;
      for (int kbl = warp; kbl < KCB; kbl += 8) {
        uint32_t bx[4][NT][2];
#pragma unroll
        for (int jn = 0; jn < NT; jn++) {
          const uint32_t r = (uint32_t)(kbl * m + trow[jn]);
          const uint32_t xa = sb + IB + r * 128;
          ldsm_x4(xa + ((((uint32_t)mi) ^ (r & 7u)) << 4), bx[0][jn][0], bx[0][jn][1], bx[1][jn][0], bx[1][jn][1]);
          ldsm_x4(xa + ((((uint32_t)(4 + mi)) ^ (r & 7u)) << 4), bx[2][jn][0], bx[2][jn][1], bx[3][jn][0], bx[3][jn][1]);
        }
        uint32_t ra[4][4];
        lds_decode_fu(sb + (uint32_t)(kbl * FUB), lane, ra);
#pragma unroll
        for (int sp = 0; sp < 4; sp++)
#pragma unroll
          for (int jn = 0; jn < NT; jn++) mma16816(acc[jn], ra[sp], bx[sp][jn][0], bx[sp][jn][1]);
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(empty0 + 8 * sl);
    }
    if (tid == 0) R_ST(2);
    // partials -> red[warp][t][row]
    const int gq = lane >> 2, qq = lane & 3;
#pragma unroll
    for (int jn = 0; jn < NT; jn++)
#pragma unroll
      for (int h = 0; h < 4; h++) {
        const int row = gq + 8 * (h >> 1), t = 8 * jn + 2 * qq + (h & 1);
        if (t < m) sts_f32(red + 4 * ((warp * m + t) * 16 + row), acc[jn][h]);
      }
  }
  __syncthreads();
  // fixed-order sum of the 8 warps' partials, scaled by this half's 2^(e0 - 112): red2[t][row] (after red)
  const uint32_t sum0 = ring;  // the ring is free now: [m][16] fp32
  for (int e = tid; e < m * 16; e += 288) {
    const int t = e >> 4, row = e & 15;
    float v = lds_f32(red + 4 * ((0 * m + t) * 16 + row));
#pragma unroll
    for (int w = 1; w < 8; w++) v += lds_f32(red + 4 * ((w * m + t) * 16 + row));
    // escapes of this row: the MMA used the placeholder 2^-15; add x (w' - 2^-15) (exact on one-hot rows)
    const uint32_t ea = lds32(roff + 4 * row), eb = lds32(roff + 4 * row + 4);
    for (uint32_t ee = ea; ee < eb; ee++) v = __fmaf_rn(lds_f32(xesc + 4 * (ee * 32 + t)), lds_f32(dlt + 4 * ee), v);
    sts_f32(sum0 + 4 * e, v * lds_f32(scs + 4 * row));
  }
  // cluster: every CTA's sum0 is ready (release / acquire at cluster scope; the ring has drained)
  asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
  if (tid == 0) R_ST(3);
  // rank q: rows [4 q, 4 q + 4), tokens t: sum over ranks 0..3 in order
  for (int e = tid; e < m * 4; e += 288) {
    const int t = e >> 2, row = 4 * q + (e & 3);
    float v = 0.f;
#pragma unroll
    for (int r = 0; r < 4; r++) {
      uint32_t ra_;
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra_) : "r"(sum0 + 4 * (t * 16 + row)), "r"(r));
      float u;
      asm volatile("ld.shared::cluster.f32 %0, [%1];" : "=f"(u) : "r"(ra_) : "memory");
      v = r == 0 ? u : v + u;
    }
    a.out[(size_t)t * 256 + 16 * g + row] = v;
  }
  // keep this CTA's smem alive until every peer has read it
  asm volatile("barrier.cluster.arrive.relaxed.aligned;\nbarrier.cluster.wait.aligned;" ::: "memory");
  if (tid == 0) R_ST(4);
}

typedef CUresult (*TmEncodeFn)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                               const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                               CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
inline TmEncodeFn tm_encode() {
  static TmEncodeFn fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult qr;
    cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", (void**)&fn, 12000, cudaEnableDefault, &qr);
  }
  return fn;
}
inline size_t smem_bytes(const Args& a) {
  return 1024 + (size_t)a.NS * a.SLOT + a.bslot + ((8 * a.m * 16 * 4 + 15) & ~15) + 128 * a.emw + 16 * a.NS + 16;
}
template <int NT>
inline cudaError_t launch_t(const CUtensorMap& tm, const Args& a, size_t smem, cudaStream_t st) {
  auto k = rk_kernel<NT>;
  static bool init = false;
  if (!init) {
    cudaError_t e = cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, 227 * 1024);
    if (e != cudaSuccess) return e;
    init = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(64);
  cfg.blockDim = dim3(288);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = st;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = 4;
  at[0].val.clusterDim.y = 1;
  at[0].val.clusterDim.z = 1;
  cfg.attrs = at;
  cfg.numAttrs = 1;
  return cudaLaunchKernelEx(&cfg, k, tm, a);
}
inline cudaError_t launch(const Args& a, const void* x, cudaStream_t st) {
  TmEncodeFn fn = tm_encode();
  if (!fn || a.m < 1 || a.m > 32) return cudaErrorInvalidValue;
  CUtensorMap tm;
  cuuint64_t dims[3] = {64, (cuuint64_t)a.m, 128};
  cuuint64_t strides[2] = {8192 * 2, 128};
  cuuint32_t box[3] = {64, (cuuint32_t)a.m, (cuuint32_t)a.KCB}, es[3] = {1, 1, 1};
  if (fn(&tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, const_cast<void*>(x), dims, strides, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
         CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS)
    return cudaErrorInvalidValue;
  const size_t smem = smem_bytes(a);
  if (smem > 227 * 1024) return cudaErrorInvalidValue;
  const int NT = (a.m + 7) / 8;
  if (NT == 1) return launch_t<1>(tm, a, smem, st);
  if (NT == 2) return launch_t<2>(tm, a, smem, st);
  if (NT == 3) return launch_t<3>(tm, a, smem, st);
  return launch_t<4>(tm, a, smem, st);
}

}  // namespace rk

void rk_gemm(torch::Tensor x, torch::Tensor w, torch::Tensor blob, torch::Tensor out, std::vector<int64_t> cfg) {
  rk::Args a{};
  a.w = (const uint8_t*)w.data_ptr();
  a.blob = (const uint8_t*)blob.data_ptr();
  a.out = (float*)out.data_ptr();
  a.st = nullptr;
  a.m = (int)x.size(0);
  a.KCB = (int)cfg[0]; a.NS = (int)cfg[1]; a.SLOT = (int)cfg[2]; a.bslot = (int)cfg[3]; a.emw = (int)cfg[4];
  cudaError_t e = rk::launch(a, x.data_ptr(), at::cuda::getCurrentCUDAStream());
  TORCH_CHECK(e == cudaSuccess, "rk launch: ", cudaGetErrorString(e));
}

// f12: lean BF12 weight-stream GEMV / skinny GEMM y[m, n] = x[m, K] @ W[n, K]^T for 1 <= m <= 32, sm_90a
// (agent bf16-F, r5). Built on dense's b12 (BF12 decode, mma.sync consumer) and dense2's rk2 (escape patches) with:
// - a per-CTA work list of SEGMENTS (prepare-time plan): segment = F 16-row tiles x a contiguous k-block range,
//   streamed as items of KCB k-blocks x F FUs (24 KB) + the x chunk (one 3D TMA box), CTA-contiguous tape.
//   kind FINAL: the segment covers the whole K: its rows are written at the segment end.
//   kind PUB:   a k piece of a tile group, published as tagged words {fp32, call epoch} (no fence; 8 B words are
//               single-copy atomic). Plans put PUB segments first, so they are published early.
//   kind OWN:   the k piece kept in smem; at the CTA's end the owner pulls the group's PUB pieces (published long
//               before) and sums all pieces in fixed k order. At most one OWN segment per CTA, always the last.
//   This gives balanced byte splits (qkv's 144 tiles over 128 CTAs) without a tail reduction step.
// - lean prologue: per-CTA plan words in the kernel parameters (no dependent global load before the first copies);
//   lane 0 of the producer warp inits only the full barriers, issues the first NS items, then the metadata blob,
//   then inits the empty barriers.
// - pair mode (router): F = 2 with FU 0 = hi tile, FU 1 = lo tile of the same 16 rows (BF16 hi + lo split of the
//   FP32 router, each BF12 with its own row windows); both scaled partials summed per row in fixed order; fp32 out.
// BF12 (pinned bf16c_format_v1): A fragments decode in registers to w * 2^(112 - e0[row]); the fp32 result is scaled
// back by 2^(e0 - 112). Escapes (weights outside the row's 16-exponent window, rare) are patched into the decoded A
// fragments as their exact scaled bf16 bits (prepare-time lists per item and k-block): no correction pass.
#include <cstdint>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>

namespace f12 {

constexpr int FUB = 1536;
constexpr uint32_t KB12 = 0x38003800u, DM12 = 0x87FF87FFu;
constexpr int MAXC = 132, MAXSEG = 4, MAXIT = 96, MAXG = 8;
enum { K_FINAL = 0, K_PUB = 1, K_OWN = 2, K_CLU = 3 };  // K_CLU: k piece of a cluster (rank = k order)
// blob words (per CTA): [0, 16) segment descriptors {kind, pslot | ownpos << 16 | cnt << 24, tiles01, tiles23};
// word 16: WCAP (start of the capture entries); [WOFF, +MAXIT + 1) capture offsets per item; [WRO, +MAXSEG * 65)
// escape offsets per (segment, row slot); [WSC, +MAXSEG * 64) row scales; [WDL, WCAP) escape deltas w - v0 (fp32, in
// (segment, row, k) order); [WCAP, ...) capture entries u32 {escape index | k-block in item << 16 | k << 24} by item.
constexpr int WOFF = 24, WRO = WOFF + MAXIT + 4, WSC = WRO + MAXSEG * 65 + 3, WDL = WSC + MAXSEG * 64;

#ifndef F12_MUTANT
#define F12_MUTANT 0  // gate mutants (must fail): 1 accept any tag, 2 skip escape corrections
#endif
#ifndef F12_DRY
#define F12_DRY 0  // 1: a dry pass of the segment-end code after item nit - 2 (instruction-cache warm-up, stores off)
#endif
#ifndef F12_DELAY_US
#define F12_DELAY_US 0  // order probe: CTAs with b % 3 == 1 delay every publication by this many us
#endif

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint32_t a, uint32_t n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(a), "r"(n)); }
__device__ __forceinline__ void mbar_wait(uint32_t a, uint32_t parity) {
  asm volatile("{\n .reg .pred p;\n W_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W_%=;\n}\n"
               :: "r"(a), "r"(parity) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t a) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(a) : "memory"); }
__device__ __forceinline__ void mbar_expect(uint32_t a, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(a), "r"(bytes) : "memory");
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
__device__ __forceinline__ void tma3d_g2s(uint32_t dst, const CUtensorMap* tm, int c0, int c1, int c2, uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];"
               :: "r"(dst), "l"(tm), "r"(c0), "r"(c1), "r"(c2), "r"(bar) : "memory");
}
__device__ __forceinline__ void ldsm_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void mma16816(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t lds32(uint32_t a) { uint32_t v; asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a)); return v; }
__device__ __forceinline__ float lds_f32(uint32_t a) { float v; asm volatile("ld.shared.f32 %0, [%1];" : "=f"(v) : "r"(a)); return v; }
__device__ __forceinline__ void sts_f32(uint32_t a, float v) { asm volatile("st.shared.f32 [%0], %1;" :: "r"(a), "f"(v) : "memory"); }
__device__ __forceinline__ float2 lds_f2(uint32_t a) { float2 v; asm volatile("ld.shared.v2.f32 {%0,%1}, [%2];" : "=f"(v.x), "=f"(v.y) : "r"(a)); return v; }
__device__ __forceinline__ void sts_f2(uint32_t a, float2 v) { asm volatile("st.shared.v2.f32 [%0], {%1,%2};" :: "r"(a), "f"(v.x), "f"(v.y) : "memory"); }
__device__ __forceinline__ uint32_t rotr(uint32_t x, uint32_t n) { uint32_t d; asm("shf.r.wrap.b32 %0, %1, %1, %2;" : "=r"(d) : "r"(x), "r"(n)); return d; }
__device__ __forceinline__ uint32_t lop_and_or(uint32_t a, uint32_t k) {
  uint32_t d; asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(d) : "r"(a), "n"(DM12), "r"(k)); return d;
}
__device__ __forceinline__ uint32_t xor3(uint32_t a, uint32_t b, uint32_t c) {
  uint32_t d; asm("lop3.b32 %0, %1, %2, %3, 0x96;" : "=r"(d) : "r"(a), "r"(b), "r"(c)); return d;
}
__device__ __forceinline__ void decode_frag(uint32_t A, uint32_t B, uint32_t C, uint32_t kreg, uint32_t (&r)[4]) {
  r[0] = lop_and_or(A, kreg);
  r[1] = lop_and_or(B, kreg);
  r[2] = lop_and_or(C, kreg);
  r[3] = lop_and_or(xor3(rotr(A, 12), rotr(B, 8), rotr(C, 4)), kreg);
}
// one FU (16 rows x 64 k) of this lane from shared memory -> r[k16 step][4]
__device__ __forceinline__ void lds_decode_fu(uint32_t fu, int lane, uint32_t kreg, uint32_t (&r)[4][4]) {
  uint32_t w[12];
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(w[0]), "=r"(w[1]), "=r"(w[2]), "=r"(w[3]) : "r"(fu + lane * 16));
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(w[4]), "=r"(w[5]), "=r"(w[6]), "=r"(w[7]) : "r"(fu + 512 + lane * 16));
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(w[8]), "=r"(w[9]), "=r"(w[10]), "=r"(w[11]) : "r"(fu + 1024 + lane * 16));
#pragma unroll
  for (int sp = 0; sp < 4; sp++) decode_frag(w[3 * sp], w[3 * sp + 1], w[3 * sp + 2], kreg, r[sp]);
}
// escape entry: bits 0-15 the exact scaled bf16 bits (w 2^(112 - e0)), 16-21 k in the k-block, 22-25 row in the FU.
// Branch-free: every lane computes the select; only the owner lane's register (k16 step, reg) changes.
__device__ __forceinline__ void patch(uint32_t (&r)[4][4], uint32_t ent, int lane) {
  const uint32_t kk = (ent >> 16) & 63, rr = (ent >> 22) & 15, val = ent & 0xFFFFu;
  const uint32_t k16 = kk & 15;
  const uint32_t idx = ((kk >> 4) << 2) | (rr >> 3) | ((k16 >> 3) << 1);
  const uint32_t tl = ((rr & 7) << 2) | ((k16 & 7) >> 1);
  const uint32_t sh = (k16 & 1) << 4;
  const uint32_t keep = ~(0xFFFFu << sh), ins = val << sh;
  const uint32_t tgt = ((uint32_t)lane == tl) ? idx : 99u;
#pragma unroll
  for (int i = 0; i < 16; i++) {
    const uint32_t v = r[i >> 2][i & 3];
    r[i >> 2][i & 3] = (tgt == (uint32_t)i) ? ((v & keep) | ins) : v;
  }
}
// two tagged words {v.x, tag}, {v.y, tag} (16 B; each 8 B word single-copy atomic)
__device__ __forceinline__ void st_tagged2(unsigned long long* p, float2 v, uint32_t tag) {
  asm volatile("st.relaxed.gpu.global.v4.u32 [%0], {%1, %2, %3, %2};" :: "l"(p), "r"(__float_as_uint(v.x)), "r"(tag), "r"(__float_as_uint(v.y)) : "memory");
}
__device__ __forceinline__ uint4 ld_tagged2(const unsigned long long* p) {
  uint4 w;
  asm volatile("ld.relaxed.gpu.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(w.x), "=r"(w.y), "=r"(w.z), "=r"(w.w) : "l"(p) : "memory");
  return w;
}
__device__ __forceinline__ unsigned long long gtime() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }

struct CtaP {            // per CTA, in the kernel parameters
  uint32_t tape16;       // offset of the CTA's first item, 16 B units
  uint16_t nit;          // items
  uint8_t nseg, pad;
  uint8_t send[MAXSEG];  // one past each segment's last item
  uint16_t kb0[MAXSEG];  // x k-block of each segment's first item
  uint8_t jg[2];         // item at whose start the peer words of OWN segment 0 / 1 are loaded (published by then)
  uint8_t pad2[2];
};
struct Args {
  const uint8_t* tape;
  const uint8_t* blob;           // [C][bslot]
  void* out;                     // [m][n] bf16 (fp32 if out_f32)
  unsigned long long* ws;        // [nslot][mb][RO] tagged partials of PUB segments
  unsigned* ctr;                 // [C][4] call counters (bulk-copied with the blob)
  unsigned long long* st;        // [C][8] %globaltimer stamps (F12_STAMPS)
  int m, n, mb, F, KCB, NS, SLOT, IB, bslot, NCW, RO, out_f32, pair, cls, emw, esc;  // emw: max escapes per CTA
  long long jstride;             // bytes between a CTA's items (IB: CTA-contiguous tape; C IB: interleaved)
  CtaP cta[MAXC];
};

#if defined(F12_STAMPS) && defined(F12_CLK)
#define F_ST(i) a.st[(size_t)blockIdx.x * 8 + (i)] = (unsigned long long)clock64() + (1ull << 40)
#elif defined(F12_STAMPS)
#define F_ST(i) a.st[(size_t)blockIdx.x * 8 + (i)] = gtime()
#else
#define F_ST(i) ((void)0)
#endif

template <int NT, int FPW, int KPW, int PAIR, int NFG, int ESC>
__global__ void __launch_bounds__(288, 1) f12_kernel(const __grid_constant__ CUtensorMap tmX, const __grid_constant__ Args a) {
  // ESC 0: escapes patched into the decoded A fragments by the consumers (exact scaled bf16 bits; few escapes per
  // k-block); ESC 1: the MMA uses the placeholder, the producer warp captures x at the escape columns, the epilogue
  // adds x (w - v0) per row (escape-heavy weights).
  constexpr int F = NFG * FPW, NKG = 8 / NFG, KCB = NKG * KPW, R = 16 * F, NF = F * NT, NCW = 8, NTHR = NCW * 32;
  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~uintptr_t(1023));
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, b = blockIdx.x;
  const int m = a.m, NS = a.NS, RO = PAIR ? 16 : R;
  const int nit = a.cta[b].nit;
  const uint32_t SLOT = a.SLOT, IB = a.IB, XB = (uint32_t)(KCB * m * 128);
  const uint32_t ring = smem_u32(smem);
  const uint32_t red = ring + NS * SLOT;                       // [NKG][NF][32 lanes][4] fp32 fragments
  const uint32_t xch = red + NKG * NF * 512;                   // [NF][32][4] fp32: this CTA's piece (cluster mode)
  const uint32_t blob = xch + (a.cls ? NF * 512 : 0);
  const uint32_t epw = blob + a.bslot;                         // call counter (16 B)
  const uint32_t xesc = epw + 16;                              // [emw][mb] fp32: x at every escape (producer)
  const uint32_t bars = xesc + ((a.emw * a.mb * 4 + 15) & ~15);  // full[NS], empty[NS], ebar
  const uint32_t full0 = bars, empty0 = bars + 8 * NS, ebar = bars + 16 * NS;
  const uint8_t* wbase = a.tape + (size_t)a.cta[b].tape16 * 16;

  int ps = 0, psbeg = 0;  // producer: current segment of the next fill
  auto fill = [&](int j, int sl) {
    while (j >= (int)a.cta[b].send[ps]) { psbeg = a.cta[b].send[ps]; ps++; }
    const int kb = a.cta[b].kb0[ps] + (j - psbeg) * KCB;
    mbar_expect(full0 + 8 * sl, IB + XB);
    bulk_g2s(ring + sl * SLOT, wbase + (size_t)j * a.jstride, IB, full0 + 8 * sl);
    tma3d_g2s(ring + sl * SLOT + IB, &tmX, 0, 0, kb, full0 + 8 * sl);
  };
  if (warp == NCW && lane == 0) {  // ---- producer prologue: metadata blob, then the first items
    F_ST(0);
    for (int i = 0; i < NS; i++) mbar_init(full0 + 8 * i, 1);
    mbar_init(ebar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    mbar_expect(ebar, (uint32_t)a.bslot + 16);
    bulk_g2s(blob, a.blob + (size_t)b * a.bslot, (uint32_t)a.bslot, ebar);
    bulk_g2s(epw, a.ctr + 4 * b, 16, ebar);
    const int first = nit < NS ? nit : NS;
    for (int j = 0; j < first; j++) fill(j, j);
    for (int i = 0; i < NS; i++) mbar_init(empty0 + 8 * i, NCW);
  }
  __syncthreads();
  if (warp == NCW) {  // ---- producer warp: x at each item's escape columns (all lanes, while the item is resident),
    // the segment-end signal for the consumers (named barrier 2), refills when the consumers released a slot
    mbar_wait(ebar, 0);
    const uint32_t wcap = lds32(blob + 64);
    int ss = 0;
    for (int j = 0; j < nit; j++) {
      const int sl = j % NS;
      const uint32_t sb = ring + sl * SLOT;
      mbar_wait(full0 + 8 * sl, (j / NS) & 1);  // every item in order (never two phases behind a barrier)
      const uint32_t c0 = ESC ? lds32(blob + 4 * (WOFF + j)) : 0u, c1 = ESC ? lds32(blob + 4 * (WOFF + j + 1)) : 0u;
      const uint32_t np = (c1 - c0) * (uint32_t)m;
      for (uint32_t pi = lane; pi < np; pi += 32) {
        const uint32_t en = lds32(blob + 4 * (wcap + c0 + pi / (uint32_t)m)), t = pi % (uint32_t)m;
        const uint32_t k6 = en >> 24, kbl = (en >> 16) & 0xFF;
        const uint32_t r = kbl * (uint32_t)m + t;
        uint16_t xv;
        asm volatile("ld.shared.u16 %0, [%1];" : "=h"(xv) : "r"(sb + IB + r * 128 + (((k6 >> 3) ^ (r & 7u)) << 4) + (k6 & 7) * 2));
        sts_f32(xesc + 4 * ((en & 0xFFFFu) * (uint32_t)a.mb + t), __uint_as_float((uint32_t)xv << 16));
      }
      __syncwarp();
      if (j + 1 == (int)a.cta[b].send[ss]) {
        // one arrival per consumer-side bar.sync 2: the previous segment end's item must be released first (the
        // consumers release a segment-end item only after their bar.sync 2); a refilled slot was waited on already
        if (ss > 0) {
          const int pj = (int)a.cta[b].send[ss - 1] - 1;
          if (pj + NS >= nit) mbar_wait(empty0 + 8 * (pj % NS), (pj / NS) & 1);
        }
        asm volatile("bar.arrive 2, %0;" :: "n"(NTHR + 32) : "memory");  // this segment's escape x values are in place
        ss++;
      }
      if (lane == 0 && j + NS < nit) {
        mbar_wait(empty0 + 8 * sl, (j / NS) & 1);
        fill(j + NS, sl);
      }
      __syncwarp();
    }
    return;
  }

  const int fg = warp % NFG, kg = warp / NFG;
  const int gq = lane >> 2, q = lane & 3, mi = lane >> 3;
  float acc[FPW][NT][4];
#pragma unroll
  for (int f = 0; f < FPW; f++)
#pragma unroll
    for (int jn = 0; jn < NT; jn++) acc[f][jn][0] = acc[f][jn][1] = acc[f][jn][2] = acc[f][jn][3] = 0.f;
  int trow[NT];
#pragma unroll
  for (int jn = 0; jn < NT; jn++) {
    const int t = 8 * jn + (lane & 7);
    trow[jn] = t < m ? t : m - 1;
  }
  mbar_wait(ebar, 0);  // the blob (first in the copy queue): escape lists, scales, segment kinds, the call epoch
  const uint32_t ep = lds32(epw) + 1;
  if (tid == 0) a.ctr[4 * b] = ep;  // read by the next call (kernel boundary orders it)
  // OWN segments (<= 2, two pieces each): this warp's fragment fi = warp (NF <= 8 when a plan has OWN segments)
  int osg[2] = {-1, -1};
  {
    int c = 0;
    for (int i = 0; i < (int)a.cta[b].nseg; i++)
      if ((int)lds32(blob + 16 * i) == K_OWN && c < 2) osg[c++] = i;
  }
  float ownv[2][4];                 // the OWN segments' own pieces (this warp's fragment)
  unsigned long long w8[2][4];      // their peer pieces' tagged words, loaded early (item jg)
  bool issued[2] = {false, false};
  auto issue = [&](int oi) {  // load the peer words of OWN segment oi (they were published items ago)
    issued[oi] = true;
    const int fi = warp;
    if (osg[oi] < 0 || fi >= NF) return;
    const int pw = (int)lds32(blob + 16 * osg[oi] + 4);
    const int f = PAIR ? 0 : fi / NT, jn = PAIR ? fi : fi - (fi / NT) * NT;
    const int r0 = 16 * f + gq, t0 = 8 * jn + 2 * q;
    const unsigned long long* wp = a.ws + (size_t)(pw & 0xFFFF) * a.mb * RO + r0;
#pragma unroll
    for (int h = 0; h < 4; h++)
      if (t0 + (h & 1) < m)
        asm volatile("ld.relaxed.gpu.global.b64 %0, [%1];" : "=l"(w8[oi][h]) : "l"(wp + (size_t)(t0 + (h & 1)) * RO + 8 * (h >> 1)) : "memory");
  };
  int s = 0, no = 0;
  const int jdry = nit >= 2 ? nit - 2 : -1;
  const uint32_t wpo = ESC ? 0u : lds32(blob + 68), wpe = ESC ? 0u : lds32(blob + 72);  // patch offsets / entries
  for (int j = 0; j < nit; j++) {
    const int sl = j % NS;
    const uint32_t sb = ring + sl * SLOT;
    if (j == (int)a.cta[b].jg[0]) issue(0);
    if (j == (int)a.cta[b].jg[1]) issue(1);
    mbar_wait(full0 + 8 * sl, (j / NS) & 1);
    if (tid == 0 && j == 0) F_ST(1);
    {
      const uint32_t kreg = KB12;
#pragma unroll
      for (int kk = 0; kk < KPW; kk++) {
        const int kbl = kg * KPW + kk;
        uint32_t bx[4][NT][2];
#pragma unroll
        for (int jn = 0; jn < NT; jn++) {
          const uint32_t r = (uint32_t)(kbl * m + trow[jn]);
          const uint32_t xa = sb + IB + r * 128;
          ldsm_x4(xa + ((((uint32_t)mi) ^ (r & 7u)) << 4), bx[0][jn][0], bx[0][jn][1], bx[1][jn][0], bx[1][jn][1]);
          ldsm_x4(xa + ((((uint32_t)(4 + mi)) ^ (r & 7u)) << 4), bx[2][jn][0], bx[2][jn][1], bx[3][jn][0], bx[3][jn][1]);
        }
        int eo0 = 0, eo1 = 0;
        if (ESC == 0) {
          eo0 = (int)lds32(blob + 4 * (wpo + j * KCB + kbl));
          eo1 = (int)lds32(blob + 4 * (wpo + j * KCB + kbl + 1));
        }
#pragma unroll
        for (int ff = 0; ff < FPW; ff++) {
          uint32_t ra[4][4];
          lds_decode_fu(sb + (uint32_t)((kbl * F + fg * FPW + ff) * FUB), lane, kreg, ra);
#if !(F12_MUTANT & 2)
          for (int e = eo0; e < eo1; e++) {  // rare: exact scaled escape weights into the A fragments
            const uint32_t ent = lds32(blob + 4 * (wpe + e));
            if ((int)(ent >> 26) == fg * FPW + ff) patch(ra, ent, lane);
          }
#endif
#pragma unroll
          for (int sp = 0; sp < 4; sp++)
#pragma unroll
            for (int jn = 0; jn < NT; jn++) mma16816(acc[ff][jn], ra[sp], bx[sp][jn][0], bx[sp][jn][1]);
        }
      }
    }
    const bool send_now = j + 1 == (int)a.cta[b].send[s];
    __syncwarp();
    if (lane == 0 && !send_now) mbar_arrive(empty0 + 8 * sl);  // the slot is free (red has its own region)
    if (send_now || (F12_DRY && j == jdry)) {
      // ---- segment end: fragments -> red[kg][fi][lane]; one barrier; warp w reduces fragments fi = w, w + 8
      // over the k groups in fixed order, then FINAL / PUB / OWN from registers (short straight-line code).
      // dry: the same instructions once before the last segment end (global stores, cluster barriers and the
      // accumulator reset off), so that the real one runs from a warm instruction cache.
      const bool dry = !send_now;
      if (j + 1 == nit && tid == 0) F_ST(2);
#pragma unroll
      for (int ff = 0; ff < FPW; ff++)
#pragma unroll
        for (int jn = 0; jn < NT; jn++) {
          const int fi = (fg * FPW + ff) * NT + jn;
          asm volatile("st.shared.v4.f32 [%0], {%1,%2,%3,%4};" :: "r"(red + (((kg * NF + fi) << 5) + lane) * 16),
                       "f"(acc[ff][jn][0]), "f"(acc[ff][jn][1]), "f"(acc[ff][jn][2]), "f"(acc[ff][jn][3]) : "memory");
          if (!dry) acc[ff][jn][0] = acc[ff][jn][1] = acc[ff][jn][2] = acc[ff][jn][3] = 0.f;
        }
      if (dry) {
        asm volatile("bar.sync 1, %0;" :: "n"(NTHR) : "memory");
      } else {
        asm volatile("bar.sync 2, %0;" :: "n"(NTHR + 32) : "memory");  // + the producer: escape x captured
        if (lane == 0) mbar_arrive(empty0 + 8 * sl);  // released after bar.sync 2 (the producer's arrival order)
      }
      if (j + 1 == nit && tid == 0) F_ST(5);
      const int sx = dry ? (int)a.cta[b].nseg - 1 : s;  // dry: the last segment's path
      const uint32_t sd = blob + 16 * sx;
      const int kind = (int)lds32(sd), pw = (int)lds32(sd + 4);
      const uint32_t scs = blob + 4 * (WSC + sx * 64);
#ifdef F12_EPI2
      for (int rep = 0; rep < (m > 0 ? 2 : 1); rep++) {
        if (rep == 1 && j + 1 == nit && tid == 0) F_ST(7);
#endif
#pragma unroll
      for (int u = 0; u < 2; u++) {
        const int fi = warp + 8 * u;
        if (fi < (PAIR ? NT : NF)) {
          const int f = PAIR ? 0 : fi / NT, jn = PAIR ? fi : fi - (fi / NT) * NT;
          const int r0 = 16 * f + gq, t0 = 8 * jn + 2 * q;
          float v[4];
#pragma unroll
          for (int p = 0; p < (PAIR ? 2 : 1); p++) {
            const int fp = p ? NT + jn : fi, rp = r0 + 16 * p;
            float4 x0;
            asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(x0.x), "=f"(x0.y), "=f"(x0.z), "=f"(x0.w) : "r"(red + ((fp << 5) + lane) * 16));
#pragma unroll
            for (int k = 1; k < NKG; k++) {
              float4 x1;
              asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(x1.x), "=f"(x1.y), "=f"(x1.z), "=f"(x1.w) : "r"(red + (((k * NF + fp) << 5) + lane) * 16));
              x0.x += x1.x; x0.y += x1.y; x0.z += x1.z; x0.w += x1.w;
            }
            const float s0 = lds_f32(scs + 4 * rp), s1 = lds_f32(scs + 4 * (rp + 8));
            // escapes of rows rp, rp + 8: the MMA used the placeholder v0; + x (w - v0), (row, k) order
            float c[4] = {0.f, 0.f, 0.f, 0.f};
#if !(F12_MUTANT & 2)
            if (ESC) {
              const int ta = t0 < m ? t0 : m - 1, tb = t0 + 1 < m ? t0 + 1 : m - 1;
              const uint32_t ro = blob + 4 * (WRO + sx * 65 + rp);
              for (int e = (int)lds32(ro), e1 = (int)lds32(ro + 4); e < e1; e++) {
                const float d = lds_f32(blob + 4 * (WDL + e));
                c[0] = __fmaf_rn(lds_f32(xesc + 4 * (e * a.mb + ta)), d, c[0]);
                c[1] = __fmaf_rn(lds_f32(xesc + 4 * (e * a.mb + tb)), d, c[1]);
              }
              for (int e = (int)lds32(ro + 32), e1 = (int)lds32(ro + 36); e < e1; e++) {
                const float d = lds_f32(blob + 4 * (WDL + e));
                c[2] = __fmaf_rn(lds_f32(xesc + 4 * (e * a.mb + ta)), d, c[2]);
                c[3] = __fmaf_rn(lds_f32(xesc + 4 * (e * a.mb + tb)), d, c[3]);
              }
            }
#endif
            if (p == 0) { v[0] = __fmaf_rn(x0.x, s0, c[0]); v[1] = __fmaf_rn(x0.y, s0, c[1]); v[2] = __fmaf_rn(x0.z, s1, c[2]); v[3] = __fmaf_rn(x0.w, s1, c[3]); }
            else { v[0] += __fmaf_rn(x0.x, s0, c[0]); v[1] += __fmaf_rn(x0.y, s0, c[1]); v[2] += __fmaf_rn(x0.z, s1, c[2]); v[3] += __fmaf_rn(x0.w, s1, c[3]); }
          }
          if (kind == K_CLU) {
            asm volatile("st.shared.v4.f32 [%0], {%1,%2,%3,%4};" :: "r"(xch + ((fi << 5) + lane) * 16), "f"(v[0]), "f"(v[1]), "f"(v[2]), "f"(v[3]) : "memory");
          } else if (kind == K_OWN) {
            if (u == 0 && !dry) { ownv[no & 1][0] = v[0]; ownv[no & 1][1] = v[1]; ownv[no & 1][2] = v[2]; ownv[no & 1][3] = v[3]; }
          } else if (kind == K_PUB) {
            if (F12_DELAY_US > 0 && b % 3 == 1) {
              const unsigned long long d0 = gtime();
              while (gtime() - d0 < (unsigned long long)F12_DELAY_US * 1000ull) {}
            }
            unsigned long long* wp = a.ws + ((size_t)(pw & 0xFFFF) * a.mb) * RO + r0;
#pragma unroll
            for (int h = 0; h < 4; h++) {
              const int t = t0 + (h & 1);
              if (t < m && !dry) {
                const unsigned long long wv = ((unsigned long long)ep << 32) | __float_as_uint(v[h]);
                asm volatile("st.relaxed.gpu.global.b64 [%0], %1;" :: "l"(wp + (size_t)t * RO + 8 * (h >> 1)), "l"(wv) : "memory");
              }
            }
          } else {
            const int orow = (int)((lds32(sd + 8 + 4 * (f >> 1)) >> (16 * (f & 1))) & 0xFFFFu) * 16 + gq;
#pragma unroll
            for (int h = 0; h < 4; h++) {
              const int t = t0 + (h & 1);
              if (t < m && !dry) {
                if (PAIR) reinterpret_cast<float*>(a.out)[(size_t)t * a.n + orow + 8 * (h >> 1)] = v[h];
                else reinterpret_cast<__nv_bfloat16*>(a.out)[(size_t)t * a.n + orow + 8 * (h >> 1)] = __float2bfloat16_rn(v[h]);
              }
            }
          }
        }
      }
#ifdef F12_EPI2
      }
#endif
      if (j + 1 < nit) asm volatile("bar.sync 1, %0;" :: "n"(NTHR) : "memory");  // a later segment reuses red
      if (j + 1 == nit && tid == 0) F_ST(3);
      if (kind == K_OWN && !dry) no++;
      if (kind == K_CLU) {
        // ---- cluster k pieces (rank = k order): every rank's piece is in its xch; rank r sums values e = r mod CLS
        // over the ranks in order (DSMEM) and stores them. Release / acquire at cluster scope.
        if (!dry) asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
        if (j + 1 == nit && tid == 0) F_ST(6);
        const int CLS = a.cls;
        uint32_t rank;
        asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
        const int V = (PAIR ? NT : NF) * 128;
        for (int e = (int)rank + CLS * tid; e < V; e += CLS * NTHR) {
          const int fi = e >> 7, ln = (e >> 2) & 31, h = e & 3;
          const int f = PAIR ? 0 : fi / NT, jn = PAIR ? fi : fi - (fi / NT) * NT;
          const int t = 8 * jn + 2 * (ln & 3) + (h & 1);
          if (t >= m) continue;
          const uint32_t la = xch + ((fi << 5) + ln) * 16 + 4 * h;
          float vr[8];
#pragma unroll
          for (int r = 0; r < 8; r++) {
            if (r < CLS) {
              uint32_t ra_;
              asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra_) : "r"(la), "r"(r));
              asm volatile("ld.shared::cluster.f32 %0, [%1];" : "=f"(vr[r]) : "r"(ra_) : "memory");
            }
          }
          float vv = vr[0];
#pragma unroll
          for (int r = 1; r < 8; r++)
            if (r < CLS) vv += vr[r];
          const int orow = (int)((lds32(sd + 8 + 4 * (f >> 1)) >> (16 * (f & 1))) & 0xFFFFu) * 16 + (ln >> 2) + 8 * (h >> 1);
          if (dry) continue;
          if (PAIR) reinterpret_cast<float*>(a.out)[(size_t)t * a.n + orow] = vv;
          else reinterpret_cast<__nv_bfloat16*>(a.out)[(size_t)t * a.n + orow] = __float2bfloat16_rn(vv);
        }
        // keep this CTA's smem alive until every peer has read it
        if (!dry) asm volatile("barrier.cluster.arrive.relaxed.aligned;\nbarrier.cluster.wait.aligned;" ::: "memory");
      }
      if (!dry) s++;
    }
  }
  // ---- OWN segments: own piece + the peer piece (published long before, words loaded at item jg), fixed k order
#pragma unroll
  for (int oi = 0; oi < 2; oi++) {
    if (osg[oi] < 0) continue;
    if (!issued[oi]) issue(oi);
    const int fi = warp;
    if (fi >= NF) continue;
    const uint32_t sd = blob + 16 * osg[oi];
    const int pw = (int)lds32(sd + 4), ownpos = (pw >> 16) & 0xFF;
    const int f = PAIR ? 0 : fi / NT, jn = PAIR ? fi : fi - (fi / NT) * NT;
    const int r0 = 16 * f + gq, t0 = 8 * jn + 2 * q;
    const int orow = (int)((lds32(sd + 8 + 4 * (f >> 1)) >> (16 * (f & 1))) & 0xFFFFu) * 16 + gq;
    const unsigned long long* wp = a.ws + (size_t)(pw & 0xFFFF) * a.mb * RO + r0;
#pragma unroll
    for (int h = 0; h < 4; h++) {
      const int t = t0 + (h & 1);
      if (t >= m) continue;
      while (!(F12_MUTANT & 1) && (uint32_t)(w8[oi][h] >> 32) != ep)
        asm volatile("ld.relaxed.gpu.global.b64 %0, [%1];" : "=l"(w8[oi][h]) : "l"(wp + (size_t)t * RO + 8 * (h >> 1)) : "memory");
      const float peer = __uint_as_float((uint32_t)w8[oi][h]);
      const float vv = ownpos == 0 ? ownv[oi][h] + peer : peer + ownv[oi][h];
      if (PAIR) reinterpret_cast<float*>(a.out)[(size_t)t * a.n + orow + 8 * (h >> 1)] = vv;
      else reinterpret_cast<__nv_bfloat16*>(a.out)[(size_t)t * a.n + orow + 8 * (h >> 1)] = __float2bfloat16_rn(vv);
    }
  }
  if (tid == 0) F_ST(4);
}

// ---- host side
typedef CUresult (*TmEncodeFn)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                               const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                               CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
inline TmEncodeFn tm_encode() {
  static TmEncodeFn fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult qr;
    cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", (void**)&fn, 12000, cudaEnableDefault, &qr);
  }
  return fn;
}
// x [m][K] bf16 as [K/64 k-blocks][m tokens][64 k]; box {64, m, KCB}, 128 B swizzle
inline bool x_tmap(CUtensorMap* tm, const void* x, int m, int K, int KCB) {
  cuuint64_t dims[3] = {64, (cuuint64_t)m, (cuuint64_t)(K / 64)};
  cuuint64_t strides[2] = {(cuuint64_t)K * 2, 128};
  cuuint32_t box[3] = {64, (cuuint32_t)m, (cuuint32_t)KCB}, es[3] = {1, 1, 1};
  TmEncodeFn fn = tm_encode();
  return fn && fn(tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, const_cast<void*>(x), dims, strides, box, es,
                  CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE,
                  CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}
inline size_t smem_bytes(const Args& a) {
  const int R = 16 * a.F, NT = (a.mb + 7) / 8;
  (void)R;
  return 1024 + (size_t)a.NS * a.SLOT + (size_t)8 * a.F * NT * 512 + (a.cls ? (size_t)a.F * NT * 512 : 0) + a.bslot + 16 +
         (((size_t)a.emw * a.mb * 4 + 15) & ~15) + 16 * a.NS + 16;
}
template <int NT, int FPW, int KPW, int PAIR, int NFG, int ESC>
inline cudaError_t launch_t(const CUtensorMap& tm, const Args& a, int C, size_t smem, cudaStream_t st) {
  if (a.F != NFG * FPW || a.KCB != (8 / NFG) * KPW || a.NCW != 8 || a.RO != (PAIR ? 16 : 16 * a.F)) return cudaErrorInvalidValue;
  auto k = f12_kernel<NT, FPW, KPW, PAIR, NFG, ESC>;
  static bool init = false;
  if (!init) {
    cudaError_t e = cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, 227 * 1024);
    if (e != cudaSuccess) return e;
    init = true;
  }
  if (!a.cls) {
    k<<<C, (a.NCW + 1) * 32, smem, st>>>(tm, a);
    return cudaGetLastError();
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(C);
  cfg.blockDim = dim3((a.NCW + 1) * 32);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = st;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = a.cls;
  at[0].val.clusterDim.y = 1;
  at[0].val.clusterDim.z = 1;
  cfg.attrs = at;
  cfg.numAttrs = 1;
  return cudaLaunchKernelEx(&cfg, k, tm, a);
}
inline cudaError_t launch(const Args& a, int C, const void* x, int K, int fpw, int kpw, cudaStream_t st) {
  CUtensorMap tm;
  if (!x_tmap(&tm, x, a.m, K, a.KCB)) return cudaErrorInvalidValue;
  const size_t smem = smem_bytes(a);
  if (smem > 227 * 1024 || a.m > a.mb || a.m < 1) return cudaErrorInvalidValue;
  const int NT = (a.m + 7) / 8;
  const int nfg = a.F / fpw;
#define F12_CASE(FPW_, KPW_, PAIR_, NFG_, ESC_) \
  if (fpw == FPW_ && kpw == KPW_ && a.pair == PAIR_ && nfg == NFG_ && a.esc == ESC_) { \
    if (NT == 1) return launch_t<1, FPW_, KPW_, PAIR_, NFG_, ESC_>(tm, a, C, smem, st); \
    if (NT == 2) return launch_t<2, FPW_, KPW_, PAIR_, NFG_, ESC_>(tm, a, C, smem, st); \
    if (NT == 3) return launch_t<3, FPW_, KPW_, PAIR_, NFG_, ESC_>(tm, a, C, smem, st); \
    return launch_t<4, FPW_, KPW_, PAIR_, NFG_, ESC_>(tm, a, C, smem, st); }
#define F12_COMBOS F12_CASE(1, 2, 0, 1, 0)
#ifndef F12_COMBOS
#define F12_COMBOS F12_CASE(1, 2, 0, 1, 0) F12_CASE(1, 2, 0, 1, 1) F12_CASE(2, 1, 0, 1, 0) F12_CASE(2, 1, 0, 1, 1) \
  F12_CASE(2, 1, 0, 2, 0) F12_CASE(2, 1, 0, 2, 1) F12_CASE(2, 1, 1, 1, 1) F12_CASE(1, 1, 0, 1, 0)
#endif
  F12_COMBOS
#undef F12_CASE
#undef F12_CASE
  return cudaErrorInvalidValue;
}

}  // namespace f12

void f12_gemm(torch::Tensor x, torch::Tensor tape, torch::Tensor blob, torch::Tensor ctap, torch::Tensor out,
              torch::Tensor ws, torch::Tensor ctr, torch::Tensor st, std::vector<int64_t> cfg) {
  f12::Args a{};
  a.tape = (const uint8_t*)tape.data_ptr();
  a.blob = (const uint8_t*)blob.data_ptr();
  a.out = out.data_ptr();
  a.ws = (unsigned long long*)ws.data_ptr();
  a.ctr = (unsigned*)ctr.data_ptr();
  a.st = st.numel() ? (unsigned long long*)st.data_ptr() : nullptr;
  a.m = (int)x.size(0);
  const int C = (int)cfg[0];
  a.n = (int)cfg[1];
  const int K = (int)cfg[2];
  a.mb = (int)cfg[3]; a.F = (int)cfg[4]; a.KCB = (int)cfg[5]; a.NS = (int)cfg[6]; a.SLOT = (int)cfg[7];
  a.IB = (int)cfg[8]; a.bslot = (int)cfg[9]; a.NCW = (int)cfg[10]; a.RO = (int)cfg[11]; a.pair = (int)cfg[12];
  a.out_f32 = out.scalar_type() == torch::kFloat32;
  a.jstride = cfg[15];
  a.cls = (int)cfg[16];
  a.emw = (int)cfg[17];
  a.esc = (int)cfg[18];
  TORCH_CHECK(ctap.numel() == (int64_t)C * (int64_t)sizeof(f12::CtaP), "f12 ctap size");
  memcpy(a.cta, ctap.data_ptr(), C * sizeof(f12::CtaP));
  cudaError_t e = f12::launch(a, C, x.data_ptr(), K, (int)cfg[13], (int)cfg[14], at::cuda::getCurrentCUDAStream());
  TORCH_CHECK(e == cudaSuccess, "f12 launch: ", cudaGetErrorString(e));
}

// rr: the router y[m, 256] (fp32) = x[m, 8192] @ (hi + lo)^T for 64 < m <= 256, sm_90a (agent bf16-F, r5).
// hi / lo = the rules' BF16 split of the FP32 router, each BF12 (own row windows; escapes patched into the A fragments
// as exact scaled bf16 bits). Split-K without atomics or memsets:
//   kernel 1 (grid G x S x TT): CTA (tt, g, s) = token tile tt (128 tokens) x row group g (R = 8 F rows: F FUs per
//   k-block = R / 16 tiles x {hi, lo}) x k slice s (KBS k-blocks of 64). Everything it reads is issued at entry (x
//   boxes [kb][128 tokens][64 k] 128 B swizzle + the W FUs of each k-block, one mbarrier per k-block, ~170-225 KB):
//   no ring. Warp w: FU f = w % F, token n8 tiles [(w / F) NTW, +NTW). hi + lo of a row are summed in fixed order and
//   the fp32 partial is stored to ws[s][t][row].
//   kernel 2 (PDL dependent): out[t][r] = sum over s in order of ws[s][t][r].
#include <cstdint>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>

namespace rr {

constexpr int FUB = 1536, MAXKBS = 16;
constexpr uint32_t KB12 = 0x38003800u, DM12 = 0x87FF87FFu;
#ifndef RR_MUTANT
#define RR_MUTANT 0  // 2: skip escape patches (must fail on escape-heavy weights)
#endif

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint32_t a, uint32_t n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(a), "r"(n)); }
__device__ __forceinline__ void mbar_wait(uint32_t a, uint32_t parity) {
  asm volatile("{\n .reg .pred p;\n W_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W_%=;\n}\n"
               :: "r"(a), "r"(parity) : "memory");
}
__device__ __forceinline__ void mbar_expect(uint32_t a, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(a), "r"(bytes) : "memory");
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
__device__ __forceinline__ void tma2d_g2s(uint32_t dst, const CUtensorMap* tm, int c0, int c1, uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
               :: "r"(dst), "l"(tm), "r"(c0), "r"(c1), "r"(bar) : "memory");
}
__device__ __forceinline__ void ldsm_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void mma16816(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t lds32(uint32_t a) { uint32_t v; asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a)); return v; }
__device__ __forceinline__ float lds_f32(uint32_t a) { float v; asm volatile("ld.shared.f32 %0, [%1];" : "=f"(v) : "r"(a)); return v; }
__device__ __forceinline__ void sts_f32(uint32_t a, float v) { asm volatile("st.shared.f32 [%0], %1;" :: "r"(a), "f"(v) : "memory"); }
__device__ __forceinline__ uint32_t rotr(uint32_t x, uint32_t n) { uint32_t d; asm("shf.r.wrap.b32 %0, %1, %1, %2;" : "=r"(d) : "r"(x), "r"(n)); return d; }
__device__ __forceinline__ uint32_t lop_and_or(uint32_t a, uint32_t k) {
  uint32_t d; asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(d) : "r"(a), "n"(DM12), "r"(k)); return d;
}
__device__ __forceinline__ uint32_t xor3(uint32_t a, uint32_t b, uint32_t c) {
  uint32_t d; asm("lop3.b32 %0, %1, %2, %3, 0x96;" : "=r"(d) : "r"(a), "r"(b), "r"(c)); return d;
}
__device__ __forceinline__ void lds_decode_fu(uint32_t fu, int lane, uint32_t (&r)[4][4]) {
  uint32_t w[12];
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(w[0]), "=r"(w[1]), "=r"(w[2]), "=r"(w[3]) : "r"(fu + lane * 16));
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(w[4]), "=r"(w[5]), "=r"(w[6]), "=r"(w[7]) : "r"(fu + 512 + lane * 16));
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(w[8]), "=r"(w[9]), "=r"(w[10]), "=r"(w[11]) : "r"(fu + 1024 + lane * 16));
#pragma unroll
  for (int sp = 0; sp < 4; sp++) {
    r[sp][0] = lop_and_or(w[3 * sp], KB12);
    r[sp][1] = lop_and_or(w[3 * sp + 1], KB12);
    r[sp][2] = lop_and_or(w[3 * sp + 2], KB12);
    r[sp][3] = lop_and_or(xor3(rotr(w[3 * sp], 12), rotr(w[3 * sp + 1], 8), rotr(w[3 * sp + 2], 4)), KB12);
  }
}
// escape entry: bits 0-15 the exact scaled bf16 bits, 16-21 k in the k-block, 22-25 row in the FU
__device__ __forceinline__ void patch(uint32_t (&r)[4][4], uint32_t ent, int lane) {
  const uint32_t kk = (ent >> 16) & 63, rw = (ent >> 22) & 15, val = ent & 0xFFFFu;
  const uint32_t k16 = kk & 15;
  const uint32_t idx = ((kk >> 4) << 2) | (rw >> 3) | ((k16 >> 3) << 1);
  const uint32_t tl = ((rw & 7) << 2) | ((k16 & 7) >> 1);
  const uint32_t sh = (k16 & 1) << 4;
  const uint32_t keep = ~(0xFFFFu << sh), ins = val << sh;
  const uint32_t tgt = ((uint32_t)lane == tl) ? idx : 99u;
#pragma unroll
  for (int i = 0; i < 16; i++) {
    const uint32_t v = r[i >> 2][i & 3];
    r[i >> 2][i & 3] = (tgt == (uint32_t)i) ? ((v & keep) | ins) : v;
  }
}

#ifdef RR_STAMPS
__device__ __forceinline__ unsigned long long g_gt() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
#define RR_ST(i) a.st[(size_t)blockIdx.x * 8 + (i)] = g_gt()
#else
#define RR_ST(i) ((void)0)
#endif
struct Args {
  const uint8_t* tape;   // [G * S][KBS][F][1536]
  const uint8_t* blob;   // [G * S][bslot]: scales[F * 16] f32 | patch offsets [KBS * F + 1] u32 (word 128) | entries
  float* ws;             // [TT][G][S][128 tokens][R] fp32 partials (CTA-contiguous tiles)
  float* out;            // [m][256]
  unsigned long long* st;
  unsigned* cnt;         // [TT * G] group arrival counters (monotonic: S per call)
  unsigned* ctr;         // [C][4] per-CTA call counters (bulk-copied at entry)
  int m, S, G, F, KBS, bslot, pdl;
};
// blob words: [0, 128) scales (F <= 8: 128 rows); [128, 128 + MAXKBS * 8 + 1) patch offsets; entries after (word 200)
constexpr int WPO = 128, WPE = 200;

template <int F>
__global__ void __launch_bounds__(288, 1) rr_kernel(const __grid_constant__ CUtensorMap tmX, const __grid_constant__ Args a) {
  constexpr int R = 8 * F, NTW = 2 * F;  // R output rows (F / 2 tiles of 16); warp: 1 FU x NTW n8 token tiles
  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~uintptr_t(1023));
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int b = blockIdx.x, KBS = a.KBS, S = a.S, G = a.G, m = a.m;
  const int s = b % S, g = (b / S) % G, tt = b / (S * G);
  const uint32_t xs = smem_u32(smem);                        // [KBS][128 tokens][128 B] swizzled
  const uint32_t wsm = xs + KBS * 16384;                     // [KBS][F][1536]
  const uint32_t blob = wsm + KBS * F * FUB;
  const uint32_t epw = blob + ((a.bslot + 15) & ~15);        // call counter (16 B)
  const uint32_t bars = epw + 16;                            // full[KBS]
  const uint8_t* wsrc = a.tape + (size_t)(g * S + s) * KBS * F * FUB;
  if (warp == 8 && lane == 0) {
    RR_ST(0);
    for (int i = 0; i < KBS; i++) mbar_init(bars + 8 * i, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    for (int kb = 0; kb < KBS; kb++) {  // everything at entry, k-block by k-block (one barrier each)
      mbar_expect(bars + 8 * kb, (uint32_t)(F * FUB + 16384 + (kb == 0 ? a.bslot + 16 : 0)));
      if (kb == 0) {
        bulk_g2s(blob, a.blob + (size_t)(g * S + s) * a.bslot, (uint32_t)a.bslot, bars);
        bulk_g2s(epw, a.ctr + 4 * b, 16, bars);
      }
      bulk_g2s(wsm + kb * F * FUB, wsrc + (size_t)kb * F * FUB, F * FUB, bars + 8 * kb);
      tma2d_g2s(xs + kb * 16384, &tmX, (s * KBS + kb) * 64, tt * 128, bars + 8 * kb);
    }
    if (a.pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  }
  __syncthreads();
  if (warp == 8) return;
  const int f = warp % F, th = warp / F;
  const int gq = lane >> 2, q = lane & 3, mi = lane >> 3;
  float acc[NTW][4];
#pragma unroll
  for (int jn = 0; jn < NTW; jn++) acc[jn][0] = acc[jn][1] = acc[jn][2] = acc[jn][3] = 0.f;
  for (int kb = 0; kb < KBS; kb++) {
    mbar_wait(bars + 8 * kb, 0);
    if (tid == 0 && kb == 0) RR_ST(1);
    if (tid == 0 && kb == KBS - 1) RR_ST(2);
    uint32_t ra[4][4];
    lds_decode_fu(wsm + (uint32_t)((kb * F + f) * FUB), lane, ra);
#if !(RR_MUTANT & 2)
    for (int e = (int)lds32(blob + 4 * (WPO + kb * F + f)), e1 = (int)lds32(blob + 4 * (WPO + kb * F + f + 1)); e < e1; e++)
      patch(ra, lds32(blob + 4 * (WPE + e)), lane);
#endif
#pragma unroll
    for (int jn = 0; jn < NTW; jn++) {
      const uint32_t r = (uint32_t)(kb * 128 + (th * NTW + jn) * 8 + (lane & 7));
      const uint32_t xa = xs + r * 128;
      uint32_t bx[4][2];
      ldsm_x4(xa + ((((uint32_t)mi) ^ (r & 7u)) << 4), bx[0][0], bx[0][1], bx[1][0], bx[1][1]);
      ldsm_x4(xa + ((((uint32_t)(4 + mi)) ^ (r & 7u)) << 4), bx[2][0], bx[2][1], bx[3][0], bx[3][1]);
#pragma unroll
      for (int sp = 0; sp < 4; sp++) mma16816(acc[jn], ra[sp], bx[sp][0], bx[sp][1]);
    }
  }
  // ---- hi + lo of each row in fixed order, x 2^(e0 - 112) of each half; lo warps hand theirs over in smem (the x
  // region: every warp is past its last ldmatrix after the barrier)
  asm volatile("bar.sync 1, 256;" ::: "memory");
  // ---- hi + lo of each row in fixed order (x 2^(e0 - 112) of each half) into the CTA's partial tile P[128][R] (smem,
  // over the x region: every warp is past its last ldmatrix), then one coalesced store of the tile
  const int tl = f >> 1, h = f & 1;
  const float s0 = lds_f32(blob + 4 * (f * 16 + gq)), s1 = lds_f32(blob + 4 * (f * 16 + gq + 8));
  const uint32_t P = xs + h * (128 * R * 4);  // P_hi, P_lo [128 tokens][R] fp32, combined during the store
  const int r0 = 16 * tl + gq;
#pragma unroll
  for (int jn = 0; jn < NTW; jn++) {
    const int t0 = (th * NTW + jn) * 8 + 2 * q;
    sts_f32(P + 4 * (t0 * R + r0), acc[jn][0] * s0);
    sts_f32(P + 4 * ((t0 + 1) * R + r0), acc[jn][1] * s0);
    sts_f32(P + 4 * (t0 * R + r0 + 8), acc[jn][2] * s1);
    sts_f32(P + 4 * ((t0 + 1) * R + r0 + 8), acc[jn][3] * s1);
  }
  asm volatile("bar.sync 1, 256;" ::: "memory");
  if (tid == 0) RR_ST(5);
  float* wt = a.ws + ((size_t)(tt * G + g) * S + s) * 128 * R;
  for (int i = tid; i < 128 * R / 4; i += 256) {  // hi + lo in fixed order, one coalesced store of the tile
    float4 u, v;
    asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(u.x), "=f"(u.y), "=f"(u.z), "=f"(u.w) : "r"(xs + 16 * i));
    asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(xs + 128 * R * 4 + 16 * i));
    u.x += v.x; u.y += v.y; u.z += v.z; u.w += v.w;
    __stcg(reinterpret_cast<float4*>(wt) + i, u);
  }
  // ---- arrival: every CTA of the group (tt, g) has stored its tile -> each sums its token share in slice order
  if (tid == 0) RR_ST(6);
  __threadfence();
  asm volatile("bar.sync 1, 256;" ::: "memory");
  if (tid == 0) RR_ST(7);
  unsigned* gc = a.cnt + tt * G + g;
  const unsigned ep = lds32(epw) + 1;
  if (tid == 0) {
    a.ctr[4 * b] = ep;
    atomicAdd(gc, 1u);
    unsigned c;
    do { asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(c) : "l"(gc) : "memory"); } while (c < (unsigned)S * ep);
    RR_ST(4);
  }
  asm volatile("bar.sync 1, 256;" ::: "memory");
  const int TPS = 128 / S;  // tokens per CTA share
  const float* wg = a.ws + (size_t)(tt * G + g) * S * 128 * R;
  for (int e = tid; e < TPS * R; e += 256) {
    const int tl_ = s * TPS + e / R, r = e % R, t = tt * 128 + tl_;
    if (t >= m) continue;
    float u[32];
#pragma unroll
    for (int k = 0; k < 32; k++)
      if (k < S) u[k] = __ldcg(wg + ((size_t)k * 128 + tl_) * R + r);
    float v = u[0];
#pragma unroll
    for (int k = 1; k < 32; k++)
      if (k < S) v += u[k];
    a.out[(size_t)t * 256 + g * R + r] = v;
  }
  if (tid == 0) RR_ST(3);
}

// kernel 2: out[t][r] = sum over the S slices in order (PDL: waits for kernel 1's completion and memory)
__global__ void __launch_bounds__(256) rr_reduce(const __grid_constant__ Args a) {
  if (a.pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
  const int n = a.m * 256;
  for (int i = blockIdx.x * 256 + threadIdx.x; i < n; i += gridDim.x * 256) {
    float u[16];  // every slice's load in flight, then the sum in slice order
#pragma unroll
    for (int s = 0; s < 16; s++)
      if (s < a.S) u[s] = __ldcg(a.ws + (size_t)s * n + i);
    float v = u[0];
#pragma unroll
    for (int s = 1; s < 16; s++)
      if (s < a.S) v += u[s];
    a.out[i] = v;
  }
}

// ---- host side
typedef CUresult (*TmEncodeFn)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                               const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                               CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
inline TmEncodeFn tm_encode() {
  static TmEncodeFn fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult qr;
    cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", (void**)&fn, 12000, cudaEnableDefault, &qr);
  }
  return fn;
}
inline size_t smem_bytes(const Args& a) {
  return 1024 + (size_t)a.KBS * 16384 + (size_t)a.KBS * a.F * FUB + ((a.bslot + 15) & ~15) + 16 + 8 * MAXKBS;
}
template <int F>
inline cudaError_t launch_t(const CUtensorMap& tm, const Args& a, size_t smem, cudaStream_t st) {
  auto k = rr_kernel<F>;
  static bool init = false;
  if (!init) {
    cudaError_t e = cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, 227 * 1024);
    if (e != cudaSuccess) return e;
    init = true;
  }
  const int TT = (a.m + 127) / 128;
  k<<<a.G * a.S * TT, 288, smem, st>>>(tm, a);
  cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess) return e;
#ifndef RR_TWOKERNEL
  return cudaSuccess;
#endif
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(128);
  cfg.blockDim = dim3(256);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = st;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at;
  cfg.numAttrs = a.pdl ? 1 : 0;
  return cudaLaunchKernelEx(&cfg, rr_reduce, a);
}
inline cudaError_t launch(const Args& a, const void* x, cudaStream_t st) {
  TmEncodeFn fn = tm_encode();
  if (!fn || a.m < 1 || a.m > 256 || a.KBS > MAXKBS) return cudaErrorInvalidValue;
  CUtensorMap tm;
  cuuint64_t dims[2] = {8192, (cuuint64_t)a.m};
  cuuint64_t strides[1] = {8192 * 2};
  cuuint32_t box[2] = {64, 128}, es[2] = {1, 1};
  if (fn(&tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(x), dims, strides, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
         CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS)
    return cudaErrorInvalidValue;
  const size_t smem = smem_bytes(a);
  if (smem > 227 * 1024) return cudaErrorInvalidValue;
  if (a.F == 4) return launch_t<4>(tm, a, smem, st);
  if (a.F == 8) return launch_t<8>(tm, a, smem, st);
  return cudaErrorInvalidValue;
}

}  // namespace rr

void rr_gemm(torch::Tensor x, torch::Tensor tape, torch::Tensor blob, torch::Tensor ws, torch::Tensor cnt, torch::Tensor ctr, torch::Tensor out, std::vector<int64_t> cfg) {
  rr::Args a{};
  static torch::Tensor stv;
  a.tape = (const uint8_t*)tape.data_ptr();
  a.blob = (const uint8_t*)blob.data_ptr();
  a.ws = (float*)ws.data_ptr();
  a.out = (float*)out.data_ptr();
  a.st = cfg.size() > 6 ? (unsigned long long*)cfg[6] : nullptr;
  a.m = (int)x.size(0);
  a.S = (int)cfg[0]; a.G = (int)cfg[1]; a.F = (int)cfg[2]; a.KBS = (int)cfg[3]; a.bslot = (int)cfg[4]; a.pdl = (int)cfg[5];
  a.cnt = (unsigned*)cnt.data_ptr();
  a.ctr = (unsigned*)ctr.data_ptr();
  TORCH_CHECK(ws.numel() >= (int64_t)((a.m + 127) / 128) * a.G * a.S * 128 * 8 * a.F, "rr ws too small");
  cudaError_t e = rr::launch(a, x.data_ptr(), at::cuda::getCurrentCUDAStream());
  TORCH_CHECK(e == cudaSuccess, "rr launch: ", cudaGetErrorString(e));
}

// w12: BF12 weight-stream skinny GEMM y[m, n] = x[m, K] @ W[n, K]^T for 64 < m <= BN (BN 128), sm_90a (agent bf16-F).
// - CTA = 128 weight rows (8 BF12 FUs of 16 rows per k-block) x a contiguous k-block range, all BN tokens.
//   Two consumer warpgroups: WG g owns rows [64 g, 64 g + 64); warp w of WG g decodes FU 4 g + w of every k-block
//   straight into wgmma A fragments (the BF12 FU is stored in mma A-fragment order = the RS-wgmma A layout of a warp)
//   and the WG runs wgmma m64nBNk16 (A from registers, B = the x tile in shared memory, K-major, 128 B swizzle).
//   One item = KCB k-blocks: W (KCB x 8 FUs, one bulk copy from an interleaved tape) + x (one 3D TMA box {64, BN, KCB})
//   on separate W / x rings (W released after decode, x after the MMAs); two producer warps refill. Double-buffered A registers: item j's MMAs run while
//   item j + 1 decodes (wait_group 1), the slot of item j - 1 is released after it.
// - kinds: FINAL (whole K), CLU (2-CTA cluster = two k pieces: reduce-scatter through DSMEM, rank r writes rows of
//   WG r), CPUB / COWN (two clusters per row group: the CPUB pair publishes its pair sums (fp32, fragment layout) +
//   a flag {epoch}; the COWN pair waits for the flag, adds them in fixed order and writes).
// BF12: A = w 2^(112 - e0[row]); rows scaled back by 2^(e0 - 112) at the end; escapes patched into A (exact bits).
#include <cstdint>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>

namespace w12 {

constexpr int FUB = 1536;
constexpr uint32_t KB12 = 0x38003800u, DM12 = 0x87FF87FFu;
constexpr int MAXC = 132;
enum { K_FINAL = 0, K_CLU = 1, K_CPUB = 2, K_COWN = 3, K_GRED = 4 };  // K_GRED: pair mode, k pieces reduced through global memory
// blob words (per CTA): [0, 128) row scales (fp32 bits of 2^(e0 - 112)); [128] WPO, [129] WPE;
// [WPO, WPO + nit KCB + 1) patch offsets per (item, k-block); [WPE, ...) entries {bits | k << 16 | row << 22 | fu << 26}

#ifndef W12_MUTANT
#define W12_MUTANT 0  // gate mutants (must fail): 1 accept any flag, 2 skip escape patches, 4 skip the wait for pushed pieces
#endif
#ifndef W12_DELAY_US
#define W12_DELAY_US 0  // order probe: pushing CTAs wait this many us before their pushes (with mutant 4: must fail)
#endif
#ifndef W12_EXP
#define W12_EXP 0  // timing probes: 1 no MMAs, 2 no decode, 3 MMAs only (no waits for data), 4 no x loads
#endif

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint32_t a, uint32_t n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(a), "r"(n)); }
__device__ __forceinline__ void mbar_wait(uint32_t a, uint32_t parity) {
  asm volatile("{\n .reg .pred p;\n W_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W_%=;\n}\n"
               :: "r"(a), "r"(parity) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t a) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(a) : "memory"); }
__device__ __forceinline__ void mbar_expect(uint32_t a, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(a), "r"(bytes) : "memory");
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
__device__ __forceinline__ void tma3d_g2s(uint32_t dst, const CUtensorMap* tm, int c0, int c1, int c2, uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];"
               :: "r"(dst), "l"(tm), "r"(c0), "r"(c1), "r"(c2), "r"(bar) : "memory");
}
__device__ __forceinline__ uint32_t lds32(uint32_t a) { uint32_t v; asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a)); return v; }
__device__ __forceinline__ float lds_f32(uint32_t a) { float v; asm volatile("ld.shared.f32 %0, [%1];" : "=f"(v) : "r"(a)); return v; }
__device__ __forceinline__ uint32_t rotr(uint32_t x, uint32_t n) { uint32_t d; asm("shf.r.wrap.b32 %0, %1, %1, %2;" : "=r"(d) : "r"(x), "r"(n)); return d; }
__device__ __forceinline__ uint32_t lop_and_or(uint32_t a, uint32_t k) {
  uint32_t d; asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(d) : "r"(a), "n"(DM12), "r"(k)); return d;
}
__device__ __forceinline__ uint32_t xor3(uint32_t a, uint32_t b, uint32_t c) {
  uint32_t d; asm("lop3.b32 %0, %1, %2, %3, 0x96;" : "=r"(d) : "r"(a), "r"(b), "r"(c)); return d;
}
__device__ __forceinline__ void decode_frag(uint32_t A, uint32_t B, uint32_t C, uint32_t kreg, uint32_t (&r)[4]) {
  r[0] = lop_and_or(A, kreg);
  r[1] = lop_and_or(B, kreg);
  r[2] = lop_and_or(C, kreg);
  r[3] = lop_and_or(xor3(rotr(A, 12), rotr(B, 8), rotr(C, 4)), kreg);
}
__device__ __forceinline__ void lds_decode_fu(uint32_t fu, int lane, uint32_t kreg, uint32_t (&r)[4][4]) {
  uint32_t w[12];
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(w[0]), "=r"(w[1]), "=r"(w[2]), "=r"(w[3]) : "r"(fu + lane * 16));
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(w[4]), "=r"(w[5]), "=r"(w[6]), "=r"(w[7]) : "r"(fu + 512 + lane * 16));
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(w[8]), "=r"(w[9]), "=r"(w[10]), "=r"(w[11]) : "r"(fu + 1024 + lane * 16));
#pragma unroll
  for (int sp = 0; sp < 4; sp++) decode_frag(w[3 * sp], w[3 * sp + 1], w[3 * sp + 2], kreg, r[sp]);
}
__device__ __forceinline__ void patch(uint32_t (&r)[4][4], uint32_t ent, int lane) {
  const uint32_t kk = (ent >> 16) & 63, rr = (ent >> 22) & 15, val = ent & 0xFFFFu;
  const uint32_t k16 = kk & 15;
  const uint32_t idx = ((kk >> 4) << 2) | (rr >> 3) | ((k16 >> 3) << 1);
  const uint32_t tl = ((rr & 7) << 2) | ((k16 & 7) >> 1);
  const uint32_t sh = (k16 & 1) << 4;
  const uint32_t keep = ~(0xFFFFu << sh), ins = val << sh;
  const uint32_t tgt = ((uint32_t)lane == tl) ? idx : 99u;
#pragma unroll
  for (int i = 0; i < 16; i++) {
    const uint32_t v = r[i >> 2][i & 3];
    r[i >> 2][i & 3] = (tgt == (uint32_t)i) ? ((v & keep) | ins) : v;
  }
}
// K-major tile, 128 B swizzle, rows of 128 B, 8-row atoms 1024 B apart
__device__ __forceinline__ uint64_t xdesc(uint32_t saddr) {
  return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
__device__ __forceinline__ void wgmma_rs_n8(float (&d)[4], const uint32_t (&a)[4], uint64_t db) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %9, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "n"(1));
}
__device__ __forceinline__ void wgmma_rs_n16(float (&d)[8], const uint32_t (&a)[4], uint64_t db) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %13, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "n"(1));
}
__device__ __forceinline__ void wgmma_rs_n32(float (&d)[16], const uint32_t (&a)[4], uint64_t db) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "n"(1));
}
__device__ __forceinline__ void wgmma_rs_n64(float (&d)[32], const uint32_t (&a)[4], uint64_t db) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "n"(1));
}
__device__ __forceinline__ void wgmma_rs_n128(float (&d)[64], const uint32_t (&a)[4], uint64_t db) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %69, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, {%64, %65, %66, %67}, %68, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "n"(1));
}
__device__ __forceinline__ void wgmma_rs_n256(float (&d)[128], const uint32_t (&a)[4], uint64_t db) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %133, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111, %112, %113, %114, %115, %116, %117, %118, %119, %120, %121, %122, %123, %124, %125, %126, %127}, {%128, %129, %130, %131}, %132, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]), "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]), "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]), "+f"(d[124]), "+f"(d[125]), "+f"(d[126]), "+f"(d[127])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "n"(1));
}
template <int N> __device__ __forceinline__ void wgmma_rs(float (&d)[N / 2], const uint32_t (&a)[4], uint64_t db) {
  if constexpr (N == 8) wgmma_rs_n8(d, a, db);
  else if constexpr (N == 16) wgmma_rs_n16(d, a, db);
  else if constexpr (N == 32) wgmma_rs_n32(d, a, db);
  else if constexpr (N == 64) wgmma_rs_n64(d, a, db);
  else if constexpr (N == 128) wgmma_rs_n128(d, a, db);
  else wgmma_rs_n256(d, a, db);
}
__device__ __forceinline__ void reg_fence(uint32_t& r) { asm volatile("" : "+r"(r) :: "memory"); }
__device__ __forceinline__ void reg_fence(float& r) { asm volatile("" : "+f"(r) :: "memory"); }
__device__ __forceinline__ unsigned long long gtime() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }

struct CtaP {        // per CTA, in the kernel parameters (12 B)
  uint32_t tape16;   // offset of the CTA's item 0 in 16 B units
  uint16_t nit;      // items
  uint16_t kb0;      // first k-block
  uint16_t rg;       // row group (128 rows)
  uint8_t kind;
  uint8_t slot;      // CPUB / COWN: the row group's publication slot
};
struct Args {
  const uint8_t* tape;
  const uint8_t* blob;           // [C][bslot]
  __nv_bfloat16* out;            // [m][n]
  float* ws;                     // [nslot][2 ranks][BN / 8][128 threads][4] fp32 pair sums of CPUB clusters
  unsigned* flag;                // [nslot][2]: epoch of the last publication
  unsigned* ctr;                 // [C][4] call counters (bulk-copied with the blob)
  unsigned long long* st;        // [C][8] stamps (W12_STAMPS)
  int m, n, NSW, NSX, IB, bslot, cls;
  long long jstride;
  int gpieces;                   // K_GRED: k pieces per row group (the CTA's piece = kb0 / its k-blocks)
  CtaP cta[MAXC];
};

#ifdef W12_STAMPS
#define W_ST(i) a.st[(size_t)blockIdx.x * 8 + (i)] = gtime()
#else
#define W_ST(i) ((void)0)
#endif

// smem: [W ring NSW x IB][x ring NSX x XB][RW 64: red BN 256 B][xch BN 256 B][blob][ctr 16][barriers].
// After the loop the W ring holds the output staging (BN 128 B per WG).
// RW 64: WG g takes the item's k-blocks kbl = g mod 2 (rows 0-63 both); WG 1's sums meet WG 0's in red.
template <int BN, int KCB, int NSW, int NSX, int RW, int PAIR>
__global__ void __launch_bounds__(320, 1) w12_kernel(const __grid_constant__ CUtensorMap tmX, const __grid_constant__ Args a) {
  constexpr int NACC = BN / 2;
  constexpr int NFU = RW / 16;                    // FUs per k-block
  constexpr int KPW = RW == 128 ? KCB : KCB / 2;  // k-blocks per WG per item
  constexpr uint32_t XKB = BN * 128;              // x bytes per k-block
  constexpr uint32_t XB = KCB * XKB;              // x bytes per item
  constexpr uint32_t IB = KCB * NFU * FUB;        // W bytes per item
  static_assert(RW == 128 || (RW == 64 && KCB % 2 == 0), "RW 64 needs an even KCB");
  static_assert(!PAIR || RW == 64, "pair mode (router hi + lo) is RW 64: FUs 0, 1 = hi rows 0-31, FUs 2, 3 = lo rows 0-31");
  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~uintptr_t(1023));
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, b = blockIdx.x;
  const int nit = a.cta[b].nit, kb0 = a.cta[b].kb0;
  const uint32_t wring = smem_u32(smem);
  const uint32_t xring = wring + NSW * IB;
  const uint32_t red = xring + NSX * XB;                      // RW 64: WG 1's sums
  const uint32_t xch = red + (RW == 64 ? BN * 256 : 0);      // [cls - 1][NACC / 4][128][4] fp32: pushed pieces
  const uint32_t blob = xch + (a.cls > 2 ? a.cls - 1 : 1) * BN * 256;
  const uint32_t epw = blob + a.bslot;                       // call counter (16 B)
  const uint32_t bars = epw + 16;
  const uint32_t fullw = bars, emptyw = fullw + 8 * NSW, fullx = emptyw + 8 * NSW, emptyx = fullx + 8 * NSX;
  const uint32_t ebar = emptyx + 8 * NSX, xbar = ebar + 8;  // xbar: the peer's pushed piece landed (cluster)
  const uint8_t* wbase = a.tape + (size_t)a.cta[b].tape16 * 16;
  const bool clu = a.cls > 1;

  if (warp == 8 && lane == 0) {  // ---- prologue: barriers, blob, first fills
    W_ST(0);
    for (int i = 0; i < NSW; i++) { mbar_init(fullw + 8 * i, 1); mbar_init(emptyw + 8 * i, 8); }
    for (int i = 0; i < NSX; i++) { mbar_init(fullx + 8 * i, 1); mbar_init(emptyx + 8 * i, 8); }
    mbar_init(ebar, 1);
    mbar_init(xbar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    if (clu) {  // the peers' st.async pushes complete it (RW 64: rank 0 receives cls - 1 pieces; RW 128: one each)
      uint32_t rk;
      asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rk));
      if (RW == 128 || rk == 0) mbar_expect(xbar, (RW == 128 ? 1 : a.cls - 1) * 128 * NACC * 4);
    }
    mbar_expect(ebar, (uint32_t)a.bslot + 16);
    bulk_g2s(blob, a.blob + (size_t)b * a.bslot, (uint32_t)a.bslot, ebar);
    bulk_g2s(epw, a.ctr + 4 * b, 16, ebar);
    const int fw = nit < NSW ? nit : NSW, fx = nit < NSX ? nit : NSX;
    for (int j = 0; j < (fw > fx ? fw : fx); j++) {
      if (j < fw) {
        mbar_expect(fullw + 8 * j, IB);
        bulk_g2s(wring + j * IB, wbase + (size_t)j * a.jstride, IB, fullw + 8 * j);
      }
      if (j < fx && W12_EXP != 4) {
        mbar_expect(fullx + 8 * j, XB);
        tma3d_g2s(xring + j * XB, &tmX, 0, 0, kb0 + j * KCB, fullx + 8 * j);
      }
    }
  }
  __syncthreads();
  // cluster: every CTA's barriers are initialized before any peer pushes into them (waited at the segment end)
  if (clu) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");  // inits published by fence.mbarrier_init
  if (warp >= 8) {  // ---- producers: warp 8 refills the W ring, warp 9 the x ring
    if (lane == 0 && W12_EXP != 3) {
      if (warp == 8) {
        for (int j = 0; j + NSW < nit; j++) {
          const int sl = j % NSW;
          mbar_wait(emptyw + 8 * sl, (j / NSW) & 1);
          mbar_expect(fullw + 8 * sl, IB);
          bulk_g2s(wring + sl * IB, wbase + (size_t)(j + NSW) * a.jstride, IB, fullw + 8 * sl);
        }
      } else if (W12_EXP != 4) {
        for (int j = 0; j + NSX < nit; j++) {
          const int sl = j % NSX;
          mbar_wait(emptyx + 8 * sl, (j / NSX) & 1);
          mbar_expect(fullx + 8 * sl, XB);
          tma3d_g2s(xring + sl * XB, &tmX, 0, 0, kb0 + (j + NSX) * KCB, fullx + 8 * sl);
        }
      }
    }
    __syncwarp();
    if (clu) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    return;
  }

  const int wg = warp >> 2, w4 = warp & 3, gq = lane >> 2, q = lane & 3, tw = tid & 127;
  const int fu_me = RW == 128 ? 4 * wg + w4 : w4;  // FU index within a k-block
  float acc[NACC];
#pragma unroll
  for (int i = 0; i < NACC; i++) acc[i] = 0.f;
  mbar_wait(ebar, 0);
  const uint32_t ep = lds32(epw) + 1;
  if (tid == 0) a.ctr[4 * b] = ep;  // read by the next call (kernel boundary orders it)
  const uint32_t wpo = lds32(blob + 4 * 128), wpe = lds32(blob + 4 * 129);
  uint32_t ra0[KPW][4][4], ra1[KPW][4][4];

  auto decode_item = [&](uint32_t (&ra)[KPW][4][4], int j) {
    const int sl = j % NSW;
    if (W12_EXP != 3) mbar_wait(fullw + 8 * sl, (j / NSW) & 1);
    const uint32_t sb = wring + sl * IB;
#pragma unroll
    for (int i = 0; i < KPW; i++) {
      const int kbl = RW == 128 ? i : 2 * i + wg;
      if (W12_EXP >= 2) {
#pragma unroll
        for (int sp = 0; sp < 4; sp++) ra[i][sp][0] = ra[i][sp][1] = ra[i][sp][2] = ra[i][sp][3] = KB12;
      } else {
        lds_decode_fu(sb + (uint32_t)((kbl * NFU + fu_me) * FUB), lane, KB12, ra[i]);
      }
    }
    __syncwarp();
    if (lane == 0) mbar_arrive(emptyw + 8 * sl);  // W slot free (the FU words are in registers)
#if !(W12_MUTANT & 2)
#pragma unroll
    for (int i = 0; i < KPW; i++) {
      const int kbl = RW == 128 ? i : 2 * i + wg;
      const int e0 = (int)lds32(blob + 4 * (wpo + j * KCB + kbl)), e1 = (int)lds32(blob + 4 * (wpo + j * KCB + kbl + 1));
      for (int e = e0; e < e1; e++) {  // rare: exact scaled escape weights into the A fragments
        const uint32_t ent = lds32(blob + 4 * (wpe + e));
        if ((int)(ent >> 26) == fu_me) patch(ra[i], ent, lane);
      }
    }
#endif
  };
  auto mma_item = [&](uint32_t (&ra)[KPW][4][4], int j) {
    const int sl = j % NSX;
    if (W12_EXP != 3 && W12_EXP != 4) mbar_wait(fullx + 8 * sl, (j / NSX) & 1);
    const uint32_t sb = xring + sl * XB;
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
    for (int i = 0; i < KPW; i++) {
      const int kbl = RW == 128 ? i : 2 * i + wg;
      const uint64_t db = xdesc(sb + kbl * XKB);
#pragma unroll
      for (int sp = 0; sp < 4; sp++)
        if (W12_EXP != 1) wgmma_rs<BN>(acc, ra[i][sp], db + 2 * sp);
    }
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
  };
  auto keep = [&](uint32_t (&ra)[KPW][4][4]) {
#pragma unroll
    for (int i = 0; i < KPW; i++)
#pragma unroll
      for (int sp = 0; sp < 4; sp++)
#pragma unroll
        for (int r = 0; r < 4; r++) reg_fence(ra[i][sp][r]);
  };
  auto release_x = [&](int j) {
    if (lane == 0) mbar_arrive(emptyx + 8 * (j % NSX));
  };
  for (int j = 0; j < nit; j += 2) {
    decode_item(ra0, j);
    if (tid == 0 && j == 0) W_ST(1);
    mma_item(ra0, j);
    asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
    keep(ra1);
    if (j > 0) release_x(j - 1);
    if (j + 1 < nit) {
      decode_item(ra1, j + 1);
      mma_item(ra1, j + 1);
      asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
      keep(ra0);
      release_x(j);
    }
  }
  asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
  keep(ra0);
  keep(ra1);
#pragma unroll
  for (int i = 0; i < NACC; i++) reg_fence(acc[i]);
  if (tid == 0) W_ST(2);

  // ---- segment end
  if (RW == 64) {  // WG 1's k-blocks into WG 0 (fixed order: even k-blocks + odd k-blocks)
    if (wg == 1) {
#pragma unroll
      for (int i4 = 0; i4 < NACC / 4; i4++)
        asm volatile("st.shared.v4.f32 [%0], {%1,%2,%3,%4};" :: "r"(red + (uint32_t)((i4 * 128 + tw) * 16)), "f"(acc[4 * i4]),
                     "f"(acc[4 * i4 + 1]), "f"(acc[4 * i4 + 2]), "f"(acc[4 * i4 + 3]) : "memory");
    }
    asm volatile("bar.sync 3, 256;" ::: "memory");
    if (wg == 0) {
#pragma unroll
      for (int i4 = 0; i4 < NACC / 4; i4++) {
        float4 v;
        asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(red + (uint32_t)((i4 * 128 + tw) * 16)));
        acc[4 * i4] += v.x; acc[4 * i4 + 1] += v.y; acc[4 * i4 + 2] += v.z; acc[4 * i4 + 3] += v.w;
      }
    }
  }
  if (RW == 128) asm volatile("bar.sync 3, 256;" ::: "memory");  // both WGs past the loop (staging reuses the W ring)
  const int kind = a.cta[b].kind;
  uint32_t rank = 0;
  int fin = RW == 128 ? 1 : (wg == 0);  // this WG writes rows
  if (clu) {
    asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");  // phase of the entry arrivals: peers initialized
    // RW 128: WG 1 - rank pushes its rows to the peer (reduce-scatter); RW 64: rank 1's WG 0 pushes everything.
    // st.async completes the peer's xbar (expect_tx at its entry): no cluster barrier after the pushes.
    const bool push = RW == 128 ? (wg != (int)rank) : (wg == 0 && rank >= 1);
    if (push) {
      if (W12_DELAY_US > 0) {
        const unsigned long long d0 = gtime();
        while (gtime() - d0 < (unsigned long long)W12_DELAY_US * 1000ull) {}
      }
      const uint32_t peer = RW == 128 ? rank ^ 1u : 0u;
      const uint32_t xdst = xch + (RW == 128 ? 0u : (rank - 1) * (uint32_t)(BN * 256));
      uint32_t rbar;
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rbar) : "r"(xbar), "r"(peer));
#pragma unroll
      for (int i4 = 0; i4 < NACC / 4; i4++) {
        uint32_t ra_;
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra_) : "r"(xdst + (uint32_t)((i4 * 128 + tw) * 16)), "r"(peer));
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1,%2,%3,%4}, [%5];"
                     :: "r"(ra_), "r"(__float_as_uint(acc[4 * i4])), "r"(__float_as_uint(acc[4 * i4 + 1])),
                     "r"(__float_as_uint(acc[4 * i4 + 2])), "r"(__float_as_uint(acc[4 * i4 + 3])), "r"(rbar) : "memory");
      }
    }
    fin = RW == 128 ? (wg == (int)rank) : (wg == 0 && rank == 0);
    if (!fin) return;
    if (!(W12_MUTANT & 4)) mbar_wait(xbar, 0);  // the peers' pieces are in xch
    if (tid == 128 * wg) W_ST(3);
    const int npc = RW == 128 ? 1 : a.cls - 1;
    for (int pc = 0; pc < npc; pc++) {
#pragma unroll
      for (int i4 = 0; i4 < NACC / 4; i4++) {
        float4 v;
        asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(xch + (uint32_t)(pc * BN * 256 + (i4 * 128 + tw) * 16)));
        // fixed order: k pieces in rank order (rank 0 first)
        if (rank == 0) { acc[4 * i4] += v.x; acc[4 * i4 + 1] += v.y; acc[4 * i4 + 2] += v.z; acc[4 * i4 + 3] += v.w; }
        else { acc[4 * i4] = v.x + acc[4 * i4]; acc[4 * i4 + 1] = v.y + acc[4 * i4 + 1]; acc[4 * i4 + 2] = v.z + acc[4 * i4 + 2]; acc[4 * i4 + 3] = v.w + acc[4 * i4 + 3]; }
      }
    }
    if (kind == K_CPUB || kind == K_COWN) {
      float* wsp = a.ws + ((size_t)a.cta[b].slot * 2 + rank) * (NACC * 128);
      unsigned* fl = a.flag + a.cta[b].slot * 2 + rank;
      if (kind == K_CPUB) {
#pragma unroll
        for (int i4 = 0; i4 < NACC / 4; i4++)
          asm volatile("st.global.v4.f32 [%0], {%1,%2,%3,%4};" :: "l"(wsp + (i4 * 128 + tw) * 4), "f"(acc[4 * i4]), "f"(acc[4 * i4 + 1]),
                       "f"(acc[4 * i4 + 2]), "f"(acc[4 * i4 + 3]) : "memory");
        asm volatile("bar.sync %0, 128;" :: "r"(1 + wg) : "memory");
        if (tw == 0) {
          asm volatile("fence.acq_rel.gpu;" ::: "memory");
          asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" :: "l"(fl), "r"(ep) : "memory");
        }
        return;
      }
      if (tw == 0) {
        uint32_t f;
        do {
          asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(f) : "l"(fl) : "memory");
        } while (!(W12_MUTANT & 1) && f != ep);
      }
      asm volatile("bar.sync %0, 128;" :: "r"(1 + wg) : "memory");
      if (tid == 128 * wg) W_ST(4);
#pragma unroll
      for (int i4 = 0; i4 < NACC / 4; i4++) {
        float4 v;
        asm volatile("ld.relaxed.gpu.global.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(wsp + (i4 * 128 + tw) * 4) : "memory");
        // fixed order: the CPUB pair covers the lower k range
        acc[4 * i4] = v.x + acc[4 * i4]; acc[4 * i4 + 1] = v.y + acc[4 * i4 + 1];
        acc[4 * i4 + 2] = v.z + acc[4 * i4 + 2]; acc[4 * i4 + 3] = v.w + acc[4 * i4 + 3];
      }
    }
  }
  if (!fin) return;
  const int m = a.m;
  if (PAIR && a.cta[b].kind == K_GRED) {
    // ---- router, k pieces through global memory: WG 0 publishes its scaled fragments (hi rows: warps 0, 1; lo rows:
    // warps 2, 3) straight from registers; S per call on the group's counter; piece pc then sums its share of the
    // (hi, lo) fragment pairs over the S pieces (fixed order: hi pieces, then lo pieces) and stores fp32
    const int S = a.gpieces, grp = a.cta[b].slot, pc = kb0 / (nit * KCB);
    const int rl = 16 * w4 + gq;
    const float s0 = lds_f32(blob + 4 * rl), s1 = lds_f32(blob + 4 * (rl + 8));
    float* tile0 = a.ws + (size_t)grp * S * (128 * NACC);
    if (tw == 0) W_ST(3);
#pragma unroll
    for (int i4 = 0; i4 < NACC / 4; i4++)
      asm volatile("st.global.v4.f32 [%0], {%1,%2,%3,%4};" :: "l"(tile0 + (size_t)pc * (128 * NACC) + (i4 * 128 + tw) * 4),
                   "f"(acc[4 * i4] * s0), "f"(acc[4 * i4 + 1] * s0), "f"(acc[4 * i4 + 2] * s1), "f"(acc[4 * i4 + 3] * s1) : "memory");
    asm volatile("bar.sync 1, 128;" ::: "memory");
    if (tw == 0) {
      if (W12_DELAY_US > 0 && pc == S - 1) {
        const unsigned long long d0 = gtime();
        while (gtime() - d0 < (unsigned long long)W12_DELAY_US * 1000ull) {}
      }
      asm volatile("fence.acq_rel.gpu;" ::: "memory");
      asm volatile("red.relaxed.gpu.global.add.u32 [%0], 1;" :: "l"(a.flag + grp) : "memory");
      uint32_t f;
      do {
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(f) : "l"(a.flag + grp) : "memory");
      } while (!(W12_MUTANT & 1) && f < (uint32_t)S * ep);
      W_ST(4);
    }
    asm volatile("bar.sync 1, 128;" ::: "memory");
    const int nent = (NACC / 4) * 64, share = (nent + S - 1) / S;  // hi entries (warps 0, 1)
    float* of = reinterpret_cast<float*>(a.out) + (size_t)a.cta[b].rg * 32;
    for (int e = pc * share + tw; e < min(nent, (pc + 1) * share); e += 128) {
      const int i4 = e >> 6, j = e & 63;  // j = w4' * 32 + lane' (w4' < 2)
      const uint32_t hi = (uint32_t)(i4 * 128 + j), lo = hi + 64;
      constexpr int SMAX = 16;
      float4 vh[SMAX], vl[SMAX];
#pragma unroll
      for (int p_ = 0; p_ < SMAX; p_++)
        if (p_ < S) {
          const float* base = tile0 + (size_t)p_ * (128 * NACC);
          asm volatile("ld.relaxed.gpu.global.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(vh[p_].x), "=f"(vh[p_].y), "=f"(vh[p_].z), "=f"(vh[p_].w) : "l"(base + hi * 4) : "memory");
          asm volatile("ld.relaxed.gpu.global.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(vl[p_].x), "=f"(vl[p_].y), "=f"(vl[p_].z), "=f"(vl[p_].w) : "l"(base + lo * 4) : "memory");
        }
      float4 u = vh[0];
#pragma unroll
      for (int p_ = 1; p_ < SMAX; p_++)
        if (p_ < S) { u.x += vh[p_].x; u.y += vh[p_].y; u.z += vh[p_].z; u.w += vh[p_].w; }
#pragma unroll
      for (int p_ = 0; p_ < SMAX; p_++)
        if (p_ < S) { u.x += vl[p_].x; u.y += vl[p_].y; u.z += vl[p_].z; u.w += vl[p_].w; }
      const int ln = j & 31, r = 16 * (j >> 5) + (ln >> 2), t = 8 * i4 + 2 * (ln & 3);
      if (t < m) { of[(size_t)t * a.n + r] = u.x; of[(size_t)t * a.n + r + 8] = u.z; }
      if (t + 1 < m) { of[(size_t)(t + 1) * a.n + r] = u.y; of[(size_t)(t + 1) * a.n + r + 8] = u.w; }
    }
    if (tw == 0) W_ST(5);
    return;
  }
  if (PAIR) {  // ---- router: out[t][32 rg + r] = hi[r] s_hi[r] + lo[r] s_lo[r] (fp32; warps 2, 3 hold lo)
    const int rl = 16 * w4 + gq;
    const float s0 = lds_f32(blob + 4 * rl), s1 = lds_f32(blob + 4 * (rl + 8));
    const uint32_t cmb = xch;  // [NACC / 4][64 lanes of warps 2, 3][4] fp32 (xch is consumed)
    asm volatile("bar.sync 1, 128;" ::: "memory");  // every warp of WG 0 has read xch
    if (w4 >= 2) {
#pragma unroll
      for (int i4 = 0; i4 < NACC / 4; i4++)
        asm volatile("st.shared.v4.f32 [%0], {%1,%2,%3,%4};" :: "r"(cmb + (uint32_t)((i4 * 64 + (w4 - 2) * 32 + lane) * 16)),
                     "f"(acc[4 * i4] * s0), "f"(acc[4 * i4 + 1] * s0), "f"(acc[4 * i4 + 2] * s1), "f"(acc[4 * i4 + 3] * s1) : "memory");
    }
    asm volatile("bar.sync 1, 128;" ::: "memory");
    const uint32_t stg = wring;  // [BN tokens][32 rows] fp32
    if (w4 < 2) {
#pragma unroll
      for (int i4 = 0; i4 < NACC / 4; i4++) {
        float4 lo;
        asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(lo.x), "=f"(lo.y), "=f"(lo.z), "=f"(lo.w) : "r"(cmb + (uint32_t)((i4 * 64 + w4 * 32 + lane) * 16)));
        const float v[4] = {acc[4 * i4] * s0 + lo.x, acc[4 * i4 + 1] * s0 + lo.y, acc[4 * i4 + 2] * s1 + lo.z, acc[4 * i4 + 3] * s1 + lo.w};
#pragma unroll
        for (int h = 0; h < 4; h++) {
          const int t = 8 * i4 + 2 * q + (h & 1), r = rl + 8 * (h >> 1);
          asm volatile("st.shared.f32 [%0], %1;" :: "r"(stg + (uint32_t)(t * 128 + r * 4)), "f"(v[h]) : "memory");
        }
      }
    }
    asm volatile("bar.sync 1, 128;" ::: "memory");
    float* of = reinterpret_cast<float*>(a.out) + (size_t)a.cta[b].rg * 32;
#pragma unroll
    for (int c = tw; c < BN * 8; c += 128) {
      const int t = c >> 3, ch = c & 7;
      if (t < m) {
        uint4 v;
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(stg + (uint32_t)(t * 128 + ch * 16)));
        *reinterpret_cast<uint4*>(of + (size_t)t * a.n + ch * 4) = v;
      }
    }
    return;
  }
  // ---- output: the WG's 64 rows scaled, staged as bf16 [BN tokens][64 rows] in the drained W ring, 16 B stores
  const int rw0 = RW == 128 ? 64 * wg : 0;
  const int rl = 16 * w4 + gq;  // row within the WG's 64
  const float s0 = lds_f32(blob + 4 * (rw0 + rl)), s1 = lds_f32(blob + 4 * (rw0 + rl + 8));
  const uint32_t stg = wring + (uint32_t)wg * (BN * 128);
#pragma unroll
  for (int i = 0; i < NACC; i++) {
    const int t = 8 * (i >> 2) + 2 * q + (i & 1), r = rl + 8 * ((i >> 1) & 1);
    const __nv_bfloat16 h = __float2bfloat16_rn(acc[i] * ((i & 2) ? s1 : s0));
    asm volatile("st.shared.b16 [%0], %1;" :: "r"(stg + (uint32_t)(t * 128 + r * 2)), "h"(*reinterpret_cast<const unsigned short*>(&h)) : "memory");
  }
  asm volatile("bar.sync %0, 128;" :: "r"(1 + wg) : "memory");
  __nv_bfloat16* ob = a.out + (size_t)a.cta[b].rg * RW + rw0;
#pragma unroll
  for (int c = tw; c < BN * 8; c += 128) {
    const int t = c >> 3, ch = c & 7;
    if (t < m) {
      uint4 v;
      asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(stg + (uint32_t)(t * 128 + ch * 16)));
      *reinterpret_cast<uint4*>(ob + (size_t)t * a.n + ch * 8) = v;
    }
  }
#ifndef W12_CLK
  if (tid == 128 * wg) W_ST(5 + wg);
#endif
}

// ---- host side
typedef CUresult (*TmEncodeFn)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                               const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                               CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
inline TmEncodeFn tm_encode() {
  static TmEncodeFn fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult qr;
    cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", (void**)&fn, 12000, cudaEnableDefault, &qr);
  }
  return fn;
}
// x [m][K] bf16 as [K/64 k-blocks][m tokens][64 k]; box {64, BN, KCB} (tokens >= m zero-filled), 128 B swizzle
inline bool x_tmap(CUtensorMap* tm, const void* x, int m, int K, int BN, int KCB) {
  cuuint64_t dims[3] = {64, (cuuint64_t)m, (cuuint64_t)(K / 64)};
  cuuint64_t strides[2] = {(cuuint64_t)K * 2, 128};
  cuuint32_t box[3] = {64, (cuuint32_t)BN, (cuuint32_t)KCB}, es[3] = {1, 1, 1};
  TmEncodeFn fn = tm_encode();
  return fn && fn(tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, const_cast<void*>(x), dims, strides, box, es,
                  CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE,
                  CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}
inline size_t smem_bytes(const Args& a, int BN, int KCB, int RW) {
  return 1024 + (size_t)a.NSW * a.IB + (size_t)a.NSX * KCB * BN * 128 + ((RW == 64 ? 1 : 0) + (a.cls > 2 ? a.cls - 1 : 1)) * (size_t)BN * 256 + a.bslot + 16 +
         16 * (a.NSW + a.NSX) + 24;
}
template <int BN, int KCB, int NSW, int NSX, int RW, int PAIR>
inline cudaError_t launch_t(const CUtensorMap& tm, const Args& a, int C, size_t smem, cudaStream_t st) {
  if (a.NSW != NSW || a.NSX != NSX || a.IB != KCB * (RW / 16) * FUB) return cudaErrorInvalidValue;
  if ((size_t)NSW * a.IB < (size_t)(RW / 64) * BN * 128) return cudaErrorInvalidValue;  // output staging
  if (PAIR && (size_t)(a.cls > 2 ? a.cls - 1 : 1) * BN * 256 < (size_t)64 * BN * 2) return cudaErrorInvalidValue;
  auto k = w12_kernel<BN, KCB, NSW, NSX, RW, PAIR>;
  cudaError_t e = cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, 227 * 1024);
  if (e != cudaSuccess) return e;
#ifdef W12_PLAINLAUNCH
  if (a.cls <= 1) {
    k<<<C, 320, smem, st>>>(tm, a);
    return cudaGetLastError();
  }
#endif
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(C);
  cfg.blockDim = dim3(320);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = st;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = a.cls > 1 ? a.cls : 1;
  at[0].val.clusterDim.y = 1;
  at[0].val.clusterDim.z = 1;
  cfg.attrs = at;
  cfg.numAttrs = 1;
  return cudaLaunchKernelEx(&cfg, k, tm, a);
}
inline cudaError_t launch(const Args& a, int C, const void* x, int K, int BN, int KCB, int RW, int PAIR, cudaStream_t st) {
  CUtensorMap tm;
  if (!x_tmap(&tm, x, a.m, K, BN, KCB)) return cudaErrorInvalidValue;
  const size_t smem = smem_bytes(a, BN, KCB, RW);
  if (smem > 227 * 1024 || a.m > BN || a.m < 1) return cudaErrorInvalidValue;
#define W12_CASE(BN_, KCB_, NSW_, NSX_, RW_) \
  if (BN == BN_ && KCB == KCB_ && a.NSW == NSW_ && a.NSX == NSX_ && RW == RW_ && !PAIR) return launch_t<BN_, KCB_, NSW_, NSX_, RW_, 0>(tm, a, C, smem, st);
#define W12_PCASE(BN_, KCB_, NSW_, NSX_) \
  if (BN == BN_ && KCB == KCB_ && a.NSW == NSW_ && a.NSX == NSX_ && RW == 64 && PAIR) return launch_t<BN_, KCB_, NSW_, NSX_, 64, 1>(tm, a, C, smem, st);
#define W12_COMBOS W12_CASE(8, 4, 3, 4, 64) W12_CASE(16, 4, 3, 4, 64) W12_CASE(32, 4, 3, 4, 64) W12_PCASE(32, 4, 3, 4) W12_PCASE(128, 2, 3, 3)
#ifndef W12_COMBOS
#define W12_COMBOS W12_CASE(32, 4, 3, 4, 64) W12_PCASE(32, 4, 3, 4) W12_PCASE(128, 2, 3, 3)
#endif
  W12_COMBOS
#undef W12_CASE
#undef W12_PCASE
  return cudaErrorInvalidValue;
}

}  // namespace w12

void w12_gemm(torch::Tensor x, torch::Tensor tape, torch::Tensor blob, torch::Tensor ctap, torch::Tensor out,
              torch::Tensor ws, torch::Tensor flag, torch::Tensor ctr, torch::Tensor st, std::vector<int64_t> cfg) {
  w12::Args a{};
  a.tape = (const uint8_t*)tape.data_ptr();
  a.blob = (const uint8_t*)blob.data_ptr();
  a.out = (__nv_bfloat16*)out.data_ptr();
  a.ws = (float*)ws.data_ptr();
  a.flag = (unsigned*)flag.data_ptr();
  a.ctr = (unsigned*)ctr.data_ptr();
  a.st = st.numel() ? (unsigned long long*)st.data_ptr() : nullptr;
  a.m = (int)x.size(0);
  const int C = (int)cfg[0];
  a.n = (int)cfg[1];
  const int K = (int)cfg[2];
  a.NSW = (int)cfg[3]; a.NSX = (int)cfg[4]; a.IB = (int)cfg[5]; a.bslot = (int)cfg[6]; a.jstride = cfg[7];
  a.cls = (int)cfg[8];
  a.gpieces = cfg.size() > 13 ? (int)cfg[13] : 1;
  const int BN = (int)cfg[9], KCB = (int)cfg[10], RW = (int)cfg[11], PAIR = cfg.size() > 12 ? (int)cfg[12] : 0;
  TORCH_CHECK(ctap.numel() == (int64_t)C * (int64_t)sizeof(w12::CtaP), "w12 ctap size");
  memcpy(a.cta, ctap.data_ptr(), C * sizeof(w12::CtaP));
  cudaError_t e = w12::launch(a, C, x.data_ptr(), K, BN, KCB, RW, PAIR, at::cuda::getCurrentCUDAStream());
  TORCH_CHECK(e == cudaSuccess, "w12 launch: ", cudaGetErrorString(e));
}

void proj_w7gs(torch::Tensor x, torch::Tensor w, torch::Tensor out, int64_t n, std::vector<int64_t> cfg, torch::Tensor ws,
               torch::Tensor cnt, torch::Tensor ctr) {
  TORCH_CHECK(ws.numel() >= (int64_t)(n / cfg[0]) * ((x.size(0) + cfg[1] - 1) / cfg[1]) * cfg[2] * cfg[0] * cfg[1], "w7gs ws");
  TORCH_CHECK(cnt.numel() >= (int64_t)(n / cfg[0]) * ((x.size(0) + cfg[1] - 1) / cfg[1]), "w7gs cnt");
  TORCH_CHECK(ctr.numel() >= (int64_t)(n / cfg[0]) * ((x.size(0) + cfg[1] - 1) / cfg[1]) * cfg[2], "w7gs ctr");
  cudaError_t e = bf16wg7::w7gs_gemm((const __nv_bfloat16*)w.data_ptr(), (const __nv_bfloat16*)x.data_ptr(),
                                     (__nv_bfloat16*)out.data_ptr(), x.size(0), n, x.size(1), (int)cfg[0], (int)cfg[1],
                                     (int)cfg[2], ws.data_ptr<float>(), (unsigned*)cnt.data_ptr(), (unsigned*)ctr.data_ptr(),
                                     at::cuda::getCurrentCUDAStream());
  TORCH_CHECK(e == cudaSuccess, "bf16wg7 gs: ", cudaGetErrorString(e));
}
"""
CPP_SRC = """
void proj_w7gs(torch::Tensor x, torch::Tensor w, torch::Tensor out, int64_t n, std::vector<int64_t> cfg, torch::Tensor ws, torch::Tensor cnt, torch::Tensor ctr);
void w12_gemm(torch::Tensor x, torch::Tensor tape, torch::Tensor blob, torch::Tensor ctap, torch::Tensor out,
              torch::Tensor ws, torch::Tensor flag, torch::Tensor ctr, torch::Tensor st, std::vector<int64_t> cfg);
void rr_gemm(torch::Tensor x, torch::Tensor tape, torch::Tensor blob, torch::Tensor ws, torch::Tensor cnt, torch::Tensor ctr, torch::Tensor out, std::vector<int64_t> cfg);
void f12_gemm(torch::Tensor x, torch::Tensor tape, torch::Tensor blob, torch::Tensor ctap, torch::Tensor out,
              torch::Tensor ws, torch::Tensor ctr, torch::Tensor st, std::vector<int64_t> cfg);
void rk_gemm(torch::Tensor x, torch::Tensor w, torch::Tensor blob, torch::Tensor out, std::vector<int64_t> cfg);
void b12_gemm(torch::Tensor x, torch::Tensor w, torch::Tensor esc, torch::Tensor out, torch::Tensor part,
              torch::Tensor ctr, std::vector<int64_t> cfg);
torch::Tensor g1_repack(torch::Tensor w, int64_t n);
void g1_gemm(torch::Tensor x, torch::Tensor w, torch::Tensor out, int64_t n);
torch::Tensor wg_repack(torch::Tensor w);
void proj_w7(torch::Tensor x, torch::Tensor w, torch::Tensor out, int64_t n, std::vector<int64_t> cfg);
void wg_forced(torch::Tensor x, torch::Tensor w, torch::Tensor out, torch::Tensor ws, torch::Tensor sync, int64_t n,
               int64_t nsm, std::vector<int64_t> f);
std::vector<int64_t> wg_info(int64_t m, int64_t n, int64_t kw, int64_t nsm, int64_t ws_floats);
void proj_wg(torch::Tensor x, torch::Tensor w, torch::Tensor out, torch::Tensor ws, torch::Tensor sync, int64_t n,
             int64_t nsm);
torch::Tensor sm_repack(torch::Tensor w);
void proj_sm(torch::Tensor x, torch::Tensor w, torch::Tensor out, torch::Tensor acc, torch::Tensor cnt, int64_t n,
             int64_t nsm, int64_t force_ctas, int64_t force_S);
"""

_EXT = None


def _ext():
    global _EXT
    if _EXT is None:
        tag = hashlib.sha1((CUDA_SRC + CPP_SRC).encode()).hexdigest()[:12]
        _EXT = load_inline(name=f"bf16proj_{tag}", cpp_sources=CPP_SRC, cuda_sources=CUDA_SRC,
                           functions=["g1_repack", "g1_gemm", "wg_repack", "sm_repack", "proj_sm", "proj_wg", "proj_w7", "wg_info",
                                      "wg_forced", "b12_gemm", "rk_gemm", "f12_gemm", "rr_gemm", "w12_gemm", "proj_w7gs"],
                           extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a"])
    return _EXT


class Weights(TypedDict):
    qkv_gate: torch.Tensor  # bfloat16 [2304, 8192]
    o: torch.Tensor         # bfloat16 [8192, 1024]
    pooler: torch.Tensor    # bfloat16 [4096, 8192]
    unpooler: torch.Tensor  # bfloat16 [8192, 4096]
    router: torch.Tensor    # float32 [256, 8192]


class Config(TypedDict):
    m: int
    n: int
    k: int
    layer: str


class Inputs(TypedDict):
    x: torch.Tensor  # bfloat16 [m, k]
    config: Config


WS_FLOATS = 16 << 20  # 64 MB of FP32 split-K partials
WG_MIN_M = 64  # above this many tokens: the wgmma path
G1_MAX_M = 8   # up to this many tokens: bf16g1
W7_SMALL_M = 32  # 9..32 tokens: bf16wg7 16/32-token tiles


# b12 plan flags: two-pass E1 (S == 1, m <= 16: measured +1-2 %; m 32 and the slice lose), router atomic reduction
B12_TWOPASS = {"pooler:8", "pooler:16", "unpooler:16", "o:8", "qkv_gate:16"}
B12_REDM = {"router:32"}


# ---------------------------------------------------------------------------------------------------------------
# b12: lossless BF12 weights (12 bits per BF16 weight: per-row 16-exponent window + exact escapes) streamed by a
# TMA ring and decoded in registers into mma.sync A fragments. Encoder = bf16c_format_v1 (pinned BF12 format).
_D_MASK = 0x87FF87FF
_K_BITS = 0x38003800
_MASK_A = 0x80078007
_MASK_B = 0x00780078
_MASK_C = 0x07800780
_M32 = 0xFFFFFFFF
_E_BASE = 112
_FUB = 1536


def _rotr(x, n):
    return ((x >> n) | (x << (32 - n))) & _M32


def _rotl(x, n):
    return ((x << n) | (x >> (32 - n))) & _M32


def _frag_regs(h):
    n, k = h.shape
    t = h.view(n // 16, 2, 8, k // 64, 4, 2, 4, 2)

    def reg(rowhalf, khalf):
        x = t[:, rowhalf, :, :, :, khalf, :, :]
        x = x.permute(0, 2, 3, 1, 4, 5)
        x = x.reshape(n // 16, k // 64, 4, 32, 2)
        return x[..., 0] | (x[..., 1] << 16)

    return reg(0, 0), reg(1, 0), reg(0, 1), reg(1, 1)


def _encode_bf12(w, esc_threshold=0.005, block_rows=64):
    """BF12 encoding of w [N, K] bf16: fragment units in kmajor order, row windows e0, escape CSR (exact)."""
    n, k = w.shape
    dev = w.device
    bits = w.contiguous().view(torch.int16).to(torch.int64) & 0xFFFF
    e = (bits >> 7) & 0xFF
    rows = torch.arange(n, device=dev, dtype=torch.int64).unsqueeze(1)
    hist = torch.bincount((rows * 256 + e).flatten(), minlength=n * 256).view(n, 256)
    hist[:, 0] = 0
    hist[:, 255] = 0
    cs = torch.cat([torch.zeros(n, 1, dtype=hist.dtype, device=dev), hist.cumsum(1)], 1)
    a = torch.arange(1, 240, device=dev)
    win = cs[:, a + 16] - cs[:, a]
    e0 = (win.argmax(1) + 1).to(torch.int64)
    e0c = e0.unsqueeze(1)
    inw = (e >= e0c) & (e <= e0c + 15)
    s = bits >> 15
    m = bits & 0x7F
    code = torch.where(inw, e - e0c, torch.zeros_like(e))
    dh = torch.where(inw, (s << 15) | (code << 7) | m, torch.zeros_like(e))
    esc = ~inw
    nblk = n // block_rows
    raw_block = esc.view(nblk, block_rows * k).sum(1) > esc_threshold * block_rows * k
    raw_row = raw_block.repeat_interleave(block_rows)
    r0, r1, r2, r3 = _frag_regs(dh)
    e_fix = (_rotr(r0, 12) ^ _rotr(r1, 8) ^ _rotr(r2, 4) ^ r3) & _D_MASK
    wa = r0 | _rotl(e_fix & _MASK_A, 12)
    wb = r1 | _rotl(e_fix & _MASK_B, 8)
    wc = r2 | _rotl(e_fix & _MASK_C, 4)
    w12 = torch.stack([wa, wb, wc], dim=-1)
    w12 = w12.permute(0, 1, 3, 2, 4).reshape(n // 16, k // 64, 32, 3, 4)
    fu12 = w12.permute(0, 1, 3, 2, 4).contiguous()  # rb16, kb, j(3), lane, 4 words
    kb = k // 64
    out = fu12.permute(1, 0, 2, 3, 4).contiguous().view(kb, -1)  # [kb][rb16][1536 B as words]
    stream = out.flatten()
    stream = torch.where(stream >= 2**31, stream - 2**32, stream).to(torch.int32).view(torch.uint8)
    cnt = esc.sum(1)
    rowptr = torch.zeros(n + 1, dtype=torch.int64, device=dev)
    rowptr[1:] = cnt.cumsum(0)
    ri, ci = esc.nonzero(as_tuple=True)
    vals = bits[ri, ci]
    return dict(stream=stream, N=n, K=k, e0=e0.to(torch.int32), esc_rowptr=rowptr, esc_col=ci, esc_val=vals,
                n_raw_blocks=int(raw_block.sum()))


def _decode_check(w, enc):
    """Rebuild W from the stream with the device decode arithmetic + escapes; True if every bit matches."""
    n, k = enc["N"], enc["K"]
    kb, nb16 = k // 64, n // 16
    words = enc["stream"].view(torch.int32).to(torch.int64) & _M32
    fu = words.view(kb, nb16, 3, 32, 4).permute(1, 0, 3, 2, 4).reshape(nb16, kb, 32, 12)
    a, b, c = fu[..., 0::3], fu[..., 1::3], fu[..., 2::3]  # rb16, kb, lane, step
    r0 = (a & _D_MASK) | _K_BITS
    r1 = (b & _D_MASK) | _K_BITS
    r2 = (c & _D_MASK) | _K_BITS
    r3 = ((_rotr(a, 12) ^ _rotr(b, 8) ^ _rotr(c, 4)) & _D_MASK) | _K_BITS
    regs = torch.stack([r0, r1, r2, r3], -1).permute(0, 1, 3, 2, 4)  # rb16, kb, step, lane, R
    rr = regs.reshape(nb16, kb, 4, 8, 4, 4)  # rb16, kb, step, g, q, R
    h = torch.empty(nb16, 2, 8, kb, 4, 2, 4, 2, dtype=torch.int64, device=w.device)
    for ri, (rowhalf, khalf) in enumerate(((0, 0), (1, 0), (0, 1), (1, 1))):
        x = rr[..., ri].permute(0, 3, 1, 2, 4)  # rb16, g, kb, step, q
        h[:, rowhalf, :, :, :, khalf, :, 0] = x & 0xFFFF
        h[:, rowhalf, :, :, :, khalf, :, 1] = (x >> 16) & 0xFFFF
    h = h.view(n, k)
    e0 = enc["e0"].to(torch.int64).unsqueeze(1)
    ed = (h >> 7) & 0xFF
    out = (h & 0x807F) | ((ed - _E_BASE + e0) << 7)
    rp = enc["esc_rowptr"]
    rows = torch.repeat_interleave(torch.arange(n, device=w.device), rp[1:] - rp[:-1])
    out[rows, enc["esc_col"]] = enc["esc_val"]
    ref = w.contiguous().view(torch.int16).to(torch.int64) & 0xFFFF
    return bool(torch.equal(out, ref))


def _b12_plan(enc, n, K, mb, F, S, KCB, FPW, KPW, cache, NS=4, twopass=0, redm=0):
    """Tape [nitems][C][KCB][F][1536] + per-CTA blobs (scale, v0, escape offsets by k chunk, entries)."""
    dev = enc["stream"].device
    N = enc["N"]
    KB, R = K // 64, 16 * F
    G = n // R
    C = G * S
    kbs = KB // S
    nitems = kbs // KCB
    NFG, NKG = F // FPW, KCB // KPW
    NCW = NFG * NKG
    assert n % R == 0 and KB % S == 0 and kbs % KCB == 0 and C <= 132 and F % FPW == 0 and KCB % KPW == 0
    key = (id(enc), n, F, S, KCB)
    if key not in cache:
        st = enc["stream"].view(KB, N // 16, _FUB)
        j = torch.arange(nitems, device=dev).view(-1, 1, 1, 1)
        b = torch.arange(C, device=dev).view(1, -1, 1, 1)
        kbl = torch.arange(KCB, device=dev).view(1, 1, -1, 1)
        f = torch.arange(F, device=dev).view(1, 1, 1, -1)
        g, s = b // S, b % S
        kc = (j + b) % nitems
        kb, rb = torch.broadcast_tensors(s * kbs + kc * KCB + kbl, g * F + f)
        tape = st[kb, rb].contiguous().view(-1)
        rp = enc["esc_rowptr"]
        rows = torch.repeat_interleave(torch.arange(rp.numel() - 1, device=dev), rp[1:] - rp[:-1])
        keep = rows < n
        rows, col, val = rows[keep], enc["esc_col"][keep], enc["esc_val"][keep]
        eg, rl = rows // R, rows % R
        ekb = col // 64
        es, kbr = ekb // kbs, ekb % kbs
        ekc, ekbl = kbr // KCB, kbr % KCB
        kk = ekbl * 64 + col % 64
        eb = eg * S + es
        o = torch.argsort(((eb * nitems + ekc) * R + rl) * K + col)
        eb, ekc, rl, kk, val = eb[o], ekc[o], rl[o], kk[o], val[o]
        cnt = torch.bincount(eb * nitems + ekc, minlength=C * nitems).view(C, nitems)
        off = torch.zeros(C, nitems + 1, dtype=torch.int64, device=dev)
        off[:, 1:] = cnt.cumsum(1)
        per_cta = off[:, -1]
        emax = int(per_cta.max())
        tab = 2 * R
        hdr = tab + (nitems + 1 + 3) // 4 * 4
        eslot_w = (hdr + 2 * max(emax, 1) + 3) // 4 * 4
        words = torch.zeros(C, eslot_w, dtype=torch.int64, device=dev)
        e0c = enc["e0"][:n].to(torch.int64).view(G, R).repeat_interleave(S, dim=0)
        words[:, :R] = (e0c - 112 + 127) << 23
        words[:, R:2 * R] = e0c << 23
        words[:, tab: tab + nitems + 1] = off
        if eb.numel():
            cstart = torch.zeros(C + 1, dtype=torch.int64, device=dev)
            cstart[1:] = per_cta.cumsum(0)
            ein = torch.arange(eb.numel(), device=dev) - cstart[eb]
            words[eb, hdr + 2 * ein] = rl | (kk << 16)
            words[eb, hdr + 2 * ein + 1] = val << 16
        words = torch.where(words >= 2**31, words - 2**32, words).to(torch.int32)
        cache[key] = (tape, words.contiguous().view(-1).view(torch.uint8), eslot_w * 4)
    tape, blob, eslot = cache[key]
    IB = KCB * F * _FUB
    SLOT = IB + (KCB * mb * 128 + 1023) // 1024 * 1024
    need = 4 * (NKG * mb * (R + 4) + R * mb)
    while 1024 + NS * SLOT + eslot + (mb * (R + 2) * 4 + 15) // 16 * 16 + 16 + 16 * NS + 8 > 227 * 1024 or NS * SLOT < need:
        NS -= 1
        assert NS >= 2
    cfg = [C, S, F, KCB, nitems, kbs, IB, SLOT, NS, eslot, NCW, FPW, KPW, n // 2 if redm else n, K, 0, 0, redm, twopass]
    part = (torch.zeros(mb * (n // 2), dtype=torch.float32, device=dev) if redm  # fp32 sums, zero between calls
            else torch.empty(1, dtype=torch.int64, device=dev))
    return dict(tape=tape, blob=blob, cfg=cfg, part=part, ctr=torch.zeros(C, dtype=torch.int32, device=dev))


def scaled_escape_bits(val16, e0):
    """bf16 bits of w * 2^(112 - e0) (exact) for escape values val16 (int64, 16-bit) with row windows e0; None if any
    value is not exactly representable (then the plan is rejected and the caller keeps another path)."""
    v = val16 & 0xFFFF
    e = (v >> 7) & 0xFF
    sh = 112 - e0
    ne = e + sh
    normal = (e >= 1) & (e <= 254) & (ne >= 1) & (ne <= 254)
    out = torch.where(normal, (v & 0x807F) | (ne << 7), torch.zeros_like(v))
    zero = (v & 0x7FFF) == 0
    out = torch.where(zero, v & 0x8000, out)
    rest = ~normal & ~zero
    if bool(rest.any()):  # subnormals / range edges: through fp32, verified exact
        f = (v[rest] << 16).to(torch.int32).view(torch.float32) * torch.pow(2.0, sh[rest].to(torch.float32))
        bf = f.to(torch.bfloat16)
        back = bf.float() * torch.pow(2.0, -sh[rest].to(torch.float32))
        orig = (v[rest] << 16).to(torch.int32).view(torch.float32)
        if not bool(torch.equal(back, orig)) or bool((~torch.isfinite(f)).any()):
            return None
        out[rest] = bf.view(torch.int16).to(torch.int64) & 0xFFFF
    return out


def build_rplan(enc_hi, enc_lo, KCB=8, mb=32):
    dev = enc_hi["stream"].device
    n, K = 256, 8192
    KB = K // 64
    tapes, blobs = [], []
    per_cta = []
    for g in range(16):
        for q in range(4):
            enc = enc_hi if q < 2 else enc_lo
            kb0 = (q & 1) * 64
            st = enc["stream"].view(KB, n // 16, _FUB)[kb0:kb0 + 64, g]  # [64 kb][1536]
            tapes.append(st.reshape(-1))
    tape = torch.cat(tapes).contiguous()
    words_all = []
    emax = 0
    lists = []
    for g in range(16):
        for q in range(4):
            enc = enc_hi if q < 2 else enc_lo
            kb0 = (q & 1) * 64
            rp = enc["esc_rowptr"].to(torch.int64)
            r0, r1 = int(rp[16 * g]), int(rp[16 * g + 16])
            rows = torch.repeat_interleave(torch.arange(16 * g, 16 * g + 16, device=dev), rp[16 * g + 1:16 * g + 17] - rp[16 * g:16 * g + 16])
            cols = enc["esc_col"][r0:r1].to(torch.int64)
            vals = enc["esc_val"][r0:r1].to(torch.int64) & 0xFFFF
            kb = cols // 64
            keep = (kb >= kb0) & (kb < kb0 + 64)
            rows, cols, vals, kb = rows[keep], cols[keep], vals[keep], kb[keep] - kb0
            e0 = enc["e0"].to(torch.int64)
            sv = scaled_escape_bits(vals, e0[rows])
            if sv is None:
                return None
            # escapes in row order: e = 0..E-1; delta = w' - 2^-15 (scaled domain) as fp32
            o = torch.argsort((rows % 16) * 8192 + cols)
            rows, cols, kb, sv = rows[o], cols[o], kb[o], sv[o]
            delta = (sv << 16).to(torch.int32).view(torch.float32).double() - 2.0 ** -15
            lists.append((rows % 16, cols % 64, kb, delta, e0[16 * g:16 * g + 16]))
            emax = max(emax, int(rows.numel()))
    emw = (max(emax, 1) + 3) // 4 * 4
    bw = 64 + emw + emw
    words = torch.zeros(64, bw, dtype=torch.int64, device=dev)
    for b, (rr, kk, kb, delta, e0) in enumerate(lists):
        words[b, :16] = (e0 - 112 + 127) << 23
        E = rr.numel()
        stg = kb // KCB
        cnt = torch.bincount(stg, minlength=64 // KCB)
        off = torch.zeros(64 // KCB + 1, dtype=torch.int64, device=dev)
        off[1:] = cnt.cumsum(0)
        words[b, 16:16 + 64 // KCB + 1] = off
        rc = torch.bincount(rr, minlength=16)
        roff = torch.zeros(17, dtype=torch.int64, device=dev)
        roff[1:] = rc.cumsum(0)
        words[b, 32:49] = roff
        if E:
            df = delta.float()
            # (inexact only for |w'| << 2^-15: absolute error < 2^-39 in the scaled domain, negligible)
            words[b, 64:64 + E] = df.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
            eidx = torch.arange(E, device=dev)
            o = torch.argsort(stg * 64 + eidx)
            words[b, 64 + emw: 64 + emw + E] = eidx[o] | (kk[o] << 16) | ((kb[o] % KCB) << 24)
    words = torch.where(words >= 2**31, words - 2**32, words).to(torch.int32)
    blob = words.contiguous().view(-1).view(torch.uint8)
    bslot = bw * 4
    nst = 64 // KCB
    SLOT = (KCB * _FUB + KCB * mb * 128 + 1023) // 1024 * 1024
    NS = nst
    while NS > 2 and 1024 + NS * SLOT + bslot + 8 * mb * 16 * 4 + 128 * emw + 16 * NS + 16 > 227 * 1024:
        NS -= 1
    return dict(tape=tape, blob=blob, cfg=[KCB, NS, SLOT, bslot, emw], emax=emax)


_F12_FUB = 1536
MAXC, MAXSEG, MAXIT, MAXG = 132, 4, 96, 8
WOFF = 24
WRO = WOFF + MAXIT + 4
WSC = WRO + MAXSEG * 65 + 3
WDL = WSC + MAXSEG * 64
K_FINAL, K_PUB, K_OWN, K_CLU = 0, 1, 2, 3

def _esc_np(enc):
    """escapes of an encoding as numpy (row, col, val16)."""
    rp = enc["esc_rowptr"].cpu().numpy().astype(np.int64)
    rows = np.repeat(np.arange(rp.size - 1), np.diff(rp))
    return rows, enc["esc_col"].cpu().numpy().astype(np.int64), enc["esc_val"].cpu().numpy().astype(np.int64) & 0xFFFF


def f12_scaled_bits(v, e0):
    """bf16 bits of w * 2^(112 - e0) (exact) for escape values v (int64 16-bit) with row windows e0 (numpy); None if
    any value is not exactly representable (the caller keeps another path)."""
    v = v & 0xFFFF
    e = (v >> 7) & 0xFF
    sh = 112 - e0
    ne = e + sh
    out = np.where((e >= 1) & (e <= 254) & (ne >= 1) & (ne <= 254), (v & 0x807F) | (ne << 7), -1)
    zero = (v & 0x7FFF) == 0
    out = np.where(zero, v & 0x8000, out)
    rest = out < 0
    if rest.any():  # subnormals / range edges: through float64, verified exact
        f = np.ldexp(_bf16_to_f64(v[rest]), sh[rest])
        bf = _f64_to_bf16_bits(f)
        if bf is None or not np.array_equal(np.ldexp(_bf16_to_f64(bf), -sh[rest]), _bf16_to_f64(v[rest])):
            return None
        out[rest] = bf
    return out


def _bf16_to_f64(b):
    return (np.asarray(b, dtype=np.int64).astype(np.uint32) << 16).view(np.float32).astype(np.float64)


def _f64_to_bf16_bits(f):
    t = torch.from_numpy(np.asarray(f, dtype=np.float64)).to(torch.bfloat16)
    if not torch.isfinite(t.float()).all():
        return None
    return t.view(torch.int16).numpy().astype(np.int64) & 0xFFFF


def f12_build(encs, n, K, mb, F, KCB, ctas, pair=False, NS=4, FPW=None, KPW=1, dev="cuda", ilv=True, cls=0, esc=0):
    """encs: list of BF12 encodings; FU f of every item comes from encs[f if pair else 0]."""
    KB = K // 64
    C = len(ctas)
    assert C <= MAXC
    R = 16 * F
    RO = 16 if pair else R
    if FPW is None:
        FPW = min(F, 2)
    NFG, NKG = F // FPW, KCB // KPW
    NCW = NFG * NKG
    assert NCW == 8 and F % FPW == 0 and KCB % KPW == 0, (F, FPW, KCB, KPW)
    streams = [e["stream"].view(KB, e["N"] // 16, _F12_FUB) for e in encs]
    escs = [_esc_np(e) for e in encs]
    e0s = [e["e0"].cpu().numpy().astype(np.int64) for e in encs]
    # ---- tape: FU (src, kb, tile) in processing order
    src_l, kb_l, tile_l = [], [], []
    ctap = bytearray()
    blobs = []
    nslot = 0
    pos = 0
    for b, segs in enumerate(ctas):
        assert 1 <= len(segs) <= MAXSEG
        nit = 0
        send, kb0s = [], []
        words = np.zeros(WDL, dtype=np.int64)
        ents = []  # (item, slot, kk, val)
        jgs = []
        for si, sg in enumerate(segs):
            tiles = list(sg["tiles"])
            assert len(tiles) == F and sg["nkb"] % KCB == 0 and sg["nkb"] > 0
            kind = sg["kind"]
            ni = sg["nkb"] // KCB
            for i in range(ni):
                for kbl in range(KCB):
                    for f in range(F):
                        src_l.append(f if pair else 0)
                        kb_l.append(sg["kb0"] + i * KCB + kbl)
                        tile_l.append(tiles[f])
            # descriptor
            pw = 0
            if kind == K_PUB:
                pw = sg["pslot"]
            elif kind == K_OWN:
                g = sg["gather"]
                assert len(g) == 2, "OWN segments have exactly two pieces"
                ownpos = g.index(-1)
                pw = g[1 - ownpos] | (ownpos << 16) | (2 << 24)
                jgs.append(min(sg.get("jg", 255), 255))
            tt = tiles + [0] * (4 - F)
            words[4 * si: 4 * si + 4] = [kind, pw, tt[0] | (tt[1] << 16), tt[2] | (tt[3] << 16)]
            # row scales; escapes: the MMA uses the placeholder v0 = 2^(e0 - 127); the epilogue adds x (w - v0)
            for f in range(F):
                ei = f if pair else 0
                e0 = e0s[ei][16 * tiles[f]: 16 * tiles[f] + 16]
                words[WSC + si * 64 + 16 * f: WSC + si * 64 + 16 * f + 16] = (e0 - 112 + 127) << 23
                rows, cols, vals = escs[ei]
                sel = (rows // 16 == tiles[f]) & (cols >= sg["kb0"] * 64) & (cols < (sg["kb0"] + sg["nkb"]) * 64)
                sbits = f12_scaled_bits(vals[sel], e0s[ei][rows[sel]]) if (esc == 0 and sel.any()) else None
                if esc == 0 and sel.any() and sbits is None:
                    return None
                for i_, (r_, c_, v_) in enumerate(zip(rows[sel], cols[sel], vals[sel])):
                    kbr = c_ // 64 - sg["kb0"]
                    w = float(np.array([int(v_) << 16], dtype=np.uint32).view(np.float32)[0])
                    d = np.float32(w - 2.0 ** (int(e0s[ei][r_]) - 127))
                    # (segment, slot, k): epilogue order; capture / patch: item, k-block in item, k, f, row
                    pb = int(sbits[i_]) if esc == 0 else 0
                    ents.append((si, 16 * f + r_ % 16, c_, nit + kbr // KCB, kbr % KCB, c_ % 64, int(d.view(np.uint32)), f, r_ % 16, pb))
            nit += ni
            send.append(nit)
            kb0s.append(sg["kb0"])
        assert nit <= MAXIT and nit < 256
        ents.sort(key=lambda e: (e[0], e[1], e[2]))
        E = len(ents)
        ro = np.zeros((MAXSEG, 65), dtype=np.int64)
        for e in ents:
            ro[e[0], e[1] + 1] += 1
        ro = np.cumsum(ro.reshape(-1)).reshape(MAXSEG, 65)  # global index in the CTA's list
        for si_ in range(MAXSEG):  # make each segment's offsets absolute
            pass
        words[WRO: WRO + MAXSEG * 65] = ro.reshape(-1)
        # captures by item
        caps = sorted(((e[3], i, e[4], e[5]) for i, e in enumerate(ents)))
        off = np.zeros(nit + 1, dtype=np.int64)
        for c in caps:
            off[c[0] + 1] += 1
        off = np.cumsum(off)
        words[WOFF: WOFF + nit + 1] = off
        words[16] = WDL + E
        if esc:
            ew = np.zeros(2 * E, dtype=np.int64)
            for i, e in enumerate(ents):
                ew[i] = e[6]
            for i, c in enumerate(caps):
                ew[E + i] = c[1] | (c[2] << 16) | (c[3] << 24)
        else:  # patch lists: offsets per (item, k-block), entries {bits | k << 16 | row << 22 | f << 26} sorted
            words[WOFF: WOFF + nit + 1] = 0
            words[WRO: WRO + MAXSEG * 65] = 0
            words[16] = WDL
            pe = sorted(((e[3] * KCB + e[4], e[7], e[5], e[8], e[9]) for e in ents))
            po = np.zeros(nit * KCB + 1, dtype=np.int64)
            for e in pe:
                po[e[0] + 1] += 1
            po = np.cumsum(po)
            words[17] = WDL
            words[18] = WDL + nit * KCB + 1
            ew = np.concatenate([po, np.array([e[4] | (e[2] << 16) | (e[3] << 22) | (e[1] << 26) for e in pe], dtype=np.int64)])
            E = (ew.size + 1) // 2
        blobs.append(np.concatenate([words, ew]))
        assert len(jgs) <= 2
        jgs += [255] * (2 - len(jgs))
        ctap += struct.pack("<IHBB4B4H2B2x", pos // 16, nit, len(segs), 0, *(send + [0] * (4 - len(send))),
                            *(kb0s + [0] * (4 - len(kb0s))), *jgs)
        pos += nit * KCB * F * _F12_FUB
        for sg in segs:
            if sg["kind"] == K_PUB:
                nslot = max(nslot, sg["pslot"] + 1)
            if sg["kind"] == K_OWN:
                nslot = max(nslot, max(sg["gather"]) + 1)
    src = torch.tensor(src_l, device=dev)
    kbt = torch.tensor(kb_l, device=dev)
    tit = torch.tensor(tile_l, device=dev)
    if len(streams) == 1:
        tape = streams[0][kbt, tit]
    else:
        tape = torch.stack(streams)[src, kbt, tit]
    IB = KCB * F * _F12_FUB
    nits = [sum(sg["nkb"] // KCB for sg in segs) for segs in ctas]
    if ilv:  # item j of CTA b at (j C + b) IB: every step of all CTAs is one contiguous front
        maxit = max(nits)
        tape = tape.contiguous().view(-1, IB)
        tl = torch.zeros(maxit, C, IB, dtype=torch.uint8, device=dev)
        o = 0
        for b, ni in enumerate(nits):
            tl[:ni, b] = tape[o:o + ni]
            o += ni
        tape = tl.view(-1)
        ctap = bytearray()
        for b, segs in enumerate(ctas):
            send, kb0s, ni, jgs = [], [], 0, []
            for sg in segs:
                ni += sg["nkb"] // KCB
                send.append(ni)
                kb0s.append(sg["kb0"])
                if sg["kind"] == K_OWN:
                    jgs.append(min(sg.get("jg", 255), 255))
            jgs += [255] * (2 - len(jgs))
            ctap += struct.pack("<IHBB4B4H2B2x", b * IB // 16, ni, len(segs), 0, *(send + [0] * (4 - len(send))),
                                *(kb0s + [0] * (4 - len(kb0s))), *jgs)
        jstride = C * IB
    else:
        tape = tape.contiguous().view(-1)
        jstride = IB
    bw = max(b_.size for b_ in blobs)
    bw = (bw + 3) // 4 * 4
    blob = np.zeros((C, bw), dtype=np.int64)
    for b, b_ in enumerate(blobs):
        blob[b, :b_.size] = b_
    blob = np.where(blob >= 2 ** 31, blob - 2 ** 32, blob).astype(np.int32)
    blob_t = torch.from_numpy(blob).to(dev).contiguous().view(torch.uint8).view(-1)
    SLOT = (IB + KCB * mb * 128 + 1023) // 1024 * 1024
    bslot = bw * 4
    NTb = (mb + 7) // 8

    emw = max(max((b_.size - WDL) // 2 for b_ in blobs), 1) if esc else 1

    def smem(ns):
        return (1024 + ns * SLOT + 8 * F * NTb * 512 + (F * NTb * 512 if cls else 0) + bslot + 16 + (emw * mb * 4 + 15) // 16 * 16
                + 16 * ns + 16)
    while smem(NS) > 227 * 1024:
        NS -= 1
    assert NS >= 2
    cfg = [C, n, K, mb, F, KCB, NS, SLOT, IB, bslot, NCW, RO, int(pair), FPW, KPW, jstride, cls, emw if esc else 1, esc]
    return dict(tape=tape, blob=blob_t, ctap=torch.frombuffer(bytearray(ctap), dtype=torch.uint8).clone(), cfg=cfg,
                ws=torch.zeros(max(nslot, 1) * mb * RO, dtype=torch.int64, device=dev),
                ctr=torch.zeros(4 * C, dtype=torch.int32, device=dev), nslot=nslot, nesc=sum((b_.size - WDL) // 2 for b_ in blobs), emax=emw)


def rows_plan(T, KB, F, C):
    """C CTAs x F whole tiles (FINAL), T == C * F."""
    assert T == C * F
    return [[dict(tiles=[b * F + f for f in range(F)], kb0=0, nkb=KB, kind=K_FINAL)] for b in range(C)]


def streamk_plan(T, KB, KCB, C, margin=2):
    """F = 1 stream-K: item = KCB k-blocks of one tile; CTA b takes items [b N / C, (b + 1) N / C) in tile-major
    order (ranges >= a tile, so a tile has <= 2 pieces, held by consecutive CTAs). Ownership of every split tile is
    chosen (DP over the chain) so that each CTA has at most one PUB piece, processed first (published after |PUB|
    items), and every OWN piece's peer words are loaded at item |peer PUB| + 1 with >= `margin` items left.
    Segment order per CTA: [PUB] [OWN ...] [FINAL ...]."""
    I = KB // KCB
    N = T * I
    rng = [(b * N // C, (b + 1) * N // C) for b in range(C)]
    assert min(e - s for s, e in rng) >= I, "ranges shorter than a tile: a tile would have > 2 pieces"
    pieces = []  # per CTA: list of (tile, item0, nitems)
    for s_, e_ in rng:
        ps, x = [], s_
        while x < e_:
            t, o = divmod(x, I)
            n = min(I - o, e_ - x)
            ps.append((t, o, n))
            x += n
        pieces.append(ps)
    holders = {}
    for b, ps in enumerate(pieces):
        for (t, o, n) in ps:
            if n < I:
                holders.setdefault(t, []).append((b, o, n))
    split = sorted(holders)
    for t in split:
        assert len(holders[t]) == 2
    nit = [e - s for s, e in rng]
    # DP: owner choice per split tile (0 = head holder, 1 = tail holder)
    import itertools
    best = None

    def ok_cta(b, own_list, pub_list):
        if len(pub_list) > 1:
            return False
        for (peer_n) in own_list:
            if peer_n + 1 + margin > nit[b]:
                return False
        return True
    # chain DP with state = choice of the previous split tile
    states = {None: []}
    for t in split:
        (bh, oh, nh), (bt, ot, nt) = holders[t]
        new = {}
        for prev, path in states.items():
            for ch in (0, 1):
                cand = path + [ch]
                # check every CTA all of whose split tiles are decided
                own = {}
                pub = {}
                for tt, c in zip(split[:len(cand)], cand):
                    (h0, _, n0), (h1, _, n1) = holders[tt]
                    ob, ob_peer, pbb, pbn = (h0, n1, h1, n1) if c == 0 else (h1, n0, h0, n0)
                    own.setdefault(ob, []).append(ob_peer)
                    pub.setdefault(pbb, []).append(pbn)
                good = all(ok_cta(b, own.get(b, []), pub.get(b, [])) for b in set(own) | set(pub))
                if good and ch not in new:
                    new[ch] = cand
        states = new
        assert states, f"no feasible ownership at tile {t}"
    choice = dict(zip(split, next(iter(states.values()))))
    nslot = 0
    pslot = {}
    for t in split:
        pslot[t] = nslot
        nslot += 1
    ctas = []
    for b, ps in enumerate(pieces):
        pubs, owns, finals = [], [], []
        for (t, o, n) in ps:
            if n == I:
                finals.append(dict(tiles=[t], kb0=0, nkb=KB, kind=K_FINAL))
                continue
            (h0, o0, n0), (h1, o1, n1) = holders[t]
            owner = h0 if choice[t] == 0 else h1
            if owner == b:
                peer_n = n1 if owner == h0 else n0
                ownpos = 0 if o == 0 else 1  # k order: the head piece (o == 0) first
                g = [-1, pslot[t]] if ownpos == 0 else [pslot[t], -1]
                owns.append(dict(tiles=[t], kb0=o * KCB, nkb=n * KCB, kind=K_OWN, gather=g, jg=peer_n + 1))
            else:
                pubs.append(dict(tiles=[t], kb0=o * KCB, nkb=n * KCB, kind=K_PUB, pslot=pslot[t]))
        ctas.append(pubs + owns + finals)
    return ctas


def cluster_plan(G, KB, KCB, CLS, F=1, tiles_of=None):
    """G groups x CLS equal k pieces, one CTA per piece, the CLS CTAs of a group one cluster (rank = k order);
    reduced through distributed shared memory at the end."""
    I = KB // KCB
    assert I % CLS == 0
    P = I // CLS
    ctas = []
    for g in range(G):
        tiles = tiles_of(g) if tiles_of else [g * F + f for f in range(F)]
        for r in range(CLS):
            ctas.append([dict(tiles=tiles, kb0=r * P * KCB, nkb=P * KCB, kind=K_CLU)])
    return ctas


RR_FUB = 1536
RR_WPO, RR_WPE = 128, 200

def rr_scaled_bits(v, e0):
    """bf16 bits of w * 2^(112 - e0), exact, or None (numpy int64 arrays)."""
    v = v & 0xFFFF
    e = (v >> 7) & 0xFF
    ne = e + 112 - e0
    ok = (e >= 1) & (e <= 254) & (ne >= 1) & (ne <= 254)
    zero = (v & 0x7FFF) == 0
    if not bool((ok | zero).all()):
        return None
    return np.where(zero, v & 0x8000, (v & 0x807F) | (np.where(ok, ne, 0) << 7))


def rr_plan(enc_hi, enc_lo, mmax, pdl=0, dev="cuda", F=None, S=16):
    """F FUs per k-block (F / 2 tiles of 16 rows, hi + lo), G = 32 / F row groups, S k slices of KBS = 128 / S k-blocks.
    Default: mmax <= 128: F 4, S 16; mmax <= 256: F 8, S 16."""
    if F is None:
        F = 4 if mmax <= 128 else 8
    G = 32 // F
    KBS = 128 // S
    encs = [enc_hi, enc_lo]
    streams = [e["stream"].view(128, e["N"] // 16, RR_FUB) for e in encs]
    st = torch.stack(streams)  # [2][128 kb][16 tiles][1536]
    gi = torch.arange(G, device=dev).view(G, 1, 1, 1)
    si = torch.arange(S, device=dev).view(1, S, 1, 1)
    kb = torch.arange(KBS, device=dev).view(1, 1, KBS, 1)
    f = torch.arange(F, device=dev).view(1, 1, 1, F)
    h, tile = torch.broadcast_tensors(f % 2, gi * (F // 2) + f // 2)
    kbg = torch.broadcast_tensors(si * KBS + kb, h)[0]
    tape = st[h, kbg, tile].contiguous().view(-1)  # [G][S][KBS][F][1536]
    e0s = [e["e0"].cpu().numpy().astype(np.int64) for e in encs]
    escs = []
    for e in encs:
        rp = e["esc_rowptr"].cpu().numpy().astype(np.int64)
        rows = np.repeat(np.arange(rp.size - 1), np.diff(rp))
        escs.append((rows, e["esc_col"].cpu().numpy().astype(np.int64), e["esc_val"].cpu().numpy().astype(np.int64)))
    blobs = []
    for g in range(G):
        for s in range(S):
            words = np.zeros(RR_WPE, dtype=np.int64)
            ents = []
            for ff in range(F):
                hh, tl = ff % 2, g * (F // 2) + ff // 2
                words[ff * 16: ff * 16 + 16] = (e0s[hh][tl * 16: tl * 16 + 16] - 112 + 127) << 23
                rows, cols, vals = escs[hh]
                sel = (rows // 16 == tl) & (cols >= s * KBS * 64) & (cols < (s + 1) * KBS * 64)
                if sel.any():
                    sb = rr_scaled_bits(vals[sel], e0s[hh][rows[sel]])
                    if sb is None:
                        return None
                    for r_, c_, b_ in zip(rows[sel], cols[sel], sb):
                        ents.append((c_ // 64 - s * KBS, ff, int(b_) | ((c_ % 64) << 16) | ((r_ % 16) << 22)))
            ents.sort()
            off = np.zeros(KBS * F + 1, dtype=np.int64)
            for e in ents:
                off[e[0] * F + e[1] + 1] += 1
            words[RR_WPO: RR_WPO + KBS * F + 1] = np.cumsum(off)
            blobs.append(np.concatenate([words, np.array([e[2] for e in ents], dtype=np.int64)]))
    bw = (max(b.size for b in blobs) + 3) // 4 * 4
    blob = np.zeros((G * S, bw), dtype=np.int64)
    for i, b in enumerate(blobs):
        blob[i, :b.size] = b
    blob = np.where(blob >= 2 ** 31, blob - 2 ** 32, blob).astype(np.int32)
    bslot = bw * 4
    if 1024 + KBS * 16384 + KBS * F * RR_FUB + (bslot + 15) // 16 * 16 + 16 + 8 * 16 > 227 * 1024:
        return None
    TT = (mmax + 127) // 128
    return dict(tape=tape, blob=torch.from_numpy(blob).to(dev).contiguous().view(torch.uint8).view(-1),
                ws=torch.empty(TT * G * S * 128 * 8 * F, dtype=torch.float32, device=dev), cfg=[S, G, F, KBS, bslot, pdl],
                cnt=torch.zeros(TT * G, dtype=torch.int32, device=dev), ctr=torch.zeros(4 * TT * G * S, dtype=torch.int32, device=dev),
                emax=max(b.size for b in blobs) - RR_WPE)


W12_K_FINAL, W12_K_CLU, W12_K_CPUB, W12_K_COWN, W12_K_GRED = 0, 1, 2, 3, 4
W12_WHDR = 132
W12_MAXC = 132


def w12_build(enc, n, K, plan, BN=128, KCB=2, NSW=4, NSX=3, cls=2, RW=128, dev="cuda", enc_lo=None):
    """enc_lo (router): pair mode, RW 64 = 32 output rows x (hi FUs 0, 1; lo FUs 2, 3); row group rg = rows 32 rg.."""
    KB = K // 64
    C = len(plan)
    NFU = RW // 16
    pair = enc_lo is not None
    assert C <= W12_MAXC and n % (32 if pair else RW) == 0 and (not pair or RW == 64)
    if pair:
        return _w12_build_pair(enc, enc_lo, n, K, plan, BN, KCB, NSW, NSX, cls, dev)
    stream = enc["stream"].view(KB, n // 16, _F12_FUB)
    rows, cols, vals = _esc_np(enc)
    e0 = enc["e0"].cpu().numpy().astype(np.int64)
    kb_l, tile_l = [], []
    blobs, ctap = [], bytearray()
    nslot = 0
    for b, p in enumerate(plan):
        assert p["nkb"] % KCB == 0 and p["nkb"] > 0
        nit = p["nkb"] // KCB
        for j in range(nit):
            for kbl in range(KCB):
                for f in range(NFU):
                    kb_l.append(p["kb0"] + j * KCB + kbl)
                    tile_l.append(p["rg"] * NFU + f)
        r0 = p["rg"] * RW
        words = np.zeros(W12_WHDR, dtype=np.int64)
        words[:RW] = (e0[r0:r0 + RW] - 112 + 127) << 23
        sel = (rows >= r0) & (rows < r0 + RW) & (cols >= p["kb0"] * 64) & (cols < (p["kb0"] + p["nkb"]) * 64)
        ents = []
        if sel.any():
            sb = f12_scaled_bits(vals[sel], e0[rows[sel]])
            if sb is None:
                return None
            for r_, c_, v_ in zip(rows[sel], cols[sel], sb):
                kbr = c_ // 64 - p["kb0"]
                ents.append((kbr, int(v_) | ((c_ % 64) << 16) | (((r_ - r0) % 16) << 22) | (((r_ - r0) // 16) << 26)))
        ents.sort()
        off = np.zeros(nit * KCB + 1, dtype=np.int64)
        for e in ents:
            off[e[0] + 1] += 1
        off = np.cumsum(off)
        words[128] = W12_WHDR
        words[129] = W12_WHDR + nit * KCB + 1
        blobs.append(np.concatenate([words, off, np.array([e[1] for e in ents], dtype=np.int64)]))
        if p["kind"] in (W12_K_CPUB, W12_K_COWN):
            nslot = max(nslot, p["slot"] + 1)
        ctap += struct.pack("<IHHHBB", 0, nit, p["kb0"], p["rg"], p["kind"], p.get("slot", 0))
    IB = KCB * NFU * _F12_FUB
    tape = stream[torch.tensor(kb_l, device=dev), torch.tensor(tile_l, device=dev)].contiguous().view(-1, IB)
    nits = [p["nkb"] // KCB for p in plan]
    maxit = max(nits)
    tl = torch.zeros(maxit, C, IB, dtype=torch.uint8, device=dev)
    o = 0
    for b, ni in enumerate(nits):
        tl[:ni, b] = tape[o:o + ni]
        o += ni
    tape = tl.view(-1)
    ctap = bytearray()
    for b, p in enumerate(plan):
        ctap += struct.pack("<IHHHBB", b * IB // 16, nits[b], p["kb0"], p["rg"], p["kind"], p.get("slot", 0))
    bw = (max(b_.size for b_ in blobs) + 3) // 4 * 4
    blob = np.zeros((C, bw), dtype=np.int64)
    for b, b_ in enumerate(blobs):
        blob[b, :b_.size] = b_
    blob = np.where(blob >= 2 ** 31, blob - 2 ** 32, blob).astype(np.int32)
    XB = KCB * BN * 128
    bslot = bw * 4

    def smem():
        return 1024 + NSW * IB + NSX * XB + ((1 if RW == 64 else 0) + max(cls - 1, 1)) * BN * 256 + bslot + 16 + 16 * (NSW + NSX) + 24
    if smem() > 227 * 1024:
        return None
    cfg = [C, n, K, NSW, NSX, IB, bslot, C * IB, cls, BN, KCB, RW]
    return dict(tape=tape, blob=torch.from_numpy(blob).to(dev).contiguous().view(torch.uint8).view(-1),
                ctap=torch.frombuffer(bytearray(ctap), dtype=torch.uint8).clone(), cfg=cfg,
                ws=torch.zeros(max(nslot, 1) * 2 * 128 * (BN // 2), dtype=torch.float32, device=dev),
                flag=torch.zeros(max(nslot, 1) * 2, dtype=torch.int32, device=dev),
                ctr=torch.zeros(4 * C, dtype=torch.int32, device=dev), nesc=sum(b_.size - W12_WHDR for b_ in blobs), NSX=NSX)


def _w12_build_pair(eh, el, n, K, plan, BN, KCB, NSW, NSX, cls, dev):
    KB = K // 64
    C = len(plan)
    encs = [eh, el]
    streams = torch.stack([e["stream"].view(KB, n // 16, _F12_FUB) for e in encs])
    escs = [_esc_np(e) for e in encs]
    e0s = [e["e0"].cpu().numpy().astype(np.int64) for e in encs]
    src_l, kb_l, tile_l = [], [], []
    blobs = []
    for b, p in enumerate(plan):
        assert p["nkb"] % KCB == 0 and p["nkb"] > 0
        nit = p["nkb"] // KCB
        for j in range(nit):
            for kbl in range(KCB):
                for f in range(4):
                    src_l.append(f // 2)
                    kb_l.append(p["kb0"] + j * KCB + kbl)
                    tile_l.append(2 * p["rg"] + f % 2)
        r0 = p["rg"] * 32
        words = np.zeros(W12_WHDR, dtype=np.int64)
        for f in range(4):
            words[16 * f: 16 * f + 16] = (e0s[f // 2][r0 + 16 * (f % 2): r0 + 16 * (f % 2) + 16] - 112 + 127) << 23
        ents = []
        for h in range(2):
            rows, cols, vals = escs[h]
            sel = (rows >= r0) & (rows < r0 + 32) & (cols >= p["kb0"] * 64) & (cols < (p["kb0"] + p["nkb"]) * 64)
            if sel.any():
                sb = f12_scaled_bits(vals[sel], e0s[h][rows[sel]])
                if sb is None:
                    return None
                for r_, c_, v_ in zip(rows[sel], cols[sel], sb):
                    kbr = c_ // 64 - p["kb0"]
                    f = 2 * h + (r_ - r0) // 16
                    ents.append((kbr, int(v_) | ((c_ % 64) << 16) | (((r_ - r0) % 16) << 22) | (int(f) << 26)))
        ents.sort()
        off = np.zeros(nit * KCB + 1, dtype=np.int64)
        for e in ents:
            off[e[0] + 1] += 1
        off = np.cumsum(off)
        words[128] = W12_WHDR
        words[129] = W12_WHDR + nit * KCB + 1
        blobs.append(np.concatenate([words, off, np.array([e[1] for e in ents], dtype=np.int64)]))
    IB = KCB * 4 * _F12_FUB
    tape = streams[torch.tensor(src_l, device=dev), torch.tensor(kb_l, device=dev), torch.tensor(tile_l, device=dev)].contiguous().view(-1, IB)
    nits = [p["nkb"] // KCB for p in plan]
    tl = torch.zeros(max(nits), C, IB, dtype=torch.uint8, device=dev)
    o = 0
    for b, ni in enumerate(nits):
        tl[:ni, b] = tape[o:o + ni]
        o += ni
    tape = tl.view(-1)
    ctap = bytearray()
    for b, p in enumerate(plan):
        ctap += struct.pack("<IHHHBB", b * IB // 16, nits[b], p["kb0"], p["rg"], p["kind"], p.get("slot", 0))
    bw = (max(b_.size for b_ in blobs) + 3) // 4 * 4
    blob = np.zeros((C, bw), dtype=np.int64)
    for b, b_ in enumerate(blobs):
        blob[b, :b_.size] = b_
    blob = np.where(blob >= 2 ** 31, blob - 2 ** 32, blob).astype(np.int32)
    bslot = bw * 4
    XB = KCB * BN * 128
    if 1024 + NSW * IB + NSX * XB + (1 + max(cls - 1, 1)) * BN * 256 + bslot + 16 + 16 * (NSW + NSX) + 24 > 227 * 1024:
        return None
    gp = max([p.get("pieces", 1) for p in plan])
    G = max(p["rg"] for p in plan) + 1
    cfg = [C, n, K, NSW, NSX, IB, bslot, C * IB, cls, BN, KCB, 64, 1, gp]
    return dict(tape=tape, blob=torch.from_numpy(blob).to(dev).contiguous().view(torch.uint8).view(-1),
                ctap=torch.frombuffer(bytearray(ctap), dtype=torch.uint8).clone(), cfg=cfg,
                ws=torch.zeros(max(G * gp * BN * 64, 1), dtype=torch.float32, device=dev), flag=torch.zeros(max(G, 2), dtype=torch.int32, device=dev),
                ctr=torch.zeros(4 * C, dtype=torch.int32, device=dev), nesc=sum(b_.size - W12_WHDR for b_ in blobs), NSX=NSX)


def w12_final_plan(G, KB):
    return [dict(rg=g, kb0=0, nkb=KB, kind=W12_K_FINAL) for g in range(G)]
# (RW 64 row groups: G = n / 64)


def w12_pair_plan(G, KB, KCB, split=None):
    """G row groups x one 2-CTA cluster (k halves; split = rank 0's k-blocks)."""
    s = split if split is not None else KB // 2
    assert s % KCB == 0 and (KB - s) % KCB == 0
    out = []
    for g in range(G):
        out.append(dict(rg=g, kb0=0, nkb=s, kind=W12_K_CLU))
        out.append(dict(rg=g, kb0=s, nkb=KB - s, kind=W12_K_CLU))
    return out


def w12_clus_plan(G, KB, KCB, cls):
    """G row groups x one cls-CTA cluster of k pieces (rank = k order; items split as evenly as possible)."""
    I = KB // KCB
    out = []
    for g in range(G):
        k0 = 0
        for r in range(cls):
            ni = I // cls + (1 if r < I % cls else 0)
            out.append(dict(rg=g, kb0=k0 * KCB, nkb=ni * KCB, kind=W12_K_CLU))
            k0 += ni
    return out


def w12_gred_plan(G, KB, KCB, S):
    """router pair mode: G row groups (32 rows) x S equal k pieces, no clusters; global reduce-scatter."""
    I = KB // KCB
    assert I % S == 0
    P = I // S
    return [dict(rg=g, kb0=r * P * KCB, nkb=P * KCB, kind=W12_K_GRED, slot=g, pieces=S) for g in range(G) for r in range(S)]


def _bucket(m):
    return 8 if m <= 8 else (16 if m <= 16 else (32 if m <= 32 else None))


B12_USE = {"pooler:8": [2, 1, 8, 2, 1], "pooler:16": [2, 1, 8, 2, 1], "pooler:32": [2, 1, 4, 2, 1], "unpooler:16": [4, 1, 4, 2, 1], "unpooler:32": [4, 1, 4, 2, 1], "qkv_gate:16": [2, 1, 8, 2, 1], "unpooler_slice:8": [1, 1, 16, 1, 2], "o:8": [4, 1, 4, 2, 1], "router:32": [2, 8, 8, 2, 1]}
B12_MINM = {"unpooler_slice:8": 4, "o:8": 4, "router:32": 17}  # below this many tokens the BF16 path is faster


# Precompiled-library calls (cuBLAS through PyTorch), measured (agent bf16-F, work/bf16-F/LOG.md): only these token ranges.
# The own kernels below had cliffs there (33..64: 43-48 us vs 13-21; 129: 2-2.8x) or lose clearly (qkv / o from 33 up).
CUBLAS_RANGES = {"qkv_gate": ((33, 1 << 30),), "o": ((33, 1 << 30),), "pooler": ((33, 96), (129, 1 << 30)),
                 "unpooler": ((33, 104), (129, 1 << 30))}
RR_MINM = 97  # router 97..128 tokens: rr (measured: 9.8-10.0 us vs 10.1-10.8 for the wgmma path; slower below)
ROUTER_CUBLAS_MIN = 257  # above 256 tokens the router's wgmma path runs two 256-token chunks: SGLang's hi / lo cuBLAS mm


def _cublas(layer, m):
    return any(lo_ <= m <= hi_ for lo_, hi_ in CUBLAS_RANGES.get(layer, ()))


def prepare(weights):
    ext = _ext()
    dev = weights["o"].device
    nsm = torch.cuda.get_device_properties(dev).multi_processor_count
    state = {"nsm": nsm, "ws": torch.empty(WS_FLOATS, dtype=torch.float32, device=dev),
             "sync": torch.zeros(2 * nsm, dtype=torch.int32, device=dev),
             "acc": torch.zeros(64 * 8192, dtype=torch.float32, device=dev),   # small-m workspace, left zeroed
             "cnt": torch.zeros(8192 // 64, dtype=torch.int32, device=dev)}
    for name, w in weights.items():
        w = w.contiguous()
        if w.dtype == torch.float32:  # router: BF16 hi | lo pair along k (k doubled), FP32 accumulation
            hi = w.to(torch.bfloat16)
            w = torch.cat([hi, (w - hi.float()).to(torch.bfloat16)], dim=1).contiguous()
        state[name + "_sm"] = ext.sm_repack(w)
        state[name + "_wg"] = ext.wg_repack(w)
    for name, w in weights.items():  # bf16g1 layouts: (layer, n); the unpooler's 1/8 slice up to 8 tokens
        for n in [w.shape[0]] + ([1024] if name == "unpooler" else []):
            state[("g1", name, n)] = ext.g1_repack(w.contiguous(), n)
    encs, cache = {}, {}
    for key, (F, S, KCB, FPW, KPW) in B12_USE.items():
        layer, mb = key.split(":")
        base_l = "unpooler" if layer == "unpooler_slice" else layer
        w = weights[base_l]
        if layer == "router":  # [hi tile; lo tile] pairs of 16 router rows: 512 BF16 rows (the rules' hi + lo split)
            r32 = w.float()
            hi = r32.to(torch.bfloat16)
            lo = (r32 - hi.float()).to(torch.bfloat16)
            w = torch.stack([hi.view(-1, 16, w.shape[1]), lo.view(-1, 16, w.shape[1])], 1).reshape(-1, w.shape[1]).contiguous()
        if base_l not in encs:
            enc = _encode_bf12(w.contiguous())
            encs[base_l] = enc if enc["n_raw_blocks"] == 0 and _decode_check(w, enc) else None
        if encs[base_l] is None:  # not BF12-friendly weights: keep the BF16 path for this layer
            continue
        n = 1024 if layer == "unpooler_slice" else w.shape[0]
        state[("b12", layer, int(mb))] = _b12_plan(encs[base_l], n, w.shape[1], int(mb), F, S, KCB, FPW, KPW, cache,
                                                   twopass=int(key in B12_TWOPASS), redm=int(key in B12_REDM))
    r32 = weights["router"].float().contiguous()  # router m <= 8: rk (BF12 hi | lo, cluster-4 DSMEM reduce)
    rhi = r32.to(torch.bfloat16).contiguous()
    rlo = (r32 - rhi.float()).to(torch.bfloat16).contiguous()
    eh, el = _encode_bf12(rhi), _encode_bf12(rlo)
    if not (eh["n_raw_blocks"] or el["n_raw_blocks"]) and _decode_check(rhi, eh) and _decode_check(rlo, el):
        rp = build_rplan(eh, el, KCB=16, mb=8)
        if rp is not None:
            c_ = rp["cfg"]  # KCB, NS, SLOT, bslot, emw: rk::smem_bytes at m <= 8 must fit 227 KB
            if 1024 + c_[1] * c_[2] + c_[3] + 8 * 8 * 16 * 4 + 128 * c_[4] + 16 * c_[1] + 16 <= 227 * 1024:
                state["rk"] = rp
    # f12 (agent bf16-F): lean BF12 streaming kernel plans (segments FINAL / PUB / OWN / cluster k pieces)
    f12 = {}
    f12[('qkv_gate', 16)] = ('sk16', 3, 0)
    for (layer, mb), (plan, ns, esc) in f12.items():
        base_l = "unpooler" if layer == "slice" else layer
        n_ = 1024 if layer == "slice" else weights[base_l].shape[0]
        K_ = weights[base_l].shape[1]
        if base_l == "router":
            r32 = weights["router"].float().contiguous()
            rhi = r32.to(torch.bfloat16).contiguous()
            rlo = (r32 - rhi.float()).to(torch.bfloat16).contiguous()
            es = [_encode_bf12(rhi), _encode_bf12(rlo)]
            if any(e["n_raw_blocks"] for e in es) or not (_decode_check(rhi, es[0]) and _decode_check(rlo, es[1])):
                continue
        else:
            w_ = weights[base_l].contiguous()
            if ("f12enc", base_l) not in state:
                e = _encode_bf12(w_)
                state[("f12enc", base_l)] = e if e["n_raw_blocks"] == 0 and _decode_check(w_, e) else None
            if state[("f12enc", base_l)] is None:
                continue
            es = [state[("f12enc", base_l)]]
        T_, KB_ = n_ // 16, K_ // 64
        mm = re.fullmatch(r"sk(\d+)", plan)
        if mm:
            KCB_ = int(mm.group(1))
            p = f12_build(es, n_, K_, mb, 1, KCB_, streamk_plan(T_, KB_, KCB_, 128), NS=ns, KPW=KCB_ // 8, esc=esc, dev=dev)
        else:
            mm = re.fullmatch(r"rows(\d+)k(\d+)", plan)
            if mm:
                F_, KCB_ = int(mm.group(1)), int(mm.group(2))
                FPW_ = min(F_, 2)
                p = f12_build(es, n_, K_, mb, F_, KCB_, rows_plan(T_, KB_, F_, T_ // F_), NS=ns, FPW=FPW_, KPW=KCB_ * (F_ // FPW_) // 8, esc=esc, dev=dev)
            else:
                mm = re.fullmatch(r"cl(\d+)k(\d+)", plan)
                CLS_, KCB_ = int(mm.group(1)), int(mm.group(2))
                if base_l == "router":
                    p = f12_build(es, n_, K_, mb, 2, KCB_, cluster_plan(16, KB_, KCB_, CLS_, F=2, tiles_of=lambda g: [g, g]), pair=True, NS=ns, FPW=2, KPW=1, cls=CLS_, esc=esc, dev=dev)
                else:
                    p = f12_build(es, n_, K_, mb, 1, KCB_, cluster_plan(T_, KB_, KCB_, CLS_), NS=ns, FPW=1, KPW=KCB_ // 8, cls=CLS_, esc=esc, dev=dev)
        if p is not None:
            state[("f12", layer, mb)] = p
    state.pop(("f12enc", "qkv_gate"), None)
    state.pop(("f12enc", "pooler"), None)
    state.pop(("f12enc", "unpooler"), None)
    state.pop(("f12enc", "o"), None)
    state["f12_buckets"] = sorted(f12)
    # rr (agent bf16-F): router 97 <= m <= 128, split-K over (32-row group, 512-k slice), fixed-order in-kernel reduce
    r32_ = weights["router"].float().contiguous()
    rh_ = r32_.to(torch.bfloat16).contiguous()
    rl_ = (r32_ - rh_.float()).to(torch.bfloat16).contiguous()
    eh_, el_ = _encode_bf12(rh_), _encode_bf12(rl_)
    if not (eh_["n_raw_blocks"] or el_["n_raw_blocks"]) and _decode_check(rh_, eh_) and _decode_check(rl_, el_):
        p_ = rr_plan(eh_, el_, 128, dev=dev)
        if p_ is not None:
            state["rr"] = p_
    state["f12_nost"] = torch.empty(0, dtype=torch.int64, device=dev)
    for name_ in CUBLAS_RANGES:
        state["lin_" + name_] = weights[name_].contiguous()
    r32_ = weights["router"].float()
    rh_ = r32_.to(torch.bfloat16)
    state["router_hi_t"] = rh_.t().contiguous()
    state["router_lo_t"] = (r32_ - rh_.float()).to(torch.bfloat16).t().contiguous()
    # w12 (agent bf16-F): BF12 stream into RS-wgmma for the decode shapes (64-row CTAs, k pieces in one cluster)
    w12u = {'qkv_gate': ('clu3', 1), 'o': ('final', 1), 'pooler': ('pair', 5), 'unpooler': ('final', 9)}
    state["w12_minm"] = {}
    for layer, (plan, minm) in w12u.items():
        w_ = weights[layer].contiguous()
        e = _encode_bf12(w_)
        if e["n_raw_blocks"] or not _decode_check(w_, e):
            continue
        n_, K_ = w_.shape
        G_, KB_ = n_ // 64, K_ // 64
        if plan == "final":
            pl, cls = w12_final_plan(G_, KB_), 1
        elif plan == "pair":
            pl, cls = w12_pair_plan(G_, KB_, 4), 2
        else:
            cls = int(plan[3:])
            pl = w12_clus_plan(G_, KB_, 4, cls)
        cfgs = {}
        p = None
        for bn in (8, 16, 32):
            p = w12_build(e, n_, K_, pl, BN=bn, KCB=4, NSW=3, NSX=4, cls=cls, RW=64, dev=dev) if p is None else p
            if p is None:
                break
            c_ = list(p["cfg"])
            c_[9] = bn
            if 1024 + 3 * c_[5] + 4 * 4 * bn * 128 + (1 + max(cls - 1, 1)) * bn * 256 + c_[6] + 16 + 16 * 7 + 24 > 227 * 1024:
                p = None
                break
            cfgs[bn] = c_
        if p is not None:
            p["cfgs"] = cfgs
            p["n"] = n_
            state[("w12", layer)] = p
            state["w12_minm"][layer] = minm
    w12r = [[25, 32, 32, 4, 3, 4], [97, 128, 128, 2, 3, 3]]
    state["w12r"] = []
    r32_ = weights["router"].float().contiguous()
    rhi_ = r32_.to(torch.bfloat16).contiguous()
    rlo_ = (r32_ - rhi_.float()).to(torch.bfloat16).contiguous()
    eh_, el_ = _encode_bf12(rhi_), _encode_bf12(rlo_)
    if not (eh_["n_raw_blocks"] or el_["n_raw_blocks"]) and _decode_check(rhi_, eh_) and _decode_check(rlo_, el_):
        for (mn_, mx_, bn_, kcb_, nsw_, nsx_) in w12r:
            pr_ = w12_build(eh_, 256, 8192, w12_gred_plan(8, 128, kcb_, 16), BN=bn_, KCB=kcb_, NSW=nsw_, NSX=nsx_, cls=1,
                            RW=64, dev=dev, enc_lo=el_)
            if pr_ is not None:
                state["w12r"].append((mn_, mx_, pr_))
    # w7gs (agent bf16-F): MC 1 token pairs x k slices on grid y, global split epilogue
    state["w7gs"] = [('pooler', 112, 128, [128, 64, 2]), ('pooler', 224, 256, [128, 128, 2]), ('qkv_gate', 112, 128, [128, 64, 3])]
    for (layer_, mn_, mx_, cfg_) in state["w7gs"]:
        n_ = weights[layer_].shape[0]
        tt_ = (mx_ + cfg_[1] - 1) // cfg_[1]
        nt_ = n_ // cfg_[0] * tt_
        key_ = ("w7gs", layer_, mx_)
        state[key_] = dict(ws=torch.empty(nt_ * cfg_[2] * cfg_[0] * cfg_[1], dtype=torch.float32, device=dev),
                           cnt=torch.zeros(nt_, dtype=torch.int32, device=dev),
                           ctr=torch.zeros(nt_ * cfg_[2], dtype=torch.int32, device=dev))
    torch.cuda.synchronize()
    return state


def kernel_fn(data, state):
    x, cfg = data["x"].contiguous(), data["config"]
    n, layer = cfg["n"], cfg["layer"]
    for (layer_, mn_, mx_, cfg_) in state["w7gs"]:  # before the cuBLAS ranges: these m use proj_w7gs
        if layer_ == layer and mn_ <= x.shape[0] <= mx_:
            g_ = state[("w7gs", layer_, mx_)]
            out_ = torch.empty((x.shape[0], n), dtype=torch.bfloat16, device=x.device)
            _ext().proj_w7gs(x, state[layer + "_wg"], out_, n, cfg_, g_["ws"], g_["cnt"], g_["ctr"])
            return out_
    if _cublas(layer, x.shape[0]):  # cuBLAS (F.linear) where it clearly wins; see CUBLAS_RANGES
        return torch.nn.functional.linear(x, state["lin_" + layer][:n])
    if layer == "router" and x.shape[0] >= ROUTER_CUBLAS_MIN:  # cuBLAS, as SGLang: hi / lo GEMMs, FP32 accumulation
        acc = torch.mm(x, state["router_hi_t"], out_dtype=torch.float32)
        acc += torch.mm(x, state["router_lo_t"], out_dtype=torch.float32)
        return acc
    out = torch.empty((x.shape[0], n), dtype=torch.float32 if layer == "router" else torch.bfloat16, device=x.device)
    m_ = x.shape[0]
    if layer == "router":
        for (mn_, mx_, pr_) in state.get("w12r", []):
            if mn_ <= m_ <= mx_:
                _ext().w12_gemm(x, pr_["tape"], pr_["blob"], pr_["ctap"], out, pr_["ws"], pr_["flag"], pr_["ctr"], state["f12_nost"], pr_["cfg"])
                return out
    pw = state.get(("w12", layer))
    if pw is not None and n == pw["n"] and state["w12_minm"][layer] <= m_ <= 32:
        _ext().w12_gemm(x, pw["tape"], pw["blob"], pw["ctap"], out, pw["ws"], pw["flag"], pw["ctr"], state["f12_nost"],
                        pw["cfgs"][8 if m_ <= 8 else (16 if m_ <= 16 else 32)])
        return out
    if layer == "router" and RR_MINM <= x.shape[0] <= 128 and "rr" in state:
        p = state["rr"]
        _ext().rr_gemm(x, p["tape"], p["blob"], p["ws"], p["cnt"], p["ctr"], out, p["cfg"])
        return out
    m_ = x.shape[0]
    lf = "slice" if layer == "unpooler" and n == 1024 else layer
    for (fl, fmb) in state["f12_buckets"]:
        if fl == lf and m_ <= fmb:
            p = state.get(("f12", fl, fmb))
            if p is not None:
                _ext().f12_gemm(x, p["tape"], p["blob"], p["ctap"], out, p["ws"], p["ctr"], state["f12_nost"], p["cfg"])
                return out
            break
    if layer == "router" and x.shape[0] <= 8 and "rk" in state:
        p = state["rk"]
        _ext().rk_gemm(x, p["tape"], p["blob"], out, p["cfg"])
        return out
    mb = _bucket(x.shape[0])
    lb = "unpooler_slice" if layer == "unpooler" and n == 1024 else layer
    p = state.get(("b12", lb, mb)) if mb and x.shape[0] >= B12_MINM.get(f"{lb}:{mb}", 1) else None
    if p is not None:
        _ext().b12_gemm(x, p["tape"], p["blob"], out, p["part"], p["ctr"], p["cfg"])
        return out
    if x.shape[0] <= G1_MAX_M:
        _ext().g1_gemm(x, state[("g1", layer, n)], out, n)
    elif x.shape[0] <= W7_SMALL_M and layer != "router":  # decode 9-32: 64-row x 16/32-token tiles (w7_plan)
        _ext().proj_w7(x, state[layer + "_wg"], out, n, [])
    elif x.shape[0] > WG_MIN_M and (layer in ("o", "unpooler") or (layer == "pooler" and x.shape[0] > 128)):
        _ext().proj_w7(x, state[layer + "_wg"], out, n, [])
    elif WG_MIN_M < x.shape[0] <= 128 and layer == "qkv_gate":  # 64-row tiles, 3 k-slices per cluster (108 CTAs)
        _ext().proj_w7(x, state[layer + "_wg"], out, n, [64, 128, 0, 3])
    elif x.shape[0] > WG_MIN_M:
        _ext().proj_wg(x, state[layer + "_wg"], out, state["ws"], state["sync"], n, state["nsm"])
    else:
        _ext().proj_sm(x, state[layer + "_sm"], out, state["acc"], state["cnt"], n, state["nsm"], 0, -1)
    return out
