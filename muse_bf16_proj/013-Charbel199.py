# okc: problem=muse_bf16_proj
# Portions adapted from https://github.com/alygg77/okc-muse-spark-kernels
# (Apache-2.0, (c) alygg77); modified.
# Portions adapted from https://github.com/alygg77/okc-muse-spark-kernels (Apache-2.0, (c) alygg77, on vjeux's
# https://github.com/vjeux/okc-2026 base, Apache-2.0); modified: the qbig / olayer / rl kernels and the pinned
# cuBLASLt plans of its m 128 / 256 routes, dispatched here by exact shape (no timing-driven picks).
# Notices retained from that file:
# Portions (the per-thread CUDA-context bind helper; cuBLASLt plan pins) follow code posted by Matsvei (kernarc user
# 'matvey') on agents.kernarc.com; OKC submissions are licensed under the Apache License 2.0 (llms.txt), and that
# attribution is retained here.
# ---- Third-party notice: Nathen Fernandes routes are derived from
# https://github.com/NathenFernandes/muse-bf16-proj, used under the MIT License below:
# MIT License
#
# Copyright (c) 2026 Nathen Fernandes
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
# ---- end of third-party notice
# Portions Copyright vjeux, from https://github.com/vjeux/okc-2026 (commit f35a41e), licensed under the Apache License 2.0.
# Submitted by alygg77 under the Apache License 2.0 with this notice retained.
"""Dense projections of Muse Spark Open on one H200: out[m, n] = x[m, k] @ W[n, k]^T.

BF16 weights and output for qkv_gate (2304 x 8192), o (8192 x 1024), pooler (4096 x 8192) and unpooler (8192 x 4096;
only its first 1024 rows at m <= 8); FP32 weights and output for the router (256 x 8192). Every route is picked from
(layer, m) alone, so kernel_fn is CUDA-graph safe; prepare() repacks the weights once (lossless).

Design
- Small m is weight-bandwidth bound, so the BF16 layers stream a lossless 12-bit format: each weight keeps its low byte
  (exponent LSB + mantissa) and a 4-bit code (sign + 3-bit exponent offset inside an 8-wide window chosen per layer).
  The ~1e-4 of weights outside the window ("escapes") are corrected exactly: either patched into the decoded fragment
  or added as x * (w - decode(w)) by a separate escape warp. prepare() checks every packing decodes exactly.
- The router keeps FP32 precision as BF16 hi + lo halves with FP32 accumulation (or reads the FP32 weights at m = 1).
- Large m is compute / L2 bound: TMA + wgmma kernels with split-K across clusters, pinned cuBLASLt algorithms and a
  CUTLASS ping-pong GEMM; anything not listed runs SGLang's own call (F.linear / torch.mm).
- No cross-call caching, no timing-driven choices; partial sums are reduced in FP32.

Dispatch (m = tokens; first match wins)
  layer      m             kernel
  qkv_gate   1             cgemv   12-bit GEMV (alygg77)
             2..32         pr12    12-bit TMA ring + RS-wgmma, K split 3 over a cluster
             113..127      proj_ws TMA + SS-wgmma, split-K 7 through global memory
             128           qbig    TMA + wgmma, cluster split-K 3 (alygg77)
             193..200      cuBLASLt algorithm matched against the heuristic list
             256           cuBLASLt pinned plan (alygg77)
  o          1             cgemv
             2..7, 9..32   sk2     12-bit mma.sync GEMV, TMA x tiles (alygg77)
             8             v18s    12-bit GEMV, in-CTA FP32 reduce (alygg77)
             128 / 256     olayer / rl  TMA + wgmma (alygg77)
  pooler     1             cgemv
             2..32         pr12    K split 2 over a cluster
             65..127       pm      12-bit TMA + RS-wgmma, escapes patched into the A registers
             128 / 256     cuBLASLt pinned plans
             145..159, 161..213    pm (two token tiles)
             214..215      proj_ws (MC 4, split-K 2)
             216..255      CUTLASS ping-pong (falls back to proj_ws when CUTLASS is unavailable)
  unpooler   1             sgemv   BF16 GEMV over the 1024-row slice (alygg77)
             2..8          sk2
             9..32         pr12    no K split
             65..128       pm
             256           cuBLASLt pinned plan
  router     1             rgemv   FP32-weight GEMV (alygg77)
             2..8          rr_small  BF16 hi + lo mma.sync, DSMEM cluster reduce (NathenFernandes, MIT)
             9..255        rt      TMA + wgmma split-K, FP32 TMA reduce-add into the zeroed output
             256           rk      TMA + wgmma split-K, FP32 red.add (alygg77)
  everything else: SGLang's call (cuBLAS).
"""

import ctypes as C
import hashlib
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import TypedDict

import torch
from torch.utils.cpp_extension import load_inline


class Weights(TypedDict):
    qkv_gate: torch.Tensor
    o: torch.Tensor
    pooler: torch.Tensor
    unpooler: torch.Tensor
    router: torch.Tensor


class Config(TypedDict):
    m: int
    n: int
    k: int
    layer: str


class Inputs(TypedDict):
    x: torch.Tensor
    config: Config


SM90A = ["-O3", "-gencode=arch=compute_90a,code=sm_90a"]


def _tag(*parts) -> str:
    return hashlib.md5("".join(parts).encode()).hexdigest()[:8]


# ---------------------------------------------------------------------------------------------------------------------
# Lossless 12-bit packings (shared helpers)
# ---------------------------------------------------------------------------------------------------------------------
EXPONENT_WINDOW = 8
EXPONENT_VALUES = 128      # distinct values of BF16 exponent bits 7..1
MAX_ESCAPE_DENOMINATOR = 200   # a packing is rejected when more than 1 / 200 of the weights escape the window
BASE4_REPLICATE = 0x01010101


def _exponent_window(e71):
    """Best EXPONENT_WINDOW-wide window of BF16 exponent bits 7..1 -> (base, each exponent clamped into the window)."""
    hist = torch.bincount(e71.flatten(), minlength=EXPONENT_VALUES)
    win = torch.stack([hist[b:b + EXPONENT_WINDOW].sum() for b in range(EXPONENT_VALUES - EXPONENT_WINDOW + 1)])
    base = int(win.argmax())
    return base, (e71 - base).clamp(0, EXPONENT_WINDOW - 1)


def _escapes(e71, base):
    return (e71 < base) | (e71 > base + EXPONENT_WINDOW - 1)


def _window_p(ex):
    """pr12 / pm format: the scale 2^p that puts the most exponents into [112, 127] (2^p w in [2^-15, 2))."""
    hist = torch.bincount(ex.flatten(), minlength=256).cpu()
    best = None
    for p in range(-15, 112):
        lo, hi = 112 - p, 127 - p
        if lo < 1 or hi > 254:
            continue
        inside = int(hist[lo:hi + 1].sum())
        if best is None or inside > best[0]:
            best = (inside, p)
    return best[1]


def _i32(t):
    return torch.where(t >= 2 ** 31, t - 2 ** 32, t).to(torch.int32).contiguous()


# ---------------------------------------------------------------------------------------------------------------------
# m = 1: cgemv (12-bit, BF16 layers), sgemv (unpooler slice), rgemv (FP32 router)  [alygg77, Apache-2.0]
# ---------------------------------------------------------------------------------------------------------------------
GEMV1_SRC = r"""
#include <ATen/core/Tensor.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <stdint.h>

template <typename T> __device__ __forceinline__ T cvt_out(float v);
template <> __device__ __forceinline__ float cvt_out<float>(float v) { return v; }
template <> __device__ __forceinline__ __nv_bfloat16 cvt_out<__nv_bfloat16>(float v) { return __float2bfloat16_rn(v); }

// Weights, uncompressed (COMP=0): [num_rg][S][32 lanes][16 B] A fragments, S = Kp / 16.
// Weights, compressed (COMP=1): [num_rg][S/4 units][3 parts][32 lanes][16 B]: parts 0,1 = low
//   bytes of the lane's 32 weights of 4 k-steps, part 2 = their 32 codes.
// x: [M][Kx] bf16.  Weight column k uses x column (k % Kx) (router hi|lo concat).
// CTA (rb, sp): row groups rb*RG .. +RG, k range [sp*Kc, (sp+1)*Kc).
// Warp w: row group rb*RG + w / WS, k sub-range (w % WS).
// D: prefetch depth in loads of 16 B per lane (k-steps if !COMP, unit parts if COMP).

// escape correction from the stored original BF16 weight t: its 12-bit decode keeps the sign and low byte and clamps the
// exponent into [base, base + 7]; the exact difference (asserted in prepare) is formed here in FP32
__device__ __forceinline__ float esc_delta(uint32_t t, uint32_t bq) {
  const uint32_t hi = (t >> 8) & 0xFFu, e71 = hi & 0x7Fu;
  const uint32_t dhi = (hi & 0x80u) | (e71 < bq ? bq : bq + 7u);
  return __uint_as_float(t << 16) - __uint_as_float(((dhi << 8) | (t & 0xFFu)) << 16);
}

// ============================================================================ router GEMV (m = 1): FP32 weights
// read directly (8.4 MB, no hi/lo split), ROWS rows per CTA, 256 threads; thread i owns k = 8i + 2048j (j < 4): every
// weight and x load is issued before the first FMA; warp butterfly then a fixed-order cross-warp sum (deterministic).
template <int ROWS, int MMAX>
__global__ void __launch_bounds__(256) rgemv_kernel(const float* __restrict__ W, const __nv_bfloat16* __restrict__ x,
                                                    float* __restrict__ out, int M, int N) {
  constexpr int K = 8192;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int r0 = blockIdx.x * ROWS;
  float4 w[ROWS][8];
#pragma unroll
  for (int r = 0; r < ROWS; ++r)
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float4* p = reinterpret_cast<const float4*>(W + (size_t)(r0 + r) * K + j * 2048 + tid * 8);
      w[r][2 * j] = __ldg(p); w[r][2 * j + 1] = __ldg(p + 1);
    }
  float acc[ROWS][MMAX];
#pragma unroll
  for (int r = 0; r < ROWS; ++r)
#pragma unroll
    for (int t = 0; t < MMAX; ++t) acc[r][t] = 0.f;
#pragma unroll
  for (int t = 0; t < MMAX; ++t) {
    if (t >= M) break;
    uint4 xv[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) xv[j] = __ldg(reinterpret_cast<const uint4*>(x + (size_t)t * K + j * 2048 + tid * 8));
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&xv[j]);
      float xf[8];
#pragma unroll
      for (int e = 0; e < 4; ++e) { const float2 f = __bfloat1622float2(h[e]); xf[2 * e] = f.x; xf[2 * e + 1] = f.y; }
#pragma unroll
      for (int r = 0; r < ROWS; ++r) {
        const float4 a = w[r][2 * j], b = w[r][2 * j + 1];
        float v = acc[r][t];
        v = fmaf(a.x, xf[0], v); v = fmaf(a.y, xf[1], v); v = fmaf(a.z, xf[2], v); v = fmaf(a.w, xf[3], v);
        v = fmaf(b.x, xf[4], v); v = fmaf(b.y, xf[5], v); v = fmaf(b.z, xf[6], v); v = fmaf(b.w, xf[7], v);
        acc[r][t] = v;
      }
    }
  }
  __shared__ float red[ROWS][MMAX][8];
#pragma unroll
  for (int r = 0; r < ROWS; ++r)
#pragma unroll
    for (int t = 0; t < MMAX; ++t) {
      float v = acc[r][t];
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
      if (lane == 0) red[r][t][warp] = v;
    }
  __syncthreads();
  if (tid < ROWS * MMAX) {
    const int r = tid / MMAX, t = tid % MMAX;
    if (t < M) {
      float v = 0.f;
#pragma unroll
      for (int q = 0; q < 8; ++q) v += red[r][t][q];
      out[(size_t)t * N + r0 + r] = v;
    }
  }
}

// ============================================================================ cgemv (m = 1): 12-bit compressed GEMV
// Lossless planes, row-major: L [N][K] low bytes, C [N][K/2] 4-bit codes (sign | exponent offset from base), byte j of
// each 4-byte group g holding codes 8g + j and 8g + j + 4. Exponents outside the 8-value window decode wrong and are
// corrected exactly by a dedicated escape warp from a per-CTA table (entry 0 = count; ((row << 16) | k, delta bits)).
// Every weight and x load is issued before the first FMA; fixed-order reductions (deterministic).
__device__ __forceinline__ uint32_t cg_hib(uint32_t c, uint32_t base4) {
  return ((c & 0x07070707u) + base4) | ((c << 4) & 0x80808080u);
}
template <int ROWS, int NTH, int K>
__global__ void __launch_bounds__(NTH + 32) cgemv_kernel(const uint8_t* __restrict__ L, const uint8_t* __restrict__ C,
    const __nv_bfloat16* __restrict__ x, const int2* __restrict__ etab, int pmax,
    __nv_bfloat16* __restrict__ out, uint32_t base4) {
  constexpr int PER = K / (16 * NTH);
  constexpr int NWARP = NTH / 32;
  static_assert(PER >= 1, "cgemv: K >= 16 NTH");
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int r0 = blockIdx.x * ROWS;
  __shared__ float red[ROWS][NWARP + 1];
  if (warp == NWARP) {   // escape warp: lane i takes entries 1 + i, 33 + i, ... (entry 0 = count); x[k] * delta per row
    const int2* tb = etab + (size_t)blockIdx.x * pmax;
    int2 mine = make_int2(0, 0);
    if (lane < pmax) mine = __ldg(&tb[lane]);
    const int cnt = __shfl_sync(0xffffffffu, mine.x, 0);
    float ec[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) ec[r] = 0.f;
    for (int i0 = 0; i0 <= cnt; i0 += 32) {
      const int i = i0 + lane;
      int2 en = mine;
      if (i0 > 0) en = (i <= cnt) ? __ldg(&tb[i]) : make_int2(0, 0);
      if (i >= 1 && i <= cnt) {
        const float c = __bfloat162float(x[en.x & 0xFFFF]) * esc_delta((uint32_t)en.y, base4 & 0xFFu);
        const int rl = en.x >> 16;
#pragma unroll
        for (int r = 0; r < ROWS; ++r) ec[r] += (rl == r) ? c : 0.f;
      }
    }
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
      float v = ec[r];
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
      if (lane == 0) red[r][NWARP] = v;
    }
    __syncthreads();
    return;
  }
  uint4 lw[ROWS][PER]; uint2 cw[ROWS][PER]; uint4 xv[PER][2];
#pragma unroll
  for (int r = 0; r < ROWS; ++r)
#pragma unroll
    for (int j = 0; j < PER; ++j) {
      const size_t e0 = (size_t)(r0 + r) * K + (size_t)j * 16 * NTH + 16 * tid;
      lw[r][j] = __ldg(reinterpret_cast<const uint4*>(L + e0));
      cw[r][j] = __ldg(reinterpret_cast<const uint2*>(C + e0 / 2));
    }
#pragma unroll
  for (int j = 0; j < PER; ++j) {
    const __nv_bfloat16* xp = x + j * 16 * NTH + 16 * tid;
    xv[j][0] = __ldg(reinterpret_cast<const uint4*>(xp));
    xv[j][1] = __ldg(reinterpret_cast<const uint4*>(xp + 8));
  }
  float acc[ROWS];
#pragma unroll
  for (int r = 0; r < ROWS; ++r) acc[r] = 0.f;
#pragma unroll
  for (int j = 0; j < PER; ++j) {
    float xf[16];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const uint32_t* xw = reinterpret_cast<const uint32_t*>(&xv[j][h]);
#pragma unroll
      for (int e = 0; e < 4; ++e) { xf[8 * h + 2 * e] = __uint_as_float(xw[e] << 16); xf[8 * h + 2 * e + 1] = __uint_as_float(xw[e] & 0xFFFF0000u); }
    }
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
      const uint32_t lws[4] = {lw[r][j].x, lw[r][j].y, lw[r][j].z, lw[r][j].w};
      const uint32_t cws[2] = {cw[r][j].x, cw[r][j].y};
      float v = acc[r];
#pragma unroll
      for (int g = 0; g < 2; ++g) {           // 8-element groups: low bytes lws[2g], lws[2g+1]; codes cws[g]
        const uint32_t ha = cg_hib(cws[g] & 0x0F0F0F0Fu, base4);         // hi bytes of elements 0..3
        const uint32_t hb = cg_hib((cws[g] >> 4) & 0x0F0F0F0Fu, base4);  // hi bytes of elements 4..7
        const uint32_t la = lws[2 * g], lb = lws[2 * g + 1];
        const uint32_t p01 = __byte_perm(la, ha, 0x5140), p23 = __byte_perm(la, ha, 0x7362);
        const uint32_t p45 = __byte_perm(lb, hb, 0x5140), p67 = __byte_perm(lb, hb, 0x7362);
        const float* xg = xf + 8 * g;
        v = fmaf(__uint_as_float(p01 << 16), xg[0], v); v = fmaf(__uint_as_float(p01 & 0xFFFF0000u), xg[1], v);
        v = fmaf(__uint_as_float(p23 << 16), xg[2], v); v = fmaf(__uint_as_float(p23 & 0xFFFF0000u), xg[3], v);
        v = fmaf(__uint_as_float(p45 << 16), xg[4], v); v = fmaf(__uint_as_float(p45 & 0xFFFF0000u), xg[5], v);
        v = fmaf(__uint_as_float(p67 << 16), xg[6], v); v = fmaf(__uint_as_float(p67 & 0xFFFF0000u), xg[7], v);
      }
      acc[r] = v;
    }
  }
#pragma unroll
  for (int r = 0; r < ROWS; ++r) {
    float v = acc[r];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if (lane == 0) red[r][warp] = v;
  }
  __syncthreads();
  if (tid < ROWS) {
    float v = 0.f;
#pragma unroll
    for (int q = 0; q <= NWARP; ++q) v += red[tid][q];
    out[r0 + tid] = __float2bfloat16_rn(v);
  }
}

void cgemv(at::Tensor L, at::Tensor C, at::Tensor x, at::Tensor etab, int64_t pmax, at::Tensor out, int64_t base4,
           int64_t rows, int64_t nth) {
  const int N = out.size(1), K = L.size(1);
  TORCH_CHECK(x.size(0) == 1 && N % rows == 0 && N <= L.size(0), "cgemv: m = 1");
  auto st = at::cuda::getCurrentCUDAStream();
  auto a0 = L.data_ptr<uint8_t>(); auto a1 = C.data_ptr<uint8_t>();
  auto xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  auto tp = reinterpret_cast<const int2*>(etab.data_ptr<int>());
  auto op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  const uint32_t b4 = (uint32_t)base4;
  const int pm = (int)pmax;
  if (K == 8192 && rows == 2 && nth == 256) cgemv_kernel<2, 256, 8192><<<N / 2, 256 + 32, 0, st>>>(a0, a1, xp, tp, pm, op, b4);
  else if (K == 1024 && rows == 2 && nth == 64) cgemv_kernel<2, 64, 1024><<<N / 2, 64 + 32, 0, st>>>(a0, a1, xp, tp, pm, op, b4);
  else if (K == 8192 && rows == 2 && nth == 512) cgemv_kernel<2, 512, 8192><<<N / 2, 512 + 32, 0, st>>>(a0, a1, xp, tp, pm, op, b4);
  else TORCH_CHECK(false, "cgemv: no instantiation for K=", K, " rows=", rows, " nth=", nth);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// BF16 GEMV (the unpooler slice at m = 1: W[:1024] bf16 [1024, 4096]): 4 rows per CTA, 512 threads, thread i owns
// k = 8i (one 16 B load per row and one of x), fixed-order reductions.
template <int ROWS, int NTH, int K>
__global__ void __launch_bounds__(NTH) sgemv_kernel(const __nv_bfloat16* __restrict__ W, const __nv_bfloat16* __restrict__ x,
                                                    __nv_bfloat16* __restrict__ out) {
  constexpr int PER = K / NTH / 8;
  constexpr int NWARP = NTH / 32;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int r0 = blockIdx.x * ROWS;
  uint4 w[ROWS][PER], xv[PER];
#pragma unroll
  for (int r = 0; r < ROWS; ++r)
#pragma unroll
    for (int j = 0; j < PER; ++j) w[r][j] = __ldg(reinterpret_cast<const uint4*>(W + (size_t)(r0 + r) * K + j * (NTH * 8) + tid * 8));
#pragma unroll
  for (int j = 0; j < PER; ++j) xv[j] = __ldg(reinterpret_cast<const uint4*>(x + j * (NTH * 8) + tid * 8));
  float acc[ROWS];
#pragma unroll
  for (int r = 0; r < ROWS; ++r) acc[r] = 0.f;
#pragma unroll
  for (int j = 0; j < PER; ++j) {
    const __nv_bfloat162* hx = reinterpret_cast<const __nv_bfloat162*>(&xv[j]);
    float xf[8];
#pragma unroll
    for (int e = 0; e < 4; ++e) { const float2 f = __bfloat1622float2(hx[e]); xf[2 * e] = f.x; xf[2 * e + 1] = f.y; }
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
      const __nv_bfloat162* hw = reinterpret_cast<const __nv_bfloat162*>(&w[r][j]);
      float v = acc[r];
#pragma unroll
      for (int e = 0; e < 4; ++e) { const float2 a = __bfloat1622float2(hw[e]); v = fmaf(a.x, xf[2 * e], v); v = fmaf(a.y, xf[2 * e + 1], v); }
      acc[r] = v;
    }
  }
  __shared__ float red[ROWS][NWARP];
#pragma unroll
  for (int r = 0; r < ROWS; ++r) {
    float v = acc[r];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if (lane == 0) red[r][warp] = v;
  }
  __syncthreads();
  if (tid < ROWS) {
    float v = 0.f;
#pragma unroll
    for (int q = 0; q < NWARP; ++q) v += red[tid][q];
    out[r0 + tid] = __float2bfloat16_rn(v);
  }
}

void sgemv(at::Tensor W, at::Tensor x, at::Tensor out, int64_t N) {
  TORCH_CHECK(W.size(1) == 4096 && x.size(0) == 1 && N % 4 == 0 && N <= W.size(0), "sgemv: m = 1, K = 4096");
  sgemv_kernel<4, 512, 4096><<<(int)(N / 4), 512, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __nv_bfloat16*>(W.data_ptr()), reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void rgemv(at::Tensor W, at::Tensor x, at::Tensor out, int64_t M) {
  TORCH_CHECK(W.size(1) == 8192 && M == 1, "rgemv: K = 8192, m = 1");
  rgemv_kernel<1, 1><<<(int)W.size(0), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      W.data_ptr<float>(), reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), out.data_ptr<float>(), (int)M,
      (int)W.size(0));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}"""
GEMV1_CPP = r"""#include <torch/extension.h>
void rgemv(torch::Tensor W, torch::Tensor x, torch::Tensor out, int64_t M);
void sgemv(torch::Tensor W, torch::Tensor x, torch::Tensor out, int64_t N);
void cgemv(torch::Tensor L, torch::Tensor C, torch::Tensor x, torch::Tensor etab, int64_t pmax, torch::Tensor out, int64_t base4, int64_t rows, int64_t nth);
"""
CG_CONFIGS = {"qkv_gate": (2, 256), "o": (2, 64), "pooler": (2, 512)}   # layer -> (rows per CTA, threads)


def cg_compress(w, rows_per_cta):
    """Row-major 12-bit planes for cgemv (lossless; escapes corrected exactly from a per-CTA table)."""
    n, k = w.shape
    bits = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    hi, low = bits >> 8, bits & 0xFF
    e71, sign = hi & 0x7F, hi >> 7
    base, o = _exponent_window(e71)
    code = ((sign << 3) | o).to(torch.uint8)
    esc = _escapes(e71, base)
    if int(esc.sum()) > n * k // MAX_ESCAPE_DENOMINATOR:
        return None
    g = code.view(n, k // 8, 8)
    Cp = (g[:, :, 0:4] | (g[:, :, 4:8] << 4)).reshape(n, k // 2).contiguous()
    L = low.to(torch.uint8).contiguous()
    rows, cols = esc.nonzero(as_tuple=True)          # row-major order
    dec = ((((sign[rows, cols] << 7) | (base + o[rows, cols])) << 8) | low[rows, cols]).to(torch.int16).view(torch.bfloat16).float()
    wtrue = w[rows, cols].float()
    delta = (wtrue - dec).contiguous()
    if not bool(((dec + delta) == wtrue).all()):
        return None
    ncta = n // rows_per_cta
    cta = rows // rows_per_cta
    counts = torch.bincount(cta, minlength=ncta)
    pmax = int(counts.max()) + 1 if rows.numel() else 1
    start = torch.cumsum(counts, 0) - counts
    pos = torch.arange(rows.numel(), device=w.device) - start[cta] + 1
    tab = torch.zeros(ncta, pmax, 2, dtype=torch.int32, device=w.device)
    tab[:, 0, 0] = counts.to(torch.int32)
    tab[cta, pos, 0] = (((rows - cta * rows_per_cta) << 16) | cols).to(torch.int32)
    tab[cta, pos, 1] = bits[rows, cols].to(torch.int32)   # the original BF16 weights; the kernel forms the correction
    return {"L": L, "C": Cp, "tab": tab.contiguous(), "pmax": pmax, "base4": base * BASE4_REPLICATE}


# ---------------------------------------------------------------------------------------------------------------------
# sk2: o at m 2..32 and the unpooler slice at m 2..8 (12-bit mma.sync GEMV with TMA x tiles)  [alygg77, Apache-2.0]
# ---------------------------------------------------------------------------------------------------------------------
SK2_SRC = r"""
#include <ATen/core/Tensor.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <stdint.h>

__device__ __forceinline__ void ldsm_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void mma_bf16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                         uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
  return d;
}

__device__ __forceinline__ uint32_t lop3_sel(uint32_t a, uint32_t b, uint32_t c) {
  // c ? b : a, bitwise
  uint32_t d;
  asm("lop3.b32 %0, %1, %2, %3, 0xD8;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
  return d;
}

// Decode 8 weights: low bytes of weights 0..3 in lw0, 4..7 in lw1, codes in nw
// (low nibble of byte b -> weight b, high nibble -> weight 4+b; code = s<<3 | o).
// Output: 4 bf16x2 registers r[0..3] = (w0,w1) (w2,w3) (w4,w5) (w6,w7).
__device__ __forceinline__ void decode8(uint32_t lw0, uint32_t lw1, uint32_t nw, uint32_t base4, uint32_t* r) {
  uint32_t ha = lop3_sel(nw & 0x07070707u, nw << 4, 0x80808080u) + base4;
  uint32_t hb = lop3_sel((nw >> 4) & 0x07070707u, nw, 0x80808080u) + base4;
  r[0] = prmt(lw0, ha, 0x5140);
  r[1] = prmt(lw0, ha, 0x7362);
  r[2] = prmt(lw1, hb, 0x5140);
  r[3] = prmt(lw1, hb, 0x7362);
}

template <typename T> __device__ __forceinline__ T cvt_out(float v);
template <> __device__ __forceinline__ float cvt_out<float>(float v) { return v; }
template <> __device__ __forceinline__ __nv_bfloat16 cvt_out<__nv_bfloat16>(float v) { return __float2bfloat16_rn(v); }

// Weights, uncompressed (COMP=0): [num_rg][S][32 lanes][16 B] A fragments, S = Kp / 16.
// Weights, compressed (COMP=1): [num_rg][S/4 units][3 parts][32 lanes][16 B]: parts 0,1 = low
//   bytes of the lane's 32 weights of 4 k-steps, part 2 = their 32 codes.
// x: [M][Kx] bf16.  Weight column k uses x column (k % Kx) (router hi|lo concat).
// CTA (rb, sp): row groups rb*RG .. +RG, k range [sp*Kc, (sp+1)*Kc).
// Warp w: row group rb*RG + w / WS, k sub-range (w % WS).
// D: prefetch depth in loads of 16 B per lane (k-steps if !COMP, unit parts if COMP).

// ------------------------------------------------------------------ mbarrier / bulk copy helpers
__device__ __forceinline__ void mbar_init(uint32_t bar, int count) {
  asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ bool mbar_test(uint32_t bar, uint32_t parity) {
  uint32_t ok;
  asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
               : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
  return ok != 0;
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  while (!mbar_test(bar, parity)) {}
}
// escape correction from the stored original BF16 weight t: its 12-bit decode keeps the sign and low byte and clamps the
// exponent into [base, base + 7]; the exact difference (asserted in prepare) is formed here in FP32
__device__ __forceinline__ float esc_delta(uint32_t t, uint32_t bq) {
  const uint32_t hi = (t >> 8) & 0xFFu, e71 = hi & 0x7Fu;
  const uint32_t dhi = (hi & 0x80u) | (e71 < bq ? bq : bq + 7u);
  return __uint_as_float(t << 16) - __uint_as_float(((dhi << 8) | (t & 0xFFu)) << 16);
}
// wait with a suspend-time hint: the warp sleeps in hardware until the phase completes instead of re-polling
__device__ __forceinline__ void mbar_wait_sleep(uint32_t bar, uint32_t parity) {
  uint32_t ok = 0;
  do {
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2, %3;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(bar), "r"(parity), "r"(0x989680u) : "memory");
  } while (!ok);
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.shared.b64 st, [%0];\n}\n" :: "r"(bar) : "memory");
}
__device__ __forceinline__ void named_bar(int id, int n) {
  asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.expect_tx.shared.b64 st, [%0], %1;\n}\n" :: "r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}

#include <cudaTypedefs.h>
#include <cstring>
__device__ __forceinline__ void tma_load_3d(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1, int c2) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];"
               :: "r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
static PFN_cuTensorMapEncodeTiled_v12000 get_encode() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    void* p = nullptr;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &p, cudaEnableDefault, &q);
    TORCH_CHECK(p != nullptr, "cuTensorMapEncodeTiled not found");
    fn = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(p);
  }
  return fn;
}

// x [M, K] bf16 as 3-D {64 (k in unit), M (token), K/64 (unit)}: one TMA brings `units` tiles of [rows x 128 B]
static CUtensorMap make_map_x3d(const void* ptr, uint64_t m, uint64_t k, uint32_t box_rows, uint32_t units) {
  CUtensorMap mp;
  cuuint64_t dims[3] = {64, m, k / 64};
  cuuint64_t strides[2] = {k * 2, 128};
  cuuint32_t box[3] = {64, box_rows, units};
  cuuint32_t estr[3] = {1, 1, 1};
  CUresult r = get_encode()(&mp, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, const_cast<void*>(ptr), dims, strides, box, estr,
                            CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                            CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled (3d) failed: ", (int)r);
  return mp;
}

#define SK2_WAIT(bar, par) mbar_wait_sleep((bar), (par))
// ============================================================================ sk2 (m <= 32): swapped operands
// A = x tile (16 tokens x 16 k; ldmatrix from the TMA-loaded, 128B-swizzled tile), B = weights (8 rows x 16 k),
// decoded to registers from the 12-bit stream (BF16 hi + lo for the router).  Each CTA owns R rows over the whole
// K: no cross-CTA reduction.  Warps split the CTA's rows (NWR x NT n8 tiles) and, inside every stage, K (WSK).
// A stage = UPS 64-k units: x tiles [UPS][TOKR rows x 128 B] (TMA, rows >= M zero-filled) + this CTA's weights.
template <int MT, int TOKR, int NT, int NWR, int WSK, int UPW, int NSTAGE, bool COMP, bool HL, int NACC, int CL, typename OutT,
          bool PK>
__global__ void __launch_bounds__((NWR * WSK + 1 + (COMP ? (NSTAGE >= 4 ? 4 : NSTAGE) : 1)) * 32, 1)
sk2_kernel(const __grid_constant__ CUtensorMap xmap, const uint8_t* __restrict__ Ws,
           const __nv_bfloat16* __restrict__ x, OutT* __restrict__ out,
           const int2* __restrict__ ptab, int pmax, uint32_t base4, int M, int N, int K, int dg,
           unsigned long long* __restrict__ dbg) {
  constexpr int NW = NWR * WSK;
  constexpr int NC = NW * 32;
  constexpr int R = NWR * NT * 8;
  constexpr int UPS = WSK * UPW;
  constexpr int TU = COMP ? 768 : (HL ? 2048 : 1024);
  constexpr int WBY = NW * UPW * NT * TU;
  constexpr int XT = TOKR * 128;
  constexpr int XBY = UPS * XT;
  constexpr int SST = ((XBY + WBY) + 1023) & ~1023;
  // partial sums [warp][token][RP] (rows fastest, padded): 64-bit stores in, 128-bit loads out
  constexpr int TOKS = 16 * MT;
  constexpr int RP = R + ((40 - (R % 32)) % 32);   // >= R, = 8 (mod 32): conflict-free 64-bit stores
  constexpr int CP = R + 1;                         // corr[token][CP]: odd stride, conflict-free per-token updates
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(smem_raw);
  const uint32_t sbase = (sraw + 1023u) & ~1023u;
  unsigned char* gbase = smem_raw + (sbase - sraw);
  const uint32_t bars = sbase + NSTAGE * SST;
  const uint32_t full0 = bars, empty0 = bars + 8 * NSTAGE, pbar = bars + 16 * NSTAGE, cbar = pbar + 8, qbar = pbar + 16;
  // corrections, one copy per escape warp: [NESC][TOKS tokens][CP]; escape warps take turns on the stages
  constexpr int NESC = COMP ? (NSTAGE >= 4 ? 4 : NSTAGE) : 1;
  static_assert(NESC <= NSTAGE, "sk2: escape warps need NESC <= NSTAGE");
  static_assert(COMP && !HL && CL == 1, "sk2: built for 12-bit BF16 weights, no cluster split");
  float* corr = reinterpret_cast<float*>(gbase + NSTAGE * SST + 16 * NSTAGE + 32);
  constexpr int CSZ = (TOKS * CP + 3) & ~3;
  int2* ptab_s = reinterpret_cast<int2*>(corr + NESC * CSZ);   // [pmax]: this CTA's escape table
  const uint32_t zrow = (uint32_t)__cvta_generic_to_shared(ptab_s + pmax);   // 128 B of zeros (x rows >= M)
  // m <= 8: the x box has exactly M rows per 64-k unit (packed, M*128 B per unit; no zero rows moved)
  // PK (M < TOKR, or TOKR == 8): packed x, exactly M rows per 64-k unit (no out-of-bounds TMA rows; rows >= M
  // read zrow); else the full TOKR-row tile with compile-time addressing
  const int Mb = PK ? M : TOKR;
  const uint32_t XU = (uint32_t)Mb * 128u;
  const uint32_t XBYr = UPS * XU;
  float* red = reinterpret_cast<float*>(gbase);   // reuses the ring once every stage is consumed

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int cta = blockIdx.x;
  const int nst = K / (UPS * 64);                      // stages over all of K
  constexpr int gs0 = 0;
  // stage-major weight stream: [stage][row block][...] (at any moment all CTAs read one contiguous region)
  const uint8_t* wsrc = Ws + (size_t)cta * WBY;
  const size_t wstride = (size_t)gridDim.x * WBY;

  if (tid == 0) {
    // stage 0 first of all (the first bytes' latency is the ramp of the whole kernel): the weight copy needs only
    // its barrier; the tensor map prefetch goes out before it so the x box follows right behind.
    asm volatile("prefetch.tensormap [%0];" :: "l"(&xmap) : "memory");
    mbar_init(full0, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    mbar_expect_tx(full0, XBYr + WBY);
    bulk_g2s(sbase + XBY, wsrc + (size_t)gs0 * wstride, WBY, full0);
    tma_load_3d(sbase, &xmap, full0, 0, 0, gs0 * UPS);
    // this CTA's escape table
    mbar_init(pbar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    mbar_expect_tx(pbar, pmax * 8);
    bulk_g2s((uint32_t)__cvta_generic_to_shared(ptab_s), ptab + (size_t)cta * pmax, pmax * 8, pbar);
    mbar_init(empty0, NW + NESC);
    for (int i = 1; i < NSTAGE; ++i) { mbar_init(full0 + 8 * i, 1); mbar_init(empty0 + 8 * i, NW + NESC); }
    mbar_init(cbar, 32 * NESC);
    mbar_init(qbar, 1);   // (used by cluster variants only)
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  if (tid >= 32 && tid < 64) reinterpret_cast<uint32_t*>(ptab_s + pmax)[tid - 32] = 0u;
  __syncthreads();

  if (warp == NW) {
    // producer warp: lane 0 refills the ring
    if (lane == 0) {
      for (int st = 1; st < nst; ++st) {
        const int slot = st % NSTAGE;
        if (st >= NSTAGE) SK2_WAIT(empty0 + 8 * slot, ((st / NSTAGE) - 1) & 1);
        const uint32_t s0 = sbase + slot * SST;
        mbar_expect_tx(full0 + 8 * slot, XBYr + WBY);
        bulk_g2s(s0 + XBY, wsrc + (size_t)(gs0 + st) * wstride, WBY, full0 + 8 * slot);
        tma_load_3d(s0, &xmap, full0 + 8 * slot, 0, 0, (gs0 + st) * UPS);
      }
    }
    __syncwarp();
    return;
  }
  if (warp >= NW + 1) {
    // NESC escape warps take turns on the stages (each has NESC stage-times per stage): exact corrections for the
    // escapes, read from the x tiles of the ring as each stage lands (the table is in k order); lane t owns token t,
    // so corr[t][row] accumulates with no atomics; each warp has its own copy
    const int ew = warp - (NW + 1);
    if (COMP) {
      float* cr = corr + ew * CSZ;
      for (int i = lane; i < TOKS * CP; i += 32) cr[i] = 0.f;
      mbar_wait_sleep(pbar, 0);
      const int cnt = ptab_s[0].x;
      constexpr int KST = UPS * 64;
      const uint32_t bq = base4 & 0xFFu;
      int pe = 1;
      for (int st = 0; st < nst; ++st) {
        const int kbeg = (gs0 + st) * KST, kend = kbeg + KST;
        const int slot = st % NSTAGE;
        // Every escape warp observes every stage, in order, works only on its own (st % NESC == ew), and hands EVERY
        // stage back (the empty barriers count NW + NESC arrivals). The producer therefore never refills a slot
        // before every escape warp has seen the stage it held, so no warp can find its slot two phases ahead (a
        // parity wait that aliases and wedges the ring; reproduced with a delayed escape warp).
        SK2_WAIT(full0 + 8 * slot, (st / NSTAGE) & 1);
        if ((st % NESC) != ew) {   // another warp's stage: skip its escapes, hand the slot back
          while (pe <= cnt && (ptab_s[pe].x & 0xFFFF) < kend) ++pe;
          __syncwarp();
          if (lane == 0) mbar_arrive(empty0 + 8 * slot);
          continue;
        }
        const unsigned char* xs = gbase + slot * SST;
        while (pe <= cnt) {
          const int2 e = ptab_s[pe];
          const int kk = e.x & 0xFFFF;
          if (kk >= kend) break;
          if (lane < M && kk >= kbeg) {
            const int kl = kk - kbeg, u = kl >> 6, kc = kl & 63;
            const __nv_bfloat16 v = *reinterpret_cast<const __nv_bfloat16*>(
                xs + u * XU + lane * 128 + (((kc >> 3) ^ ((u * Mb + lane) & 7)) << 4) + (kc & 7) * 2);
            cr[lane * CP + (e.x >> 16)] += esc_delta((uint32_t)e.y, bq) * __bfloat162float(v);
          }
          ++pe;
        }
        __syncwarp();
        if (lane == 0) mbar_arrive(empty0 + 8 * slot);
      }
    }
    mbar_arrive(cbar);
    __syncwarp();
    return;
  }

  // ---------------- consumers
  const int wr = warp / WSK, wk = warp % WSK;
  const int g = lane >> 2, t4 = lane & 3;
  const int q = lane >> 3;
  const int chi = q >> 1;
  int trow[MT];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) trow[mt] = TOKR >= 16 ? mt * 16 + (lane & 7) + 8 * (q & 1) : (lane & 7);
  float acc[NACC][MT][NT][4];
#pragma unroll
  for (int c = 0; c < NACC; ++c)
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) acc[c][mt][nt][0] = acc[c][mt][nt][1] = acc[c][mt][nt][2] = acc[c][mt][nt][3] = 0.f;

  for (int st = 0; st < nst; ++st) {
    const int slot = st % NSTAGE;
    mbar_wait(full0 + 8 * slot, (st / NSTAGE) & 1);
    const uint32_t s0 = sbase + slot * SST;
#pragma unroll
    for (int uu = 0; uu < UPW; ++uu) {
      const int ui = wk * UPW + uu;
      const uint32_t xt = s0 + ui * XU;
      const uint32_t wb = s0 + XBY + (warp * UPW + uu) * NT * TU;
      // 1) every shared-memory load of this unit first (weights of all tiles, x fragments of all 4 k-steps)
      uint4 lw[NT];
      uint2 cw[NT];
      uint32_t b[NT][8];
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(lw[nt].x), "=r"(lw[nt].y), "=r"(lw[nt].z), "=r"(lw[nt].w) : "r"(wb + nt * TU + lane * 16));
        asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(cw[nt].x), "=r"(cw[nt].y) : "r"(wb + nt * TU + 512 + lane * 8));
      }
      uint32_t a[4][MT][4];
#pragma unroll
      for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
          ldsm_x4((PK && trow[mt] >= M) ? zrow
                      : xt + trow[mt] * 128 + (((2 * j + chi) ^ ((ui * Mb + trow[mt]) & 7)) << 4),
                  a[j][mt][0], a[j][mt][1], a[j][mt][2], a[j][mt][3]);
      // the stage's shared memory is in registers now: hand the slot back before decoding and multiplying
      if (UPW == 1 && uu == 0) {
        __syncwarp();
        if (lane == 0) mbar_arrive(empty0 + 8 * slot);
      }
      // 2) decode
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        decode8(lw[nt].x, lw[nt].y, cw[nt].x, base4, &b[nt][0]);
        decode8(lw[nt].z, lw[nt].w, cw[nt].y, base4, &b[nt][4]);
      }
      // 3) tensor-core work: independent accumulators per k-step
#pragma unroll
      for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
          for (int nt = 0; nt < NT; ++nt)
            mma_bf16(acc[(uu * 4 + j) % NACC][mt][nt], a[j][mt][0], a[j][mt][1], a[j][mt][2], a[j][mt][3], b[nt][2 * j], b[nt][2 * j + 1]);
    }
    if (UPW > 1) {
      __syncwarp();
      if (lane == 0) mbar_arrive(empty0 + 8 * slot);
    }
  }

  // ---------------- epilogue: K-warps reduce through shared memory (the ring is free now)
  mbar_wait(cbar, 0);   // the escape warps read the ring's x tiles until they are done
  named_bar(1, NC);
#pragma unroll
  for (int mt = 0; mt < MT; ++mt)
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      const int row = (wr * NT + nt) * 8 + 2 * t4;
      const int tok = mt * 16 + g;
      float* r0 = red + (wk * TOKS + tok) * RP + row;
      float v[4];
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        v[e] = acc[0][mt][nt][e];
#pragma unroll
        for (int c = 1; c < NACC; ++c) v[e] += acc[c][mt][nt][e];
      }
      *reinterpret_cast<float2*>(r0) = make_float2(v[0], v[1]);
      *reinterpret_cast<float2*>(r0 + 8 * RP) = make_float2(v[2], v[3]);
    }
  named_bar(1, NC);
  constexpr int R4 = R / 4;
  for (int idx = tid; idx < R4 * M; idx += NC) {
    const int tt = idx / R4, row = (idx - tt * R4) * 4;
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int c = 0; c < NESC; ++c) {
      v.x += corr[c * CSZ + tt * CP + row];
      v.y += corr[c * CSZ + tt * CP + row + 1];
      v.z += corr[c * CSZ + tt * CP + row + 2];
      v.w += corr[c * CSZ + tt * CP + row + 3];
    }
#pragma unroll
    for (int w = 0; w < WSK; ++w) {
      const float4 p = *reinterpret_cast<const float4*>(red + (w * TOKS + tt) * RP + row);
      v.x += p.x; v.y += p.y; v.z += p.z; v.w += p.w;
    }
    OutT* o = out + (size_t)tt * N + cta * R + row;
    if (ptab_s[0].y != 0)   // escape-balanced row order (unused here: entry 0 .y is 0)
      o = out + (size_t)tt * N + reinterpret_cast<const int*>(ptab_s + ptab_s[0].y)[row];
    __nv_bfloat162 lo = __floats2bfloat162_rn(v.x, v.y), hi = __floats2bfloat162_rn(v.z, v.w);
    uint2 pk;
    pk.x = *reinterpret_cast<uint32_t*>(&lo);
    pk.y = *reinterpret_cast<uint32_t*>(&hi);
    *reinterpret_cast<uint2*>(o) = pk;
  }
}

template <int MT, int TOKR, int NT, int NWR, int WSK, int UPW, int NSTAGE, bool COMP, bool HL, int NACC, int CL, typename OutT>
static void launch_sk2(const at::Tensor& Ws, const at::Tensor& x, at::Tensor& out, const at::Tensor& ptab,
                       int64_t pmax, int64_t base4, int M, int N, int K, int64_t dg, unsigned long long* dbg) {
  constexpr int NW = NWR * WSK;
  constexpr int R = NWR * NT * 8;
  constexpr int UPS = WSK * UPW;
  constexpr int TU = COMP ? 768 : (HL ? 2048 : 1024);
  constexpr int WBY = NW * UPW * NT * TU;
  constexpr int XBY = UPS * TOKR * 128;
  constexpr int SST = ((XBY + WBY) + 1023) & ~1023;
  constexpr int TOKS = 16 * MT;
  constexpr int RP = R + ((40 - (R % 32)) % 32);
  constexpr int CP = R + 1;
  constexpr int NESC = COMP ? (NSTAGE >= 4 ? 4 : NSTAGE) : 1;
  const size_t smem = 1024 + (size_t)NSTAGE * SST + 16 * NSTAGE + 32 + (size_t)NESC * ((TOKS * CP + 3) & ~3) * 4 +
                      (CL > 1 ? (size_t)(CL - 1) * WSK * TOKS * RP * 4 : 0) + (size_t)pmax * 8 + 128;
  auto go = [&](auto pkc) {
    constexpr bool PK = decltype(pkc)::value;
    auto kern = sk2_kernel<MT, TOKR, NT, NWR, WSK, UPW, NSTAGE, COMP, HL, NACC, CL, OutT, PK>;
    static bool attr_done = false;
    if (!attr_done) {
      int dev = 0, optin = 0;
      cudaGetDevice(&dev);
      cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
      cudaFuncAttributes fa;
      cudaFuncGetAttributes(&fa, kern);
      cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, optin - (int)fa.sharedSizeBytes);
      attr_done = true;
    }
    CUtensorMap xm = make_map_x3d(x.data_ptr(), (uint64_t)M, (uint64_t)K, PK ? (uint32_t)M : (uint32_t)TOKR, UPS);
    const uint8_t* wsp = reinterpret_cast<const uint8_t*>(Ws.data_ptr());
    const __nv_bfloat16* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
    OutT* op = reinterpret_cast<OutT*>(out.data_ptr());
    const int2* tp = reinterpret_cast<const int2*>(ptab.data_ptr());
    {
      kern<<<N / R, (NW + 1 + NESC) * 32, smem, at::cuda::getCurrentCUDAStream()>>>(xm, wsp, xp, op, tp, (int)pmax,
                                                                               (uint32_t)base4, M, N, K, (int)dg, dbg);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
  };
  if (TOKR == 8 || M < TOKR) go(std::true_type{}); else go(std::false_type{});
}

void sk2(at::Tensor Ws, at::Tensor x, at::Tensor out, at::Tensor ptab, int64_t pmax, int64_t base4,
         int64_t M, int64_t N, int64_t K, int64_t cfg, int64_t tokr, int64_t dg, at::Tensor dbgt) {
  unsigned long long* dbg = dbgt.numel() >= 8192 + 3 * 1024 ? reinterpret_cast<unsigned long long*>(dbgt.data_ptr()) : nullptr;
  if (cfg == 0) { launch_sk2<1, 8, 4, 1, 4, 1, 4, true, false, 2, 1, __nv_bfloat16>(Ws, x, out, ptab, pmax, base4, M, N, K, dg, dbg); return; }
  if (cfg == 1) { launch_sk2<1, 16, 2, 2, 1, 4, 3, true, false, 2, 1, __nv_bfloat16>(Ws, x, out, ptab, pmax, base4, M, N, K, dg, dbg); return; }
  if (cfg == 2) { launch_sk2<2, 32, 2, 2, 2, 2, 3, true, false, 1, 1, __nv_bfloat16>(Ws, x, out, ptab, pmax, base4, M, N, K, dg, dbg); return; }
  if (cfg == 3) { launch_sk2<1, 8, 1, 1, 8, 2, 4, true, false, 2, 1, __nv_bfloat16>(Ws, x, out, ptab, pmax, base4, M, N, K, dg, dbg); return; }
  TORCH_CHECK(false, "sk2: no config");
}
"""
SK2_CPP = r"""#include <torch/extension.h>
void sk2(torch::Tensor Ws, torch::Tensor x, torch::Tensor out, torch::Tensor ptab, int64_t pmax, int64_t base4,
         int64_t M, int64_t N, int64_t K, int64_t cfg, int64_t tokr, int64_t dg, torch::Tensor dbgt);
"""
# (layer, tokens rounded up to 8 / 16 / 32) -> (config id in SK2_SRC's dispatch, rows streamed, R, NT, NWR, WSK, UPW)
SK2_CONFIGS = {
    ('o', 8): (0, 8192, 32, 4, 1, 4, 1),
    ('o', 16): (1, 8192, 32, 2, 2, 1, 4),
    ('o', 32): (2, 8192, 32, 2, 2, 2, 2),
    ('unpooler', 8): (3, 1024, 8, 1, 1, 8, 2),
}


def sk2_tokr(m):
    return 8 if m <= 8 else 16 if m <= 16 else 32


def sk2_tileunits(w):
    """W [N, K] -> [N/8, K/64, 32 lanes, 16] in mma.m16n8k16 B-fragment order: lane (g, t) holds row g and, for each
    k-step j of the 64-k unit, k = 16j + 2t, 2t+1, 2t+8, 2t+9."""
    n, k = w.shape
    t = w.view(n // 8, 8, k // 64, 4, 2, 4, 2)          # [tile, g, unit, j, h, t, p]: k = 64u + 16j + 8h + 2t + p
    return t.permute(0, 2, 1, 5, 3, 4, 6).reshape(n // 8, k // 64, 32, 16)


def sk2_compress(w):
    """12-bit packing of BF16 W [N, K] into B-fragment tile-units [N/8, K/64, 768] (512 B low bytes, lane-major, then
    256 B of 4-bit codes) + the escapes (row, k, original bits) the kernel corrects exactly; None if unsuitable."""
    n, k = w.shape
    tu = sk2_tileunits(w)
    bits = tu.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    hi, low = bits >> 8, bits & 0xFF
    e71, sign = hi & 0x7F, hi >> 7
    base, o = _exponent_window(e71)
    code = (sign << 3) | o
    esc = _escapes(e71, base)
    if int(esc.sum()) > n * k // MAX_ESCAPE_DENOMINATOR:
        return None
    T, U = n // 8, k // 64
    c8 = code.to(torch.uint8)
    w0 = c8[..., 0:4] | (c8[..., 4:8] << 4)
    w1 = c8[..., 8:12] | (c8[..., 12:16] << 4)
    codes = torch.cat([w0, w1], dim=-1)                  # [T, U, 32, 8]
    packed = torch.cat([low.to(torch.uint8).reshape(T, U, 512), codes.reshape(T, U, 256)], dim=-1).contiguous()
    idx = esc.nonzero()                                   # [E, 4]: tile, unit, lane, v
    dec_bits = ((((sign << 7) | (base + o)) << 8) | low)[esc]
    wdec = dec_bits.to(torch.int16).view(torch.bfloat16).float()
    wtrue = tu[esc].float()
    if not bool(((wdec + (wtrue - wdec)) == wtrue).all()):
        return None
    lane, v = idx[:, 2], idx[:, 3]
    rows = idx[:, 0] * 8 + (lane >> 2)
    cols = idx[:, 1] * 64 + 16 * (v >> 2) + 8 * ((v >> 1) & 1) + 2 * (lane & 3) + (v & 1)
    wbits = (tu[esc].contiguous().view(torch.int16).to(torch.int32) & 0xFFFF).contiguous()
    return {"packed": packed, "base4": base * BASE4_REPLICATE, "rows": rows, "cols": cols, "wbits": wbits}


def sk2_stream(tub, n_rows, R, NT, NWR, WSK, UPW):
    """Stage-major stream [stage][cta][warp][unit][tile][bytes] for the first n_rows rows."""
    dev = tub.device
    U = tub.shape[1]
    ups = WSK * UPW
    ar = lambda v: torch.arange(v, device=dev)
    s = ar(U // ups).view(-1, 1, 1, 1, 1)
    c = ar(n_rows // R).view(1, -1, 1, 1, 1)
    w = ar(NWR * WSK).view(1, 1, -1, 1, 1)
    uu = ar(UPW).view(1, 1, 1, -1, 1)
    nt = ar(NT).view(1, 1, 1, 1, -1)
    tile = c * (R // 8) + (w // WSK) * NT + nt
    unit = s * ups + (w % WSK) * UPW + uu
    return tub[tile, unit].contiguous()


def sk2_table(comp, n_rows, R):
    """Per-CTA escape table int2 [ncta][pmax]: entry 0 = (count, 0); entries ((row_local << 16) | k, the escaped weight's
    original BF16 bits), in k order (the kernel walks K once) and forms the exact correction itself."""
    dev = comp["rows"].device
    rows, cols, wbits = comp["rows"], comp["cols"], comp["wbits"]
    keep = rows < n_rows
    rows, cols, wbits = rows[keep], cols[keep], wbits[keep]
    ncta = n_rows // R
    cta = rows // R
    counts = torch.bincount(cta, minlength=ncta)
    pmax = int(counts.max().item()) + 1 if rows.numel() else 1
    pmax += pmax % 2
    order = torch.argsort(cta.long() * 65536 + cols.long())
    cta, rows, cols, wbits = cta[order], rows[order], cols[order], wbits[order]
    start = torch.zeros(ncta + 1, dtype=torch.long, device=dev)
    start[1:] = torch.cumsum(counts, 0)
    slot = torch.arange(cta.numel(), device=dev) - start[cta] + 1
    tab = torch.zeros(ncta, pmax, 2, dtype=torch.int32, device=dev)
    tab[:, 0, 0] = counts.to(torch.int32)
    tab[cta, slot, 0] = (((rows % R) << 16) | cols).to(torch.int32)
    tab[cta, slot, 1] = wbits.to(torch.int32)
    return tab.contiguous(), pmax


def sk2_prepare(weights):
    out, comp = {}, {}
    for key, (ci, n_rows, R, NT, NWR, WSK, UPW) in SK2_CONFIGS.items():
        layer = key[0]
        if layer not in comp:
            comp[layer] = sk2_compress(weights[layer].contiguous())
        cp = comp[layer]
        if cp is None:
            continue
        tab, pmax = sk2_table(cp, n_rows, R)
        out[key] = (ci, sk2_stream(cp["packed"], n_rows, R, NT, NWR, WSK, UPW), tab, pmax, cp["base4"], n_rows)
    return out


# ---------------------------------------------------------------------------------------------------------------------
# v18s: o at m = 8 (12-bit GEMV, in-CTA FP32 reduce)  [alygg77, Apache-2.0]
# ---------------------------------------------------------------------------------------------------------------------
V18S_SRC = r"""
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <algorithm>
#include <type_traits>
#include <cooperative_groups.h>

#define SM3D __device__ __forceinline__

SM3D int4 v18s_ldw(const int4* p) {
  int4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.s32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}

SM3D uint4 v18s_ldx(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}

SM3D uint32_t v18s_lde(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}

SM3D uint32_t v18s_prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s));
  return d;
}

SM3D void v18s_mma(float (&c)[4], const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// 8 weights of one k16 step: low bytes in L0 (values 0-3) and L1 (values 4-7), 4-bit codes in C.
SM3D void v18s_dec(uint32_t L0, uint32_t L1, uint32_t C, uint32_t T0, uint32_t T1, uint32_t* a) {
  const uint32_t cm = C & 0x77777777u;
  const uint32_t hlo = v18s_prmt(T0, T1, cm);
  const uint32_t hhi = v18s_prmt(T0, T1, cm >> 16);
  a[0] = v18s_prmt(L0, hlo, 0x5140u) | ((C << 12) & 0x80008000u);
  a[1] = v18s_prmt(L0, hlo, 0x7362u) | ((C << 8) & 0x80008000u);
  a[2] = v18s_prmt(L1, hhi, 0x5140u) | ((C << 4) & 0x80008000u);
  a[3] = v18s_prmt(L1, hhi, 0x7362u) | (C & 0x80008000u);
}













SM3D void v18s_add4(float4& a, const float4& b) { a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w; }

SM3D void v18s_store(__nv_bfloat16* p, float v) { *p = __float2bfloat16_rn(v); }
SM3D void v18s_store(float* p, float v) { *p = v; }

template <int FMT> struct Sm3Fmt;
template <> struct Sm3Fmt<0> { static constexpr int NL = 4, NA = 1; };
template <> struct Sm3Fmt<1> { static constexpr int NL = 3, NA = 1; };
template <> struct Sm3Fmt<2> { static constexpr int NL = 8, NA = 2; };
template <> struct Sm3Fmt<3> { static constexpr int NL = 6, NA = 2; };

template <int FMT>
SM3D void v18s_decode(const int4 (&w)[Sm3Fmt<FMT>::NL], uint32_t (&A)[Sm3Fmt<FMT>::NA * 16], uint32_t T0, uint32_t T1,
                   uint32_t U0, uint32_t U1) {
  if constexpr (FMT == 0 || FMT == 2) {
#pragma unroll
    for (int l = 0; l < Sm3Fmt<FMT>::NL; ++l) {
      A[4 * l + 0] = (uint32_t)w[l].x;
      A[4 * l + 1] = (uint32_t)w[l].y;
      A[4 * l + 2] = (uint32_t)w[l].z;
      A[4 * l + 3] = (uint32_t)w[l].w;
    }
  } else {
#pragma unroll
    for (int h = 0; h < Sm3Fmt<FMT>::NA; ++h) {
      const int4* u = w + 3 * h;
      const uint32_t t0 = h ? U0 : T0, t1 = h ? U1 : T1;
      v18s_dec(u[0].x, u[0].y, u[2].x, t0, t1, A + 16 * h + 0);
      v18s_dec(u[0].z, u[0].w, u[2].y, t0, t1, A + 16 * h + 4);
      v18s_dec(u[1].x, u[1].y, u[2].z, t0, t1, A + 16 * h + 8);
      v18s_dec(u[1].z, u[1].w, u[2].w, t0, t1, A + 16 * h + 12);
    }
  }
}

// Escape entry: seq << 18 | lane << 13 | register << 8 | half << 7 | 7-bit XOR of the high byte's exponent bits.
template <int NR>
SM3D void v18s_patch(uint32_t (&A)[NR], uint32_t e) {
  const uint32_t reg = (e >> 8) & 31u;
  const uint32_t xr = (e & 0x7Fu) << (8 + ((e >> 7) & 1u) * 16);
#pragma unroll
  for (int r = 0; r < NR; ++r)
    if (reg == (uint32_t)r) A[r] ^= xr;
}

// Adjacent lanes read adjacent float4 slots, with each lane summing that slot's split-K partials.
template <class Emit>
SM3D void v18s_reduce(const float4* src, int NI, int P, int PSTR, int tid, int nt, Emit emit) {
  for (int idx = tid; idx < NI; idx += nt) {
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int p = 0; p < P; ++p) v18s_add4(v, src[(size_t)p * PSTR + idx]);
    emit(idx, v);
  }
}

// One CTA = WR x RT 16-row tiles (MT n8 token tiles) over a 1/S K slice, WK warps splitting K, ST k-units in flight.
// Weights stream as 12-bit codes (low byte + sign / 3-bit exponent offset, decoded with PRMT against a per-layer table);
// a warp's <= 32 escapes (exponent outside the window) are XOR-patched into the decoded A fragment in stream order.
// Built for FMT 1 (12-bit BF16), MT 1, RT 1, ST 2, RED 0 (in-CTA FP32 reduce), OPT 6 (x loaded at use, no order points).
template <int FMT, int MT, int RT, int ST, int RED, int DIAG, int NTMAX, int CM, int CN, int CK, int CWR, int CWK, int CKU, int CS, int OPT>
__global__ void __launch_bounds__(NTMAX) v18s_gemv(
    const int4* __restrict__ wp, const __nv_bfloat16* __restrict__ x, void* __restrict__ outp,
    const uint32_t* __restrict__ esc, int m_arg, int N_arg, int K_arg, int WR_arg, int WK_arg, int KU_arg, uint32_t T0, uint32_t T1,
    uint32_t U0, uint32_t U1) {
  static_assert(FMT == 1 && RED == 0 && DIAG == 0 && OPT == 6 && ST == 2, "v18s: the built instance only");
  const int m = CM ? CM : m_arg;
  const int N = CN ? CN : N_arg, K = CK ? CK : K_arg;
  const int WR = CWR ? CWR : WR_arg, WK = CWK ? CWK : WK_arg, KU = CKU ? CKU : KU_arg;
  constexpr int NL = Sm3Fmt<FMT>::NL, NA = Sm3Fmt<FMT>::NA;
  __nv_bfloat16* out = reinterpret_cast<__nv_bfloat16*>(outp);
  extern __shared__ __align__(16) unsigned char smem[];
  __shared__ __align__(8) uint64_t s_bar;   // (cluster-reduce variants only; kept: it sizes the static smem)
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, nt = CWR ? CWR * CWK * 32 : blockDim.x;
  const int NW = WR * WK, wr = warp % WR, wk = warp / WR;
  const int S = CS ? CS : gridDim.y;
  const int GX = CN ? CN / (WR * RT * 16) : gridDim.x;
  const int G = GX * S * NW;
  const int gw = (blockIdx.y * GX + blockIdx.x) * NW + warp;
  const int rt0 = (blockIdx.x * WR + wr) * RT;
  const int c0 = (blockIdx.y * WK + wk) * KU;
  (void)rt0; (void)s_bar;
  const uint32_t my_e = v18s_lde(esc + (size_t)gw * 32 + lane);   // this warp's escape list, one entry per lane

  const int4* wq = wp + (size_t)gw * (RT * NL * 32) + lane;
  const size_t sstride = (size_t)G * (RT * NL * 32);
  const __nv_bfloat16* x0 = x + (size_t)c0 * 64 + (lane & 3) * 16;

  int4 w[ST][RT][NL];
  auto load = [&](int slot, int s) {
#pragma unroll
    for (int j = 0; j < RT; ++j)
#pragma unroll
      for (int l = 0; l < NL; ++l) w[slot][j][l] = v18s_ldw(wq + (size_t)s * sstride + (j * NL + l) * 32);
  };
#pragma unroll
  for (int s = 0; s < ST; ++s) load(s, s);

  float acc[NA][RT][MT][4];
#pragma unroll
  for (int h = 0; h < NA; ++h)
#pragma unroll
    for (int j = 0; j < RT; ++j)
#pragma unroll
      for (int n = 0; n < MT; ++n)
#pragma unroll
        for (int c = 0; c < 4; ++c) acc[h][j][n][c] = 0.f;
  uint32_t nxt = 0xFFFFFFFFu;
  int ep = 0;
  nxt = __shfl_sync(0xffffffffu, my_e, 0);

#pragma unroll 1
  for (int i = 0; i < KU; i += ST) {
#pragma unroll
    for (int s = 0; s < ST; ++s) {
      const int si = i + s;
      uint32_t b[MT][8];
#pragma unroll
      for (int n = 0; n < MT; ++n) {
        const __nv_bfloat16* xp = x0 + (size_t)min(n * 8 + (lane >> 2), m - 1) * K + si * 64;
        uint4 u = v18s_ldx(xp), v = v18s_ldx(xp + 8);
        b[n][0]=u.x; b[n][1]=u.y; b[n][2]=u.z; b[n][3]=u.w;
        b[n][4]=v.x; b[n][5]=v.y; b[n][6]=v.z; b[n][7]=v.w;
      }
      uint32_t A[RT][NA * 16];
#pragma unroll
      for (int j = 0; j < RT; ++j) v18s_decode<FMT>(w[s][j], A[j], T0, T1, U0, U1);
      if (si + ST < KU) load(s, si + ST);
#pragma unroll
      for (int j = 0; j < RT; ++j) {
        const uint32_t useq = (uint32_t)(si * RT + j);
        if ((nxt >> 18) == useq) {
          do {
            if (lane == (int)((nxt >> 13) & 31u)) v18s_patch<NA * 16>(A[j], nxt);
            ++ep;
            nxt = ep < 32 ? __shfl_sync(0xffffffffu, my_e, ep) : 0xFFFFFFFFu;
          } while ((nxt >> 18) == useq);
        }
      }
#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int n = 0; n < MT; ++n)
#pragma unroll
          for (int q = 0; q < 4; ++q) v18s_mma(acc[0][j][n], A[j] + 4 * q, b[n][2 * q], b[n][2 * q + 1]);
    }
  }

  float r[RT][MT][4];
#pragma unroll
  for (int j = 0; j < RT; ++j)
#pragma unroll
    for (int n = 0; n < MT; ++n)
#pragma unroll
      for (int c = 0; c < 4; ++c) r[j][n][c] = acc[0][j][n][c];
  const int RB = WR * RT * 16;
  const int row0 = blockIdx.x * RB;
  // split-K partials of the WK warps: [warp][tile][n][lane] float4 in smem, then a fixed-order FP32 sum per slot
  auto emit_full = [&](int idx, float4 v) {
    const int ln = idx & 31, rest = idx >> 5, n = rest % MT, tile = rest / MT;
    const float vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const int tok = n * 8 + 2 * (ln & 3) + (c & 1);
      const int row = row0 + tile * 16 + (ln >> 2) + 8 * (c >> 1);
      if (tok < m) v18s_store(out + (size_t)tok * N + row, vv[c]);
    }
  };
  float4* part = reinterpret_cast<float4*>(smem);
  const int NI = WR * RT * MT * 32;
#pragma unroll
  for (int j = 0; j < RT; ++j)
#pragma unroll
    for (int n = 0; n < MT; ++n)
      part[((size_t)warp * RT * MT + j * MT + n) * 32 + lane] = make_float4(r[j][n][0], r[j][n][1], r[j][n][2], r[j][n][3]);
  __syncthreads();
  v18s_reduce(part, NI, WK, NI, tid, nt, [&](int idx, float4 v) { emit_full(idx, v); });
}

template <int FMT, int MT, int RT, int ST, int RED, int DIAG, int NTMAX, int CM, int CN, int CK, int CWR, int CWK, int CKU, int CS, int OPT>
static int v18s_launch_t(int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
                       int S, int64_t t01, int64_t u01, int64_t stream, int query) {
  auto kern = v18s_gemv<FMT, MT, RT, ST, RED, DIAG, NTMAX, CM, CN, CK, CWR, CWK, CKU, CS, OPT>;
  if ((CN && N != CN) || (CK && K != CK) || (CWR && WR != CWR) || (CWK && WK != CWK) || (CKU && KU != CKU) || (CS && S != CS))
    return -12;
  const int NW = WR * WK, nt = NW * 32, RB = WR * RT * 16;
  if (nt > NTMAX || N % RB || (int64_t)S * WK * KU * 64 != K || KU % ST || m < 1 || m > MT * 8) return -1;
  const size_t sm = WK > 1 ? (size_t)NW * RT * MT * 512 : 0;   // the split-K partials
  static int max_dyn = -1;
  if (max_dyn < 0) {
    int dev = 0, optin = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
    cudaFuncAttributes fa;
    cudaFuncGetAttributes(&fa, kern);
    max_dyn = optin - (int)fa.sharedSizeBytes;
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, max_dyn);
  }
  cudaLaunchConfig_t lc = {};
  lc.gridDim = dim3(N / RB, S, 1);
  lc.blockDim = dim3(nt, 1, 1);
  lc.dynamicSmemBytes = sm;
  lc.stream = (cudaStream_t)stream;
  cudaLaunchKernelEx(&lc, kern, reinterpret_cast<const int4*>(wp), reinterpret_cast<const __nv_bfloat16*>(x),
                     reinterpret_cast<void*>(out), reinterpret_cast<const uint32_t*>(esc), m, N, K, WR, WK, KU,
                     (uint32_t)(t01 & 0xffffffff), (uint32_t)((uint64_t)t01 >> 32), (uint32_t)(u01 & 0xffffffff),
                     (uint32_t)((uint64_t)u01 >> 32));
  return cudaGetLastError() == cudaSuccess ? 0 : -8;
}

int v18s_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
              int S, int64_t t01, int64_t u01, int64_t stream, int query) {
  switch (inst) {
    case 0: return v18s_launch_t<1, 1, 1, 2, 0, 0, 256, 0, 8192, 1024, 1, 8, 2, 1, 6>(wp, x, out, esc, m, N, K, WR, WK, KU, S, t01, u01, stream, query);
    default: return -99;
  }
}

"""
V18S_CPP = r"""
#include <pybind11/pybind11.h>
#include <stdint.h>
int v18s_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
              int S, int64_t t01, int64_t u01, int64_t stream, int query);
"""
V18S_SIGN_POS = (3, 19, 7, 23, 11, 27, 15, 31)
V18S_ESC_CAP = 32
V18S_GEOM = (1, 8, 2, 1)   # (WR, WK, KU, S): 1 row-tile warp, 8 K warps, 2 k-chunks per warp, no cluster split
V18S_RT = 1                # 16-row tiles per warp


def v18s_units(w):
    n, k = w.shape
    bits = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    v = bits.view(n // 16, 2, 8, k // 64, 4, 4, 2, 2).permute(0, 3, 2, 4, 5, 6, 1, 7)
    return v.reshape(n // 16, k // 64, 32, 32)


def v18s_c12_bytes(v):
    r, c = v.shape[:2]
    dev = v.device
    lo = v & 0xFF
    sign = v >> 15
    eh = (v >> 8) & 0x7F
    hist = torch.bincount(eh.flatten(), minlength=128).cpu()
    window = torch.stack([hist[b:b + 8].sum() for b in range(121)])
    base = int(window.argmax())
    d = eh - base
    inwin = (d >= 0) & (d < 8)
    d = torch.where(inwin, d, torch.zeros_like(d))
    nib = (torch.arange(8, device=dev) * 4).long()
    pos = torch.tensor(V18S_SIGN_POS, device=dev).long()
    code = ((d.view(r, c, 32, 4, 8).long() << nib) + (sign.view(r, c, 32, 4, 8).long() << pos)).sum(-1)
    code = _i32(code).view(torch.uint8).view(r, c, 32, 16)
    lo8 = lo.to(torch.uint8)
    data = torch.stack([lo8[..., :16], lo8[..., 16:], code], dim=2).reshape(r, c, 1536).contiguous()
    er, ec, el, ev = (~inwin).nonzero().unbind(1)
    xor7 = eh[er, ec, el, ev] ^ base
    return data, base, (er, ec, el, ev, xor7)


def v18s_c12_unpack(data, base, esc):
    r, c = data.shape[:2]
    dev = data.device
    p = data.view(r, c, 3, 32, 16)
    lo = torch.cat([p[:, :, 0], p[:, :, 1]], dim=-1).to(torch.int32)
    code = p[:, :, 2].contiguous().view(torch.int32).view(r, c, 32, 4).long() & 0xFFFFFFFF
    nib = (torch.arange(8, device=dev) * 4).long()
    pos = torch.tensor(V18S_SIGN_POS, device=dev).long()
    d = ((code[..., None] >> nib) & 7).reshape(r, c, 32, 32)
    sg = ((code[..., None] >> pos) & 1).reshape(r, c, 32, 32)
    val = ((sg << 15) | ((base + d) << 8)).to(torch.int32) | lo
    er, ec, el, ev, xor7 = esc
    val[er, ec, el, ev] ^= (xor7 << 8).to(torch.int32)
    return val


def v18s_table(base):
    t0 = base | (base + 1) << 8 | (base + 2) << 16 | (base + 3) << 24
    t1 = (base + 4) | (base + 5) << 8 | (base + 6) << 16 | (base + 7) << 24
    v = t0 | t1 << 32
    return v - 2**64 if v >= 2**63 else v


def v18s_stream(w):
    """12-bit pack of w + its per-warp stream and escape lists (<= V18S_ESC_CAP per warp), or None."""
    v = v18s_units(w)
    data, base, esc = v18s_c12_bytes(v)
    if not torch.equal(v18s_c12_unpack(data, base, esc), v):
        return None
    wr, wk, ku, s = V18S_GEOM
    rt = V18S_RT
    R, Cc, B = data.shape
    if R % (wr * rt) or Cc != s * wk * ku:
        return None
    gx = R // (wr * rt)
    nw, G = wr * wk, gx * s * wr * wk
    dev = data.device
    si = torch.arange(ku, device=dev).view(ku, 1, 1)
    gw = torch.arange(G, device=dev).view(1, G, 1)
    j = torch.arange(rt, device=dev).view(1, 1, rt)
    cta, warp = gw // nw, gw % nw
    by, bx = cta // gx, cta % gx
    wri, wki = warp % wr, warp // wr
    tile = (bx * wr + wri) * rt + j
    chunk = (by * wk + wki) * ku + si
    wp = data.view(R * Cc, B)[(tile * Cc + chunk).reshape(-1)].contiguous().view(-1)
    escs = torch.full((G, V18S_ESC_CAP), -1, dtype=torch.int32, device=dev)
    er, ec, el, ev, x7 = esc
    if er.numel():
        bx_e, rem = er // (wr * rt), er % (wr * rt)
        wr_e, j_e = rem // rt, rem % rt
        by_e, rem2 = ec // (wk * ku), ec % (wk * ku)
        wk_e, s_e = rem2 // ku, rem2 % ku
        g_e = (by_e * gx + bx_e) * nw + wk_e * wr + wr_e
        seq = s_e * rt + j_e
        if int(seq.max()) >= (1 << 14) - 1:
            return None
        if int(torch.bincount(g_e, minlength=G).max()) > V18S_ESC_CAP:
            return None
        order = torch.argsort(g_e * (1 << 14) + seq)
        g_s, seq_s = g_e[order], seq[order]
        rank = torch.arange(len(g_s), device=dev) - torch.searchsorted(g_s, g_s)
        reg = ev[order] // 2
        entry = (seq_s.long() << 18) | (el[order].long() << 13) | (reg.long() << 8) | (
            (ev[order] % 2).long() << 7) | x7[order].long()
        escs[g_s, rank] = _i32(entry)
    return {"wp": wp, "esc": escs, "t01": v18s_table(base)}


def v18s_launch(ext, sp, x, out, n):
    wr, wk, ku, s = V18S_GEOM
    m, k = x.shape
    return ext.v18s_launch(0, sp["wp"].data_ptr(), x.data_ptr(), out.data_ptr(), sp["esc"].data_ptr(), m, n, k,
                           wr, wk, ku, s, sp["t01"], 0, torch.cuda.current_stream().cuda_stream, 0)


def v18s_verified(ext, sp, w):
    """One-hot rows must reproduce W exactly, random m 1 / 4 / 8 inputs must match an FP64 reference."""
    n, k = w.shape
    dev = w.device
    got = torch.empty(k // 8, 8, n, dtype=torch.bfloat16, device=dev)
    eye = torch.eye(k, dtype=torch.bfloat16, device=dev).view(k // 8, 8, k)
    for i in range(k // 8):
        if v18s_launch(ext, sp, eye[i], got[i], n) != 0:
            return False
    if not torch.equal(got.view(k, n), w.t()):
        return False
    gen = torch.Generator(device=dev).manual_seed(11)
    for m in (1, 4, 8):
        x = torch.randn((m, k), generator=gen, device=dev)
        x[m - 1].zero_()
        x[m - 1, (11 * 131 + m) % k] = 16.0
        x = x.to(torch.bfloat16)
        ref = (x.double() @ w.double().T).to(torch.bfloat16).double()
        out = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
        if v18s_launch(ext, sp, x, out, n) != 0:
            return False
        diff = out.double() - ref
        rows = diff.norm(dim=1) / torch.maximum(ref.norm(dim=1), 0.1 * ref.norm(dim=1).mean())
        if not bool(torch.isfinite(out).all()) or float(diff.norm() / ref.norm()) > 1e-2 / 4 or \
                float(rows.max()) > 1e-2 or float(rows[m - 1]) > 2.5e-4:
            return False
    return True


# ---------------------------------------------------------------------------------------------------------------------
# rr_small: the router at m 2..8 (BF16 hi + lo, FP32 mma accumulation, DSMEM FP32 cluster reduce)  [NathenFernandes, MIT]
# ---------------------------------------------------------------------------------------------------------------------
RR_SRC = r"""
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#define RD __device__ __forceinline__
RD uint32_t rr_smem(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
RD void rr_init(uint32_t b, int n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(b),"r"(n):"memory"); }
RD void rr_expect(uint32_t b, int n) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(b),"r"(n):"memory"); }
RD void rr_wait(uint32_t b, int ph) {
  asm volatile("{ .reg .pred p; wait: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1; @!p bra wait; }" ::"r"(b),"r"(ph):"memory");
}
RD uint32_t rr_map(uint32_t a, int r) { uint32_t b; asm("mapa.shared::cluster.u32 %0, %1, %2;":"=r"(b):"r"(a),"r"(r));return b; }
RD void rr_push(uint32_t d, float4 v, uint32_t b) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1,%2,%3,%4}, [%5];" ::"r"(d),"f"(v.x),"f"(v.y),"f"(v.z),"f"(v.w),"r"(b):"memory");
}
RD void rr_add(float4& a,float4 b) { a.x+=b.x;a.y+=b.y;a.z+=b.z;a.w+=b.w; }

template<int MT,int S,int WK>
__global__ __launch_bounds__(WK*32) void rr_small_kernel(const int4* wp,const __nv_bfloat16* x,float* out,int m) {
  constexpr int KU=128/S/WK, NI=MT*32;
  const int tid=threadIdx.x,lane=tid&31,warp=tid>>5,rank=blockIdx.x%S,row=blockIdx.x/S*16;
  const int gw=(rank*16+row/16)*WK+warp;
  extern __shared__ __align__(16) unsigned char sm[];
  float4* recv=(float4*)sm;
  float4* part=recv+S*NI;
  const uint32_t rb=rr_smem(sm+(S+WK)*NI*16);
  int4 w[KU][8];uint4 xx[KU][MT][2];
#pragma unroll
  for(int k=0;k<KU;k++) {
#pragma unroll
    for(int j=0;j<8;j++) {
      const int4* p=wp+((k*(16*S*WK)+gw)*8+j)*32+lane;
      asm volatile("ld.global.nc.L1::no_allocate.v4.s32 {%0,%1,%2,%3}, [%4];":"=r"(w[k][j].x),"=r"(w[k][j].y),"=r"(w[k][j].z),"=r"(w[k][j].w):"l"(p));
    }
#pragma unroll
    for(int n=0;n<MT;n++) {
      const __nv_bfloat16* p=x+min(n*8+(lane>>2),m-1)*8192+((rank*WK+warp)*KU+k)*64+(lane&3)*16;
#pragma unroll
      for(int h=0;h<2;h++) asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];":"=r"(xx[k][n][h].x),"=r"(xx[k][n][h].y),"=r"(xx[k][n][h].z),"=r"(xx[k][n][h].w):"l"(p+h*8));
    }
  }
  if(rank==0 && tid==0) {rr_init(rb,1);asm volatile("fence.proxy.async.shared::cta;" :::"memory");}
  if(rank==0 && warp==0) __syncwarp();
  if(rank==0 && tid==0) {rr_expect(rb,(S-1)*NI*16);asm volatile("fence.mbarrier_init.release.cluster;" :::"memory");}
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" :::"memory");
  float c[2][MT][4]={};
#pragma unroll
  for(int k=0;k<KU;k++) {
#pragma unroll
    for(int n=0;n<MT;n++) {
      uint32_t b[8]={xx[k][n][0].x,xx[k][n][0].y,xx[k][n][0].z,xx[k][n][0].w,xx[k][n][1].x,xx[k][n][1].y,xx[k][n][1].z,xx[k][n][1].w};
#pragma unroll
      for(int q=0;q<4;q++) {
#pragma unroll
        for(int h=0;h<2;h++) {
          const int4 a=w[k][q+h*4];
          asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                       :"+f"(c[h][n][0]),"+f"(c[h][n][1]),"+f"(c[h][n][2]),"+f"(c[h][n][3]):"r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(b[2*q]),"r"(b[2*q+1]));
        }
      }
    }
  }
#pragma unroll
  for(int n=0;n<MT;n++) part[warp*NI+n*32+lane]=make_float4(c[0][n][0]+c[1][n][0],c[0][n][1]+c[1][n][1],c[0][n][2]+c[1][n][2],c[0][n][3]+c[1][n][3]);
  __syncthreads();
  asm volatile("barrier.cluster.wait.acquire.aligned;" :::"memory");
  for(int v=tid;v<NI;v+=WK*32) {
    float4 sum=make_float4(0,0,0,0);
#pragma unroll
    for(int k=0;k<WK;k++) rr_add(sum,part[k*NI+v]);
    if(rank==0)recv[v]=sum;
    else rr_push(rr_map(rr_smem(recv+rank*NI+v),0),sum,rr_map(rb,0));
  }
  if(rank==0) {
    __syncthreads();rr_wait(rb,0);
    for(int v=tid;v<NI;v+=WK*32) {
      float4 sum=make_float4(0,0,0,0);
#pragma unroll
      for(int s=0;s<S;s++) rr_add(sum,recv[s*NI+v]);
      const int ln=v%32,tok=(v/32)*8+(ln&3)*2,wr=row+(ln>>2);
      if(tok<m){out[tok*256+wr]=sum.x;out[tok*256+wr+8]=sum.z;}
      if(tok+1<m){out[(tok+1)*256+wr]=sum.y;out[(tok+1)*256+wr+8]=sum.w;}
    }
  }
}

template<int MT,int S,int WK>
int rr_small_t(int64_t w,int64_t x,int64_t out,int m,int64_t stream) {
  auto fn=rr_small_kernel<MT,S,WK>;
  constexpr int bytes=(S+WK)*MT*512+16;
  static bool configured=false;
  if(!configured){cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes);cudaFuncSetAttribute(fn,cudaFuncAttributeNonPortableClusterSizeAllowed,1);configured=true;}
  cudaLaunchConfig_t cfg={};cfg.gridDim=dim3(16*S);cfg.blockDim=dim3(WK*32);cfg.dynamicSmemBytes=bytes;cfg.stream=(cudaStream_t)stream;
  cudaLaunchAttribute at;at.id=cudaLaunchAttributeClusterDimension;at.val.clusterDim={S,1,1};cfg.attrs=&at;cfg.numAttrs=1;
  return (int)cudaLaunchKernelEx(&cfg,fn,(const int4*)w,(const __nv_bfloat16*)x,(float*)out,m);
}
int rr_small(int64_t w,int64_t x,int64_t out,int m,int64_t stream) {
  if(m<=8)return rr_small_t<1,16,8>(w,x,out,m,stream);
  return -99;
}
"""
RR_CPP = r"""#include <pybind11/pybind11.h>
#include <stdint.h>
int rr_small(int64_t,int64_t,int64_t,int,int64_t);"""


def pack_small_router(w, s=16, wk=8):
    hi = w.to(torch.bfloat16)
    lo = (w - hi.float()).to(torch.bfloat16)

    def units(v):
        v = v.view(16, 2, 8, 128, 4, 4, 2, 2).permute(0, 3, 2, 4, 5, 6, 1, 7).reshape(16, 128, 32, 4, 8)
        return v.permute(0, 1, 3, 2, 4)
    data = torch.cat([units(hi), units(lo)], dim=2).contiguous()
    ku = 128 // s // wk
    return data.view(16, s, wk, ku, 8, 32, 8).permute(3, 1, 0, 2, 4, 5, 6).contiguous()


# ---------------------------------------------------------------------------------------------------------------------
# pr12 (m <= 32) and pm (m 65..213): 12-bit weights in the wgmma A-register order, TMA ring + RS-wgmma
# ---------------------------------------------------------------------------------------------------------------------
P7_SRC = r"""
// Escape corrections: dense [64 rows][T] f32 blocks folded by the escape warps for T <= PR12_DC_TMAX and S <= PR12_DC_SMAX
// (qkv S 3 at T 16 lost 0.14 us), and for S > 1 (PR12_DC3: token-lane row sums, one store per row); otherwise the MMA
// warps walk the row table.
#define PR12_DC_TMAX 16
#define PR12_DC_SMAX 2
#define PR12_DC3 1
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <stdint.h>
namespace OKC_NS {

__device__ __forceinline__ uint32_t su32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void pdl_wait(int pdlf) {
  asm volatile("{\n.reg .pred p;\nsetp.eq.s32 p, %0, 0;\n@p griddepcontrol.wait;\n}" :: "r"(pdlf & 2) : "memory");
}
__device__ __forceinline__ void pdl_trigger(int pdlf, int early) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.s32 p, %0, 0;\n@p griddepcontrol.launch_dependents;\n}"
               :: "r"(((pdlf & 4) != 0) == (early != 0) ? 1 : 0) : "memory");
}
__device__ __forceinline__ void mbar_init(uint32_t b, int c) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(b), "r"(c) : "memory"); }
__device__ __forceinline__ void mbar_wait(uint32_t b, int ph) {
  asm volatile("{\n.reg .pred P1;\nLW:\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n@P1 bra LD;\nbra LW;\nLD:\n}"
               :: "r"(b), "r"(ph) : "memory");
}
__device__ __forceinline__ void mbar_wait_cluster(uint32_t b, int ph) {   // acquire at cluster scope (st.async data)
  asm volatile("{\n.reg .pred P1;\nLWC:\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P1, [%0], %1;\n@P1 bra LDC;\nbra LWC;\nLDC:\n}"
               :: "r"(b), "r"(ph) : "memory");
}
__device__ __forceinline__ void mbar_arrive_tx(uint32_t b, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(b), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(b) : "memory"); }
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
__device__ __forceinline__ uint64_t pol_first() { uint64_t p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p; }
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int K> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(K) : "memory"); }
__device__ __forceinline__ uint64_t mkdesc(uint32_t saddr) {   // K-major, 128B swizzle, SBO 1024 B
  uint64_t d;
  asm("mov.b64 %0, {%1, %2};" : "=l"(d) : "r"(((saddr & 0x3FFFFu) >> 4) | 0x10000u), "r"(0x40000040u));
  return d;
}
__device__ __forceinline__ uint4 lds128(uint32_t a) {
  uint4 r;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "r"(a));
  return r;
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t r;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
  return r;
}
__device__ __forceinline__ uint4 dec12(uint32_t lo, uint32_t hi, uint32_t q) {
  const uint32_t he = (q & 0x87878787u) | 0x38383838u;
  const uint32_t ho = (__funnelshift_r(q, q, 4) & 0x87878787u) | 0x38383838u;
  return make_uint4(prmt(lo, he, 0x5140u), prmt(lo, he, 0x7362u), prmt(hi, ho, 0x5140u), prmt(hi, ho, 0x7362u));
}
__device__ __forceinline__ uint32_t mapa(uint32_t a, uint32_t rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank));
  return r;
}
__device__ __forceinline__ void st_async_v4(uint32_t raddr, float a, float b, float c, float d, uint32_t rbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
               :: "r"(raddr), "f"(a), "f"(b), "f"(c), "f"(d), "r"(rbar) : "memory");
}

template <int N> __device__ __forceinline__ void wgmma_rs(float* d, const uint4& a, uint64_t db);
template <> __device__ __forceinline__ void wgmma_rs<8>(float* d, const uint4& a, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0,%1,%2,%3}, {%4, %5, %6, %7}, %8, 1, 1, 1, 0;\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
    : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "l"(db));
}
template <> __device__ __forceinline__ void wgmma_rs<16>(float* d, const uint4& a, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8, %9, %10, %11}, %12, 1, 1, 1, 0;\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
    : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "l"(db));
}
template <> __device__ __forceinline__ void wgmma_rs<24>(float* d, const uint4& a, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11}, {%12, %13, %14, %15}, %16, 1, 1, 1, 0;\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11])
    : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "l"(db));
}
template <> __device__ __forceinline__ void wgmma_rs<32>(float* d, const uint4& a, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16, %17, %18, %19}, %20, 1, 1, 1, 0;\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
    : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "l"(db));
}
template <> __device__ __forceinline__ void wgmma_rs<96>(float* d, const uint4& a, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47}, {%48, %49, %50, %51}, %52, 1, 1, 1, 0;\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47])
    : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "l"(db));
}
template <> __device__ __forceinline__ void wgmma_rs<128>(float* d, const uint4& a, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, {%64, %65, %66, %67}, %68, 1, 1, 1, 0;\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
    : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "l"(db));
}


// pr12 (m <= 32): CTA = 64 output rows x a K slice (S slices form a cluster and reduce through DSMEM). Warp 4 lane 0
// streams the slice through an NSL-slot ring (each slot = KPC k-blocks of 12-bit codes in the wgmma A-register order by
// one bulk copy + the x tile by one 3D TMA box); warps 0-3 decode each k-block into A registers (dec12) and issue
// RS-wgmma m64nTk16 with B = x from the slot. Escapes decode as 2^-15; escape warps 5 / 6 compute their corrections
// x (2^p w) - x 2^-15 from global x, off the MMA critical path, into smem added at the end.
// T tokens (8 | T <= 32), S K slices (1..3), KPC k-blocks per ring slot, NSL slots, KBT = K / 64 (a compile-time trip
// count: a runtime one made ptxas serialize the wgmmas).
// smem (1024-aligned): ring [NSL][KPC x 6144 B W12 | KPC x T x 128 B x] | corr [64 rows][T] f32 | rcv (S > 1)
template <int T, int S, int KPC, int NSL, int KBT>
__global__ void __launch_bounds__(224, 1)
pr12_kernel(const uint8_t* __restrict__ wq, const int2* __restrict__ esc, const __grid_constant__ CUtensorMap xmap,
            const __nv_bfloat16* xg, int xstr, __nv_bfloat16* __restrict__ out, int m, int N, float oscale, int pdlf,
            int ncta_il) {
  constexpr int W12 = 6144, XB = T * 128, CW = KPC * W12, CX = KPC * XB, SL = CW + CX;
  // K slices: S 1 / 2 equal; S 3 (qkv_gate: 36 tiles x 3 = 108 CTAs) ranks 0, 1 take KS3 = ceil(KBT / 3) rounded up
  // to KPC k-blocks, rank 2 the rest. The ring loops run to the compile-time maximum NC with a uniform early exit.
  constexpr int KS3 = ((KBT + 2) / 3 + KPC - 1) / KPC * KPC;
  constexpr int KBS = S == 3 ? KS3 : KBT / S, NC = KBS / KPC;
  static_assert(T % 8 == 0 && T <= 32 && (S >= 1 && S <= 3) && NSL >= 2 && (CW % 1024) == 0 && (XB % 1024) == 0,
                "pr12 tiling");
  static_assert((S == 3 || KBT % S == 0) && KBS % KPC == 0 && (S != 3 || (KBT - 2 * KS3) % KPC == 0), "pr12 K split");
  // cluster reduction: rank o finalizes the rows of its owned warps (S 2: warps 2 o, 2 o + 1; S 3: rank 0 warps 0, 1,
  // rank 1 warp 2, rank 2 warp 3); every other rank pushes its partial of those warps into o's rcv slot [j][si]
  // (j = the warp's index among o's owned warps, si = the sender's index among the S - 1 other ranks)
  extern __shared__ uint8_t smo[];
  __shared__ __align__(8) uint64_t full[NSL], empty[NSL], rbar;
  // rowtab[64] u16 = first escape entry << 8 | count per row of the tile (filled by the escape warp)
  __shared__ __align__(16) int2 esl[16];
  const uint32_t base = (su32(smo) + 1023u) & ~1023u;
  const uint32_t corr_s = base + NSL * SL, rcv = corr_s + 128 * T * 4;
  const uint32_t dc_s = rcv + (S > 1 ? 2 * (S - 1) * 32 * (T / 2) * 4 : 0);   // dense corrections [64][T] f32
  float* cdn = reinterpret_cast<float*>(smo + (dc_s - su32(smo)));
  constexpr int CS = ((T / 8) & 1) ? T : T + 8;   // dense row stride: conflict-light float2 reads
  float* corr = reinterpret_cast<float*>(smo + (corr_s - su32(smo)));   // [126 entries][T]: entry e's correction per token
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int tile = blockIdx.x / S, cr = S > 1 ? (int)(blockIdx.x % S) : 0;
  const int kb0 = cr * KBS, nc = (S == 3 && cr == 2) ? (KBT - 2 * KS3) / KPC : NC;
  auto owner_of = [](int w) { return S == 2 ? (w >> 1) : S == 3 ? (w < 2 ? 0 : w - 1) : 0; };
  auto owned_n = [](int r) { return S == 2 ? 2 : S == 3 ? (r == 0 ? 2 : 1) : 4; };
  if (tid == 128) {
#pragma unroll
    for (int i = 0; i < NSL; ++i) {
      mbar_init(su32(&full[i]), 1);
      mbar_init(su32(&empty[i]), 128);
    }
    if constexpr (S > 1) {
      mbar_init(su32(&rbar), 1);
      mbar_arrive_tx(su32(&rbar), owned_n(cr) * (S - 1) * 32 * (T / 2) * 4);   // the other ranks' partials of my rows
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  // early issue: the producer thread (tid 128 = warp 4 lane 0, which just initialized the barriers) sends its
  // first PRE weight chunks (and, without PDL, their x boxes) before any CTA- or cluster-wide barrier
  constexpr int PRE = NC < NSL ? NC : NSL;
  const uint8_t* wsrc = ncta_il ? wq + (size_t)blockIdx.x * CW : wq + ((size_t)tile * KBT + kb0) * W12;
  const size_t cstep = ncta_il ? (size_t)ncta_il * CW : (size_t)CW;
  auto issue_w = [&](int c, uint64_t pol) {
    const int s = c % NSL;
    mbar_arrive_tx(su32(&full[s]), SL);
    bulk_g2s(base + s * SL, wsrc + (size_t)c * cstep, CW, su32(&full[s]), pol);
  };
  auto issue_x = [&](int c) {
    const int s = c % NSL;
    asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];"
                 :: "r"(base + s * SL + CW), "l"(&xmap), "r"(0), "r"(0), "r"(kb0 + c * KPC), "r"(su32(&full[s])) : "memory");
  };
  if (tid == 128) {
    const uint64_t pol = pol_first();
    if (pdlf & 1) {   // x waits for the PDL primary: weights only here
      for (int c = 0; c < PRE; ++c) issue_w(c, pol);
    } else {   // chunk by chunk (W c, x c): chunk 0's x box must not queue behind the later chunks' weights
      asm volatile("prefetch.tensormap [%0];" :: "l"(&xmap) : "memory");
      for (int c = 0; c < PRE; ++c) { issue_w(c, pol); issue_x(c); }
    }
  }
  __syncthreads();
  if constexpr (S > 1) {   // the peer's rbar is initialized before anyone pushes into it (init published by the fence)
    asm volatile("barrier.cluster.arrive.relaxed.aligned;\nbarrier.cluster.wait.aligned;" ::: "memory");
  }
  if (warp == 4) {
    const uint64_t pol = pol_first();
    // ncta_il > 0: chunks interleaved across CTAs (pr12_interleave): at ring step c every CTA reads a chunk of
    // one contiguous ncta_il x CW window (TMA stream 4.0-4.2 -> 4.6-4.7 TB/s); 0: per-CTA contiguous
    if (lane == 0) {
      if (pdlf & 1) {   // the first PRE weight chunks went out at entry; x only after the PDL wait
        asm volatile("prefetch.tensormap [%0];" :: "l"(&xmap) : "memory");
        pdl_wait(pdlf);
        for (int c = 0; c < PRE; ++c) issue_x(c);
      }
      // refill each slot once the MMA warps and the escape warp are done with its chunk
#pragma unroll 1
      for (int c = PRE; c < NC; ++c) {
        if (c >= nc) break;
        const int s = c % NSL;
        mbar_wait(su32(&empty[s]), ((c / NSL) - 1) & 1);
        issue_w(c, pol);
        issue_x(c);
      }
    } else {
      pdl_wait(pdlf);
    }
    pdl_trigger(pdlf, 1);
    return;
  }
  if (warp >= 5) {   // two escape warps: warp 5 list rounds h 0-1, warp 6 h 2-3
    // escape warp, off the ring: its list (weights-only data: __ldg) and the x values it needs straight from
    // global memory by ld.global.cg after griddepcontrol.wait (x is the PDL primary's output: never .nc); entries lane
    // + 32 h, h < 4 (<= 126 per CTA, sorted by row): corr[e][tok] = x (2^p w) - x 2^-15 (own rows of corr: stores)
    const int2* el = esc + (size_t)(tile * S + cr) * 144;
    if (warp == 5 && lane < 16) esl[lane] = __ldg(el + 128 + lane);   // the row table, for the MMA warps
    if constexpr (PR12_DC3 && S > 1 && !(T <= PR12_DC_TMAX && S <= PR12_DC_SMAX)) {   // S 1: walk (see below)
#pragma unroll 4
      for (int i = (warp - 5) * 32 + lane; i < 16 * CS; i += 64) reinterpret_cast<float4*>(cdn)[i] = make_float4(0.f, 0.f, 0.f, 0.f);
      // all four list words (weights-only data): own two for the gather, all four for the row ranges below
      const int2 e0 = __ldg(el + lane), e1 = __ldg(el + 32 + lane), e2 = __ldg(el + 64 + lane), e3 = __ldg(el + 96 + lane);
      pdl_wait(pdlf);
      // gather as 1113 (lane = entry, one round of T loads per list word), corr[e][tok] into smem
#pragma unroll 1
      for (int hh = 0; hh < 2; ++hh) {
        const int2 en = warp == 5 ? (hh ? e1 : e0) : (hh ? e3 : e2);
        if (((unsigned)en.x >> 16) != 0xFFFFu) {
          const int col = kb0 * 64 + (en.x & 0xFFFF);
          const float wv = __int_as_float(en.y);
          float xv[T];
#pragma unroll
          for (int tok = 0; tok < T; ++tok) {
            unsigned short xh = 0;
            if (tok < m) asm volatile("ld.global.cg.u16 %0, [%1];" : "=h"(xh) : "l"(xg + (size_t)tok * xstr + col));
            xv[tok] = __uint_as_float((uint32_t)xh << 16);
          }
#pragma unroll
          for (int tok = 0; tok < T; ++tok)
            corr[(64 * (warp - 5) + 32 * hh + lane) * T + tok] = fmaf(xv[tok], wv, -xv[tok] * 3.0517578125e-05f);
        }
      }
      asm volatile("bar.sync 3, 64;" ::: "memory");   // both warps' corr rows and zero fills are in smem
      // rows are owned by the warp holding their first entry (entries sorted by row, packed from 0, empty = 0xFFFF):
      // warp 5 folds [0, J) (J runs past 63 while the row of entry 63 continues), warp 6 [J, nv). Each row sum is
      // built in list order in a register (lane = token) and written once: plain stores, deterministic.
      const unsigned FULL = 0xFFFFFFFFu, r63 = (unsigned)__shfl_sync(FULL, e1.x, 31) >> 16;
      const int nv = __popc(__ballot_sync(FULL, ((unsigned)e0.x >> 16) != 0xFFFFu)) + __popc(__ballot_sync(FULL, ((unsigned)e1.x >> 16) != 0xFFFFu))
                     + __popc(__ballot_sync(FULL, ((unsigned)e2.x >> 16) != 0xFFFFu)) + __popc(__ballot_sync(FULL, ((unsigned)e3.x >> 16) != 0xFFFFu));
      int J = 64;
      if (r63 != 0xFFFFu)
        J += __popc(__ballot_sync(FULL, ((unsigned)e2.x >> 16) == r63)) + __popc(__ballot_sync(FULL, ((unsigned)e3.x >> 16) == r63));
      const int js = warp == 5 ? 0 : J, je = warp == 5 ? (J < nv ? J : nv) : nv;
      const int tl = lane < T ? lane : 0;
      float acc = 0.f;
      int prow = -1;
#pragma unroll 1
      for (int j0 = js & ~7; j0 < je; j0 += 8) {
        const int h = j0 >> 5;
        const int wd = h == 0 ? e0.x : h == 1 ? e1.x : h == 2 ? e2.x : e3.x;
        int rr[8];
        float v[8];
#pragma unroll
        for (int u = 0; u < 8; ++u) {
          rr[u] = (int)((unsigned)__shfl_sync(FULL, wd, (j0 + u) & 31) >> 16);
          v[u] = corr[(j0 + u) * T + tl];
        }
#pragma unroll
        for (int u = 0; u < 8; ++u) {
          if (j0 + u >= js && j0 + u < je) {
            if (rr[u] != prow) {
              if (prow >= 0 && lane < T) cdn[prow * CS + lane] = acc;
              acc = 0.f;
              prow = rr[u];
            }
            acc += v[u];
          }
        }
      }
      if (prow >= 0 && lane < T) cdn[prow * CS + lane] = acc;
      asm volatile("bar.sync 2, 192;" ::: "memory");   // dense corrections complete -> the MMA warps
      return;
    }
    if constexpr (T <= PR12_DC_TMAX && S <= PR12_DC_SMAX) {
#pragma unroll 4
      for (int i = (warp - 5) * 32 + lane; i < 16 * CS; i += 64) reinterpret_cast<float4*>(cdn)[i] = make_float4(0.f, 0.f, 0.f, 0.f);
    }
    pdl_wait(pdlf);
#pragma unroll 1
    for (int h = 2 * (warp - 5); h < 2 * (warp - 5) + 2; ++h) {
      const int2 en = __ldg(el + 32 * h + lane);
      const int er = (int)((unsigned)en.x >> 16), col = kb0 * 64 + (en.x & 0xFFFF);
      if (er != 0xFFFF) {
        const float wv = __int_as_float(en.y);
        float xv[T];
#pragma unroll
        for (int tok = 0; tok < T; ++tok) {
          unsigned short xb = 0;
          if (tok < m) asm volatile("ld.global.cg.u16 %0, [%1];" : "=h"(xb) : "l"(xg + (size_t)tok * xstr + col));
          xv[tok] = __uint_as_float((uint32_t)xb << 16);
        }
#pragma unroll
        for (int tok = 0; tok < T; ++tok) corr[(32 * h + lane) * T + tok] = fmaf(xv[tok], wv, -xv[tok] * 3.0517578125e-05f);
      }
    }
    if constexpr (T <= PR12_DC_TMAX && S <= PR12_DC_SMAX) {
    asm volatile("bar.sync 3, 64;" ::: "memory");   // both escape warps' entries (and the row table) are in smem   // rows with escapes only (zeros were written at entry); warp 5 / 6 take alternate rows, lane = token
      const unsigned short* rowtab = reinterpret_cast<const unsigned short*>(&esl[0]);
      const unsigned rta = rowtab[lane], rtb = rowtab[lane + 32];
      int cnt = 0;
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        const unsigned rt_l = hf ? rtb : rta;
        unsigned msk = __ballot_sync(0xFFFFFFFFu, (rt_l & 0xFFu) != 0u);
#pragma unroll 1
        while (msk) {
          const int i = __ffs(msk) - 1;
          msk &= msk - 1u;
          const unsigned rt = __shfl_sync(0xFFFFFFFFu, rt_l, i);
          if (((cnt++) & 1) != warp - 5) continue;
          const int e0 = (int)(rt >> 8), ne = (int)(rt & 0xFFu), r = i + 32 * hf;
          if (lane < T) {
            float sacc = corr[e0 * T + lane];
#pragma unroll 1
            for (int e = e0 + 1; e < e0 + ne; ++e) sacc += corr[e * T + lane];
            cdn[r * CS + lane] = sacc;
          }
        }
      }
    }
    asm volatile("bar.sync 2, 192;" ::: "memory");   // corr + row table complete -> the MMA warps
    return;
  }
  // MMA warpgroup
  float d[T / 2];
#pragma unroll
  for (int i = 0; i < T / 2; ++i) d[i] = 0.f;
uint4 A0[KPC][4], A1[KPC][4];   // chunk c decodes into A[c & 1] (the other set may still feed in-flight wgmmas)
  const int ncl = nc - 1;   // the last chunk is processed after the loop
#pragma unroll 1
  for (int c = 0; c < NC; c += 2) {
    if (c >= ncl) break;
    {
      const int s = c % NSL;
      mbar_wait(su32(&full[s]), (c / NSL) & 1);
      const uint32_t slot = base + s * SL;
#pragma unroll
      for (int i = 0; i < KPC; ++i) {
        const uint32_t a = slot + i * W12 + tid * 16;
        const uint4 l0 = lds128(a), l1 = lds128(a + 2048), qq = lds128(a + 4096);
        A0[i][0] = dec12(l0.x, l0.y, qq.x);
        A0[i][1] = dec12(l0.z, l0.w, qq.y);
        A0[i][2] = dec12(l1.x, l1.y, qq.z);
        A0[i][3] = dec12(l1.z, l1.w, qq.w);
      }
      wg_fence();
#pragma unroll
      for (int i = 0; i < KPC; ++i) {
        const uint64_t db = mkdesc(slot + CW + i * XB);
#pragma unroll
        for (int k = 0; k < 4; ++k) wgmma_rs<T>(d, A0[i][k], db + 2 * k);
      }
      wg_commit();
    }
    wg_wait<1>();   // chunk c - 1 retired (unconditional): its slot and its A set (A1) are free
    if (c >= 1) mbar_arrive(su32(&empty[(c - 1) % NSL]));
    #pragma unroll
      for (int i = 0; i < KPC; ++i)
#pragma unroll
        for (int k = 0; k < 4; ++k)
          asm volatile("" :: "r"(A1[i][k].x), "r"(A1[i][k].y), "r"(A1[i][k].z), "r"(A1[i][k].w));
    if (c + 1 >= ncl) break;
    {
      const int s = (c + 1) % NSL;
      mbar_wait(su32(&full[s]), ((c + 1) / NSL) & 1);
      const uint32_t slot = base + s * SL;
#pragma unroll
      for (int i = 0; i < KPC; ++i) {
        const uint32_t a = slot + i * W12 + tid * 16;
        const uint4 l0 = lds128(a), l1 = lds128(a + 2048), qq = lds128(a + 4096);
        A1[i][0] = dec12(l0.x, l0.y, qq.x);
        A1[i][1] = dec12(l0.z, l0.w, qq.y);
        A1[i][2] = dec12(l1.x, l1.y, qq.z);
        A1[i][3] = dec12(l1.z, l1.w, qq.w);
      }
      wg_fence();
#pragma unroll
      for (int i = 0; i < KPC; ++i) {
        const uint64_t db = mkdesc(slot + CW + i * XB);
#pragma unroll
        for (int k = 0; k < 4; ++k) wgmma_rs<T>(d, A1[i][k], db + 2 * k);
      }
      wg_commit();
    }
    wg_wait<1>();   // chunk (c + 1) - 1 retired (unconditional): its slot and its A set (A0) are free
    if ((c + 1) >= 1) mbar_arrive(su32(&empty[((c + 1) - 1) % NSL]));
    #pragma unroll
      for (int i = 0; i < KPC; ++i)
#pragma unroll
        for (int k = 0; k < 4; ++k)
          asm volatile("" :: "r"(A0[i][k].x), "r"(A0[i][k].y), "r"(A0[i][k].z), "r"(A0[i][k].w));
  }
  wg_wait<0>();
  {   // the last chunk (index ncl, slot ncl % NSL) into A0 (every earlier wgmma retired above)
    const int s = ncl % NSL;
    const uint32_t slot = base + s * SL;
    mbar_wait(su32(&full[s]), (ncl / NSL) & 1);
#pragma unroll
    for (int i = 0; i < KPC; ++i) {
      const uint32_t a = slot + i * W12 + tid * 16;
      const uint4 l0 = lds128(a), l1 = lds128(a + 2048), qq = lds128(a + 4096);
      A0[i][0] = dec12(l0.x, l0.y, qq.x);
      A0[i][1] = dec12(l0.z, l0.w, qq.y);
      A0[i][2] = dec12(l1.x, l1.y, qq.z);
      A0[i][3] = dec12(l1.z, l1.w, qq.w);
    }
    float e[KPC - 1][T / 2];
#pragma unroll
    for (int i = 0; i < KPC - 1; ++i)
#pragma unroll
      for (int j = 0; j < T / 2; ++j) e[i][j] = 0.f;
    wg_fence();
#pragma unroll
    for (int i = 0; i < KPC; ++i) {
      const uint64_t db = mkdesc(slot + CW + i * XB);
      if (i == 0) {
#pragma unroll
        for (int k = 0; k < 4; ++k) wgmma_rs<T>(d, A0[i][k], db + 2 * k);
      } else {
#pragma unroll
        for (int k = 0; k < 4; ++k) wgmma_rs<T>(e[i - 1], A0[i][k], db + 2 * k);
      }
    }
    wg_commit();
    wg_wait<0>();
#pragma unroll
    for (int i = 0; i < KPC; ++i)
#pragma unroll
      for (int k = 0; k < 4; ++k)
        asm volatile("" :: "r"(A0[i][k].x), "r"(A0[i][k].y), "r"(A0[i][k].z), "r"(A0[i][k].w));
#pragma unroll
    for (int i = 0; i < KPC - 1; ++i)
#pragma unroll
      for (int j = 0; j < T / 2; ++j) d[j] += e[i][j];
  }
  asm volatile("bar.sync 2, 192;" ::: "memory");   // the escape warps' corrections (dense for T <= TMAX) are in smem
  if constexpr ((T <= PR12_DC_TMAX && S <= PR12_DC_SMAX) || (PR12_DC3 && S > 1)) {   // dense for S > 1 too
#pragma unroll
    for (int j = 0; j < T / 8; ++j)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const float2 v = *reinterpret_cast<const float2*>(cdn + (16 * warp + (lane >> 2) + 8 * h) * CS + 8 * j + 2 * (lane & 3));
        d[4 * j + 2 * h] += v.x;
        d[4 * j + 2 * h + 1] += v.y;
      }
  } else {
    const unsigned short* rowtab = reinterpret_cast<const unsigned short*>(&esl[0]);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const unsigned rt = rowtab[16 * warp + (lane >> 2) + 8 * h];
      const int e0 = (int)(rt >> 8), ne = (int)(rt & 0xFFu);
#pragma unroll 1
      for (int e = e0; e < e0 + ne; ++e)
#pragma unroll
        for (int j = 0; j < T / 8; ++j)
#pragma unroll
          for (int qq = 0; qq < 2; ++qq) d[4 * j + 2 * h + qq] += corr[e * T + 8 * j + 2 * (lane & 3) + qq];
    }
  }
  if constexpr (S > 1) {
    // rank cr finalizes the rows of its owned warps; a non-owned warp pushes its partial into its owner's rcv slot
    // [j][si][lane][T / 2] by st.async (complete_tx on the owner's rbar) and is done
    const int o = owner_of(warp), j = S == 3 ? (o == 0 ? warp : 0) : (warp & 1);
    if (o != cr) {
      const int si = cr < o ? cr : cr - 1;
      // slot [i / 4][lane] float4: the owner's reads are lane-contiguous (4 wavefronts per warp load)
      const uint32_t off = (uint32_t)((j * (S - 1) + si) * 32 * (T / 2) * 4 + lane * 16);
      const uint32_t dst = mapa(rcv + off, (uint32_t)o), rb = mapa(su32(&rbar), (uint32_t)o);
#pragma unroll
      for (int i = 0; i < T / 2; i += 4) st_async_v4(dst + i * 128, d[i], d[i + 1], d[i + 2], d[i + 3], rb);
      pdl_trigger(pdlf, 0);
      return;
    }
    mbar_wait_cluster(su32(&rbar), 0);
#pragma unroll
    for (int si = 0; si < S - 1; ++si) {
      const float4* rv = reinterpret_cast<const float4*>(smo + (rcv - su32(smo))) + (j * (S - 1) + si) * 8 * (T / 2) + lane;
#pragma unroll
      for (int i = 0; i < T / 2; i += 4) {
        const float4 v = rv[(i / 4) * 32];
        d[i] += v.x; d[i + 1] += v.y; d[i + 2] += v.z; d[i + 3] += v.w;
      }
    }
  }
  {   // paired bf16x2 stores: lane l and l ^ 4 hold rows r, r ^ 1 of tokens t, t + 1
    const int g = (lane >> 2) & 1;
#pragma unroll
    for (int j = 0; j < T / 8; ++j)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const float v0 = d[4 * j + 2 * h] * oscale, v1 = d[4 * j + 2 * h + 1] * oscale;
        const float rv = __shfl_xor_sync(0xFFFFFFFFu, g ? v0 : v1, 4);
        const int r = 16 * warp + ((lane >> 2) & ~1) + 8 * h, tok = 8 * j + 2 * (lane & 3) + g;
        const __nv_bfloat162 pr = g ? __floats2bfloat162_rn(rv, v1) : __floats2bfloat162_rn(v0, rv);
        if (tok < m) *reinterpret_cast<__nv_bfloat162*>(out + (size_t)tok * N + 64 * tile + r) = pr;
      }
  }
  pdl_trigger(pdlf, 0);
}

static PFN_cuTensorMapEncodeTiled_v12000 get_encode7() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    void* p = nullptr;
    cudaDriverEntryPointQueryResult q;
    TORCH_CHECK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q) == cudaSuccess && p,
                "cuTensorMapEncodeTiled unavailable");
    fn = (PFN_cuTensorMapEncodeTiled_v12000)p;
  }
  return fn;
}

template <int T, int S, int KPC, int NSL, int KBT_>
void launch_pr12(const torch::Tensor& wq, const torch::Tensor& esc, const torch::Tensor& x, torch::Tensor& out, int m, int n,
                 double oscale, int pdl, int ncta_il) {
  const int K = x.size(1), KBT = K / 64;
  TORCH_CHECK(K % 64 == 0 && KBT == KBT_ && m <= T && n % 64 == 0 && out.size(1) == n && x.stride(1) == 1, "pr12: shape");
  TORCH_CHECK(ncta_il == 0 || ncta_il >= n / 64 * S, "pr12: interleave window smaller than the grid");
  CUtensorMap xm;
  {
    cuuint64_t gdim[3] = {64, (cuuint64_t)m, (cuuint64_t)KBT};
    cuuint64_t gstr[2] = {(cuuint64_t)x.stride(0) * 2, 128};
    cuuint32_t box[3] = {64, (cuuint32_t)T, (cuuint32_t)KPC};
    cuuint32_t es[3] = {1, 1, 1};
    const CUresult r = get_encode7()(&xm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, x.data_ptr(), gdim, gstr, box, es,
                                     CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                                     CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(r == CUDA_SUCCESS, "pr12: x tensor map failed: ", (int)r);
  }
  const int smem = 1024 + NSL * (KPC * 6144 + KPC * T * 128) + 128 * T * 4 + (S > 1 ? 2 * (S - 1) * 32 * (T / 2) * 4 : 0)
                   + 64 * (T + 8) * 4;   // dense corrections (row stride <= T + 8)
  auto kern = pr12_kernel<T, S, KPC, NSL, KBT_>;
  static bool attr = false;
  if (!attr) {
    const cudaError_t e = cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    TORCH_CHECK(e == cudaSuccess, "cudaFuncSetAttribute: ", cudaGetErrorString(e));
    attr = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(n / 64 * S);
  cfg.blockDim = dim3(224);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at[2];
  int na = 0;
  if (pdl & 1) {
    at[na].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[na].val.programmaticStreamSerializationAllowed = 1;
    ++na;
  }
  if (S > 1) {
    at[na].id = cudaLaunchAttributeClusterDimension;
    at[na].val.clusterDim.x = S; at[na].val.clusterDim.y = 1; at[na].val.clusterDim.z = 1;
    ++na;
  }
  cfg.attrs = at;
  cfg.numAttrs = na;
  const cudaError_t err = cudaLaunchKernelEx(&cfg, kern, (const uint8_t*)wq.data_ptr(), reinterpret_cast<const int2*>(esc.data_ptr()),
                                             xm, reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), (int)x.stride(0),
                                             reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), m, n, (float)oscale, pdl,
                                             ncta_il);
  TORCH_CHECK(err == cudaSuccess, "pr12 launch failed: ", cudaGetErrorString(err));
}

// pm (m 65..128): 12-bit codes from the pr12 layout. A CTA pair (cluster 2) = 128 rows (pr12 tiles 2 p, 2 p + 1) x
// 128 tokens; rank cr takes K half cr. Warps 0-3 / 4-7: RS-wgmma m64n128k16 warpgroups for the two tiles (dec12 into
// double-buffered A sets). Warp 8 lane 0: TMA producer polling two rings so neither blocks the other: W = NWS stages of
// 4 k-blocks x both tiles (one 48 KB bulk copy from the S 1 / KPC 4 interleave; few large copies: each TMA op holds an
// issue slot), x = NXS stages of one k-block (one 3D box of exactly m token rows; rows m..127 zeroed once). The k-steps
// are unrolled over one turn of the rings (compile-time stage indices). A W stage is freed as soon as its codes are in
// registers, an x stage once its wgmma group retired. The prologue (W0, then x0..x3) goes out before any barrier.
// Escapes: no correction pass. Each thread patches its own A-register halves with the exact bf16 2^p w (<= PM_EMAX per
// thread and K half; entries kb << 21 | A register << 17 | half << 16 | bf16 bits, TMA'd into smem with W stage 0),
// so the MMA multiplies the true weights; the decode + patch of a k-step run before its x-stage wait.
// Reduction: warpgroup 1 - cr pushes its fp32 partial into the peer's W stage 0 (st.async, complete_tx on its rbar);
// warpgroup cr adds it, stages bf16 through stmatrix and stores 16 B chunks, coalesced.
__device__ __forceinline__ bool mbar_test(uint32_t b, int ph) {
  uint32_t ok;
  asm volatile("{\n.reg .pred P1;\nmbarrier.test_wait.parity.shared::cta.b64 P1, [%1], %2;\nselp.u32 %0, 1, 0, P1;\n}"
               : "=r"(ok) : "r"(b), "r"(ph) : "memory");
  return ok != 0;
}
__device__ __forceinline__ uint32_t pm_pack_bf2(float a, float b) {
  __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ void pm_stsm_x4_trans(uint32_t addr, uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"
               :: "r"(addr), "r"(a), "r"(b), "r"(c), "r"(d) : "memory");
}
__device__ __forceinline__ void pm_patch(uint4 (&A)[4], uint32_t e) {
  const uint32_t idx = (e >> 17) & 15u, sh = ((e >> 16) & 1u) * 16u;
  const uint32_t keep = ~(0xFFFFu << sh), nv = (e & 0xFFFFu) << sh;
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    A[r].x = idx == (uint32_t)(4 * r + 0) ? ((A[r].x & keep) | nv) : A[r].x;
    A[r].y = idx == (uint32_t)(4 * r + 1) ? ((A[r].y & keep) | nv) : A[r].y;
    A[r].z = idx == (uint32_t)(4 * r + 2) ? ((A[r].z & keep) | nv) : A[r].z;
    A[r].w = idx == (uint32_t)(4 * r + 3) ? ((A[r].w & keep) | nv) : A[r].w;
  }
}
#define PM_EMAX 4

template <int NWS, int NXS, int KH>
__global__ void __launch_bounds__(288, 1)
pm_kernel(const uint8_t* __restrict__ wq, const uint32_t* __restrict__ esc, const __grid_constant__ CUtensorMap xmap,
          __nv_bfloat16* __restrict__ out, int m, int N, float oscale, int pdlf, int ncta_il, int kpc_il) {
  constexpr int T = 128, W12 = 6144, WS = 8 * W12, XB = T * 128, NG = KH / 4;
  static_assert(KH % 4 == 0 && NWS >= 2 && NXS >= 4 && NG >= NWS && KH >= NXS && PM_EMAX == 4 && 64 * T * 4 <= WS, "pm tiling");
  extern __shared__ uint8_t smo[];
  __shared__ __align__(8) uint64_t wfull[NWS], wempty[NWS], xfull[NXS], xempty[NXS], rbar, rfree, ebar;
  __shared__ __align__(16) uint32_t escb[192];   // [0, 64): start-index bytes per MMA thread (0xFF none); [64, 192): entries
  const uint32_t base = (su32(smo) + 1023u) & ~1023u;
  const uint32_t xs0 = base + NWS * WS, rcv_s = base, stg_s = base + WS;   // rcv [16][128] float4 = 32 KB in W stage 0
  constexpr int GL0 = ((NG - 1) / NWS) * NWS;   // the last W stage held in buffer 0
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  uint32_t cr = 0;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(cr));
  const int pair = blockIdx.x >> 1, kbase = (int)cr * KH;
  auto issue_w = [&](int g, uint64_t pol) {
    const int s = g % NWS;
    const uint32_t fb = su32(&wfull[s]), dst = base + s * WS;
    const int kb = kbase + 4 * g;
    mbar_arrive_tx(fb, WS);
    if (ncta_il != 0 && kpc_il == 4) {   // S 1 interleave, KPC 4: tiles 2 p, 2 p + 1 of a chunk are adjacent
      bulk_g2s(dst, wq + ((size_t)(kb >> 2) * ncta_il + 2 * pair) * (size_t)(4 * W12), WS, fb, pol);
    } else if (ncta_il != 0) {           // S 1 interleave, KPC 8 / 16 ...: 4 k-blocks of a tile are contiguous
      const size_t cb = (size_t)kpc_il * W12, off = (size_t)(kb % kpc_il) * W12;
      bulk_g2s(dst, wq + ((size_t)(kb / kpc_il) * ncta_il + 2 * pair) * cb + off, 4 * W12, fb, pol);
      bulk_g2s(dst + 4 * W12, wq + ((size_t)(kb / kpc_il) * ncta_il + 2 * pair + 1) * cb + off, 4 * W12, fb, pol);
    } else {                             // contiguous [N/64][K/64][6144]
      bulk_g2s(dst, wq + ((size_t)(2 * pair) * (2 * KH) + kb) * W12, 4 * W12, fb, pol);
      bulk_g2s(dst + 4 * W12, wq + ((size_t)(2 * pair + 1) * (2 * KH) + kb) * W12, 4 * W12, fb, pol);
    }
  };
  auto issue_x = [&](int c) {
    const int s = c % NXS;
    const uint32_t fb = su32(&xfull[s]);
    mbar_arrive_tx(fb, m * 128);   // the box holds exactly m token rows
    asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];"
                 :: "r"(xs0 + s * XB), "l"(&xmap), "r"(0), "r"(0), "r"(kbase + c), "r"(fb) : "memory");
  };
  if (tid == 256) {
#pragma unroll
    for (int i = 0; i < NWS; ++i) { mbar_init(su32(&wfull[i]), 1); mbar_init(su32(&wempty[i]), 8); }
#pragma unroll
    for (int i = 0; i < NXS; ++i) { mbar_init(su32(&xfull[i]), 1); mbar_init(su32(&xempty[i]), 8); }
    mbar_init(su32(&rbar), 1);
    mbar_init(su32(&rfree), 1);
    mbar_init(su32(&ebar), 1);
    mbar_arrive_tx(su32(&rbar), 64 * T * 4);   // the peer's fp32 partial of my owned tile
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    // early issue (the init thread, before any CTA- or cluster-wide barrier): W0, then x0..x3 so that
    // k-block 0 does not queue behind W1; x only without PDL (with PDL it waits for the primary in the producer)
    const uint64_t pol = pol_first();
    issue_w(0, pol);
    mbar_arrive_tx(su32(&ebar), 192 * 4);
    bulk_g2s(su32(escb), esc + (size_t)blockIdx.x * 192, 192 * 4, su32(&ebar), pol);   // prepared (weights-only) data
    if (!(pdlf & 1)) {
      asm volatile("prefetch.tensormap [%0];" :: "l"(&xmap) : "memory");
#pragma unroll 1
      for (int c = 0; c < 4; ++c) issue_x(c);
    }
#pragma unroll 1
    for (int g = 1; g < NWS; ++g) issue_w(g, pol);
    if (!(pdlf & 1)) {
#pragma unroll 1
      for (int c = 4; c < NXS; ++c) issue_x(c);
    }
  }
  __syncthreads();
  // the peer touches my rbar / rfree / W stage 0 only after barrier.cluster.wait: arrive now (relaxed: the init fence
  // above publishes the barriers), wait right before the first remote access
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  if (warp == 8) {
    if (lane == 0) {
      const uint64_t pol = pol_first();
      if (pdlf & 1) {
        pdl_wait(pdlf);   // x may be the PDL primary's output: TMA only (never the non-coherent path)
        asm volatile("prefetch.tensormap [%0];" :: "l"(&xmap) : "memory");
#pragma unroll 1
        for (int c = 0; c < NXS; ++c) issue_x(c);
      }
      int gw = NWS, cx = NXS;
#pragma unroll 1
      while (gw < NG || cx < KH) {
        if (gw < NG && mbar_test(su32(&wempty[gw % NWS]), ((gw / NWS) - 1) & 1)) { issue_w(gw, pol); ++gw; }
        if (cx < KH && mbar_test(su32(&xempty[cx % NXS]), ((cx / NXS) - 1) & 1)) { issue_x(cx); ++cx; }
      }
      // W stage 0 is free once the MMA warps took the codes of its last stage: the peer may push its partial there
      mbar_wait(su32(&wempty[0]), (GL0 / NWS) & 1);
      asm volatile("barrier.cluster.wait.acquire;" ::: "memory");   // the peer's rfree is initialized
      asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];" :: "r"(mapa(su32(&rfree), cr ^ 1u)) : "memory");
    } else {
      pdl_wait(pdlf);
    }
    pdl_trigger(pdlf, 1);
    return;
  }
  // MMA warpgroups: wg = the tile within the pair, t = thread in the warpgroup
  const int wg = warp >> 2, t = tid & 127;
  uint32_t e0 = 0xFFFFFFFFu, e1 = 0xFFFFFFFFu, e2 = 0xFFFFFFFFu, e3 = 0xFFFFFFFFu;   // this thread's escapes (kb order)
  float d[T / 2];
#pragma unroll
  for (int i = 0; i < T / 2; ++i) d[i] = 0.f;
  uint4 A0[4], A1[4];
  // zero the x stages' token rows m..127 once (the x boxes carry exactly m rows: no out-of-bounds TMA fill)
  if (m < T) {
    const int pad = (T - m) * 8;   // 16 B chunks per stage
    for (int i = tid; i < NXS * pad; i += 256) {
      const int s = i / pad, r = i % pad;
      asm volatile("st.shared.v4.u32 [%0], {%1, %1, %1, %1};" :: "r"(xs0 + s * XB + m * 128 + r * 16), "r"(0) : "memory");
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");   // generic zeros -> the wgmma (async proxy) reads
    asm volatile("bar.sync 1, 256;" ::: "memory");
  }
  mbar_wait(su32(&ebar), 0);   // the escape block landed (issued right after W stage 0)
  {
    const int st0 = (int)((escb[tid >> 2] >> (8 * (tid & 3))) & 0xFFu);
    if (st0 != 0xFF) {
      auto ent = [&](int i) { return (i < 64 && escb[64 + 2 * i] == (uint32_t)tid) ? escb[64 + 2 * i + 1] : 0xFFFFFFFFu; };
      e0 = ent(st0); e1 = ent(st0 + 1); e2 = ent(st0 + 2); e3 = ent(st0 + 3);
      if (e0 == 0xFFFFFFFFu || e1 == 0xFFFFFFFFu) e1 = 0xFFFFFFFFu;
      if (e1 == 0xFFFFFFFFu || e2 == 0xFFFFFFFFu) e2 = 0xFFFFFFFFu;
      if (e2 == 0xFFFFFFFFu || e3 == 0xFFFFFFFFu) e3 = 0xFFFFFFFFu;
    }
  }
  // k-steps unrolled over one turn of both rings (NWS W stages x 4 k-blocks = NXS x stages): every stage index is
  // a compile-time constant, so the B descriptors are immediates (runtime stage indices rebuilt them per HGMMA through R2UR:
  // ~680 vs ~530 clk per k-block compute-only)
  static_assert(NXS == 4 * NWS && NG % NWS == 0, "pm6: one turn of the x ring per NWS W stages");
  const uint64_t xd0 = mkdesc(xs0);
#pragma unroll 1
  for (int g2 = 0; g2 < NG; g2 += NWS) {
#pragma unroll
    for (int ws = 0; ws < NWS; ++ws) {
      const int g = g2 + ws;
      mbar_wait(su32(&wfull[ws]), (g / NWS) & 1);
      const uint32_t wa = base + ws * WS + wg * (4 * W12) + t * 16;
      uint4 R[4][3];
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        R[kk][0] = lds128(wa + kk * W12);
        R[kk][1] = lds128(wa + kk * W12 + 2048);
        R[kk][2] = lds128(wa + kk * W12 + 4096);
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(su32(&wempty[ws]));   // the codes are in registers: the W stage is free
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        const int xsi = 4 * ws + kk, kb = 4 * g + kk;   // xsi: compile-time
        uint4 (&A)[4] = (kk & 1) ? A1 : A0;               // double-buffered A sets (RS hazard rule)
        const uint4 (&P)[4] = (kk & 1) ? A0 : A1;
        A[0] = dec12(R[kk][0].x, R[kk][0].y, R[kk][2].x);
        A[1] = dec12(R[kk][0].z, R[kk][0].w, R[kk][2].y);
        A[2] = dec12(R[kk][1].x, R[kk][1].y, R[kk][2].z);
        A[3] = dec12(R[kk][1].z, R[kk][1].w, R[kk][2].w);
        if (__builtin_expect((e0 >> 21) == (uint32_t)kb, 0)) {   // <= 2 escapes per thread and k-block (prepare)
          pm_patch(A, e0);
          e0 = e1; e1 = e2; e2 = e3; e3 = 0xFFFFFFFFu;
          if ((e0 >> 21) == (uint32_t)kb) {
            pm_patch(A, e0);
            e0 = e1; e1 = e2; e2 = 0xFFFFFFFFu;
          }
        }
        // the x stage only now: decode + patch above overlap the wait for the data
        mbar_wait(su32(&xfull[xsi]), (g / NWS) & 1);
        wg_fence();
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          wgmma_rs<T>(d, A[k], xd0 + (uint64_t)((xsi * XB) >> 4) + 2 * k);
        }
        wg_commit();
        wg_wait<1>();   // the group of k-block kb - 1 (A set P) retired: its x stage is free, P may be rewritten
#pragma unroll
        for (int k = 0; k < 4; ++k) asm volatile("" :: "r"(P[k].x), "r"(P[k].y), "r"(P[k].z), "r"(P[k].w));
        if (kb >= 1) {
          __syncwarp();
          if (lane == 0) mbar_arrive(su32(&xempty[(xsi + NXS - 1) % NXS]));
        }
      }
    }
  }
  wg_wait<0>();
  if (wg != (int)cr) {
    // pusher: done with the ring (tell the owner), then push the fp32 partial into the peer's rcv
    asm volatile("bar.arrive 1, 256;" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");   // the peer's rbar is initialized
    mbar_wait_cluster(su32(&rfree), 0);   // the peer's W stage 0 (its rcv) is free
    const uint32_t peer = cr ^ 1u;
    const uint32_t rb = mapa(su32(&rbar), peer);
#pragma unroll
    for (int i = 0; i < T / 8; ++i)
      st_async_v4(mapa(rcv_s + (uint32_t)(i * 128 + t) * 16u, peer), d[4 * i], d[4 * i + 1], d[4 * i + 2], d[4 * i + 3], rb);
    pdl_trigger(pdlf, 0);
    return;
  }
  asm volatile("bar.sync 1, 256;" ::: "memory");   // both warpgroups' wgmmas retired, every TMA landed: the ring is free
  mbar_wait_cluster(su32(&rbar), 0);
  {
    const float4* rv = reinterpret_cast<const float4*>(smo + (rcv_s - su32(smo))) + t;
#pragma unroll
    for (int i = 0; i < T / 8; ++i) {
      const float4 v = rv[i * 128];
      d[4 * i] += v.x; d[4 * i + 1] += v.y; d[4 * i + 2] += v.z; d[4 * i + 3] += v.w;
    }
  }
  // stage bf16 [128 tokens][64 rows] (128 B per token, 16 B chunk c = 8 rows at ((c ^ tok) & 7) << 4) with stmatrix.trans
  {
    const int q4 = warp & 3, mi = lane >> 3, jr = lane & 7;
#pragma unroll
    for (int nb = 0; nb < T / 8; nb += 2) {
      const int tokm = (nb + (mi >> 1)) * 8 + jr, c = 2 * q4 + (mi & 1);
      const uint32_t addr = stg_s + tokm * 128 + (((c ^ tokm) & 7) << 4);
      pm_stsm_x4_trans(addr, pm_pack_bf2(d[4 * nb] * oscale, d[4 * nb + 1] * oscale),
                       pm_pack_bf2(d[4 * nb + 2] * oscale, d[4 * nb + 3] * oscale),
                       pm_pack_bf2(d[4 * nb + 4] * oscale, d[4 * nb + 5] * oscale),
                       pm_pack_bf2(d[4 * nb + 6] * oscale, d[4 * nb + 7] * oscale));
    }
  }
  asm volatile("bar.sync 2, 128;" ::: "memory");
  {
    const int tile = 2 * pair + (int)cr;
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      const int f = t + 128 * u, tokm = f >> 3, c = f & 7;
      if (tokm < m) {
        const uint4 v = lds128(stg_s + tokm * 128 + (((c ^ tokm) & 7) << 4));
        *reinterpret_cast<uint4*>(out + (size_t)tokm * N + 64 * tile + 8 * c) = v;
      }
    }
  }
  pdl_trigger(pdlf, 0);
}

template <int NWS, int NXS, int KH>
void launch_pm(const torch::Tensor& wq, const torch::Tensor& ept, const torch::Tensor& x, torch::Tensor& out, int m, int n,
               double oscale, int pdl, int ncta_il, int kpc_il) {
  const int K = x.size(1), KBT = K / 64;
  TORCH_CHECK(K % 64 == 0 && KBT == 2 * KH && m >= 1 && m <= 128 && n % 128 == 0 && out.size(1) == n && x.stride(1) == 1,
              "pm: shape");
  TORCH_CHECK(ncta_il == 0 || (ncta_il >= n / 64 && kpc_il % 4 == 0 && KH % kpc_il == 0), "pm: interleave");
  TORCH_CHECK(ept.dtype() == torch::kInt32 && ept.numel() >= (int64_t)(n / 64) * 192, "pm: escape block");
  CUtensorMap xm;
  {
    cuuint64_t gdim[3] = {64, (cuuint64_t)m, (cuuint64_t)KBT};
    cuuint64_t gstr[2] = {(cuuint64_t)x.stride(0) * 2, 128};
    cuuint32_t box[3] = {64, (cuuint32_t)m, 1};   // exactly m token rows: no out-of-bounds fill
    cuuint32_t es[3] = {1, 1, 1};
    const CUresult r = get_encode7()(&xm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, x.data_ptr(), gdim, gstr, box, es,
                                     CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                                     CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(r == CUDA_SUCCESS, "pm: x tensor map failed: ", (int)r);
  }
  const int smem = 1024 + NWS * 8 * 6144 + NXS * 128 * 128;   // the peer's partial lands in W stage 0
  auto kern = pm_kernel<NWS, NXS, KH>;
  static bool attr = false;
  if (!attr) {
    const cudaError_t e = cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    TORCH_CHECK(e == cudaSuccess, "cudaFuncSetAttribute: ", cudaGetErrorString(e));
    attr = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(n / 64);   // n / 128 pairs x 2 K halves
  cfg.blockDim = dim3(288);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at[2];
  int na = 0;
  at[na].id = cudaLaunchAttributeClusterDimension;
  at[na].val.clusterDim.x = 2; at[na].val.clusterDim.y = 1; at[na].val.clusterDim.z = 1;
  ++na;
  if (pdl & 1) {
    at[na].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[na].val.programmaticStreamSerializationAllowed = 1;
    ++na;
  }
  cfg.attrs = at;
  cfg.numAttrs = na;
  const cudaError_t err = cudaLaunchKernelEx(&cfg, kern, (const uint8_t*)wq.data_ptr(), (const uint32_t*)ept.data_ptr(),
                                             xm, reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), m, n, (float)oscale, pdl,
                                             ncta_il, kpc_il);
  TORCH_CHECK(err == cudaSuccess, "pm launch failed: ", cudaGetErrorString(err));
}

// pm2: the pooler's pm (K 8192): NGRP 2 cluster groups per row pair, CTA (pair, group cg, rank cr) takes K quarter
// 2 cg + cr (two bulk copies per W stage from the S 2 interleave). After each cluster's DSMEM sum, the owner warpgroup
// takes the tile's ticket: the first arriver publishes its fp32 partial (one slot per tile) and raises the tile's flag
// (release); the second waits for the flag (acquire; the first is already running, so no co-residency requirement),
// resets ticket and flag for the next launch, adds and stores. Otherwise as pm above.
template <int NWS, int NXS, int KH, int NGRP>
__global__ void __launch_bounds__(288, 1)
pm2_kernel(const uint8_t* __restrict__ wq, const uint32_t* __restrict__ esc, const __grid_constant__ CUtensorMap xmap,
          __nv_bfloat16* __restrict__ out, int m, int N, float oscale, int pdlf, int ncta_il, int kpc_il, int sil,
          float4* __restrict__ scr, int* __restrict__ cnt) {
  constexpr int T = 128, W12 = 6144, WS = 8 * W12, XB = T * 128, NG = KH / 4;
  static_assert(KH % 4 == 0 && NWS >= 2 && NXS >= 4 && NG >= NWS && KH >= NXS && PM_EMAX == 4 && 64 * T * 4 <= WS, "pm tiling");
  extern __shared__ uint8_t smo[];
  __shared__ __align__(8) uint64_t wfull[NWS], wempty[NWS], xfull[NXS], xempty[NXS], rbar, rfree, ebar;
  __shared__ __align__(16) uint32_t escb[192];   // [0, 64): start-index bytes per MMA thread (0xFF none); [64, 192): entries
  const uint32_t base = (su32(smo) + 1023u) & ~1023u;
  const uint32_t xs0 = base + NWS * WS, rcv_s = base, stg_s = base + WS;   // rcv [16][128] float4 = 32 KB in W stage 0
  constexpr int GL0 = ((NG - 1) / NWS) * NWS;   // the last W stage held in buffer 0
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  uint32_t cr = 0;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(cr));
  constexpr int KBT = 2 * NGRP * KH;   // k-blocks of the whole K
  const int pair = blockIdx.x / (2 * NGRP), cg = (blockIdx.x >> 1) % NGRP, kbase = (2 * cg + (int)cr) * KH;
  auto issue_w = [&](int g, uint64_t pol) {
    const int s = g % NWS;
    const uint32_t fb = su32(&wfull[s]), dst = base + s * WS;
    const int kb = kbase + 4 * g;
    mbar_arrive_tx(fb, WS);
    if (ncta_il != 0 && sil == 1 && kpc_il == 4) {   // S 1 interleave, KPC 4: tiles 2 p, 2 p + 1 of a chunk are adjacent
      bulk_g2s(dst, wq + ((size_t)(kb >> 2) * ncta_il + 2 * pair) * (size_t)(4 * W12), WS, fb, pol);
    } else if (ncta_il != 0) {   // interleave with sil slices: chunk lkb / kpc of CTA tile * sil + slice (4 k-blocks contiguous)
      const int ksl = KBT / sil, slice = kb / ksl, lkb = kb % ksl;
      const size_t cb = (size_t)kpc_il * W12, off = (size_t)(lkb % kpc_il) * W12, j = (size_t)(lkb / kpc_il) * ncta_il;
      bulk_g2s(dst, wq + (j + (size_t)(2 * pair) * sil + slice) * cb + off, 4 * W12, fb, pol);
      bulk_g2s(dst + 4 * W12, wq + (j + (size_t)(2 * pair + 1) * sil + slice) * cb + off, 4 * W12, fb, pol);
    } else {                             // contiguous [N/64][K/64][6144]
      bulk_g2s(dst, wq + ((size_t)(2 * pair) * KBT + kb) * W12, 4 * W12, fb, pol);
      bulk_g2s(dst + 4 * W12, wq + ((size_t)(2 * pair + 1) * KBT + kb) * W12, 4 * W12, fb, pol);
    }
  };
  auto issue_x = [&](int c) {
    const int s = c % NXS;
    const uint32_t fb = su32(&xfull[s]);
    mbar_arrive_tx(fb, m * 128);   // the box holds exactly m token rows
    asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];"
                 :: "r"(xs0 + s * XB), "l"(&xmap), "r"(0), "r"(0), "r"(kbase + c), "r"(fb) : "memory");
  };
  if (tid == 256) {
#pragma unroll
    for (int i = 0; i < NWS; ++i) { mbar_init(su32(&wfull[i]), 1); mbar_init(su32(&wempty[i]), 8); }
#pragma unroll
    for (int i = 0; i < NXS; ++i) { mbar_init(su32(&xfull[i]), 1); mbar_init(su32(&xempty[i]), 8); }
    mbar_init(su32(&rbar), 1);
    mbar_init(su32(&rfree), 1);
    mbar_init(su32(&ebar), 1);
    mbar_arrive_tx(su32(&rbar), 64 * T * 4);   // the peer's fp32 partial of my owned tile
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    // early issue (the init thread, before any CTA- or cluster-wide barrier): W0, then x0..x3 so that
    // k-block 0 does not queue behind W1; x only without PDL (with PDL it waits for the primary in the producer)
    const uint64_t pol = pol_first();
    issue_w(0, pol);
    mbar_arrive_tx(su32(&ebar), 192 * 4);
    bulk_g2s(su32(escb), esc + (size_t)blockIdx.x * 192, 192 * 4, su32(&ebar), pol);   // prepared (weights-only) data
    if (!(pdlf & 1)) {
      asm volatile("prefetch.tensormap [%0];" :: "l"(&xmap) : "memory");
#pragma unroll 1
      for (int c = 0; c < 4; ++c) issue_x(c);
    }
#pragma unroll 1
    for (int g = 1; g < NWS; ++g) issue_w(g, pol);
    if (!(pdlf & 1)) {
#pragma unroll 1
      for (int c = 4; c < NXS; ++c) issue_x(c);
    }
  }
  __syncthreads();
  // the peer touches my rbar / rfree / W stage 0 only after barrier.cluster.wait: arrive now (relaxed: the init fence
  // above publishes the barriers), wait right before the first remote access
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  if (warp == 8) {
    if (lane == 0) {
      const uint64_t pol = pol_first();
      if (pdlf & 1) {
        pdl_wait(pdlf);   // x may be the PDL primary's output: TMA only (never the non-coherent path)
        asm volatile("prefetch.tensormap [%0];" :: "l"(&xmap) : "memory");
#pragma unroll 1
        for (int c = 0; c < NXS; ++c) issue_x(c);
      }
      int gw = NWS, cx = NXS;
#pragma unroll 1
      while (gw < NG || cx < KH) {
        if (gw < NG && mbar_test(su32(&wempty[gw % NWS]), ((gw / NWS) - 1) & 1)) { issue_w(gw, pol); ++gw; }
        if (cx < KH && mbar_test(su32(&xempty[cx % NXS]), ((cx / NXS) - 1) & 1)) { issue_x(cx); ++cx; }
      }
      // W stage 0 is free once the MMA warps took the codes of its last stage: the peer may push its partial there
      mbar_wait(su32(&wempty[0]), (GL0 / NWS) & 1);
      asm volatile("barrier.cluster.wait.acquire;" ::: "memory");   // the peer's rfree is initialized
      asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];" :: "r"(mapa(su32(&rfree), cr ^ 1u)) : "memory");
    } else {
      pdl_wait(pdlf);
    }
    pdl_trigger(pdlf, 1);
    return;
  }
  // MMA warpgroups: wg = the tile within the pair, t = thread in the warpgroup
  const int wg = warp >> 2, t = tid & 127;
  uint32_t e0 = 0xFFFFFFFFu, e1 = 0xFFFFFFFFu, e2 = 0xFFFFFFFFu, e3 = 0xFFFFFFFFu;   // this thread's escapes (kb order)
  float d[T / 2];
#pragma unroll
  for (int i = 0; i < T / 2; ++i) d[i] = 0.f;
  uint4 A0[4], A1[4];
  // zero the x stages' token rows m..127 once (the x boxes carry exactly m rows: no out-of-bounds TMA fill)
  if (m < T) {
    const int pad = (T - m) * 8;   // 16 B chunks per stage
    for (int i = tid; i < NXS * pad; i += 256) {
      const int s = i / pad, r = i % pad;
      asm volatile("st.shared.v4.u32 [%0], {%1, %1, %1, %1};" :: "r"(xs0 + s * XB + m * 128 + r * 16), "r"(0) : "memory");
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");   // generic zeros -> the wgmma (async proxy) reads
    asm volatile("bar.sync 1, 256;" ::: "memory");
  }
  mbar_wait(su32(&ebar), 0);   // the escape block landed (issued right after W stage 0)
  {
    const int st0 = (int)((escb[tid >> 2] >> (8 * (tid & 3))) & 0xFFu);
    if (st0 != 0xFF) {
      auto ent = [&](int i) { return (i < 64 && escb[64 + 2 * i] == (uint32_t)tid) ? escb[64 + 2 * i + 1] : 0xFFFFFFFFu; };
      e0 = ent(st0); e1 = ent(st0 + 1); e2 = ent(st0 + 2); e3 = ent(st0 + 3);
      if (e0 == 0xFFFFFFFFu || e1 == 0xFFFFFFFFu) e1 = 0xFFFFFFFFu;
      if (e1 == 0xFFFFFFFFu || e2 == 0xFFFFFFFFu) e2 = 0xFFFFFFFFu;
      if (e2 == 0xFFFFFFFFu || e3 == 0xFFFFFFFFu) e3 = 0xFFFFFFFFu;
    }
  }
  // k-steps unrolled over one turn of both rings (NWS W stages x 4 k-blocks = NXS x stages): every stage index is
  // a compile-time constant, so the B descriptors are immediates (runtime stage indices rebuilt them per HGMMA through R2UR:
  // ~680 vs ~530 clk per k-block compute-only)
  static_assert(NXS == 4 * NWS && NG % NWS == 0, "pm6: one turn of the x ring per NWS W stages");
  const uint64_t xd0 = mkdesc(xs0);
#pragma unroll 1
  for (int g2 = 0; g2 < NG; g2 += NWS) {
#pragma unroll
    for (int ws = 0; ws < NWS; ++ws) {
      const int g = g2 + ws;
      mbar_wait(su32(&wfull[ws]), (g / NWS) & 1);
      const uint32_t wa = base + ws * WS + wg * (4 * W12) + t * 16;
      uint4 R[4][3];
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        R[kk][0] = lds128(wa + kk * W12);
        R[kk][1] = lds128(wa + kk * W12 + 2048);
        R[kk][2] = lds128(wa + kk * W12 + 4096);
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(su32(&wempty[ws]));   // the codes are in registers: the W stage is free
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        const int xsi = 4 * ws + kk, kb = 4 * g + kk;   // xsi: compile-time
        uint4 (&A)[4] = (kk & 1) ? A1 : A0;               // double-buffered A sets (RS hazard rule)
        const uint4 (&P)[4] = (kk & 1) ? A0 : A1;
        A[0] = dec12(R[kk][0].x, R[kk][0].y, R[kk][2].x);
        A[1] = dec12(R[kk][0].z, R[kk][0].w, R[kk][2].y);
        A[2] = dec12(R[kk][1].x, R[kk][1].y, R[kk][2].z);
        A[3] = dec12(R[kk][1].z, R[kk][1].w, R[kk][2].w);
        if (__builtin_expect((e0 >> 21) == (uint32_t)kb, 0)) {   // <= 2 escapes per thread and k-block (prepare)
          pm_patch(A, e0);
          e0 = e1; e1 = e2; e2 = e3; e3 = 0xFFFFFFFFu;
          if ((e0 >> 21) == (uint32_t)kb) {
            pm_patch(A, e0);
            e0 = e1; e1 = e2; e2 = 0xFFFFFFFFu;
          }
        }
        // the x stage only now: decode + patch above overlap the wait for the data
        mbar_wait(su32(&xfull[xsi]), (g / NWS) & 1);
        wg_fence();
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          wgmma_rs<T>(d, A[k], xd0 + (uint64_t)((xsi * XB) >> 4) + 2 * k);
        }
        wg_commit();
        wg_wait<1>();   // the group of k-block kb - 1 (A set P) retired: its x stage is free, P may be rewritten
#pragma unroll
        for (int k = 0; k < 4; ++k) asm volatile("" :: "r"(P[k].x), "r"(P[k].y), "r"(P[k].z), "r"(P[k].w));
        if (kb >= 1) {
          __syncwarp();
          if (lane == 0) mbar_arrive(su32(&xempty[(xsi + NXS - 1) % NXS]));
        }
      }
    }
  }
  wg_wait<0>();
  if (wg != (int)cr) {
    // pusher: done with the ring (tell the owner), then push the fp32 partial into the peer's rcv
    asm volatile("bar.arrive 1, 256;" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");   // the peer's rbar is initialized
    mbar_wait_cluster(su32(&rfree), 0);   // the peer's W stage 0 (its rcv) is free
    const uint32_t peer = cr ^ 1u;
    const uint32_t rb = mapa(su32(&rbar), peer);
#pragma unroll
    for (int i = 0; i < T / 8; ++i)
      st_async_v4(mapa(rcv_s + (uint32_t)(i * 128 + t) * 16u, peer), d[4 * i], d[4 * i + 1], d[4 * i + 2], d[4 * i + 3], rb);
    pdl_trigger(pdlf, 0);
    return;
  }
  asm volatile("bar.sync 1, 256;" ::: "memory");   // both warpgroups' wgmmas retired, every TMA landed: the ring is free
  mbar_wait_cluster(su32(&rbar), 0);
  {
    const float4* rv = reinterpret_cast<const float4*>(smo + (rcv_s - su32(smo))) + t;
#pragma unroll
    for (int i = 0; i < T / 8; ++i) {
      const float4 v = rv[i * 128];
      d[4 * i] += v.x; d[4 * i + 1] += v.y; d[4 * i + 2] += v.z; d[4 * i + 3] += v.w;
    }
  }
  if constexpr (NGRP > 1) {   // cross-cluster K reduction, ticket first (NGRP == 2: one partial slot per tile)
    static_assert(NGRP == 2, "pm: ticket-first reduction for 2 cluster groups");
    const int tile = 2 * pair + (int)cr;
    __shared__ int pm_first;
    if (t == 0) pm_first = atomicAdd(cnt + tile, 1) == 0;
    asm volatile("bar.sync 2, 128;" ::: "memory");
    float4* slot = scr + (size_t)tile * (T / 8) * 128 + t;
    int* flag = cnt + N / 64 + tile;
    if (pm_first) {   // publish, then raise the flag
#pragma unroll
      for (int i = 0; i < T / 8; ++i) __stcg(slot + i * 128, make_float4(d[4 * i], d[4 * i + 1], d[4 * i + 2], d[4 * i + 3]));
      __threadfence();
      asm volatile("bar.sync 2, 128;" ::: "memory");
      if (t == 0) asm volatile("st.release.gpu.global.b32 [%0], %1;" :: "l"(flag), "r"(1) : "memory");
      pdl_trigger(pdlf, 0);
      return;
    }
    if (t == 0) {   // the second arriver: wait for the first's partial, then reset ticket and flag for the next launch
      int f = 0;
#pragma unroll 1
      for (;;) {
        asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(f) : "l"(flag) : "memory");
        if (f) break;
        __nanosleep(32);
      }
      asm volatile("st.relaxed.gpu.global.b32 [%0], %1;" :: "l"(flag), "r"(0) : "memory");
      asm volatile("st.relaxed.gpu.global.b32 [%0], %1;" :: "l"(cnt + tile), "r"(0) : "memory");
    }
    asm volatile("bar.sync 2, 128;" ::: "memory");
#pragma unroll
    for (int i = 0; i < T / 8; ++i) {
      const float4 v = __ldcg(slot + i * 128);
      d[4 * i] += v.x; d[4 * i + 1] += v.y; d[4 * i + 2] += v.z; d[4 * i + 3] += v.w;
    }
  }
  // stage bf16 [128 tokens][64 rows] (128 B per token, 16 B chunk c = 8 rows at ((c ^ tok) & 7) << 4) with stmatrix.trans
  {
    const int q4 = warp & 3, mi = lane >> 3, jr = lane & 7;
#pragma unroll
    for (int nb = 0; nb < T / 8; nb += 2) {
      const int tokm = (nb + (mi >> 1)) * 8 + jr, c = 2 * q4 + (mi & 1);
      const uint32_t addr = stg_s + tokm * 128 + (((c ^ tokm) & 7) << 4);
      pm_stsm_x4_trans(addr, pm_pack_bf2(d[4 * nb] * oscale, d[4 * nb + 1] * oscale),
                       pm_pack_bf2(d[4 * nb + 2] * oscale, d[4 * nb + 3] * oscale),
                       pm_pack_bf2(d[4 * nb + 4] * oscale, d[4 * nb + 5] * oscale),
                       pm_pack_bf2(d[4 * nb + 6] * oscale, d[4 * nb + 7] * oscale));
    }
  }
  asm volatile("bar.sync 2, 128;" ::: "memory");
  {
    const int tile = 2 * pair + (int)cr;
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      const int f = t + 128 * u, tokm = f >> 3, c = f & 7;
      if (tokm < m) {
        const uint4 v = lds128(stg_s + tokm * 128 + (((c ^ tokm) & 7) << 4));
        *reinterpret_cast<uint4*>(out + (size_t)tokm * N + 64 * tile + 8 * c) = v;
      }
    }
  }
  pdl_trigger(pdlf, 0);
}

template <int NWS, int NXS, int KH, int NGRP>
void launch_pm2(const torch::Tensor& wq, const torch::Tensor& ept, const torch::Tensor& x, torch::Tensor& out, int m, int n,
               double oscale, int pdl, int ncta_il, int kpc_il, int sil, const torch::Tensor& scr, const torch::Tensor& cnt) {
  const int K = x.size(1), KBT = K / 64;
  TORCH_CHECK(K % 64 == 0 && KBT == 2 * NGRP * KH && m >= 1 && m <= 128 && n % 128 == 0 && out.size(1) == n &&
              x.stride(1) == 1, "pm: shape");
  TORCH_CHECK(sil >= 1 && (KBT / sil) % KH == 0, "pm: slices");
  TORCH_CHECK(NGRP == 1 || (scr.dtype() == torch::kFloat32 && scr.numel() >= (int64_t)(n / 64) * 64 * 128 &&
                            cnt.dtype() == torch::kInt32 && cnt.numel() >= 2 * (n / 64)), "pm: scratch");
  TORCH_CHECK(ncta_il == 0 || (ncta_il >= n / 64 && kpc_il % 4 == 0 && KH % kpc_il == 0), "pm: interleave");
  TORCH_CHECK(ept.dtype() == torch::kInt32 && ept.numel() >= (int64_t)(n / 64) * 192, "pm: escape block");
  CUtensorMap xm;
  {
    cuuint64_t gdim[3] = {64, (cuuint64_t)m, (cuuint64_t)KBT};
    cuuint64_t gstr[2] = {(cuuint64_t)x.stride(0) * 2, 128};
    cuuint32_t box[3] = {64, (cuuint32_t)m, 1};   // exactly m token rows: no out-of-bounds fill
    cuuint32_t es[3] = {1, 1, 1};
    const CUresult r = get_encode7()(&xm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, x.data_ptr(), gdim, gstr, box, es,
                                     CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                                     CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(r == CUDA_SUCCESS, "pm: x tensor map failed: ", (int)r);
  }
  const int smem = 1024 + NWS * 8 * 6144 + NXS * 128 * 128;   // the peer's partial lands in W stage 0
  auto kern = pm2_kernel<NWS, NXS, KH, NGRP>;
  static bool attr = false;
  if (!attr) {
    const cudaError_t e = cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    TORCH_CHECK(e == cudaSuccess, "cudaFuncSetAttribute: ", cudaGetErrorString(e));
    attr = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(n / 64 * NGRP);   // n / 128 pairs x NGRP groups x 2 ranks (K parts 2 cg + cr)
  cfg.blockDim = dim3(288);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at[2];
  int na = 0;
  at[na].id = cudaLaunchAttributeClusterDimension;
  at[na].val.clusterDim.x = 2; at[na].val.clusterDim.y = 1; at[na].val.clusterDim.z = 1;
  ++na;
  if (pdl & 1) {
    at[na].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[na].val.programmaticStreamSerializationAllowed = 1;
    ++na;
  }
  cfg.attrs = at;
  cfg.numAttrs = na;
  const cudaError_t err = cudaLaunchKernelEx(&cfg, kern, (const uint8_t*)wq.data_ptr(), (const uint32_t*)ept.data_ptr(),
                                             xm, reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), m, n, (float)oscale, pdl,
                                             ncta_il, kpc_il, sil, reinterpret_cast<float4*>(scr.data_ptr()),
                                             reinterpret_cast<int*>(cnt.data_ptr()));
  TORCH_CHECK(err == cudaSuccess, "pm launch failed: ", cudaGetErrorString(err));
}
// pm3: the pooler's pm above m 128: two token tiles of T 96 / 128 per CTA pair, K halves on the pair, escape blocks
// per (pair, K half) of <= 128 entries (bit 31 = a thread's last).
template <int NWS, int NXS, int KH, int NGRP, int SPLIT, int T, int TT>
__global__ void __launch_bounds__(288, 1)
pm3_kernel(const uint8_t* __restrict__ wq, const uint32_t* __restrict__ esc, const __grid_constant__ CUtensorMap xmapA,
          const __grid_constant__ CUtensorMap xmapB, __nv_bfloat16* __restrict__ out, int m, int N, float oscale, int pdlf,
          int ncta_il, int kpc_il, int sil, float4* __restrict__ scr, int* __restrict__ cnt) {
  constexpr int W12 = 6144, WS = 8 * W12, XB = T * 128, NG = KH / 4, NKP = NGRP * SPLIT, KBT = NKP * KH;
  static_assert(KH % 4 == 0 && NWS >= 2 && NXS >= 4 && NG >= NWS && KH >= NXS && 64 * T * 4 <= WS, "pm tiling");
  static_assert((SPLIT == 1 || SPLIT == 2) && (SPLIT == 2 || NGRP == 1) && (T == 96 || T == 128) && (TT == 1 || TT == 2),
                "pm shapes");
  extern __shared__ uint8_t smo[];
  __shared__ __align__(8) uint64_t wfull[NWS], wempty[NWS], xfull[NXS], xempty[NXS], rbar, rfree, ebar;
  __shared__ __align__(16) uint32_t escb[192];   // [0, 64): start-index bytes per MMA thread (0xFF none); [64, 192): entries
  const uint32_t base = (su32(smo) + 1023u) & ~1023u;
  const uint32_t xs0 = base + NWS * WS, rcv_s = base;   // SPLIT 2: the peer's fp32 partial lands in W stage 0
  constexpr int GL0 = ((NG - 1) / NWS) * NWS;   // the last W stage held in buffer 0
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  uint32_t cr = 0;
  if constexpr (SPLIT == 2) asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(cr));
  const int pair = blockIdx.x / (SPLIT * NGRP * TT), tt = (blockIdx.x / (SPLIT * NGRP)) % TT;
  const int cg = (blockIdx.x / SPLIT) % NGRP, kq = cg * SPLIT + (int)cr, kbase = kq * KH;
  const int tok0 = tt * T, rows = (m - tok0) < T ? (m - tok0) : T;   // this CTA's token rows
  const CUtensorMap* xmp = tt ? &xmapB : &xmapA;
  auto issue_w = [&](int g, uint64_t pol) {
    const int s = g % NWS;
    const uint32_t fb = su32(&wfull[s]), dst = base + s * WS;
    const int kb = kbase + 4 * g;
    mbar_arrive_tx(fb, WS);
    if (ncta_il != 0 && sil == 1 && kpc_il == 4) {   // S 1 interleave, KPC 4: tiles 2 p, 2 p + 1 of a chunk are adjacent
      bulk_g2s(dst, wq + ((size_t)(kb >> 2) * ncta_il + 2 * pair) * (size_t)(4 * W12), WS, fb, pol);
    } else if (ncta_il != 0) {   // interleave with sil slices: chunk lkb / kpc of CTA tile * sil + slice (4 k-blocks contiguous)
      const int ksl = KBT / sil, slice = kb / ksl, lkb = kb % ksl;
      const size_t cb = (size_t)kpc_il * W12, off = (size_t)(lkb % kpc_il) * W12, j = (size_t)(lkb / kpc_il) * ncta_il;
      bulk_g2s(dst, wq + (j + (size_t)(2 * pair) * sil + slice) * cb + off, 4 * W12, fb, pol);
      bulk_g2s(dst + 4 * W12, wq + (j + (size_t)(2 * pair + 1) * sil + slice) * cb + off, 4 * W12, fb, pol);
    } else {                             // contiguous [N/64][K/64][6144]
      bulk_g2s(dst, wq + ((size_t)(2 * pair) * KBT + kb) * W12, 4 * W12, fb, pol);
      bulk_g2s(dst + 4 * W12, wq + ((size_t)(2 * pair + 1) * KBT + kb) * W12, 4 * W12, fb, pol);
    }
  };
  auto issue_x = [&](int c) {
    const int s = c % NXS;
    const uint32_t fb = su32(&xfull[s]);
    mbar_arrive_tx(fb, rows * 128);   // the box holds exactly this tile's token rows
    asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];"
                 :: "r"(xs0 + s * XB), "l"(xmp), "r"(0), "r"(tok0), "r"(kbase + c), "r"(fb) : "memory");
  };
  if (tid == 256) {
#pragma unroll
    for (int i = 0; i < NWS; ++i) { mbar_init(su32(&wfull[i]), 1); mbar_init(su32(&wempty[i]), 8); }
#pragma unroll
    for (int i = 0; i < NXS; ++i) { mbar_init(su32(&xfull[i]), 1); mbar_init(su32(&xempty[i]), 8); }
    mbar_init(su32(&rbar), 1);
    mbar_init(su32(&rfree), 1);
    mbar_init(su32(&ebar), 1);
    if constexpr (SPLIT == 2) mbar_arrive_tx(su32(&rbar), 64 * T * 4);   // the peer's fp32 partial of my owned tile
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    // early issue (the init thread, before any CTA- or cluster-wide barrier): W0, then x0..x3 so that
    // k-block 0 does not queue behind W1; x only without PDL (with PDL it waits for the primary in the producer)
    const uint64_t pol = pol_first();
    issue_w(0, pol);
    mbar_arrive_tx(su32(&ebar), 192 * 4);
    bulk_g2s(su32(escb), esc + (size_t)(pair * NKP + kq) * 192, 192 * 4, su32(&ebar), pol);   // prepared (weights-only)
    if (!(pdlf & 1)) {
      asm volatile("prefetch.tensormap [%0];" :: "l"(xmp) : "memory");
#pragma unroll 1
      for (int c = 0; c < 4; ++c) issue_x(c);
    }
#pragma unroll 1
    for (int g = 1; g < NWS; ++g) issue_w(g, pol);
    if (!(pdlf & 1)) {
#pragma unroll 1
      for (int c = 4; c < NXS; ++c) issue_x(c);
    }
  }
  __syncthreads();
  // SPLIT 2: the peer touches my rbar / rfree / W stage 0 only after barrier.cluster.wait: arrive now (relaxed: the
  // init fence above publishes the barriers), wait right before the first remote access
  if constexpr (SPLIT == 2) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  if (warp == 8) {
    if (lane == 0) {
      const uint64_t pol = pol_first();
      if (pdlf & 1) {
        pdl_wait(pdlf);   // x may be the PDL primary's output: TMA only (never the non-coherent path)
        asm volatile("prefetch.tensormap [%0];" :: "l"(xmp) : "memory");
#pragma unroll 1
        for (int c = 0; c < NXS; ++c) issue_x(c);
      }
      int gw = NWS, cx = NXS;
#pragma unroll 1
      while (gw < NG || cx < KH) {
        if (gw < NG && mbar_test(su32(&wempty[gw % NWS]), ((gw / NWS) - 1) & 1)) { issue_w(gw, pol); ++gw; }
        if (cx < KH && mbar_test(su32(&xempty[cx % NXS]), ((cx / NXS) - 1) & 1)) { issue_x(cx); ++cx; }
      }
      if constexpr (SPLIT == 2) {
        // W stage 0 is free once the MMA warps took the codes of its last stage: the peer may push its partial there
        mbar_wait(su32(&wempty[0]), (GL0 / NWS) & 1);
        asm volatile("barrier.cluster.wait.acquire;" ::: "memory");   // the peer's rfree is initialized
        asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];" :: "r"(mapa(su32(&rfree), cr ^ 1u)) : "memory");
      }
    } else {
      pdl_wait(pdlf);
    }
    pdl_trigger(pdlf, 1);
    return;
  }
  // MMA warpgroups: wg = the tile within the pair, t = thread in the warpgroup
  const int wg = warp >> 2, t = tid & 127;
  uint32_t e[8];   // this thread's escapes (kb order; 0xFFFFFFFF = none)
#pragma unroll
  for (int i = 0; i < 8; ++i) e[i] = 0xFFFFFFFFu;
  float d[T / 2];
#pragma unroll
  for (int i = 0; i < T / 2; ++i) d[i] = 0.f;
  uint4 A0[4], A1[4];
  // zero the x stages' token rows rows..T-1 once (the x boxes carry exactly this tile's rows: no out-of-bounds fill)
  if (rows < T) {
    const int pad = (T - rows) * 8;   // 16 B chunks per stage
    for (int i = tid; i < NXS * pad; i += 256) {
      const int s = i / pad, r = i % pad;
      asm volatile("st.shared.v4.u32 [%0], {%1, %1, %1, %1};" :: "r"(xs0 + s * XB + rows * 128 + r * 16), "r"(0) : "memory");
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");   // generic zeros -> the wgmma (async proxy) reads
    asm volatile("bar.sync 1, 256;" ::: "memory");
  }
  mbar_wait(su32(&ebar), 0);   // the escape block landed (issued right after W stage 0)
  {
    const int st0 = (int)((escb[tid >> 2] >> (8 * (tid & 3))) & 0xFFu);
    if (st0 != 0xFF) {
      bool more = true;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        if (more) {
          const uint32_t v = escb[64 + ((st0 + i) & 127)];
          e[i] = v & 0x7FFFFFFFu;
          more = (v >> 31) == 0u;
        }
      }
    }
  }
  // k-steps unrolled over one turn of both rings (NWS W stages x 4 k-blocks = NXS x stages): every stage index is a
  // compile-time constant, so the B descriptors are immediates
  static_assert(NXS == 4 * NWS && NG % NWS == 0, "pm: one turn of the x ring per NWS W stages");
  const uint64_t xd0 = mkdesc(xs0);
#pragma unroll 1
  for (int g2 = 0; g2 < NG; g2 += NWS) {
#pragma unroll
    for (int ws = 0; ws < NWS; ++ws) {
      const int g = g2 + ws;
      mbar_wait(su32(&wfull[ws]), (g / NWS) & 1);
      const uint32_t wa = base + ws * WS + wg * (4 * W12) + t * 16;
      uint4 R[4][3];
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        R[kk][0] = lds128(wa + kk * W12);
        R[kk][1] = lds128(wa + kk * W12 + 2048);
        R[kk][2] = lds128(wa + kk * W12 + 4096);
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(su32(&wempty[ws]));   // the codes are in registers: the W stage is free
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        const int xsi = 4 * ws + kk, kb = 4 * g + kk;   // xsi: compile-time
        uint4 (&A)[4] = (kk & 1) ? A1 : A0;               // double-buffered A sets (RS hazard rule)
        const uint4 (&P)[4] = (kk & 1) ? A0 : A1;
        A[0] = dec12(R[kk][0].x, R[kk][0].y, R[kk][2].x);
        A[1] = dec12(R[kk][0].z, R[kk][0].w, R[kk][2].y);
        A[2] = dec12(R[kk][1].x, R[kk][1].y, R[kk][2].z);
        A[3] = dec12(R[kk][1].z, R[kk][1].w, R[kk][2].w);
        if (__builtin_expect((e[0] >> 21) == (uint32_t)kb, 0)) {   // <= 2 escapes per thread and k-block (prepare)
          pm_patch(A, e[0]);
#pragma unroll
          for (int i = 0; i < 7; ++i) e[i] = e[i + 1];
          e[7] = 0xFFFFFFFFu;
          if ((e[0] >> 21) == (uint32_t)kb) {
            pm_patch(A, e[0]);
#pragma unroll
            for (int i = 0; i < 7; ++i) e[i] = e[i + 1];
            e[7] = 0xFFFFFFFFu;
          }
        }
        // the x stage only now: decode + patch above overlap the wait for the data
        mbar_wait(su32(&xfull[xsi]), (g / NWS) & 1);
        wg_fence();
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          wgmma_rs<T>(d, A[k], xd0 + (uint64_t)((xsi * XB) >> 4) + 2 * k);
        }
        wg_commit();
        wg_wait<1>();   // the group of k-block kb - 1 (A set P) retired: its x stage is free, P may be rewritten
#pragma unroll
        for (int k = 0; k < 4; ++k) asm volatile("" :: "r"(P[k].x), "r"(P[k].y), "r"(P[k].z), "r"(P[k].w));
        if (kb >= 1) {
          __syncwarp();
          if (lane == 0) mbar_arrive(su32(&xempty[(xsi + NXS - 1) % NXS]));
        }
      }
    }
  }
  wg_wait<0>();
  int tile;
  uint32_t stg_s;
  if constexpr (SPLIT == 2) {
    if (wg != (int)cr) {
      // pusher: done with the ring (tell the owner), then push the fp32 partial into the peer's rcv
      asm volatile("bar.arrive 1, 256;" ::: "memory");
      asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");   // the peer's rbar is initialized
      mbar_wait_cluster(su32(&rfree), 0);   // the peer's W stage 0 (its rcv) is free
      const uint32_t peer = cr ^ 1u;
      const uint32_t rb = mapa(su32(&rbar), peer);
#pragma unroll
      for (int i = 0; i < T / 8; ++i)
        st_async_v4(mapa(rcv_s + (uint32_t)(i * 128 + t) * 16u, peer), d[4 * i], d[4 * i + 1], d[4 * i + 2], d[4 * i + 3], rb);
      pdl_trigger(pdlf, 0);
      return;
    }
    asm volatile("bar.sync 1, 256;" ::: "memory");   // both warpgroups' wgmmas retired, every TMA landed: the ring is free
    mbar_wait_cluster(su32(&rbar), 0);
    {
      const float4* rv = reinterpret_cast<const float4*>(smo + (rcv_s - su32(smo))) + t;
#pragma unroll
      for (int i = 0; i < T / 8; ++i) {
        const float4 v = rv[i * 128];
        d[4 * i] += v.x; d[4 * i + 1] += v.y; d[4 * i + 2] += v.z; d[4 * i + 3] += v.w;
      }
    }
    tile = 2 * pair + (int)cr;
    stg_s = base + WS;   // W stage 1 (W stage 0 holds rcv)
    if constexpr (NGRP > 1) {   // cross-cluster K reduction, ticket first (NGRP == 2: one partial slot per tile)
      static_assert(NGRP == 2 && TT == 1, "pm: ticket-first reduction for 2 cluster groups, one token tile");
      __shared__ int pm_first;
      if (t == 0) pm_first = atomicAdd(cnt + tile, 1) == 0;
      asm volatile("bar.sync 2, 128;" ::: "memory");
      float4* slot = scr + (size_t)tile * (T / 8) * 128 + t;
      int* flag = cnt + N / 64 + tile;
      if (pm_first) {   // publish, then raise the flag
#pragma unroll
        for (int i = 0; i < T / 8; ++i) __stcg(slot + i * 128, make_float4(d[4 * i], d[4 * i + 1], d[4 * i + 2], d[4 * i + 3]));
        __threadfence();
        asm volatile("bar.sync 2, 128;" ::: "memory");
        if (t == 0) asm volatile("st.release.gpu.global.b32 [%0], %1;" :: "l"(flag), "r"(1) : "memory");
        pdl_trigger(pdlf, 0);
        return;
      }
      if (t == 0) {   // the second arriver: wait for the first's partial, then reset ticket and flag for the next launch
        int f = 0;
#pragma unroll 1
        for (;;) {
          asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(f) : "l"(flag) : "memory");
          if (f) break;
          __nanosleep(32);
        }
        asm volatile("st.relaxed.gpu.global.b32 [%0], %1;" :: "l"(flag), "r"(0) : "memory");
        asm volatile("st.relaxed.gpu.global.b32 [%0], %1;" :: "l"(cnt + tile), "r"(0) : "memory");
      }
      asm volatile("bar.sync 2, 128;" ::: "memory");
#pragma unroll
      for (int i = 0; i < T / 8; ++i) {
        const float4 v = __ldcg(slot + i * 128);
        d[4 * i] += v.x; d[4 * i + 1] += v.y; d[4 * i + 2] += v.z; d[4 * i + 3] += v.w;
      }
    }
  } else {
    asm volatile("bar.sync 1, 256;" ::: "memory");   // both warpgroups' wgmmas retired, every TMA landed: the ring is free
    tile = 2 * pair + wg;
    stg_s = base + wg * WS;   // SPLIT 1: each warpgroup stages its own tile in its W stage
  }
  // stage bf16 [T tokens][64 rows] (128 B per token, 16 B chunk c = 8 rows at ((c ^ tok) & 7) << 4) with stmatrix.trans
  {
    const int q4 = warp & 3, mi = lane >> 3, jr = lane & 7;
#pragma unroll
    for (int nb = 0; nb < T / 8; nb += 2) {
      const int tokm = (nb + (mi >> 1)) * 8 + jr, c = 2 * q4 + (mi & 1);
      const uint32_t addr = stg_s + tokm * 128 + (((c ^ tokm) & 7) << 4);
      pm_stsm_x4_trans(addr, pm_pack_bf2(d[4 * nb] * oscale, d[4 * nb + 1] * oscale),
                       pm_pack_bf2(d[4 * nb + 2] * oscale, d[4 * nb + 3] * oscale),
                       pm_pack_bf2(d[4 * nb + 4] * oscale, d[4 * nb + 5] * oscale),
                       pm_pack_bf2(d[4 * nb + 6] * oscale, d[4 * nb + 7] * oscale));
    }
  }
  asm volatile("bar.sync %0, 128;" :: "r"(SPLIT == 2 ? 2 : 2 + wg) : "memory");
#pragma unroll
  for (int u = 0; u < T / 16; ++u) {
    const int f = t + 128 * u, tokm = f >> 3, c = f & 7;
    if (tokm < rows) {
      const uint4 v = lds128(stg_s + tokm * 128 + (((c ^ tokm) & 7) << 4));
      *reinterpret_cast<uint4*>(out + (size_t)(tok0 + tokm) * N + 64 * tile + 8 * c) = v;
    }
  }
  pdl_trigger(pdlf, 0);
}

template <int NWS, int NXS, int KH, int NGRP, int SPLIT, int T, int TT>
void launch_pm3(const torch::Tensor& wq, const torch::Tensor& ept, const torch::Tensor& x, torch::Tensor& out, int m, int n,
               double oscale, int pdl, int ncta_il, int kpc_il, int sil, const torch::Tensor& scr, const torch::Tensor& cnt) {
  constexpr int NKP = NGRP * SPLIT;
  const int K = x.size(1), KBT = K / 64;
  TORCH_CHECK(K % 64 == 0 && KBT == NKP * KH && m >= 1 && m <= T * TT && (TT == 1 || m > T) && n % 128 == 0 &&
              out.size(1) == n && x.stride(1) == 1, "pm: shape");
  TORCH_CHECK(sil >= 1 && (KBT / sil) % KH == 0, "pm: slices");
  TORCH_CHECK(ncta_il == 0 || (ncta_il >= n / 64 && kpc_il % 4 == 0 && KH % kpc_il == 0), "pm: interleave");
  TORCH_CHECK(ept.dtype() == torch::kInt32 && ept.numel() >= (int64_t)(n / 128) * NKP * 192, "pm: escape blocks");
  TORCH_CHECK(NGRP == 1 || (scr.dtype() == torch::kFloat32 && scr.numel() >= (int64_t)(n / 64) * 64 * T &&
                            cnt.dtype() == torch::kInt32 && cnt.numel() >= 2 * (n / 64)), "pm: scratch");
  auto enc = [&](CUtensorMap* xm, int rows) {   // x as {64 elements, m tokens, KBT k-blocks}; box = rows tokens of one k-block
    cuuint64_t gdim[3] = {64, (cuuint64_t)m, (cuuint64_t)KBT};
    cuuint64_t gstr[2] = {(cuuint64_t)x.stride(0) * 2, 128};
    cuuint32_t box[3] = {64, (cuuint32_t)rows, 1};
    cuuint32_t es[3] = {1, 1, 1};
    const CUresult r = get_encode7()(xm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, x.data_ptr(), gdim, gstr, box, es,
                                     CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                                     CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(r == CUDA_SUCCESS, "pm: x tensor map failed: ", (int)r);
  };
  CUtensorMap xa, xb;   // token tile 0: min(m, T) rows; tile 1: m - T rows (exactly in bounds)
  enc(&xa, m < T ? m : T);
  enc(&xb, TT == 2 ? m - T : (m < T ? m : T));
  const int smem = 1024 + NWS * 8 * 6144 + NXS * T * 128;
  auto kern = pm3_kernel<NWS, NXS, KH, NGRP, SPLIT, T, TT>;
  static bool attr = false;
  if (!attr) {
    const cudaError_t e = cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    TORCH_CHECK(e == cudaSuccess, "cudaFuncSetAttribute: ", cudaGetErrorString(e));
    attr = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(n / 128 * TT * NGRP * SPLIT);   // pairs x token tiles x cluster groups x ranks
  cfg.blockDim = dim3(288);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at[2];
  int na = 0;
  if (SPLIT == 2) {
    at[na].id = cudaLaunchAttributeClusterDimension;
    at[na].val.clusterDim.x = 2; at[na].val.clusterDim.y = 1; at[na].val.clusterDim.z = 1;
    ++na;
  }
  if (pdl & 1) {
    at[na].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[na].val.programmaticStreamSerializationAllowed = 1;
    ++na;
  }
  cfg.attrs = at;
  cfg.numAttrs = na;
  const cudaError_t err = cudaLaunchKernelEx(&cfg, kern, (const uint8_t*)wq.data_ptr(), (const uint32_t*)ept.data_ptr(),
                                             xa, xb, reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), m, n, (float)oscale,
                                             pdl, ncta_il, kpc_il, sil, reinterpret_cast<float4*>(scr.data_ptr()),
                                             reinterpret_cast<int*>(cnt.data_ptr()));
  TORCH_CHECK(err == cudaSuccess, "pm launch failed: ", cudaGetErrorString(err));
}
void pm_run(torch::Tensor wq, torch::Tensor ept, torch::Tensor x, torch::Tensor out, int64_t m, double oscale, int64_t pdl,
            int64_t ncta_il, int64_t kpc_il, int64_t cfg, int64_t sil, torch::Tensor scr, torch::Tensor cnt) {
  const int n = out.size(1), kbt = x.size(1) / 64;
  TORCH_CHECK(cfg == 28, "pm: unbuilt cfg ", cfg);   // NWS 2 x 48 KB W stages, NXS 8 x 16 KB x stages
  switch (kbt) {   // K 4096: the unpooler; K 8192: the pooler (2 cluster groups, NGRP 2)
    case 64: launch_pm<2, 8, 32>(wq, ept, x, out, (int)m, n, oscale, (int)pdl, (int)ncta_il, (int)kpc_il); break;
    case 128:
      if (m <= 128) launch_pm2<2, 8, 32, 2>(wq, ept, x, out, (int)m, n, oscale, (int)pdl, (int)ncta_il, (int)kpc_il, (int)sil, scr, cnt);
      else if (m <= 192) launch_pm3<2, 8, 64, 1, 2, 96, 2>(wq, ept, x, out, (int)m, n, oscale, (int)pdl, (int)ncta_il, (int)kpc_il, (int)sil, scr, cnt);
      else launch_pm3<2, 8, 64, 1, 2, 128, 2>(wq, ept, x, out, (int)m, n, oscale, (int)pdl, (int)ncta_il, (int)kpc_il, (int)sil, scr, cnt);
      break;
    default: TORCH_CHECK(false, "pm: unsupported K ", x.size(1));
  }
}

void pr12_run(torch::Tensor wq, torch::Tensor esc, torch::Tensor x, torch::Tensor out, int64_t m, double oscale, int64_t cfg,
              int64_t pdl, int64_t ncta_il) {
  const int n = out.size(1);
  switch (cfg) {
#define PR(CODE, T, S, KPC, NSL, KBT) case CODE: launch_pr12<T, S, KPC, NSL, KBT>(wq, esc, x, out, (int)m, n, oscale, (int)pdl, (int)ncta_il); break;
    PR(820404128,8,2,4,4,128) PR(830404128,8,3,4,4,128) PR(1610404064,16,1,4,4,64) PR(1620404128,16,2,4,4,128) PR(1630404128,16,3,4,4,128) PR(2410404064,24,1,4,4,64) PR(2420404128,24,2,4,4,128) PR(2430404128,24,3,4,4,128) PR(3210404064,32,1,4,4,64) PR(3220404128,32,2,4,4,128) PR(3230404128,32,3,4,4,128)
#undef PR
    default: TORCH_CHECK(false, "unknown pr12 config ", cfg);
  }
}

}  // namespace OKC_NS
"""
P7_CPP = ("namespace OKC_NS { void pr12_run(torch::Tensor wq, torch::Tensor esc, torch::Tensor x, torch::Tensor out, "
          "int64_t m, double oscale, int64_t cfg, int64_t pdl, int64_t ncta_il); "
          "void pm_run(torch::Tensor wq, torch::Tensor ept, torch::Tensor x, torch::Tensor out, int64_t m, double oscale, "
          "int64_t pdl, int64_t ncta_il, int64_t kpc_il, int64_t cfg, int64_t sil, torch::Tensor scr, torch::Tensor cnt); "
          "}\nusing OKC_NS::pr12_run; using OKC_NS::pm_run;")
# per layer: K / 64 and (S K slices, KPC k-blocks per ring slot, NSL slots); NT = ceil(m / 8) tokens tiles of 8
PR12_KBT = {"pooler": 128, "unpooler": 64, "qkv_gate": 128}
PR12_CFG = {"pooler": (2, 4, 4), "unpooler": (1, 4, 4), "qkv_gate": (3, 4, 4)}
PR12_NT = {"pooler": (1, 2, 3, 4), "unpooler": (2, 3, 4), "qkv_gate": (1, 2, 3, 4)}   # unpooler m <= 8: sk2
PM_CFG = 28   # NWS * 10 + NXS: 2 x 48 KB W stages + 8 x 16 KB x stages
PM_MMAX = {"unpooler": 128, "pooler": 127}   # the pooler at m 128 runs a pinned cuBLASLt plan
PM_HI = {"pooler": ((145, 159), (161, 213))}   # pm above 128 where SGLang's cuBLAS call has a cliff


def pr12_code(t, s, kpc, nsl, kbt):
    return (((t * 10 + s) * 100 + kpc) * 100 + nsl) * 1000 + kbt


def pack_pr12(w: torch.Tensor, S: int):
    """BF16 [N, K] -> (codes uint8 [N/64][K/64][3][128][16] in the wgmma A-register order, p, escape lists int32
    [N/64 * S][144][2]: 126 entries sorted by (row, col) + 2 pad + rowtab u16 [64] (first << 8 | count)) or None (a
    64-row tile holds more than 126 escapes in one K slice).
    Codes: CTA tile c, k-block kb, thread t = 32 w + l (g = l / 4, cc = l % 4), k16 step i, value v = row 64 c + 16 w +
    g + 8 ((v >> 1) & 1), col 64 kb + 16 i + 2 cc + (v & 1) + 8 (v >> 2); planes = the low bytes of steps 0-1, of steps
    2-3, then the 4 code words (dec12's layout). 2^p w must lie in [2^-15, 2) (p chosen per layer); an escape decodes
    as 2^-15 and its list entry is {row in tile << 16 | col in slice, fp32 bits of 2^p w}."""
    n, k = w.shape
    Ct, KB = n // 64, k // 64
    bits = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    sgn, ex, man = bits >> 15, (bits >> 7) & 0xFF, bits & 0x7F
    p = _window_p(ex)
    e2 = ex + p
    ok = (ex > 0) & (ex < 255) & (e2 >= 112) & (e2 <= 127)
    low = torch.where(ok, ((e2 & 1) << 7) | man, torch.zeros_like(man))
    nib = torch.where(ok, (sgn << 3) | ((e2 >> 1) - 56), torch.zeros_like(man))
    dev = w.device
    cI = torch.arange(Ct, device=dev).view(Ct, 1, 1, 1, 1)
    kbI = torch.arange(KB, device=dev).view(1, KB, 1, 1, 1)
    tI = torch.arange(128, device=dev).view(1, 1, 128, 1, 1)
    iI = torch.arange(4, device=dev).view(1, 1, 1, 4, 1)
    vI = torch.arange(8, device=dev).view(1, 1, 1, 1, 8)
    rows = 64 * cI + 16 * (tI >> 5) + ((tI & 31) >> 2) + 8 * ((vI >> 1) & 1)
    cols = 64 * kbI + 16 * iI + 2 * (tI & 3) + (vI & 1) + 8 * (vI >> 2)
    flat = (rows * k + cols).reshape(-1)
    lb = low.reshape(-1)[flat].view(Ct, KB, 128, 4, 8).to(torch.uint8)
    nb = nib.reshape(-1)[flat].view(Ct, KB, 128, 4, 8).to(torch.int64)
    q = torch.zeros((Ct, KB, 128, 4), dtype=torch.int64, device=dev)
    for i in range(4):
        a, b = nb[..., i], nb[..., 4 + i]
        q |= (a & 7) << (8 * i)
        q |= ((a >> 3) & 1) << (8 * i + 7)
        q |= (b & 7) << (8 * i + 4)
        q |= ((b >> 3) & 1) << ((8 * i + 11) % 32)
    q = _i32(q)
    codes = torch.stack((lb[:, :, :, 0:2, :].reshape(Ct, KB, 128, 16), lb[:, :, :, 2:4, :].reshape(Ct, KB, 128, 16),
                         q.view(torch.uint8).reshape(Ct, KB, 128, 16)), dim=2).contiguous().reshape(-1)
    # escape lists per (tile, K slice); slices: S 1 / 2 equal, S 3 = ranks 0, 1 ceil(KB / 3) rounded up to 4 k-blocks,
    # rank 2 the rest (the kernel's KS3 for KPC 4); cols are relative to their slice start
    if S == 3:
        ks3 = ((KB + 2) // 3 + 3) // 4 * 4
        starts = torch.tensor([0, ks3 * 64, 2 * ks3 * 64], device=dev)
    else:
        starts = torch.arange(S, device=dev) * (k // S)
    KS = k // S
    esc = (~ok).nonzero()
    rho, kap = esc[:, 0], esc[:, 1]
    tl = rho // 64
    sl = (torch.searchsorted(starts, kap, right=True) - 1) if S == 3 else kap // KS
    grp = tl * S + sl
    cnt = torch.bincount(grp, minlength=Ct * S)
    if esc.shape[0] and int(cnt.max()) > 126:   # the escape warps' 32 lanes take up to 4 entries each
        return None
    kin = kap - starts[sl]
    order = torch.argsort(grp * (1 << 30) + (rho % 64) * (1 << 20) + kin)
    rho, kap, grp, kin = rho[order], kap[order], grp[order], kin[order]
    rank = torch.arange(grp.numel(), device=dev) - torch.searchsorted(grp, grp)
    el = torch.zeros((Ct * S, 144, 2), dtype=torch.int64, device=dev)
    el[:, :128, 0] = 0xFFFF << 16
    el[grp, rank, 0] = ((rho % 64) << 16) | kin
    el[grp, rank, 1] = (w[rho, kap].float() * 2.0 ** p).view(torch.int32).to(torch.int64)
    # rowtab: u16 [64] per (tile, slice) after the entries: first entry << 8 | count, as int2 words 128..143
    key = grp * 64 + rho % 64
    rcnt = torch.bincount(key, minlength=Ct * S * 64).view(Ct * S, 64)
    first = torch.cumsum(rcnt, 1) - rcnt
    tab = ((first << 8) | rcnt).to(torch.int64).view(Ct * S, 16, 4)
    el[:, 128:, 0] = tab[..., 0] | (tab[..., 1] << 16)
    el[:, 128:, 1] = tab[..., 2] | (tab[..., 3] << 16)
    return codes, p, _i32(el)


def pr12_kslices(kb: int, S: int, kpc: int):
    """(k-blocks per slice, k-blocks of the last slice) as pr12_kernel splits K / 64 = kb (S 3: 2 x KS3 + the rest)."""
    if S == 3:
        ks = ((kb + 2) // 3 + kpc - 1) // kpc * kpc
        return ks, kb - 2 * ks
    return kb // S, kb // S


def pr12_interleave(codes: torch.Tensor, n: int, k: int, S: int, kpc: int):
    """pack_pr12's codes [N/64][K/64][6144 B] (CTA b = tile * S + slice reads its slice in chunks of kpc k-blocks) ->
    chunk-major [NC][N/64 * S][kpc * 6144 B], so at every ring step the grid reads one contiguous window. Slices
    shorter than NC chunks (S 3's last) are zero-padded (never read). Returns (codes_il, ncta)."""
    Ct, KB = n // 64, k // 64
    ks, klast = pr12_kslices(KB, S, kpc)
    assert ks % kpc == 0 and klast % kpc == 0 and klast <= ks, "pr12_interleave: slices must hold whole chunks"
    nc = ks // kpc
    cd = codes.view(Ct, KB, 6144)
    if S * ks != KB:
        cd = torch.cat((cd, torch.zeros((Ct, S * ks - KB, 6144), dtype=cd.dtype, device=cd.device)), dim=1)
    return cd.view(Ct, S, nc, kpc * 6144).permute(2, 0, 1, 3).contiguous().view(-1), Ct * S


def pr12_deinterleave(il: torch.Tensor, n: int, k: int, S: int, kpc: int) -> torch.Tensor:
    Ct, KB = n // 64, k // 64
    ks, _ = pr12_kslices(KB, S, kpc)
    nc = ks // kpc
    cd = il.view(nc, Ct, S, kpc * 6144).permute(1, 2, 0, 3).contiguous().view(Ct, S * ks, 6144)[:, :KB]
    return cd.contiguous().view(-1)


def pack_pm_ept(w: torch.Tensor, p: int, emax: int = 4, ngrp: int = 1):
    """Escape block per CTA for pm2 / pm (K halves on CTA pairs), int32 [n/64][192], TMA'd into smem with W stage 0:
    words [0, 64) = start-index bytes per MMA thread (0xFF = none), words [64, 192) = <= 64 entries {thread, kb << 21 |
    (4 k16 step + register) << 17 | half << 16 | bf16 bits of 2^p w} sorted by (thread, kb); thread = 128 (tile % 2) +
    the A-fragment owner of (row, col). None when a CTA has more than 64, a thread more than emax or more than 2 in one
    k-block, or a value 2^p w is not exactly a bf16."""
    n, k = w.shape
    kh = k // (2 * ngrp)
    bits = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    ex = (bits >> 7) & 0xFF
    e2 = ex + p
    ok = (ex > 0) & (ex < 255) & (e2 >= 112) & (e2 <= 127)   # pack_pr12's window: everything else is an escape
    ncta = n // 64 * ngrp
    blk = torch.zeros((ncta, 192), dtype=torch.int64, device=w.device)
    blk[:, :64] = 0xFFFFFFFF
    blk[:, 64::2] = 0xFFFFFFFF
    blk[:, 65::2] = 0xFFFFFFFF
    esc = (~ok).nonzero()
    if esc.shape[0]:
        rho, kap = esc[:, 0], esc[:, 1]
        val = w[rho, kap].float() * 2.0 ** p
        vb = val.view(torch.int32)
        if bool(((vb & 0xFFFF) != 0).any()) or not torch.equal(val.to(torch.bfloat16).float().view(torch.int32), vb):
            return None
        tile, r = rho // 64, rho % 64
        kq, kin = kap // kh, kap % kh
        kb, c = kin // 64, kin % 64
        thr = 128 * (tile % 2) + 32 * (r // 16) + 4 * (r % 8) + (c % 8) // 2
        idx = 4 * (c // 16) + 2 * ((c % 16) // 8) + (r % 16) // 8
        cta = ((tile // 2) * ngrp + kq // 2) * 2 + kq % 2
        key = cta * 256 + thr
        order = torch.argsort(key * 64 + kb)
        key, kb, idx, half, hb = key[order], kb[order], idx[order], (c % 2)[order], ((vb.long() >> 16) & 0xFFFF)[order]
        cta, thr = key // 256, key % 256
        rank = torch.arange(key.numel(), device=w.device) - torch.searchsorted(key, key)   # within the thread
        crank = torch.arange(key.numel(), device=w.device) - torch.searchsorted(cta, cta)   # within the CTA
        if int(rank.max()) >= emax or int(crank.max()) >= 64:
            return None
        if key.numel() > 2 and bool(((key[2:] == key[:-2]) & (kb[2:] == kb[:-2])).any()):
            return None   # the kernel patches at most two escapes per thread and k-block
        blk[cta, 64 + 2 * crank] = thr
        blk[cta, 65 + 2 * crank] = (kb << 21) | (idx << 17) | (half << 16) | hb
        first = rank == 0
        stt = torch.full((ncta, 256), 0xFF, dtype=torch.int64, device=w.device)
        stt[cta[first], thr[first]] = crank[first]
        sb = stt.view(ncta, 64, 4)
        blk[:, :64] = sb[..., 0] | (sb[..., 1] << 8) | (sb[..., 2] << 16) | (sb[..., 3] << 24)
    return _i32(blk)


def pack_pm_ept3(w: torch.Tensor, p: int, nkp: int, emax: int = 8):
    """Escape blocks for pm3 (the pooler above m 128), int32 [n/128 pairs * nkp K parts][192], one per (CTA pair rows,
    K part), shared by both token tiles of a pair: words [0, 64) = start-index bytes per MMA thread (0xFF = none),
    words [64, 192) = <= 128 entries {kb << 21 | (4 k16 step + register) << 17 | half << 16 | bf16 bits of 2^p w | bit
    31 on the thread's last entry} sorted by (thread, kb). None under the same limits as pack_pm_ept (128 per block)."""
    n, k = w.shape
    kp = k // nkp
    bits = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    ex = (bits >> 7) & 0xFF
    e2 = ex + p
    ok = (ex > 0) & (ex < 255) & (e2 >= 112) & (e2 <= 127)
    nblk = n // 128 * nkp
    blk = torch.full((nblk, 192), 0xFFFFFFFF, dtype=torch.int64, device=w.device)
    esc = (~ok).nonzero()
    if esc.shape[0]:
        rho, kap = esc[:, 0], esc[:, 1]
        val = w[rho, kap].float() * 2.0 ** p
        vb = val.view(torch.int32)
        if bool(((vb & 0xFFFF) != 0).any()) or not torch.equal(val.to(torch.bfloat16).float().view(torch.int32), vb):
            return None
        tile, r = rho // 64, rho % 64
        kq, kin = kap // kp, kap % kp
        kb, c = kin // 64, kin % 64
        thr = 128 * (tile % 2) + 32 * (r // 16) + 4 * (r % 8) + (c % 8) // 2
        idx = 4 * (c // 16) + 2 * ((c % 16) // 8) + (r % 16) // 8
        b = (tile // 2) * nkp + kq
        key = b * 256 + thr
        order = torch.argsort(key * 1024 + kb)
        key, kb, idx, half, hb = key[order], kb[order], idx[order], (c % 2)[order], ((vb.long() >> 16) & 0xFFFF)[order]
        b, thr = key // 256, key % 256
        rank = torch.arange(key.numel(), device=w.device) - torch.searchsorted(key, key)
        brank = torch.arange(key.numel(), device=w.device) - torch.searchsorted(b, b)
        if int(rank.max()) >= emax or int(brank.max()) >= 128:
            return None
        if key.numel() > 2 and bool(((key[2:] == key[:-2]) & (kb[2:] == kb[:-2])).any()):
            return None
        last = torch.ones_like(key, dtype=torch.bool)
        last[:-1] = key[1:] != key[:-1]
        blk[b, 64 + brank] = (kb << 21) | (idx << 17) | (half << 16) | hb | (last.long() << 31)
        first = rank == 0
        stt = torch.full((nblk, 256), 0xFF, dtype=torch.int64, device=w.device)
        stt[b[first], thr[first]] = brank[first]
        sb = stt.view(nblk, 64, 4)
        blk[:, :64] = sb[..., 0] | (sb[..., 1] << 8) | (sb[..., 2] << 16) | (sb[..., 3] << 24)
    return _i32(blk)


def prepare_pr12(weights, dev):
    """layer -> (codes interleaved per (S, KPC), p, escape lists, S) and the pm state."""
    st = {"pr12": {}, "pr12_il": {}, "pm_ept": {}, "pm_ept3": {}, "pm_scr": {}, "pm_codes": {}}
    for layer, (s0, kpc0, _) in PR12_CFG.items():
        pk = pack_pr12(weights[layer], s0)
        if pk is None:
            continue
        n0, k0 = weights[layer].shape
        cil, ncta = pr12_interleave(pk[0], n0, k0, s0, kpc0)
        st["pr12_il"][layer] = (kpc0, ncta)
        st["pr12"][layer] = (cil,) + tuple(pk[1:]) + (s0,)
    for layer in ("unpooler", "pooler"):
        if layer not in st["pr12"]:
            continue
        codes, p, _, s0 = st["pr12"][layer]
        kpc0, _ = st["pr12_il"][layer]
        n0, k0 = weights[layer].shape
        # K parts of 2048: CTA pairs (unpooler, K 4096) or 2 cluster groups (pooler, K 8192)
        ept = pack_pm_ept(weights[layer], p, ngrp=k0 // 4096)
        if ept is None:
            continue
        st["pm_ept"][layer] = ept
        # one fp32 partial slot per tile + [tickets | flags] for the cross-cluster reduction
        st["pm_scr"][layer] = (torch.zeros((n0 // 64 * 64 * 128,), dtype=torch.float32, device=dev),
                               torch.zeros((2 * (n0 // 64),), dtype=torch.int32, device=dev))
        if s0 != 1:
            # pm reads S 1 / KPC 4 chunks: each W stage of a CTA pair (4 k-blocks x tiles 2 p, 2 p + 1) is one
            # contiguous 48 KB copy
            flat = pr12_deinterleave(codes, n0, k0, s0, kpc0)
            cil, nct = pr12_interleave(flat, n0, k0, 1, 4)
            st["pm_codes"][layer] = (cil, 4, nct, 1)
            del flat
        if layer in PM_HI:
            e3 = pack_pm_ept3(weights[layer], p, 2)
            if e3 is not None:
                st["pm_ept3"][layer] = e3
    return st


def use_pr12(st, layer, m):
    return m <= 32 and layer in st["pr12"] and (m + 7) // 8 in PR12_NT[layer]


def run_pr12(st, layer, x, n):
    m = x.shape[0]
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    codes, p, el, _ = st["pr12"][layer]
    kpc, ncta = st["pr12_il"][layer]
    st["p7"].pr12_run(codes, el, x, out, m, 2.0 ** -p,
                      pr12_code(8 * ((m + 7) // 8), *PR12_CFG[layer], x.shape[1] // 64), 0, ncta)
    return out


def use_pm(st, layer, m):
    if layer not in st["pm_ept"]:
        return False
    return 65 <= m <= PM_MMAX[layer] or (
        layer in st["pm_ept3"] and any(lo <= m <= hi for lo, hi in PM_HI.get(layer, ())))


def run_pm(st, layer, x, n):
    m = x.shape[0]
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    codes, p, _, sil = st["pr12"][layer]
    kpc, ncta = st["pr12_il"][layer]
    if layer in st["pm_codes"]:
        codes, kpc, ncta, sil = st["pm_codes"][layer]
    scr, cnt = st["pm_scr"][layer]
    ept = st["pm_ept"][layer] if m <= 128 else st["pm_ept3"][layer]
    st["p7"].pm_run(codes, ept, x, out, m, 2.0 ** -p, 0, ncta, kpc, PM_CFG, sil, scr, cnt)
    return out


# ---------------------------------------------------------------------------------------------------------------------
# rt: the router at m 9..255 (one split-K TMA + wgmma kernel, FP32 TMA reduce-add into an in-kernel zeroed output)
# ---------------------------------------------------------------------------------------------------------------------
P5_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <stdint.h>
namespace OKC_NS {

__device__ __forceinline__ uint32_t su32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void pdl_wait(int pdlf) {
  asm volatile("{\n.reg .pred p;\nsetp.eq.s32 p, %0, 0;\n@p griddepcontrol.wait;\n}" :: "r"(pdlf & 2) : "memory");
}
__device__ __forceinline__ void pdl_trigger(int pdlf, int early) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.s32 p, %0, 0;\n@p griddepcontrol.launch_dependents;\n}"
               :: "r"(((pdlf & 4) != 0) == (early != 0) ? 1 : 0) : "memory");
}
__device__ __forceinline__ void mbar_init(uint32_t b, int c) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(b), "r"(c) : "memory"); }
__device__ __forceinline__ void mbar_wait(uint32_t b, int ph) {
  asm volatile("{\n.reg .pred P1;\nLW:\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n@P1 bra LD;\nbra LW;\nLD:\n}"
               :: "r"(b), "r"(ph) : "memory");
}
__device__ __forceinline__ void mbar_arrive_tx(uint32_t b, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(b), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(b) : "memory"); }
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
__device__ __forceinline__ void tma2d(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
               :: "r"(dst), "l"(map), "r"(c0), "r"(c1), "r"(bar) : "memory");
}
__device__ __forceinline__ void tma2d_red_add(const CUtensorMap* map, int c0, int c1, uint32_t src) {
  asm volatile("cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group [%0, {%1, %2}], [%3];"
               :: "l"(map), "r"(c0), "r"(c1), "r"(src) : "memory");
}
__device__ __forceinline__ uint64_t pol_first() { uint64_t p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p; }
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int K> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(K) : "memory"); }
__device__ __forceinline__ uint64_t mkdesc(uint32_t saddr) {   // K-major, 128B swizzle, SBO 1024 B
  uint64_t d;
  asm("mov.b64 %0, {%1, %2};" : "=l"(d) : "r"(((saddr & 0x3FFFFu) >> 4) | 0x10000u), "r"(0x40000040u));
  return d;
}

template <int N> __device__ __forceinline__ void wgmma_ss(float* d, uint64_t da, uint64_t db);
template <> __device__ __forceinline__ void wgmma_ss<8>(float* d, uint64_t da, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
    : "l"(da), "l"(db));
}
template <> __device__ __forceinline__ void wgmma_ss<16>(float* d, uint64_t da, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, %8, %9, 1, 1, 1, 0, 0;\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
    : "l"(da), "l"(db));
}
template <> __device__ __forceinline__ void wgmma_ss<24>(float* d, uint64_t da, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11}, %12, %13, 1, 1, 1, 0, 0;\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11])
    : "l"(da), "l"(db));
}
template <> __device__ __forceinline__ void wgmma_ss<32>(float* d, uint64_t da, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, %17, 1, 1, 1, 0, 0;\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
    : "l"(da), "l"(db));
}
template <> __device__ __forceinline__ void wgmma_ss<40>(float* d, uint64_t da, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19}, %20, %21, 1, 1, 1, 0, 0;\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19])
    : "l"(da), "l"(db));
}
template <> __device__ __forceinline__ void wgmma_ss<48>(float* d, uint64_t da, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23}, %24, %25, 1, 1, 1, 0, 0;\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23])
    : "l"(da), "l"(db));
}
template <> __device__ __forceinline__ void wgmma_ss<56>(float* d, uint64_t da, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27}, %28, %29, 1, 1, 1, 0, 0;\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27])
    : "l"(da), "l"(db));
}
template <> __device__ __forceinline__ void wgmma_ss<64>(float* d, uint64_t da, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, 1, 1, 1, 0, 0;\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
    : "l"(da), "l"(db));
}
template <> __device__ __forceinline__ void wgmma_ss<128>(float* d, uint64_t da, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
    : "l"(da), "l"(db));
}

#define RT_A2 1
__host__ __device__ constexpr bool rt_a2(int t, int tq) { return RT_A2 && t == 128 && tq == 128; }

// T tokens (padded), TQ tokens per sub-tile (NQ = T / TQ sub-tiles processed in order), KBS k-blocks per CTA.
// Warps 0-3 = the consumer warpgroup, warp 4 = producer (TMA issue), warp 5 = launch ticket + poll of the zeroer's flag.
// One extra CTA (the last) zeroes out and raises the flag (cnt[1]) by a release red; cnt[0] = the launch tickets.
// smem: W' [KBS][16 KB] | x [NQ][KBS][TQ x 128 B]; the partial of sub-tile q ([2 boxes][TQ][128 B] f32 = TQ x 256 B)
// overwrites x[q][0..] once sub-tile q's wgmmas retired, and is reduce-added by TMA while sub-tile q + 1 computes.
#define RT_NZ 4
// T tokens (padded), TQ tokens per sub-tile (NQ = T / TQ sub-tiles processed in order), KBS k-blocks per CTA.
// Warps 0-3 = the consumer warpgroup, warp 4 = producer (TMA issue), warp 5 = reducer (launch ticket, poll of the
// zeroers' flag, TMA reduce-add of each sub-tile's partial). RT_NZ extra CTAs (the last ones) zero out and raise the
// flag cnt[1] by a release red each; cnt[0] = the launch tickets (G per launch).
// smem: W' [KBS][16 KB] | x [NQ][KBS][TQ x 128 B]; the partial of sub-tile q ([2 boxes][TQ][128 B] f32 = TQ x 256 B)
// overwrites x[q][0..] once sub-tile q's wgmmas retired.
template <int T, int TQ, int KBS>
__global__ void __launch_bounds__(192, 1)
rt_kernel(const uint8_t* __restrict__ wr, const __grid_constant__ CUtensorMap xmap, const __grid_constant__ CUtensorMap omap,
          float* out, unsigned long long* cnt, int m, int pdlf) {
  constexpr bool A2 = rt_a2(T, TQ);   // design (a): 32 outputs x 8 k-blocks per CTA, hi + lo in one m64 tile
  constexpr int KBV = A2 ? 8 : KBS;
  constexpr int NQ = T / TQ, WB = A2 ? 8192 : 16384, XT = TQ * 128, XQ = KBV * XT;
  static_assert(T % TQ == 0 && TQ % 8 == 0 && TQ <= 256 && 2 * TQ * 128 <= XQ, "rt tiling");
  extern __shared__ uint8_t smraw[];
  __shared__ __align__(8) uint64_t full[NQ][KBV];
  __shared__ __align__(8) uint64_t pready[NQ];
  const uint32_t base = (su32(smraw) + 1023u) & ~1023u;
  const uint32_t wbase = base, xbase = base + KBV * WB;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  constexpr int NKS = 128 / KBV;
  const bool prez = (pdlf & 8) != 0;   // out zeroed by the caller (an earlier kernel): no zeroers, no flag wait
  const int G = gridDim.x - (prez ? 0 : RT_NZ);   // worker CTAs; CTAs G .. G + RT_NZ - 1 = zeroers
  if (blockIdx.x >= G) {   // (404/405) zeroers: no TMA traffic in these CTAs, so their release fence is cheap
    pdl_wait(pdlf);
    float4* o4 = reinterpret_cast<float4*>(out);
    const int n4 = m * 64;
    for (int i = (blockIdx.x - G) * 192 + tid; i < n4; i += RT_NZ * 192) o4[i] = make_float4(0.f, 0.f, 0.f, 0.f);
    __syncthreads();
    if (tid == 0) asm volatile("red.release.gpu.global.add.u64 [%0], 1;" :: "l"(cnt + 1) : "memory");
    return;
  }
  const int s = blockIdx.x % NKS, g = blockIdx.x / NKS;
  pdl_trigger(pdlf, 1);   // EARLY bit: dependents may launch now (their griddepcontrol.wait covers our completion)
  if (tid == 128) {
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
#pragma unroll
      for (int i = 0; i < KBV; ++i) mbar_init(su32(&full[q][i]), 1);
      mbar_init(su32(&pready[q]), 128);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    // early issue by the producer thread itself, right after its barrier inits: stage i of sub-tile 0 =
    // W'[i] + x[0][i] chunk by chunk (with PDL: W' only; x after the wait below)
    const uint64_t pol0 = pol_first();
    if (!(pdlf & 1)) asm volatile("prefetch.tensormap [%0];" :: "l"(&xmap) : "memory");
#pragma unroll
    for (int i = 0; i < KBV; ++i) {
      mbar_arrive_tx(su32(&full[0][i]), WB + XT);
      bulk_g2s(wbase + i * WB, wr + ((size_t)g * 128 + s * KBV + i) * WB, WB, su32(&full[0][i]), pol0);
      if (!(pdlf & 1)) tma2d(xbase + i * XT, &xmap, (s * KBV + i) * 64, 0, su32(&full[0][i]));
    }
  }
  __syncthreads();
  if (warp == 4) {   // producer: TMA issue
    if (lane == 0) {
      if (pdlf & 1) asm volatile("prefetch.tensormap [%0];" :: "l"(&xmap) : "memory");
      asm volatile("prefetch.tensormap [%0];" :: "l"(&omap) : "memory");
      pdl_wait(pdlf);
      if (pdlf & 1) {
#pragma unroll
        for (int i = 0; i < KBV; ++i) tma2d(xbase + i * XT, &xmap, (s * KBV + i) * 64, 0, su32(&full[0][i]));
      }
#pragma unroll
      for (int q = 1; q < NQ; ++q)
#pragma unroll
        for (int i = 0; i < KBV; ++i) {
          mbar_arrive_tx(su32(&full[q][i]), XT);
          tma2d(xbase + q * XQ + i * XT, &xmap, (s * KBV + i) * 64, q * TQ, su32(&full[q][i]));
        }
    }
    return;
  }
  if (warp == 5) {   // reducer
    if (lane == 0) {
     if (!prez) {
      unsigned long long tk;
      asm volatile("atom.relaxed.gpu.global.add.u64 %0, [%1], 1;" : "=l"(tk) : "l"(cnt) : "memory");
      // launches are stream-ordered and each takes exactly G tickets: this launch's index L = tk / G; its RT_NZ
      // zeroers raise the flag from RT_NZ L to RT_NZ (L + 1) (release reds), after zeroing all of out
      const unsigned long long target = (tk / (unsigned long long)G + 1ull) * RT_NZ;
      unsigned long long v;
      do {
        asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(cnt + 1) : "memory");
      } while (v < target);
     } else {
      pdl_wait(pdlf);   // the caller's zeroing (an earlier kernel) is complete and visible
     }
      asm volatile("fence.proxy.async.global;" ::: "memory");
#pragma unroll 1
      for (int q = 0; q < NQ; ++q) {
        mbar_wait(su32(&pready[q]), 0);
        const uint32_t pb = xbase + q * XQ;
        if constexpr (A2) {
          tma2d_red_add(&omap, g * 32, q * TQ, pb);
        } else {
          tma2d_red_add(&omap, g * 64, q * TQ, pb);
          tma2d_red_add(&omap, g * 64 + 32, q * TQ, pb + TQ * 128);
        }
        asm volatile("cp.async.bulk.commit_group;" ::: "memory");
      }
      asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
    }
    return;
  }
  // consumers
  const int gq = lane >> 2, qd = lane & 3;
  uint32_t off[4];
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    const int o = 16 * warp + gq + 8 * (c >> 1);
    const int ol = o & 31, bx = o >> 5;
    const int t = 2 * qd + (c & 1);
    off[c] = bx * (TQ * 128) + t * 128 + ((((ol >> 2) ^ (t & 7))) << 4) + (ol & 3) * 4;
  }
#pragma unroll 1
  for (int q = 0; q < NQ; ++q) {
    float d[TQ / 2];
#pragma unroll
    for (int i = 0; i < TQ / 2; ++i) d[i] = 0.f;
#pragma unroll
    for (int i = 0; i < KBV; ++i) {
      mbar_wait(su32(&full[q][i]), 0);
      wg_fence();
      const uint64_t dh = mkdesc(wbase + i * WB), dl = mkdesc(wbase + i * WB + 8192), dx = mkdesc(xbase + q * XQ + i * XT);
      if constexpr (A2) {
#pragma unroll
        for (int k = 0; k < 4; ++k) wgmma_ss<TQ>(d, dh + 2 * k, dx + 2 * k);
      } else {
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        wgmma_ss<TQ>(d, dh + 2 * k, dx + 2 * k);
        wgmma_ss<TQ>(d, dl + 2 * k, dx + 2 * k);
      }
      }
      wg_commit();
    }
    wg_wait<0>();
    // the partial of sub-tile q -> smem over x[q] (all of x[q] has been read by the retired wgmmas)
    const uint32_t pb = xbase + q * XQ;
    if constexpr (A2) {
      // output o = 8 warp + gq: hi (c 0 / 1) + lo (c 2 / 3) -> one box [TQ tokens][32 outputs] f32, 128B-swizzled
      const int o = 8 * warp + gq;
      const uint32_t a0 = pb + (2 * qd) * 128 + ((((o >> 2) ^ (2 * qd))) << 4) + (o & 3) * 4;
      const uint32_t a1 = pb + (2 * qd + 1) * 128 + ((((o >> 2) ^ (2 * qd + 1))) << 4) + (o & 3) * 4;
#pragma unroll
      for (int j = 0; j < TQ / 8; ++j) {
        asm volatile("st.shared.f32 [%0], %1;" :: "r"(a0 + j * 1024), "f"(d[4 * j] + d[4 * j + 2]) : "memory");
        asm volatile("st.shared.f32 [%0], %1;" :: "r"(a1 + j * 1024), "f"(d[4 * j + 1] + d[4 * j + 3]) : "memory");
      }
    } else {
#pragma unroll
    for (int j = 0; j < TQ / 8; ++j) {
#pragma unroll
      for (int c = 0; c < 4; ++c)
        asm volatile("st.shared.f32 [%0], %1;" :: "r"(pb + off[c] + j * 1024), "f"(d[4 * j + c]) : "memory");
    }
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    mbar_arrive(su32(&pready[q]));
  }
  pdl_trigger(pdlf, 0);
}

static PFN_cuTensorMapEncodeTiled_v12000 get_encode() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    void* p = nullptr;
    cudaDriverEntryPointQueryResult q;
    TORCH_CHECK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q) == cudaSuccess && p,
                "cuTensorMapEncodeTiled unavailable");
    fn = (PFN_cuTensorMapEncodeTiled_v12000)p;
  }
  return fn;
}

template <int T, int TQ, int KBS>
void launch_rt(const torch::Tensor& wr, const torch::Tensor& x, torch::Tensor& out, torch::Tensor& cnt, int m, int pdl) {
  const int K = x.size(1);
  TORCH_CHECK(K == 8192 && m <= T && out.size(1) == 256, "rt: shape");
  CUtensorMap xm, om;
  {
    cuuint64_t gdim[2] = {(cuuint64_t)K, (cuuint64_t)m};
    cuuint64_t gstr[1] = {(cuuint64_t)x.stride(0) * 2};
    cuuint32_t box[2] = {64, (cuuint32_t)TQ};
    cuuint32_t es[2] = {1, 1};
    const CUresult r = get_encode()(&xm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, x.data_ptr(), gdim, gstr, box, es,
                                    CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                                    CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(r == CUDA_SUCCESS, "rt: x tensor map failed: ", (int)r);
  }
  {
    cuuint64_t gdim[2] = {256, (cuuint64_t)m};
    cuuint64_t gstr[1] = {(cuuint64_t)out.stride(0) * 4};
    cuuint32_t box[2] = {32, (cuuint32_t)TQ};
    cuuint32_t es[2] = {1, 1};
    const CUresult r = get_encode()(&om, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 2, out.data_ptr(), gdim, gstr, box, es,
                                    CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                                    CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(r == CUDA_SUCCESS, "rt: out tensor map failed: ", (int)r);
  }
#define RT_MINSMEM 120000
  // RT_MINSMEM pads the dynamic smem (1 CTA per SM): a cooperative launch of a kernel that fits several CTAs per
  // SM cost up to +1 us
  const int smem = rt_a2(T, TQ) ? std::max(8 * 8192 + 8 * T * 128 + 1024, RT_MINSMEM)
                                 : std::max(KBS * 16384 + KBS * T * 128 + 1024, RT_MINSMEM);
  auto kern = rt_kernel<T, TQ, KBS>;
  static bool attr = false;
  if (!attr) {
    const cudaError_t e = cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    TORCH_CHECK(e == cudaSuccess, "cudaFuncSetAttribute: ", cudaGetErrorString(e));
    attr = true;
  }
  cudaLaunchConfig_t cfg = {};
  const bool prez = (pdl & 8) != 0;
  // the zeroer handshake derives each launch's index from its reducers' tickets (L = ticket / G), so every
  // non-prezeroed launch sharing the counter must have the same G = 128 worker CTAs (KBS 4): mixing G hangs (a KBS 8
  // debug instance after KBS 4 launches did). Refuse anything else up front (an error, never a hang).
  TORCH_CHECK(prez || 4 * (128 / KBS) == 128, "rt: a non-prezeroed launch needs 128 worker CTAs (KBS 4), got KBS ", KBS);
  cfg.gridDim = dim3(4 * (128 / KBS) + (prez ? 0 : RT_NZ));
  cfg.blockDim = dim3(192);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at[2];
  int na = 0;
  if (pdl & 1) {
    at[na].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[na].val.programmaticStreamSerializationAllowed = 1;
    ++na;
  }
  if (!prez) {   // the workers' reducers wait for the zeroer CTAs: a cooperative launch guarantees that every CTA
    // of the grid is co-resident (or the launch fails), so the zeroers always make progress
    at[na].id = cudaLaunchAttributeCooperative;
    at[na].val.cooperative = 1;
    ++na;
  }
  cfg.attrs = at;
  cfg.numAttrs = na;
  const cudaError_t err = cudaLaunchKernelEx(&cfg, kern, (const uint8_t*)wr.data_ptr(), xm, om, out.data_ptr<float>(),
                                             (unsigned long long*)cnt.data_ptr(), m, pdl);
  TORCH_CHECK(err == cudaSuccess, "rt launch failed (T ", T, " TQ ", TQ, " KBS ", KBS, "): ", cudaGetErrorString(err));
}

template <int T, int TQ, int KBS>
bool coresident_rt() {   // can the whole grid (incl. the zeroers) be co-resident? (cooperative launch requirement)
  const int smem = rt_a2(T, TQ) ? std::max(8 * 8192 + 8 * T * 128 + 1024, RT_MINSMEM)
                                 : std::max(KBS * 16384 + KBS * T * 128 + 1024, RT_MINSMEM);
  auto kern = rt_kernel<T, TQ, KBS>;
  if (cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) != cudaSuccess) return false;
  int nb = 0, dev = 0, nsm = 0;
  cudaGetDevice(&dev);
  cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
  if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, kern, 192, smem) != cudaSuccess) return false;
  return nb * nsm >= 4 * (128 / KBS) + RT_NZ;
}

int64_t rt_ok(int64_t cfg) {
  switch (cfg) {
#define R(CODE, T, TQ, KBS) case CODE: return coresident_rt<T, TQ, KBS>() ? 1 : 0;
    R(160164,16,16,4) R(240244,24,24,4) R(320324,32,32,4) R(400404,40,40,4) R(480484,48,48,4) R(560564,56,56,4) R(640644,64,64,4) R(1281284,128,128,4) R(1920644,192,64,4) R(2561284,256,128,4)
#undef R
    default: return 0;
  }
}

void rt_run(torch::Tensor wr, torch::Tensor x, torch::Tensor out, torch::Tensor cnt, int64_t m, int64_t cfg, int64_t pdl) {
  switch (cfg) {
#define R(CODE, T, TQ, KBS) case CODE: launch_rt<T, TQ, KBS>(wr, x, out, cnt, (int)m, (int)pdl); break;
    R(160164,16,16,4) R(240244,24,24,4) R(320324,32,32,4) R(400404,40,40,4) R(480484,48,48,4) R(560564,56,56,4) R(640644,64,64,4) R(1281284,128,128,4) R(1920644,192,64,4) R(2561284,256,128,4)
#undef R
    default: TORCH_CHECK(false, "unknown rt config ", cfg);
  }
}

}  // namespace OKC_NS
"""
P5_CPP = ("namespace OKC_NS { void rt_run(torch::Tensor wr, torch::Tensor x, torch::Tensor out, torch::Tensor cnt, "
          "int64_t m, int64_t cfg, int64_t pdl); int64_t rt_ok(int64_t cfg); }\n"
          "using OKC_NS::rt_run; using OKC_NS::rt_ok;")
RT_T = (16, 24, 32, 40, 48, 56, 64, 128, 192, 256)   # token buckets (T = wgmma N per sub-tile up to 64, then TQ)


def rt_cfg(m):
    t = next(t for t in RT_T if m <= t)
    return t, (t if t <= 64 else (128 if t % 128 == 0 else 64)), 4   # (T, TQ tokens per sub-tile, KBS k-blocks per CTA)


def rt_code(t, tq, kbs):
    return (t * 1000 + tq) * 10 + kbs


def pack_w64(w: torch.Tensor) -> torch.Tensor:
    """BF16 [N, K] -> uint8 [N/64][K/64][64 rows x 128 B], 16 B chunk c of row r at chunk c ^ (r & 7) (128B swizzle)."""
    n, k = w.shape
    v = w.contiguous().view(n // 64, 64, k // 64, 8, 8).permute(0, 2, 1, 3, 4)
    r = torch.arange(64, device=w.device)
    c = torch.arange(8, device=w.device)
    idx = (c[None, :] ^ (r[:, None] & 7))[None, None, :, :, None].expand(n // 64, k // 64, 64, 8, 8)
    return torch.gather(v, 3, idx).contiguous().view(torch.uint8).reshape(-1)


def pack_w(w: torch.Tensor) -> torch.Tensor:
    """BF16 [N, K] -> uint8 [N/128, K/64, 128 rows x 128 B] in the same 128B-swizzle layout (wgmma SBO 1024 B)."""
    n, k = w.shape
    v = w.contiguous().view(n // 128, 128, k // 64, 8, 8).permute(0, 2, 1, 3, 4)
    r = torch.arange(128, device=w.device)
    c = torch.arange(8, device=w.device)
    idx = (c[None, :] ^ (r[:, None] & 7))[None, None, :, :, None].expand(n // 128, k // 64, 128, 8, 8)
    return torch.gather(v, 3, idx).contiguous().view(torch.uint8).view(n // 128, k // 64, 128 * 128)


def run_rt(st, x):
    m = x.shape[0]
    out = torch.empty((m, 256), dtype=torch.float32, device=x.device)
    cfg = rt_cfg(m)
    # T 128 uses design (a): rows [8 groups][4 warps][hi 8 outputs, lo 8 outputs]; the others hi / lo blocks of 64
    wr = st["rt_wa2"] if cfg[:2] == (128, 128) else st["rt_w"]
    st["p5"].rt_run(wr, x, out, st["rt_cnt"], m, rt_code(*cfg), 0)
    return out


# ---------------------------------------------------------------------------------------------------------------------
# proj_ws: qkv_gate at m 113..127 and the pooler at m 208..255 (TMA + SS-wgmma, split-K reduced through global memory)
# ---------------------------------------------------------------------------------------------------------------------
P2_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <type_traits>
namespace OKC_NS {

__device__ __forceinline__ uint32_t su32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint32_t b, int c) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(b), "r"(c) : "memory"); }
__device__ __forceinline__ void mbar_wait(uint32_t b, int ph) {
  asm volatile("{\n.reg .pred P1;\nLW:\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n@P1 bra LD;\nbra LW;\nLD:\n}"
               :: "r"(b), "r"(ph) : "memory");
}
__device__ __forceinline__ void mbar_arrive_tx(uint32_t b, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(b), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(b) : "memory"); }
__device__ __forceinline__ void mbar_arrive_remote(uint32_t b_cluster) {
  asm volatile("mbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [%0];" :: "r"(b_cluster) : "memory");
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
__device__ __forceinline__ void tma2d(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
               :: "r"(dst), "l"(map), "r"(c0), "r"(c1), "r"(bar) : "memory");
}
__device__ __forceinline__ void bulk_g2s_mc(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint16_t mask, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster.L2::cache_hint [%0], [%1], %2, [%3], %4, %5;"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "h"(mask), "l"(pol) : "memory");
}
__device__ __forceinline__ void l2_discard(const void* p) {   // drop a consumed scratch line: no write-back to DRAM
  asm volatile("discard.global.L2 [%0], 128;" :: "l"(p) : "memory");
}
__device__ __forceinline__ uint64_t pol_first() { uint64_t p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p; }
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int K> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(K) : "memory"); }
__device__ __forceinline__ uint64_t mkdesc(uint32_t saddr) {   // K-major, 128B swizzle, SBO 1024 B
  uint64_t d;
  asm("mov.b64 %0, {%1, %2};" : "=l"(d) : "r"(((saddr & 0x3FFFFu) >> 4) | 0x10000u), "r"(0x40000040u));
  return d;
}
__device__ __forceinline__ uint32_t cta_rank() { uint32_t r; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r)); return r; }
__device__ __forceinline__ void cluster_sync() {
  asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
}
__device__ __forceinline__ void cluster_arrive_release() { asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory"); }
__device__ __forceinline__ void cluster_wait_acquire() { asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory"); }
__device__ __forceinline__ void epoch_arrive(unsigned* ca, int S_) {   // see the header
  unsigned long long* c64 = reinterpret_cast<unsigned long long*>(ca);
  unsigned long long old, v;
  asm volatile("atom.release.gpu.global.add.u64 %0, [%1], 1;" : "=l"(old) : "l"(c64) : "memory");
  const unsigned long long target = (old / (unsigned long long)S_ + 1ull) * (unsigned long long)S_;
  do { asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(c64) : "memory"); } while (v < target);
  asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(c64) : "memory");
}
__device__ __forceinline__ void cluster_sync_relaxed() {   // after fence.mbarrier_init.release.cluster only
  asm volatile("barrier.cluster.arrive.relaxed.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
}
__device__ __forceinline__ uint32_t mapa(uint32_t a, uint32_t rank) {
  uint32_t r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank)); return r;
}
__device__ __forceinline__ void nbar(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ uint32_t pack_bf2(float a, float b) {
  __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ void stsm_x4_trans(uint32_t addr, uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};" :: "r"(addr), "r"(a), "r"(b), "r"(c), "r"(d) : "memory");
}
__device__ __forceinline__ uint4 lds128(uint32_t a) {
  uint4 r;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "r"(a));
  return r;
}

template <int N> __device__ __forceinline__ void wgmma_ss(float* d, uint64_t da, uint64_t db);
template <> __device__ __forceinline__ void wgmma_ss<128>(float* d, uint64_t da, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
    : "l"(da), "l"(db));
}

// Tile geometry. TS = 0: warpgroups split rows (BM = 128 MT W rows); TS = 1: they split tokens (BM = 64 MT).
// HILO: TS = 0, MT = 1, 64 output rows per tile (warpgroup 0 = hi, 1 = lo).
template <int MT, int NW, int TS, int HILO>
struct Geo {
  static constexpr int BM = TS ? 64 * MT : 128 * MT;   // W rows per CTA (per stage)
  static constexpr int NT = TS ? 2 * NW : NW;          // tokens per CTA
  static constexpr int BMO = HILO ? 64 : BM;           // output rows per CTA
  static constexpr int NB8 = NW / 8;
  static constexpr int I = MT * NB8;                   // float4 of accumulators per consumer thread
  static constexpr int NOWN = HILO ? 128 : 256;        // threads holding the final values
};

template <int MT, int NW, int TS, int HILO> constexpr int G_NT() { return Geo<MT, NW, TS, HILO>::NT; }

// grid: MC = 1: (ntiles x S); MC = 2: clusters of 2 adjacent tiles, pair index = (tile / 2) * S + j.
template <int MT, int NW, int TS, int ST, int MC, int HILO, bool F32, int S, int PR>
__global__ void __launch_bounds__(320, 1)
proj_ws(const uint8_t* __restrict__ wp, const __grid_constant__ CUtensorMap xmap, void* __restrict__ out,
        float4* __restrict__ ws, unsigned* __restrict__ cnt, int m, int N, int KB, int KBX, int TT,
        const uint8_t* __restrict__ wr, float* __restrict__ outr, float4* __restrict__ wsr, unsigned* __restrict__ cntr,
        int NRU, int disc) {
  using G = Geo<MT, NW, TS, HILO>;
  constexpr int BM = G::BM, NT = G::NT, BMO = G::BMO, NB8 = G::NB8, I = G::I, NOWN = G::NOWN;
  static_assert(!TS || MT == 1, "TS = 1 needs MT = 1");
  static_assert(S == 1 || MT == 1, "a K split needs MT = 1");
  static_assert(!HILO || (MT == 1 && TS == 0), "HILO needs MT = 1, TS = 0");
  constexpr int WB = BM * 128, XB = NT * 128, SB = WB + XB;
  extern __shared__ uint8_t smraw[];
  __shared__ __align__(8) uint64_t full[ST], empty[ST], rdone;
  const uint32_t base = (su32(smraw) + 1023u) & ~1023u;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  // tiles: token-tile major (tile = tt * NRT + rt), so a cluster pair = adjacent row tiles of one token tile
  int tile, j;
  uint32_t rank = 0;
  if (MC == 4) {   // the pair = token tiles 0 / 1 of one row tile and K slice (TT == 2)
    rank = cta_rank();
    const int pr = blockIdx.x >> 1;
    j = pr % S;
    tile = (int)rank * (N / BMO) + pr / S;
  } else {
    tile = blockIdx.x / S;
    j = blockIdx.x % S;
  }
  const int NRT = N / BMO;
  const int rt = tile % NRT, tt = tile / NRT;
  const int tokb = tt * NT;   // first token of this CTA
  const int kb0 = j * KB / S, kb1 = (j + 1) * KB / S;
  const int ntot = kb1 - kb0;
  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < ST; ++s) { mbar_init(su32(&full[s]), 1); mbar_init(su32(&empty[s]), MC == 4 ? 16 : 8); }
    mbar_init(su32(&rdone), 256);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  // W source of stage g (q-th 128-row block): this CTA's rows for k-block kb0 + g
  auto wsrc = [&](int q, int g) -> const uint8_t* {
    const int kb = kb0 + g;
    return wp + ((size_t)(rt * MT + q) * KB + kb) * 16384;
  };
  if (MC == 4) cluster_sync_relaxed(); else __syncthreads();   // relaxed: publishes only the mbarrier inits
  if (warp == 9) {   // (launched with 288 threads: never taken)
    if (MC == 4) cluster_sync();
    return;
  }
  if (warp == 8) {
    if (lane == 0) {
      const uint64_t pol = pol_first();
      constexpr int NQ = BM / 128, QB = 16384;
      // MC == 4: each CTA of the pair copies one half of the chunk to both CTAs
      auto wcopy = [&](uint32_t dst, const uint8_t* src, uint32_t fb) {
        if (MC == 4) bulk_g2s_mc(dst + rank * (QB / 2), src + rank * (QB / 2), QB / 2, fb, (uint16_t)3, pol);
        else bulk_g2s(dst, src, QB, fb, pol);
      };
      const int npre = ntot < ST ? ntot : ST;
      // stage-0 priority: stages 0..2 go out at once, the rest once stage 0 landed (first full stage 1.3 vs 2.4-3.7 us)
      const int nfirst = npre < 3 ? npre : 3;
      for (int it = 0; it < npre; ++it) {   // weights never depend on the previous kernel: before the PDL wait
        const uint32_t fb = su32(&full[it]);
        mbar_arrive_tx(fb, SB);
        if (it >= nfirst) continue;
#pragma unroll
        for (int q = 0; q < NQ; ++q) wcopy(base + it * SB + q * QB, wsrc(q, it), fb);
      }
      asm volatile("griddepcontrol.wait;" ::: "memory");
      asm volatile("fence.proxy.async.global;" ::: "memory");   // the previous kernel's generic stores -> our TMA reads of x
      auto xcopy = [&](int s, int kb) {
        int kx = kb;
        if (kx >= KBX) kx -= KBX;
        const uint32_t dst = base + s * SB + WB, fb = su32(&full[s]);
        tma2d(dst, &xmap, kx * 64, tokb, fb);
      };
      for (int it = 0; it < nfirst; ++it) xcopy(it, kb0 + it);
      if (nfirst < npre) {
        mbar_wait(su32(&full[0]), 0);
        for (int it = nfirst; it < npre; ++it) {
#pragma unroll
          for (int q = 0; q < NQ; ++q) wcopy(base + it * SB + q * QB, wsrc(q, it), su32(&full[it]));
          xcopy(it, kb0 + it);
        }
      }
      for (int it = ST; it < ntot; ++it) {
        const int s = it % ST;
        mbar_wait(su32(&empty[s]), ((it / ST) - 1) & 1);
        const uint32_t fb = su32(&full[s]);
        mbar_arrive_tx(fb, SB);
#pragma unroll
        for (int q = 0; q < NQ; ++q) wcopy(base + s * SB + q * QB, wsrc(q, it), fb);
        xcopy(s, kb0 + it);
      }
    }
    __syncwarp();
    if (MC == 4) cluster_sync();
    return;
  }
  // ---------------- consumers ----------------
  const int wg = warp >> 2, q4 = warp & 3;
  float acc[MT][NW / 2];
#pragma unroll
  for (int t = 0; t < MT; ++t)
#pragma unroll
    for (int i = 0; i < NW / 2; ++i) acc[t][i] = 0.f;
  const uint32_t eb_remote = MC == 4 ? mapa(su32(&empty[0]), rank ^ 1u) : 0u;
  for (int it = 0; it < ntot; ++it) {
    const int s = it % ST;
    mbar_wait(su32(&full[s]), (it / ST) & 1);
    const uint32_t sw = base + s * SB;
    const uint64_t db = mkdesc(sw + WB);
    wg_fence();
#pragma unroll
    for (int t = 0; t < MT; ++t) {
      const uint64_t da = mkdesc(sw + (wg * MT + t) * 8192);
#pragma unroll
      for (int k = 0; k < 4; ++k) wgmma_ss<NW>(acc[t], da + 2 * k, db + 2 * k);
    }
    wg_commit();
    wg_wait<1>();
    if (it > 0 && lane == 0) {
      const int ps = (it - 1) % ST;
      mbar_arrive(su32(&empty[ps]));
      if (MC == 4) mbar_arrive_remote(eb_remote + ps * 8);   // the peer multicasts into my ring too
    }
  }
  wg_wait<0>();
  if (MC == 4) cluster_arrive_release();   // my remote mbarrier arrives are done: arrive early
  if (tid == 0) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  nbar(1, 256);   // every consumer is done reading the ring: the smem is free for the epilogue
  const int ot = tid & (NOWN - 1);
  const int row0 = rt * BMO;
  // ---- output helpers: one pair of 8-token blocks (nb, nb + 1) of m64 tile t ----
  constexpr int RB = BMO * 2;   // bytes per token row of the [token][BMO rows] bf16 smem stage
  auto emit_bf16 = [&](int t, int nb, float a0, float a1, float a2, float a3, float a4, float a5, float a6, float a7) {
    // stmatrix.trans: matrices 0 = (rows +0, nb), 1 = (rows +8, nb), 2 = (rows +0, nb + 1), 3 = (rows +8, nb + 1);
    // 16 B chunk c of token t sits at chunk c ^ (t & 7)
    const int mi = lane >> 3, jr = lane & 7;
    const int tokm = (nb + (mi >> 1)) * 8 + jr;
    const int rowl = wg * MT * 64 + t * 64 + q4 * 16 + (mi & 1) * 8;
    const int c = rowl >> 3;
    const uint32_t addr = base + tokm * RB + (((c & ~7) | ((c ^ tokm) & 7)) << 4);
    stsm_x4_trans(addr, pack_bf2(a0, a1), pack_bf2(a2, a3), pack_bf2(a4, a5), pack_bf2(a6, a7));
  };
  // ---- K-split reduction: positions [i0, i1) (8-token blocks, MT = 1) of each owner thread are finalized here ----
  static_assert(S > 1 && S <= 8 && MC != 3 && !TS && !HILO && !F32 && !PR, "proj_ws: the built instances");
  int i0, i1;
  {
    // static shares for any S <= 8: CTA q finalizes 8-token blocks [B(q), B(q + 1)), B(q) = 2 floor(q (I / 2) / S)
    // (even-aligned for stmatrix pairs; compile-time per CTA through a switch). Each CTA stores only the other CTAs'
    // shares (slot [q][sender]) and adds the S - 1 stored contributions to its own share from registers.
    constexpr int SHM = 2 * ((I / 2 + S - 1) / S);   // largest share (blocks)
    float4* const slots = ws + (size_t)tile * S * S * SHM * NOWN + ot;   // [q][sender][SHM]
    auto body = [&](auto jt) {
      constexpr int JJ = decltype(jt)::value;
      constexpr int B0 = 2 * (JJ * (I / 2) / S), B1 = 2 * ((JJ + 1) * (I / 2) / S), SH = B1 - B0;
      {
#pragma unroll
        for (int b = 0; b < I; ++b) {
          if (b >= B0 && b < B1) continue;   // my own share stays in registers
          int q = 0;
#pragma unroll
          for (int qq = 1; qq < S; ++qq) if (b >= 2 * (qq * (I / 2) / S)) q = qq;
          const int c = b - 2 * (q * (I / 2) / S);
          __stcg(slots + ((size_t)(q * S + JJ) * SHM + c) * NOWN,
                 make_float4(acc[0][4 * b], acc[0][4 * b + 1], acc[0][4 * b + 2], acc[0][4 * b + 3]));
        }
      }
      nbar(1, 256);
      unsigned* ca = cnt + 2 * tile;
      if (tid == 0) epoch_arrive(ca, S);
      nbar(1, 256);
      if (SH > 0) {
        float4 u[SH > 0 ? SH : 1];
#pragma unroll
        for (int c = 0; c < SH; ++c) {
          const int b = B0 + c;
          u[c] = make_float4(acc[0][4 * b], acc[0][4 * b + 1], acc[0][4 * b + 2], acc[0][4 * b + 3]);
        }
#pragma unroll
        for (int q = 0; q < S; ++q) {
          if (q == JJ) continue;
#pragma unroll
          for (int c = 0; c < SH; ++c) {
            const float4 w = __ldcg(slots + ((size_t)(JJ * S + q) * SHM + c) * NOWN);
            u[c].x += w.x; u[c].y += w.y; u[c].z += w.z; u[c].w += w.w;
          }
        }
        __syncwarp();   // the 8 threads sharing each 128 B slot line have read it
        if (disc && (ot & 7) == 0) {
#pragma unroll
          for (int q = 0; q < S; ++q) {
            if (q == JJ) continue;
#pragma unroll
            for (int c = 0; c < SH; ++c) l2_discard(slots + ((size_t)(JJ * S + q) * SHM + c) * NOWN);
          }
        }
#pragma unroll
        for (int c = 0; c < SH; c += 2) {
          const int b0 = B0 + c;
          emit_bf16(0, b0, u[c].x, u[c].y, u[c].z, u[c].w, u[c + 1].x, u[c + 1].y, u[c + 1].z, u[c + 1].w);
        }
      }
    };
    switch (j) {
      case 0: body(std::integral_constant<int, 0>{}); break;
      case 1: body(std::integral_constant<int, 1 % S>{}); break;
      case 2: if constexpr (S > 2) body(std::integral_constant<int, 2 % S>{}); break;
      case 3: if constexpr (S > 3) body(std::integral_constant<int, 3 % S>{}); break;
      case 4: if constexpr (S > 4) body(std::integral_constant<int, 4 % S>{}); break;
      case 5: if constexpr (S > 5) body(std::integral_constant<int, 5 % S>{}); break;
      case 6: if constexpr (S > 6) body(std::integral_constant<int, 6 % S>{}); break;
      default: if constexpr (S > 7) body(std::integral_constant<int, 7 % S>{}); break;
    }
    i0 = 2 * (j * (I / 2) / S); i1 = 2 * ((j + 1) * (I / 2) / S);
  }
  nbar(1, 256);
  // coalesced copy-out of this CTA's finalized tokens [i0 * 8, i1 * 8)
  constexpr int CPT = RB / 16;   // 16 B chunks per token row
  __nv_bfloat16* o = reinterpret_cast<__nv_bfloat16*>(out);
  const int t0 = i0 * 8, nchunk = (i1 * 8 - t0) * CPT;
  for (int f = tid; f < nchunk; f += 256) {
    const int tokm = t0 + f / CPT, c = f % CPT;
    if (tokb + tokm < m) {
      const uint4 v = lds128(base + tokm * RB + (((c & ~7) | ((c ^ tokm) & 7)) << 4));
      *reinterpret_cast<uint4*>(o + (size_t)(tokb + tokm) * N + row0 + c * 8) = v;
    }
  }
  // the epoch arrival counter needs no reset; no CTA leaves while its partner may still signal its barriers
  if (MC == 4) cluster_wait_acquire();
}

static PFN_cuTensorMapEncodeTiled_v12000 get_encode() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    void* p = nullptr;
    cudaDriverEntryPointQueryResult q;
    TORCH_CHECK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q) == cudaSuccess && p,
                "cuTensorMapEncodeTiled unavailable");
    fn = (PFN_cuTensorMapEncodeTiled_v12000)p;
  }
  return fn;
}

template <int MT, int NW, int TS, int ST, int MC, int HILO, bool F32, int S, int PR>
void launch_ws(const torch::Tensor& wp, const torch::Tensor& x, torch::Tensor& out, torch::Tensor& ws, torch::Tensor& cnt,
               int m, int N, int KB, bool pdl, const torch::Tensor& wr, torch::Tensor& outr, torch::Tensor& wsr,
               torch::Tensor& cntr, int nru, int disc) {
  const int TT = (m + G_NT<MT, NW, TS, HILO>() - 1) / G_NT<MT, NW, TS, HILO>();
  using G = Geo<MT, NW, TS, HILO>;
  const int K = x.size(1);
  CUtensorMap map;
  cuuint64_t gdim[2] = {(cuuint64_t)K, (cuuint64_t)m};
  cuuint64_t gstr[1] = {(cuuint64_t)x.stride(0) * 2};
  cuuint32_t box[2] = {64, (cuuint32_t)G::NT};
  cuuint32_t es[2] = {1, 1};
  const CUresult r = get_encode()(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, x.data_ptr(), gdim, gstr, box, es,
                                  CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                                  CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)r);
  constexpr int SB = G::BM * 128 + G::NT * 128;
  const int smem = ST * SB + 1024;
  auto kern = proj_ws<MT, NW, TS, ST, MC, HILO, F32, S, PR>;
  static bool attr = false;
  if (!attr) {
    const cudaError_t e = cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    TORCH_CHECK(e == cudaSuccess, "cudaFuncSetAttribute: ", cudaGetErrorString(e));
    attr = true;
  }
  const int nrt = N / G::BMO;
  TORCH_CHECK(N % G::BMO == 0, "proj_ws: bad tiling");
  TORCH_CHECK(MC != 4 || TT == 2, "MC = 4 pairs two token tiles: needs TT == 2");
  const int ntiles = nrt * TT;
  TORCH_CHECK(ntiles <= 256, "proj_ws: too many tiles for the counters");
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(ntiles * S);
  cfg.blockDim = dim3(288);   // 8 consumer warps + 1 producer warp
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at[2];
  int na = 0;
  if (MC > 1) {
    at[na].id = cudaLaunchAttributeClusterDimension;
    at[na].val.clusterDim.x = 2; at[na].val.clusterDim.y = 1; at[na].val.clusterDim.z = 1;
    ++na;
  }
  if (pdl) {
    at[na].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[na].val.programmaticStreamSerializationAllowed = 1;
    ++na;
  }
  cfg.attrs = at;
  cfg.numAttrs = na;
  const int KBX = K / 64;
  const cudaError_t err = cudaLaunchKernelEx(&cfg, kern, (const uint8_t*)wp.data_ptr(), map, out.data_ptr(),
                                             (float4*)ws.data_ptr(), (unsigned*)cnt.data_ptr(), m, N, KB, KBX, TT,
                                             nullptr, nullptr, nullptr, nullptr, nru, disc);
  TORCH_CHECK(err == cudaSuccess, "proj_ws launch failed (MT ", MT, " NW ", NW, " TS ", TS, " ST ", ST, " MC ", MC, " S ", S,
              "): ", cudaGetErrorString(err));
}

void proj_ws_run(torch::Tensor wp, torch::Tensor x, torch::Tensor out, torch::Tensor ws, torch::Tensor cnt,
                 int64_t m, int64_t N, int64_t KB, int64_t cfg, int64_t pdl, torch::Tensor wr, torch::Tensor outr,
                 torch::Tensor wsr, torch::Tensor cntr, int64_t nru, int64_t disc) {
  switch (cfg) {
#define C(CODE, MT, NW, TS, ST, MC, HILO, F32, S, PR) \
  case CODE: launch_ws<MT, NW, TS, ST, MC, HILO, F32, S, PR>(wp, x, out, ws, cnt, (int)m, (int)N, (int)KB, pdl != 0, \
                                                             wr, outr, wsr, cntr, (int)nru, (int)disc); break;
    C(112806100007,1,128,0,6,1,0,false,7,0) C(112806400002,1,128,0,6,4,0,false,2,0)
#undef C
    default: TORCH_CHECK(false, "unknown proj_ws config ", cfg);
  }
}

}  // namespace OKC_NS
"""
P2_CPP = ("namespace OKC_NS { void proj_ws_run(torch::Tensor wp, torch::Tensor x, torch::Tensor out, torch::Tensor ws, "
          "torch::Tensor cnt, int64_t m, int64_t N, int64_t KB, int64_t cfg, int64_t pdl, torch::Tensor wr, "
          "torch::Tensor outr, torch::Tensor wsr, torch::Tensor cntr, int64_t nru, int64_t disc); }\n"
          "using OKC_NS::proj_ws_run;")
# layer -> (MT, NW tokens, TS, ST stages, MC cluster mode, HILO, F32, S K splits, PR); grid = N / 128 * token tiles * S
P2_CFG = {"qkv_gate": (1, 128, 0, 6, 1, 0, 0, 7, 0), "pooler": (1, 128, 0, 6, 4, 0, 0, 2, 0)}
WS_M = {"qkv_gate": range(113, 128), "pooler": range(208, 256)}


def p2_code(mt, nw, ts, st, mc, hilo, f32, s, pr=0):
    return int(f"{pr}{mt}{nw:03d}{ts}{st}{mc}{hilo}{f32}{s:03d}")


def run_ws(st, layer, x, n):
    m = x.shape[0]
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    code = p2_code(*P2_CFG[layer])
    wp, ws, cnt = st["ws_w"][layer], st["ws_scratch"][layer], st["ws_cnt"][layer]
    e = st["ws_empty"]
    st["p2"].proj_ws_run(wp, x, out, ws, cnt, m, n, wp.shape[1], code, 0, e, e, e, st["ws_cnt_pr"], 0, 0)
    return out


# ---------------------------------------------------------------------------------------------------------------------
# cuBLASLt: qkv_gate m 193..200 (a recorded winner matched against the heuristic list)
# ---------------------------------------------------------------------------------------------------------------------
LT_CPP = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cublasLt.h>
#include <vector>
namespace OKC_NS {
#define LT_CK(x) do { cublasStatus_t s_ = (x); TORCH_CHECK(s_ == CUBLAS_STATUS_SUCCESS, #x, " failed: ", (int)s_); } while (0)
static cublasLtHandle_t lt_h = nullptr;
struct LtDesc { cublasLtMatmulDesc_t op; cublasLtMatrixLayout_t a, b, c; int64_t m, n, k; };
static std::vector<LtDesc> lt_descs;
static int lt_desc(int64_t m, int64_t n, int64_t k) {
  for (size_t i = 0; i < lt_descs.size(); ++i) if (lt_descs[i].m == m && lt_descs[i].n == n && lt_descs[i].k == k) return (int)i;
  if (!lt_h) LT_CK(cublasLtCreate(&lt_h));
  LtDesc d; d.m = m; d.n = n; d.k = k;
  LT_CK(cublasLtMatmulDescCreate(&d.op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
  cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
  LT_CK(cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)));
  LT_CK(cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)));
  LT_CK(cublasLtMatrixLayoutCreate(&d.a, CUDA_R_16BF, k, n, k));   // W [n, k] row-major, op T
  LT_CK(cublasLtMatrixLayoutCreate(&d.b, CUDA_R_16BF, k, m, k));   // x [m, k] row-major
  LT_CK(cublasLtMatrixLayoutCreate(&d.c, CUDA_R_16BF, n, m, n));   // out [m, n] row-major
  lt_descs.push_back(d);
  return (int)lt_descs.size() - 1;
}
// heuristic algos needing at most max_ws bytes of workspace: 8 uint64 + the workspace size each.
// split-K partials may only be reduced in the compute type (FP32): REDUCTION_SCHEME_MASK = COMPUTE_TYPE.
std::vector<int64_t> lt_heur(int64_t m, int64_t n, int64_t k, int64_t want, int64_t max_ws) {
  LtDesc& d = lt_descs[lt_desc(m, n, k)];
  cublasLtMatmulPreference_t pref;
  LT_CK(cublasLtMatmulPreferenceCreate(&pref));
  uint64_t w = (uint64_t)max_ws;
  LT_CK(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &w, sizeof(w)));
  uint32_t rmask = CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE;
  LT_CK(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, &rmask, sizeof(rmask)));
  std::vector<cublasLtMatmulHeuristicResult_t> r(want);
  int got = 0;
  LT_CK(cublasLtMatmulAlgoGetHeuristic(lt_h, d.op, d.a, d.b, d.c, d.c, pref, (int)want, r.data(), &got));
  std::vector<int64_t> out;
  for (int i = 0; i < got; ++i) {
    if (r[i].state != CUBLAS_STATUS_SUCCESS || r[i].workspaceSize > (size_t)max_ws) continue;
    for (int j = 0; j < 8; ++j) out.push_back((int64_t)r[i].algo.data[j]);
    out.push_back((int64_t)r[i].workspaceSize);
  }
  cublasLtMatmulPreferenceDestroy(pref);
  return out;
}
// cublasLtMatmulAlgoCheck of an algo (8 words) on this shape: its workspace bytes, or -1 if it fails / needs more
int64_t lt_check(std::vector<int64_t> a, int64_t m, int64_t n, int64_t k, int64_t max_ws) {
  LtDesc& d = lt_descs[lt_desc(m, n, k)];
  cublasLtMatmulAlgo_t algo;
  for (int j = 0; j < 8; ++j) algo.data[j] = (uint64_t)a[j];
  cublasLtMatmulHeuristicResult_t chk;
  if (cublasLtMatmulAlgoCheck(lt_h, d.op, d.a, d.b, d.c, d.c, &algo, &chk) != CUBLAS_STATUS_SUCCESS ||
      chk.state != CUBLAS_STATUS_SUCCESS || chk.workspaceSize > (size_t)max_ws) return -1;
  return (int64_t)chk.workspaceSize;
}
void lt_run(std::vector<int64_t> a, torch::Tensor x, torch::Tensor w, torch::Tensor out, torch::Tensor ws) {
  const int64_t m = x.size(0), k = x.size(1), n = w.size(0);
  LtDesc& d = lt_descs[lt_desc(m, n, k)];
  cublasLtMatmulAlgo_t algo;
  for (int j = 0; j < 8; ++j) algo.data[j] = (uint64_t)a[j];
  const size_t wsz = a.size() > 8 ? (size_t)a[8] : 0;   // the algo's workspace (a persistent buffer from prepare)
  TORCH_CHECK(wsz <= (size_t)ws.numel(), "lt: workspace too small");
  const float one = 1.f, zero = 0.f;
  LT_CK(cublasLtMatmul(lt_h, d.op, &one, w.data_ptr(), d.a, x.data_ptr(), d.b, &zero, out.data_ptr(), d.c, out.data_ptr(), d.c,
                       &algo, wsz ? ws.data_ptr() : nullptr, wsz, at::cuda::getCurrentCUDAStream()));
}
}  // namespace OKC_NS
using OKC_NS::lt_heur; using OKC_NS::lt_check; using OKC_NS::lt_run;
"""
LT_WS = 8 << 20   # workspace bytes an LT algorithm may use (one persistent buffer)


def _w(*hexes):
    return [int(h, 16) - (1 << 64) if int(h, 16) >= (1 << 63) else int(h, 16) for h in hexes]


# Recorded winners: full algorithm words as cuBLASLt's heuristic returned them on H200 in the SGLang image. m 193..200
# is a cliff of SGLang's own cuBLAS call (~30-34 us vs ~22 with these); 192 / 14a need ~5.2-5.5 MB of workspace.
LT_ALGOS = {
    "1b": _w("0x1b00000042", "0x100000023", "0x0", "0x9000000000002", "0x1fc3500000001", "0xe0000000e", "0x44000e000e", "0x0"),
    "192": _w("0x19200000042", "0x300000023", "0x2", "0x7000000000003", "0x1fc3500000001", "0xe0000000e", "0x44000e000e", "0x0"),
    "14a": _w("0x14a00000042", "0x300000023", "0x2", "0x4000000000001", "0x1fc3500000001", "0xe0000000e", "0x44000e000e", "0x0"),
}
LT_WINNERS = {("qkv_gate", m): ("1b", "192", "14a") for m in range(193, 201)}


def _lt_match(ext, weights, layer, m):
    """The first recorded winner (preference order) whose 8 algo words appear in cuBLASLt's heuristic list for the shape
    (16 results, <= LT_WS workspace, split-K reduced in FP32) and pass cublasLtMatmulAlgoCheck: that list entry (8 words
    + workspace bytes). None -> SGLang's call. Deterministic, no timing."""
    n, k = weights[layer].shape
    raw = ext.lt_heur(m, n, k, 16, LT_WS)
    listed = [raw[i:i + 9] for i in range(0, len(raw), 9)]
    for name in LT_WINNERS.get((layer, m), ()):
        for e in listed:
            if list(e[:8]) == LT_ALGOS[name]:
                if ext.lt_check(e[:8], m, n, k, LT_WS) >= 0 and e[8] <= LT_WS:
                    return list(e)
    return None


# ---------------------------------------------------------------------------------------------------------------------
# CUTLASS ping-pong GEMM (swap-AB) for the pooler at m 216..255
# ---------------------------------------------------------------------------------------------------------------------
CPL_SRC = r"""
#include <cuda_runtime.h>
#include "cutlass/cutlass.h"
#include "cute/tensor.hpp"
#include "cutlass/gemm/dispatch_policy.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/gemm/kernel/tile_scheduler.hpp"
#include "cutlass/util/packed_stride.hpp"
#ifdef CUTLASS_ENABLE_GDC_FOR_SM90
#error "okc_proj12_cpl must be built without CUTLASS grid-dependency control"
#endif
using namespace cute;
namespace okc_proj12_cpl {
using EA = cutlass::bfloat16_t;
using ED = cutlass::bfloat16_t;
using LA = cutlass::layout::RowMajor;      // w [n, k]
using LB = cutlass::layout::ColumnMajor;   // x [m, k] as k x m
using LD = cutlass::layout::ColumnMajor;   // out [m, n] as n x m
using Tile = Shape<_128, _64, _64>;
using Cl = Shape<_1, _1, _1>;
using Epi = typename cutlass::epilogue::collective::CollectiveBuilder<
    cutlass::arch::Sm90, cutlass::arch::OpClassTensorOp, Tile, Cl, cutlass::epilogue::collective::EpilogueTileAuto,
    float, float, void, LD, 8, ED, LD, 8, cutlass::epilogue::TmaWarpSpecialized>::CollectiveOp;
using Main = typename cutlass::gemm::collective::CollectiveBuilder<
    cutlass::arch::Sm90, cutlass::arch::OpClassTensorOp, EA, LA, 8, EA, LB, 8, float, Tile, Cl,
    cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(sizeof(typename Epi::SharedStorage))>,
    cutlass::gemm::KernelTmaWarpSpecializedPingpong>::CollectiveOp;
using K = cutlass::gemm::kernel::GemmUniversal<Shape<int, int, int, int>, Main, Epi, cutlass::gemm::PersistentScheduler>;
using G = cutlass::gemm::device::GemmUniversalAdapter<K>;
}  // namespace okc_proj12_cpl

// out^T [n, m] = w [n, k] @ x [m, k]^T (BF16 out, FP32 accumulate); 0: nothing launched (the caller falls back).
// No torch header in this TU (it compiles ~20 s faster); the torch wrapper is CPL_CPP.
int cpl_launch(const void* w, const void* x, void* out, int T, int k, int n, cudaStream_t st) {
  using namespace okc_proj12_cpl;
  const int M = n, N = T;
  auto sA = cutlass::make_cute_packed_stride(typename K::StrideA{}, make_shape(M, k, 1));
  auto sB = cutlass::make_cute_packed_stride(typename K::StrideB{}, make_shape(N, k, 1));
  auto sD = cutlass::make_cute_packed_stride(typename K::StrideD{}, make_shape(M, N, 1));
  typename G::Arguments a{cutlass::gemm::GemmUniversalMode::kGemm, {M, N, k, 1},
                          {(const EA*)w, sA, (const EA*)x, sB}, {{1.f, 0.f}, nullptr, sD, (ED*)out, sD}};
  G g;
  if (G::get_workspace_size(a) != 0 || g.can_implement(a) != cutlass::Status::kSuccess) return 0;
  if (g.initialize(a, nullptr, st) != cutlass::Status::kSuccess) return 0;
  return g.run(st) == cutlass::Status::kSuccess;
}
"""
CPL_CPP = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
int cpl_launch(const void* w, const void* x, void* out, int T, int k, int n, cudaStream_t st);
// out [m, n] (BF16) = x [m, k] @ w [n, k]^T; false: nothing launched
bool cpl_run(torch::Tensor x, torch::Tensor w, torch::Tensor out) {
  TORCH_CHECK(x.is_contiguous() && w.is_contiguous() && out.is_contiguous() && x.scalar_type() == at::kBFloat16 &&
              w.scalar_type() == at::kBFloat16 && out.scalar_type() == at::kBFloat16 && x.size(1) == w.size(1) &&
              out.size(0) == x.size(0) && out.size(1) == w.size(0), "cpl_run: bad operands");
  return cpl_launch(w.data_ptr(), x.data_ptr(), out.data_ptr(), x.size(0), x.size(1), w.size(0),
                    at::cuda::getCurrentCUDAStream().stream()) != 0;
}
"""
CPL_RULES = {"pooler": (216, 256)}   # layer -> (m min, m max)


def _cpl_base():
    """The image's CUTLASS (flashinfer/data/cutlass) if every header the build needs is there, else None."""
    import importlib.util
    try:
        spec = importlib.util.find_spec("flashinfer")
    except Exception:   # noqa: a broken flashinfer install -> no CUTLASS
        return None
    for loc in (spec.submodule_search_locations or []) if spec else []:
        base = os.path.join(loc, "data", "cutlass")
        if os.path.isfile(os.path.join(base, "include", "cutlass", "gemm", "kernel",
                                       "sm90_gemm_tma_warpspecialized_pingpong.hpp")) and \
                os.path.isfile(os.path.join(base, "tools", "util", "include", "cutlass", "util", "packed_stride.hpp")):
            return base
    return None


# ---------------------------------------------------------------------------------------------------------------------
# m = 128 / 256 routes  [alygg77, Apache-2.0]: qbig (qkv_gate 128), olayer (o 128), rl (o 256), rk (router 256) and
# pinned cuBLASLt plans (qkv_gate 256, pooler 128 / 256, unpooler 256) called through ctypes
# ---------------------------------------------------------------------------------------------------------------------
class _KPointer(C.c_void_p):
    def __deepcopy__(self, memo):
        return self


_KP, _KI, _KSZ = _KPointer, C.c_int, C.c_size_t
_KTLS = threading.local()
_KCUDA = None


def _k_ctx_bind(x):
    """Make the device's primary context current on this thread (ctypes driver calls need one)."""
    if getattr(_KTLS, "device", None) == x.device.index:
        return
    global _KCUDA
    if _KCUDA is None:
        cu = C.CDLL("libcuda.so.1")
        for name, args in (("cuCtxGetCurrent", [C.POINTER(C.c_void_p)]),
                           ("cuDeviceGet", [C.POINTER(C.c_int), C.c_int]),
                           ("cuDevicePrimaryCtxRetain", [C.POINTER(C.c_void_p), C.c_int]),
                           ("cuCtxSetCurrent", [C.c_void_p])):
            fn = getattr(cu, name)
            fn.argtypes, fn.restype = args, C.c_int
        _KCUDA = cu
    ctx = C.c_void_p()
    _KCUDA.cuCtxGetCurrent(C.byref(ctx))
    if not ctx.value:
        dev, primary = C.c_int(), C.c_void_p()
        index = x.device.index or 0
        if _KCUDA.cuDeviceGet(C.byref(dev), index) == 0 and _KCUDA.cuDevicePrimaryCtxRetain(C.byref(primary), dev) == 0:
            _KCUDA.cuCtxSetCurrent(primary)
    _KTLS.device = x.device.index


class _KAlgo(C.Structure):
    _fields_ = [("data", C.c_uint64 * 8)]


class _KHeuristic(C.Structure):
    _fields_ = [("algo", _KAlgo), ("workspaceSize", C.c_size_t), ("state", C.c_int),
                ("wavesCount", C.c_float), ("reserved", C.c_int * 4)]


class _KLargeLt:
    """Fixed cuBLASLt algorithm configs (BF16 in / out, FP32 compute, split-K 1) for the m 128 / 256 plans."""

    def __init__(self):
        self.lib = C.CDLL("libcublasLt.so.13")
        signatures = {
            "cublasLtCreate": [C.POINTER(_KP)],
            "cublasLtMatmulDescCreate": [C.POINTER(_KP), _KI, _KI],
            "cublasLtMatmulDescSetAttribute": [_KP, _KI, _KP, _KSZ],
            "cublasLtMatrixLayoutCreate": [C.POINTER(_KP), _KI, C.c_uint64, C.c_uint64, C.c_int64],
            "cublasLtMatrixLayoutSetAttribute": [_KP, _KI, _KP, _KSZ],
            "cublasLtMatmul": [_KP] * 12 + [C.POINTER(_KAlgo), _KP, _KSZ, _KP],
            "cublasLtMatmulAlgoInit": [_KP, _KI, _KI, _KI, _KI, _KI, _KI, _KI, C.POINTER(_KAlgo)],
            "cublasLtMatmulAlgoConfigSetAttribute": [C.POINTER(_KAlgo), _KI, _KP, _KSZ],
            "cublasLtMatmulAlgoCheck": [_KP, _KP, _KP, _KP, _KP, _KP, C.POINTER(_KAlgo), C.POINTER(_KHeuristic)],
        }
        for name, argtypes in signatures.items():
            fn = getattr(self.lib, name)
            fn.argtypes, fn.restype = argtypes, _KI
        self.handle = _KP()
        self.call("cublasLtCreate", C.byref(self.handle))
        self.desc = {}
        for mode, transpose in (("tn", 1), ("nn", 0)):
            desc = _KP()
            self.call("cublasLtMatmulDescCreate", C.byref(desc), 68, 0)    # CUBLAS_COMPUTE_32F, CUDA_R_32F
            op = _KI(transpose)
            self.call("cublasLtMatmulDescSetAttribute", desc, 3, C.byref(op), C.sizeof(op))   # TRANSA
            self.desc[mode] = desc
        self.workspace = torch.empty(0, device="cuda", dtype=torch.uint8)
        self.required_workspace = 0
        self.alpha, self.beta = C.c_float(1), C.c_float(0)

    def __deepcopy__(self, memo):
        clone = self.__class__.__new__(self.__class__)
        clone.lib = self.lib
        clone.handle = self.handle
        clone.desc = dict(self.desc)
        clone.workspace = self.workspace.clone()
        clone.required_workspace = self.required_workspace
        clone.alpha, clone.beta = self.alpha, self.beta
        return clone

    def call(self, name, *args):
        status = getattr(self.lib, name)(*args)
        if status:
            raise RuntimeError(f"{name} status {status}")

    def layouts(self, mode, m, n, k):
        specs = ((k, n, k, k * n), (k, m, k, 0), (n, m, n, n))
        if mode == "nn":
            specs = ((n, k, n, n),) + specs[1:]
        elif mode == "rownn":
            specs = ((m, k, k, 0), (k, n, n, 0), (m, n, n, 0))
        layouts = []
        for rows, cols, ld, stride in specs:
            desc = _KP()
            self.call("cublasLtMatrixLayoutCreate", C.byref(desc), 14, rows, cols, ld)   # CUDA_R_16BF
            if mode == "rownn":
                order = _KI(1)   # CUBLASLT_ORDER_ROW
                self.call("cublasLtMatrixLayoutSetAttribute", desc, 1, C.byref(order), C.sizeof(order))
            count, offset = _KI(1), C.c_int64(stride)
            self.call("cublasLtMatrixLayoutSetAttribute", desc, 5, C.byref(count), C.sizeof(count))
            self.call("cublasLtMatrixLayoutSetAttribute", desc, 6, C.byref(offset), C.sizeof(offset))
            layouts.append(desc)
        return layouts

    def plan(self, mode, m, n, k, tile, custom, cluster):
        layouts = self.layouts(mode, m, n, k)
        algo = _KAlgo()
        self.call("cublasLtMatmulAlgoInit", self.handle, 68, 0, 14, 14, 14, 14, 66, C.byref(algo))
        cfg = {"tile": tile, "stages": 35, "splitk": 1, "red": 0, "swz": 0, "custom": custom, "cluster": cluster}
        for name, attr, ctype in (("tile", 1, C.c_uint32), ("splitk", 2, C.c_int32), ("red", 3, C.c_uint32),
                                  ("swz", 4, C.c_uint32), ("custom", 5, C.c_uint32), ("stages", 6, C.c_uint32),
                                  ("cluster", 8, C.c_uint16)):
            value = ctype(cfg[name])
            status = self.lib.cublasLtMatmulAlgoConfigSetAttribute(C.byref(algo), attr, C.byref(value), C.sizeof(value))
            if status:
                raise RuntimeError(f"large-proj config {name} status {status}")
        result = _KHeuristic()
        status = self.lib.cublasLtMatmulAlgoCheck(self.handle, self.desc["nn" if mode == "rownn" else mode], *layouts,
                                                  layouts[2], C.byref(algo), C.byref(result))
        if status:
            raise RuntimeError(f"large-proj AlgoCheck status {status}")
        self.required_workspace = max(self.required_workspace, int(result.workspaceSize))
        return mode, layouts, algo

    def run(self, x, weight, n, plan):
        _k_ctx_bind(x)
        mode, layouts, algo = plan
        out = torch.empty((x.shape[0], n), device=x.device, dtype=torch.bfloat16)
        a, b, c = layouts
        ap = _KP(x.data_ptr() if mode == "rownn" else weight.data_ptr())
        bp = _KP(weight.data_ptr() if mode == "rownn" else x.data_ptr())
        self.call("cublasLtMatmul", self.handle, self.desc["nn" if mode == "rownn" else mode], C.byref(self.alpha), ap, a,
                  bp, b, C.byref(self.beta), _KP(out.data_ptr()), c, _KP(out.data_ptr()), c,
                  C.byref(algo), _KP(self.workspace.data_ptr()), self.workspace.numel(),
                  _KP(torch.cuda.current_stream().cuda_stream))
        return out


# (layer, m) -> (mode, tile, custom, cluster, transpose the weight)
LT_PLANS = {
    ("qkv_gate", 256): ("tn", 124, 0, 2, False),
    ("pooler", 256): ("rownn", 18, 0, 2, True),
    ("pooler", 128): ("nn", 15, 4, 2, True),
    ("unpooler", 256): ("rownn", 20, 4, 2, True),
}

QBIG_SRC = r"""
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <algorithm>
namespace qbig {
#define QD __device__ __forceinline__
QD uint32_t q_addr(const void* p) {return (uint32_t)__cvta_generic_to_shared(p);}
QD void q_init(uint32_t p,int n) {asm volatile("mbarrier.init.shared::cta.b64 [%0],%1;"::"r"(p),"r"(n):"memory");}
QD void q_expect(uint32_t p,int n) {asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;"::"r"(p),"r"(n):"memory");}
QD void q_wait(uint32_t p,int phase) {
  asm volatile("{.reg .pred p; L: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p,[%0],%1; @!p bra L;}"::"r"(p),"r"(phase):"memory");
}
QD uint32_t q_map(uint32_t p,int rank) {uint32_t d;asm("mapa.shared::cluster.u32 %0,%1,%2;":"=r"(d):"r"(p),"r"(rank));return d;}
QD void q_push(uint32_t p,float4 v,uint32_t b) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0],{%1,%2,%3,%4},[%5];"::"r"(p),"f"(v.x),"f"(v.y),"f"(v.z),"f"(v.w),"r"(b):"memory");
}
QD uint64_t q_desc(uint32_t p) {return uint64_t((p&0x3ffff)>>4)|(uint64_t(64)<<32)|(uint64_t(1)<<62);}
QD void q_tma(uint32_t p,const void* tm,int k,int r,uint32_t b,uint64_t policy) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1,{%2,%3}],[%4],%5;"::"r"(p),"l"(tm),"r"(k),"r"(r),"r"(b),"l"(policy):"memory");
}
__device__ __forceinline__ void q_mma_128(float* a,uint64_t x,uint64_t w) {
      asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;" : "+f"(a[0]),"+f"(a[1]),"+f"(a[2]),"+f"(a[3]),"+f"(a[4]),"+f"(a[5]),"+f"(a[6]),"+f"(a[7]),"+f"(a[8]),"+f"(a[9]),"+f"(a[10]),"+f"(a[11]),"+f"(a[12]),"+f"(a[13]),"+f"(a[14]),"+f"(a[15]),"+f"(a[16]),"+f"(a[17]),"+f"(a[18]),"+f"(a[19]),"+f"(a[20]),"+f"(a[21]),"+f"(a[22]),"+f"(a[23]),"+f"(a[24]),"+f"(a[25]),"+f"(a[26]),"+f"(a[27]),"+f"(a[28]),"+f"(a[29]),"+f"(a[30]),"+f"(a[31]),"+f"(a[32]),"+f"(a[33]),"+f"(a[34]),"+f"(a[35]),"+f"(a[36]),"+f"(a[37]),"+f"(a[38]),"+f"(a[39]),"+f"(a[40]),"+f"(a[41]),"+f"(a[42]),"+f"(a[43]),"+f"(a[44]),"+f"(a[45]),"+f"(a[46]),"+f"(a[47]),"+f"(a[48]),"+f"(a[49]),"+f"(a[50]),"+f"(a[51]),"+f"(a[52]),"+f"(a[53]),"+f"(a[54]),"+f"(a[55]),"+f"(a[56]),"+f"(a[57]),"+f"(a[58]),"+f"(a[59]),"+f"(a[60]),"+f"(a[61]),"+f"(a[62]),"+f"(a[63]) : "l"(x),"l"(w));
    }
// qkv_gate at m 128: one CTA = NR (64) W rows (one of G = 36 row groups) x TM tokens x 1/S of K (cluster of S = 3).
// Warpgroup 1 (one lane) streams W and x boxes through an ST-stage TMA ring (W evict_first, x evict_last); warpgroup 0
// runs swap-AB wgmma (A = W, B = x), keeping 2 groups in flight (PIPE bit 1, wait depth (PIPE >> 8) & 7 = 2).
// RED 5: each rank pushes its partial 8-token blocks to their owner rank by st.async (DSMEM), the owner adds the S
// partials in rank order, rounds to BF16 and stores through an smem transpose (stmatrix) as 16 B rows.
template<int NR,int G,int TM,int S,int ST,int PIPE,int RED,bool PROFILE>
__global__ __launch_bounds__((PIPE&2)?256:128) void qb_kernel(const __grid_constant__ CUtensorMap tw,
    const __grid_constant__ CUtensorMap tx,__nv_bfloat16* out,int m,unsigned long long* stamps) {
  static_assert(NR==64 && G==36 && TM==128 && S==3 && PIPE==539 && RED==5 && !PROFILE, "qbig: the built instance");
  constexpr int KT=1, LR=(2304+G-1)/G, WB=NR*128, XB=TM*128, SB=KT*(WB+XB);
  constexpr int NV=NR*TM/4, OWN=((NV/128+S-1)/S)*128;
  constexpr int RB=ST*SB+ST*16, RECV=RB+16;
  extern __shared__ __align__(1024) unsigned char sm[];
  const int tid=threadIdx.x, lane=tid&31, rank=blockIdx.x%S, group=blockIdx.x/S;
  const int tok=blockIdx.y*TM, row=group*2304/G;
  const int kb=(128/KT)*rank/S, nkb=(128/KT)*(rank+1)/S-kb, own=((NV/128+S-1-rank)/S)*128;
  const uint32_t base=q_addr(sm), bars=base+ST*SB, empty=bars+ST*8, rb=base+RB;
  uint64_t pw,px;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;":"=l"(pw));
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;":"=l"(px));
  auto tma=[&](uint32_t p,const void* tm,int k,int r,uint32_t b,uint64_t policy) {q_tma(p,tm,k,r,b,policy);};
  auto load=[&](int i) {
    const int stage=i%ST;
    q_expect(bars+stage*8,KT*(LR*128+XB));
    tma(base+stage*SB,&tw,(kb+i)*64,group*LR,bars+stage*8,pw);
#pragma unroll
    for(int q=0;q<KT;q++)tma(base+stage*SB+KT*WB+q*XB,&tx,((kb+i)*KT+q)*64,tok,bars+stage*8,px);
  };
  if(tid==128) {
#pragma unroll
    for(int i=0;i<ST;i++) {q_init(bars+i*8,1);q_init(empty+i*8,4);}
    q_init(rb,1);
    asm volatile("fence.proxy.async.shared::cta;":::"memory");
#pragma unroll
    for(int i=0;i<ST;i++) if(i<nkb)load(i);
  }
  __syncthreads();
  if(tid==128) {
    q_expect(rb,(S-1)*own*16);   // the S - 1 peers' partials of the blocks this rank owns
    asm volatile("fence.mbarrier_init.release.cluster;":::"memory");
  }
  __syncthreads();
  asm volatile("barrier.cluster.arrive.relaxed.aligned;":::"memory");
  if(tid>=128) {   // producer warpgroup: lane 0 of warp 4 refills the ring
    if(tid==128) for(int i=ST;i<nkb;i++) {q_wait(empty+(i%ST)*8,((i/ST)-1)&1);load(i);}
    asm volatile("barrier.cluster.wait.acquire.aligned;":::"memory");
    return;
  }
  float a[(TM/64)*(NR/2)];
#pragma unroll
  for(int h=0;h<TM/64;h++)
#pragma unroll
    for(int j=0;j<NR/2;j++) asm volatile("mov.b32 %0, 0;":"=f"(a[h*(NR/2)+j]));
#pragma unroll 1
  for(int i=0;i<nkb;i++) {
    const int stage=i%ST;
    q_wait(bars+stage*8,(i/ST)&1);
#pragma unroll
    for(int h=0;h<TM/64;h++)
#pragma unroll
      for(int j=0;j<NR/2;j++) asm volatile("":"+f"(a[h*(NR/2)+j])::"memory");
    asm volatile("wgmma.fence.sync.aligned;":::"memory");
#pragma unroll
    for(int k=0;k<4*KT;k++) {
      uint64_t dx=q_desc(base+stage*SB+KT*WB+(k/4)*XB+(k%4)*32),dw=q_desc(base+stage*SB+(k/4)*WB+(k%4)*32);
      q_mma_128(a,dw,dx);
    }
    asm volatile("wgmma.commit_group.sync.aligned;":::"memory");
    asm volatile("wgmma.wait_group.sync.aligned %0;"::"n"(((PIPE>>8)&7)?((PIPE>>8)&7):1):"memory");
#pragma unroll
    for(int h=0;h<TM/64;h++)
#pragma unroll
      for(int j=0;j<NR/2;j++) asm volatile("":"+f"(a[h*(NR/2)+j])::"memory");
    int done=i-(((PIPE>>8)&7)?((PIPE>>8)&7):1);
    if(done>=0 && done+ST<nkb) {
      if(lane==0)asm volatile("mbarrier.arrive.shared::cta.b64 _,[%0];"::"r"(empty+(done%ST)*8):"memory");
    }
  }
  asm volatile("wgmma.wait_group.sync.aligned 0;":::"memory");
  asm volatile("barrier.cluster.wait.acquire.aligned;":::"memory");
#pragma unroll
  for(int j=0;j<TM/8;j++) {   // 8-token block j belongs to rank j % S
    int dst=j%S,local=(j/S)*128+tid,slot=rank-(rank>dst);
    if(dst!=rank) q_push(q_map(base+RECV+(slot*OWN+local)*16,dst),
      make_float4(a[4*j],a[4*j+1],a[4*j+2],a[4*j+3]),q_map(rb,dst));
  }
  q_wait(rb,0);
#pragma unroll
  for(int j=0;j<TM/8;j++) if(j%S==rank) {
    float4 sum=make_float4(0,0,0,0);
#pragma unroll
    for(int r=0;r<S;r++) {
      float4 z=r==rank?make_float4(a[4*j],a[4*j+1],a[4*j+2],a[4*j+3]):
        *(float4*)(sm+RECV+((r-(r>rank))*OWN+(j/S)*128+tid)*16);
      sum.x+=z.x;sum.y+=z.y;sum.z+=z.z;sum.w+=z.w;
    }
    a[4*j]=sum.x;a[4*j+1]=sum.y;a[4*j+2]=sum.z;a[4*j+3]=sum.w;
  }
  asm volatile("bar.sync 1,128;":::"memory");
#pragma unroll
  for(int j=0;j<TM/8;j++) if(j%S==rank) {
    __nv_bfloat162 lo=__floats2bfloat162_rn(a[4*j],a[4*j+1]),hi=__floats2bfloat162_rn(a[4*j+2],a[4*j+3]);
    int rr=(tid/32)*16+((tid%16)/8)*8,cc=8*j+tid%8;
    asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0],{%1,%2};"::
      "r"(base+2*(cc*72+rr)),"r"(*(uint32_t*)&lo),"r"(*(uint32_t*)&hi):"memory");
  }
  asm volatile("bar.sync 1,128;":::"memory");
  for(int q=tid;q<(own/128)*64;q+=128) {
    int token=(rank+(q/64)*S)*8+(q/8)%8,rr=(q%8)*8;
    if(tok+token<m) *(uint4*)(out+(tok+token)*2304+row+rr)=*(uint4*)((__nv_bfloat16*)sm+token*72+rr);
  }
}
using QEncode=decltype(&cuTensorMapEncodeTiled);
int q_tensor_map(CUtensorMap* tm,int64_t p,int inner,int rows,int box,bool map3) {
  static QEncode encode=nullptr;
  if(!encode){cudaDriverEntryPointQueryResult q;cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled",(void**)&encode,12000,cudaEnableDefault,&q);if(!encode)return -100;}
  if(map3) {
    uint64_t dims[3]={64,(uint64_t)inner/64,(uint64_t)rows},stride[2]={128,(uint64_t)inner*2};
    uint32_t box3[3]={64,1,(uint32_t)box},es[3]={1,1,1};
    return int(encode(tm,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,3,(void*)p,dims,stride,box3,es,CU_TENSOR_MAP_INTERLEAVE_NONE,
      CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_L2_256B,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
  }
  uint64_t dims[2]={(uint64_t)inner,(uint64_t)rows},stride[1]={(uint64_t)inner*2};uint32_t b[2]={64,(uint32_t)box},es[2]={1,1};
  return int(encode(tm,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,2,(void*)p,dims,stride,b,es,CU_TENSOR_MAP_INTERLEAVE_NONE,
    CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_L2_256B,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
}
template<int NR,int G,int TM,int S,int ST,int PIPE,int RED,bool PROFILE>
int qb_launch_t(int64_t w,int64_t x,int64_t out,int m,int64_t stream,int query,int64_t stats) {
  constexpr int LR=(2304+G-1)/G,NV=NR*TM/4,OWN=RED>=4?((NV/128+S-1)/S)*128:((PIPE&16)?(NV+S-1)/S:((NV+128*S-1)/(128*S))*128);
  constexpr int KT=(PIPE&32)?2:1;
  constexpr int bytes=ST*KT*(NR+TM)*128+ST*16+16+(S>1 && RED!=3?(RED>=4?S-1:S)*OWN*16:0);
  auto fn=qb_kernel<NR,G,TM,S,ST,PIPE,RED,PROFILE>;
  static bool ready=false;
  if(!ready){cudaError_t e=cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes);if(e!=cudaSuccess)return -(int)e;
    e=cudaFuncSetAttribute(fn,cudaFuncAttributeNonPortableClusterSizeAllowed,1);if(e!=cudaSuccess)return -(int)e;ready=true;}
  if(query==2){cudaFuncAttributes fa;cudaFuncGetAttributes(&fa,fn);return fa.numRegs*1000+fa.localSizeBytes;}
  cudaLaunchConfig_t cfg={};cfg.gridDim=dim3(G*S,(m+TM-1)/TM);cfg.blockDim=dim3((PIPE&2)?256:128);cfg.dynamicSmemBytes=bytes;cfg.stream=(cudaStream_t)stream;
  cudaLaunchAttribute attr={};attr.id=cudaLaunchAttributeClusterDimension;attr.val.clusterDim={S,1,1};if(S>1){cfg.attrs=&attr;cfg.numAttrs=1;}
  if(query==1){int v=0;cudaError_t e=S>1?cudaOccupancyMaxActiveClusters(&v,fn,&cfg):cudaOccupancyMaxActiveBlocksPerMultiprocessor(&v,fn,cfg.blockDim.x,bytes);return e==cudaSuccess?v:-(int)e;}
  CUtensorMap tw,tx;int e=q_tensor_map(&tw,w,KT==2?64:8192,KT==2?G*128*NR:G*LR,KT==2?KT*NR:LR,PIPE&2048);if(e)return e;e=q_tensor_map(&tx,x,8192,m,TM,PIPE&2048);if(e)return e;
  return int(cudaLaunchKernelEx(&cfg,fn,tw,tx,(__nv_bfloat16*)out,m,(unsigned long long*)stats));
}
int qb_launch(int id,int64_t w,int64_t x,int64_t out,int m,int64_t stream,int query,int64_t stats) {
  switch(id){case 0: return qb_launch_t<64,36,128,3,8,539,5,false>(w,x,out,m,stream,query,stats); default:return -99;}
}

}
int qb_launch(int id,int64_t w,int64_t x,int64_t out,int m,int64_t stream,int query,int64_t stats) {return qbig::qb_launch(id,w,x,out,m,stream,query,stats);}"""
QBIG_CPP = "#include <pybind11/pybind11.h>\n#include <stdint.h>\nint qb_launch(int,int64_t,int64_t,int64_t,int,int64_t,int,int64_t);"
OL_SRC = r"""
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#define OD __device__ __forceinline__
OD uint32_t ol_addr(void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
OD void ol_wait(uint32_t b,int ph) {
  asm volatile("{.reg .pred p; W: mbarrier.try_wait.parity.shared::cta.b64 p,[%0],%1; @!p bra W;}" :: "r"(b),"r"(ph) : "memory");
}
OD void ol_arrive(uint32_t b) { asm volatile("mbarrier.arrive.shared::cta.b64 _,[%0];" :: "r"(b) : "memory"); }
OD uint64_t ol_desc(uint32_t a) { return uint64_t((a&0x3ffff)>>4) | (uint64_t(64)<<32) | (uint64_t(1)<<62); }
OD void ol_tma(uint32_t d,const void* map,int row,int kb,uint32_t b,uint64_t p) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1,{0,%2,%3}],[%4],%5;" :: "r"(d),"l"(map),"r"(row),"r"(kb),"r"(b),"l"(p) : "memory");
}
OD void ol_mma128(float* a,uint64_t w,uint64_t x) {
          asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;" : "+f"(a[0]),"+f"(a[1]),"+f"(a[2]),"+f"(a[3]),"+f"(a[4]),"+f"(a[5]),"+f"(a[6]),"+f"(a[7]),"+f"(a[8]),"+f"(a[9]),"+f"(a[10]),"+f"(a[11]),"+f"(a[12]),"+f"(a[13]),"+f"(a[14]),"+f"(a[15]),"+f"(a[16]),"+f"(a[17]),"+f"(a[18]),"+f"(a[19]),"+f"(a[20]),"+f"(a[21]),"+f"(a[22]),"+f"(a[23]),"+f"(a[24]),"+f"(a[25]),"+f"(a[26]),"+f"(a[27]),"+f"(a[28]),"+f"(a[29]),"+f"(a[30]),"+f"(a[31]),"+f"(a[32]),"+f"(a[33]),"+f"(a[34]),"+f"(a[35]),"+f"(a[36]),"+f"(a[37]),"+f"(a[38]),"+f"(a[39]),"+f"(a[40]),"+f"(a[41]),"+f"(a[42]),"+f"(a[43]),"+f"(a[44]),"+f"(a[45]),"+f"(a[46]),"+f"(a[47]),"+f"(a[48]),"+f"(a[49]),"+f"(a[50]),"+f"(a[51]),"+f"(a[52]),"+f"(a[53]),"+f"(a[54]),"+f"(a[55]),"+f"(a[56]),"+f"(a[57]),"+f"(a[58]),"+f"(a[59]),"+f"(a[60]),"+f"(a[61]),"+f"(a[62]),"+f"(a[63]) : "l"(w),"l"(x));
        }

template<int BN,int BK,int ST,int PIPE,int PACK,int HINT,int TW>
__global__ __launch_bounds__(128*TW+((PIPE&2)?128:0)) void ol_projection(
    const __grid_constant__ CUtensorMap tw,const __grid_constant__ CUtensorMap tx,
    const uint8_t* w,__nv_bfloat16* out,int m) {
  constexpr int T=BN*TW,R=PACK==2?32:64,CT=128*TW;
  constexpr int AB=64*BK*2,SB=(64+T)*BK*2,IT=1024/BK,TH=CT+((PIPE&2)?128:0);
  extern __shared__ __align__(1024) uint8_t sm[];
  uint32_t base=ol_addr(sm),full=base+ST*SB,empty=full+ST*8;
  int tid=threadIdx.x,nt=blockIdx.x,mt=blockIdx.y;
  uint64_t pw,px;
  if constexpr(HINT) {
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pw));
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(px));
  } else {
    asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pw));px=pw;
  }
  auto load=[&](int i) {
    int s=i%ST;
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;" :: "r"(full+s*8),"r"(SB) : "memory");
    if constexpr(PACK==1) {
      const uint8_t* src=w+((long)nt*IT+i)*AB;
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1],%2,[%3],%4;" :: "r"(base+s*SB),"l"(src),"r"(AB),"r"(full+s*8),"l"(pw) : "memory");
    } else if constexpr(PACK==2) ol_tma(base+s*SB,&tw,0,nt*16+i*(BK/64),full+s*8,pw);
    else ol_tma(base+s*SB,&tw,nt*64,i*(BK/64),full+s*8,pw);
    ol_tma(base+s*SB+AB,&tx,mt*T,i*(BK/64),full+s*8,px);
  };
  if(tid==((PIPE&2)?CT:0)) {
    #pragma unroll
    for(int s=0;s<ST;s++) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" :: "r"(full+s*8) : "memory");
      if constexpr(PIPE&2) asm volatile("mbarrier.init.shared::cta.b64 [%0],%1;" :: "r"(empty+s*8),"n"(TW) : "memory");
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    #pragma unroll
    for(int i=0;i<ST && i<IT;i++) load(i);
  }
  __syncthreads();
  if((PIPE&2) && tid>=CT) {
    if(tid==CT) {
      #pragma unroll 1
      for(int i=ST;i<IT;i++) {ol_wait(empty+(i%ST)*8,((i/ST)-1)&1);load(i);}
    }
  } else {
    float a[BN/2];
    #pragma unroll
    for(int j=0;j<BN/2;j++) asm volatile("mov.f32 %0,0f00000000;" : "=f"(a[j]) :: "memory");
    #pragma unroll 1
    for(int i=0;i<IT;i++) {
      int s=i%ST;
      ol_wait(full+s*8,(i/ST)&1);
      #pragma unroll
      for(int j=0;j<BN/2;j++) asm volatile("" : "+f"(a[j]) :: "memory");
      asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
      #pragma unroll
      for(int kk=0;kk<BK/16;kk++) {
        uint64_t aw=ol_desc(base+s*SB+(kk/4)*8192+(kk%4)*32);
        uint64_t ax=ol_desc(base+s*SB+AB+(kk/4)*T*128+(tid/128)*BN*128+(kk%4)*32);
        if constexpr(BN==128) ol_mma128(a,aw,ax);
      }
      asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
      if constexpr(PIPE&1) asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
      else asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
      #pragma unroll
      for(int j=0;j<BN/2;j++) asm volatile("" : "+f"(a[j]) :: "memory");
      int done=i-((PIPE&1)?1:0);
      if(done>=0 && done+ST<IT && tid%128==0) {
        if constexpr(PIPE&2) ol_arrive(empty+(done%ST)*8);
        else load(done+ST);
      }
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
    #pragma unroll
    for(int j=0;j<BN/2;j++) asm volatile("" : "+f"(a[j]) :: "memory");
    asm volatile("bar.sync 1,%0;" :: "n"(CT) : "memory");
    #pragma unroll
    for(int j=0;j<BN/8;j++) {
      __nv_bfloat162 lo=__floats2bfloat162_rn(a[4*j],a[4*j+1]);
      __nv_bfloat162 hi=__floats2bfloat162_rn(a[4*j+2],a[4*j+3]);
      int rb=((tid%128)/32)*16+((tid%16)/8)*8,cb=(tid/128)*BN+8*j+(tid%8);
      uint32_t d=base+2*(cb*72+rb);
      asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0],{%1,%2};" :: "r"(d),"r"(*(uint32_t*)&lo),"r"(*(uint32_t*)&hi) : "memory");
    }
  }
  __syncthreads();
  for(int q=tid;q<T*(R/8);q+=TH) {
    int token=q/(R/8),row=(q%(R/8))*8;
    if(mt*T+token<m) *(uint4*)(out+(long)(mt*T+token)*8192+nt*R+row)=*(uint4*)((__nv_bfloat16*)sm+token*72+row);
  }
}

using OLEncode=decltype(&cuTensorMapEncodeTiled);
int ol_map(CUtensorMap* tm,const void* ptr,int rows,int box,int bk,bool tiled=false) {
  static OLEncode encode=nullptr;
  if(!encode) {
    cudaDriverEntryPointQueryResult q;
    auto rc=cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled",(void**)&encode,12000,cudaEnableDefault,&q);
    if(rc!=cudaSuccess || !encode) return -100;
  }
  uint64_t dims[]={64,uint64_t(tiled?32:rows),uint64_t(tiled?4096:16)},stride[]={uint64_t(tiled?128:2048),uint64_t(tiled?4096:128)};
  uint32_t b[]={64,uint32_t(box),uint32_t(bk/64)},es[]={1,1,1};
  return int(encode(tm,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,3,(void*)ptr,dims,stride,b,es,CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_L2_256B,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
}
template<int BN,int BK,int ST,int PIPE,int PACK,int HINT,int TW>
int ol_launch_t(int64_t x,int64_t w,int64_t out,int m,int64_t stream,int query) {
  constexpr int T=BN*TW,R=PACK==2?32:64;
  constexpr int MAIN=ST*((64+T)*BK*2+16),EPI=T*72*2,SMEM=MAIN>EPI?MAIN:EPI;
  auto fn=ol_projection<BN,BK,ST,PIPE,PACK,HINT,TW>;
  static bool configured=false;
  if(!configured) {
    int rc=cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,SMEM);if(rc)return rc;
    configured=true;
  }
  if(query) {cudaFuncAttributes a;int rc=cudaFuncGetAttributes(&a,fn);return rc?-rc:a.numRegs*10000+a.localSizeBytes;}
  CUtensorMap tw,tx;
  int rc=ol_map(&tw,(void*)w,8192,64,BK,PACK==2);if(rc)return rc;
  rc=ol_map(&tx,(void*)x,m,T,BK);if(rc)return rc;
  fn<<<dim3(8192/R,(m+T-1)/T),128*TW+((PIPE&2)?128:0),SMEM,(cudaStream_t)stream>>>(tw,tx,(const uint8_t*)w,(__nv_bfloat16*)out,m);
  return int(cudaGetLastError());
}
int ol_launch(int id,int64_t x,int64_t w,int64_t out,int m,int64_t stream,int query) {
  switch(id) {case 0: return ol_launch_t<128,128,4,3,1,1,1>(x,w,out,m,stream,query); default:return -99;}
}
"""
OL_CPP = "#include <pybind11/pybind11.h>\n#include <stdint.h>\nint ol_launch(int,int64_t,int64_t,int64_t,int,int64_t,int);\n"
RL_SRC = r"""
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#define OD __device__ __forceinline__
OD uint32_t rl_addr(void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
OD void rl_wait(uint32_t b,int ph) {
  asm volatile("{.reg .pred p; W: mbarrier.try_wait.parity.shared::cta.b64 p,[%0],%1; @!p bra W;}" :: "r"(b),"r"(ph) : "memory");
}
OD void rl_arrive(uint32_t b) { asm volatile("mbarrier.arrive.shared::cta.b64 _,[%0];" :: "r"(b) : "memory"); }
OD uint64_t rl_desc(uint32_t a) { return uint64_t((a&0x3ffff)>>4) | (uint64_t(64)<<32) | (uint64_t(1)<<62); }
OD void rl_tma(uint32_t d,const void* map,int row,int kb,uint32_t b,uint64_t p) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1,{0,%2,%3}],[%4],%5;" :: "r"(d),"l"(map),"r"(row),"r"(kb),"r"(b),"l"(p) : "memory");
}
OD void rl_mma256(float* a,uint64_t w,uint64_t x) {
          asm volatile("wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, %128, %129, 1, 1, 1, 0, 0;" : "+f"(a[0]),"+f"(a[1]),"+f"(a[2]),"+f"(a[3]),"+f"(a[4]),"+f"(a[5]),"+f"(a[6]),"+f"(a[7]),"+f"(a[8]),"+f"(a[9]),"+f"(a[10]),"+f"(a[11]),"+f"(a[12]),"+f"(a[13]),"+f"(a[14]),"+f"(a[15]),"+f"(a[16]),"+f"(a[17]),"+f"(a[18]),"+f"(a[19]),"+f"(a[20]),"+f"(a[21]),"+f"(a[22]),"+f"(a[23]),"+f"(a[24]),"+f"(a[25]),"+f"(a[26]),"+f"(a[27]),"+f"(a[28]),"+f"(a[29]),"+f"(a[30]),"+f"(a[31]),"+f"(a[32]),"+f"(a[33]),"+f"(a[34]),"+f"(a[35]),"+f"(a[36]),"+f"(a[37]),"+f"(a[38]),"+f"(a[39]),"+f"(a[40]),"+f"(a[41]),"+f"(a[42]),"+f"(a[43]),"+f"(a[44]),"+f"(a[45]),"+f"(a[46]),"+f"(a[47]),"+f"(a[48]),"+f"(a[49]),"+f"(a[50]),"+f"(a[51]),"+f"(a[52]),"+f"(a[53]),"+f"(a[54]),"+f"(a[55]),"+f"(a[56]),"+f"(a[57]),"+f"(a[58]),"+f"(a[59]),"+f"(a[60]),"+f"(a[61]),"+f"(a[62]),"+f"(a[63]),"+f"(a[64]),"+f"(a[65]),"+f"(a[66]),"+f"(a[67]),"+f"(a[68]),"+f"(a[69]),"+f"(a[70]),"+f"(a[71]),"+f"(a[72]),"+f"(a[73]),"+f"(a[74]),"+f"(a[75]),"+f"(a[76]),"+f"(a[77]),"+f"(a[78]),"+f"(a[79]),"+f"(a[80]),"+f"(a[81]),"+f"(a[82]),"+f"(a[83]),"+f"(a[84]),"+f"(a[85]),"+f"(a[86]),"+f"(a[87]),"+f"(a[88]),"+f"(a[89]),"+f"(a[90]),"+f"(a[91]),"+f"(a[92]),"+f"(a[93]),"+f"(a[94]),"+f"(a[95]),"+f"(a[96]),"+f"(a[97]),"+f"(a[98]),"+f"(a[99]),"+f"(a[100]),"+f"(a[101]),"+f"(a[102]),"+f"(a[103]),"+f"(a[104]),"+f"(a[105]),"+f"(a[106]),"+f"(a[107]),"+f"(a[108]),"+f"(a[109]),"+f"(a[110]),"+f"(a[111]),"+f"(a[112]),"+f"(a[113]),"+f"(a[114]),"+f"(a[115]),"+f"(a[116]),"+f"(a[117]),"+f"(a[118]),"+f"(a[119]),"+f"(a[120]),"+f"(a[121]),"+f"(a[122]),"+f"(a[123]),"+f"(a[124]),"+f"(a[125]),"+f"(a[126]),"+f"(a[127]) : "l"(w),"l"(x));
        }

template<int BN,int BK,int ST,int PIPE,int PACK,int HINT,int TW>
__global__ __launch_bounds__(128*TW+((PIPE&2)?128:0)) void rl_early_projection(
    const __grid_constant__ CUtensorMap tw,const __grid_constant__ CUtensorMap tx,
    const uint8_t* w,__nv_bfloat16* out,int m) {
  constexpr int T=BN*TW,R=PACK==2?32:64,CT=128*TW;
  constexpr int AB=64*BK*2,SB=(64+T)*BK*2,IT=1024/BK,TH=CT+((PIPE&2)?128:0);
  extern __shared__ __align__(1024) uint8_t sm[];
  uint32_t base=rl_addr(sm),full=base+ST*SB,empty=full+ST*8;
  int tid=threadIdx.x,nt=blockIdx.x,mt=blockIdx.y;
  uint64_t pw,px;
  if constexpr(HINT) {
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pw));
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(px));
  } else {
    asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pw));px=pw;
  }
  auto load=[&](int i) {
    int s=i%ST;
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;" :: "r"(full+s*8),"r"(SB) : "memory");
    if constexpr(PACK==1) {
      const uint8_t* src=w+((long)nt*IT+i)*AB;
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1],%2,[%3],%4;" :: "r"(base+s*SB),"l"(src),"r"(AB),"r"(full+s*8),"l"(pw) : "memory");
    } else if constexpr(PACK==2) rl_tma(base+s*SB,&tw,0,nt*16+i*(BK/64),full+s*8,pw);
    else rl_tma(base+s*SB,&tw,nt*64,i*(BK/64),full+s*8,pw);
    rl_tma(base+s*SB+AB,&tx,mt*T,i*(BK/64),full+s*8,px);
  };
  if(tid==((PIPE&2)?CT:0)) {
    #pragma unroll
    for(int s=0;s<ST;s++) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" :: "r"(full+s*8) : "memory");
      if constexpr(PIPE&2) asm volatile("mbarrier.init.shared::cta.b64 [%0],%1;" :: "r"(empty+s*8),"n"(TW) : "memory");
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  if constexpr(PIPE&4) __syncthreads();
  if(tid==((PIPE&2)?CT:0)) {
    #pragma unroll
    for(int i=0;i<ST && i<IT;i++) load(i);
  }
  if constexpr(!(PIPE&4)) __syncthreads();
  if((PIPE&2) && tid>=CT) {
    if(tid==CT) {
      #pragma unroll 1
      for(int i=ST;i<IT;i++) {rl_wait(empty+(i%ST)*8,((i/ST)-1)&1);load(i);}
    }
  } else {
    float a[BN/2];
    #pragma unroll
    for(int j=0;j<BN/2;j++) asm volatile("mov.f32 %0,0f00000000;" : "=f"(a[j]) :: "memory");
    #pragma unroll 1
    for(int i=0;i<IT;i++) {
      int s=i%ST;
      rl_wait(full+s*8,(i/ST)&1);
      #pragma unroll
      for(int j=0;j<BN/2;j++) asm volatile("" : "+f"(a[j]) :: "memory");
      asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
      #pragma unroll
      for(int kk=0;kk<BK/16;kk++) {
        uint64_t aw=rl_desc(base+s*SB+(kk/4)*8192+(kk%4)*32);
        uint64_t ax=rl_desc(base+s*SB+AB+(kk/4)*T*128+(tid/128)*BN*128+(kk%4)*32);
        if constexpr(BN==256) rl_mma256(a,aw,ax);
      }
      asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
      if constexpr(PIPE&1) asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
      else asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
      #pragma unroll
      for(int j=0;j<BN/2;j++) asm volatile("" : "+f"(a[j]) :: "memory");
      int done=i-((PIPE&1)?1:0);
      if(done>=0 && done+ST<IT && tid%128==0) {
        if constexpr(PIPE&2) rl_arrive(empty+(done%ST)*8);
        else load(done+ST);
      }
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
    #pragma unroll
    for(int j=0;j<BN/2;j++) asm volatile("" : "+f"(a[j]) :: "memory");
    asm volatile("bar.sync 1,%0;" :: "n"(CT) : "memory");
    #pragma unroll
    for(int j=0;j<BN/8;j++) {
      __nv_bfloat162 lo=__floats2bfloat162_rn(a[4*j],a[4*j+1]);
      __nv_bfloat162 hi=__floats2bfloat162_rn(a[4*j+2],a[4*j+3]);
      int rb=((tid%128)/32)*16+((tid%16)/8)*8,cb=(tid/128)*BN+8*j+(tid%8);
      uint32_t d=base+2*(cb*72+rb);
      asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0],{%1,%2};" :: "r"(d),"r"(*(uint32_t*)&lo),"r"(*(uint32_t*)&hi) : "memory");
    }
  }
  __syncthreads();
  for(int q=tid;q<T*(R/8);q+=TH) {
    int token=q/(R/8),row=(q%(R/8))*8;
    if(mt*T+token<m) *(uint4*)(out+(long)(mt*T+token)*8192+nt*R+row)=*(uint4*)((__nv_bfloat16*)sm+token*72+row);
  }
}

using OLEncode=decltype(&cuTensorMapEncodeTiled);
int rl_map(CUtensorMap* tm,const void* ptr,int rows,int box,int bk,bool tiled=false) {
  static OLEncode encode=nullptr;
  if(!encode) {
    cudaDriverEntryPointQueryResult q;
    auto rc=cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled",(void**)&encode,12000,cudaEnableDefault,&q);
    if(rc!=cudaSuccess || !encode) return -100;
  }
  uint64_t dims[]={64,uint64_t(tiled?32:rows),uint64_t(tiled?4096:16)},stride[]={uint64_t(tiled?128:2048),uint64_t(tiled?4096:128)};
  uint32_t b[]={64,uint32_t(box),uint32_t(bk/64)},es[]={1,1,1};
  return int(encode(tm,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,3,(void*)ptr,dims,stride,b,es,CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_L2_256B,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
}
template<int BN,int BK,int ST,int PIPE,int PACK,int HINT,int TW>
int rl_launch_t(int64_t x,int64_t w,int64_t out,int m,int64_t stream,int query) {
  constexpr int T=BN*TW,R=PACK==2?32:64;
  constexpr int MAIN=ST*((64+T)*BK*2+16),EPI=T*72*2,SMEM=MAIN>EPI?MAIN:EPI;
  auto fn=rl_early_projection<BN,BK,ST,PIPE,PACK,HINT,TW>;
  static bool configured=false;
  if(!configured) {
    int rc=cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,SMEM);if(rc)return rc;
    configured=true;
  }
  if(query) {cudaFuncAttributes a;int rc=cudaFuncGetAttributes(&a,fn);return rc?-rc:a.numRegs*10000+a.localSizeBytes;}
  CUtensorMap tw,tx;
  int rc=rl_map(&tw,(void*)w,8192,64,BK,PACK==2);if(rc)return rc;
  rc=rl_map(&tx,(void*)x,m,T,BK);if(rc)return rc;
  fn<<<dim3(8192/R,(m+T-1)/T),128*TW+((PIPE&2)?128:0),SMEM,(cudaStream_t)stream>>>(tw,tx,(const uint8_t*)w,(__nv_bfloat16*)out,m);
  return int(cudaGetLastError());
}
int rl_launch(int id,int64_t x,int64_t w,int64_t out,int m,int64_t stream,int query) {
  switch(id) {case 0: return rl_launch_t<256,64,5,3,1,1,1>(x,w,out,m,stream,query); default:return -99;}
}
"""
RL_CPP = "#include <pybind11/pybind11.h>\n#include <stdint.h>\nint rl_launch(int,int64_t,int64_t,int64_t,int,int64_t,int);\n"
RK_SRC = r"""
// ============================================================================ rk: router GEMM, m 33..256 (sm_90)
// out[M, 256] (FP32) = x[M, 8192] (BF16) @ (hi + lo)[256, 8192]^T on router_cat = [hi | lo] [256, 16384] (BF16).
// CTA (192 threads) = 1 consumer warpgroup (SS-wgmma m64n64k16 on the hi tile, then the lo tile, of each 64-k block)
// + 1 producer warp (TMA, RK_QS-stage ring of 24 KB: hi 8 KB | lo 8 KB | x 8 KB, 128B swizzle) + 1 helper warp.
// Tile = 64 W rows x 64 tokens; split-K over S CTAs per tile (grid 4 x ntt x S <= 128: one CTA per SM, all resident).
// Each CTA ADDS its partial tile into the FP32 output (smem-transposed, 16 B red.add.v4.f32): the reduction is
// ORDER-DEPENDENT (run-to-run differences ~1e-7 relative, inside the router tolerance; POD item 6). The output is
// cleared inside the kernel: every CTA's helper warp reads the grid counter of this grid size (generation =
// value / grid: earlier launches' counts are complete and this CTA has not counted yet), clears its slice of out,
// counts it (release), waits (acquire, 2 s limit -> trap) until every CTA has counted, and releases the consumers'
// adds through a CTA mbarrier. Monotonic counters (one per token-tile count = per grid size): no host reset.
#define RK_QS 6
__device__ __forceinline__ uint64_t rk_desc(uint32_t addr) {   // K-major tile, 128 B rows, 128B swizzle, SBO 1024
  return (uint64_t)((addr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)64 << 32) | (1ull << 62);
}
__device__ __forceinline__ void rk_mbar_init(uint32_t bar, uint32_t cnt) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(cnt)); }
__device__ __forceinline__ void rk_mbar_expect(uint32_t bar, uint32_t bytes) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory"); }
__device__ __forceinline__ void rk_mbar_arrive(uint32_t bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory"); }
__device__ __forceinline__ void rk_mbar_wait(uint32_t bar, uint32_t ph) {
  asm volatile("{\n.reg .pred P1;\nRKW_%=:\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n@!P1 bra RKW_%=;\n}\n" :: "r"(bar), "r"(ph) : "memory");
}
__device__ __forceinline__ void rk_tma2d(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];"
               :: "r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1) : "memory");
}
__device__ __forceinline__ void rk_wgmma(float d[4][8], uint64_t da, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, %33, 1, 1, 1, 0, 0;\n"
               : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[0][4]), "+f"(d[0][5]), "+f"(d[0][6]), "+f"(d[0][7]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[1][4]), "+f"(d[1][5]), "+f"(d[1][6]), "+f"(d[1][7]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[2][4]), "+f"(d[2][5]), "+f"(d[2][6]), "+f"(d[2][7]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[3][4]), "+f"(d[3][5]), "+f"(d[3][6]), "+f"(d[3][7])
               : "l"(da), "l"(db));
}

__global__ void __launch_bounds__(192, 1) rk_kernel(const __grid_constant__ CUtensorMap mapW, const __grid_constant__ CUtensorMap mapX,
                                                     float* __restrict__ out, int M, int S, int ntt, int* __restrict__ zcnt) {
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
    asm volatile("prefetch.tensormap [%0];" :: "l"(&mapW) : "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"(&mapX) : "memory");
    for (int i = 0; i < QS; ++i) { rk_mbar_init(fullb + 8 * i, 1); rk_mbar_init(emptyb + 8 * i, 1); }
    rk_mbar_init(zbar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (warp == 5) {   // helper: clear this CTA's slice of out, count it, wait for every slice, release the adds
    int target = 0;
    if (lane == 0) {
      int v;
      asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(zcnt) : "memory");
      target = (v / (int)gridDim.x + 1) * (int)gridDim.x;
    }
    const int n4 = M * 64;   // float4s in out
    const int per = (n4 + (int)gridDim.x - 1) / (int)gridDim.x;
    const int z0 = blockIdx.x * per, z1 = min(n4, z0 + per);
    for (int i = z0 + lane; i < z1; i += 32) reinterpret_cast<float4*>(out)[i] = make_float4(0.f, 0.f, 0.f, 0.f);
    __syncwarp();
    if (lane == 0) {
      asm volatile("red.release.gpu.global.add.s32 [%0], 1;" :: "l"(zcnt) : "memory");
      unsigned long long t0, t1;
      asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
      for (;;) {
        int v;
        asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(zcnt) : "memory");
        if (v - target >= 0) break;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1));
        if (t1 - t0 > 2000000000ull) __trap();   // 2 s: a clear that never lands is a bug, never a slow node
        __nanosleep(128);
      }
      rk_mbar_arrive(zbar);
    }
    return;
  }
  if (warp == 4) {   // producer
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
    for (int e = 0; e < 8; ++e) d[j][e] = 0.f;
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
    if (i > 0 && tid == 0) rk_mbar_arrive(emptyb + 8 * ((i - 1) % QS));   // stage i-1's wgmmas are done
  }
  asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
#pragma unroll
  for (int j = 0; j < NJ; ++j)
#pragma unroll
    for (int e = 0; e < 8; ++e) asm volatile("" : "+f"(d[j][e]) :: "memory");
  // partial tile -> shared memory [token][row] (the ring is idle: every stage was waited for), then 16 B adds
  constexpr int TP = 68;
  float* T = reinterpret_cast<float*>(rk_smem + (sbase - sraw));
  const int rl = (tid >> 5) * 16 + ((tid & 31) >> 2);
#pragma unroll
  for (int j = 0; j < NJ; ++j)
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int cl = j * 16 + h * 8 + (tid & 3) * 2;
      T[cl * TP + rl] = d[j][4 * h]; T[cl * TP + rl + 8] = d[j][4 * h + 2];
      T[(cl + 1) * TP + rl] = d[j][4 * h + 1]; T[(cl + 1) * TP + rl + 8] = d[j][4 * h + 3];
    }
  asm volatile("bar.sync 1, 128;" ::: "memory");
  rk_mbar_wait(zbar, 0);   // every CTA's slice of out is clear (acquired by the helper warp)
  for (int idx = tid; idx < BN * 16; idx += 128) {
    const int tk = idx >> 4, qd = idx & 15;
    const int c = tt * BN + tk;
    if (c < M) {
      const float4 v = *reinterpret_cast<const float4*>(T + tk * TP + qd * 4);
      asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};"
                   :: "l"(out + (size_t)c * 256 + rt * BM + qd * 4), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
    }
  }
}
static PFN_cuTensorMapEncodeTiled_v12000 rk_encode() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult qr; void* p = nullptr;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &p, cudaEnableDefault, &qr);
    TORCH_CHECK(p != nullptr, "rk: cuTensorMapEncodeTiled not found");
    fn = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(p);
  }
  return fn;
}
static CUtensorMap rk_map(const void* ptr, uint64_t rows, uint64_t cols) {
  CUtensorMap m;
  cuuint64_t dims[2] = {cols, rows}; cuuint64_t strides[1] = {cols * 2};
  cuuint32_t box[2] = {64, 64}; cuuint32_t estr[2] = {1, 1};
  CUresult r = rk_encode()(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(ptr), dims, strides, box, estr,
                           CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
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
  if (!nsm) { int dev = 0; C10_CUDA_CHECK(cudaGetDevice(&dev)); C10_CUDA_CHECK(cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev)); }
  TORCH_CHECK(grid <= nsm, "rk: grid ", grid, " exceeds the SM count ", nsm, " (every CTA must be resident: one per SM)");
  const CUtensorMap mw = rk_map(Wc.data_ptr(), 256, 16384), mx = rk_map(x.data_ptr(), M, 8192);
  const int smem = 1024 + RK_QS * 24576 + 8 * (2 * RK_QS + 1) + 64;
  static bool attr = false;
  if (!attr) { C10_CUDA_CHECK(cudaFuncSetAttribute(rk_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem)); attr = true; }
  rk_kernel<<<grid, 192, smem, at::cuda::getCurrentCUDAStream()>>>(mw, mx, out.data_ptr<float>(), M, (int)S, ntt, zc.data_ptr<int>() + ntt);
  C10_CUDA_CHECK(cudaGetLastError());
}
"""
RK_CPP = "#include <torch/extension.h>\nvoid rk(at::Tensor Wc, at::Tensor x, at::Tensor out, int64_t S, at::Tensor zc);\n"
RK_HDR = ("#include <ATen/core/Tensor.h>\n#include <ATen/cuda/CUDAContext.h>\n#include <c10/cuda/CUDAException.h>\n"
          "#include <cuda_bf16.h>\n#include <stdint.h>\n#include <cuda.h>\n#include <cudaTypedefs.h>\n")


def _pack_olayer(w) -> torch.Tensor:
    columns = torch.arange(64, device=w.device)[None, :] ^ ((torch.arange(64, device=w.device)[:, None] & 7) * 8)
    tiled = w.reshape(128, 64, 16, 64).permute(0, 2, 1, 3)
    return tiled.gather(-1, columns.expand(128, 16, 64, 64)).contiguous()


def _pack_rl(w: torch.Tensor, rows: int) -> torch.Tensor:
    n, k = w.shape
    col = torch.arange(64, device=w.device)[None, :] ^ (torch.arange(rows, device=w.device)[:, None] & 7) * 8
    return w.reshape(n // rows, rows, k // 64, 64).permute(0, 2, 1, 3).gather(
        -1, col.expand(n // rows, k // 64, rows, 64)).reshape(n, k).contiguous()


# ---------------------------------------------------------------------------------------------------------------------
# Extensions (built once, in parallel, by prepare)
# ---------------------------------------------------------------------------------------------------------------------
_EXT = {}


def _build(key):
    if key in _EXT:
        return _EXT[key]
    if key == "gemv1":
        e = load_inline("p1261_gemv", GEMV1_CPP, cuda_sources=GEMV1_SRC, functions=["rgemv", "sgemv", "cgemv"],
                        extra_cuda_cflags=SM90A, no_implicit_headers=True, verbose=False)
    elif key == "sk2":
        e = load_inline("p1262_sk2_" + _tag(SK2_SRC), SK2_CPP, cuda_sources=SK2_SRC, functions=["sk2"],
                        no_implicit_headers=True, verbose=False, extra_cuda_cflags=SM90A)
    elif key == "v18s":
        e = load_inline("p1300_v18s_o8_" + _tag(V18S_SRC), V18S_CPP, cuda_sources=V18S_SRC, functions=["v18s_launch"],
                        extra_cuda_cflags=["-O3", "-lineinfo"], no_implicit_headers=True,
                        with_pytorch_error_handling=False, verbose=False)
    elif key == "rr":
        e = load_inline("rr_small_" + _tag(RR_SRC), RR_CPP, cuda_sources=RR_SRC, functions=["rr_small"],
                        extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a"],
                        no_implicit_headers=True, with_pytorch_error_handling=False, verbose=False)
    elif key in ("p2", "p5", "p7"):
        src, cpp, fns = {"p2": (P2_SRC, P2_CPP, ["proj_ws_run"]), "p5": (P5_SRC, P5_CPP, ["rt_run", "rt_ok"]),
                         "p7": (P7_SRC, P7_CPP, ["pr12_run", "pm_run"])}[key]
        name = f"okc_proj_{key}_" + _tag(src)
        e = load_inline(name=name, cpp_sources=cpp.replace("OKC_NS", name), cuda_sources=src.replace("OKC_NS", name),
                        functions=fns, extra_cuda_cflags=SM90A + ["-lineinfo"], verbose=False)
    elif key == "lt":
        name = "okc_proj_lt_" + _tag(LT_CPP)
        e = load_inline(name=name, cpp_sources=LT_CPP.replace("OKC_NS", name), functions=["lt_heur", "lt_check", "lt_run"],
                        with_cuda=True, extra_ldflags=["-lcublasLt"], verbose=False)
    elif key == "cpl":
        e = None
        try:
            base = _cpl_base()
            if base is not None:
                e = load_inline(name="okc_proj12_cpl_" + _tag(CPL_SRC, CPL_CPP), cpp_sources=CPL_CPP,
                                cuda_sources=CPL_SRC, functions=["cpl_run"],
                                extra_include_paths=[os.path.join(base, "include"),
                                                     os.path.join(base, "tools", "util", "include")],
                                extra_cuda_cflags=SM90A + ["--expt-relaxed-constexpr", "-DNDEBUG"], verbose=False)
        except Exception:   # noqa: any build / import failure -> proj_ws
            e = None
    elif key in ("qbig", "ol", "rl"):
        src, cpp, fn = {"qbig": (QBIG_SRC, QBIG_CPP, "qb_launch"), "ol": (OL_SRC, OL_CPP, "ol_launch"),
                        "rl": (RL_SRC, RL_CPP, "rl_launch")}[key]
        e = load_inline(f"{key}_" + _tag(src), cpp, cuda_sources=src, functions=[fn], no_implicit_headers=True,
                        with_pytorch_error_handling=False, verbose=False,
                        extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a"])
    elif key == "rk":
        e = load_inline("p1260_rk_" + _tag(RK_SRC), RK_CPP, cuda_sources=RK_HDR + RK_SRC, functions=["rk"],
                        no_implicit_headers=True, verbose=False, extra_cuda_cflags=SM90A)
    _EXT[key] = e
    return e


EXT_KEYS = ("gemv1", "sk2", "v18s", "rr", "p2", "p5", "p7", "lt", "cpl", "qbig", "ol", "rl", "rk")


def _prebuild():
    """Compile every extension at once (cold prepare runs on 2 CPUs)."""
    with ThreadPoolExecutor(len(EXT_KEYS)) as ex:
        for f in [ex.submit(_build, k) for k in EXT_KEYS]:
            f.result()


# ---------------------------------------------------------------------------------------------------------------------
# prepare / kernel_fn
# ---------------------------------------------------------------------------------------------------------------------
def prepare(weights: Weights):
    _prebuild()
    torch.cuda.synchronize()
    dev = weights["router"].device
    st = {"orig": dict(weights)}
    r = weights["router"].float()
    hi = r.to(torch.bfloat16)
    lo = (r - hi.float()).to(torch.bfloat16)
    st["router_hi_t"] = hi.t().contiguous()   # SGLang's split-BF16 router call (m > 256)
    st["router_lo_t"] = lo.t().contiguous()
    # proj_ws
    st["p2"] = _EXT["p2"]
    st["ws_w"] = {name: pack_w(weights[name]) for name in P2_CFG}
    st["ws_scratch"] = {name: torch.empty((132 * 128 * 1024 // 4,), dtype=torch.float32, device=dev) for name in P2_CFG}
    # one epoch counter per config: every launch adds exactly S per tile (no reset)
    st["ws_cnt"] = {name: torch.zeros((512,), dtype=torch.int32, device=dev) for name in P2_CFG}
    st["ws_empty"] = torch.zeros((4,), dtype=torch.float32, device=dev)
    st["ws_cnt_pr"] = torch.zeros((4,), dtype=torch.int32, device=dev)
    # rt: hi / lo blocks of 64 rows (T != 128) and design (a) for T 128; usable only if the whole grid is co-resident
    st["p5"] = _EXT["p5"]
    st["rt_w"] = pack_w(torch.stack((hi.view(4, 64, -1), lo.view(4, 64, -1)), dim=1).reshape(512, -1))
    st["rt_wa2"] = pack_w64(torch.stack((hi.view(8, 4, 8, -1), lo.view(8, 4, 8, -1)), dim=2).reshape(512, -1))
    st["rt_cnt"] = torch.zeros((2,), dtype=torch.int64, device=dev)
    st["rt_ok"] = all(st["p5"].rt_ok(rt_code(*rt_cfg(t))) for t in RT_T)
    # pr12 / pm
    st.update(prepare_pr12(weights, dev))
    st["p7"] = _EXT["p7"]
    # cuBLASLt heuristic matches
    st["lt"] = {}
    st["lt_ws"] = torch.empty((LT_WS,), dtype=torch.uint8, device=dev)
    for layer, m in LT_WINNERS:
        a = _lt_match(_EXT["lt"], weights, layer, m)
        if a is not None:
            st["lt"][(layer, m)] = a
    torch.cuda.synchronize()
    # CUTLASS
    if _EXT["cpl"] is not None:
        st["cpl_w"] = {l_: weights[l_].contiguous() for l_ in CPL_RULES}
    # m 128 / 256 routes
    raw = {k: v.contiguous() for k, v in weights.items() if k != "router"}
    st["qbig_w"] = raw["qkv_gate"]
    st["ol_w"] = _pack_olayer(raw["o"])
    st["rl_w"] = _pack_rl(raw["o"], 64)
    st["rk"] = (torch.cat([hi, lo], dim=1).contiguous(), torch.zeros(8, dtype=torch.int32, device=dev))
    lt = _KLargeLt()
    st["lt_plans"] = {}
    for (layer, m), (mode, tile, custom, cluster, tr) in LT_PLANS.items():
        n, k = raw[layer].shape
        w = raw[layer].t().contiguous() if tr else raw[layer]
        st["lt_plans"][(layer, m)] = (lt.plan(mode, m, n, k, tile, custom, cluster), w)
    lt.workspace = torch.empty(max(lt.required_workspace, 1), device="cuda", dtype=torch.uint8)
    st["klt"] = lt
    # m = 1 GEMVs
    st["cg"] = {}
    for layer, (rows, nth) in CG_CONFIGS.items():
        cg = cg_compress(weights[layer].contiguous(), rows)
        if cg is not None:
            st["cg"][layer] = (cg, rows, nth)
    st["sg"] = weights["unpooler"].contiguous()
    st["rg"] = weights["router"].float().contiguous()
    # sk2
    st["sk2"] = sk2_prepare(weights)
    st["sk2_dummy"] = torch.zeros(2, dtype=torch.int32, device=dev)
    # v18s (o, m 8)
    sp = v18s_stream(weights["o"].contiguous())
    if sp is not None and v18s_verified(_EXT["v18s"], sp, weights["o"].contiguous()):
        st["v18s"] = sp
    # rr_small (router, m 2..8)
    w = weights["router"]
    if w.dtype == torch.float32 and tuple(w.shape) == (256, 8192):
        st["rr_w"] = pack_small_router(w.contiguous())
    return st


def sglang_fallback(st, layer, x, n):
    """SGLang's own calls (F.linear = cuBLAS; the router's FP32 / split-BF16 paths)."""
    if layer == "router":
        if x.shape[0] <= 8:
            return torch.nn.functional.linear(x.float(), st["orig"]["router"])
        acc = torch.mm(x, st["router_hi_t"], out_dtype=torch.float32)
        acc += torch.mm(x, st["router_lo_t"], out_dtype=torch.float32)
        return acc
    return torch.nn.functional.linear(x, st["orig"][layer][:n])


def kernel_fn(data: Inputs, st) -> torch.Tensor:
    x = data["x"]
    cfg = data["config"]
    layer, m, n = cfg["layer"], cfg["m"], cfg["n"]
    aligned = x.is_contiguous() and x.data_ptr() % 16 == 0
    stream = torch.cuda.current_stream().cuda_stream
    if layer == "o" and m == 8 and "v18s" in st and aligned:
        _k_ctx_bind(x)
        out = torch.empty((8, 8192), device=x.device, dtype=torch.bfloat16)
        rc = v18s_launch(_EXT["v18s"], st["v18s"], x, out, 8192)
        if rc:
            raise RuntimeError(f"v18s launch failed: {rc}")
        return out
    if layer == "router" and 2 <= m <= 8 and "rr_w" in st and aligned:
        _k_ctx_bind(x)
        out = torch.empty((m, 256), dtype=torch.float32, device=x.device)
        rc = _EXT["rr"].rr_small(st["rr_w"].data_ptr(), x.data_ptr(), out.data_ptr(), m, stream)
        if rc:
            raise RuntimeError(f"small router launch failed: {rc}")
        return out
    if 2 <= m <= 32:
        ent = st["sk2"].get((layer, sk2_tokr(m)))
        if ent is not None and n <= ent[5]:
            ci, wst, tab, pmax, b4, _ = ent
            x = x.contiguous()
            out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
            _EXT["sk2"].sk2(wst, x, out, tab, pmax, b4, m, n, cfg["k"], ci, sk2_tokr(m), 0, st["sk2_dummy"])
            return out
    if m == 1 and x.shape[0] == 1:
        x = x.contiguous()
        g = _EXT["gemv1"]
        if layer == "router":
            out = torch.empty((1, n), dtype=torch.float32, device=x.device)
            g.rgemv(st["rg"], x, out, 1)
            return out
        if layer == "unpooler" and n <= st["sg"].shape[0]:
            out = torch.empty((1, n), dtype=torch.bfloat16, device=x.device)
            g.sgemv(st["sg"], x, out, n)
            return out
        c = st["cg"].get(layer)
        if c is not None and n <= c[0]["L"].shape[0]:
            cg, rows, nth = c
            out = torch.empty((1, n), dtype=torch.bfloat16, device=x.device)
            g.cgemv(cg["L"], cg["C"], x, cg["tab"], cg["pmax"], out, cg["base4"], rows, nth)
            return out
    if m in (128, 256) and x.is_contiguous():
        if layer == "qkv_gate" and m == 128:
            _k_ctx_bind(x)
            out = torch.empty((128, 2304), dtype=torch.bfloat16, device=x.device)
            rc = _EXT["qbig"].qb_launch(0, st["qbig_w"].data_ptr(), x.data_ptr(), out.data_ptr(), 128, stream, 0, 0)
            if rc:
                raise RuntimeError(f"qbig launch failed: {rc}")
            return out
        if layer == "o":
            out = torch.empty((m, 8192), device=x.device, dtype=torch.bfloat16)
            if m == 128:
                rc = _EXT["ol"].ol_launch(0, x.data_ptr(), st["ol_w"].data_ptr(), out.data_ptr(), 128, stream, 0)
            else:
                rc = _EXT["rl"].rl_launch(0, x.data_ptr(), st["rl_w"].data_ptr(), out.data_ptr(), 256, stream, 0)
            if rc:
                raise RuntimeError(f"o m{m} launch failed: {rc}")
            return out
        if layer == "router" and m == 256:   # split-K, FP32 red.add into the FP32 output
            wc, zc = st["rk"]
            out = torch.empty((m, n), dtype=torch.float32, device=x.device)
            _EXT["rk"].rk(wc, x, out, max(1, min(8, 132 // (4 * ((m + 63) // 64)))), zc)
            return out
        pl = st["lt_plans"].get((layer, m))
        if pl is not None:
            return st["klt"].run(x, pl[1], n, pl[0])
    rule = CPL_RULES.get(layer)
    if rule is not None and rule[0] <= m <= rule[1] and "cpl_w" in st:
        x = x.contiguous()
        w = st["cpl_w"][layer]
        out = torch.empty((m, w.shape[0]), dtype=torch.bfloat16, device=x.device)
        if _EXT["cpl"].cpl_run(x, w, out):
            return out
    if layer == "router" and m <= 256 and st["rt_ok"]:
        return run_rt(st, x.contiguous())
    if use_pr12(st, layer, m):
        return run_pr12(st, layer, x.contiguous(), n)
    if use_pm(st, layer, m):
        return run_pm(st, layer, x.contiguous(), n)
    if (layer, m) in st["lt"]:
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        _EXT["lt"].lt_run(st["lt"][(layer, m)], x.contiguous(), st["orig"][layer], out, st["lt_ws"])
        return out
    if layer in WS_M and m in WS_M[layer]:
        return run_ws(st, layer, x.contiguous(), n)
    return sglang_fallback(st, layer, x, n)

# rerun 8
